//! Helpers family files use to pull typed hyperparameters and tensors out of a GGUF.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::model::SamplingDefaults;
use crate::quant::{GgmlType, dequantize_row};
use crate::tensor::Weight;

pub struct Loader<'a> {
    pub file: &'a Arc<GgufFile>,
    pub arch: &'a str,
}

impl<'a> Loader<'a> {
    pub fn new(file: &'a Arc<GgufFile>, arch: &'a str) -> Self {
        Loader { file, arch }
    }

    fn key(&self, k: &str) -> String {
        format!("{}.{}", self.arch, k)
    }

    pub fn usize(&self, k: &str) -> Result<usize> {
        self.file.req_usize(&self.key(k))
    }

    /// `block_count`, bounded by the tensor count (every layer has tensors), so a
    /// corrupted value fails here instead of sizing huge per-layer tables.
    pub fn n_layer(&self) -> Result<usize> {
        let n = self.usize("block_count")?;
        if n == 0 || n > self.file.tensors.len() {
            return Err(Error::Model(format!("implausible block_count {n}")));
        }
        Ok(n)
    }

    pub fn opt_usize(&self, k: &str) -> Option<usize> {
        self.file.get_u64(&self.key(k)).map(|v| v as usize)
    }

    pub fn f32(&self, k: &str) -> Result<f32> {
        self.opt_f32(k).ok_or_else(|| Error::MissingKey(self.key(k)))
    }

    pub fn opt_f32(&self, k: &str) -> Option<f32> {
        self.file.get_f32(&self.key(k))
    }

    /// A per-layer value that may be stored as a scalar or as an array.
    pub fn per_layer_usize(&self, k: &str, n_layer: usize) -> Result<Vec<usize>> {
        let key = self.key(k);
        let v = self.file.get(&key).ok_or_else(|| Error::MissingKey(key.clone()))?;
        if let Some(a) = v.as_array() {
            if a.len() != n_layer {
                return Err(Error::Model(format!("{key} has {} entries, expected {n_layer}", a.len())));
            }
            a.iter()
                .map(|x| x.as_u64().map(|x| x as usize).ok_or_else(|| Error::Model(format!("{key}: non-integer entry"))))
                .collect()
        } else {
            let x = v.as_u64().ok_or_else(|| Error::Model(format!("{key}: not an integer")))? as usize;
            Ok(vec![x; n_layer])
        }
    }

    pub fn per_layer_bool(&self, k: &str, n_layer: usize) -> Option<Vec<bool>> {
        let a = self.file.get(&self.key(k))?.as_array()?;
        if a.len() != n_layer {
            return None;
        }
        a.iter().map(|x| x.as_bool()).collect()
    }

    pub fn has(&self, name: &str) -> bool {
        self.file.tensor(name).is_some()
    }

    /// A 2-D weight with GGUF dims [cols, rows].
    pub fn weight(&self, name: &str, rows: usize, cols: usize) -> Result<Weight> {
        let t = self.file.tensor(name).ok_or_else(|| Error::MissingTensor(name.into()))?;
        let mut got = t.dims.clone();
        while got.len() > 1 && got.last() == Some(&1) {
            got.pop();
        }
        let want = if rows == 1 { vec![cols] } else { vec![cols, rows] };
        if got != want {
            return Err(Error::BadShape { name: name.into(), got: t.dims.clone(), expected: want });
        }
        if !t.ty.is_supported() {
            return Err(Error::UnsupportedType { tensor: name.into(), ty: t.ty.name() });
        }
        let keep: Arc<dyn std::any::Any + Send + Sync> = self.file.clone();
        Ok(Weight::new(name.into(), t.ty, rows, cols, self.file.tensor_data(t), keep))
    }

    /// A stacked expert tensor with GGUF dims [cols, rows, n_expert], returned as
    /// one `rows x cols` view per expert. The views share the mmapped bytes.
    pub fn expert_weights(&self, name: &str, n_expert: usize, rows: usize, cols: usize) -> Result<Vec<Weight>> {
        let t = self.file.tensor(name).ok_or_else(|| Error::MissingTensor(name.into()))?;
        let want = vec![cols, rows, n_expert];
        if t.dims != want {
            return Err(Error::BadShape { name: name.into(), got: t.dims.clone(), expected: want });
        }
        if !t.ty.is_supported() {
            return Err(Error::UnsupportedType { tensor: name.into(), ty: t.ty.name() });
        }
        let data = self.file.tensor_data(t);
        let per = t.ty.row_bytes(cols) * rows;
        if per == 0 || data.len() != per * n_expert {
            return Err(Error::BadShape { name: name.into(), got: t.dims.clone(), expected: want });
        }
        let keep: Arc<dyn std::any::Any + Send + Sync> = self.file.clone();
        Ok(data
            .chunks_exact(per)
            .enumerate()
            .map(|(e, bytes)| Weight::new(format!("{name}[{e}]"), t.ty, rows, cols, bytes, keep.clone()))
            .collect())
    }

    /// The `[rows, n_expert]` of a stacked expert tensor, read from its dims.
    pub fn expert_dims(&self, name: &str) -> Result<(usize, usize)> {
        let t = self.file.tensor(name).ok_or_else(|| Error::MissingTensor(name.into()))?;
        match t.dims[..] {
            [_, rows, n] => Ok((rows, n)),
            _ => Err(Error::BadShape { name: name.into(), got: t.dims.clone(), expected: vec![0, 0, 0] }),
        }
    }

    /// The routed (and optional shared) experts of layer `i`, if it has any.
    /// `norm_default` is the family's choice when the file doesn't say whether
    /// to renormalize the selected experts' weights.
    pub fn moe(&self, i: usize, d: usize, norm_default: bool) -> Result<Option<crate::model::Moe>> {
        use crate::model::{Ffn, Gating, Moe, SharedExpert};
        let p = |s: &str| format!("blk.{i}.{s}");
        if !self.has(&p("ffn_gate_inp.weight")) {
            return Ok(None);
        }
        let n_expert = self.usize("expert_count")?;
        let n_used = self.usize("expert_used_count")?;
        if n_expert == 0 || n_used == 0 || n_used > n_expert || n_expert > 4096 {
            return Err(Error::Model(format!("layer {i}: {n_used} of {n_expert} experts is not a valid MoE")));
        }
        let (n_ff, ne) = self.expert_dims(&p("ffn_up_exps.weight"))?;
        if ne != n_expert {
            return Err(Error::Model(format!("layer {i}: expert tensors hold {ne} experts, metadata says {n_expert}")));
        }
        let gating = match self.opt_usize("expert_gating_func") {
            None => Gating::Softmax,
            Some(v) => Gating::from_gguf(v as u64)
                .ok_or_else(|| Error::Model(format!("unsupported expert gating function {v}")))?,
        };
        let norm_weights = self.file.get(&self.key("expert_weights_norm")).and_then(|v| v.as_bool()).unwrap_or(norm_default);
        let shared = if self.has(&p("ffn_up_shexp.weight")) {
            let t = self.file.tensor(&p("ffn_up_shexp.weight")).ok_or_else(|| Error::MissingTensor(p("ffn_up_shexp.weight")))?;
            let ff = *t.dims.get(1).ok_or_else(|| Error::Model(format!("layer {i}: 1-D shared expert")))?;
            Some(SharedExpert {
                ffn: Ffn {
                    gate: self.weight(&p("ffn_gate_shexp.weight"), ff, d)?,
                    up: self.weight(&p("ffn_up_shexp.weight"), ff, d)?,
                    down: self.weight(&p("ffn_down_shexp.weight"), d, ff)?,
                },
                gate: self.opt_weight(&p("ffn_gate_inp_shexp.weight"), 1, d)?,
            })
        } else {
            None
        };
        Ok(Some(Moe {
            router: self.weight(&p("ffn_gate_inp.weight"), n_expert, d)?,
            gate: self.expert_weights(&p("ffn_gate_exps.weight"), n_expert, n_ff, d)?,
            up: self.expert_weights(&p("ffn_up_exps.weight"), n_expert, n_ff, d)?,
            down: self.expert_weights(&p("ffn_down_exps.weight"), n_expert, d, n_ff)?,
            n_used,
            gating,
            norm_weights,
            weights_scale: self.opt_f32("expert_weights_scale").unwrap_or(1.0),
            selection_bias: self.opt_vector(&p("exp_probs_b.bias"), n_expert)?,
            shared,
        }))
    }

    pub fn opt_weight(&self, name: &str, rows: usize, cols: usize) -> Result<Option<Weight>> {
        if self.has(name) { self.weight(name, rows, cols).map(Some) } else { Ok(None) }
    }

    /// A tensor of `len` elements read into f32 (norm weights, biases, small kernels).
    pub fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        let t = self.file.tensor(name).ok_or_else(|| Error::MissingTensor(name.into()))?;
        if t.n_elements() != len {
            return Err(Error::BadShape { name: name.into(), got: t.dims.clone(), expected: vec![len] });
        }
        if !t.ty.is_supported() || t.dims[0] % t.ty.block_size() != 0 {
            return Err(Error::UnsupportedType { tensor: name.into(), ty: t.ty.name() });
        }
        let mut out = vec![0f32; len];
        let data = self.file.tensor_data(t);
        let rb = t.ty.row_bytes(t.dims[0]);
        for (src, dst) in data.chunks_exact(rb).zip(out.chunks_exact_mut(t.dims[0])) {
            dequantize_row(t.ty, src, dst);
        }
        if out.iter().any(|v| !v.is_finite()) && t.ty != GgmlType::F32 {
            return Err(Error::Model(format!("tensor '{name}' contains non-finite values")));
        }
        Ok(out)
    }

    pub fn opt_vector(&self, name: &str, len: usize) -> Result<Option<Vec<f32>>> {
        if self.has(name) { self.vector(name, len).map(Some) } else { Ok(None) }
    }

    pub fn sampling_defaults(&self) -> SamplingDefaults {
        let f = self.file;
        SamplingDefaults {
            temperature: f.get_f32("general.sampling.temp"),
            top_k: f.get_u64("general.sampling.top_k").map(|v| v as usize),
            top_p: f.get_f32("general.sampling.top_p"),
            min_p: f.get_f32("general.sampling.min_p"),
            repeat_penalty: f.get_f32("general.sampling.penalty_repeat"),
        }
    }

    pub fn name(&self) -> String {
        self.file.get_str("general.name").unwrap_or(self.arch).to_string()
    }
}
