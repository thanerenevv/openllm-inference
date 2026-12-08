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
