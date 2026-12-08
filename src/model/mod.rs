//! Model-agnostic decoder definition. A model is a list of layers built from
//! shared blocks (attention, short convolution, gated FFN, RMSNorm). Each
//! family file under `families/` only reads hyperparameters and maps tensor
//! names onto these blocks; it contains no math.

pub mod families;
pub mod loader;

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::tensor::Weight;

pub use loader::Loader;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RopeStyle {
    /// Rotate pairs (x[i], x[i + n_rot/2]) — "rotate_half" / NEOX.
    Neox,
    /// Rotate adjacent pairs (x[2i], x[2i+1]) — original GPT-J / llama.cpp "normal".
    Interleaved,
}

#[derive(Clone, Debug)]
pub struct Rope {
    pub style: RopeStyle,
    /// Number of rotated dimensions (the rest pass through unchanged).
    pub n_rot: usize,
    /// One inverse frequency per rotated pair (length n_rot / 2), with any
    /// frequency factors already applied.
    pub inv_freq: Vec<f32>,
}

impl Rope {
    pub fn new(style: RopeStyle, n_rot: usize, theta: f32, freq_factors: Option<&[f32]>) -> Result<Rope> {
        if n_rot % 2 != 0 || n_rot == 0 {
            return Err(Error::Model(format!("bad rotary dimension count {n_rot}")));
        }
        let half = n_rot / 2;
        if let Some(ff) = freq_factors {
            if ff.len() != half {
                return Err(Error::Model(format!("rope frequency factors have {} entries, expected {half}", ff.len())));
            }
        }
        let inv_freq = (0..half)
            .map(|i| {
                let f = (theta as f64).powf(-2.0 * i as f64 / n_rot as f64);
                let factor = freq_factors.map(|ff| ff[i] as f64).unwrap_or(1.0);
                (f / factor) as f32
            })
            .collect();
        Ok(Rope { style, n_rot, inv_freq })
    }
}

#[derive(Debug)]
pub struct Attention {
    pub wq: Weight,
    pub wk: Weight,
    pub wv: Weight,
    pub wo: Weight,
    pub bq: Option<Vec<f32>>,
    pub bk: Option<Vec<f32>>,
    pub bv: Option<Vec<f32>>,
    /// Per-head RMSNorm on queries/keys (applied before RoPE).
    pub q_norm: Option<Vec<f32>>,
    pub k_norm: Option<Vec<f32>>,
    /// Optional per-head sigmoid output gate: rows = n_head.
    pub gate: Option<Weight>,
    pub n_head: usize,
    pub n_head_kv: usize,
    pub head_dim: usize,
    pub rope: Rope,
    /// Sliding window size in tokens (including the current one), if any.
    pub window: Option<usize>,
    pub scale: f32,
}

#[derive(Debug)]
pub struct ShortConv {
    /// Projects to 3 * n_embd: [B, C, x].
    pub in_proj: Weight,
    pub out_proj: Weight,
    /// Depthwise kernel, `n_embd x kernel_len`, row-major by channel.
    pub kernel: Vec<f32>,
    pub kernel_len: usize,
}

#[derive(Debug)]
pub enum Mixer {
    Attention(Attention),
    ShortConv(ShortConv),
}

#[derive(Debug)]
pub struct Ffn {
    pub gate: Weight,
    pub up: Weight,
    pub down: Weight,
}

/// How router logits become expert probabilities.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Gating {
    /// Softmax over all experts (Mixtral, Qwen MoE).
    Softmax,
    /// Independent sigmoid per expert (LFM2-MoE, DeepSeek-V3 style).
    Sigmoid,
}

impl Gating {
    /// From GGUF `expert_gating_func` (llama.cpp numbering: 1 softmax, 2 sigmoid).
    pub fn from_gguf(v: u64) -> Option<Gating> {
        match v {
            1 => Some(Gating::Softmax),
            2 => Some(Gating::Sigmoid),
            _ => None,
        }
    }
}

/// An always-on expert next to the routed ones (Qwen2-MoE). Its output is
/// scaled by `sigmoid(gate · x)` when a gate is present.
#[derive(Debug)]
pub struct SharedExpert {
    pub ffn: Ffn,
    /// One row of `n_embd`.
    pub gate: Option<Weight>,
}

/// Mixture-of-experts feed-forward: a router picks `n_used` of the experts
/// per token, and their SwiGLU outputs are summed with the routing weights.
#[derive(Debug)]
pub struct Moe {
    /// `n_expert x n_embd` router.
    pub router: Weight,
    /// Per-expert views into the stacked `*_exps` tensors (no copies).
    pub gate: Vec<Weight>,
    pub up: Vec<Weight>,
    pub down: Vec<Weight>,
    pub n_used: usize,
    pub gating: Gating,
    /// Renormalize the selected experts' weights to sum to 1.
    pub norm_weights: bool,
    /// Multiply the final routing weights by this (1.0 = none).
    pub weights_scale: f32,
    /// Added to the probabilities for choosing experts only, not for weighting them.
    pub selection_bias: Option<Vec<f32>>,
    pub shared: Option<SharedExpert>,
}

impl Moe {
    pub fn n_expert(&self) -> usize {
        self.gate.len()
    }

    pub fn n_ff(&self) -> usize {
        self.up.first().map(|w| w.rows).unwrap_or(0)
    }

    /// Pick experts for one token from its router logits. Writes `n_used` expert
    /// ids and their weights; `probs` is scratch of length `n_expert`.
    /// Matches llama.cpp's `build_moe_ffn`.
    pub fn route(&self, logits: &[f32], probs: &mut [f32], ids: &mut [u32], weights: &mut [f32]) {
        let ne = self.n_expert();
        let k = self.n_used;
        debug_assert!(logits.len() >= ne && probs.len() >= ne && ids.len() >= k && weights.len() >= k);
        match self.gating {
            Gating::Softmax => {
                let m = logits[..ne].iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                let mut sum = 0f32;
                for (p, &l) in probs[..ne].iter_mut().zip(logits) {
                    *p = (l - m).exp();
                    sum += *p;
                }
                for p in &mut probs[..ne] {
                    *p /= sum;
                }
            }
            Gating::Sigmoid => {
                for (p, &l) in probs[..ne].iter_mut().zip(logits) {
                    *p = 1.0 / (1.0 + (-l).exp());
                }
            }
        }
        // Top-k by (biased) score; ties go to the lower expert id. k is small, so
        // a partial insertion sort beats sorting all experts.
        let score = |e: usize| probs[e] + self.selection_bias.as_ref().map_or(0.0, |b| b[e]);
        let mut n = 0;
        for e in 0..ne {
            let s = score(e);
            if s.is_nan() {
                continue;
            }
            if n == k && s <= score(ids[k - 1] as usize) {
                continue;
            }
            let mut i = n.min(k - 1);
            if n < k {
                n += 1;
            }
            while i > 0 && score(ids[i - 1] as usize) < s {
                ids[i] = ids[i - 1];
                i -= 1;
            }
            ids[i] = e as u32;
        }
        // Fewer than k usable scores only happens with NaN logits; fill deterministically
        // so callers never read stale ids (the NaN shows up in the output and is caught).
        for i in n..k {
            ids[i] = i as u32;
        }
        let mut sum = 0f32;
        for i in 0..k {
            weights[i] = probs[ids[i] as usize];
            sum += weights[i];
        }
        let mut scale = if self.weights_scale != 0.0 { self.weights_scale } else { 1.0 };
        if self.norm_weights {
            // llama.cpp clamps the sum to the smallest normal f16 to avoid dividing by 0.
            scale /= sum.max(6.103_515_6e-5);
        }
        if scale != 1.0 {
            for w in &mut weights[..k] {
                *w *= scale;
            }
        }
    }
}

#[derive(Debug)]
pub enum FeedForward {
    Dense(Ffn),
    Moe(Moe),
}

impl FeedForward {
    /// Widest intermediate activation the engine must hold for this block.
    pub fn max_width(&self) -> usize {
        match self {
            FeedForward::Dense(f) => f.up.rows,
            FeedForward::Moe(m) => m.shared.as_ref().map_or(0, |s| s.ffn.up.rows),
        }
    }
}

#[derive(Debug)]
pub struct Layer {
    pub norm: Vec<f32>,
    pub mixer: Mixer,
    pub post_mixer_norm: Option<Vec<f32>>,
    pub ffn_norm: Vec<f32>,
    pub ffn: FeedForward,
    pub post_ffn_norm: Option<Vec<f32>>,
}

/// Default sampling values carried by the model file (general.sampling.*).
#[derive(Clone, Debug, Default)]
pub struct SamplingDefaults {
    pub temperature: Option<f32>,
    pub top_k: Option<usize>,
    pub top_p: Option<f32>,
    pub min_p: Option<f32>,
    pub repeat_penalty: Option<f32>,
}

pub struct Model {
    pub arch: String,
    pub name: String,
    pub n_embd: usize,
    pub n_vocab: usize,
    pub n_ctx_train: usize,
    pub norm_eps: f32,
    pub tok_embd: Weight,
    pub output_norm: Vec<f32>,
    pub output: Weight,
    pub layers: Vec<Layer>,
    pub sampling: SamplingDefaults,
    pub file: Arc<GgufFile>,
}

impl Model {
    /// Load a model, picking the family from `general.architecture`.
    pub fn load(file: Arc<GgufFile>) -> Result<Model> {
        let arch = file.architecture()?.to_string();
        let model = families::build(&arch, &file)?;
        model.validate()?;
        Ok(model)
    }

    pub fn max_ffn(&self) -> usize {
        self.layers.iter().map(|l| l.ffn.max_width()).max().unwrap_or(0)
    }

    pub fn is_moe(&self) -> bool {
        self.layers.iter().any(|l| matches!(l.ffn, FeedForward::Moe(_)))
    }

    pub fn weight_bytes(&self) -> usize {
        self.file.file_size()
    }

    /// Cross-check every block's shapes against each other so a bad file fails at
    /// load time instead of producing garbage (or out-of-bounds slices) later.
    fn validate(&self) -> Result<()> {
        let d = self.n_embd;
        let bad = |what: String| Err(Error::Model(what));
        if self.tok_embd.cols != d || self.output.cols != d || self.output_norm.len() != d {
            return bad("embedding/output sizes disagree with n_embd".into());
        }
        if self.output.rows != self.n_vocab || self.tok_embd.rows != self.n_vocab {
            return bad("vocabulary sizes disagree".into());
        }
        for (i, l) in self.layers.iter().enumerate() {
            if l.norm.len() != d || l.ffn_norm.len() != d {
                return bad(format!("layer {i}: norm size mismatch"));
            }
            for n in [&l.post_mixer_norm, &l.post_ffn_norm].into_iter().flatten() {
                if n.len() != d {
                    return bad(format!("layer {i}: post-norm size mismatch"));
                }
            }
            let ffn_ok = |f: &Ffn| {
                f.gate.cols == d && f.up.cols == d && f.gate.rows == f.up.rows && f.down.cols == f.up.rows && f.down.rows == d
            };
            match &l.ffn {
                FeedForward::Dense(f) => {
                    if !ffn_ok(f) {
                        return bad(format!("layer {i}: FFN shapes are inconsistent"));
                    }
                }
                FeedForward::Moe(m) => {
                    let ne = m.n_expert();
                    if ne == 0 || m.up.len() != ne || m.down.len() != ne {
                        return bad(format!("layer {i}: expert tensors disagree on the expert count"));
                    }
                    if m.n_used == 0 || m.n_used > ne {
                        return bad(format!("layer {i}: {} experts used out of {ne}", m.n_used));
                    }
                    if m.router.rows != ne || m.router.cols != d {
                        return bad(format!("layer {i}: router shape mismatch"));
                    }
                    let ff = m.n_ff();
                    for e in 0..ne {
                        let f = (&m.gate[e], &m.up[e], &m.down[e]);
                        if f.0.cols != d || f.1.cols != d || f.0.rows != ff || f.1.rows != ff || f.2.cols != ff || f.2.rows != d {
                            return bad(format!("layer {i}: expert {e} shapes are inconsistent"));
                        }
                    }
                    if m.selection_bias.as_ref().is_some_and(|b| b.len() != ne) {
                        return bad(format!("layer {i}: expert bias size mismatch"));
                    }
                    if !m.weights_scale.is_finite() {
                        return bad(format!("layer {i}: bad expert weight scale"));
                    }
                    if let Some(s) = &m.shared {
                        if !ffn_ok(&s.ffn) || s.gate.as_ref().is_some_and(|g| g.rows != 1 || g.cols != d) {
                            return bad(format!("layer {i}: shared expert shapes are inconsistent"));
                        }
                    }
                }
            }
            match &l.mixer {
                Mixer::Attention(a) => {
                    let (hq, hkv, hd) = (a.n_head, a.n_head_kv, a.head_dim);
                    if hq == 0 || hkv == 0 || hq % hkv != 0 || hd == 0 {
                        return bad(format!("layer {i}: bad head counts {hq}/{hkv}"));
                    }
                    if a.wq.rows != hq * hd || a.wk.rows != hkv * hd || a.wv.rows != hkv * hd {
                        return bad(format!("layer {i}: q/k/v projection sizes mismatch"));
                    }
                    if a.wq.cols != d || a.wk.cols != d || a.wv.cols != d || a.wo.cols != hq * hd || a.wo.rows != d {
                        return bad(format!("layer {i}: attention projection sizes mismatch"));
                    }
                    if a.rope.n_rot > hd {
                        return bad(format!("layer {i}: rotary dims exceed head size"));
                    }
                    for (b, n) in [(&a.bq, hq * hd), (&a.bk, hkv * hd), (&a.bv, hkv * hd)] {
                        if b.as_ref().is_some_and(|b| b.len() != n) {
                            return bad(format!("layer {i}: attention bias size mismatch"));
                        }
                    }
                    for n in [&a.q_norm, &a.k_norm].into_iter().flatten() {
                        if n.len() != hd {
                            return bad(format!("layer {i}: q/k norm size mismatch"));
                        }
                    }
                    if let Some(g) = &a.gate {
                        if g.rows != hq || g.cols != d {
                            return bad(format!("layer {i}: attention gate shape mismatch"));
                        }
                    }
                    if a.window == Some(0) {
                        return bad(format!("layer {i}: sliding window of 0"));
                    }
                }
                Mixer::ShortConv(c) => {
                    if c.in_proj.cols != d || c.in_proj.rows != 3 * d || c.out_proj.cols != d || c.out_proj.rows != d {
                        return bad(format!("layer {i}: short-conv projection shapes mismatch"));
                    }
                    if c.kernel_len < 1 || c.kernel.len() != d * c.kernel_len {
                        return bad(format!("layer {i}: short-conv kernel shape mismatch"));
                    }
                }
            }
        }
        Ok(())
    }

    pub fn describe(&self) -> String {
        let mut n_attn = 0;
        let mut n_swa = 0;
        let mut n_conv = 0;
        for l in &self.layers {
            match &l.mixer {
                Mixer::Attention(a) if a.window.is_some() => n_swa += 1,
                Mixer::Attention(_) => n_attn += 1,
                Mixer::ShortConv(_) => n_conv += 1,
            }
        }
        let moe = self.layers.iter().find_map(|l| match &l.ffn {
            FeedForward::Moe(m) => Some(m),
            _ => None,
        });
        let n_moe = self.layers.iter().filter(|l| matches!(l.ffn, FeedForward::Moe(_))).count();
        let moe = match moe {
            Some(m) => format!(
                ", MoE in {n_moe} layers: {} of {} experts{} (expert ffn {})",
                m.n_used,
                m.n_expert(),
                if m.shared.is_some() { " + shared" } else { "" },
                m.n_ff()
            ),
            None => String::new(),
        };
        format!(
            "{} ({}): {} layers [{} attention, {} sliding-window, {} short-conv], d={}, vocab={}{}",
            self.name,
            self.arch,
            self.layers.len(),
            n_attn,
            n_swa,
            n_conv,
            self.n_embd,
            self.n_vocab,
            moe
        )
    }
}
