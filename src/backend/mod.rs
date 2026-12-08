//! Compute backends. The forward pass is written against this trait only, so a
//! Metal backend can be added without touching model code. Ops are coarse on
//! purpose: a GPU backend can fuse inside them and avoid round-trips.
//!
//! Buffer layout convention: activations are row-major `[n_tok][width]` f32.

pub mod accelerate;
pub mod cpu;
pub mod kernels;
#[cfg(target_arch = "aarch64")]
pub mod neon;
pub mod pool;
pub mod simd;

use crate::kv::{ConvState, KvLayer};
use crate::model::{Attention, Moe, Rope};
use crate::tensor::Weight;

pub trait Backend: Send + Sync {
    fn name(&self) -> String;

    /// `out[t][r] = sum_c W[r][c] * x[t][c]` for `t < n_tok`.
    fn matmul(&self, w: &Weight, x: &[f32], n_tok: usize, out: &mut [f32]);

    /// Several matmuls sharing one input (e.g. q/k/v): lets a backend quantize the
    /// input once and run all of them as a single parallel job.
    fn matmul_multi(&self, ws: &[&Weight], x: &[f32], n_tok: usize, outs: &mut [&mut [f32]]) {
        for (w, o) in ws.iter().zip(outs.iter_mut()) {
            self.matmul(w, x, n_tok, o);
        }
    }

    /// Row-wise RMSNorm over rows of length `dim`: `out = x / rms(x) * weight`.
    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, dim: usize, out: &mut [f32]);

    /// Same, in place.
    fn rmsnorm_inplace(&self, x: &mut [f32], weight: &[f32], eps: f32, dim: usize);

    /// Rotate `x` laid out as `[n_tok][n_head][head_dim]` for positions `pos0..pos0+n_tok`.
    fn rope(&self, x: &mut [f32], n_tok: usize, n_head: usize, head_dim: usize, pos0: usize, rope: &Rope);

    /// Write keys/values `[n_tok][n_head_kv * head_dim]` for positions `pos0..` into the cache.
    fn store_kv(&self, kv: &mut KvLayer, k: &[f32], v: &[f32], n_tok: usize, pos0: usize);

    /// Causal (optionally windowed) GQA attention of `q` `[n_tok][n_head * head_dim]`
    /// against the cache, which must already hold positions `..pos0 + n_tok`.
    fn attention(&self, attn: &Attention, kv: &KvLayer, q: &[f32], n_tok: usize, pos0: usize, out: &mut [f32]);

    /// Gated short convolution: given `bcx` `[n_tok][3 * d]` = [B, C, x],
    /// `out = C * causal_depthwise_conv(B * x)`, updating the rolling state.
    /// Must call `state.record` with the input window so the state can be rewound.
    fn short_conv(
        &self,
        bcx: &[f32],
        state: &mut ConvState,
        kernel: &[f32],
        kernel_len: usize,
        d: usize,
        n_tok: usize,
        out: &mut [f32],
    );

    /// Mixture-of-experts SwiGLU FFN over rows of `x` (`[n_tok][n_embd]`): route
    /// each token to `moe.n_used` experts (`Moe::route`) and write the weighted
    /// sum of their outputs to `out`. A shared expert, if any, is the caller's.
    fn moe_ffn(&self, moe: &Moe, x: &[f32], n_tok: usize, out: &mut [f32]);

    /// `gate = silu(gate) * up`
    fn swiglu(&self, gate: &mut [f32], up: &[f32]);

    /// `x[t][h][:] *= sigmoid(g[t][h])`
    fn head_gate(&self, x: &mut [f32], g: &[f32], n_tok: usize, n_head: usize, head_dim: usize);

    /// `x += y`
    fn add(&self, x: &mut [f32], y: &[f32]);

    /// `x[t][:] += bias` for every row.
    fn add_bias(&self, x: &mut [f32], bias: &[f32]);

    /// Look up embedding rows.
    fn embed(&self, w: &Weight, tokens: &[u32], out: &mut [f32]);
}
