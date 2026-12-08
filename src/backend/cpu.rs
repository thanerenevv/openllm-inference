//! CPU backend: quantized matmuls on the mmapped weights, multithreaded over
//! output rows, plus attention, RoPE, short conv and elementwise ops.

mod attn;
mod moe;

use std::sync::Mutex;

use half::slice::HalfFloatSliceExt;

use super::kernels::{dot_fn, dot_float};
use super::pool::{SyncPtr, ThreadPool, WorkQueue};
use super::{Backend, simd};
use crate::kv::{ConvState, KvLayer};
use crate::model::{Attention, Moe, Rope, RopeStyle};
use crate::quant::{ActFormat, quantize_act};
use crate::tensor::Weight;

pub struct CpuBackend {
    pool: ThreadPool,
    /// Quantized activations for the current matmul.
    act: Mutex<Vec<u8>>,
    /// Per-thread scratch for attention scores and key conversion.
    attn_scratch: Mutex<Vec<f32>>,
    conv_scratch: Mutex<Vec<f32>>,
    /// Converted keys/values and scores for GEMM attention.
    attn_big: Mutex<Vec<f32>>,
    /// Dequantized weight block for the GEMM prefill path.
    wbuf: Mutex<Vec<f32>>,
    /// Routing tables and expert activations for MoE layers.
    moe: Mutex<moe::MoeScratch>,
    /// Use Accelerate SGEMM when a matmul covers at least this many tokens (0 = never).
    pub gemm_min_tokens: usize,
}

/// Below this much work (rows * tokens) a matmul runs single-threaded rather
/// than paying the fan-out cost.
const MIN_PARALLEL_ROWS: usize = 64;

/// Most weights one `matmul_multi` call can take.
const MAX_MULTI: usize = 8;

impl CpuBackend {
    pub fn new(n_threads: usize) -> CpuBackend {
        CpuBackend {
            pool: ThreadPool::new(n_threads),
            act: Mutex::new(Vec::new()),
            attn_scratch: Mutex::new(Vec::new()),
            conv_scratch: Mutex::new(Vec::new()),
            wbuf: Mutex::new(Vec::new()),
            attn_big: Mutex::new(Vec::new()),
            moe: Mutex::new(moe::MoeScratch::default()),
            gemm_min_tokens: if super::accelerate::AVAILABLE { 32 } else { 0 },
        }
    }

    /// Prompt-sized matmul: dequantize blocks of weight rows to f32 (in parallel)
    /// and hand each block to Accelerate's SGEMM.
    fn matmul_gemm(&self, w: &Weight, x: &[f32], n_tok: usize, out: &mut [f32]) {
        let (rows, cols) = (w.rows, w.cols);
        // ~8 MB of f32 weights per block keeps the buffer cache-friendly.
        // At least 16 rows per block, but never more than the matrix has (MoE routers
        // and shared-expert gates can have fewer than 16 rows).
        let block = ((8 << 20) / (cols * 4)).max(16).min(rows);
        let mut wbuf = lock(&self.wbuf);
        if wbuf.len() < block * cols {
            wbuf.resize(block * cols, 0.0);
        }
        let mut r0 = 0;
        while r0 < rows {
            let rb = block.min(rows - r0);
            let bp = SyncPtr(wbuf.as_mut_ptr());
            self.par_for(rb, 8, &|r: std::ops::Range<usize>| {
                for i in r {
                    // SAFETY: each row of the buffer is written by one thread.
                    let dst = unsafe { std::slice::from_raw_parts_mut(bp.get().add(i * cols), cols) };
                    crate::quant::dequantize_row(w.ty, w.row(r0 + i), dst);
                }
            });
            super::accelerate::gemm_abt(n_tok, rb, cols, x, cols, &wbuf[..rb * cols], cols, &mut out[r0..], rows);
            r0 += rb;
        }
    }

    pub fn n_threads(&self) -> usize {
        self.pool.n_threads()
    }

    /// Run `f(range)` over `0..n` split into chunks, on all threads.
    fn par_for(&self, n: usize, chunk: usize, f: &(dyn Fn(std::ops::Range<usize>) + Sync)) {
        if n <= chunk || self.pool.n_threads() == 1 {
            f(0..n);
            return;
        }
        let q = WorkQueue::new(n, chunk);
        self.pool.run(&|_, _| {
            while let Some(r) = q.next() {
                f(r);
            }
        });
    }
}

fn lock<T>(m: &Mutex<T>) -> std::sync::MutexGuard<'_, T> {
    m.lock().unwrap_or_else(|e| e.into_inner())
}

impl Backend for CpuBackend {
    fn name(&self) -> String {
        format!("cpu ({} threads)", self.pool.n_threads())
    }

    fn matmul(&self, w: &Weight, x: &[f32], n_tok: usize, out: &mut [f32]) {
        self.matmul_multi(&[w], x, n_tok, &mut [out]);
    }

    fn matmul_multi(&self, ws: &[&Weight], x: &[f32], n_tok: usize, outs: &mut [&mut [f32]]) {
        let k = ws.len();
        assert!(k > 0 && k <= MAX_MULTI && outs.len() == k, "matmul_multi takes 1..={MAX_MULTI} weights");
        let cols = ws[0].cols;
        for (w, o) in ws.iter().zip(outs.iter()) {
            assert!(w.cols == cols, "matmul_multi weights must share the input width");
            assert!(x.len() >= n_tok * cols && o.len() >= n_tok * w.rows, "matmul buffer too small for {}", w.name);
        }
        if self.gemm_min_tokens > 0 && n_tok >= self.gemm_min_tokens {
            for (w, o) in ws.iter().zip(outs.iter_mut()) {
                self.matmul_gemm(w, x, n_tok, o);
            }
            return;
        }

        // Quantize the input once per activation format the weights need.
        let fmt_slot = |f: ActFormat| match f {
            ActFormat::F32 => None,
            ActFormat::Q8_32 => Some(0),
            ActFormat::Q8K => Some(1),
        };
        let fmts = [ActFormat::Q8_32, ActFormat::Q8K];
        let mut need = [false; 2];
        for w in ws {
            if let Some(i) = fmt_slot(w.ty.act_format()) {
                need[i] = true;
            }
        }
        let ab = [fmts[0].row_bytes(cols), fmts[1].row_bytes(cols)];
        let base = [0, if need[0] { n_tok * ab[0] } else { 0 }];
        let total_bytes = base[1] + if need[1] { n_tok * ab[1] } else { 0 };
        let mut act = lock(&self.act);
        if act.len() < total_bytes {
            act.resize(total_bytes, 0);
        }
        {
            let ap = SyncPtr(act.as_mut_ptr());
            for i in 0..2 {
                if !need[i] {
                    continue;
                }
                let q = |r: std::ops::Range<usize>| {
                    for t in r {
                        // SAFETY: token rows are disjoint.
                        let dst = unsafe { std::slice::from_raw_parts_mut(ap.get().add(base[i] + t * ab[i]), ab[i]) };
                        quantize_act(fmts[i], &x[t * cols..(t + 1) * cols], dst);
                    }
                };
                if n_tok >= 8 { self.par_for(n_tok, 4, &q) } else { q(0..n_tok) }
            }
        }
        let act = &act[..total_bytes];

        // One parallel job over the concatenated rows of all weights.
        let mut offs = [0usize; MAX_MULTI + 1];
        let mut outp = [SyncPtr(std::ptr::null_mut::<f32>()); MAX_MULTI];
        for i in 0..k {
            offs[i + 1] = offs[i] + ws[i].rows;
            outp[i] = SyncPtr(outs[i].as_mut_ptr());
        }
        let total = offs[k];
        let nt = self.pool.n_threads();
        // Aim for several chunks per thread so faster cores pick up the slack.
        let chunk = (total / (nt * 8)).clamp(4, 64);
        let work = |r: std::ops::Range<usize>| {
            let mut g = r.start;
            while g < r.end {
                let i = (0..k).find(|&i| g < offs[i + 1]).unwrap_or(k - 1);
                let seg_end = r.end.min(offs[i + 1]);
                let w = ws[i];
                let rows = w.rows;
                let op = outp[i];
                let (lo, hi) = (g - offs[i], seg_end - offs[i]);
                match fmt_slot(w.ty.act_format()) {
                    None => {
                        for t in 0..n_tok {
                            let xt = &x[t * cols..(t + 1) * cols];
                            for row in lo..hi {
                                let v = dot_float(w.ty, w.row(row), xt);
                                // SAFETY: each (t, row) of each output is written by exactly one thread.
                                unsafe { *op.get().add(t * rows + row) = v };
                            }
                        }
                    }
                    Some(f) => {
                        let dot = dot_fn(w.ty);
                        for t in 0..n_tok {
                            let at = &act[base[f] + t * ab[f]..base[f] + (t + 1) * ab[f]];
                            for row in lo..hi {
                                let v = dot(w.row(row), at, cols);
                                // SAFETY: as above.
                                unsafe { *op.get().add(t * rows + row) = v };
                            }
                        }
                    }
                }
                g = seg_end;
            }
        };
        if total * n_tok < MIN_PARALLEL_ROWS { work(0..total) } else { self.par_for(total, chunk, &work) }
    }

    fn rmsnorm(&self, x: &[f32], weight: &[f32], eps: f32, dim: usize, out: &mut [f32]) {
        for (xr, or) in x.chunks_exact(dim).zip(out.chunks_exact_mut(dim)) {
            let s = 1.0 / (simd::sum_sq(xr) / dim as f32 + eps).sqrt();
            for i in 0..dim {
                or[i] = xr[i] * s * weight[i];
            }
        }
    }

    fn rmsnorm_inplace(&self, x: &mut [f32], weight: &[f32], eps: f32, dim: usize) {
        for xr in x.chunks_exact_mut(dim) {
            let s = 1.0 / (simd::sum_sq(xr) / dim as f32 + eps).sqrt();
            for i in 0..dim {
                xr[i] = xr[i] * s * weight[i];
            }
        }
    }

    fn rope(&self, x: &mut [f32], n_tok: usize, n_head: usize, head_dim: usize, pos0: usize, rope: &Rope) {
        let half = rope.n_rot / 2;
        let mut cs = vec![(0f32, 0f32); half];
        for t in 0..n_tok {
            let p = (pos0 + t) as f32;
            for i in 0..half {
                let (s, c) = (p * rope.inv_freq[i]).sin_cos();
                cs[i] = (c, s);
            }
            for h in 0..n_head {
                let v = &mut x[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim];
                match rope.style {
                    RopeStyle::Neox => {
                        for i in 0..half {
                            let (c, s) = cs[i];
                            let (a, b) = (v[i], v[i + half]);
                            v[i] = a * c - b * s;
                            v[i + half] = b * c + a * s;
                        }
                    }
                    RopeStyle::Interleaved => {
                        for i in 0..half {
                            let (c, s) = cs[i];
                            let (a, b) = (v[2 * i], v[2 * i + 1]);
                            v[2 * i] = a * c - b * s;
                            v[2 * i + 1] = b * c + a * s;
                        }
                    }
                }
            }
        }
    }

    fn store_kv(&self, kv: &mut KvLayer, k: &[f32], v: &[f32], n_tok: usize, pos0: usize) {
        let row = kv.row;
        for t in 0..n_tok {
            let s = kv.slot(pos0 + t);
            kv.k[s * row..(s + 1) * row].convert_from_f32_slice(&k[t * row..(t + 1) * row]);
            kv.v[s * row..(s + 1) * row].convert_from_f32_slice(&v[t * row..(t + 1) * row]);
        }
    }

    fn attention(&self, a: &Attention, kv: &KvLayer, q: &[f32], n_tok: usize, pos0: usize, out: &mut [f32]) {
        self.attention_impl(a, kv, q, n_tok, pos0, out)
    }

    fn short_conv(
        &self,
        bcx: &[f32],
        state: &mut ConvState,
        kernel: &[f32],
        kl: usize,
        d: usize,
        n_tok: usize,
        out: &mut [f32],
    ) {
        let hist = kl - 1;
        let mut seq = lock(&self.conv_scratch);
        let need = (hist + n_tok) * d;
        if seq.len() < need {
            seq.resize(need, 0.0);
        }
        // seq = [previous inputs..., B*x for each new token]
        seq[..hist * d].copy_from_slice(&state.prev);
        for t in 0..n_tok {
            let row = &bcx[t * 3 * d..(t + 1) * 3 * d];
            let (b, x) = (&row[..d], &row[2 * d..]);
            let dst = &mut seq[(hist + t) * d..(hist + t + 1) * d];
            for c in 0..d {
                dst[c] = b[c] * x[c];
            }
        }
        let seq = &seq[..need];
        state.record(seq, n_tok);
        let outp = SyncPtr(out.as_mut_ptr());
        let work = |r: std::ops::Range<usize>| {
            for t in r {
                let cgate = &bcx[t * 3 * d + d..t * 3 * d + 2 * d];
                // SAFETY: token rows are disjoint.
                let o = unsafe { std::slice::from_raw_parts_mut(outp.get().add(t * d), d) };
                for c in 0..d {
                    let w = &kernel[c * kl..(c + 1) * kl];
                    let mut y = 0f32;
                    for k in 0..kl {
                        y += w[k] * seq[(t + k) * d + c];
                    }
                    o[c] = cgate[c] * y;
                }
            }
        };
        if n_tok >= 8 { self.par_for(n_tok, 4, &work) } else { work(0..n_tok) }
        state.prev.copy_from_slice(&seq[n_tok * d..(n_tok + hist) * d]);
    }

    fn moe_ffn(&self, moe: &Moe, x: &[f32], n_tok: usize, out: &mut [f32]) {
        self.moe_ffn_impl(moe, x, n_tok, out)
    }

    fn swiglu(&self, gate: &mut [f32], up: &[f32]) {
        for (g, u) in gate.iter_mut().zip(up) {
            *g = simd::silu(*g) * u;
        }
    }

    fn head_gate(&self, x: &mut [f32], g: &[f32], n_tok: usize, n_head: usize, head_dim: usize) {
        for t in 0..n_tok {
            for h in 0..n_head {
                let s = simd::sigmoid(g[t * n_head + h]);
                simd::scale(&mut x[(t * n_head + h) * head_dim..(t * n_head + h + 1) * head_dim], s);
            }
        }
    }

    fn add(&self, x: &mut [f32], y: &[f32]) {
        for (a, b) in x.iter_mut().zip(y) {
            *a += b;
        }
    }

    fn add_bias(&self, x: &mut [f32], bias: &[f32]) {
        for row in x.chunks_exact_mut(bias.len()) {
            for (a, b) in row.iter_mut().zip(bias) {
                *a += b;
            }
        }
    }

    fn embed(&self, w: &Weight, tokens: &[u32], out: &mut [f32]) {
        let d = w.cols;
        for (t, &tok) in tokens.iter().enumerate() {
            w.dequant_row(tok as usize, &mut out[t * d..(t + 1) * d]);
        }
    }
}
