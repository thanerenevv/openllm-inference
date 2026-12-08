//! CPU mixture-of-experts FFN.
//!
//! Tokens are grouped by expert, so each expert's weights are read once per
//! forward call however many tokens chose it. Assignments are laid out
//! expert-major: expert `e` owns rows `off[e]..off[e + 1]` of the hidden and
//! output buffers. That keeps an expert's rows contiguous for GEMM and gives
//! the dot-product path long runs of tokens to reuse each weight row for.
//!
//! All gate/up projections of all selected experts run as **one** parallel job,
//! and all down projections as a second one, instead of one job per expert:
//! decode with 8 active experts would otherwise pay for 24 thread-pool round
//! trips per layer.

use std::ops::Range;

use super::{CpuBackend, lock};
use crate::backend::Backend;
use crate::backend::kernels::{dot_fn, dot_float};
use crate::backend::pool::SyncPtr;
use crate::backend::simd;
use crate::model::Moe;
use crate::quant::{ActFormat, quantize_act};
use crate::tensor::Weight;

#[derive(Default)]
pub(super) struct MoeScratch {
    logits: Vec<f32>,
    probs: Vec<f32>,
    /// Per (token, slot): chosen expert and its weight.
    ids: Vec<u32>,
    wts: Vec<f32>,
    /// Expert-major assignment table: `off[e]..off[e+1]` belong to expert `e`.
    off: Vec<usize>,
    /// For each assignment row: the token it came from.
    tok: Vec<u32>,
    /// For each (token, slot): its assignment row.
    row_of: Vec<u32>,
    /// 0..n_assign, for jobs whose input rows are their own assignment rows.
    iota: Vec<u32>,
    hg: Vec<f32>,
    hu: Vec<f32>,
    y: Vec<f32>,
    /// Gathered token rows for experts that take the GEMM path.
    gx: Vec<f32>,
    /// Row offsets of the jobs in one gathered matmul.
    job_off: Vec<usize>,
}

/// One weight applied to a subset of the input rows. Output row `out_row0 + i`
/// (stride `w.rows`) receives `W · x[rows_in[i]]`.
struct GatherJob<'a> {
    w: &'a Weight,
    rows_in: &'a [u32],
    out: SyncPtr<f32>,
    out_row0: usize,
}

fn grow<T: Clone + Default>(v: &mut Vec<T>, n: usize) {
    if v.len() < n {
        v.resize(n, T::default());
    }
}

impl CpuBackend {
    pub(super) fn moe_ffn_impl(&self, moe: &Moe, x: &[f32], n_tok: usize, out: &mut [f32]) {
        let d = moe.router.cols;
        let ne = moe.n_expert();
        let k = moe.n_used;
        let ff = moe.n_ff();
        let na = n_tok * k;
        assert!(x.len() >= n_tok * d && out.len() >= n_tok * d, "moe buffers too small");

        let mut guard = lock(&self.moe);
        let sc = &mut *guard;
        grow(&mut sc.logits, n_tok * ne);
        grow(&mut sc.probs, ne);
        grow(&mut sc.ids, na);
        grow(&mut sc.wts, na);
        grow(&mut sc.tok, na);
        grow(&mut sc.row_of, na);
        grow(&mut sc.hg, na * ff);
        grow(&mut sc.hu, na * ff);
        grow(&mut sc.y, na * d);
        if sc.iota.len() < na {
            sc.iota = (0..na as u32).collect();
        }
        sc.off.clear();
        sc.off.resize(ne + 1, 0);

        // 1. Router and top-k selection.
        self.matmul(&moe.router, x, n_tok, &mut sc.logits[..n_tok * ne]);
        for t in 0..n_tok {
            moe.route(
                &sc.logits[t * ne..(t + 1) * ne],
                &mut sc.probs[..ne],
                &mut sc.ids[t * k..(t + 1) * k],
                &mut sc.wts[t * k..(t + 1) * k],
            );
        }

        // 2. Counting sort of the assignments by expert.
        for &e in &sc.ids[..na] {
            sc.off[e as usize + 1] += 1;
        }
        for e in 0..ne {
            sc.off[e + 1] += sc.off[e];
        }
        {
            let mut fill = sc.off.clone();
            for (a, &e) in sc.ids[..na].iter().enumerate() {
                let r = fill[e as usize];
                fill[e as usize] += 1;
                sc.tok[r] = (a / k) as u32;
                sc.row_of[a] = r as u32;
            }
        }

        // An expert with enough tokens is compute-bound: use the GEMM path for it.
        let use_gemm = |cnt: usize| self.gemm_min_tokens > 0 && cnt >= self.gemm_min_tokens;

        // 3. gate and up projections.
        let hg = SyncPtr(sc.hg.as_mut_ptr());
        let hu = SyncPtr(sc.hu.as_mut_ptr());
        for e in 0..ne {
            let r = sc.off[e]..sc.off[e + 1];
            if !use_gemm(r.len()) {
                continue;
            }
            grow(&mut sc.gx, r.len() * d);
            for (i, &t) in sc.tok[r.clone()].iter().enumerate() {
                let t = t as usize;
                sc.gx[i * d..(i + 1) * d].copy_from_slice(&x[t * d..(t + 1) * d]);
            }
            let gx = &sc.gx[..r.len() * d];
            self.matmul_gemm(&moe.gate[e], gx, r.len(), &mut sc.hg[r.start * ff..r.end * ff]);
            self.matmul_gemm(&moe.up[e], gx, r.len(), &mut sc.hu[r.start * ff..r.end * ff]);
        }
        let mut jobs: Vec<GatherJob> = Vec::new();
        for e in 0..ne {
            let r = sc.off[e]..sc.off[e + 1];
            if r.is_empty() || use_gemm(r.len()) {
                continue;
            }
            let rows_in = &sc.tok[r.clone()];
            jobs.push(GatherJob { w: &moe.gate[e], rows_in, out: hg, out_row0: r.start });
            jobs.push(GatherJob { w: &moe.up[e], rows_in, out: hu, out_row0: r.start });
        }
        self.run_gathered(&jobs, x, n_tok, d, &mut sc.job_off);
        drop(jobs);

        // 4. SwiGLU over every assignment row.
        for (g, u) in sc.hg[..na * ff].iter_mut().zip(&sc.hu[..na * ff]) {
            *g = simd::silu(*g) * u;
        }

        // 5. down projections, reading each assignment's own hidden row.
        let yp = SyncPtr(sc.y.as_mut_ptr());
        for e in 0..ne {
            let r = sc.off[e]..sc.off[e + 1];
            if use_gemm(r.len()) {
                self.matmul_gemm(&moe.down[e], &sc.hg[r.start * ff..r.end * ff], r.len(), &mut sc.y[r.start * d..r.end * d]);
            }
        }
        let mut jobs: Vec<GatherJob> = Vec::new();
        for e in 0..ne {
            let r = sc.off[e]..sc.off[e + 1];
            if r.is_empty() || use_gemm(r.len()) {
                continue;
            }
            jobs.push(GatherJob { w: &moe.down[e], rows_in: &sc.iota[r.clone()], out: yp, out_row0: r.start });
        }
        self.run_gathered(&jobs, &sc.hg[..na * ff], na, ff, &mut sc.job_off);
        drop(jobs);

        // 6. Weighted sum, in slot order per token.
        for t in 0..n_tok {
            let o = &mut out[t * d..(t + 1) * d];
            for j in 0..k {
                let a = t * k + j;
                let r = sc.row_of[a] as usize;
                let (w, y) = (sc.wts[a], &sc.y[r * d..(r + 1) * d]);
                if j == 0 {
                    for (o, &y) in o.iter_mut().zip(y) {
                        *o = w * y;
                    }
                } else {
                    for (o, &y) in o.iter_mut().zip(y) {
                        *o += w * y;
                    }
                }
            }
        }
    }

    /// Run several gathered matmuls over the same input matrix `x`
    /// (`n_rows x cols`) as one parallel job over all their weight rows.
    fn run_gathered(&self, jobs: &[GatherJob], x: &[f32], n_rows: usize, cols: usize, job_off: &mut Vec<usize>) {
        if jobs.is_empty() {
            return;
        }
        // Quantize the input once per activation format the weights need.
        let fmts = [ActFormat::Q8_32, ActFormat::Q8K];
        let slot = |f: ActFormat| match f {
            ActFormat::F32 => None,
            ActFormat::Q8_32 => Some(0),
            ActFormat::Q8K => Some(1),
        };
        let mut need = [false; 2];
        for j in jobs {
            assert!(j.w.cols == cols, "gathered matmul width mismatch for {}", j.w.name);
            if let Some(i) = slot(j.w.ty.act_format()) {
                need[i] = true;
            }
        }
        let ab = [fmts[0].row_bytes(cols), fmts[1].row_bytes(cols)];
        let base = [0, if need[0] { n_rows * ab[0] } else { 0 }];
        let total_bytes = base[1] + if need[1] { n_rows * ab[1] } else { 0 };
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
                let q = |r: Range<usize>| {
                    for t in r {
                        // SAFETY: rows are disjoint.
                        let dst = unsafe { std::slice::from_raw_parts_mut(ap.get().add(base[i] + t * ab[i]), ab[i]) };
                        quantize_act(fmts[i], &x[t * cols..(t + 1) * cols], dst);
                    }
                };
                if n_rows >= 8 { self.par_for(n_rows, 4, &q) } else { q(0..n_rows) }
            }
        }
        let act = &act[..total_bytes];

        job_off.clear();
        job_off.push(0);
        let mut work_items = 0usize;
        for j in jobs {
            job_off.push(job_off.last().copied().unwrap_or(0) + j.w.rows);
            work_items += j.w.rows * j.rows_in.len();
        }
        let total = *job_off.last().unwrap_or(&0);
        let offs = &job_off[..];
        let work = |r: Range<usize>| {
            let mut g = r.start;
            while g < r.end {
                // The job holding global row g.
                let ji = offs.partition_point(|&o| o <= g) - 1;
                let job = &jobs[ji];
                let seg_end = r.end.min(offs[ji + 1]);
                let (lo, hi) = (g - offs[ji], seg_end - offs[ji]);
                let w = job.w;
                let stride = w.rows;
                match slot(w.ty.act_format()) {
                    None => {
                        for row in lo..hi {
                            let wr = w.row(row);
                            for (i, &t) in job.rows_in.iter().enumerate() {
                                let t = t as usize;
                                let v = dot_float(w.ty, wr, &x[t * cols..(t + 1) * cols]);
                                // SAFETY: each (output row, weight row) pair is written by exactly one thread.
                                unsafe { *job.out.get().add((job.out_row0 + i) * stride + row) = v };
                            }
                        }
                    }
                    Some(f) => {
                        let dot = dot_fn(w.ty);
                        for row in lo..hi {
                            let wr = w.row(row);
                            for (i, &t) in job.rows_in.iter().enumerate() {
                                let t = t as usize;
                                let at = &act[base[f] + t * ab[f]..base[f] + (t + 1) * ab[f]];
                                let v = dot(wr, at, cols);
                                // SAFETY: as above.
                                unsafe { *job.out.get().add((job.out_row0 + i) * stride + row) = v };
                            }
                        }
                    }
                }
                g = seg_end;
            }
        };
        let nt = self.pool.n_threads();
        let chunk = (total / (nt * 8)).clamp(4, 64);
        if work_items < 64 { work(0..total) } else { self.par_for(total, chunk, &work) }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use crate::backend::Backend;
    use crate::backend::cpu::CpuBackend;
    use crate::model::{Gating, Moe};
    use crate::quant::GgmlType;
    use crate::tensor::Weight;

    fn rnd(seed: &mut u64, n: usize) -> Vec<f32> {
        (0..n)
            .map(|_| {
                *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.5
            })
            .collect()
    }

    fn f32_weight(name: &str, rows: usize, cols: usize, v: &[f32]) -> Weight {
        let bytes: Vec<u8> = v.iter().flat_map(|x| x.to_le_bytes()).collect();
        let keep: Arc<Vec<u8>> = Arc::new(bytes);
        let data: &[u8] = &keep;
        // SAFETY of the view: `keep` owns the bytes and is stored in the Weight.
        let data = unsafe { std::slice::from_raw_parts(data.as_ptr(), data.len()) };
        Weight::new(name.into(), GgmlType::F32, rows, cols, data, keep)
    }

    /// Q8_0-quantize `v` (rows of `cols`), returning the weight and the
    /// dequantized values the reference should use.
    fn q8_weight(name: &str, rows: usize, cols: usize, v: &[f32]) -> (Weight, Vec<f32>) {
        let mut bytes = Vec::new();
        for blk in v.chunks(32) {
            let amax = blk.iter().fold(0f32, |m, x| m.max(x.abs()));
            let sc = half::f16::from_f32(amax / 127.0);
            let inv = if sc.to_f32() > 0.0 { 1.0 / sc.to_f32() } else { 0.0 };
            bytes.extend(sc.to_bits().to_le_bytes());
            bytes.extend(blk.iter().map(|x| (x * inv).round().clamp(-127.0, 127.0) as i8 as u8));
        }
        let mut deq = vec![0f32; v.len()];
        let rb = GgmlType::Q8_0.row_bytes(cols);
        for (src, dst) in bytes.chunks(rb).zip(deq.chunks_mut(cols)) {
            crate::quant::dequantize_row(GgmlType::Q8_0, src, dst);
        }
        let keep: Arc<Vec<u8>> = Arc::new(bytes);
        let data = unsafe { std::slice::from_raw_parts(keep.as_ptr(), keep.len()) };
        (Weight::new(name.into(), GgmlType::Q8_0, rows, cols, data, keep), deq)
    }

    #[test]
    fn quantized_experts_match_reference() {
        let (d, ff, ne, k) = (64, 32, 5, 3);
        let mut seed = 5u64;
        let router = rnd(&mut seed, ne * d);
        let raw: Vec<_> = (0..ne).map(|_| (rnd(&mut seed, ff * d), rnd(&mut seed, ff * d), rnd(&mut seed, d * ff))).collect();
        let q: Vec<_> = raw
            .iter()
            .map(|(g, u, dn)| (q8_weight("g", ff, d, g), q8_weight("u", ff, d, u), q8_weight("d", d, ff, dn)))
            .collect();
        let mats: Vec<_> = q.iter().map(|(g, u, dn)| (g.1.clone(), u.1.clone(), dn.1.clone())).collect();
        let moe = Moe {
            router: f32_weight("router", ne, d, &router),
            gate: q.iter().map(|m| m.0.0.clone()).collect(),
            up: q.iter().map(|m| m.1.0.clone()).collect(),
            down: q.iter().map(|m| m.2.0.clone()).collect(),
            n_used: k,
            gating: Gating::Softmax,
            norm_weights: true,
            weights_scale: 1.0,
            selection_bias: None,
            shared: None,
        };
        for n in [1usize, 9] {
            let x = rnd(&mut seed, n * d);
            let want = reference(&moe, &mats, &router, &x, d, ff);
            let b = CpuBackend::new(2);
            let mut got = vec![0f32; n * d];
            b.moe_ffn(&moe, &x, n, &mut got);
            let scale = want.iter().fold(0f32, |m, v| m.max(v.abs()));
            for (a, w) in got.iter().zip(&want) {
                // Activations are quantized to 8 bits inside the kernel.
                assert!((a - w).abs() < 0.02 * scale, "n={n}: {a} vs {w}");
            }
        }
    }

    /// Plain per-token reference: route, run each chosen expert, sum.
    fn reference(moe: &Moe, mats: &[(Vec<f32>, Vec<f32>, Vec<f32>)], router: &[f32], x: &[f32], d: usize, ff: usize) -> Vec<f32> {
        let ne = moe.n_expert();
        let k = moe.n_used;
        let n = x.len() / d;
        let mut out = vec![0f32; n * d];
        for t in 0..n {
            let xt = &x[t * d..(t + 1) * d];
            let logits: Vec<f32> = (0..ne).map(|e| (0..d).map(|c| router[e * d + c] * xt[c]).sum()).collect();
            let (mut probs, mut ids, mut w) = (vec![0f32; ne], vec![0u32; k], vec![0f32; k]);
            moe.route(&logits, &mut probs, &mut ids, &mut w);
            for j in 0..k {
                let (g, u, dn) = &mats[ids[j] as usize];
                let h: Vec<f32> = (0..ff)
                    .map(|r| {
                        let a: f32 = (0..d).map(|c| g[r * d + c] * xt[c]).sum();
                        let b: f32 = (0..d).map(|c| u[r * d + c] * xt[c]).sum();
                        a / (1.0 + (-a).exp()) * b
                    })
                    .collect();
                for r in 0..d {
                    out[t * d + r] += w[j] * (0..ff).map(|c| dn[r * ff + c] * h[c]).sum::<f32>();
                }
            }
        }
        out
    }

    #[test]
    fn grouped_moe_matches_per_token_reference() {
        let (d, ff, ne, k) = (32, 24, 6, 2);
        let mut seed = 11u64;
        let router = rnd(&mut seed, ne * d);
        let mats: Vec<_> = (0..ne).map(|_| (rnd(&mut seed, ff * d), rnd(&mut seed, ff * d), rnd(&mut seed, d * ff))).collect();
        for (gating, bias, norm) in [(Gating::Softmax, false, true), (Gating::Sigmoid, true, true), (Gating::Softmax, false, false)] {
            let moe = Moe {
                router: f32_weight("router", ne, d, &router),
                gate: mats.iter().map(|m| f32_weight("g", ff, d, &m.0)).collect(),
                up: mats.iter().map(|m| f32_weight("u", ff, d, &m.1)).collect(),
                down: mats.iter().map(|m| f32_weight("d", d, ff, &m.2)).collect(),
                n_used: k,
                gating,
                norm_weights: norm,
                weights_scale: 1.0,
                selection_bias: bias.then(|| (0..ne).map(|e| e as f32 * 0.05).collect()),
                shared: None,
            };
            for n in [1usize, 3, 17] {
                let x = rnd(&mut seed, n * d);
                let want = reference(&moe, &mats, &router, &x, d, ff);
                // gemm_min_tokens 2 sends busy experts down the GEMM path (Accelerate
                // on macOS, a scalar fallback elsewhere) while others use dot products.
                for (threads, gemm_min) in [(1, 0), (3, 0), (2, 2)] {
                    let mut b = CpuBackend::new(threads);
                    b.gemm_min_tokens = gemm_min;
                    let mut got = vec![0f32; n * d];
                    b.moe_ffn(&moe, &x, n, &mut got);
                    for (i, (a, w)) in got.iter().zip(&want).enumerate() {
                        assert!((a - w).abs() < 1e-4, "{gating:?} n={n} threads={threads} gemm={gemm_min} [{i}]: {a} vs {w}");
                    }
                }
            }
        }
    }

    #[test]
    fn routing_picks_top_k_and_normalizes() {
        let w = f32_weight("r", 4, 1, &[0.0; 4]);
        let moe = Moe {
            router: w.clone(),
            gate: vec![w.clone(); 4],
            up: vec![w.clone(); 4],
            down: vec![w; 4],
            n_used: 2,
            gating: Gating::Softmax,
            norm_weights: true,
            weights_scale: 1.0,
            selection_bias: None,
            shared: None,
        };
        let (mut p, mut ids, mut wt) = ([0f32; 4], [0u32; 2], [0f32; 2]);
        moe.route(&[0.5, 2.0, -1.0, 1.0], &mut p, &mut ids, &mut wt);
        assert_eq!(ids, [1, 3]);
        assert!((wt[0] + wt[1] - 1.0).abs() < 1e-6 && wt[0] > wt[1]);
        // Ties keep the lower expert id first.
        moe.route(&[1.0, 1.0, 1.0, 1.0], &mut p, &mut ids, &mut wt);
        assert_eq!(ids, [0, 1]);
    }
}
