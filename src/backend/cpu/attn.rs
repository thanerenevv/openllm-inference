//! CPU attention.
//!
//! * `attn_split` (decode, short batches): the query heads sharing a KV head are
//!   processed together so each cached key/value is converted from f16 once, and
//!   long contexts are split into segments across threads whose partial softmax
//!   results are merged afterwards ("flash-decoding").
//! * `attn_gemm` (prompt chunks): scores and weighted sums as Accelerate GEMMs.

use half::slice::HalfFloatSliceExt;

use super::{CpuBackend, lock};
use crate::backend::accelerate::{gemm_ab, gemm_abt};
use crate::backend::pool::{SyncPtr, WorkQueue};
use crate::backend::simd;
use crate::kv::KvLayer;
use crate::model::Attention;

/// Positions `[start, end)` that the query at position `p` attends to.
#[inline]
fn key_range(a: &Attention, p: usize) -> (usize, usize) {
    let start = match a.window {
        Some(w) => (p + 1).saturating_sub(w),
        None => 0,
    };
    (start, p + 1)
}

impl CpuBackend {
    pub(super) fn attention_impl(&self, a: &Attention, kv: &KvLayer, q: &[f32], n_tok: usize, pos0: usize, out: &mut [f32]) {
        let fused_ok = a.n_head / a.n_head_kv <= 8 && a.head_dim % 8 == 0;
        if self.gemm_min_tokens > 0 && n_tok >= self.gemm_min_tokens || !fused_ok {
            self.attn_gemm(a, kv, q, n_tok, pos0, out)
        } else {
            self.attn_split(a, kv, q, n_tok, pos0, out)
        }
    }

    fn attn_split(&self, a: &Attention, kv: &KvLayer, q: &[f32], n_tok: usize, pos0: usize, out: &mut [f32]) {
        let (nh, nkv, hd) = (a.n_head, a.n_head_kv, a.head_dim);
        let g = nh / nkv;
        let nt = self.pool.n_threads();
        let max_span = (0..n_tok).map(|t| {
            let (s, e) = key_range(a, pos0 + t);
            e - s
        }).max().unwrap_or(1);
        let base = n_tok * nkv;
        let segs = (4 * nt).div_ceil(base).min(max_span.div_ceil(128)).max(1);
        let seg_max = max_span.div_ceil(segs);
        let items = base * segs;
        let part_len = g * (2 + hd);

        // Scratch: [partials for every item] + per thread [scores g*seg_max | kbuf hd].
        let per_thread = g * seg_max + hd;
        let mut scratch = lock(&self.attn_scratch);
        let need = items * part_len + nt * per_thread;
        if scratch.len() < need {
            scratch.resize(need, 0.0);
        }
        let sp = SyncPtr(scratch.as_mut_ptr());
        let queue = WorkQueue::new(items, 1);

        self.pool.run(&|tid, _| {
            // SAFETY: each thread uses its own scratch region and writes only the
            // partial-result slots of the items it took from the queue.
            let my = unsafe { std::slice::from_raw_parts_mut(sp.get().add(items * part_len + tid * per_thread), per_thread) };
            let (scores, _) = my.split_at_mut(g * seg_max);
            while let Some(r) = queue.next() {
                for item in r {
                    let t = item / (nkv * segs);
                    let kvh = (item / segs) % nkv;
                    let s = item % segs;
                    let part = unsafe { std::slice::from_raw_parts_mut(sp.get().add(item * part_len), part_len) };
                    let (ms, rest) = part.split_at_mut(g);
                    let (ls, accs) = rest.split_at_mut(g);
                    accs.fill(0.0);

                    let (start, end) = key_range(a, pos0 + t);
                    let sl = (end - start).div_ceil(segs);
                    let j0 = (start + s * sl).min(end);
                    let j1 = (j0 + sl).min(end);
                    if j0 >= j1 {
                        ms.fill(f32::NEG_INFINITY);
                        ls.fill(0.0);
                        continue;
                    }
                    let nk = j1 - j0;
                    let qbase = (t * nh + kvh * g) * hd;
                    let qg = &q[qbase..qbase + g * hd];
                    let mut dots = [0f32; 8];
                    for j in 0..nk {
                        let off = kv.slot(j0 + j) * kv.row + kvh * hd;
                        simd::dot_f16_multi(qg, hd, &kv.k[off..off + hd], &mut dots[..g]);
                        for gi in 0..g {
                            scores[gi * seg_max + j] = dots[gi] * a.scale;
                        }
                    }
                    for gi in 0..g {
                        let sc = &mut scores[gi * seg_max..gi * seg_max + nk];
                        let m = sc.iter().fold(f32::NEG_INFINITY, |m, &v| m.max(v));
                        let mut l = 0f32;
                        for v in sc.iter_mut() {
                            *v = (*v - m).exp();
                            l += *v;
                        }
                        ms[gi] = m;
                        ls[gi] = l;
                    }
                    let mut alpha = [0f32; 8];
                    for j in 0..nk {
                        let off = kv.slot(j0 + j) * kv.row + kvh * hd;
                        for gi in 0..g {
                            alpha[gi] = scores[gi * seg_max + j];
                        }
                        simd::axpy_f16_multi(&alpha[..g], &kv.v[off..off + hd], accs, hd);
                    }
                }
            }
        });

        // Merge segments: out = sum_s acc_s * e^(m_s - M) / sum_s l_s * e^(m_s - M).
        let parts = &scratch[..items * part_len];
        for t in 0..n_tok {
            for kvh in 0..nkv {
                for gi in 0..g {
                    let o = &mut out[(t * nh + kvh * g + gi) * hd..(t * nh + kvh * g + gi + 1) * hd];
                    let item0 = (t * nkv + kvh) * segs;
                    let mut mmax = f32::NEG_INFINITY;
                    for s in 0..segs {
                        mmax = mmax.max(parts[(item0 + s) * part_len + gi]);
                    }
                    o.fill(0.0);
                    let mut total = 0f32;
                    for s in 0..segs {
                        let p = &parts[(item0 + s) * part_len..(item0 + s + 1) * part_len];
                        if p[gi] == f32::NEG_INFINITY {
                            continue;
                        }
                        let w = (p[gi] - mmax).exp();
                        total += p[g + gi] * w;
                        simd::axpy(w, &p[2 * g + gi * hd..2 * g + (gi + 1) * hd], o);
                    }
                    simd::scale(o, 1.0 / total);
                }
            }
        }
    }

    fn attn_gemm(&self, a: &Attention, kv: &KvLayer, q: &[f32], n_tok: usize, pos0: usize, out: &mut [f32]) {
        let (nh, nkv, hd) = (a.n_head, a.n_head_kv, a.head_dim);
        let g = nh / nkv;
        let kstart = key_range(a, pos0).0;
        let tk = pos0 + n_tok - kstart;
        let mut buf = lock(&self.attn_big);
        let need = 2 * tk * hd + n_tok * tk;
        if buf.len() < need {
            buf.resize(need, 0.0);
        }
        let (kf, rest) = buf.split_at_mut(tk * hd);
        let (vf, scores) = rest.split_at_mut(tk * hd);
        let scores = &mut scores[..n_tok * tk];

        for kvh in 0..nkv {
            {
                let (kp, vp) = (SyncPtr(kf.as_mut_ptr()), SyncPtr(vf.as_mut_ptr()));
                self.par_for(tk, 256, &|r: std::ops::Range<usize>| {
                    for j in r {
                        let off = kv.slot(kstart + j) * kv.row + kvh * hd;
                        // SAFETY: rows j are disjoint across threads.
                        let (kd, vd) = unsafe {
                            (
                                std::slice::from_raw_parts_mut(kp.get().add(j * hd), hd),
                                std::slice::from_raw_parts_mut(vp.get().add(j * hd), hd),
                            )
                        };
                        kv.k[off..off + hd].convert_to_f32_slice(kd);
                        kv.v[off..off + hd].convert_to_f32_slice(vd);
                    }
                });
            }
            for gi in 0..g {
                let h = kvh * g + gi;
                gemm_abt(n_tok, tk, hd, &q[h * hd..], nh * hd, kf, hd, scores, tk);
                let sp = SyncPtr(scores.as_mut_ptr());
                self.par_for(n_tok, 16, &|r: std::ops::Range<usize>| {
                    for t in r {
                        // SAFETY: score rows are disjoint across threads.
                        let row = unsafe { std::slice::from_raw_parts_mut(sp.get().add(t * tk), tk) };
                        let (s, e) = key_range(a, pos0 + t);
                        let (lo, hi) = (s - kstart, e - kstart);
                        row[..lo].fill(0.0);
                        row[hi..].fill(0.0);
                        let valid = &mut row[lo..hi];
                        let mut m = f32::NEG_INFINITY;
                        for v in valid.iter_mut() {
                            *v *= a.scale;
                            m = m.max(*v);
                        }
                        let mut l = 0f32;
                        for v in valid.iter_mut() {
                            *v = (*v - m).exp();
                            l += *v;
                        }
                        simd::scale(valid, 1.0 / l);
                    }
                });
                gemm_ab(n_tok, hd, tk, scores, tk, vf, hd, &mut out[h * hd..], nh * hd);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::*;
    use crate::backend::Backend;
    use crate::model::{Rope, RopeStyle};
    use crate::quant::GgmlType;
    use crate::tensor::Weight;

    fn dummy_weight() -> Weight {
        let data: Arc<Vec<u8>> = Arc::new(vec![0u8; 4]);
        let keep: Arc<dyn std::any::Any + Send + Sync> = data.clone();
        Weight::new("w".into(), GgmlType::F32, 1, 1, &data[..], keep)
    }

    fn attn(nh: usize, nkv: usize, hd: usize, window: Option<usize>) -> Attention {
        Attention {
            wq: dummy_weight(),
            wk: dummy_weight(),
            wv: dummy_weight(),
            wo: dummy_weight(),
            bq: None,
            bk: None,
            bv: None,
            q_norm: None,
            k_norm: None,
            gate: None,
            n_head: nh,
            n_head_kv: nkv,
            head_dim: hd,
            rope: Rope::new(RopeStyle::Neox, hd, 10000.0, None).unwrap(),
            window,
            scale: 1.0 / (hd as f32).sqrt(),
        }
    }

    /// Straightforward attention over all stored positions (f16-rounded K/V).
    fn naive(a: &Attention, ks: &[Vec<f32>], vs: &[Vec<f32>], q: &[f32], n_tok: usize, pos0: usize) -> Vec<f32> {
        let (nh, hd, g) = (a.n_head, a.head_dim, a.n_head / a.n_head_kv);
        let r = |x: f32| half::f16::from_f32(x).to_f32();
        let mut out = vec![0f32; n_tok * nh * hd];
        for t in 0..n_tok {
            let (s, e) = key_range(a, pos0 + t);
            for h in 0..nh {
                let kvh = h / g;
                let qv = &q[(t * nh + h) * hd..(t * nh + h + 1) * hd];
                let sc: Vec<f32> = (s..e)
                    .map(|j| (0..hd).map(|d| qv[d] * r(ks[j][kvh * hd + d])).sum::<f32>() * a.scale)
                    .collect();
                let m = sc.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let z: f32 = sc.iter().map(|v| (v - m).exp()).sum();
                for (i, j) in (s..e).enumerate() {
                    let p = (sc[i] - m).exp() / z;
                    for d in 0..hd {
                        out[(t * nh + h) * hd + d] += p * r(vs[j][kvh * hd + d]);
                    }
                }
            }
        }
        out
    }

    #[test]
    fn split_and_gemm_match_naive() {
        let mut seed = 7u64;
        let mut rnd = || {
            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((seed >> 33) as f32 / (1u64 << 31) as f32) * 2.0 - 1.0
        };
        let (nh, nkv, hd) = (8, 2, 16);
        let chunk = 40;
        for window in [None, Some(5), Some(64)] {
            for gemm_min in [0usize, 32] {
                let mut be = CpuBackend::new(4);
                be.gemm_min_tokens = gemm_min;
                let a = attn(nh, nkv, hd, window);
                let ctx = 200;
                let cap = window.map(|w| (w + chunk).min(ctx)).unwrap_or(ctx);
                let row = nkv * hd;
                let mut kv = KvLayer {
                    k: vec![half::f16::ZERO; cap * row],
                    v: vec![half::f16::ZERO; cap * row],
                    capacity: cap,
                    row,
                };
                let (mut ks, mut vs) = (Vec::new(), Vec::new());
                let mut pos = 0;
                // Feed chunks of varying size: exercises ring wraparound and both paths.
                for n in [chunk, 1, 3, chunk, 1, chunk, 7, 1] {
                    let k: Vec<f32> = (0..n * row).map(|_| rnd()).collect();
                    let v: Vec<f32> = (0..n * row).map(|_| rnd()).collect();
                    let q: Vec<f32> = (0..n * nh * hd).map(|_| rnd()).collect();
                    for t in 0..n {
                        ks.push(k[t * row..(t + 1) * row].to_vec());
                        vs.push(v[t * row..(t + 1) * row].to_vec());
                    }
                    be.store_kv(&mut kv, &k, &v, n, pos);
                    let mut out = vec![0f32; n * nh * hd];
                    be.attention(&a, &kv, &q, n, pos, &mut out);
                    let want = naive(&a, &ks, &vs, &q, n, pos);
                    for (i, (x, y)) in out.iter().zip(&want).enumerate() {
                        assert!(
                            (x - y).abs() < 1e-4,
                            "window {window:?} gemm_min {gemm_min} pos {pos} n {n} idx {i}: {x} vs {y}"
                        );
                    }
                    pos += n;
                }
            }
        }
    }
}
