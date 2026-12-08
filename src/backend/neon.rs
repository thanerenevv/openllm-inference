//! NEON integer dot-product kernels (Armv8.4 `sdot`). Each one computes exactly
//! what `quant::vec_dot_ref` computes and is tested against it.
//!
//! Activation layouts (see `quant.rs`):
//!   Q8_32: [d: f32][d*sum: f32][32 x i8]                 (40 bytes)
//!   Q8K:   [d: f32][256 x i8][16 x i16 sums of 16]       (292 bytes)

use std::arch::aarch64::*;

use super::kernels::DotFn;
use crate::quant::{GgmlType, Q8_32_BYTES, Q8K_BYTES, kq_scale_min, rd_f16};

pub fn dot_fn(ty: GgmlType) -> Option<DotFn> {
    // dotprod is part of every Apple Silicon core (and of target-cpu=native).
    Some(match ty {
        GgmlType::Q4_0 => dot_q4_0,
        GgmlType::Q8_0 => dot_q8_0,
        GgmlType::Q4K => dot_q4k,
        GgmlType::Q5K => dot_q5k,
        GgmlType::Q6K => dot_q6k,
        _ => return None,
    })
}

#[inline(always)]
unsafe fn rd_f32(p: *const u8) -> f32 {
    unsafe { (p as *const f32).read_unaligned() }
}

#[inline(always)]
unsafe fn sdot(acc: int32x4_t, a: int8x16_t, b: int8x16_t) -> int32x4_t {
    unsafe { vdotq_s32(acc, a, b) }
}

fn dot_q8_0(w: &[u8], a: &[u8], n: usize) -> f32 {
    let nb = n / 32;
    assert!(w.len() >= nb * 34 && a.len() >= nb * Q8_32_BYTES);
    // SAFETY: lengths checked above; all loads are unaligned-safe NEON loads.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        let z = vdupq_n_s32(0);
        for i in 0..nb {
            let wb = w.as_ptr().add(i * 34);
            let ab = a.as_ptr().add(i * Q8_32_BYTES);
            let w0 = vld1q_s8(wb.add(2) as *const i8);
            let w1 = vld1q_s8(wb.add(18) as *const i8);
            let a0 = vld1q_s8(ab.add(8) as *const i8);
            let a1 = vld1q_s8(ab.add(24) as *const i8);
            let p = sdot(sdot(z, w0, a0), w1, a1);
            let scale = rd_f16(w, i * 34) * rd_f32(ab);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), scale);
        }
        vaddvq_f32(acc)
    }
}

fn dot_q4_0(w: &[u8], a: &[u8], n: usize) -> f32 {
    let nb = n / 32;
    assert!(w.len() >= nb * 18 && a.len() >= nb * Q8_32_BYTES);
    // SAFETY: as above.
    unsafe {
        let mut acc = vdupq_n_f32(0.0);
        let z = vdupq_n_s32(0);
        let m4 = vdupq_n_u8(0x0F);
        let s8 = vdupq_n_s8(8);
        for i in 0..nb {
            let wb = w.as_ptr().add(i * 18);
            let ab = a.as_ptr().add(i * Q8_32_BYTES);
            let v = vld1q_u8(wb.add(2));
            let lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(v, m4)), s8);
            let hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(v, 4)), s8);
            let a0 = vld1q_s8(ab.add(8) as *const i8);
            let a1 = vld1q_s8(ab.add(24) as *const i8);
            let p = sdot(sdot(z, lo, a0), hi, a1);
            let scale = rd_f16(w, i * 18) * rd_f32(ab);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(p), scale);
        }
        vaddvq_f32(acc)
    }
}

/// Sum over the 8 sub-blocks of (min_j * sum of activations in sub-block j).
#[inline(always)]
unsafe fn mins_dot(ab: *const u8, mins: &[u8; 8]) -> i32 {
    unsafe {
        let b0 = vld1q_s16(ab.add(260) as *const i16);
        let b1 = vld1q_s16(ab.add(276) as *const i16);
        // pairwise-add adjacent 16-sums into 8 sums of 32
        let s32 = vpaddq_s16(b0, b1);
        let m = vreinterpretq_s16_u16(vmovl_u8(vld1_u8(mins.as_ptr())));
        let p = vaddq_s32(vmull_s16(vget_low_s16(s32), vget_low_s16(m)), vmull_s16(vget_high_s16(s32), vget_high_s16(m)));
        vaddvq_s32(p)
    }
}

#[inline(always)]
fn kq_scales(sc: &[u8]) -> ([u8; 8], [u8; 8]) {
    let mut s = [0u8; 8];
    let mut m = [0u8; 8];
    for j in 0..8 {
        let (a, b) = kq_scale_min(j, sc);
        s[j] = a;
        m[j] = b;
    }
    (s, m)
}

fn dot_q4k(w: &[u8], a: &[u8], n: usize) -> f32 {
    let nb = n / 256;
    assert!(w.len() >= nb * 144 && a.len() >= nb * Q8K_BYTES);
    // SAFETY: as above.
    unsafe {
        let z = vdupq_n_s32(0);
        let m4 = vdupq_n_u8(0x0F);
        let mut sumf = 0f32;
        for i in 0..nb {
            let wb = w.as_ptr().add(i * 144);
            let ab = a.as_ptr().add(i * Q8K_BYTES);
            let ad = rd_f32(ab);
            let d = ad * rd_f16(w, i * 144);
            let dmin = ad * rd_f16(w, i * 144 + 2);
            let (scales, mins) = kq_scales(&w[i * 144 + 4..i * 144 + 16]);
            let msum = mins_dot(ab, &mins);

            let mut q4 = wb.add(16);
            let mut q8 = ab.add(4) as *const i8;
            let mut sumi = 0i32;
            for j in 0..4 {
                let b0 = vld1q_u8(q4);
                let b1 = vld1q_u8(q4.add(16));
                q4 = q4.add(32);
                let lo0 = vreinterpretq_s8_u8(vandq_u8(b0, m4));
                let lo1 = vreinterpretq_s8_u8(vandq_u8(b1, m4));
                let hi0 = vreinterpretq_s8_u8(vshrq_n_u8(b0, 4));
                let hi1 = vreinterpretq_s8_u8(vshrq_n_u8(b1, 4));
                let p1 = sdot(sdot(z, lo0, vld1q_s8(q8)), lo1, vld1q_s8(q8.add(16)));
                let p2 = sdot(sdot(z, hi0, vld1q_s8(q8.add(32))), hi1, vld1q_s8(q8.add(48)));
                q8 = q8.add(64);
                sumi += vaddvq_s32(p1) * scales[2 * j] as i32 + vaddvq_s32(p2) * scales[2 * j + 1] as i32;
            }
            sumf += d * sumi as f32 - dmin * msum as f32;
        }
        sumf
    }
}

fn dot_q5k(w: &[u8], a: &[u8], n: usize) -> f32 {
    let nb = n / 256;
    assert!(w.len() >= nb * 176 && a.len() >= nb * Q8K_BYTES);
    // SAFETY: as above.
    unsafe {
        let z = vdupq_n_s32(0);
        let m4 = vdupq_n_u8(0x0F);
        let one = vdupq_n_u8(1);
        let two = vdupq_n_u8(2);
        let mut sumf = 0f32;
        for i in 0..nb {
            let wb = w.as_ptr().add(i * 176);
            let ab = a.as_ptr().add(i * Q8K_BYTES);
            let ad = rd_f32(ab);
            let d = ad * rd_f16(w, i * 176);
            let dmin = ad * rd_f16(w, i * 176 + 2);
            let (scales, mins) = kq_scales(&w[i * 176 + 4..i * 176 + 16]);
            let msum = mins_dot(ab, &mins);

            let mut qh0 = vld1q_u8(wb.add(16));
            let mut qh1 = vld1q_u8(wb.add(32));
            let mut q5 = wb.add(48);
            let mut q8 = ab.add(4) as *const i8;
            let mut sumi = 0i32;
            for j in 0..4 {
                let b0 = vld1q_u8(q5);
                let b1 = vld1q_u8(q5.add(16));
                q5 = q5.add(32);
                let h0 = vshlq_n_u8(vandq_u8(one, qh0), 4);
                let h1 = vshlq_n_u8(vandq_u8(one, qh1), 4);
                let h2 = vshlq_n_u8(vandq_u8(two, qh0), 3);
                let h3 = vshlq_n_u8(vandq_u8(two, qh1), 3);
                qh0 = vshrq_n_u8(qh0, 2);
                qh1 = vshrq_n_u8(qh1, 2);
                let v0 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b0, m4), h0));
                let v1 = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(b1, m4), h1));
                let v2 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b0, 4), h2));
                let v3 = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(b1, 4), h3));
                let p1 = sdot(sdot(z, v0, vld1q_s8(q8)), v1, vld1q_s8(q8.add(16)));
                let p2 = sdot(sdot(z, v2, vld1q_s8(q8.add(32))), v3, vld1q_s8(q8.add(48)));
                q8 = q8.add(64);
                sumi += vaddvq_s32(p1) * scales[2 * j] as i32 + vaddvq_s32(p2) * scales[2 * j + 1] as i32;
            }
            sumf += d * sumi as f32 - dmin * msum as f32;
        }
        sumf
    }
}

fn dot_q6k(w: &[u8], a: &[u8], n: usize) -> f32 {
    let nb = n / 256;
    assert!(w.len() >= nb * 210 && a.len() >= nb * Q8K_BYTES);
    // SAFETY: as above.
    unsafe {
        let z = vdupq_n_s32(0);
        let m4 = vdupq_n_u8(0x0F);
        let m3 = vdupq_n_u8(3);
        let mut sumf = 0f32;
        for i in 0..nb {
            let wb = w.as_ptr().add(i * 210);
            let ab = a.as_ptr().add(i * Q8K_BYTES);
            let d = rd_f16(w, i * 210 + 208) * rd_f32(ab);
            let sc = wb.add(192) as *const i8;

            // Quants are stored +32; subtract 32 * sum(scale_g * act_sum_g) once.
            let s8 = vld1q_s8(sc);
            let sc_lo = vmovl_s8(vget_low_s8(s8));
            let sc_hi = vmovl_s8(vget_high_s8(s8));
            let bs0 = vld1q_s16(ab.add(260) as *const i16);
            let bs1 = vld1q_s16(ab.add(276) as *const i16);
            let pm = vaddq_s32(
                vaddq_s32(vmull_s16(vget_low_s16(bs0), vget_low_s16(sc_lo)), vmull_s16(vget_high_s16(bs0), vget_high_s16(sc_lo))),
                vaddq_s32(vmull_s16(vget_low_s16(bs1), vget_low_s16(sc_hi)), vmull_s16(vget_high_s16(bs1), vget_high_s16(sc_hi))),
            );
            let isum_mins = vaddvq_s32(pm);

            let mut ql = wb;
            let mut qh = wb.add(128);
            let mut q8 = ab.add(4) as *const i8;
            let mut s = sc;
            let mut isum = 0i32;
            for _ in 0..2 {
                let h0 = vld1q_u8(qh);
                let h1 = vld1q_u8(qh.add(16));
                qh = qh.add(32);
                let l0 = vld1q_u8(ql);
                let l1 = vld1q_u8(ql.add(16));
                let l2 = vld1q_u8(ql.add(32));
                let l3 = vld1q_u8(ql.add(48));
                ql = ql.add(64);

                let v0 = vorrq_u8(vandq_u8(l0, m4), vshlq_n_u8(vandq_u8(h0, m3), 4));
                let v1 = vorrq_u8(vandq_u8(l1, m4), vshlq_n_u8(vandq_u8(h1, m3), 4));
                let v2 = vorrq_u8(vandq_u8(l2, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h0, 2), m3), 4));
                let v3 = vorrq_u8(vandq_u8(l3, m4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h1, 2), m3), 4));
                isum += vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v0), vld1q_s8(q8))) * *s as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v1), vld1q_s8(q8.add(16)))) * *s.add(1) as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v2), vld1q_s8(q8.add(32)))) * *s.add(2) as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v3), vld1q_s8(q8.add(48)))) * *s.add(3) as i32;
                q8 = q8.add(64);

                let v0 = vorrq_u8(vshrq_n_u8(l0, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h0, 4), m3), 4));
                let v1 = vorrq_u8(vshrq_n_u8(l1, 4), vshlq_n_u8(vandq_u8(vshrq_n_u8(h1, 4), m3), 4));
                let v2 = vorrq_u8(vshrq_n_u8(l2, 4), vshlq_n_u8(vshrq_n_u8(h0, 6), 4));
                let v3 = vorrq_u8(vshrq_n_u8(l3, 4), vshlq_n_u8(vshrq_n_u8(h1, 6), 4));
                isum += vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v0), vld1q_s8(q8))) * *s.add(4) as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v1), vld1q_s8(q8.add(16)))) * *s.add(5) as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v2), vld1q_s8(q8.add(32)))) * *s.add(6) as i32
                    + vaddvq_s32(sdot(z, vreinterpretq_s8_u8(v3), vld1q_s8(q8.add(48)))) * *s.add(7) as i32;
                q8 = q8.add(64);
                s = s.add(8);
            }
            sumf += d * (isum - 32 * isum_mins) as f32;
        }
        sumf
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::quant::{ActFormat, quantize_act, vec_dot_ref};

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// Random weight bytes with sane (finite, small) f16 scales at the right offsets.
    fn random_weights(ty: GgmlType, n: usize, seed: &mut u64) -> Vec<u8> {
        let bb = ty.block_bytes();
        let mut w: Vec<u8> = (0..n / ty.block_size() * bb).map(|_| rng(seed) as u8).collect();
        let scale_offsets: &[usize] = match ty {
            GgmlType::Q4_0 | GgmlType::Q8_0 => &[0],
            GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
            GgmlType::Q6K => &[208],
            _ => &[],
        };
        for b in w.chunks_exact_mut(bb) {
            for &o in scale_offsets {
                let v = half::f16::from_f32(((rng(seed) % 1000) as f32 + 1.0) / 50_000.0);
                b[o..o + 2].copy_from_slice(&v.to_bits().to_le_bytes());
            }
        }
        w
    }

    #[test]
    fn neon_matches_reference() {
        let mut seed = 0x1234_5678u64;
        for ty in [GgmlType::Q4_0, GgmlType::Q8_0, GgmlType::Q4K, GgmlType::Q5K, GgmlType::Q6K] {
            for &n in &[256usize, 2048, 7680] {
                for _ in 0..20 {
                    let w = random_weights(ty, n, &mut seed);
                    let x: Vec<f32> = (0..n).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
                    let fmt = ty.act_format();
                    let mut act = vec![0u8; fmt.row_bytes(n)];
                    quantize_act(fmt, &x, &mut act);
                    let r = vec_dot_ref(ty, &w, &act, n);
                    let f = dot_fn(ty).unwrap()(&w, &act, n);
                    let tol = 1e-4 * r.abs().max(1.0);
                    assert!((r - f).abs() <= tol, "{:?} n={n}: ref {r} neon {f}", ty);
                    assert!(fmt != ActFormat::F32);
                }
            }
        }
    }
}
