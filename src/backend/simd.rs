//! Small f32 vector helpers with NEON paths (aarch64) and scalar fallbacks.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

#[inline]
pub fn dot(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: NEON is always present on aarch64; all loads are within `n`.
    unsafe {
        let (pa, pb) = (a.as_ptr(), b.as_ptr());
        let mut acc = [vdupq_n_f32(0.0); 4];
        let mut i = 0;
        while i + 16 <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            acc[1] = vfmaq_f32(acc[1], vld1q_f32(pa.add(i + 4)), vld1q_f32(pb.add(i + 4)));
            acc[2] = vfmaq_f32(acc[2], vld1q_f32(pa.add(i + 8)), vld1q_f32(pb.add(i + 8)));
            acc[3] = vfmaq_f32(acc[3], vld1q_f32(pa.add(i + 12)), vld1q_f32(pb.add(i + 12)));
            i += 16;
        }
        while i + 4 <= n {
            acc[0] = vfmaq_f32(acc[0], vld1q_f32(pa.add(i)), vld1q_f32(pb.add(i)));
            i += 4;
        }
        let mut s = vaddvq_f32(vaddq_f32(vaddq_f32(acc[0], acc[1]), vaddq_f32(acc[2], acc[3])));
        while i < n {
            s += a[i] * b[i];
            i += 1;
        }
        s
    }
    #[cfg(not(target_arch = "aarch64"))]
    {
        a[..n].iter().zip(&b[..n]).map(|(x, y)| x * y).sum()
    }
}

/// `y += alpha * x`
#[inline]
pub fn axpy(alpha: f32, x: &[f32], y: &mut [f32]) {
    let n = x.len().min(y.len());
    #[cfg(target_arch = "aarch64")]
    // SAFETY: as above.
    unsafe {
        let va = vdupq_n_f32(alpha);
        let (px, py) = (x.as_ptr(), y.as_mut_ptr());
        let mut i = 0;
        while i + 4 <= n {
            vst1q_f32(py.add(i), vfmaq_f32(vld1q_f32(py.add(i)), vld1q_f32(px.add(i)), va));
            i += 4;
        }
        while i < n {
            y[i] += alpha * x[i];
            i += 1;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for i in 0..n {
        y[i] += alpha * x[i];
    }
}

#[inline]
pub fn sum_sq(x: &[f32]) -> f32 {
    dot(x, x)
}

#[inline]
pub fn scale(x: &mut [f32], s: f32) {
    for v in x {
        *v *= s;
    }
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

/// Convert 8 f16 values (raw bits) to two f32x4 vectors with `fcvtl`/`fcvtl2`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
unsafe fn f16x8_to_f32(p: *const u16) -> (float32x4_t, float32x4_t) {
    unsafe {
        let h = vld1q_u16(p);
        let lo: float32x4_t;
        let hi: float32x4_t;
        std::arch::asm!(
            "fcvtl {lo:v}.4s, {h:v}.4h",
            "fcvtl2 {hi:v}.4s, {h:v}.8h",
            h = in(vreg) h,
            lo = out(vreg) lo,
            hi = out(vreg) hi,
            options(pure, nomem, nostack)
        );
        (lo, hi)
    }
}

/// `out[g] = dot(qs[g*stride..][..n], k)` for `g < out.len()` (at most 8), where `k`
/// holds f16 bits. Each chunk of `k` is converted once and reused for every query.
#[inline]
pub fn dot_f16_multi(qs: &[f32], stride: usize, k: &[half::f16], out: &mut [f32]) {
    let n = k.len();
    let g = out.len();
    assert!(g <= 8 && n % 8 == 0 && qs.len() >= (g.max(1) - 1) * stride + n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above; loads stay within `n` per row.
    unsafe {
        let kp = k.as_ptr() as *const u16;
        let qp = qs.as_ptr();
        let mut acc = [vdupq_n_f32(0.0); 8];
        let mut i = 0;
        while i < n {
            let (k0, k1) = f16x8_to_f32(kp.add(i));
            for gi in 0..g {
                let q = qp.add(gi * stride + i);
                acc[gi] = vfmaq_f32(vfmaq_f32(acc[gi], vld1q_f32(q), k0), vld1q_f32(q.add(4)), k1);
            }
            i += 8;
        }
        for gi in 0..g {
            out[gi] = vaddvq_f32(acc[gi]);
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for gi in 0..g {
        out[gi] = (0..n).map(|i| qs[gi * stride + i] * k[i].to_f32()).sum();
    }
}

/// `acc[g*stride..][..n] += alpha[g] * v` for each g, with `v` in f16.
#[inline]
pub fn axpy_f16_multi(alpha: &[f32], v: &[half::f16], acc: &mut [f32], stride: usize) {
    let n = v.len();
    let g = alpha.len();
    assert!(n % 8 == 0 && acc.len() >= (g.max(1) - 1) * stride + n);
    #[cfg(target_arch = "aarch64")]
    // SAFETY: bounds asserted above.
    unsafe {
        let vp = v.as_ptr() as *const u16;
        let ap = acc.as_mut_ptr();
        let mut i = 0;
        while i < n {
            let (v0, v1) = f16x8_to_f32(vp.add(i));
            for gi in 0..g {
                let a = ap.add(gi * stride + i);
                vst1q_f32(a, vfmaq_n_f32(vld1q_f32(a), v0, alpha[gi]));
                vst1q_f32(a.add(4), vfmaq_n_f32(vld1q_f32(a.add(4)), v1, alpha[gi]));
            }
            i += 8;
        }
    }
    #[cfg(not(target_arch = "aarch64"))]
    for gi in 0..g {
        for i in 0..n {
            acc[gi * stride + i] += alpha[gi] * v[i].to_f32();
        }
    }
}

/// Dot product of an F32/F16/BF16 weight row (raw little-endian bytes) with
/// f32 activations. `x.len()` must be a multiple of 8.
#[cfg(target_arch = "aarch64")]
pub fn dot_float_neon(ty: crate::quant::GgmlType, w: &[u8], x: &[f32]) -> f32 {
    use crate::quant::GgmlType;
    let n = x.len();
    let esz = if ty == GgmlType::F32 { 4 } else { 2 };
    assert!(n % 8 == 0 && w.len() >= n * esz);
    // SAFETY: bounds asserted above; unaligned NEON loads.
    unsafe {
        let xp = x.as_ptr();
        let mut a0 = vdupq_n_f32(0.0);
        let mut a1 = vdupq_n_f32(0.0);
        let mut i = 0;
        match ty {
            GgmlType::F32 => {
                let wp = w.as_ptr() as *const f32;
                while i < n {
                    a0 = vfmaq_f32(a0, vld1q_f32(wp.add(i)), vld1q_f32(xp.add(i)));
                    a1 = vfmaq_f32(a1, vld1q_f32(wp.add(i + 4)), vld1q_f32(xp.add(i + 4)));
                    i += 8;
                }
            }
            GgmlType::F16 => {
                let wp = w.as_ptr() as *const u16;
                while i < n {
                    let (lo, hi) = f16x8_to_f32(wp.add(i));
                    a0 = vfmaq_f32(a0, lo, vld1q_f32(xp.add(i)));
                    a1 = vfmaq_f32(a1, hi, vld1q_f32(xp.add(i + 4)));
                    i += 8;
                }
            }
            GgmlType::BF16 => {
                // bf16 -> f32 is a 16-bit left shift of the bit pattern.
                let wp = w.as_ptr() as *const u16;
                while i < n {
                    let h = vld1q_u16(wp.add(i));
                    let lo = vreinterpretq_f32_u32(vshll_n_u16(vget_low_u16(h), 16));
                    let hi = vreinterpretq_f32_u32(vshll_high_n_u16(h, 16));
                    a0 = vfmaq_f32(a0, lo, vld1q_f32(xp.add(i)));
                    a1 = vfmaq_f32(a1, hi, vld1q_f32(xp.add(i + 4)));
                    i += 8;
                }
            }
            _ => return f32::NAN,
        }
        vaddvq_f32(vaddq_f32(a0, a1))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn f16_kernels_match_scalar() {
        let n = 128;
        let k: Vec<half::f16> = (0..n).map(|i| half::f16::from_f32((i as f32 * 0.37).sin())).collect();
        let qs: Vec<f32> = (0..3 * n).map(|i| (i as f32 * 0.11).cos()).collect();
        let mut out = [0f32; 3];
        dot_f16_multi(&qs, n, &k, &mut out);
        for g in 0..3 {
            let want: f32 = (0..n).map(|i| qs[g * n + i] * k[i].to_f32()).sum();
            assert!((out[g] - want).abs() < 1e-4, "{} vs {}", out[g], want);
        }
        let mut acc = vec![1f32; 3 * n];
        axpy_f16_multi(&[0.5, -1.0, 2.0], &k, &mut acc, n);
        for g in 0..3 {
            for i in 0..n {
                let want = 1.0 + [0.5, -1.0, 2.0][g] * k[i].to_f32();
                assert!((acc[g * n + i] - want).abs() < 1e-5);
            }
        }
    }
}
