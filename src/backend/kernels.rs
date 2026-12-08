//! Dot-product kernels: one weight row (GGML block format) against one
//! activation row. `dot_fn` picks the fastest implementation available;
//! the scalar versions in `quant.rs` are the reference they're tested against.

use half::{bf16, f16};

use crate::quant::{GgmlType, vec_dot_ref};

/// (weight row bytes, quantized activation row bytes, n elements) -> dot product
pub type DotFn = fn(&[u8], &[u8], usize) -> f32;

pub fn dot_fn(ty: GgmlType) -> DotFn {
    #[cfg(target_arch = "aarch64")]
    if let Some(f) = super::neon::dot_fn(ty) {
        return f;
    }
    match ty {
        GgmlType::Q4_0 => |w, a, n| vec_dot_ref(GgmlType::Q4_0, w, a, n),
        GgmlType::Q4_1 => |w, a, n| vec_dot_ref(GgmlType::Q4_1, w, a, n),
        GgmlType::Q5_0 => |w, a, n| vec_dot_ref(GgmlType::Q5_0, w, a, n),
        GgmlType::Q5_1 => |w, a, n| vec_dot_ref(GgmlType::Q5_1, w, a, n),
        GgmlType::Q8_0 => |w, a, n| vec_dot_ref(GgmlType::Q8_0, w, a, n),
        GgmlType::Q4K => |w, a, n| vec_dot_ref(GgmlType::Q4K, w, a, n),
        GgmlType::Q5K => |w, a, n| vec_dot_ref(GgmlType::Q5K, w, a, n),
        GgmlType::Q6K => |w, a, n| vec_dot_ref(GgmlType::Q6K, w, a, n),
        _ => |_, _, _| f32::NAN,
    }
}

/// Dot product of a float-typed weight row (F32/F16/BF16) with f32 activations.
pub fn dot_float(ty: GgmlType, w: &[u8], x: &[f32]) -> f32 {
    #[cfg(target_arch = "aarch64")]
    if x.len() % 8 == 0 {
        return super::simd::dot_float_neon(ty, w, x);
    }
    dot_float_scalar(ty, w, x)
}

pub fn dot_float_scalar(ty: GgmlType, w: &[u8], x: &[f32]) -> f32 {
    const CH: usize = 64;
    let mut buf = [0f32; CH];
    let mut s = 0f32;
    let n = x.len();
    let mut i = 0;
    while i < n {
        let m = CH.min(n - i);
        match ty {
            GgmlType::F32 => {
                for j in 0..m {
                    let o = (i + j) * 4;
                    buf[j] = f32::from_le_bytes([w[o], w[o + 1], w[o + 2], w[o + 3]]);
                }
            }
            GgmlType::F16 => {
                for j in 0..m {
                    let o = (i + j) * 2;
                    buf[j] = f16::from_bits(u16::from_le_bytes([w[o], w[o + 1]])).to_f32();
                }
            }
            GgmlType::BF16 => {
                for j in 0..m {
                    let o = (i + j) * 2;
                    buf[j] = bf16::from_bits(u16::from_le_bytes([w[o], w[o + 1]])).to_f32();
                }
            }
            _ => return f32::NAN,
        }
        s += super::simd::dot(&buf[..m], &x[i..i + m]);
        i += m;
    }
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn float_dots_match_scalar() {
        let n = 520;
        let x: Vec<f32> = (0..n).map(|i| ((i * 7 % 13) as f32 - 6.0) / 3.0).collect();
        let vals: Vec<f32> = (0..n).map(|i| ((i * 5 % 11) as f32 - 5.0) / 4.0).collect();
        let f32b: Vec<u8> = vals.iter().flat_map(|v| v.to_le_bytes()).collect();
        let f16b: Vec<u8> = vals.iter().flat_map(|v| f16::from_f32(*v).to_bits().to_le_bytes()).collect();
        let bf16b: Vec<u8> = vals.iter().flat_map(|v| bf16::from_f32(*v).to_bits().to_le_bytes()).collect();
        for (ty, b) in [(GgmlType::F32, &f32b), (GgmlType::F16, &f16b), (GgmlType::BF16, &bf16b)] {
            let (a, r) = (dot_float(ty, b, &x), dot_float_scalar(ty, b, &x));
            assert!((a - r).abs() < 1e-3, "{ty:?}: {a} vs {r}");
        }
    }
}
