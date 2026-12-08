//! GGML tensor types: block layouts, scalar dequantization (the reference
//! definitions every fast kernel is tested against), and quantization of
//! activations into the 8-bit formats the integer dot products consume.

use half::{bf16, f16};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GgmlType {
    F32,
    F16,
    BF16,
    Q4_0,
    Q4_1,
    Q5_0,
    Q5_1,
    Q8_0,
    Q4K,
    Q5K,
    Q6K,
    /// Recognized so `info` can show the file, but not computable in v1.
    Other(u32),
}

impl GgmlType {
    pub fn from_id(id: u32) -> Option<GgmlType> {
        Some(match id {
            0 => GgmlType::F32,
            1 => GgmlType::F16,
            2 => GgmlType::Q4_0,
            3 => GgmlType::Q4_1,
            6 => GgmlType::Q5_0,
            7 => GgmlType::Q5_1,
            8 => GgmlType::Q8_0,
            12 => GgmlType::Q4K,
            13 => GgmlType::Q5K,
            14 => GgmlType::Q6K,
            30 => GgmlType::BF16,
            // Known GGML types we can size but not compute. Sizes from ggml.
            9 | 10 | 11 | 15..=29 | 31..=41 => GgmlType::Other(id),
            _ => return None,
        })
    }

    pub fn name(&self) -> String {
        match self {
            GgmlType::F32 => "F32".into(),
            GgmlType::F16 => "F16".into(),
            GgmlType::BF16 => "BF16".into(),
            GgmlType::Q4_0 => "Q4_0".into(),
            GgmlType::Q4_1 => "Q4_1".into(),
            GgmlType::Q5_0 => "Q5_0".into(),
            GgmlType::Q5_1 => "Q5_1".into(),
            GgmlType::Q8_0 => "Q8_0".into(),
            GgmlType::Q4K => "Q4_K".into(),
            GgmlType::Q5K => "Q5_K".into(),
            GgmlType::Q6K => "Q6_K".into(),
            GgmlType::Other(id) => format!("ggml_type_{id}"),
        }
    }

    pub fn is_supported(&self) -> bool {
        !matches!(self, GgmlType::Other(_))
    }

    /// Elements per block.
    pub fn block_size(&self) -> usize {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => 1,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => 32,
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => 256,
            GgmlType::Other(id) => other_layout(*id).0,
        }
    }

    /// Bytes per block.
    pub fn block_bytes(&self) -> usize {
        match self {
            GgmlType::F32 => 4,
            GgmlType::F16 | GgmlType::BF16 => 2,
            GgmlType::Q4_0 => 18,
            GgmlType::Q4_1 => 20,
            GgmlType::Q5_0 => 22,
            GgmlType::Q5_1 => 24,
            GgmlType::Q8_0 => 34,
            GgmlType::Q4K => 144,
            GgmlType::Q5K => 176,
            GgmlType::Q6K => 210,
            GgmlType::Other(id) => other_layout(*id).1,
        }
    }

    pub fn row_bytes(&self, cols: usize) -> usize {
        cols / self.block_size() * self.block_bytes()
    }

    /// Which activation format the integer dot product for this weight type uses.
    pub fn act_format(&self) -> ActFormat {
        match self {
            GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 | GgmlType::Other(_) => ActFormat::F32,
            GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => ActFormat::Q8_32,
            GgmlType::Q4K | GgmlType::Q5K | GgmlType::Q6K => ActFormat::Q8K,
        }
    }
}

/// (block size, block bytes) for GGML types we only need to size.
fn other_layout(id: u32) -> (usize, usize) {
    match id {
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        _ => (1, 1),      // unknown newer types: sized as bytes; never computed
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActFormat {
    F32,
    /// 32-element blocks: f32 scale, f32 (scale * sum of quants), 32 x i8.
    Q8_32,
    /// 256-element blocks: f32 scale, 256 x i8, 16 x i16 partial sums.
    Q8K,
}

pub const Q8_32_BYTES: usize = 40;
pub const Q8K_BYTES: usize = 4 + 256 + 32;

impl ActFormat {
    /// Bytes needed to hold one activation row of `n` elements.
    pub fn row_bytes(&self, n: usize) -> usize {
        match self {
            ActFormat::F32 => n * 4,
            ActFormat::Q8_32 => n / 32 * Q8_32_BYTES,
            ActFormat::Q8K => n / 256 * Q8K_BYTES,
        }
    }
}

#[inline]
pub fn rd_f16(b: &[u8], off: usize) -> f32 {
    f16::from_bits(u16::from_le_bytes([b[off], b[off + 1]])).to_f32()
}

#[inline]
fn rd_f32(b: &[u8], off: usize) -> f32 {
    f32::from_le_bytes([b[off], b[off + 1], b[off + 2], b[off + 3]])
}

/// Unpack the 6-bit scales and mins of a Q4_K / Q5_K block.
#[inline]
pub fn kq_scale_min(j: usize, q: &[u8]) -> (u8, u8) {
    if j < 4 {
        (q[j] & 63, q[j + 4] & 63)
    } else {
        ((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4), (q[j + 4] >> 4) | ((q[j] >> 6) << 4))
    }
}

/// Reference dequantization of one row. `src` holds exactly the row's bytes.
pub fn dequantize_row(ty: GgmlType, src: &[u8], out: &mut [f32]) {
    let n = out.len();
    debug_assert_eq!(src.len(), ty.row_bytes(n));
    match ty {
        GgmlType::F32 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = rd_f32(src, i * 4);
            }
        }
        GgmlType::F16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = rd_f16(src, i * 2);
            }
        }
        GgmlType::BF16 => {
            for (i, o) in out.iter_mut().enumerate() {
                *o = bf16::from_bits(u16::from_le_bytes([src[i * 2], src[i * 2 + 1]])).to_f32();
            }
        }
        GgmlType::Q4_0 => {
            for (b, y) in src.chunks_exact(18).zip(out.chunks_exact_mut(32)) {
                let d = rd_f16(b, 0);
                for j in 0..16 {
                    y[j] = ((b[2 + j] & 0xF) as i32 - 8) as f32 * d;
                    y[j + 16] = ((b[2 + j] >> 4) as i32 - 8) as f32 * d;
                }
            }
        }
        GgmlType::Q4_1 => {
            for (b, y) in src.chunks_exact(20).zip(out.chunks_exact_mut(32)) {
                let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
                for j in 0..16 {
                    y[j] = (b[4 + j] & 0xF) as f32 * d + m;
                    y[j + 16] = (b[4 + j] >> 4) as f32 * d + m;
                }
            }
        }
        GgmlType::Q5_0 => {
            for (b, y) in src.chunks_exact(22).zip(out.chunks_exact_mut(32)) {
                let d = rd_f16(b, 0);
                let qh = u32::from_le_bytes([b[2], b[3], b[4], b[5]]);
                for j in 0..16 {
                    let h0 = ((qh >> j) << 4) & 0x10;
                    let h1 = (qh >> (j + 12)) & 0x10;
                    y[j] = (((b[6 + j] & 0xF) as u32 | h0) as i32 - 16) as f32 * d;
                    y[j + 16] = (((b[6 + j] >> 4) as u32 | h1) as i32 - 16) as f32 * d;
                }
            }
        }
        GgmlType::Q5_1 => {
            for (b, y) in src.chunks_exact(24).zip(out.chunks_exact_mut(32)) {
                let (d, m) = (rd_f16(b, 0), rd_f16(b, 2));
                let qh = u32::from_le_bytes([b[4], b[5], b[6], b[7]]);
                for j in 0..16 {
                    let h0 = ((qh >> j) << 4) & 0x10;
                    let h1 = (qh >> (j + 12)) & 0x10;
                    y[j] = ((b[8 + j] & 0xF) as u32 | h0) as f32 * d + m;
                    y[j + 16] = ((b[8 + j] >> 4) as u32 | h1) as f32 * d + m;
                }
            }
        }
        GgmlType::Q8_0 => {
            for (b, y) in src.chunks_exact(34).zip(out.chunks_exact_mut(32)) {
                let d = rd_f16(b, 0);
                for j in 0..32 {
                    y[j] = (b[2 + j] as i8) as f32 * d;
                }
            }
        }
        GgmlType::Q4K => {
            for (b, y) in src.chunks_exact(144).zip(out.chunks_exact_mut(256)) {
                let (d, dmin) = (rd_f16(b, 0), rd_f16(b, 2));
                let scales = &b[4..16];
                let qs = &b[16..144];
                for k in 0..4 {
                    let (s1, m1) = kq_scale_min(2 * k, scales);
                    let (s2, m2) = kq_scale_min(2 * k + 1, scales);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let q = &qs[32 * k..32 * k + 32];
                    for l in 0..32 {
                        y[64 * k + l] = d1 * (q[l] & 0xF) as f32 - m1;
                        y[64 * k + 32 + l] = d2 * (q[l] >> 4) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q5K => {
            for (b, y) in src.chunks_exact(176).zip(out.chunks_exact_mut(256)) {
                let (d, dmin) = (rd_f16(b, 0), rd_f16(b, 2));
                let scales = &b[4..16];
                let qh = &b[16..48];
                let qs = &b[48..176];
                for k in 0..4 {
                    let (s1, m1) = kq_scale_min(2 * k, scales);
                    let (s2, m2) = kq_scale_min(2 * k + 1, scales);
                    let (d1, m1) = (d * s1 as f32, dmin * m1 as f32);
                    let (d2, m2) = (d * s2 as f32, dmin * m2 as f32);
                    let (u1, u2) = (1u8 << (2 * k), 2u8 << (2 * k));
                    let q = &qs[32 * k..32 * k + 32];
                    for l in 0..32 {
                        let h1 = if qh[l] & u1 != 0 { 16 } else { 0 };
                        let h2 = if qh[l] & u2 != 0 { 16 } else { 0 };
                        y[64 * k + l] = d1 * ((q[l] & 0xF) + h1) as f32 - m1;
                        y[64 * k + 32 + l] = d2 * ((q[l] >> 4) + h2) as f32 - m2;
                    }
                }
            }
        }
        GgmlType::Q6K => {
            for (b, y) in src.chunks_exact(210).zip(out.chunks_exact_mut(256)) {
                let d = rd_f16(b, 208);
                for half in 0..2 {
                    let ql = &b[64 * half..64 * half + 64];
                    let qh = &b[128 + 32 * half..128 + 32 * half + 32];
                    let sc = &b[192 + 8 * half..192 + 8 * half + 8];
                    let y = &mut y[128 * half..128 * half + 128];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        y[l] = d * (sc[is] as i8) as f32 * q1 as f32;
                        y[l + 32] = d * (sc[is + 2] as i8) as f32 * q2 as f32;
                        y[l + 64] = d * (sc[is + 4] as i8) as f32 * q3 as f32;
                        y[l + 96] = d * (sc[is + 6] as i8) as f32 * q4 as f32;
                    }
                }
            }
        }
        GgmlType::Other(_) => out.fill(f32::NAN),
    }
}

/// Quantize an activation row into the given format. `dst` must hold
/// `fmt.row_bytes(x.len())` bytes.
pub fn quantize_act(fmt: ActFormat, x: &[f32], dst: &mut [u8]) {
    match fmt {
        ActFormat::F32 => {
            for (i, v) in x.iter().enumerate() {
                dst[i * 4..i * 4 + 4].copy_from_slice(&v.to_le_bytes());
            }
        }
        ActFormat::Q8_32 => {
            for (xb, db) in x.chunks_exact(32).zip(dst.chunks_exact_mut(Q8_32_BYTES)) {
                let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                let mut sum = 0i32;
                for j in 0..32 {
                    let q = (xb[j] * id).round().clamp(-127.0, 127.0) as i8;
                    db[8 + j] = q as u8;
                    sum += q as i32;
                }
                db[0..4].copy_from_slice(&d.to_le_bytes());
                db[4..8].copy_from_slice(&(d * sum as f32).to_le_bytes());
            }
        }
        ActFormat::Q8K => {
            for (xb, db) in x.chunks_exact(256).zip(dst.chunks_exact_mut(Q8K_BYTES)) {
                let amax = xb.iter().fold(0f32, |m, v| m.max(v.abs()));
                let d = amax / 127.0;
                let id = if d > 0.0 { 1.0 / d } else { 0.0 };
                db[0..4].copy_from_slice(&d.to_le_bytes());
                for g in 0..16 {
                    let mut s = 0i32;
                    for j in 0..16 {
                        let q = (xb[16 * g + j] * id).round().clamp(-127.0, 127.0) as i8;
                        db[4 + 16 * g + j] = q as u8;
                        s += q as i32;
                    }
                    let off = 4 + 256 + 2 * g;
                    db[off..off + 2].copy_from_slice(&(s as i16).to_le_bytes());
                }
            }
        }
    }
}

/// Scalar reference dot product of one weight row with one quantized activation row.
/// These define correct results; the NEON kernels must agree with them exactly
/// (integer parts) or to rounding (float parts).
pub fn vec_dot_ref(ty: GgmlType, w: &[u8], a: &[u8], n: usize) -> f32 {
    match ty {
        GgmlType::F32 | GgmlType::F16 | GgmlType::BF16 => {
            let mut wf = vec![0f32; n];
            dequantize_row(ty, w, &mut wf);
            let mut s = 0f32;
            for i in 0..n {
                s += wf[i] * rd_f32(a, i * 4);
            }
            s
        }
        GgmlType::Q4_0 | GgmlType::Q4_1 | GgmlType::Q5_0 | GgmlType::Q5_1 | GgmlType::Q8_0 => {
            let bb = ty.block_bytes();
            let mut sum = 0f32;
            for (wb, ab) in w.chunks_exact(bb).zip(a.chunks_exact(Q8_32_BYTES)) {
                let ad = rd_f32(ab, 0);
                let asum = rd_f32(ab, 4);
                let aq = |j: usize| ab[8 + j] as i8 as i32;
                let mut isum = 0i32;
                match ty {
                    GgmlType::Q4_0 => {
                        for j in 0..16 {
                            isum += ((wb[2 + j] & 0xF) as i32 - 8) * aq(j);
                            isum += ((wb[2 + j] >> 4) as i32 - 8) * aq(j + 16);
                        }
                        sum += rd_f16(wb, 0) * ad * isum as f32;
                    }
                    GgmlType::Q4_1 => {
                        for j in 0..16 {
                            isum += (wb[4 + j] & 0xF) as i32 * aq(j);
                            isum += (wb[4 + j] >> 4) as i32 * aq(j + 16);
                        }
                        sum += rd_f16(wb, 0) * ad * isum as f32 + rd_f16(wb, 2) * asum;
                    }
                    GgmlType::Q5_0 => {
                        let qh = u32::from_le_bytes([wb[2], wb[3], wb[4], wb[5]]);
                        for j in 0..16 {
                            let h0 = ((qh >> j) << 4) & 0x10;
                            let h1 = (qh >> (j + 12)) & 0x10;
                            isum += (((wb[6 + j] & 0xF) as u32 | h0) as i32 - 16) * aq(j);
                            isum += (((wb[6 + j] >> 4) as u32 | h1) as i32 - 16) * aq(j + 16);
                        }
                        sum += rd_f16(wb, 0) * ad * isum as f32;
                    }
                    GgmlType::Q5_1 => {
                        let qh = u32::from_le_bytes([wb[4], wb[5], wb[6], wb[7]]);
                        for j in 0..16 {
                            let h0 = ((qh >> j) << 4) & 0x10;
                            let h1 = (qh >> (j + 12)) & 0x10;
                            isum += ((wb[8 + j] & 0xF) as u32 | h0) as i32 * aq(j);
                            isum += ((wb[8 + j] >> 4) as u32 | h1) as i32 * aq(j + 16);
                        }
                        sum += rd_f16(wb, 0) * ad * isum as f32 + rd_f16(wb, 2) * asum;
                    }
                    GgmlType::Q8_0 => {
                        for j in 0..32 {
                            isum += (wb[2 + j] as i8 as i32) * aq(j);
                        }
                        sum += rd_f16(wb, 0) * ad * isum as f32;
                    }
                    _ => unreachable!(),
                }
            }
            sum
        }
        GgmlType::Q4K | GgmlType::Q5K => {
            let bb = ty.block_bytes();
            let mut sum = 0f32;
            for (wb, ab) in w.chunks_exact(bb).zip(a.chunks_exact(Q8K_BYTES)) {
                let (d, dmin) = (rd_f16(wb, 0), rd_f16(wb, 2));
                let ad = rd_f32(ab, 0);
                let aq = &ab[4..260];
                let bsum = |g: usize| i16::from_le_bytes([ab[260 + 2 * g], ab[261 + 2 * g]]) as i32;
                let scales = &wb[4..16];
                let mut sc_sum = 0i32;
                let mut min_sum = 0i32;
                for k in 0..4 {
                    let (s1, m1) = kq_scale_min(2 * k, scales);
                    let (s2, m2) = kq_scale_min(2 * k + 1, scales);
                    let (mut d1, mut d2) = (0i32, 0i32);
                    for l in 0..32 {
                        let (lo, hi) = if ty == GgmlType::Q4K {
                            let q = wb[16 + 32 * k + l];
                            (q & 0xF, q >> 4)
                        } else {
                            let q = wb[48 + 32 * k + l];
                            let h = wb[16 + l];
                            (
                                (q & 0xF) | (((h >> (2 * k)) & 1) << 4),
                                (q >> 4) | (((h >> (2 * k + 1)) & 1) << 4),
                            )
                        };
                        d1 += lo as i32 * aq[64 * k + l] as i8 as i32;
                        d2 += hi as i32 * aq[64 * k + 32 + l] as i8 as i32;
                    }
                    sc_sum += s1 as i32 * d1 + s2 as i32 * d2;
                    min_sum += m1 as i32 * (bsum(4 * k) + bsum(4 * k + 1));
                    min_sum += m2 as i32 * (bsum(4 * k + 2) + bsum(4 * k + 3));
                }
                sum += ad * (d * sc_sum as f32 - dmin * min_sum as f32);
            }
            sum
        }
        GgmlType::Q6K => {
            let mut sum = 0f32;
            for (wb, ab) in w.chunks_exact(210).zip(a.chunks_exact(Q8K_BYTES)) {
                let d = rd_f16(wb, 208);
                let ad = rd_f32(ab, 0);
                let aq = &ab[4..260];
                let mut isum = 0i32;
                for half in 0..2 {
                    let ql = &wb[64 * half..64 * half + 64];
                    let qh = &wb[128 + 32 * half..128 + 32 * half + 32];
                    let sc = &wb[192 + 8 * half..192 + 8 * half + 8];
                    let a = &aq[128 * half..128 * half + 128];
                    let mut part = [0i32; 8];
                    for l in 0..32 {
                        let is = l / 16;
                        let q1 = ((ql[l] & 0xF) | ((qh[l] & 3) << 4)) as i32 - 32;
                        let q2 = ((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) as i32 - 32;
                        let q3 = ((ql[l] >> 4) | (((qh[l] >> 4) & 3) << 4)) as i32 - 32;
                        let q4 = ((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) as i32 - 32;
                        part[is] += q1 * a[l] as i8 as i32;
                        part[is + 2] += q2 * a[l + 32] as i8 as i32;
                        part[is + 4] += q3 * a[l + 64] as i8 as i32;
                        part[is + 6] += q4 * a[l + 96] as i8 as i32;
                    }
                    for g in 0..8 {
                        isum += sc[g] as i8 as i32 * part[g];
                    }
                }
                sum += d * ad * isum as f32;
            }
            sum
        }
        GgmlType::Other(_) => f32::NAN,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn rng(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    /// The integer dot products must equal (to rounding) the float dot product of
    /// the dequantized weights with the dequantized activations. This ties every
    /// reference kernel to its block format definition.
    #[test]
    fn integer_dot_matches_dequantized_dot() {
        let mut seed = 0xC0FFEEu64;
        let types = [
            GgmlType::Q4_0,
            GgmlType::Q4_1,
            GgmlType::Q5_0,
            GgmlType::Q5_1,
            GgmlType::Q8_0,
            GgmlType::Q4K,
            GgmlType::Q5K,
            GgmlType::Q6K,
        ];
        for ty in types {
            let n = 512;
            let bb = ty.block_bytes();
            let mut w: Vec<u8> = (0..n / ty.block_size() * bb).map(|_| rng(&mut seed) as u8).collect();
            // Keep f16 scale fields finite: overwrite with small values.
            let offs: &[usize] = match ty {
                GgmlType::Q4_0 | GgmlType::Q5_0 | GgmlType::Q8_0 => &[0],
                GgmlType::Q4_1 | GgmlType::Q5_1 | GgmlType::Q4K | GgmlType::Q5K => &[0, 2],
                GgmlType::Q6K => &[208],
                _ => &[],
            };
            for b in w.chunks_exact_mut(bb) {
                for &o in offs {
                    let v = f16::from_f32(((rng(&mut seed) % 1000) as f32 + 1.0) / 40_000.0);
                    b[o..o + 2].copy_from_slice(&v.to_bits().to_le_bytes());
                }
            }
            let x: Vec<f32> = (0..n).map(|_| (rng(&mut seed) % 2001) as f32 / 1000.0 - 1.0).collect();
            let fmt = ty.act_format();
            let mut act = vec![0u8; fmt.row_bytes(n)];
            quantize_act(fmt, &x, &mut act);

            // Dequantize the activations back from their 8-bit form.
            let mut xq = vec![0f32; n];
            match fmt {
                ActFormat::Q8_32 => {
                    for (b, y) in act.chunks_exact(Q8_32_BYTES).zip(xq.chunks_exact_mut(32)) {
                        let d = rd_f32(b, 0);
                        for j in 0..32 {
                            y[j] = (b[8 + j] as i8) as f32 * d;
                        }
                    }
                }
                ActFormat::Q8K => {
                    for (b, y) in act.chunks_exact(Q8K_BYTES).zip(xq.chunks_exact_mut(256)) {
                        let d = rd_f32(b, 0);
                        for j in 0..256 {
                            y[j] = (b[4 + j] as i8) as f32 * d;
                        }
                    }
                }
                ActFormat::F32 => unreachable!(),
            }
            let mut wf = vec![0f32; n];
            dequantize_row(ty, &w, &mut wf);
            let expect: f64 = wf.iter().zip(&xq).map(|(a, b)| *a as f64 * *b as f64).sum();
            let got = vec_dot_ref(ty, &w, &act, n) as f64;
            let tol = 1e-3 * expect.abs().max(1.0);
            assert!((expect - got).abs() < tol, "{}: expected {expect}, got {got}", ty.name());
        }
    }

    #[test]
    fn q8_activation_roundtrip_is_close() {
        let x: Vec<f32> = (0..256).map(|i| ((i * 37 % 101) as f32 - 50.0) / 7.0).collect();
        let mut a = vec![0u8; ActFormat::Q8K.row_bytes(256)];
        quantize_act(ActFormat::Q8K, &x, &mut a);
        let d = rd_f32(&a, 0);
        for i in 0..256 {
            let back = (a[4 + i] as i8) as f32 * d;
            assert!((back - x[i]).abs() <= d * 0.5 + 1e-6);
        }
    }
}
