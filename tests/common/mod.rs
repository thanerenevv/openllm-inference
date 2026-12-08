//! Synthetic GGUF files for tests: a tiny model description and a writer.
#![allow(dead_code)]

#[derive(Clone)]
pub enum Val {
    U32(u32),
    F32(f32),
    Str(String),
    U32Arr(Vec<u32>),
    StrArr(Vec<String>),
}

#[derive(Clone)]
pub struct Tensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ty: u32,
    pub data: Vec<f32>,
}

#[derive(Clone)]
pub struct Spec {
    pub kv: Vec<(String, Val)>,
    pub tensors: Vec<Tensor>,
}

pub const D: usize = 16;
pub const HEADS: usize = 2;
pub const KV_HEADS: usize = 1;
pub const HEAD_DIM: usize = 8;
pub const FF: usize = 32;
pub const VOCAB: usize = 8;
pub const LAYERS: usize = 2;

pub fn tiny_llama() -> Spec {
    let mut seed = 7u64;
    let mut rnd = |n: usize| -> Vec<f32> {
        (0..n)
            .map(|_| {
                seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 0.2
            })
            .collect()
    };
    let mut t = |name: &str, rows: usize, cols: usize| Tensor {
        name: name.into(),
        dims: if rows == 1 { vec![cols as u64] } else { vec![cols as u64, rows as u64] },
        ty: 0,
        data: rnd(rows * cols),
    };
    let mut tensors = vec![t("token_embd.weight", VOCAB, D), t("output_norm.weight", 1, D)];
    for i in 0..LAYERS {
        let p = |s: &str| format!("blk.{i}.{s}");
        tensors.extend([
            t(&p("attn_norm.weight"), 1, D),
            t(&p("attn_q.weight"), HEADS * HEAD_DIM, D),
            t(&p("attn_k.weight"), KV_HEADS * HEAD_DIM, D),
            t(&p("attn_v.weight"), KV_HEADS * HEAD_DIM, D),
            t(&p("attn_output.weight"), D, HEADS * HEAD_DIM),
            t(&p("ffn_norm.weight"), 1, D),
            t(&p("ffn_gate.weight"), FF, D),
            t(&p("ffn_up.weight"), FF, D),
            t(&p("ffn_down.weight"), D, FF),
        ]);
    }
    let u = |k: &str, v: usize| (format!("llama.{k}"), Val::U32(v as u32));
    Spec {
        kv: vec![
            ("general.architecture".into(), Val::Str("llama".into())),
            u("block_count", LAYERS),
            u("embedding_length", D),
            u("attention.head_count", HEADS),
            u("attention.head_count_kv", KV_HEADS),
            u("attention.key_length", HEAD_DIM),
            u("rope.dimension_count", HEAD_DIM),
            u("feed_forward_length", FF),
            u("context_length", 64),
            ("llama.attention.layer_norm_rms_epsilon".into(), Val::F32(1e-5)),
            ("llama.rope.freq_base".into(), Val::F32(10000.0)),
        ],
        tensors,
    }
}

/// The same model under another architecture name (keys re-prefixed).
pub fn with_arch(mut s: Spec, arch: &str) -> Spec {
    for (k, v) in s.kv.iter_mut() {
        if k == "general.architecture" {
            *v = Val::Str(arch.into());
        } else if let Some(rest) = k.strip_prefix("llama.") {
            *k = format!("{arch}.{rest}");
        }
    }
    s
}

pub const EXPERTS: usize = 4;
pub const USED: usize = 2;

/// Turn every dense FFN into a mixture of `EXPERTS` identical copies of it with a
/// random router. With renormalized routing weights the output must equal the
/// dense model's, whichever experts the router picks.
pub fn moe_of(dense: &Spec, arch: &str) -> Spec {
    let mut s = with_arch(dense.clone(), arch);
    let mut seed = 99u64;
    let mut out = Vec::new();
    for t in s.tensors.drain(..) {
        let stacked = ["ffn_gate.weight", "ffn_up.weight", "ffn_down.weight"].iter().find(|n| t.name.ends_with(*n));
        match stacked {
            Some(n) => {
                let blk = t.name.trim_end_matches(n);
                if *n == "ffn_gate.weight" {
                    let router = (0..EXPERTS * D)
                        .map(|_| {
                            seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                            ((seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * 4.0
                        })
                        .collect();
                    out.push(Tensor { name: format!("{blk}ffn_gate_inp.weight"), dims: vec![D as u64, EXPERTS as u64], ty: 0, data: router });
                }
                let mut dims = t.dims.clone();
                dims.push(EXPERTS as u64);
                let data = t.data.iter().copied().cycle().take(t.data.len() * EXPERTS).collect();
                out.push(Tensor { name: format!("{blk}{}_exps.weight", n.trim_end_matches(".weight")), dims, ty: 0, data });
            }
            None => out.push(t),
        }
    }
    s.tensors = out;
    s.kv.push((format!("{arch}.expert_count"), Val::U32(EXPERTS as u32)));
    s.kv.push((format!("{arch}.expert_used_count"), Val::U32(USED as u32)));
    s
}

pub fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

pub fn write(spec: &Spec) -> Vec<u8> {
    let mut b = Vec::new();
    b.extend(b"GGUF");
    b.extend(3u32.to_le_bytes());
    b.extend((spec.tensors.len() as u64).to_le_bytes());
    b.extend((spec.kv.len() as u64).to_le_bytes());
    for (k, v) in &spec.kv {
        put_str(&mut b, k);
        match v {
            Val::U32(x) => {
                b.extend(4u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Val::F32(x) => {
                b.extend(6u32.to_le_bytes());
                b.extend(x.to_le_bytes());
            }
            Val::Str(s) => {
                b.extend(8u32.to_le_bytes());
                put_str(&mut b, s);
            }
            Val::U32Arr(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(4u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    b.extend(x.to_le_bytes());
                }
            }
            Val::StrArr(a) => {
                b.extend(9u32.to_le_bytes());
                b.extend(8u32.to_le_bytes());
                b.extend((a.len() as u64).to_le_bytes());
                for x in a {
                    put_str(&mut b, x);
                }
            }
        }
    }
    let mut off = 0u64;
    for t in &spec.tensors {
        put_str(&mut b, &t.name);
        b.extend((t.dims.len() as u32).to_le_bytes());
        for d in &t.dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(t.ty.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (t.data.len() as u64 * 4).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for t in &spec.tensors {
        for x in &t.data {
            b.extend(x.to_le_bytes());
        }
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    b
}


/// Deterministic small random values.
pub fn rnd(seed: &mut u64, n: usize, amp: f32) -> Vec<f32> {
    (0..n)
        .map(|_| {
            *seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            ((*seed >> 40) as f32 / (1u64 << 24) as f32 - 0.5) * amp
        })
        .collect()
}

pub const CONV_L: usize = 3;

/// A tiny LFM2 hybrid: short-conv, attention, short-conv layers.
pub fn tiny_lfm2() -> Spec {
    let mut seed = 21u64;
    let mut t = |name: String, dims: Vec<u64>| {
        let n = dims.iter().product::<u64>() as usize;
        Tensor { name, dims, ty: 0, data: rnd(&mut seed, n, 0.6) }
    };
    let d = D as u64;
    let mut tensors = vec![t("token_embd.weight".into(), vec![d, VOCAB as u64]), t("token_embd_norm.weight".into(), vec![d])];
    let kinds = [0u32, KV_HEADS as u32, 0];
    for (i, &kv) in kinds.iter().enumerate() {
        let p = |s: &str| format!("blk.{i}.{s}");
        tensors.push(t(p("attn_norm.weight"), vec![d]));
        if kv == 0 {
            tensors.push(t(p("shortconv.in_proj.weight"), vec![d, 3 * d]));
            tensors.push(t(p("shortconv.out_proj.weight"), vec![d, d]));
            tensors.push(t(p("shortconv.conv.weight"), vec![CONV_L as u64, d]));
        } else {
            let hd = HEAD_DIM as u64;
            tensors.push(t(p("attn_q.weight"), vec![d, HEADS as u64 * hd]));
            tensors.push(t(p("attn_k.weight"), vec![d, kv as u64 * hd]));
            tensors.push(t(p("attn_v.weight"), vec![d, kv as u64 * hd]));
            tensors.push(t(p("attn_output.weight"), vec![HEADS as u64 * hd, d]));
            tensors.push(t(p("attn_q_norm.weight"), vec![hd]));
            tensors.push(t(p("attn_k_norm.weight"), vec![hd]));
        }
        tensors.push(t(p("ffn_norm.weight"), vec![d]));
        tensors.push(t(p("ffn_gate.weight"), vec![d, FF as u64]));
        tensors.push(t(p("ffn_up.weight"), vec![d, FF as u64]));
        tensors.push(t(p("ffn_down.weight"), vec![FF as u64, d]));
    }
    let u = |k: &str, v: usize| (format!("lfm2.{k}"), Val::U32(v as u32));
    Spec {
        kv: vec![
            ("general.architecture".into(), Val::Str("lfm2".into())),
            u("block_count", kinds.len()),
            u("embedding_length", D),
            u("attention.head_count", HEADS),
            ("lfm2.attention.head_count_kv".into(), Val::U32Arr(kinds.to_vec())),
            u("attention.key_length", HEAD_DIM),
            u("shortconv.l_cache", CONV_L),
            u("feed_forward_length", FF),
            u("context_length", 256),
            ("lfm2.attention.layer_norm_rms_epsilon".into(), Val::F32(1e-5)),
            ("lfm2.rope.freq_base".into(), Val::F32(10000.0)),
        ],
        tensors,
    }
}

/// Add a byte-level BPE vocabulary of single letters, so `Tokenizer` loads.
pub fn with_tokenizer(mut s: Spec) -> Spec {
    s.kv.push(("tokenizer.ggml.model".into(), Val::Str("gpt2".into())));
    s.kv.push(("tokenizer.ggml.tokens".into(), Val::StrArr((0..VOCAB).map(|i| ((b'a' + i as u8) as char).to_string()).collect())));
    s
}
