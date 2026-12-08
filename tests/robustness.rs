//! Stability under bad model files: a tiny synthetic Llama-style GGUF must load
//! and run, and every corrupted variant of its metadata or tensor table must
//! give an error (or still run correctly), never a panic or an abort.
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::gguf::GgufFile;
use openllm::model::Model;

#[derive(Clone)]
enum Val {
    U32(u32),
    F32(f32),
    Str(String),
}

#[derive(Clone)]
struct Tensor {
    name: String,
    dims: Vec<u64>,
    ty: u32,
    data: Vec<f32>,
}

#[derive(Clone)]
struct Spec {
    kv: Vec<(String, Val)>,
    tensors: Vec<Tensor>,
}

const D: usize = 16;
const HEADS: usize = 2;
const KV_HEADS: usize = 1;
const HEAD_DIM: usize = 8;
const FF: usize = 32;
const VOCAB: usize = 8;
const LAYERS: usize = 2;

fn tiny_llama() -> Spec {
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

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

fn write(spec: &Spec) -> Vec<u8> {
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

/// Load and run a few tokens. Returns Ok(true) when it ran with finite logits.
fn try_run(bytes: Vec<u8>, ctx: usize) -> openllm::error::Result<bool> {
    let f = GgufFile::from_bytes(bytes)?;
    let model = Arc::new(Model::load(f)?);
    let cfg = SessionConfig { ctx, ..Default::default() };
    let mut s = Session::new(model, Arc::new(CpuBackend::new(2)), cfg)?;
    let logits = s.feed(&[1, 2, 3])?.to_vec();
    let more = s.feed(&[4])?;
    Ok(logits.iter().chain(more).all(|x| x.is_finite()))
}

/// Run `f` and report a panic as a failure message instead of unwinding.
fn no_panic(what: &str, f: impl FnOnce()) -> Option<String> {
    let r = catch_unwind(AssertUnwindSafe(f));
    r.err().map(|e| {
        let msg = e.downcast_ref::<String>().cloned().or_else(|| e.downcast_ref::<&str>().map(|s| s.to_string()));
        format!("{what}: panicked: {}", msg.unwrap_or_default())
    })
}

#[test]
fn tiny_model_runs() {
    assert!(try_run(write(&tiny_llama()), 32).unwrap(), "logits should be finite");
}

#[test]
fn corrupted_metadata_never_panics() {
    let base = tiny_llama();
    let ints = [0u32, 1, 3, 5, 7, 9, 1 << 16, 1 << 31, u32::MAX];
    let floats = [0.0f32, -1.0, 1e-30, 1e30, f32::NAN, f32::INFINITY, f32::NEG_INFINITY];
    let mut failures = Vec::new();
    for i in 0..base.kv.len() {
        let variants: Vec<Val> = match &base.kv[i].1 {
            Val::U32(_) => ints.iter().map(|&x| Val::U32(x)).collect(),
            Val::F32(_) => floats.iter().map(|&x| Val::F32(x)).collect(),
            Val::Str(_) => ["", "qwen3", "lfm3", "mamba"].iter().map(|s| Val::Str(s.to_string())).collect(),
        };
        for v in variants {
            let mut s = base.clone();
            s.kv[i].1 = v;
            let what = format!("key {}", s.kv[i].0);
            failures.extend(no_panic(&what, || {
                let _ = try_run(write(&s), 32);
            }));
        }
        // Dropping a key entirely must also be handled.
        let mut s = base.clone();
        let (k, _) = s.kv.remove(i);
        failures.extend(no_panic(&format!("missing {k}"), || {
            let _ = try_run(write(&s), 32);
        }));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn corrupted_tensors_never_panic() {
    let base = tiny_llama();
    let mut failures = Vec::new();
    for i in 0..base.tensors.len() {
        let name = base.tensors[i].name.clone();
        // Wrong shapes.
        for dims in [vec![], vec![1], vec![0, 4], vec![D as u64 * 2], vec![3, 3, 3], vec![u32::MAX as u64, 2]] {
            let mut s = base.clone();
            s.tensors[i].dims = dims.clone();
            failures.extend(no_panic(&format!("{name} dims {dims:?}"), || {
                let _ = try_run(write(&s), 32);
            }));
        }
        // Other types: the bytes no longer match the declared size or block layout.
        for ty in [1u32, 2, 8, 12, 14, 30, 999] {
            let mut s = base.clone();
            s.tensors[i].ty = ty;
            failures.extend(no_panic(&format!("{name} type {ty}"), || {
                let _ = try_run(write(&s), 32);
            }));
        }
        // NaN weights must be reported, not crash.
        let mut s = base.clone();
        s.tensors[i].data.iter_mut().for_each(|x| *x = f32::NAN);
        failures.extend(no_panic(&format!("{name} NaN"), || {
            let _ = try_run(write(&s), 32);
        }));
        // Missing tensor.
        let mut s = base.clone();
        s.tensors.remove(i);
        failures.extend(no_panic(&format!("missing {name}"), || {
            let _ = try_run(write(&s), 32);
        }));
    }
    assert!(failures.is_empty(), "{}", failures.join("\n"));
}

#[test]
fn bad_session_sizes_are_errors() {
    let bytes = write(&tiny_llama());
    for ctx in [0usize, 1, 2] {
        let r = catch_unwind(|| try_run(bytes.clone(), ctx));
        assert!(r.is_ok(), "ctx {ctx} panicked");
        assert!(r.unwrap().is_err(), "ctx {ctx} should not fit 4 tokens");
    }
    let r = catch_unwind(|| try_run(bytes.clone(), usize::MAX / 4));
    assert!(matches!(r, Ok(Err(_))), "a huge context must be refused up front");
}
