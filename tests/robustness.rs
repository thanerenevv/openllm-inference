//! Stability under bad model files: a tiny synthetic Llama-style GGUF must load
//! and run, and every corrupted variant of its metadata or tensor table must
//! give an error (or still run correctly), never a panic or an abort.
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::gguf::GgufFile;
use openllm::model::Model;

mod common;
use common::*;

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

/// Logits after `tokens` and after one more. `gemm_min` > 0 routes prompt
/// matmuls through the GEMM path (Accelerate on macOS, scalar elsewhere).
fn logits_for(bytes: Vec<u8>, tokens: &[u32], gemm_min: usize) -> Vec<f32> {
    let f = GgufFile::from_bytes(bytes).unwrap();
    let model = Arc::new(Model::load(f).unwrap());
    let mut b = CpuBackend::new(2);
    b.gemm_min_tokens = gemm_min;
    let mut s = Session::new(model, Arc::new(b), SessionConfig { ctx: 32, ..Default::default() }).unwrap();
    let mut all = s.feed(tokens).unwrap().to_vec();
    all.extend_from_slice(s.feed(&[5]).unwrap());
    all
}

#[test]
fn moe_of_identical_experts_equals_dense() {
    let dense = with_arch(tiny_llama(), "qwen3");
    let moe = moe_of(&tiny_llama(), "qwen3moe");
    for gemm in [0, 2] {
        let a = logits_for(write(&dense), &[1, 2, 3, 4, 6, 7], gemm);
        let b = logits_for(write(&moe), &[1, 2, 3, 4, 6, 7], gemm);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "gemm {gemm}: dense {x} vs moe {y}");
        }
    }
}

#[test]
fn shared_expert_is_gated_and_added() {
    // Routed experts contribute 0; the shared expert is the dense FFN gated by
    // sigmoid(0) = 1/2. That equals a dense model with its down projection halved.
    let mut moe = moe_of(&tiny_llama(), "qwen2moe");
    let dense_src = tiny_llama();
    for t in moe.tensors.iter_mut().filter(|t| t.name.ends_with("ffn_down_exps.weight")) {
        t.data.iter_mut().for_each(|x| *x = 0.0);
    }
    for t in dense_src.tensors.iter().filter(|t| [".ffn_gate.", ".ffn_up.", ".ffn_down."].iter().any(|n| t.name.contains(n))) {
        let name = t.name.replace("ffn_gate.", "ffn_gate_shexp.").replace("ffn_up.", "ffn_up_shexp.").replace("ffn_down.", "ffn_down_shexp.");
        moe.tensors.push(Tensor { name, ..t.clone() });
        if t.name.ends_with("ffn_gate.weight") {
            let blk = t.name.trim_end_matches("ffn_gate.weight");
            moe.tensors.push(Tensor { name: format!("{blk}ffn_gate_inp_shexp.weight"), dims: vec![D as u64], ty: 0, data: vec![0.0; D] });
        }
    }
    let mut dense = with_arch(tiny_llama(), "qwen2");
    for t in dense.tensors.iter_mut().filter(|t| t.name.ends_with("ffn_down.weight")) {
        t.data.iter_mut().for_each(|x| *x *= 0.5);
    }
    for gemm in [0, 2] {
        let a = logits_for(write(&dense), &[3, 1, 4, 1, 5], gemm);
        let b = logits_for(write(&moe), &[3, 1, 4, 1, 5], gemm);
        for (x, y) in a.iter().zip(&b) {
            assert!((x - y).abs() < 1e-4, "gemm {gemm}: dense {x} vs shared-expert moe {y}");
        }
    }
}

#[test]
fn moe_files_load_and_corruptions_never_panic() {
    for arch in ["qwen3moe", "qwen2moe", "lfm2moe"] {
        let base = moe_of(&tiny_llama(), arch);
        if arch != "lfm2moe" {
            assert!(try_run(write(&base), 32).unwrap(), "{arch} should run");
            let m = Model::load(GgufFile::from_bytes(write(&base)).unwrap()).unwrap();
            let desc = m.describe();
            assert!(desc.contains("MoE in 2 layers: 2 of 4 experts"), "{desc}");
        }
        let mut failures = Vec::new();
        for i in 0..base.tensors.len() {
            let name = base.tensors[i].name.clone();
            for dims in [vec![D as u64, 3, EXPERTS as u64], vec![D as u64, EXPERTS as u64 + 1], vec![1], vec![D as u64, 1, 0]] {
                let mut s = base.clone();
                s.tensors[i].dims = dims.clone();
                failures.extend(no_panic(&format!("{arch} {name} dims {dims:?}"), || {
                    let _ = try_run(write(&s), 32);
                }));
            }
            let mut s = base.clone();
            s.tensors.remove(i);
            failures.extend(no_panic(&format!("{arch} missing {name}"), || {
                let _ = try_run(write(&s), 32);
            }));
        }
        for used in [0u32, 1, EXPERTS as u32, EXPERTS as u32 + 1, u32::MAX] {
            let mut s = base.clone();
            let i = s.kv.iter().position(|(k, _)| k.ends_with("expert_used_count")).unwrap();
            s.kv[i].1 = Val::U32(used);
            failures.extend(no_panic(&format!("{arch} expert_used_count {used}"), || {
                let _ = try_run(write(&s), 32);
            }));
        }
        assert!(failures.is_empty(), "{}", failures.join("\n"));
    }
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
            Val::U32Arr(_) | Val::StrArr(_) => vec![Val::U32Arr(vec![]), Val::StrArr(vec![]), Val::U32(1)],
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
