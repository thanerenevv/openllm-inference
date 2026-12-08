//! End-to-end checks on the real LFM3 model. Skipped when the model file is absent.
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::error::Error;
use openllm::gguf::GgufFile;
use openllm::model::Model;
use openllm::sampler::argmax;
use openllm::tokenizer::Tokenizer;

const MODEL: &str = "models/LFM3-1.7B-Q8_0.gguf";

fn load() -> Option<(Arc<Model>, Tokenizer)> {
    if !std::path::Path::new(MODEL).exists() {
        eprintln!("skipping: {MODEL} not found");
        return None;
    }
    let f = GgufFile::open(MODEL).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    Some((Arc::new(Model::load(f).unwrap()), tok))
}

fn greedy(s: &mut Session, prompt: &[u32], n: usize) -> Vec<u32> {
    let mut logits = s.feed(prompt).unwrap().to_vec();
    let mut out = Vec::new();
    for _ in 0..n {
        let t = argmax(&logits[..125033]);
        out.push(t);
        logits.copy_from_slice(s.feed(&[t]).unwrap());
    }
    out
}

#[test]
fn answers_and_paths_agree() {
    let Some((model, tok)) = load() else { return };
    let backend = Arc::new(CpuBackend::new(4));
    let prompt = tok.encode_prompt("The capital of France is").unwrap();

    let mut big = Session::new(model.clone(), backend.clone(), SessionConfig::default()).unwrap();
    let a = greedy(&mut big, &prompt, 8);
    assert_eq!(tok.decode(&a[..1]), " Paris");

    // Token-by-token prefill must give the same greedy continuation.
    let cfg = SessionConfig { chunk: 1, ..Default::default() };
    let mut small = Session::new(model, backend, cfg).unwrap();
    let b = greedy(&mut small, &prompt, 8);
    assert_eq!(a, b, "chunked and token-by-token paths disagree: {:?} vs {:?}", tok.decode(&a), tok.decode(&b));
}

#[test]
fn context_full_is_an_error_not_a_crash() {
    let Some((model, tok)) = load() else { return };
    let cfg = SessionConfig { ctx: 8, ..Default::default() };
    let mut s = Session::new(model, Arc::new(CpuBackend::new(2)), cfg).unwrap();
    let ids = tok.encode_prompt("one two three four five six seven eight nine ten").unwrap();
    assert!(ids.len() > 8);
    assert!(matches!(s.feed(&ids), Err(Error::ContextFull { .. })));
    // The session is still usable afterwards.
    s.feed(&ids[..4]).unwrap();
    assert_eq!(s.pos(), 4);
    assert!(matches!(s.feed(&[u32::MAX]), Err(Error::InvalidArg(_))));
}
