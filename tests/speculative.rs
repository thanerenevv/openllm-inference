//! Speculative decoding: session rewind and the prompt-lookup verifier must
//! not change what the model generates.
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::generate::{GenerateParams, generate};
use openllm::gguf::GgufFile;
use openllm::model::Model;
use openllm::sampler::{Sampler, SamplerConfig};
use openllm::tokenizer::Tokenizer;

mod common;
use common::*;

fn load(spec: &Spec) -> (Arc<Model>, Tokenizer) {
    let f = GgufFile::from_bytes(write(&with_tokenizer(spec.clone()))).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    (Arc::new(Model::load(f).unwrap()), tok)
}

fn session(model: &Arc<Model>) -> Session {
    Session::new(model.clone(), Arc::new(CpuBackend::new(2)), SessionConfig { ctx: 200, ..Default::default() }).unwrap()
}

fn close(a: &[f32], b: &[f32]) {
    for (x, y) in a.iter().zip(b) {
        assert!((x - y).abs() < 1e-4, "{x} vs {y}");
    }
}

/// verify + rewind must leave exactly the state that feeding the kept tokens gives.
#[test]
fn rewind_restores_attention_and_conv_state() {
    for spec in [tiny_llama(), tiny_lfm2()] {
        let (model, _) = load(&spec);
        let prompt = [1u32, 2, 3, 4, 5, 6];

        let mut a = session(&model);
        a.feed(&prompt).unwrap();
        a.verify(&[7, 1, 2, 3, 4]).unwrap();
        let row1 = a.verify_row(1).to_vec();
        a.rewind(3).unwrap(); // keep 7, 1
        assert_eq!(a.pos(), prompt.len() + 2);
        let got = a.feed(&[5]).unwrap().to_vec();

        let mut b = session(&model);
        b.feed(&prompt).unwrap();
        let want_row1 = b.feed(&[7, 1]).unwrap().to_vec();
        let want = b.feed(&[5]).unwrap().to_vec();
        close(&row1, &want_row1);
        close(&got, &want);
        assert_eq!(a.tokens, b.tokens);

        // Rewinding beyond the last call is refused.
        assert!(a.rewind(2).is_err());
    }
}

/// Generated ids, drafted and accepted counts, and the logits of one more token
/// fed afterwards (so any damage to the session state shows up).
fn run(model: &Arc<Model>, tok: &Tokenizer, cfg: &SamplerConfig, draft: usize, prompt: &[u32]) -> (Vec<u32>, usize, usize, Vec<f32>) {
    let mut s = session(model);
    let mut sampler = Sampler::new(cfg.clone());
    let mut ids = Vec::new();
    let p = GenerateParams { max_tokens: 60, stop_tokens: &[], cancel: None, draft };
    let st = generate(&mut s, tok, &mut sampler, prompt, &p, &mut |_, id| ids.push(id)).unwrap();
    assert_eq!(ids.len(), st.gen_tokens);
    assert_eq!(s.pos(), prompt.len() + st.gen_tokens);
    let after = s.feed(&[3]).unwrap().to_vec();
    (ids, st.drafted, st.accepted, after)
}

#[test]
fn drafting_does_not_change_output() {
    // A prompt that repeats itself, so lookup finds drafts.
    let prompt: Vec<u32> = [1u32, 2, 3, 4, 5, 6, 7, 0].iter().cycle().take(40).copied().collect();
    let greedy = SamplerConfig { temperature: 0.0, ..Default::default() };
    let sampled = SamplerConfig { temperature: 1.0, top_k: 0, top_p: 1.0, min_p: 0.0, seed: 3, ..Default::default() };
    let penalized = SamplerConfig { temperature: 0.0, repeat_penalty: 1.3, ..Default::default() };
    for spec in [tiny_llama(), tiny_lfm2()] {
        let (model, tok) = load(&spec);
        let mut total_accepted = 0;
        for cfg in [&greedy, &sampled, &penalized] {
            let (plain, d0, _, plain_after) = run(&model, &tok, cfg, 0, &prompt);
            assert_eq!(d0, 0);
            for draft in [1, 3, 8] {
                let (spec_ids, drafted, accepted, after) = run(&model, &tok, cfg, draft, &prompt);
                assert_eq!(plain, spec_ids, "draft {draft} changed the output");
                close(&plain_after, &after);
                assert!(drafted > 0, "lookup should find drafts in a repetitive context");
                total_accepted += accepted;
            }
        }
        assert!(total_accepted > 0, "some drafts should be accepted");
    }
}
