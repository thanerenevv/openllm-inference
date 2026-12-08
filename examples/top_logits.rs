//! Print the top-k next-token probabilities after a prompt:
//! `cargo run --release --example top_logits -- model.gguf "prompt" [k]`
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::gguf::GgufFile;
use openllm::model::Model;
use openllm::tokenizer::Tokenizer;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let k: usize = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(8);
    let f = GgufFile::open(&a[1]).unwrap();
    let tok = Tokenizer::from_gguf(&f).unwrap();
    let model = Arc::new(Model::load(f).unwrap());
    let mut s = Session::new(model, Arc::new(CpuBackend::new(4)), SessionConfig::default()).unwrap();
    let ids = tok.encode_prompt(&a[2]).unwrap();
    let logits = s.feed(&ids).unwrap().to_vec();
    let n = tok.vocab_size().min(logits.len());
    let m = logits[..n].iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let z: f32 = logits[..n].iter().map(|l| (l - m).exp()).sum();
    let mut idx: Vec<usize> = (0..n).collect();
    idx.sort_by(|&x, &y| logits[y].total_cmp(&logits[x]));
    for &i in &idx[..k] {
        println!("{:>8} {:>10.5} p={:.4} {:?}", i, logits[i], (logits[i] - m).exp() / z, tok.decode(&[i as u32]));
    }
}
