//! Teacher-forced logits for a token sequence, written as raw f32 `[n][vocab]`:
//! `--example dump_logits -- model.gguf tokens.txt out.f32`
//! tokens.txt holds whitespace-separated token ids.
use std::io::Write;
use std::sync::Arc;

use openllm::backend::cpu::CpuBackend;
use openllm::engine::{Session, SessionConfig};
use openllm::gguf::GgufFile;
use openllm::model::Model;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let ids: Vec<u32> = std::fs::read_to_string(&a[2]).unwrap().split_whitespace().map(|s| s.parse().unwrap()).collect();
    let model = Arc::new(Model::load(GgufFile::open(&a[1]).unwrap()).unwrap());
    let chunk = a.get(4).and_then(|s| s.parse().ok()).unwrap_or(256);
    let cfg = SessionConfig { ctx: ids.len() + 1, chunk, check_numerics: true };
    let mut s = Session::new(model.clone(), Arc::new(CpuBackend::new(4)), cfg).unwrap();
    let logits = s.feed_all_logits(&ids).unwrap();
    let mut f = std::fs::File::create(&a[3]).unwrap();
    let bytes: Vec<u8> = logits.iter().flat_map(|v| v.to_le_bytes()).collect();
    f.write_all(&bytes).unwrap();
    eprintln!("wrote {} x {} logits", ids.len(), model.n_vocab);
}
