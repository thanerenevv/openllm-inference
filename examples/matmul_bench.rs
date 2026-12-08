//! Time one matmul shape from a real model: `--example matmul_bench -- model.gguf tensor n_tok threads`
use std::sync::Arc;
use std::time::Instant;

use openllm::backend::Backend;
use openllm::backend::cpu::CpuBackend;
use openllm::gguf::GgufFile;
use openllm::model::Loader;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = GgufFile::open(&a[1]).unwrap();
    let t = f.tensor(&a[2]).unwrap().clone();
    let n: usize = a.get(3).map(|s| s.parse().unwrap()).unwrap_or(1);
    let th: usize = a.get(4).map(|s| s.parse().unwrap()).unwrap_or(4);
    let arch = f.architecture().unwrap().to_string();
    let ld = Loader::new(&f, &arch);
    let w = ld.weight(&t.name, t.dims[1], t.dims[0]).unwrap();
    let be = Arc::new(CpuBackend::new(th));
    let x: Vec<f32> = (0..n * w.cols).map(|i| ((i % 97) as f32 - 48.0) / 50.0).collect();
    let mut out = vec![0f32; n * w.rows];
    for _ in 0..3 { be.matmul(&w, &x, n, &mut out); }
    let iters = if n == 1 { 200 } else { 10 };
    let t0 = Instant::now();
    for _ in 0..iters { be.matmul(&w, &x, n, &mut out); }
    let dt = t0.elapsed().as_secs_f64() / iters as f64;
    let gb = w.bytes() as f64 / 1e9;
    println!("{} {} {}x{} n={n} threads={th}: {:.3} ms, {:.1} GB/s weights, {:.1} GMAC/s",
        w.name, w.ty.name(), w.rows, w.cols, dt * 1e3, gb / dt, (w.rows * w.cols * n) as f64 / dt / 1e9);
}
