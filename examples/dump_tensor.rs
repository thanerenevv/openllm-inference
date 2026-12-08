//! Print the first values of a tensor: `cargo run --example dump_tensor -- model.gguf name [count]`
use openllm::gguf::GgufFile;
use openllm::quant::dequantize_row;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let f = GgufFile::open(&a[1]).expect("open");
    let t = f.tensor(&a[2]).expect("tensor");
    let n = a.get(3).and_then(|s| s.parse().ok()).unwrap_or(16usize);
    let row = t.dims[0];
    let data = f.tensor_data(t);
    let mut out = vec![0f32; row];
    dequantize_row(t.ty, &data[..t.ty.row_bytes(row)], &mut out);
    println!("{} {} {:?}: {:?}", t.name, t.ty.name(), t.dims, &out[..n.min(row)]);
}
