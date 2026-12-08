//! Architecture registry. Adding a family = one file here + one line in `FAMILIES`.

use std::sync::Arc;

use crate::error::{Error, Result};
use crate::gguf::GgufFile;
use crate::model::Model;

pub mod lfm3;
pub mod llama;

type BuildFn = fn(&Arc<GgufFile>, &str) -> Result<Model>;

/// (GGUF `general.architecture`, builder)
const FAMILIES: &[(&str, BuildFn)] = &[
    ("lfm3", lfm3::build),
    ("lfm2", lfm3::build),
    ("lfm2moe", lfm3::build),
    ("llama", llama::build),
    ("qwen2", llama::build),
    ("qwen3", llama::build),
    ("qwen2moe", llama::build),
    ("qwen3moe", llama::build),
];

pub fn supported() -> Vec<&'static str> {
    FAMILIES.iter().map(|(n, _)| *n).collect()
}

pub fn build(arch: &str, file: &Arc<GgufFile>) -> Result<Model> {
    match FAMILIES.iter().find(|(n, _)| *n == arch) {
        Some((_, f)) => f(file, arch),
        None => Err(Error::UnsupportedArch(arch.to_string(), supported().join(", "))),
    }
}
