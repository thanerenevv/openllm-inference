//! OpenLLM: a lightweight LLM inference engine for Apple Silicon.

pub mod backend;
pub mod chat;
pub mod engine;
pub mod error;
pub mod generate;
pub mod gguf;
pub mod kv;
pub mod lookup;
pub mod model;
pub mod quant;
pub mod sampler;
pub mod tensor;
pub mod tokenizer;

pub use error::{Error, Result};
