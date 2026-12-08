use thiserror::Error;

/// Every failure the library can report. Library code never panics on bad input;
/// it returns one of these instead.
#[derive(Debug, Error)]
pub enum Error {
    #[error("I/O error on {path}: {source}")]
    Io {
        path: String,
        #[source]
        source: std::io::Error,
    },

    #[error("invalid GGUF file: {0}")]
    Gguf(String),

    #[error("unsupported tensor type {ty} for tensor '{tensor}'")]
    UnsupportedType { tensor: String, ty: String },

    #[error("unsupported model architecture '{0}' (supported: {1})")]
    UnsupportedArch(String, String),

    #[error("model error: {0}")]
    Model(String),

    #[error("missing metadata key '{0}'")]
    MissingKey(String),

    #[error("missing tensor '{0}'")]
    MissingTensor(String),

    #[error("tensor '{name}' has shape {got:?}, expected {expected:?}")]
    BadShape {
        name: String,
        got: Vec<usize>,
        expected: Vec<usize>,
    },

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("chat template error: {0}")]
    Template(String),

    #[error("context is full ({ctx} tokens); start a new session or raise --ctx")]
    ContextFull { ctx: usize },

    #[error("not enough memory: this needs about {need_mb} MB, but the safe limit is {limit_mb} MB")]
    OutOfMemory { need_mb: usize, limit_mb: usize },

    #[error("numerical error: {0}")]
    Numerics(String),

    #[error("invalid argument: {0}")]
    InvalidArg(String),
}

pub type Result<T> = std::result::Result<T, Error>;
