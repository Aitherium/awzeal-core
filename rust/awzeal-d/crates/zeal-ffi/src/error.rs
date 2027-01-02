//! Error types for `zeal-ffi` (Plane 1 inference boundary).

use thiserror::Error;

/// Unified error type returned by `zeal-ffi` APIs.
#[derive(Debug, Error)]
pub enum ZealError {
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    #[error("JSON error: {0}")]
    Json(#[from] serde_json::Error),

    #[error("dynamic library error: {0}")]
    Library(String),

    #[error("missing FFI symbol: {0}")]
    MissingSymbol(&'static str),

    #[error("FFI call `{func}` failed with rc={rc}")]
    FfiCallFailed { func: &'static str, rc: i64 },

    #[error("FFI call `{func}` returned NULL handle")]
    NullHandle { func: &'static str },

    #[error("invalid GGUF file: {0}")]
    InvalidGguf(String),

    #[error("invalid SafeTensors file: {0}")]
    InvalidSafeTensors(String),

    #[error("missing required metadata key: {0}")]
    MissingMetadata(String),

    #[error("missing required tensor: {0}")]
    MissingTensor(String),

    #[error("tokenizer error: {0}")]
    Tokenizer(String),

    #[error("vision unavailable: {0}")]
    VisionUnavailable(String),

    #[error("invalid argument: {0}")]
    InvalidArgument(String),

    #[error("KV page pool exhausted (rc={0})")]
    KvPoolExhausted(i32),

    #[error("C ABI mismatch in `{lib}`: expected {expected}, got {actual}")]
    AbiMismatch {
        lib: String,
        expected: String,
        actual: String,
    },
}

pub type Result<T> = std::result::Result<T, ZealError>;
