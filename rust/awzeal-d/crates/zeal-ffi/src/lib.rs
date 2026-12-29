//! `zeal-ffi` — Zero-Python Plane 1 Rust FFI, mmap GGUF/SafeTensors loader,
//! Qwen4 BPE tokenizer, PLE n-gram row hasher, and fast host sampler for AitherZeal.
//!
//! Plane 1 TCB boundary: strictly inference FFI, weights, tokenization, PLE, and sampling.

pub mod engine;
pub mod error;
pub mod ffi;
pub mod gguf;
pub mod kv_3fs;
pub mod lora;
pub mod lora_train;
pub mod ple;
pub mod sampling;
pub mod stillness;
pub mod superintelligence;
pub mod tokenizer;
pub mod worldmodel;

pub use engine::{
    AudioProjInfo, DFlash2Info, EngineConfig, KvQuant, MmProjInfo, MtpInfo, Qwen4Engine,
};
pub use error::{Result, ZealError};
pub use ffi::{
    AudioProjDims, AwzealLib, BonsaiGpuLib, BonsaiLib, EngineFeatures, MmProjDims, PkvEngineStats,
    PleCacheHandle, PleCacheIoStats, PleCacheLib, PleCacheRawStats, PleMmapHandle, SamDrafter, SamProposeMeta,
    SpecEngineStats, DEFAULT_AWZEAL_LIB_PATH, DEFAULT_PLE_CACHE_LIB_PATH, Q4_MAX_BATCH,
    Q4_N_LAYERS, Q4_PAGE_SIZE, Q4_PLE_HEADS, Q4_TOPK_DEFAULT, Q4_TOPK_MAX, Q4_VOCAB_SIZE,
};
pub use gguf::{
    ggml_block_size, GgufFile, GgufTensor, GgufValue, MmapRegion, SafeTensorEntry, SafeTensorsFile,
};
pub use kv_3fs::{
    ThreeFsDetectInfo, ThreeFsKvLib, ThreeFsKvStore, ThreeFsReadMode, ThreeFsStats,
    AWZEAL_3FS_FLAG_DISABLE_DIRECT, AWZEAL_3FS_FLAG_DISABLE_URING, AWZEAL_3FS_FLAG_IN_MEMORY,
    AWZEAL_3FS_FLAG_NONE, AWZEAL_3FS_FLAG_SYNC_ON_WRITE, AWZEAL_HF3FS_SUPER_MAGIC,
    DEFAULT_3FS_KV_LIB_PATH,
};
pub use lora::{load_lora_gguf, lora_target_id, LoraAdapterGguf, LoraAdapterInfo, LoraPair};
pub use lora_train::{
    kl_divergence_bootstrap, KlGateVerdict, LoraAdapterState, LoraParamScope,
};
pub use ple::{
    ple_row_bytes_for_ggml_type, ple_type_name, read_available_ram_gib, read_host_ram_gib,
    resolve_ple_profile, PleConfig, PleHasher, PleMode, PleProfile, PleTable, PleTableStats,
    DEFAULT_PLE_ROW_BYTES, GGML_TYPE_Q5_0,
};
pub use sampling::{
    sample_logits_f32, sample_logits_f32_with_scratch, splitmix64_u01, SamplerScratch,
    SamplingParams, SeedStream, SEED_STEP,
};
pub use tokenizer::{
    extract_reasoning_and_tool_calls, format_mistral3_messages, format_qwen4_chat,
    format_qwen4_messages, format_superintelligence_messages, message_contains_vision_input,
    ChatMessage, ExtractedOutput, IncrementalUtf8Decoder, ParsedToolCall, ParsedToolFunction,
    PreTokenIter, Qwen4Tokenizer, StreamDecoder, StreamEvent, StreamingOutputParser,
    DEFAULT_SYNTAX_IDIOMS,
};

pub use superintelligence::{SuperintelligenceLib, DEFAULT_SUPERINTELLIGENCE_LIB_PATH};

pub use stillness::{
    stillness_verdict_name, StillnessEngine, StillnessInfo, StillnessLib, StillnessPolicy,
    StillnessWmResult, AWZ_STILL_ABSTAIN, AWZ_STILL_ANSWER, AWZ_STILL_CONTINUE, AWZ_STILL_HALT,
    AWZ_STILL_OK, DEFAULT_STILLNESS_CPU_LIB_PATH, DEFAULT_STILLNESS_LIB_PATH,
};
pub use worldmodel::{
    wm_arch_name, WmDims, WmRolloutOutput, WmStatus, WorldModelEngine, WorldModelLib,
    AWWM_ARCH_DREAMER, AWWM_ARCH_GENERIC, AWWM_ARCH_HJEPA, AWWM_ARCH_JEPA, AWWM_ARCH_LVJEPA,
    AWWM_ARCH_RSSM, AWWM_ARCH_SLOT_CJEPA, AWWM_FLAG_FP16, AWWM_FLAG_HIERARCHICAL,
    AWWM_FLAG_RESIDUAL_Z, AWWM_FLAG_SLOT_FACTORED, AWWM_FLAG_STOCHASTIC, AWZEAL_WM_ERR_PREEMPTED,
    DEFAULT_TRT_LIB_DIR, DEFAULT_WM_LIB_PATH,
};
