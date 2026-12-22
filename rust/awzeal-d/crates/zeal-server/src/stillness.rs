//! Embedded Anima Stillness runtime inside `awzeal-d` (`--stillness <path>`).
//!
//! Loads a `*.anima-stillness.gguf` sidecar via `libawzeal_stillness.so` (falling back to
//! `libawzeal_stillness_cpu.so`), applies `--stillness-max-k` / `--stillness-halt-threshold`
//! overrides, and serves `/v1/stillness/status` and `/v1/stillness/eval`.

use serde_json::{json, Value};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use zeal_ffi::{
    StillnessEngine, StillnessLib, StillnessPolicy, StillnessWmResult,
    DEFAULT_STILLNESS_CPU_LIB_PATH, DEFAULT_STILLNESS_LIB_PATH,
};

pub struct StillnessRuntime {
    engine: StillnessEngine,
    sidecar_path: PathBuf,
    policy: StillnessPolicy,
    eval_count: AtomicU64,
}

impl StillnessRuntime {
    pub fn load(
        sidecar_path: &str,
        lib_path: &str,
        max_k_override: Option<usize>,
        halt_threshold_override: Option<f64>,
        use_cuda: bool,
        cuda_device: i32,
    ) -> Result<Arc<Self>, String> {
        let lib = open_stillness_lib(lib_path)?;
        let engine = StillnessEngine::load(lib, sidecar_path, use_cuda, cuda_device)?;
        let mut policy = engine.default_policy();
        if let Some(k) = max_k_override {
            if k == 0 || k > 64 {
                return Err(format!("--stillness-max-k must be in 1..=64 (got {k})"));
            }
            policy.max_k = k as i32;
        }
        if let Some(tau) = halt_threshold_override {
            if !(0.0..=1.0).contains(&tau) || !tau.is_finite() {
                return Err(format!(
                    "--stillness-halt-threshold must be in [0.0, 1.0] (got {tau})"
                ));
            }
            policy.halt_prob = tau;
        }
        Ok(Arc::new(Self {
            engine,
            sidecar_path: PathBuf::from(sidecar_path),
            policy,
            eval_count: AtomicU64::new(0),
        }))
    }

    pub fn policy(&self) -> StillnessPolicy {
        self.policy
    }

    pub fn info(&self) -> &zeal_ffi::StillnessInfo {
        self.engine.info()
    }

    pub fn eval_wm(&self, pooled: &[f32], loop_k: i32) -> Result<StillnessWmResult, String> {
        self.eval_count.fetch_add(1, Ordering::Relaxed);
        self.engine.eval_wm(pooled, loop_k, &self.policy)
    }

    pub fn eval_bridge(
        &self,
        h_prelude: &[f32],
        h_prev: &[f32],
        loop_idx: i32,
    ) -> Result<Vec<f32>, String> {
        self.eval_count.fetch_add(1, Ordering::Relaxed);
        self.engine.eval_bridge(h_prelude, h_prev, loop_idx)
    }

    pub fn status(&self) -> Value {
        let info = self.engine.info();
        json!({
            "sidecar": self.sidecar_path.display().to_string(),
            "base_model_id": info.base_model_id,
            "source_sha256": info.source_sha256,
            "hidden_size": info.hidden_size,
            "bottleneck": info.bottleneck,
            "latent_dim": info.latent_dim,
            "core_range": [info.core_start, info.core_end],
            "lora_rank": info.lora_rank,
            "lora_count": info.lora_count,
            "gate": info.gate,
            "cuda_active": self.engine.cuda_active(),
            "gpu_vram_mib": ((self.engine.gpu_bytes() as f64 / (1024.0 * 1024.0)) * 100.0).round() / 100.0,
            "policy": self.policy,
            "eval_count": self.eval_count.load(Ordering::Relaxed),
        })
    }
}

fn open_stillness_lib(preferred: &str) -> Result<Arc<StillnessLib>, String> {
    let mut candidates: Vec<PathBuf> = Vec::new();
    if !preferred.trim().is_empty() {
        candidates.push(PathBuf::from(preferred));
    }
    if let Ok(exe) = std::env::current_exe() {
        if let Some(dir) = exe.parent() {
            candidates.push(dir.join("libawzeal_stillness.so"));
            candidates.push(dir.join("libawzeal_stillness_cpu.so"));
        }
    }
    candidates.push(PathBuf::from(DEFAULT_STILLNESS_LIB_PATH));
    candidates.push(PathBuf::from(DEFAULT_STILLNESS_CPU_LIB_PATH));
    candidates.push(PathBuf::from("build/libawzeal_stillness.so"));
    candidates.push(PathBuf::from("build/libawzeal_stillness_cpu.so"));

    let mut last_err = String::new();
    for p in candidates {
        if Path::new(&p).exists() {
            match StillnessLib::open(&p) {
                Ok(lib) => return Ok(lib),
                Err(e) => last_err = e,
            }
        }
    }
    if last_err.is_empty() {
        Err(format!(
            "no libawzeal_stillness*.so found (checked {preferred} and defaults)"
        ))
    } else {
        Err(last_err)
    }
}
