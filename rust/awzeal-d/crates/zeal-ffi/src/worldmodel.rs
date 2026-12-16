//! Exact `dlopen` C ABI bindings and safe Rust wrapper for `libawzeal_worldmodel.so`
//! (Plane 1 Native CUDA + TensorRT 10.13 Batched Latent World Model Engine, `"AWWM"` v1).
//!
//! Zero Python, zero PyTorch, zero onnxruntime: executes 256–1,024 parallel imagined
//! futures over horizon `H` directly inside VRAM via CUDA Graphs in `<1 ms/step`.

use std::ffi::{c_char, c_float, c_int, c_void, CString};
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicI32, AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use libloading::Library;
use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};

/// Default path to the compiled TensorRT world-model shared library.
pub const DEFAULT_WM_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_worldmodel.so";

/// Default directory containing `libnvinfer.so.10` when not on system ld path.
pub const DEFAULT_TRT_LIB_DIR: &str = "/opt/awzeal/trtlibs/tensorrt_libs";

/// Return code emitted by `awzeal_wm_rollout` when preempted by the P0 interactive lane.
pub const AWZEAL_WM_ERR_PREEMPTED: i32 = -100;

/// Architecture IDs stored in the `"AWWM"` v1/v2 128-byte header (`arch_flags & 0xff`).
pub const AWWM_ARCH_GENERIC: i32 = 0;
pub const AWWM_ARCH_JEPA: i32 = 1;
pub const AWWM_ARCH_DREAMER: i32 = 2;
pub const AWWM_ARCH_RSSM: i32 = 3;
pub const AWWM_ARCH_HJEPA: i32 = 4;
pub const AWWM_ARCH_LVJEPA: i32 = 5;
pub const AWWM_ARCH_SLOT_CJEPA: i32 = 6;

/// Feature flags stored in the `"AWWM"` v1/v2 header `flags` word.
pub const AWWM_FLAG_FP16: u32 = 1 << 0;
pub const AWWM_FLAG_RESIDUAL_Z: u32 = 1 << 1;
pub const AWWM_FLAG_HIERARCHICAL: u32 = 1 << 2;
pub const AWWM_FLAG_STOCHASTIC: u32 = 1 << 3;
pub const AWWM_FLAG_SLOT_FACTORED: u32 = 1 << 4;

pub fn wm_arch_name(arch_flags: i32) -> &'static str {
    match arch_flags & 0xff {
        AWWM_ARCH_JEPA => "jepa",
        AWWM_ARCH_DREAMER => "dreamer",
        AWWM_ARCH_RSSM => "rssm",
        AWWM_ARCH_HJEPA => "hjepa",
        AWWM_ARCH_LVJEPA => "lvjepa",
        AWWM_ARCH_SLOT_CJEPA => "slot_cjepa",
        _ => "generic",
    }
}

// ---------------------------------------------------------------------------
// Function pointer type aliases — 1:1 with extern "C" exports in
// `src/cuda/awzeal_worldmodel_trt.cu`
// ---------------------------------------------------------------------------

pub type FnWmLoad = unsafe extern "C" fn(plan_path: *const c_char, device_id: c_int) -> *mut c_void;
pub type FnWmReload = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnWmIsLoaded = unsafe extern "C" fn(handle: *mut c_void) -> c_int;
pub type FnWmVramBytes = unsafe extern "C" fn(handle: *mut c_void) -> usize;
pub type FnWmGetDims = unsafe extern "C" fn(
    handle: *mut c_void,
    out_max_batch: *mut c_int,
    out_latent_dim: *mut c_int,
    out_action_dim: *mut c_int,
    out_max_horizon: *mut c_int,
    out_arch_flags: *mut c_int,
    out_gamma: *mut c_float,
) -> c_int;
pub type FnWmUnload = unsafe extern "C" fn(handle: *mut c_void);
pub type FnWmClose = unsafe extern "C" fn(handle: *mut c_void);
pub type FnWmRollout = unsafe extern "C" fn(
    handle: *mut c_void,
    z_init: *const c_float,
    actions: *const c_float,
    batch_size: c_int,
    horizon: c_int,
    gamma: c_float,
    preempt_flag: *mut c_int,
    out_z_final: *mut c_float,
    out_z_traj: *mut c_float,
    out_rewards: *mut c_float,
    out_sigmas: *mut c_float,
    out_dones: *mut c_float,
    out_cum_reward: *mut c_float,
) -> c_int;
pub type FnWmStep = unsafe extern "C" fn(
    handle: *mut c_void,
    z_in: *const c_float,
    action: *const c_float,
    batch_size: c_int,
    out_z_next: *mut c_float,
    out_reward: *mut c_float,
    out_sigma: *mut c_float,
    out_done: *mut c_float,
) -> c_int;
pub type FnWmBuildSelftestPlan = unsafe extern "C" fn(
    out_path: *const c_char,
    max_batch: c_int,
    latent_dim: c_int,
    action_dim: c_int,
    max_horizon: c_int,
    arch_id: c_int,
    fp16: c_int,
) -> c_int;

/// Pre-load TensorRT shared libraries with `RTLD_GLOBAL | RTLD_NOW` when present,
/// so `libawzeal_worldmodel.so` resolves `libnvinfer.so.10` even without `LD_LIBRARY_PATH`.
#[cfg(unix)]
fn preload_trt_libs(trt_lib_dir: Option<&Path>) -> Vec<Library> {
    let mut kept = Vec::new();
    let Some(dir) = trt_lib_dir else {
        return kept;
    };
    if !dir.is_dir() {
        return kept;
    }
    let flags = libloading::os::unix::RTLD_NOW | libloading::os::unix::RTLD_GLOBAL;
    for name in [
        "libnvinfer.so.10",
        "libnvinfer_plugin.so.10",
        "libnvonnxparser.so.10",
    ] {
        let p = dir.join(name);
        if p.is_file() {
            if let Ok(unix_lib) = unsafe { libloading::os::unix::Library::open(Some(&p), flags) } {
                kept.push(Library::from(unix_lib));
            }
        }
    }
    kept
}

#[cfg(not(unix))]
fn preload_trt_libs(_trt_lib_dir: Option<&Path>) -> Vec<Library> {
    Vec::new()
}

/// Loaded `libawzeal_worldmodel.so` library with resolved function pointers.
pub struct WorldModelLib {
    _trt_deps: Vec<Library>,
    _lib: Library,
    pub path: PathBuf,
    pub wm_load: FnWmLoad,
    pub wm_reload: FnWmReload,
    pub wm_is_loaded: FnWmIsLoaded,
    pub wm_vram_bytes: FnWmVramBytes,
    pub wm_get_dims: FnWmGetDims,
    pub wm_unload: FnWmUnload,
    pub wm_close: FnWmClose,
    pub wm_rollout: FnWmRollout,
    pub wm_step: FnWmStep,
    pub wm_build_selftest_plan: Option<FnWmBuildSelftestPlan>,
}

// SAFETY: Resolved function pointers are static code addresses valid for the lifetime of `_lib`.
unsafe impl Send for WorldModelLib {}
unsafe impl Sync for WorldModelLib {}

impl WorldModelLib {
    pub fn load(path: impl AsRef<Path>, trt_lib_dir: Option<&Path>) -> Result<Arc<Self>> {
        let path = path.as_ref().to_path_buf();
        if !path.is_file() {
            return Err(ZealError::Library(format!(
                "worldmodel library not found: {}",
                path.display()
            )));
        }
        let trt_deps = preload_trt_libs(trt_lib_dir);
        let lib = unsafe { Library::new(&path) }
            .map_err(|e| ZealError::Library(format!("{}: {e}", path.display())))?;

        macro_rules! sym {
            ($name:literal, $ty:ty) => {{
                let s: libloading::Symbol<$ty> = unsafe { lib.get($name) }.map_err(|_| {
                    ZealError::MissingSymbol(std::str::from_utf8($name).unwrap_or("?"))
                })?;
                *s
            }};
        }

        let wm_load = sym!(b"awzeal_wm_load\0", FnWmLoad);
        let wm_reload = sym!(b"awzeal_wm_reload\0", FnWmReload);
        let wm_is_loaded = sym!(b"awzeal_wm_is_loaded\0", FnWmIsLoaded);
        let wm_vram_bytes = sym!(b"awzeal_wm_vram_bytes\0", FnWmVramBytes);
        let wm_get_dims = sym!(b"awzeal_wm_get_dims\0", FnWmGetDims);
        let wm_unload = sym!(b"awzeal_wm_unload\0", FnWmUnload);
        let wm_close = sym!(b"awzeal_wm_close\0", FnWmClose);
        let wm_rollout = sym!(b"awzeal_wm_rollout\0", FnWmRollout);
        let wm_step = sym!(b"awzeal_wm_step\0", FnWmStep);
        let wm_build_selftest_plan: Option<FnWmBuildSelftestPlan> = unsafe {
            lib.get::<FnWmBuildSelftestPlan>(b"awzeal_wm_build_selftest_plan\0")
                .ok()
                .map(|s| *s)
        };

        Ok(Arc::new(Self {
            _trt_deps: trt_deps,
            _lib: lib,
            path,
            wm_load,
            wm_reload,
            wm_is_loaded,
            wm_vram_bytes,
            wm_get_dims,
            wm_unload,
            wm_close,
            wm_rollout,
            wm_step,
            wm_build_selftest_plan,
        }))
    }
}

/// Static dimensions extracted from the `"AWWM"` v1 `.plan` bundle header.
#[derive(Debug, Clone, Copy, Serialize, Deserialize, PartialEq)]
pub struct WmDims {
    pub max_batch: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub max_horizon: usize,
    pub arch_flags: i32,
    pub gamma: f32,
}

impl WmDims {
    pub fn arch_name(&self) -> &'static str {
        wm_arch_name(self.arch_flags)
    }
}

/// Live telemetry snapshot for an embedded `WorldModelEngine`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WmStatus {
    pub plan_path: String,
    pub lib_path: String,
    pub device_id: i32,
    pub lane: &'static str,
    pub arch: &'static str,
    pub plan_tier: &'static str,
    pub loaded: bool,
    pub on_demand: bool,
    pub vram_bytes: usize,
    pub vram_mb: f64,
    pub max_batch: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub max_horizon: usize,
    pub gamma: f32,
    pub total_rollouts: u64,
    pub total_futures_simulated: u64,
    pub total_preempted: u64,
    pub last_latency_ms: f64,
}

/// Output of a multi-step batched latent rollout in VRAM.
#[derive(Debug, Clone)]
pub struct WmRolloutOutput {
    pub batch_size: usize,
    pub horizon: usize,
    pub latent_dim: usize,
    pub action_dim: usize,
    pub gamma: f32,
    /// Flat `[batch_size * latent_dim]`.
    pub z_final: Vec<f32>,
    /// Optional flat `[batch_size * horizon * latent_dim]`.
    pub z_trajectory: Option<Vec<f32>>,
    /// Flat `[batch_size * horizon]`.
    pub rewards: Vec<f32>,
    /// Flat `[batch_size * horizon]`, strictly `>= 0`.
    pub uncertainty_sigma: Vec<f32>,
    /// Flat `[batch_size * horizon]`, strictly in `[0, 1]`.
    pub done_prob: Vec<f32>,
    /// Flat `[batch_size]`.
    pub cumulative_reward: Vec<f32>,
    pub best_future_idx: usize,
    pub exec_ms: f64,
    pub per_step_ms: f64,
    pub vram_mb: f64,
}

/// Reusable scratch buffers to eliminate per-rollout heap churn.
#[derive(Default)]
struct WmScratch {
    z_final: Vec<f32>,
    z_traj: Vec<f32>,
    rewards: Vec<f32>,
    sigmas: Vec<f32>,
    dones: Vec<f32>,
    cum_reward: Vec<f32>,
}

struct WmInner {
    ctx: *mut c_void,
    scratch: WmScratch,
    last_latency_ms: f64,
}

// SAFETY: Access to `ctx` is exclusively serialized behind `Mutex<WmInner>`.
unsafe impl Send for WmInner {}

/// Thread-safe, zero-Python TensorRT world-model engine embedded directly inside `awzeal-d`.
pub struct WorldModelEngine {
    lib: Arc<WorldModelLib>,
    plan_path: PathBuf,
    device_id: i32,
    on_demand: bool,
    dims: WmDims,
    inner: Mutex<WmInner>,
    preempt_flag: AtomicI32,
    total_rollouts: AtomicU64,
    total_futures_simulated: AtomicU64,
    total_preempted: AtomicU64,
}

// SAFETY: `WmInner` is `Send` and guarded by `Mutex`; all other fields are `Send + Sync`.
unsafe impl Send for WorldModelEngine {}
unsafe impl Sync for WorldModelEngine {}

impl WorldModelEngine {
    pub fn load(
        lib: Arc<WorldModelLib>,
        plan_path: impl AsRef<Path>,
        device_id: i32,
        on_demand: bool,
    ) -> Result<Arc<Self>> {
        let plan_path = plan_path.as_ref().to_path_buf();
        if !plan_path.is_file() {
            return Err(ZealError::InvalidArgument(format!(
                "AWWM plan file not found: {}",
                plan_path.display()
            )));
        }
        let c_plan = CString::new(plan_path.to_string_lossy().as_bytes())
            .map_err(|e| ZealError::InvalidArgument(format!("invalid plan path: {e}")))?;

        let ctx = unsafe { (lib.wm_load)(c_plan.as_ptr(), device_id) };
        if ctx.is_null() {
            return Err(ZealError::NullHandle {
                func: "awzeal_wm_load",
            });
        }

        let mut max_batch: c_int = 0;
        let mut latent_dim: c_int = 0;
        let mut action_dim: c_int = 0;
        let mut max_horizon: c_int = 0;
        let mut arch_flags: c_int = 0;
        let mut gamma: c_float = 0.99;

        let rc = unsafe {
            (lib.wm_get_dims)(
                ctx,
                &mut max_batch,
                &mut latent_dim,
                &mut action_dim,
                &mut max_horizon,
                &mut arch_flags,
                &mut gamma,
            )
        };
        if rc != 0 || max_batch <= 0 || latent_dim <= 0 || action_dim <= 0 || max_horizon <= 0 {
            unsafe { (lib.wm_close)(ctx) };
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_wm_get_dims",
                rc: rc as i64,
            });
        }

        if on_demand {
            unsafe { (lib.wm_unload)(ctx) };
        }

        let dims = WmDims {
            max_batch: max_batch as usize,
            latent_dim: latent_dim as usize,
            action_dim: action_dim as usize,
            max_horizon: max_horizon as usize,
            arch_flags,
            gamma: if gamma > 0.0 && gamma <= 1.0 {
                gamma
            } else {
                0.99
            },
        };

        Ok(Arc::new(Self {
            lib,
            plan_path,
            device_id,
            on_demand,
            dims,
            inner: Mutex::new(WmInner {
                ctx,
                scratch: WmScratch::default(),
                last_latency_ms: 0.0,
            }),
            preempt_flag: AtomicI32::new(0),
            total_rollouts: AtomicU64::new(0),
            total_futures_simulated: AtomicU64::new(0),
            total_preempted: AtomicU64::new(0),
        }))
    }

    pub fn dims(&self) -> WmDims {
        self.dims
    }

    pub fn plan_path(&self) -> &Path {
        &self.plan_path
    }

    pub fn plan_tier(&self) -> &'static str {
        let name = self
            .plan_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("")
            .to_ascii_lowercase();
        if name.contains("selftest") {
            "selftest"
        } else {
            "real"
        }
    }

    pub fn is_loaded(&self) -> bool {
        let guard = self.inner.lock().expect("wm mutex poisoned");
        unsafe { (self.lib.wm_is_loaded)(guard.ctx) != 0 }
    }

    pub fn vram_bytes(&self) -> usize {
        let guard = self.inner.lock().expect("wm mutex poisoned");
        unsafe { (self.lib.wm_vram_bytes)(guard.ctx) }
    }

    pub fn preempt(&self) {
        self.preempt_flag.store(1, Ordering::Release);
    }

    pub fn clear_preempt(&self) {
        self.preempt_flag.store(0, Ordering::Release);
    }

    pub fn unload(&self) {
        let guard = self.inner.lock().expect("wm mutex poisoned");
        unsafe { (self.lib.wm_unload)(guard.ctx) };
    }

    pub fn reload(&self) -> Result<()> {
        let guard = self.inner.lock().expect("wm mutex poisoned");
        let rc = unsafe { (self.lib.wm_reload)(guard.ctx) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_wm_reload",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn status(&self) -> WmStatus {
        let (loaded, vram_bytes, last_latency_ms) = {
            let guard = self.inner.lock().expect("wm mutex poisoned");
            let loaded = unsafe { (self.lib.wm_is_loaded)(guard.ctx) != 0 };
            let vram = unsafe { (self.lib.wm_vram_bytes)(guard.ctx) };
            (loaded, vram, guard.last_latency_ms)
        };
        WmStatus {
            plan_path: self.plan_path.display().to_string(),
            lib_path: self.lib.path.display().to_string(),
            device_id: self.device_id,
            lane: "WM_LANE_P2",
            arch: self.dims.arch_name(),
            plan_tier: self.plan_tier(),
            loaded,
            on_demand: self.on_demand,
            vram_bytes,
            vram_mb: ((vram_bytes as f64 / 1_048_576.0) * 100.0).round() / 100.0,
            max_batch: self.dims.max_batch,
            latent_dim: self.dims.latent_dim,
            action_dim: self.dims.action_dim,
            max_horizon: self.dims.max_horizon,
            gamma: self.dims.gamma,
            total_rollouts: self.total_rollouts.load(Ordering::Relaxed),
            total_futures_simulated: self.total_futures_simulated.load(Ordering::Relaxed),
            total_preempted: self.total_preempted.load(Ordering::Relaxed),
            last_latency_ms,
        }
    }

    /// Execute `batch_size` parallel imagined futures over `horizon` steps in VRAM.
    ///
    /// - `z_init`: flat `[batch_size * latent_dim]`
    /// - `actions`: flat `[batch_size * horizon * action_dim]`
    pub fn rollout(
        &self,
        z_init: &[f32],
        actions: &[f32],
        batch_size: usize,
        horizon: usize,
        gamma: Option<f32>,
        return_trajectory: bool,
    ) -> Result<WmRolloutOutput> {
        let d = self.dims.latent_dim;
        let a = self.dims.action_dim;
        if batch_size == 0 || batch_size > self.dims.max_batch {
            return Err(ZealError::InvalidArgument(format!(
                "batch_size={batch_size} outside 1..={}",
                self.dims.max_batch
            )));
        }
        if horizon == 0 || horizon > self.dims.max_horizon {
            return Err(ZealError::InvalidArgument(format!(
                "horizon={horizon} outside 1..={}",
                self.dims.max_horizon
            )));
        }
        let expected_z = batch_size * d;
        let expected_a = batch_size * horizon * a;
        if z_init.len() != expected_z {
            return Err(ZealError::InvalidArgument(format!(
                "z_init len {} != expected {} (B={batch_size}, D={d})",
                z_init.len(),
                expected_z
            )));
        }
        if actions.len() != expected_a {
            return Err(ZealError::InvalidArgument(format!(
                "actions len {} != expected {} (B={batch_size}, H={horizon}, A={a})",
                actions.len(),
                expected_a
            )));
        }
        if !z_init.iter().all(|v| v.is_finite()) {
            return Err(ZealError::InvalidArgument(
                "z_init contains non-finite value".into(),
            ));
        }
        if !actions.iter().all(|v| v.is_finite()) {
            return Err(ZealError::InvalidArgument(
                "actions contains non-finite value".into(),
            ));
        }

        let eff_gamma = match gamma {
            Some(g) if g.is_finite() && g > 0.0 && g <= 1.0 => g,
            Some(g) => {
                return Err(ZealError::InvalidArgument(format!(
                    "gamma={g} must be in (0, 1]"
                )))
            }
            None => self.dims.gamma,
        };

        let mut guard = self.inner.lock().expect("wm mutex poisoned");
        let WmInner {
            ctx,
            scratch,
            last_latency_ms,
        } = &mut *guard;

        if unsafe { (self.lib.wm_is_loaded)(*ctx) == 0 } {
            let rc = unsafe { (self.lib.wm_reload)(*ctx) };
            if rc != 0 {
                return Err(ZealError::FfiCallFailed {
                    func: "awzeal_wm_reload",
                    rc: rc as i64,
                });
            }
        }

        let bh = batch_size * horizon;
        scratch.z_final.resize(expected_z, 0.0);
        scratch.rewards.resize(bh, 0.0);
        scratch.sigmas.resize(bh, 0.0);
        scratch.dones.resize(bh, 0.0);
        scratch.cum_reward.resize(batch_size, 0.0);
        let traj_ptr = if return_trajectory {
            scratch.z_traj.resize(bh * d, 0.0);
            scratch.z_traj.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };

        let mut pflag: c_int = self.preempt_flag.load(Ordering::Acquire);
        let t0 = Instant::now();
        let rc = unsafe {
            (self.lib.wm_rollout)(
                *ctx,
                z_init.as_ptr(),
                actions.as_ptr(),
                batch_size as c_int,
                horizon as c_int,
                eff_gamma,
                &mut pflag as *mut c_int,
                scratch.z_final.as_mut_ptr(),
                traj_ptr,
                scratch.rewards.as_mut_ptr(),
                scratch.sigmas.as_mut_ptr(),
                scratch.dones.as_mut_ptr(),
                scratch.cum_reward.as_mut_ptr(),
            )
        };
        let exec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        let vram_bytes = unsafe { (self.lib.wm_vram_bytes)(*ctx) };

        if rc == AWZEAL_WM_ERR_PREEMPTED {
            self.total_preempted.fetch_add(1, Ordering::Relaxed);
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_wm_rollout(preempted)",
                rc: rc as i64,
            });
        }
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_wm_rollout",
                rc: rc as i64,
            });
        }

        *last_latency_ms = (exec_ms * 1000.0).round() / 1000.0;
        self.total_rollouts.fetch_add(1, Ordering::Relaxed);
        self.total_futures_simulated
            .fetch_add((batch_size * horizon) as u64, Ordering::Relaxed);

        let z_final = scratch.z_final.clone();
        let z_trajectory = if return_trajectory {
            Some(scratch.z_traj.clone())
        } else {
            None
        };
        let rewards = scratch.rewards.clone();
        let uncertainty_sigma = scratch.sigmas.clone();
        let done_prob = scratch.dones.clone();
        let cumulative_reward = scratch.cum_reward.clone();

        if self.on_demand {
            unsafe { (self.lib.wm_unload)(*ctx) };
        }

        let best_future_idx = cumulative_reward
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.total_cmp(b))
            .map(|(i, _)| i)
            .unwrap_or(0);

        Ok(WmRolloutOutput {
            batch_size,
            horizon,
            latent_dim: d,
            action_dim: a,
            gamma: eff_gamma,
            z_final,
            z_trajectory,
            rewards,
            uncertainty_sigma,
            done_prob,
            cumulative_reward,
            best_future_idx,
            exec_ms,
            per_step_ms: exec_ms / (horizon as f64),
            vram_mb: ((vram_bytes as f64 / 1_048_576.0) * 100.0).round() / 100.0,
        })
    }
}

impl Drop for WorldModelEngine {
    fn drop(&mut self) {
        if let Ok(mut guard) = self.inner.lock() {
            if !guard.ctx.is_null() {
                unsafe { (self.lib.wm_close)(guard.ctx) };
                guard.ctx = std::ptr::null_mut();
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn arch_name_decodes_low_byte() {
        assert_eq!(wm_arch_name(AWWM_ARCH_GENERIC), "generic");
        assert_eq!(wm_arch_name(AWWM_ARCH_JEPA), "jepa");
        assert_eq!(wm_arch_name(AWWM_ARCH_DREAMER), "dreamer");
        assert_eq!(wm_arch_name(AWWM_ARCH_RSSM), "rssm");
        assert_eq!(wm_arch_name(0x0100 | AWWM_ARCH_JEPA), "jepa");
    }

    #[test]
    fn load_missing_library_fails_closed() {
        let err = WorldModelLib::load("/nonexistent/libawzeal_worldmodel.so", None)
            .err()
            .expect("missing lib must fail");
        assert!(err.to_string().contains("not found"));
    }
}
