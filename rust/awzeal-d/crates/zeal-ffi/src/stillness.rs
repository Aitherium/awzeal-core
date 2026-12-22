//! Zero-PyTorch Rust FFI bindings for Anima Stillness (`libawzeal_stillness.so` / `_cpu.so`).
//!
//! Wraps the Level 2 Latent Recurrent-Depth Bridge + Coupled JEPA Energy/Halting Head C/CUDA
//! shared library (`src/stillness/awzeal_stillness.h`) via dynamic `libloading::Library` so
//! `awzeal-d` has zero link-time CUDA dependency and works on both GPU and CPU-only hosts.

use libloading::Library;
use serde::Serialize;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_double, c_float, c_int, c_void};
use std::path::Path;
use std::sync::Arc;

pub const DEFAULT_STILLNESS_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_stillness.so";
pub const DEFAULT_STILLNESS_CPU_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_stillness_cpu.so";

pub const AWZ_STILL_OK: i32 = 0;
pub const AWZ_STILL_CONTINUE: i32 = 0;
pub const AWZ_STILL_HALT: i32 = 1;
pub const AWZ_STILL_ANSWER: i32 = 2;
pub const AWZ_STILL_ABSTAIN: i32 = 3;

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct RawStillnessInfo {
    pub abi_version: u32,
    pub format_version: u32,
    pub hidden_size: u32,
    pub bottleneck: u32,
    pub latent_dim: u32,
    pub halt_hidden: u32,
    pub trained_max_loops: u32,
    pub core_start: u32,
    pub core_end: u32,
    pub num_layers: u32,
    pub lora_rank: u32,
    pub lora_count: u32,
    pub lora_alpha: c_double,
    pub halt_prob_threshold: c_double,
    pub abstain_prob_threshold: c_double,
    pub jepa_energy_threshold: c_double,
    pub abstain_energy_mult: c_double,
    pub bridge_rms_eps: c_float,
    pub wm_rms_eps: c_float,
    pub gate: c_float,
    pub source_bytes: u64,
    pub base_model_id: [c_char; 128],
    pub source_sha256: [c_char; 72],
    pub bridge_dtype: [c_char; 8],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Serialize)]
pub struct StillnessPolicy {
    pub max_k: c_int,
    pub halt_prob: c_double,
    pub halt_energy: c_double,
    pub abstain_prob: c_double,
    pub abstain_energy: c_double,
}

#[derive(Debug, Clone, Serialize)]
pub struct StillnessInfo {
    pub abi_version: u32,
    pub format_version: u32,
    pub hidden_size: usize,
    pub bottleneck: usize,
    pub latent_dim: usize,
    pub halt_hidden: usize,
    pub trained_max_loops: usize,
    pub core_start: usize,
    pub core_end: usize,
    pub num_layers: usize,
    pub lora_rank: usize,
    pub lora_count: usize,
    pub lora_alpha: f64,
    pub halt_prob_threshold: f64,
    pub abstain_prob_threshold: f64,
    pub jepa_energy_threshold: f64,
    pub abstain_energy_mult: f64,
    pub bridge_rms_eps: f32,
    pub wm_rms_eps: f32,
    pub gate: f32,
    pub source_bytes: u64,
    pub base_model_id: String,
    pub source_sha256: String,
    pub bridge_dtype: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct StillnessWmResult {
    pub z: Vec<f32>,
    pub energy: f32,
    pub logit: f32,
    pub p_correct: f32,
    pub verdict: &'static str,
    pub verdict_code: i32,
}

pub fn stillness_verdict_name(code: i32) -> &'static str {
    match code {
        AWZ_STILL_CONTINUE => "continue",
        AWZ_STILL_HALT => "halt",
        AWZ_STILL_ANSWER => "answer",
        AWZ_STILL_ABSTAIN => "abstain",
        _ => "unknown",
    }
}

fn cbuf_to_string(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&c| c != 0)
        .map(|&c| c as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

type FnLoad = unsafe extern "C" fn(*const c_char, *mut *mut c_void, *mut c_char, usize) -> c_int;
type FnFree = unsafe extern "C" fn(*mut c_void);
type FnGetInfo = unsafe extern "C" fn(*const c_void, *mut RawStillnessInfo) -> c_int;
type FnDefaultPolicy = unsafe extern "C" fn(*const c_void, *mut StillnessPolicy);
type FnDecide = unsafe extern "C" fn(*const StillnessPolicy, c_int, c_float, c_float) -> c_int;
type FnSigmoid = unsafe extern "C" fn(c_float) -> c_float;
type FnBridgeCpu = unsafe extern "C" fn(
    *const c_void,
    *const c_float,
    *const c_float,
    c_int,
    c_int,
    *mut c_float,
) -> c_int;
type FnWmCpu = unsafe extern "C" fn(
    *const c_void,
    *const c_float,
    c_int,
    c_int,
    *mut c_float,
    *mut c_float,
    *mut c_float,
) -> c_int;
type FnHasCuda = unsafe extern "C" fn() -> c_int;
type FnGpuCreate = unsafe extern "C" fn(
    *const c_void,
    c_int,
    c_int,
    *mut *mut c_void,
    *mut c_char,
    usize,
) -> c_int;
type FnGpuDestroy = unsafe extern "C" fn(*mut c_void);
type FnGpuBytes = unsafe extern "C" fn(*const c_void) -> usize;
type FnGpuBridgeHost = unsafe extern "C" fn(
    *mut c_void,
    *const c_float,
    *const c_float,
    c_int,
    c_int,
    *mut c_float,
) -> c_int;
type FnGpuWmHost = unsafe extern "C" fn(
    *mut c_void,
    *const c_float,
    c_int,
    c_int,
    *mut c_float,
    *mut c_float,
    *mut c_float,
) -> c_int;

pub struct StillnessLib {
    _lib: Library,
    load: FnLoad,
    free: FnFree,
    get_info: FnGetInfo,
    default_policy: FnDefaultPolicy,
    decide: FnDecide,
    sigmoid: FnSigmoid,
    bridge_cpu: FnBridgeCpu,
    wm_cpu: FnWmCpu,
    has_cuda: FnHasCuda,
    gpu_create: FnGpuCreate,
    gpu_destroy: FnGpuDestroy,
    gpu_bytes: FnGpuBytes,
    gpu_bridge_host: FnGpuBridgeHost,
    gpu_wm_host: FnGpuWmHost,
}

unsafe impl Send for StillnessLib {}
unsafe impl Sync for StillnessLib {}

impl StillnessLib {
    pub fn open(path: impl AsRef<Path>) -> Result<Arc<Self>, String> {
        let p = path.as_ref();
        let lib = unsafe { Library::new(p) }
            .map_err(|e| format!("failed to dlopen {}: {e}", p.display()))?;
        unsafe {
            let load = *lib.get::<FnLoad>(b"awz_stillness_load\0").map_err(|e| e.to_string())?;
            let free = *lib.get::<FnFree>(b"awz_stillness_free\0").map_err(|e| e.to_string())?;
            let get_info = *lib
                .get::<FnGetInfo>(b"awz_stillness_get_info\0")
                .map_err(|e| e.to_string())?;
            let default_policy = *lib
                .get::<FnDefaultPolicy>(b"awz_stillness_default_policy\0")
                .map_err(|e| e.to_string())?;
            let decide = *lib
                .get::<FnDecide>(b"awz_stillness_decide\0")
                .map_err(|e| e.to_string())?;
            let sigmoid = *lib
                .get::<FnSigmoid>(b"awz_stillness_sigmoid\0")
                .map_err(|e| e.to_string())?;
            let bridge_cpu = *lib
                .get::<FnBridgeCpu>(b"awz_stillness_bridge_cpu\0")
                .map_err(|e| e.to_string())?;
            let wm_cpu = *lib
                .get::<FnWmCpu>(b"awz_stillness_wm_cpu\0")
                .map_err(|e| e.to_string())?;
            let has_cuda = *lib
                .get::<FnHasCuda>(b"awz_stillness_has_cuda\0")
                .map_err(|e| e.to_string())?;
            let gpu_create = *lib
                .get::<FnGpuCreate>(b"awz_stillness_gpu_create\0")
                .map_err(|e| e.to_string())?;
            let gpu_destroy = *lib
                .get::<FnGpuDestroy>(b"awz_stillness_gpu_destroy\0")
                .map_err(|e| e.to_string())?;
            let gpu_bytes = *lib
                .get::<FnGpuBytes>(b"awz_stillness_gpu_bytes\0")
                .map_err(|e| e.to_string())?;
            let gpu_bridge_host = *lib
                .get::<FnGpuBridgeHost>(b"awz_stillness_gpu_bridge_host\0")
                .map_err(|e| e.to_string())?;
            let gpu_wm_host = *lib
                .get::<FnGpuWmHost>(b"awz_stillness_gpu_wm_host\0")
                .map_err(|e| e.to_string())?;
            Ok(Arc::new(Self {
                _lib: lib,
                load,
                free,
                get_info,
                default_policy,
                decide,
                sigmoid,
                bridge_cpu,
                wm_cpu,
                has_cuda,
                gpu_create,
                gpu_destroy,
                gpu_bytes,
                gpu_bridge_host,
                gpu_wm_host,
            }))
        }
    }

    pub fn has_cuda(&self) -> bool {
        unsafe { (self.has_cuda)() != 0 }
    }
}

pub struct StillnessEngine {
    lib: Arc<StillnessLib>,
    handle: *mut c_void,
    gpu: *mut c_void,
    info: StillnessInfo,
    gpu_bytes: usize,
}

unsafe impl Send for StillnessEngine {}
unsafe impl Sync for StillnessEngine {}

impl StillnessEngine {
    pub fn load(
        lib: Arc<StillnessLib>,
        sidecar_path: impl AsRef<Path>,
        use_cuda: bool,
        cuda_device: i32,
    ) -> Result<Self, String> {
        let path_str = sidecar_path.as_ref().to_string_lossy();
        let c_path =
            CString::new(path_str.as_ref()).map_err(|_| "sidecar path contains NUL".to_string())?;
        let mut handle: *mut c_void = std::ptr::null_mut();
        let mut err_buf = [0 as c_char; 256];
        let rc = unsafe {
            (lib.load)(
                c_path.as_ptr(),
                &mut handle,
                err_buf.as_mut_ptr(),
                err_buf.len(),
            )
        };
        if rc != AWZ_STILL_OK || handle.is_null() {
            let msg = unsafe { CStr::from_ptr(err_buf.as_ptr()).to_string_lossy().into_owned() };
            return Err(format!("awz_stillness_load failed (rc={rc}): {msg}"));
        }

        let mut raw = unsafe { std::mem::zeroed::<RawStillnessInfo>() };
        let irc = unsafe { (lib.get_info)(handle, &mut raw) };
        if irc != AWZ_STILL_OK {
            unsafe { (lib.free)(handle) };
            return Err(format!("awz_stillness_get_info failed (rc={irc})"));
        }
        let info = StillnessInfo {
            abi_version: raw.abi_version,
            format_version: raw.format_version,
            hidden_size: raw.hidden_size as usize,
            bottleneck: raw.bottleneck as usize,
            latent_dim: raw.latent_dim as usize,
            halt_hidden: raw.halt_hidden as usize,
            trained_max_loops: raw.trained_max_loops as usize,
            core_start: raw.core_start as usize,
            core_end: raw.core_end as usize,
            num_layers: raw.num_layers as usize,
            lora_rank: raw.lora_rank as usize,
            lora_count: raw.lora_count as usize,
            lora_alpha: raw.lora_alpha,
            halt_prob_threshold: raw.halt_prob_threshold,
            abstain_prob_threshold: raw.abstain_prob_threshold,
            jepa_energy_threshold: raw.jepa_energy_threshold,
            abstain_energy_mult: raw.abstain_energy_mult,
            bridge_rms_eps: raw.bridge_rms_eps,
            wm_rms_eps: raw.wm_rms_eps,
            gate: raw.gate,
            source_bytes: raw.source_bytes,
            base_model_id: cbuf_to_string(&raw.base_model_id),
            source_sha256: cbuf_to_string(&raw.source_sha256),
            bridge_dtype: cbuf_to_string(&raw.bridge_dtype),
        };

        let mut gpu: *mut c_void = std::ptr::null_mut();
        let mut gpu_bytes = 0usize;
        if use_cuda && lib.has_cuda() {
            let mut gerr = [0 as c_char; 256];
            let grc = unsafe {
                (lib.gpu_create)(handle, cuda_device, 0, &mut gpu, gerr.as_mut_ptr(), gerr.len())
            };
            if grc == AWZ_STILL_OK && !gpu.is_null() {
                gpu_bytes = unsafe { (lib.gpu_bytes)(gpu) };
            }
        }

        Ok(Self {
            lib,
            handle,
            gpu,
            info,
            gpu_bytes,
        })
    }

    pub fn info(&self) -> &StillnessInfo {
        &self.info
    }

    pub fn cuda_active(&self) -> bool {
        !self.gpu.is_null()
    }

    pub fn gpu_bytes(&self) -> usize {
        self.gpu_bytes
    }

    pub fn default_policy(&self) -> StillnessPolicy {
        let mut p = StillnessPolicy {
            max_k: 3,
            halt_prob: 0.72,
            halt_energy: 0.35,
            abstain_prob: 0.45,
            abstain_energy: 0.35 * 1.6,
        };
        unsafe { (self.lib.default_policy)(self.handle, &mut p) };
        p
    }

    pub fn decide(&self, policy: &StillnessPolicy, k: i32, p_correct: f32, energy: f32) -> i32 {
        unsafe { (self.lib.decide)(policy, k, p_correct, energy) }
    }

    pub fn eval_wm(
        &self,
        pooled: &[f32],
        loop_k: i32,
        policy: &StillnessPolicy,
    ) -> Result<StillnessWmResult, String> {
        if pooled.len() != self.info.hidden_size {
            return Err(format!(
                "pooled len {} != hidden_size {}",
                pooled.len(),
                self.info.hidden_size
            ));
        }
        let mut z = vec![0.0f32; self.info.latent_dim];
        let mut energy = 0.0f32;
        let mut logit = 0.0f32;
        let rc = if !self.gpu.is_null() {
            unsafe {
                (self.lib.gpu_wm_host)(
                    self.gpu,
                    pooled.as_ptr(),
                    1,
                    loop_k,
                    z.as_mut_ptr(),
                    &mut energy,
                    &mut logit,
                )
            }
        } else {
            unsafe {
                (self.lib.wm_cpu)(
                    self.handle,
                    pooled.as_ptr(),
                    1,
                    loop_k,
                    z.as_mut_ptr(),
                    &mut energy,
                    &mut logit,
                )
            }
        };
        if rc != AWZ_STILL_OK {
            return Err(format!("stillness wm failed (rc={rc})"));
        }
        let p_correct = unsafe { (self.lib.sigmoid)(logit) };
        let verdict_code = self.decide(policy, loop_k, p_correct, energy);
        Ok(StillnessWmResult {
            z,
            energy,
            logit,
            p_correct,
            verdict: stillness_verdict_name(verdict_code),
            verdict_code,
        })
    }

    pub fn eval_bridge(
        &self,
        h_prelude: &[f32],
        h_prev: &[f32],
        loop_idx: i32,
    ) -> Result<Vec<f32>, String> {
        let h = self.info.hidden_size;
        if h_prelude.is_empty() || h_prelude.len() != h_prev.len() || h_prelude.len() % h != 0 {
            return Err(format!(
                "bridge input length must be a non-zero multiple of hidden_size ({h})"
            ));
        }
        let n_tokens = (h_prelude.len() / h) as i32;
        let mut out = vec![0.0f32; h_prelude.len()];
        let rc = if !self.gpu.is_null() {
            unsafe {
                (self.lib.gpu_bridge_host)(
                    self.gpu,
                    h_prelude.as_ptr(),
                    h_prev.as_ptr(),
                    n_tokens,
                    loop_idx,
                    out.as_mut_ptr(),
                )
            }
        } else {
            unsafe {
                (self.lib.bridge_cpu)(
                    self.handle,
                    h_prelude.as_ptr(),
                    h_prev.as_ptr(),
                    n_tokens,
                    loop_idx,
                    out.as_mut_ptr(),
                )
            }
        };
        if rc != AWZ_STILL_OK {
            return Err(format!("stillness bridge failed (rc={rc})"));
        }
        Ok(out)
    }
}

impl Drop for StillnessEngine {
    fn drop(&mut self) {
        if !self.gpu.is_null() {
            unsafe { (self.lib.gpu_destroy)(self.gpu) };
            self.gpu = std::ptr::null_mut();
        }
        if !self.handle.is_null() {
            unsafe { (self.lib.free)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}
