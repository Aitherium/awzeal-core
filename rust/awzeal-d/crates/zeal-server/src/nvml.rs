//! Direct `dlopen("libnvidia-ml.so.1")` GPU telemetry with WSL2 `/dev/dxg` deadlock isolation.
//!
//! Zero Python, zero `nvidia-smi` CLI. On native Linux (or mock/non-CUDA processes), polls NVML
//! directly in a dedicated background thread via `libloading::Library::new`. On WSL2 when CUDA
//! is active in the parent process, spawns `current_exe() --nvml-helper` so the NVML `/dev/dxg`
//! handle lives in a separate process and can never deadlock CUDA Graphs.

use libloading::Library;
use parking_lot::RwLock;
use serde::{Deserialize, Serialize};
use std::ffi::{CStr, c_char, c_int, c_uint, c_ulonglong, c_void};
use std::io::{BufRead, BufReader, Write};
use std::process::{Child, Command, Stdio};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

const NVML_CANDIDATES: &[&str] = &[
    "libnvidia-ml.so.1",
    "/usr/lib/x86_64-linux-gnu/libnvidia-ml.so.1",
    "/usr/lib/wsl/lib/libnvidia-ml.so.1",
];

#[repr(C)]
#[derive(Default)]
struct NvmlMemory {
    total: c_ulonglong,
    free: c_ulonglong,
    used: c_ulonglong,
}

#[repr(C)]
#[derive(Default)]
struct NvmlUtilization {
    gpu: c_uint,
    memory: c_uint,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct NvmlSnapshot {
    pub nvml_available: bool,
    pub gpu_name: Option<String>,
    pub vram_total_mb: Option<f64>,
    pub vram_used_mb: Option<f64>,
    pub vram_free_mb: Option<f64>,
    pub gpu_util_pct: Option<u32>,
    pub mem_util_pct: Option<u32>,
    pub temp_c: Option<u32>,
}

type FnNvmlInitV2 = unsafe extern "C" fn() -> c_int;
type FnNvmlShutdown = unsafe extern "C" fn() -> c_int;
type FnGetHandleByIndex = unsafe extern "C" fn(c_uint, *mut *mut c_void) -> c_int;
type FnGetName = unsafe extern "C" fn(*mut c_void, *mut c_char, c_uint) -> c_int;
type FnGetMemInfo = unsafe extern "C" fn(*mut c_void, *mut NvmlMemory) -> c_int;
type FnGetUtil = unsafe extern "C" fn(*mut c_void, *mut NvmlUtilization) -> c_int;
type FnGetTemp = unsafe extern "C" fn(*mut c_void, c_int, *mut c_uint) -> c_int;

pub struct DirectNvmlHandle {
    _lib: Library,
    handle: *mut c_void,
    gpu_name: Option<String>,
    fn_shutdown: Option<FnNvmlShutdown>,
    fn_mem: Option<FnGetMemInfo>,
    fn_util: Option<FnGetUtil>,
    fn_temp: Option<FnGetTemp>,
}

// Safety: DirectNvmlHandle is only used by one thread at a time (either the NVML poller thread
// or the isolated --nvml-helper subprocess).
unsafe impl Send for DirectNvmlHandle {}

impl DirectNvmlHandle {
    /// Attempt to dynamically load `libnvidia-ml.so.1` via `dlopen` and open `device_index`.
    pub fn open(device_index: u32) -> Option<Self> {
        for &path in NVML_CANDIDATES {
            let lib = match unsafe { Library::new(path) } {
                Ok(l) => l,
                Err(_) => continue,
            };
            unsafe {
                let init_fn: libloading::Symbol<FnNvmlInitV2> = match lib.get(b"nvmlInit_v2\0") {
                    Ok(f) => f,
                    Err(_) => continue,
                };
                if init_fn() != 0 {
                    continue;
                }
                let get_handle: libloading::Symbol<FnGetHandleByIndex> =
                    match lib.get(b"nvmlDeviceGetHandleByIndex_v2\0") {
                        Ok(f) => f,
                        Err(_) => continue,
                    };
                let mut dev: *mut c_void = std::ptr::null_mut();
                if get_handle(device_index, &mut dev) != 0 || dev.is_null() {
                    continue;
                }

                let mut gpu_name = None;
                if let Ok(get_name) = lib.get::<FnGetName>(b"nvmlDeviceGetName\0") {
                    let mut buf = [0u8; 96];
                    if get_name(dev, buf.as_mut_ptr() as *mut c_char, buf.len() as u32) == 0 {
                        if let Ok(s) = CStr::from_ptr(buf.as_ptr() as *const c_char).to_str() {
                            let trimmed = s.trim();
                            if !trimmed.is_empty() {
                                gpu_name = Some(trimmed.to_string());
                            }
                        }
                    }
                }

                let fn_shutdown = lib.get::<FnNvmlShutdown>(b"nvmlShutdown\0").ok().map(|s| *s);
                let fn_mem = lib
                    .get::<FnGetMemInfo>(b"nvmlDeviceGetMemoryInfo\0")
                    .ok()
                    .map(|s| *s);
                let fn_util = lib
                    .get::<FnGetUtil>(b"nvmlDeviceGetUtilizationRates\0")
                    .ok()
                    .map(|s| *s);
                let fn_temp = lib
                    .get::<FnGetTemp>(b"nvmlDeviceGetTemperature\0")
                    .ok()
                    .map(|s| *s);

                return Some(Self {
                    _lib: lib,
                    handle: dev,
                    gpu_name,
                    fn_shutdown,
                    fn_mem,
                    fn_util,
                    fn_temp,
                });
            }
        }
        None
    }

    pub fn poll(&self) -> NvmlSnapshot {
        let mut snap = NvmlSnapshot {
            nvml_available: true,
            gpu_name: self.gpu_name.clone(),
            ..Default::default()
        };
        unsafe {
            if let Some(f) = self.fn_mem {
                let mut m = NvmlMemory::default();
                if f(self.handle, &mut m) == 0 {
                    let mib = 1024.0 * 1024.0;
                    snap.vram_total_mb = Some((m.total as f64 / mib * 10.0).round() / 10.0);
                    snap.vram_used_mb = Some((m.used as f64 / mib * 10.0).round() / 10.0);
                    snap.vram_free_mb = Some((m.free as f64 / mib * 10.0).round() / 10.0);
                }
            }
            if let Some(f) = self.fn_util {
                let mut u = NvmlUtilization::default();
                if f(self.handle, &mut u) == 0 {
                    snap.gpu_util_pct = Some(u.gpu);
                    snap.mem_util_pct = Some(u.memory);
                }
            }
            if let Some(f) = self.fn_temp {
                let mut tc: c_uint = 0;
                if f(self.handle, 0, &mut tc) == 0 {
                    snap.temp_c = Some(tc);
                }
            }
        }
        snap
    }
}

impl Drop for DirectNvmlHandle {
    fn drop(&mut self) {
        if let Some(f) = self.fn_shutdown {
            unsafe {
                let _ = f();
            }
        }
    }
}

/// Entrypoint for `awzeal-d --nvml-helper`: polls NVML via direct `dlopen` and prints JSON lines.
pub fn run_nvml_helper_main(device_index: u32, interval_s: f64) -> i32 {
    let Some(nvml) = DirectNvmlHandle::open(device_index) else {
        return 0;
    };
    let sleep_dur = Duration::from_secs_f64(interval_s.max(0.5));
    let stdout = std::io::stdout();
    let mut out = stdout.lock();
    loop {
        let snap = nvml.poll();
        if let Ok(line) = serde_json::to_string(&snap) {
            if writeln!(out, "{line}").is_err() || out.flush().is_err() {
                break;
            }
        }
        thread::sleep(sleep_dur);
    }
    0
}

fn is_wsl2() -> bool {
    std::fs::read_to_string("/proc/version")
        .map(|v| {
            let low = v.to_ascii_lowercase();
            low.contains("microsoft") || low.contains("wsl")
        })
        .unwrap_or(false)
}

/// Non-blocking cached NVML reader (`read()` is always O(1) lock-free/RwLock clone).
pub struct NvmlReader {
    cached: Arc<RwLock<NvmlSnapshot>>,
    stop: Arc<AtomicBool>,
    child: parking_lot::Mutex<Option<Child>>,
}

impl NvmlReader {
    pub fn start(device_index: u32, interval_s: f64, enabled: bool, isolate_process: bool) -> Self {
        let cached = Arc::new(RwLock::new(NvmlSnapshot::default()));
        let stop = Arc::new(AtomicBool::new(false));
        let mut child_guard = None;

        if enabled {
            let use_subproc = isolate_process && is_wsl2();
            if use_subproc {
                if let Ok(exe) = std::env::current_exe() {
                    if let Ok(mut child) = Command::new(exe)
                        .arg("--nvml-helper")
                        .arg("--nvml-device")
                        .arg(device_index.to_string())
                        .arg("--nvml-interval-s")
                        .arg(format!("{:.2}", interval_s.max(0.5)))
                        .stdout(Stdio::piped())
                        .stderr(Stdio::null())
                        .spawn()
                    {
                        if let Some(stdout) = child.stdout.take() {
                            let cached_c = Arc::clone(&cached);
                            let stop_c = Arc::clone(&stop);
                            let _ = thread::Builder::new()
                                .name("awzeal-nvml-pipe".into())
                                .spawn(move || {
                                    let reader = BufReader::new(stdout);
                                    for line in reader.lines() {
                                        if stop_c.load(Ordering::Relaxed) {
                                            break;
                                        }
                                        let Ok(line) = line else { break };
                                        if let Ok(snap) = serde_json::from_str::<NvmlSnapshot>(&line) {
                                            *cached_c.write() = snap;
                                        }
                                    }
                                });
                        }
                        child_guard = Some(child);
                    }
                }
            } else {
                let cached_c = Arc::clone(&cached);
                let stop_c = Arc::clone(&stop);
                let sleep_dur = Duration::from_secs_f64(interval_s.max(0.5));
                let _ = thread::Builder::new()
                    .name("awzeal-nvml-direct".into())
                    .spawn(move || {
                        let Some(nvml) = DirectNvmlHandle::open(device_index) else {
                            return;
                        };
                        while !stop_c.load(Ordering::Relaxed) {
                            let snap = nvml.poll();
                            *cached_c.write() = snap;
                            let mut waited = Duration::ZERO;
                            while waited < sleep_dur && !stop_c.load(Ordering::Relaxed) {
                                let step = Duration::from_millis(100).min(sleep_dur - waited);
                                thread::sleep(step);
                                waited += step;
                            }
                        }
                    });
            }
        }

        Self {
            cached,
            stop,
            child: parking_lot::Mutex::new(child_guard),
        }
    }

    pub fn disabled() -> Self {
        Self::start(0, 3.0, false, false)
    }

    pub fn read(&self) -> NvmlSnapshot {
        self.cached.read().clone()
    }
}

impl Drop for NvmlReader {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Relaxed);
        if let Some(mut child) = self.child.lock().take() {
            let _ = child.kill();
            // Bound wait so a slow WSL2 /dev/dxg NVML ioctl never stalls server SIGTERM exit.
            for _ in 0..15 {
                if matches!(child.try_wait(), Ok(Some(_)) | Err(_)) {
                    break;
                }
                thread::sleep(Duration::from_millis(10));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disabled_nvml_returns_graceful_fallback() {
        let r = NvmlReader::disabled();
        let snap = r.read();
        assert!(!snap.nvml_available);
        assert!(snap.gpu_name.is_none());
        assert!(snap.vram_total_mb.is_none());
    }

    #[test]
    fn direct_dlopen_nvml_gracefully_polls_or_falls_back() {
        // Safe in unit tests because no CUDA context is initialized in this test process.
        if let Some(nvml) = DirectNvmlHandle::open(0) {
            let snap = nvml.poll();
            assert!(snap.nvml_available);
            // Discrete GPUs report VRAM; unified-memory GPUs (e.g. GB10) return NOT_SUPPORTED for mem info.
            assert!(snap.vram_total_mb.unwrap_or(0.0) > 0.0 || snap.gpu_name.is_some());
        }
    }
}
