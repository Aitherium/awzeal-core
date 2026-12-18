//! Safe Rust FFI bindings for `libawzeal_3fs_kv` (3FS-compatible L2 Chunk KV Engine,
//! Cauchy GF(2^8) Reed-Solomon RS(k,m) erasure coding, and USRBIO mount detection).
//!
//! Zero new crate dependencies: uses `libloading` + `libc` already in `zeal-ffi`.

use crate::error::{Result, ZealError};
use libloading::Library;
use std::ffi::{CStr, CString};
use std::os::raw::{c_char, c_int, c_void};
use std::path::{Path, PathBuf};

pub const DEFAULT_3FS_KV_LIB_PATH: &str = "/opt/awzeal/out-bonsai/libawzeal_3fs_kv.so";
pub const AWZEAL_HF3FS_SUPER_MAGIC: u32 = 0x8F3F_5FFF;
pub const AWZEAL_3FS_FLAG_NONE: u32 = 0;
pub const AWZEAL_3FS_FLAG_DISABLE_URING: u32 = 1 << 0;
pub const AWZEAL_3FS_FLAG_DISABLE_DIRECT: u32 = 1 << 1;
pub const AWZEAL_3FS_FLAG_IN_MEMORY: u32 = 1 << 2;
pub const AWZEAL_3FS_FLAG_SYNC_ON_WRITE: u32 = 1 << 3;

#[repr(C)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ThreeFsReadMode {
    Normal = 0,
    WithoutTouch = 1,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CThreeFsConfig {
    pub dir_path: *const c_char,
    pub max_disk_bytes: u64,
    pub queue_depth: u32,
    pub merge_gap_bytes: u32,
    pub max_merged_bytes: u32,
    pub flags: u32,
}

#[repr(C)]
#[derive(Debug, Default, Clone, Copy, serde::Serialize)]
pub struct ThreeFsStats {
    pub hits: u64,
    pub misses: u64,
    pub without_touch_reads: u64,
    pub writes: u64,
    pub overwrites: u64,
    pub removes: u64,
    pub evictions: u64,
    pub crc_errors: u64,
    pub binpack_requests: u64,
    pub binpack_merged_ios: u64,
    pub bytes_read: u64,
    pub bytes_written: u64,
    pub bytes_disk_read: u64,
    pub bytes_disk_written: u64,
    pub active_entries: u64,
    pub used_blocks: u64,
    pub total_blocks: u64,
    pub iouring_active: u32,
    pub odirect_active: u32,
    pub in_memory: u32,
    pub queue_depth: u32,
}

#[repr(C)]
#[derive(Clone, Copy)]
struct CDetectInfo {
    caps: u32,
    fs_magic: u32,
    is_native_3fs_mount: i32,
    has_blob_usrbio_ctrl: i32,
    has_lib_usrbio: i32,
    has_lib_kvcache: i32,
    resolved_backend: [c_char; 64],
}

#[derive(Debug, Clone, serde::Serialize)]
pub struct ThreeFsDetectInfo {
    pub caps: u32,
    pub fs_magic: u32,
    pub is_native_3fs_mount: bool,
    pub has_blob_usrbio_ctrl: bool,
    pub has_lib_usrbio: bool,
    pub has_lib_kvcache: bool,
    pub resolved_backend: String,
}

type FnConfigDefault = unsafe extern "C" fn(cfg: *mut CThreeFsConfig, dir_path: *const c_char);
type FnKvOpen = unsafe extern "C" fn(cfg: *const CThreeFsConfig) -> *mut c_void;
type FnKvClose = unsafe extern "C" fn(store: *mut c_void);
type FnKvSyncFooter = unsafe extern "C" fn(store: *mut c_void) -> c_int;
type FnKvPut = unsafe extern "C" fn(
    store: *mut c_void,
    key: *const u8,
    key_len: u32,
    root: *const u8,
    root_len: u32,
    depth: u32,
    lora_key: u64,
    data: *const c_void,
    data_len: u64,
    out_etag: *mut u64,
) -> c_int;
type FnKvGet = unsafe extern "C" fn(
    store: *mut c_void,
    key: *const u8,
    key_len: u32,
    lora_key: u64,
    mode: c_int,
    dst: *mut c_void,
    dst_cap: u64,
    out_len: *mut u64,
    out_etag: *mut u64,
) -> c_int;
type FnKvExists = unsafe extern "C" fn(
    store: *mut c_void,
    key: *const u8,
    key_len: u32,
    lora_key: u64,
    out_len: *mut u64,
    out_etag: *mut u64,
) -> c_int;
type FnKvDelete =
    unsafe extern "C" fn(store: *mut c_void, key: *const u8, key_len: u32, lora_key: u64) -> c_int;
type FnKvStats = unsafe extern "C" fn(store: *mut c_void, out: *mut ThreeFsStats);
type FnDetectMount = unsafe extern "C" fn(path: *const c_char, out: *mut CDetectInfo) -> c_int;
type FnCrc32c = unsafe extern "C" fn(init: u32, data: *const c_void, len: usize) -> u32;
type FnEcCheckRepairEtag =
    unsafe extern "C" fn(meta_exists: c_int, cur_etag: u64, expected_etag: u64) -> c_int;

pub struct ThreeFsKvLib {
    _lib: Library,
    path: PathBuf,
    config_default: FnConfigDefault,
    kv_open: FnKvOpen,
    kv_close: FnKvClose,
    kv_sync_footer: FnKvSyncFooter,
    kv_put: FnKvPut,
    kv_get: FnKvGet,
    kv_exists: FnKvExists,
    kv_delete: FnKvDelete,
    kv_stats: FnKvStats,
    detect_mount: FnDetectMount,
    crc32c: FnCrc32c,
    ec_check_repair_etag: FnEcCheckRepairEtag,
}

impl ThreeFsKvLib {
    pub fn load(path: impl AsRef<Path>) -> Result<Self> {
        let path = path.as_ref().to_path_buf();
        unsafe {
            let lib = Library::new(&path).map_err(|source| {
                ZealError::Library(format!("dlopen({}) failed: {source}", path.display()))
            })?;
            macro_rules! sym {
                ($sym:literal, $cname:literal, $ty:ty) => {{
                    let s: libloading::Symbol<'_, $ty> = lib
                        .get($cname)
                        .map_err(|_| ZealError::MissingSymbol($sym))?;
                    *s
                }};
            }
            let config_default = sym!(
                "awzeal_3fs_config_default",
                b"awzeal_3fs_config_default\0",
                FnConfigDefault
            );
            let kv_open = sym!("awzeal_3fs_kv_open", b"awzeal_3fs_kv_open\0", FnKvOpen);
            let kv_close = sym!("awzeal_3fs_kv_close", b"awzeal_3fs_kv_close\0", FnKvClose);
            let kv_sync_footer = sym!(
                "awzeal_3fs_kv_sync_footer",
                b"awzeal_3fs_kv_sync_footer\0",
                FnKvSyncFooter
            );
            let kv_put = sym!("awzeal_3fs_kv_put", b"awzeal_3fs_kv_put\0", FnKvPut);
            let kv_get = sym!("awzeal_3fs_kv_get", b"awzeal_3fs_kv_get\0", FnKvGet);
            let kv_exists = sym!(
                "awzeal_3fs_kv_exists",
                b"awzeal_3fs_kv_exists\0",
                FnKvExists
            );
            let kv_delete = sym!(
                "awzeal_3fs_kv_delete",
                b"awzeal_3fs_kv_delete\0",
                FnKvDelete
            );
            let kv_stats = sym!("awzeal_3fs_kv_stats", b"awzeal_3fs_kv_stats\0", FnKvStats);
            let detect_mount = sym!(
                "awzeal_3fs_detect_mount",
                b"awzeal_3fs_detect_mount\0",
                FnDetectMount
            );
            let crc32c = sym!("awzeal_3fs_crc32c", b"awzeal_3fs_crc32c\0", FnCrc32c);
            let ec_check_repair_etag = sym!(
                "awzeal_3fs_ec_check_repair_etag",
                b"awzeal_3fs_ec_check_repair_etag\0",
                FnEcCheckRepairEtag
            );
            Ok(Self {
                _lib: lib,
                path,
                config_default,
                kv_open,
                kv_close,
                kv_sync_footer,
                kv_put,
                kv_get,
                kv_exists,
                kv_delete,
                kv_stats,
                detect_mount,
                crc32c,
                ec_check_repair_etag,
            })
        }
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn crc32c(&self, data: &[u8]) -> u32 {
        unsafe { (self.crc32c)(0, data.as_ptr() as *const c_void, data.len()) }
    }

    pub fn check_repair_etag(&self, meta_exists: bool, cur_etag: u64, expected_etag: u64) -> bool {
        unsafe { (self.ec_check_repair_etag)(i32::from(meta_exists), cur_etag, expected_etag) == 0 }
    }

    pub fn detect_mount(&self, path: &str) -> Result<ThreeFsDetectInfo> {
        let c_path = CString::new(path)
            .map_err(|_| ZealError::InvalidArgument("path contains interior NUL".to_string()))?;
        let mut raw = CDetectInfo {
            caps: 0,
            fs_magic: 0,
            is_native_3fs_mount: 0,
            has_blob_usrbio_ctrl: 0,
            has_lib_usrbio: 0,
            has_lib_kvcache: 0,
            resolved_backend: [0; 64],
        };
        let rc = unsafe { (self.detect_mount)(c_path.as_ptr(), &mut raw) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_3fs_detect_mount",
                rc: rc as i64,
            });
        }
        let backend = unsafe { CStr::from_ptr(raw.resolved_backend.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(ThreeFsDetectInfo {
            caps: raw.caps,
            fs_magic: raw.fs_magic,
            is_native_3fs_mount: raw.is_native_3fs_mount != 0,
            has_blob_usrbio_ctrl: raw.has_blob_usrbio_ctrl != 0,
            has_lib_usrbio: raw.has_lib_usrbio != 0,
            has_lib_kvcache: raw.has_lib_kvcache != 0,
            resolved_backend: backend,
        })
    }
}

pub struct ThreeFsKvStore {
    lib: ThreeFsKvLib,
    handle: *mut c_void,
}

unsafe impl Send for ThreeFsKvStore {}
unsafe impl Sync for ThreeFsKvStore {}

impl ThreeFsKvStore {
    pub fn open(
        lib: ThreeFsKvLib,
        dir_path: Option<&str>,
        max_disk_bytes: u64,
        flags: u32,
    ) -> Result<Self> {
        let c_dir = match dir_path {
            Some(d) if !d.is_empty() => Some(
                CString::new(d)
                    .map_err(|_| ZealError::InvalidArgument("dir contains NUL".to_string()))?,
            ),
            _ => None,
        };
        let mut cfg = CThreeFsConfig {
            dir_path: std::ptr::null(),
            max_disk_bytes: 0,
            queue_depth: 64,
            merge_gap_bytes: 65536,
            max_merged_bytes: 4 * 1024 * 1024,
            flags: 0,
        };
        unsafe {
            (lib.config_default)(
                &mut cfg,
                c_dir.as_ref().map_or(std::ptr::null(), |s| s.as_ptr()),
            );
        }
        cfg.max_disk_bytes = max_disk_bytes;
        cfg.flags = if c_dir.is_none() {
            flags | AWZEAL_3FS_FLAG_IN_MEMORY
        } else {
            flags
        };
        let handle = unsafe { (lib.kv_open)(&cfg) };
        if handle.is_null() {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_3fs_kv_open",
                rc: -1,
            });
        }
        Ok(Self { lib, handle })
    }

    pub fn put(
        &self,
        key: &[u8],
        root: &[u8],
        depth: u32,
        lora_key: u64,
        data: &[u8],
    ) -> Result<u64> {
        let mut etag: u64 = 0;
        let rc = unsafe {
            (self.lib.kv_put)(
                self.handle,
                key.as_ptr(),
                key.len() as u32,
                root.as_ptr(),
                root.len() as u32,
                depth,
                lora_key,
                data.as_ptr() as *const c_void,
                data.len() as u64,
                &mut etag,
            )
        };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_3fs_kv_put",
                rc: rc as i64,
            });
        }
        Ok(etag)
    }

    pub fn exists(&self, key: &[u8], lora_key: u64) -> Option<(u64, u64)> {
        let mut len: u64 = 0;
        let mut etag: u64 = 0;
        let ex = unsafe {
            (self.lib.kv_exists)(
                self.handle,
                key.as_ptr(),
                key.len() as u32,
                lora_key,
                &mut len,
                &mut etag,
            )
        };
        if ex > 0 {
            Some((len, etag))
        } else {
            None
        }
    }

    pub fn get(
        &self,
        key: &[u8],
        lora_key: u64,
        mode: ThreeFsReadMode,
    ) -> Result<Option<Vec<u8>>> {
        let Some((len, _)) = self.exists(key, lora_key) else {
            return Ok(None);
        };
        let mut buf = vec![0u8; len as usize];
        let mut out_len: u64 = 0;
        let mut out_etag: u64 = 0;
        let rc = unsafe {
            (self.lib.kv_get)(
                self.handle,
                key.as_ptr(),
                key.len() as u32,
                lora_key,
                mode as c_int,
                buf.as_mut_ptr() as *mut c_void,
                buf.len() as u64,
                &mut out_len,
                &mut out_etag,
            )
        };
        if rc == -4 {
            return Ok(None);
        }
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_3fs_kv_get",
                rc: rc as i64,
            });
        }
        buf.truncate(out_len as usize);
        Ok(Some(buf))
    }

    pub fn delete(&self, key: &[u8], lora_key: u64) -> bool {
        unsafe { (self.lib.kv_delete)(self.handle, key.as_ptr(), key.len() as u32, lora_key) == 0 }
    }

    pub fn sync_footer(&self) -> Result<()> {
        let rc = unsafe { (self.lib.kv_sync_footer)(self.handle) };
        if rc != 0 {
            return Err(ZealError::FfiCallFailed {
                func: "awzeal_3fs_kv_sync_footer",
                rc: rc as i64,
            });
        }
        Ok(())
    }

    pub fn stats(&self) -> ThreeFsStats {
        let mut st = ThreeFsStats::default();
        unsafe { (self.lib.kv_stats)(self.handle, &mut st) };
        st
    }
}

impl Drop for ThreeFsKvStore {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe { (self.lib.kv_close)(self.handle) };
            self.handle = std::ptr::null_mut();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn threefs_constants_and_struct_sizes_valid() {
        assert_eq!(AWZEAL_HF3FS_SUPER_MAGIC, 0x8F3F_5FFF);
        assert_eq!(ThreeFsReadMode::Normal as i32, 0);
        assert_eq!(ThreeFsReadMode::WithoutTouch as i32, 1);
        assert!(std::mem::size_of::<ThreeFsStats>() >= 144);
    }

    #[test]
    fn threefs_live_dlopen_roundtrip_if_built() {
        let ext = if cfg!(target_os = "macos") {
            "dylib"
        } else {
            "so"
        };
        let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        let built = manifest_dir.join(format!("../../../../build/libawzeal_3fs_kv.{ext}"));
        if !built.is_file() {
            return;
        }
        let lib = ThreeFsKvLib::load(&built).expect("libawzeal_3fs_kv must dlopen cleanly");
        assert_eq!(lib.crc32c(b"123456789"), 0xE306_9283);
        assert!(lib.check_repair_etag(true, 42, 42));
        assert!(!lib.check_repair_etag(true, 43, 42));
        assert!(!lib.check_repair_etag(false, 42, 42));

        let store = ThreeFsKvStore::open(lib, None, 16 * 1024 * 1024, AWZEAL_3FS_FLAG_IN_MEMORY)
            .expect("in-memory 3FS KV store open");
        let payload = b"AitherZeal-35B-PrefixKV-3FS-Rust-Roundtrip";
        let etag = store
            .put(b"pkv_key_0", b"pkv_root_0", 4, 77, payload)
            .expect("put");
        assert!(etag >= 1);
        let got = store
            .get(b"pkv_key_0", 77, ThreeFsReadMode::WithoutTouch)
            .expect("get")
            .expect("entry must exist");
        assert_eq!(got.as_slice(), payload);
        assert_eq!(store.stats().without_touch_reads, 1);
        assert!(store.delete(b"pkv_key_0", 77));
        assert!(store.exists(b"pkv_key_0", 77).is_none());
    }
}
