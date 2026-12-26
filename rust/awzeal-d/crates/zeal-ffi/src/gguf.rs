//! Zero-copy `mmap` GGUF v2/v3 parser and SafeTensors mmap parser.
//!
//! Designed for 23+ GiB models (e.g. `AitherZeal-35B-v2-PTQ1_0-MoTE.gguf`) and
//! DFlash2 drafter weights (`aitherzeal-35b-dflash2-v2-kl.safetensors`) with zero
//! unnecessary copies, aligned byte pointers, and fast sequential `pread` support.

use std::collections::{BTreeMap, HashMap};
use std::fs::File;
use std::os::fd::{AsRawFd, RawFd};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use serde::{Deserialize, Serialize};

use crate::error::{Result, ZealError};

// ---------------------------------------------------------------------------
// Safe read-only mmap region (libc::mmap, zero external crate dependencies)
// ---------------------------------------------------------------------------

/// Read-only memory-mapped file region backed by `MAP_SHARED` `libc::mmap`.
pub struct MmapRegion {
    ptr: *mut libc::c_void,
    len: usize,
}

// SAFETY: Mapping is immutable (`PROT_READ`) for its entire lifetime.
unsafe impl Send for MmapRegion {}
unsafe impl Sync for MmapRegion {}

impl MmapRegion {
    /// Map `[offset, offset + len)` of `fd` read-only (`PROT_READ | MAP_SHARED`).
    /// `offset` must be a multiple of the OS page size.
    pub fn map_range(fd: RawFd, offset: u64, len: usize, random_access: bool) -> Result<Self> {
        if len == 0 {
            return Err(ZealError::InvalidArgument("cannot mmap 0 bytes".into()));
        }
        let ptr = unsafe {
            libc::mmap(
                std::ptr::null_mut(),
                len,
                libc::PROT_READ,
                libc::MAP_SHARED,
                fd,
                offset as libc::off_t,
            )
        };
        if ptr == libc::MAP_FAILED {
            return Err(ZealError::Io(std::io::Error::last_os_error()));
        }
        if random_access {
            unsafe {
                libc::madvise(ptr, len, libc::MADV_RANDOM);
            }
        }
        Ok(Self { ptr, len })
    }

    /// Map an entire file read-only (`PROT_READ | MAP_SHARED`).
    pub fn map_file(file: &File, random_access: bool) -> Result<Self> {
        let len = file.metadata()?.len() as usize;
        Self::map_range(file.as_raw_fd(), 0, len, random_access)
    }

    #[inline]
    pub fn as_ptr(&self) -> *const u8 {
        self.ptr as *const u8
    }

    #[inline]
    pub fn len(&self) -> usize {
        self.len
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    #[inline]
    pub fn as_slice(&self) -> &[u8] {
        unsafe { std::slice::from_raw_parts(self.ptr as *const u8, self.len) }
    }

    /// Advise the kernel to drop page-cache pages for this mapping (`MADV_DONTNEED`).
    pub fn drop_pages(&self) -> i32 {
        unsafe { libc::madvise(self.ptr, self.len, libc::MADV_DONTNEED) }
    }
}

impl Drop for MmapRegion {
    fn drop(&mut self) {
        if !self.ptr.is_null() && self.len > 0 {
            unsafe {
                libc::munmap(self.ptr, self.len);
            }
            self.ptr = std::ptr::null_mut();
            self.len = 0;
        }
    }
}

// ---------------------------------------------------------------------------
// GGML tensor block table
// ---------------------------------------------------------------------------

/// Return `(block_elements, block_bytes)` for a GGML tensor type ID.
///
/// Includes standard GGML types plus AitherZeal PTQ1_0 (`143`) and LB2_BIN (`150`).
pub fn ggml_block_size(ggml_type: u32) -> Result<(usize, usize)> {
    let pair = match ggml_type {
        0 => (1, 4),      // F32
        1 => (1, 2),      // F16
        2 => (32, 18),    // Q4_0
        3 => (32, 20),    // Q4_1
        6 => (32, 22),    // Q5_0
        7 => (32, 24),    // Q5_1
        8 => (32, 34),    // Q8_0
        9 => (32, 36),    // Q8_1
        10 => (256, 84),  // Q2_K
        11 => (256, 110), // Q3_K
        12 => (256, 144), // Q4_K
        13 => (256, 176), // Q5_K
        14 => (256, 210), // Q6_K
        15 => (256, 292), // Q8_K
        16 => (256, 66),  // IQ2_XXS
        17 => (256, 74),  // IQ2_XS
        18 => (256, 98),  // IQ3_XXS
        19 => (256, 50),  // IQ1_S
        20 => (32, 18),   // IQ4_NL
        21 => (256, 110), // IQ3_S
        22 => (256, 82),  // IQ2_S
        23 => (256, 136), // IQ4_XS
        24 => (1, 1),     // I8
        25 => (1, 2),     // I16
        26 => (1, 4),     // I32
        27 => (1, 8),     // I64
        28 => (1, 8),     // F64
        29 => (256, 56),  // IQ1_M
        30 => (1, 2),     // BF16
        39 => (32, 17),   // MXFP4
        41 => (128, 18),  // Q1_0
        42 => (128, 34),  // Q2_0
        142 => (128, 34), // PQ2_0
        143 => (128, 28), // PTQ1_0 (AitherZeal 1.75 bpw Hadamard ternary)
        144 => (128, 34), // PTQ2_0 (AitherZeal 2.125 bpw Hadamard symmetric)
        145 => (128, 40), // PTQ2_A32 (AitherCore / v3 2.50 bpw Hadamard asymmetric)
        150 => (1, 1),    // TYPE_LB2_BIN
        other => {
            return Err(ZealError::InvalidGguf(format!(
                "unsupported GGML tensor type {other}"
            )))
        }
    };
    Ok(pair)
}

// ---------------------------------------------------------------------------
// GGUF v2 / v3 parser
// ---------------------------------------------------------------------------

/// Typed metadata value from a GGUF v2/v3 header.
///
/// Homogeneous scalar/string arrays are stored unboxed so 248K-entry vocab and merge tables
/// parse in milliseconds with minimal heap footprint.
#[derive(Debug, Clone)]
pub enum GgufValue {
    U8(u8),
    I8(i8),
    U16(u16),
    I16(i16),
    U32(u32),
    I32(i32),
    F32(f32),
    Bool(bool),
    String(String),
    U64(u64),
    I64(i64),
    F64(f64),
    ArrayU8(Vec<u8>),
    ArrayI8(Vec<i8>),
    ArrayU16(Vec<u16>),
    ArrayI16(Vec<i16>),
    ArrayU32(Vec<u32>),
    ArrayI32(Vec<i32>),
    ArrayF32(Vec<f32>),
    ArrayBool(Vec<bool>),
    ArrayString(Vec<String>),
    ArrayU64(Vec<u64>),
    ArrayI64(Vec<i64>),
    ArrayF64(Vec<f64>),
    ArrayNested(Vec<GgufValue>),
}

impl GgufValue {
    pub fn as_str(&self) -> Option<&str> {
        match self {
            Self::String(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U8(v) => Some(v as u64),
            Self::I8(v) if v >= 0 => Some(v as u64),
            Self::U16(v) => Some(v as u64),
            Self::I16(v) if v >= 0 => Some(v as u64),
            Self::U32(v) => Some(v as u64),
            Self::I32(v) if v >= 0 => Some(v as u64),
            Self::U64(v) => Some(v),
            Self::I64(v) if v >= 0 => Some(v as u64),
            Self::Bool(b) => Some(u64::from(b)),
            _ => None,
        }
    }

    pub fn as_i64(&self) -> Option<i64> {
        match *self {
            Self::U8(v) => Some(v as i64),
            Self::I8(v) => Some(v as i64),
            Self::U16(v) => Some(v as i64),
            Self::I16(v) => Some(v as i64),
            Self::U32(v) => Some(v as i64),
            Self::I32(v) => Some(v as i64),
            Self::U64(v) => i64::try_from(v).ok(),
            Self::I64(v) => Some(v),
            Self::Bool(b) => Some(i64::from(b)),
            _ => None,
        }
    }

    pub fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::F32(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            Self::U8(v) => Some(v as f64),
            Self::I8(v) => Some(v as f64),
            Self::U16(v) => Some(v as f64),
            Self::I16(v) => Some(v as f64),
            Self::U32(v) => Some(v as f64),
            Self::I32(v) => Some(v as f64),
            Self::U64(v) => Some(v as f64),
            Self::I64(v) => Some(v as f64),
            _ => None,
        }
    }

    pub fn as_f32(&self) -> Option<f32> {
        self.as_f64().map(|v| v as f32)
    }

    pub fn as_string_slice(&self) -> Option<&[String]> {
        match self {
            Self::ArrayString(v) => Some(v.as_slice()),
            _ => None,
        }
    }

    pub fn to_u64_vec(&self) -> Option<Vec<u64>> {
        match self {
            Self::ArrayU8(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI8(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayU16(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI16(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayI32(v) => Some(v.iter().map(|&x| x as u64).collect()),
            Self::ArrayU64(v) => Some(v.clone()),
            Self::ArrayI64(v) => Some(v.iter().map(|&x| x as u64).collect()),
            _ => None,
        }
    }

    pub fn to_i32_vec(&self) -> Option<Vec<i32>> {
        match self {
            Self::ArrayU8(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayI8(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayU16(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayI16(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayU32(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayI32(v) => Some(v.clone()),
            Self::ArrayU64(v) => Some(v.iter().map(|&x| x as i32).collect()),
            Self::ArrayI64(v) => Some(v.iter().map(|&x| x as i32).collect()),
            _ => None,
        }
    }
}

/// Descriptor for a single tensor inside a GGUF file.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GgufTensor {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Byte offset relative to `GgufFile::data_offset()`.
    pub offset: u64,
    /// Total tensor payload size in bytes.
    pub nbytes: usize,
}

struct Cursor<'a> {
    data: &'a [u8],
    pos: usize,
}

impl<'a> Cursor<'a> {
    fn new(data: &'a [u8]) -> Self {
        Self { data, pos: 0 }
    }

    fn read_bytes(&mut self, n: usize) -> Result<&'a [u8]> {
        let end = self
            .pos
            .checked_add(n)
            .ok_or_else(|| ZealError::InvalidGguf("offset overflow".into()))?;
        if end > self.data.len() {
            return Err(ZealError::InvalidGguf(format!(
                "unexpected EOF at offset {} (needed {} bytes, file len {})",
                self.pos,
                n,
                self.data.len()
            )));
        }
        let s = &self.data[self.pos..end];
        self.pos = end;
        Ok(s)
    }

    #[inline]
    fn read_u8(&mut self) -> Result<u8> {
        Ok(self.read_bytes(1)?[0])
    }

    #[inline]
    fn read_i8(&mut self) -> Result<i8> {
        Ok(self.read_bytes(1)?[0] as i8)
    }

    #[inline]
    fn read_u16(&mut self) -> Result<u16> {
        Ok(u16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i16(&mut self) -> Result<i16> {
        Ok(i16::from_le_bytes(self.read_bytes(2)?.try_into().unwrap()))
    }

    #[inline]
    fn read_u32(&mut self) -> Result<u32> {
        Ok(u32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i32(&mut self) -> Result<i32> {
        Ok(i32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_u64(&mut self) -> Result<u64> {
        Ok(u64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    #[inline]
    fn read_i64(&mut self) -> Result<i64> {
        Ok(i64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    #[inline]
    fn read_f32(&mut self) -> Result<f32> {
        Ok(f32::from_le_bytes(self.read_bytes(4)?.try_into().unwrap()))
    }

    #[inline]
    fn read_f64(&mut self) -> Result<f64> {
        Ok(f64::from_le_bytes(self.read_bytes(8)?.try_into().unwrap()))
    }

    fn read_string(&mut self) -> Result<String> {
        let len = self.read_u64()? as usize;
        let bytes = self.read_bytes(len)?;
        Ok(String::from_utf8_lossy(bytes).into_owned())
    }

    fn skip_value(&mut self, vtype: u32) -> Result<()> {
        match vtype {
            0 | 1 | 7 => {
                self.read_bytes(1)?;
            }
            2 | 3 => {
                self.read_bytes(2)?;
            }
            4..=6 => {
                self.read_bytes(4)?;
            }
            10..=12 => {
                self.read_bytes(8)?;
            }
            8 => {
                let len = self.read_u64()? as usize;
                self.read_bytes(len)?;
            }
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                match elem_type {
                    0 | 1 | 7 => {
                        self.read_bytes(len)?;
                    }
                    2 | 3 => {
                        self.read_bytes(len.checked_mul(2).ok_or_else(|| {
                            ZealError::InvalidGguf("array byte size overflow".into())
                        })?)?;
                    }
                    4..=6 => {
                        self.read_bytes(len.checked_mul(4).ok_or_else(|| {
                            ZealError::InvalidGguf("array byte size overflow".into())
                        })?)?;
                    }
                    10..=12 => {
                        self.read_bytes(len.checked_mul(8).ok_or_else(|| {
                            ZealError::InvalidGguf("array byte size overflow".into())
                        })?)?;
                    }
                    8 => {
                        for _ in 0..len {
                            let slen = self.read_u64()? as usize;
                            self.read_bytes(slen)?;
                        }
                    }
                    _ => {
                        for _ in 0..len {
                            self.skip_value(elem_type)?;
                        }
                    }
                }
            }
            other => {
                return Err(ZealError::InvalidGguf(format!(
                    "unsupported GGUF value type {other}"
                )));
            }
        }
        Ok(())
    }

    fn read_value(&mut self, vtype: u32) -> Result<GgufValue> {
        Ok(match vtype {
            0 => GgufValue::U8(self.read_u8()?),
            1 => GgufValue::I8(self.read_i8()?),
            2 => GgufValue::U16(self.read_u16()?),
            3 => GgufValue::I16(self.read_i16()?),
            4 => GgufValue::U32(self.read_u32()?),
            5 => GgufValue::I32(self.read_i32()?),
            6 => GgufValue::F32(self.read_f32()?),
            7 => GgufValue::Bool(self.read_u8()? != 0),
            8 => GgufValue::String(self.read_string()?),
            10 => GgufValue::U64(self.read_u64()?),
            11 => GgufValue::I64(self.read_i64()?),
            12 => GgufValue::F64(self.read_f64()?),
            9 => {
                let elem_type = self.read_u32()?;
                let len = self.read_u64()? as usize;
                match elem_type {
                    0 => GgufValue::ArrayU8(self.read_bytes(len)?.to_vec()),
                    1 => GgufValue::ArrayI8(
                        self.read_bytes(len)?.iter().map(|&b| b as i8).collect(),
                    ),
                    2 => {
                        let raw = self.read_bytes(len.checked_mul(2).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayU16(
                            raw.as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&c| u16::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    3 => {
                        let raw = self.read_bytes(len.checked_mul(2).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayI16(
                            raw.as_chunks::<2>()
                                .0
                                .iter()
                                .map(|&c| i16::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    4 => {
                        let raw = self.read_bytes(len.checked_mul(4).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayU32(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| u32::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    5 => {
                        let raw = self.read_bytes(len.checked_mul(4).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayI32(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| i32::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    6 => {
                        let raw = self.read_bytes(len.checked_mul(4).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayF32(
                            raw.as_chunks::<4>()
                                .0
                                .iter()
                                .map(|&c| f32::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    7 => GgufValue::ArrayBool(
                        self.read_bytes(len)?.iter().map(|&b| b != 0).collect(),
                    ),
                    8 => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_string()?);
                        }
                        GgufValue::ArrayString(out)
                    }
                    10 => {
                        let raw = self.read_bytes(len.checked_mul(8).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayU64(
                            raw.as_chunks::<8>()
                                .0
                                .iter()
                                .map(|&c| u64::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    11 => {
                        let raw = self.read_bytes(len.checked_mul(8).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayI64(
                            raw.as_chunks::<8>()
                                .0
                                .iter()
                                .map(|&c| i64::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    12 => {
                        let raw = self.read_bytes(len.checked_mul(8).ok_or_else(|| {
                            ZealError::InvalidGguf("array size overflow".into())
                        })?)?;
                        GgufValue::ArrayF64(
                            raw.as_chunks::<8>()
                                .0
                                .iter()
                                .map(|&c| f64::from_le_bytes(c))
                                .collect(),
                        )
                    }
                    other => {
                        let mut out = Vec::with_capacity(len);
                        for _ in 0..len {
                            out.push(self.read_value(other)?);
                        }
                        GgufValue::ArrayNested(out)
                    }
                }
            }
            other => {
                return Err(ZealError::InvalidGguf(format!(
                    "unsupported GGUF value type {other}"
                )));
            }
        })
    }
}

/// Zero-copy memory-mapped GGUF v2/v3 file.
pub struct GgufFile {
    path: PathBuf,
    file: File,
    mmap: MmapRegion,
    version: u32,
    alignment: u64,
    data_offset: u64,
    meta: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensor>,
    tensor_index: HashMap<String, usize>,
}

impl std::fmt::Debug for GgufFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("GgufFile")
            .field("path", &self.path)
            .field("version", &self.version)
            .field("file_size", &self.mmap.len())
            .field("data_offset", &self.data_offset)
            .field("meta_keys", &self.meta.len())
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl GgufFile {
    /// Open and zero-copy mmap a GGUF v2 or v3 file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mmap = MmapRegion::map_file(&file, false)?;
        let mut cur = Cursor::new(mmap.as_slice());

        let magic = cur.read_bytes(4)?;
        if magic != b"GGUF" {
            return Err(ZealError::InvalidGguf(format!(
                "bad magic {:?} in {}",
                magic,
                path_buf.display()
            )));
        }
        let version = cur.read_u32()?;
        if version != 2 && version != 3 {
            return Err(ZealError::InvalidGguf(format!(
                "unsupported GGUF version {version} (expected 2 or 3)"
            )));
        }
        let n_tensors = cur.read_u64()? as usize;
        let n_kv = cur.read_u64()? as usize;

        let mut meta = HashMap::with_capacity(n_kv.min(4096));
        for _ in 0..n_kv {
            let key = cur.read_string()?;
            let vtype = cur.read_u32()?;
            // Skip massive unused float scores arrays only for non-llama tokenizers (e.g. Qwen4 GPT-2 BPE).
            if key == "tokenizer.ggml.scores"
                && meta.get("tokenizer.ggml.model").and_then(GgufValue::as_str) != Some("llama")
            {
                cur.skip_value(vtype)?;
                continue;
            }
            let val = cur.read_value(vtype)?;
            meta.insert(key, val);
        }

        let mut tensors = Vec::with_capacity(n_tensors);
        let mut tensor_index = HashMap::with_capacity(n_tensors);
        for idx in 0..n_tensors {
            let name = cur.read_string()?;
            let n_dims = cur.read_u32()? as usize;
            let mut dims = Vec::with_capacity(n_dims);
            let mut ne: u128 = 1;
            for _ in 0..n_dims {
                let d = cur.read_u64()?;
                ne = ne
                    .checked_mul(d as u128)
                    .ok_or_else(|| ZealError::InvalidGguf(format!("dim overflow on {name}")))?;
                dims.push(d);
            }
            let ggml_type = cur.read_u32()?;
            let offset = cur.read_u64()?;
            let (bs, tb) = ggml_block_size(ggml_type)?;
            let nbytes = ((ne / bs as u128) * tb as u128) as usize;
            tensor_index.insert(name.clone(), idx);
            tensors.push(GgufTensor {
                name,
                dims,
                ggml_type,
                offset,
                nbytes,
            });
        }

        let alignment = meta
            .get("general.alignment")
            .and_then(GgufValue::as_u64)
            .filter(|&a| a > 0)
            .unwrap_or(32);
        let pos = cur.pos as u64;
        let data_offset = pos.div_ceil(alignment) * alignment;

        Ok(Self {
            path: path_buf,
            file,
            mmap,
            version,
            alignment,
            data_offset,
            meta,
            tensors,
            tensor_index,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn raw_fd(&self) -> RawFd {
        self.file.as_raw_fd()
    }

    pub fn version(&self) -> u32 {
        self.version
    }

    pub fn alignment(&self) -> u64 {
        self.alignment
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn meta(&self) -> &HashMap<String, GgufValue> {
        &self.meta
    }

    pub fn get_meta(&self, key: &str) -> Option<&GgufValue> {
        self.meta.get(key)
    }

    pub fn get_str(&self, key: &str) -> Option<&str> {
        self.meta.get(key).and_then(GgufValue::as_str)
    }

    pub fn get_u64(&self, key: &str) -> Option<u64> {
        self.meta.get(key).and_then(GgufValue::as_u64)
    }

    pub fn get_i64(&self, key: &str) -> Option<i64> {
        self.meta.get(key).and_then(GgufValue::as_i64)
    }

    pub fn get_f32(&self, key: &str) -> Option<f32> {
        self.meta.get(key).and_then(GgufValue::as_f32)
    }

    pub fn get_f64(&self, key: &str) -> Option<f64> {
        self.meta.get(key).and_then(GgufValue::as_f64)
    }

    pub fn get_string_slice(&self, key: &str) -> Option<&[String]> {
        self.meta.get(key).and_then(GgufValue::as_string_slice)
    }

    pub fn get_u64_vec(&self, key: &str) -> Option<Vec<u64>> {
        self.meta.get(key).and_then(GgufValue::to_u64_vec)
    }

    pub fn get_i32_vec(&self, key: &str) -> Option<Vec<i32>> {
        self.meta.get(key).and_then(GgufValue::to_i32_vec)
    }

    pub fn get_f32_vec(&self, key: &str) -> Option<Vec<f32>> {
        match self.meta.get(key)? {
            GgufValue::ArrayF32(v) => Some(v.clone()),
            GgufValue::ArrayF64(v) => Some(v.iter().map(|&x| x as f32).collect()),
            GgufValue::F32(x) => Some(vec![*x]),
            _ => None,
        }
    }

    pub fn tensors(&self) -> &[GgufTensor] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&GgufTensor> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    /// Absolute file byte offset for `tensor`.
    pub fn tensor_file_offset(&self, tensor: &GgufTensor) -> u64 {
        self.data_offset.saturating_add(tensor.offset)
    }

    /// Zero-copy slice into the mmap for `tensor`.
    pub fn tensor_bytes(&self, tensor: &GgufTensor) -> Result<&[u8]> {
        let start = self.tensor_file_offset(tensor) as usize;
        let end = start
            .checked_add(tensor.nbytes)
            .ok_or_else(|| ZealError::InvalidGguf(format!("tensor {} end overflow", tensor.name)))?;
        let data = self.mmap.as_slice();
        if end > data.len() {
            return Err(ZealError::InvalidGguf(format!(
                "tensor {} [{}..{}] out of bounds (file size {})",
                tensor.name,
                start,
                end,
                data.len()
            )));
        }
        Ok(&data[start..end])
    }

    /// Zero-copy aligned byte pointer into the mmap for `tensor`.
    pub fn tensor_ptr(&self, tensor: &GgufTensor) -> Result<*const u8> {
        Ok(self.tensor_bytes(tensor)?.as_ptr())
    }

    /// Read a tensor sequentially via `pread` (`FileExt::read_exact_at`) into `buf`
    /// without polluting mmap page tables.
    pub fn pread_tensor(&self, tensor: &GgufTensor, buf: &mut Vec<u8>) -> Result<()> {
        buf.resize(tensor.nbytes, 0);
        let file_off = self.tensor_file_offset(tensor);
        self.file.read_exact_at(buf, file_off)?;
        // Drop page-cache pages immediately after read so 63+ GiB models on unified-memory
        // hosts (DGX Spark GB10) do not double-allocate page cache + cudaMalloc VRAM.
        #[cfg(target_os = "linux")]
        unsafe {
            libc::posix_fadvise(
                self.file.as_raw_fd(),
                file_off as libc::off_t,
                tensor.nbytes as libc::off_t,
                libc::POSIX_FADV_DONTNEED,
            );
        }
        Ok(())
    }

    /// Routed expert count per MoE layer (`qwen4exp.expert_count` -> `blk.0.ffn_gate_inp.weight` dims[1] -> `default`).
    pub fn expert_count(&self, default: u32) -> u32 {
        let arch = self.get_str("general.architecture").unwrap_or("qwen4exp");
        let arch_key = format!("{arch}.expert_count");
        if let Some(v) = self.get_u64(&arch_key) {
            return v as u32;
        }
        if let Some(v) = self.get_u64("qwen4exp.expert_count") {
            return v as u32;
        }
        if let Some(ent) = self.tensor("blk.0.ffn_gate_inp.weight") {
            if ent.dims.len() >= 2 {
                return ent.dims[1] as u32;
            }
        }
        default
    }
}

// ---------------------------------------------------------------------------
// SafeTensors zero-copy mmap parser (for DFlash2 drafter weights)
// ---------------------------------------------------------------------------

/// Descriptor for a single tensor in a `.safetensors` archive.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SafeTensorEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    /// Start byte offset relative to `SafeTensorsFile::data_offset()`.
    pub start: u64,
    /// Exclusive end byte offset relative to `SafeTensorsFile::data_offset()`.
    pub end: u64,
    /// `end - start`.
    pub nbytes: usize,
}

/// Zero-copy memory-mapped `.safetensors` archive.
pub struct SafeTensorsFile {
    path: PathBuf,
    file: File,
    mmap: MmapRegion,
    data_offset: u64,
    metadata: BTreeMap<String, String>,
    /// Entries sorted ascending by `start` offset for sequential I/O upload.
    tensors: Vec<SafeTensorEntry>,
    tensor_index: HashMap<String, usize>,
}

impl std::fmt::Debug for SafeTensorsFile {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("SafeTensorsFile")
            .field("path", &self.path)
            .field("file_size", &self.mmap.len())
            .field("data_offset", &self.data_offset)
            .field("tensors", &self.tensors.len())
            .finish()
    }
}

impl SafeTensorsFile {
    /// Open and zero-copy mmap a `.safetensors` file.
    pub fn open(path: impl AsRef<Path>) -> Result<Self> {
        let path_buf = path.as_ref().to_path_buf();
        let file = File::open(&path_buf)?;
        let mmap = MmapRegion::map_file(&file, false)?;
        let raw = mmap.as_slice();
        if raw.len() < 8 {
            return Err(ZealError::InvalidSafeTensors(
                "file smaller than 8-byte header length".into(),
            ));
        }
        let header_len = u64::from_le_bytes(raw[0..8].try_into().unwrap()) as usize;
        let data_offset = 8usize
            .checked_add(header_len)
            .ok_or_else(|| ZealError::InvalidSafeTensors("header_len overflow".into()))?;
        if data_offset > raw.len() {
            return Err(ZealError::InvalidSafeTensors(format!(
                "header length {header_len} exceeds file size {}",
                raw.len()
            )));
        }

        let hdr_val: serde_json::Value = serde_json::from_slice(&raw[8..data_offset])?;
        let obj = hdr_val.as_object().ok_or_else(|| {
            ZealError::InvalidSafeTensors("safetensors header is not a JSON object".into())
        })?;

        let mut metadata = BTreeMap::new();
        let mut tensors = Vec::with_capacity(obj.len());

        for (name, val) in obj {
            if name == "__metadata__" {
                if let Some(m) = val.as_object() {
                    for (mk, mv) in m {
                        if let Some(s) = mv.as_str() {
                            metadata.insert(mk.clone(), s.to_string());
                        } else {
                            metadata.insert(mk.clone(), mv.to_string());
                        }
                    }
                }
                continue;
            }
            let entry = val.as_object().ok_or_else(|| {
                ZealError::InvalidSafeTensors(format!("tensor {name:?} metadata is not an object"))
            })?;
            let dtype = entry
                .get("dtype")
                .and_then(|v| v.as_str())
                .ok_or_else(|| ZealError::InvalidSafeTensors(format!("missing dtype for {name}")))?
                .to_string();
            let shape: Vec<u64> = entry
                .get("shape")
                .and_then(|v| v.as_array())
                .ok_or_else(|| ZealError::InvalidSafeTensors(format!("missing shape for {name}")))?
                .iter()
                .map(|v| {
                    v.as_u64().ok_or_else(|| {
                        ZealError::InvalidSafeTensors(format!("invalid shape dim for {name}"))
                    })
                })
                .collect::<Result<Vec<_>>>()?;
            let offsets = entry
                .get("data_offsets")
                .and_then(|v| v.as_array())
                .filter(|a| a.len() == 2)
                .ok_or_else(|| {
                    ZealError::InvalidSafeTensors(format!("missing data_offsets for {name}"))
                })?;
            let start = offsets[0].as_u64().ok_or_else(|| {
                ZealError::InvalidSafeTensors(format!("invalid start offset for {name}"))
            })?;
            let end = offsets[1].as_u64().ok_or_else(|| {
                ZealError::InvalidSafeTensors(format!("invalid end offset for {name}"))
            })?;
            if end < start {
                return Err(ZealError::InvalidSafeTensors(format!(
                    "inverted data_offsets [{start}, {end}] for {name}"
                )));
            }
            let abs_end = (data_offset as u64).checked_add(end).ok_or_else(|| {
                ZealError::InvalidSafeTensors(format!("offset overflow for {name}"))
            })?;
            if abs_end > raw.len() as u64 {
                return Err(ZealError::InvalidSafeTensors(format!(
                    "tensor {name} end {abs_end} exceeds file size {}",
                    raw.len()
                )));
            }
            tensors.push(SafeTensorEntry {
                name: name.clone(),
                dtype,
                shape,
                start,
                end,
                nbytes: (end - start) as usize,
            });
        }

        tensors.sort_by_key(|t| t.start);
        let mut tensor_index = HashMap::with_capacity(tensors.len());
        for (i, t) in tensors.iter().enumerate() {
            tensor_index.insert(t.name.clone(), i);
        }

        Ok(Self {
            path: path_buf,
            file,
            mmap,
            data_offset: data_offset as u64,
            metadata,
            tensors,
            tensor_index,
        })
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn data_offset(&self) -> u64 {
        self.data_offset
    }

    pub fn file_size(&self) -> u64 {
        self.mmap.len() as u64
    }

    pub fn metadata(&self) -> &BTreeMap<String, String> {
        &self.metadata
    }

    pub fn tensors(&self) -> &[SafeTensorEntry] {
        &self.tensors
    }

    pub fn tensor(&self, name: &str) -> Option<&SafeTensorEntry> {
        self.tensor_index.get(name).map(|&idx| &self.tensors[idx])
    }

    pub fn tensor_bytes(&self, entry: &SafeTensorEntry) -> Result<&[u8]> {
        let lo = (self.data_offset + entry.start) as usize;
        let hi = (self.data_offset + entry.end) as usize;
        let raw = self.mmap.as_slice();
        if hi > raw.len() {
            return Err(ZealError::InvalidSafeTensors(format!(
                "tensor {} [{}..{}] out of bounds",
                entry.name, lo, hi
            )));
        }
        Ok(&raw[lo..hi])
    }

    pub fn tensor_ptr(&self, entry: &SafeTensorEntry) -> Result<*const u8> {
        Ok(self.tensor_bytes(entry)?.as_ptr())
    }

    pub fn pread_tensor(&self, entry: &SafeTensorEntry, buf: &mut Vec<u8>) -> Result<()> {
        buf.resize(entry.nbytes, 0);
        self.file
            .read_exact_at(buf, self.data_offset + entry.start)?;
        Ok(())
    }
}
