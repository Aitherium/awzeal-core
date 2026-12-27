//! Tier-1 High-Speed Reflex Vision (`WebEyeTrack` BlazeGaze CNN + MAML few-shot MLP)
//! running natively on CPU (0 MiB GPU VRAM, zero CUDA contention with Tier-2 LLM Vision).
//!
//! Weight container: `blazegaze.awrv` (magic `"AWRV"`, v1, packed float32 tensors from MIT
//! `RedForestAI/WebEyeTrack`). User head: `blazegaze_user_head.awrv` (magic `"AWRH"`, v1).
//!
//! Provides:
//! - ~2–4 ms CPU gaze inference from a 512x128 rectified eye patch + 6D head pose
//! - ~2 ms pure-Rust 5-fold CV + Adam few-shot personal gaze adaptation
//! - Live gaze fixation state (`ReflexFoveaState`) wired directly into Tier-2 Pixtral/Qwen
//!   foveated multimodal preprocessing (`auto_fovea`).

use parking_lot::{Mutex, RwLock};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use std::time::{Instant, SystemTime, UNIX_EPOCH};

pub const EYE_PATCH_W: usize = 512;
pub const EYE_PATCH_H: usize = 128;
pub const EYE_PATCH_BYTES: usize = EYE_PATCH_W * EYE_PATCH_H * 3;
pub const EMBED_DIM: usize = 512;
pub const POSE_DIM: usize = 6;
pub const MLP_IN_DIM: usize = EMBED_DIM + POSE_DIM;
pub const MLP_H1: usize = 16;
pub const MLP_H2: usize = 16;
pub const MLP_OUT: usize = 2;

const AWRV_MAGIC: &[u8; 4] = b"AWRV";
const AWRH_MAGIC: &[u8; 4] = b"AWRH";

fn now_unix_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_millis() as u64)
        .unwrap_or(0)
}

#[derive(Clone)]
struct ConvLayer {
    /// Packed `[kh * kw * c_in, c_out]` for unit-stride SIMD over `c_out`.
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
    k: usize,
    stride: usize,
}

#[derive(Clone)]
struct DepthwiseConvLayer {
    /// Packed `[k * k, c]` for unit-stride SIMD over `c`.
    w: Vec<f32>,
    b: Vec<f32>,
    c: usize,
    k: usize,
    stride: usize,
}

#[derive(Clone)]
struct PointwiseConvLayer {
    /// Packed `[c_in, c_out]` for unit-stride SIMD over `c_out`.
    w: Vec<f32>,
    b: Vec<f32>,
    c_in: usize,
    c_out: usize,
}

#[derive(Clone)]
struct BatchNormLayer {
    scale: Vec<f32>,
    shift: Vec<f32>,
}

struct SingleBlazeBlock {
    dw: DepthwiseConvLayer,
    pw: PointwiseConvLayer,
    skip_pw: Option<PointwiseConvLayer>,
}

struct DoubleBlazeBlock {
    dw1: DepthwiseConvLayer,
    pw1: PointwiseConvLayer,
    dw2: DepthwiseConvLayer,
    pw2: PointwiseConvLayer,
    skip_pw: Option<PointwiseConvLayer>,
}

struct BlazeGazeCnn {
    stem: ConvLayer,
    s0: SingleBlazeBlock,
    s1: SingleBlazeBlock,
    s2: SingleBlazeBlock,
    s3: SingleBlazeBlock,
    s4: SingleBlazeBlock,
    d5: DoubleBlazeBlock,
    d6: DoubleBlazeBlock,
    d7: DoubleBlazeBlock,
    d8: DoubleBlazeBlock,
    d9: DoubleBlazeBlock,
    d10: DoubleBlazeBlock,
    head1_conv: ConvLayer,
    head1_bn: BatchNormLayer,
    head2_conv: ConvLayer,
    head2_bn: BatchNormLayer,
}

#[derive(Default)]
struct BlazeScratch {
    input_f32: Vec<f32>,
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    buf_c: Vec<f32>,
    buf_d: Vec<f32>,
}

#[derive(Clone)]
pub struct MlpHead {
    pub w0: Vec<f32>, // [518 * 16]
    pub b0: [f32; MLP_H1],
    pub w1: [f32; MLP_H1 * MLP_H2],
    pub b1: [f32; MLP_H2],
    pub w2: [f32; MLP_H2 * MLP_OUT],
    pub b2: [f32; MLP_OUT],
    /// Damped 2x3 affine polish on raw centered gaze (`[-0.5, 0.5]`).
    pub affine: [[f32; 3]; 2],
    pub adapted: bool,
    pub n_samples: usize,
    pub cv_err: f32,
    pub train_err: f32,
}

impl MlpHead {
    fn identity_affine() -> [[f32; 3]; 2] {
        [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    }

    pub fn predict_centered(&self, feat: &[f32; MLP_IN_DIM]) -> [f32; 2] {
        let mut h0 = self.b0;
        for (i, &xv) in feat.iter().enumerate() {
            if xv == 0.0 {
                continue;
            }
            let row = &self.w0[i * MLP_H1..(i + 1) * MLP_H1];
            for j in 0..MLP_H1 {
                h0[j] += xv * row[j];
            }
        }
        for v in &mut h0 {
            if *v < 0.0 {
                *v = 0.0;
            }
        }

        let mut h1 = self.b1;
        for i in 0..MLP_H1 {
            let av = h0[i];
            if av == 0.0 {
                continue;
            }
            let row = &self.w1[i * MLP_H2..(i + 1) * MLP_H2];
            for j in 0..MLP_H2 {
                h1[j] += av * row[j];
            }
        }
        for v in &mut h1 {
            if *v < 0.0 {
                *v = 0.0;
            }
        }

        let mut raw = self.b2;
        for i in 0..MLP_H2 {
            let av = h1[i];
            if av == 0.0 {
                continue;
            }
            raw[0] += av * self.w2[i * 2];
            raw[1] += av * self.w2[i * 2 + 1];
        }

        let ax = self.affine[0][0] * raw[0] + self.affine[0][1] * raw[1] + self.affine[0][2];
        let ay = self.affine[1][0] * raw[0] + self.affine[1][1] * raw[1] + self.affine[1][2];
        [ax, ay]
    }

    pub fn predict_norm01(&self, feat: &[f32; MLP_IN_DIM]) -> [f32; 2] {
        let c = self.predict_centered(feat);
        [(c[0] + 0.5).clamp(0.0, 1.0), (c[1] + 0.5).clamp(0.0, 1.0)]
    }

    fn save_to_file(&self, path: &Path) -> Result<(), String> {
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| format!("create_dir_all failed: {e}"))?;
        }
        let tmp = path.with_extension("awrh.tmp");
        let mut buf: Vec<u8> = Vec::with_capacity(40 * 1024);
        buf.extend_from_slice(AWRH_MAGIC);
        buf.extend_from_slice(&1u32.to_le_bytes());
        buf.extend_from_slice(&(self.n_samples as u32).to_le_bytes());
        buf.extend_from_slice(&self.cv_err.to_le_bytes());
        buf.extend_from_slice(&self.train_err.to_le_bytes());
        for &v in &self.w0 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b0 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w1 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b1 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.w2 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for &v in &self.b2 {
            buf.extend_from_slice(&v.to_le_bytes());
        }
        for row in &self.affine {
            for &v in row {
                buf.extend_from_slice(&v.to_le_bytes());
            }
        }
        let mut f = fs::File::create(&tmp).map_err(|e| format!("create tmp head failed: {e}"))?;
        f.write_all(&buf)
            .map_err(|e| format!("write tmp head failed: {e}"))?;
        f.sync_all().ok();
        fs::rename(&tmp, path).map_err(|e| format!("rename head failed: {e}"))?;
        Ok(())
    }

    fn load_from_file(path: &Path) -> Result<Self, String> {
        let data = fs::read(path).map_err(|e| format!("read head failed: {e}"))?;
        let expected_floats = MLP_IN_DIM * MLP_H1 + MLP_H1 + MLP_H1 * MLP_H2 + MLP_H2 + MLP_H2 * MLP_OUT + MLP_OUT + 6;
        let expected_bytes = 20 + expected_floats * 4;
        if data.len() != expected_bytes || &data[0..4] != AWRH_MAGIC {
            return Err(format!(
                "invalid user head file {} (len={}, expected={})",
                path.display(),
                data.len(),
                expected_bytes
            ));
        }
        let ver = u32::from_le_bytes(data[4..8].try_into().unwrap());
        if ver != 1 {
            return Err(format!("unsupported AWRH version {ver}"));
        }
        let n_samples = u32::from_le_bytes(data[8..12].try_into().unwrap()) as usize;
        let cv_err = f32::from_le_bytes(data[12..16].try_into().unwrap());
        let train_err = f32::from_le_bytes(data[16..20].try_into().unwrap());

        let mut off = 20usize;
        let mut take_f32 = |n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes(data[off..off + 4].try_into().unwrap()));
                off += 4;
            }
            v
        };

        let w0 = take_f32(MLP_IN_DIM * MLP_H1);
        let b0_v = take_f32(MLP_H1);
        let w1_v = take_f32(MLP_H1 * MLP_H2);
        let b1_v = take_f32(MLP_H2);
        let w2_v = take_f32(MLP_H2 * MLP_OUT);
        let b2_v = take_f32(MLP_OUT);
        let aff_v = take_f32(6);

        let mut b0 = [0.0f32; MLP_H1];
        b0.copy_from_slice(&b0_v);
        let mut w1 = [0.0f32; MLP_H1 * MLP_H2];
        w1.copy_from_slice(&w1_v);
        let mut b1 = [0.0f32; MLP_H2];
        b1.copy_from_slice(&b1_v);
        let mut w2 = [0.0f32; MLP_H2 * MLP_OUT];
        w2.copy_from_slice(&w2_v);
        let mut b2 = [0.0f32; MLP_OUT];
        b2.copy_from_slice(&b2_v);
        let affine = [
            [aff_v[0], aff_v[1], aff_v[2]],
            [aff_v[3], aff_v[4], aff_v[5]],
        ];

        Ok(Self {
            w0,
            b0,
            w1,
            b1,
            w2,
            b2,
            affine,
            adapted: true,
            n_samples,
            cv_err,
            train_err,
        })
    }
}

/// Live gaze fixation telemetry exposed on `/health`, `/v1/vision/reflex`, and consumed by
/// Tier-2 multimodal `auto_fovea`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReflexFoveaSnapshot {
    pub nx: f32,
    pub ny: f32,
    pub adapted: bool,
    pub fixation_ms: f64,
    pub calls: u64,
    pub last_ms: f64,
    pub updated_at_ms: u64,
    pub age_ms: u64,
}

struct LiveFoveaInner {
    nx: f32,
    ny: f32,
    fixation_anchor_x: f32,
    fixation_anchor_y: f32,
    fixation_start: Instant,
    calls: u64,
    last_ms: f64,
    updated_at_ms: u64,
}

impl Default for LiveFoveaInner {
    fn default() -> Self {
        Self {
            nx: 0.5,
            ny: 0.5,
            fixation_anchor_x: 0.5,
            fixation_anchor_y: 0.5,
            fixation_start: Instant::now(),
            calls: 0,
            last_ms: 0.0,
            updated_at_ms: 0,
        }
    }
}

#[derive(Debug, Clone, Serialize)]
pub struct ReflexStatus {
    pub ready: bool,
    pub model_path: String,
    pub head_path: String,
    pub adapted: bool,
    pub n_samples: usize,
    pub cv_err: f32,
    pub train_err: f32,
    pub vram_mib: f64,
    pub device: &'static str,
    pub fovea: ReflexFoveaSnapshot,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReflexInferResult {
    pub gaze: [f32; 2],
    #[serde(skip_serializing_if = "Option::is_none")]
    pub embedding: Option<Vec<f32>>,
    pub adapted: bool,
    pub infer_ms: f64,
    pub fixation_ms: f64,
    pub calls: u64,
}

#[derive(Debug, Clone, Serialize)]
pub struct ReflexAdaptResult {
    pub ok: bool,
    pub n_samples: usize,
    pub cv_err: f32,
    pub train_err: f32,
    pub elapsed_ms: f64,
    pub adapted: bool,
    pub persisted: bool,
}

pub struct ReflexVisionRuntime {
    cnn: BlazeGazeCnn,
    scratch: Mutex<BlazeScratch>,
    base_head: MlpHead,
    active_head: RwLock<MlpHead>,
    fovea: RwLock<LiveFoveaInner>,
    model_path: PathBuf,
    head_path: PathBuf,
}

impl ReflexVisionRuntime {
    pub fn default_model_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".local/share/awxr/models/blazegaze.awrv")
    }

    pub fn default_head_path() -> PathBuf {
        let home = std::env::var("HOME").unwrap_or_else(|_| "/tmp".into());
        PathBuf::from(home).join(".local/share/awxr/blazegaze_user_head.awrv")
    }

    pub fn load(model_path: &Path, head_path: &Path) -> Result<Arc<Self>, String> {
        let tensors = load_awrv_tensors(model_path)?;
        let cnn = BlazeGazeCnn::from_tensors(&tensors)?;
        let base_head = load_mlp_from_tensors(&tensors)?;
        let active_head = if head_path.exists() {
            match MlpHead::load_from_file(head_path) {
                Ok(h) => h,
                Err(e) => {
                    tracing::warn!(error = %e, path = %head_path.display(), "ignoring invalid reflex user head, falling back to MAML base");
                    base_head.clone()
                }
            }
        } else {
            base_head.clone()
        };

        Ok(Arc::new(Self {
            cnn,
            scratch: Mutex::new(BlazeScratch::default()),
            base_head,
            active_head: RwLock::new(active_head),
            fovea: RwLock::new(LiveFoveaInner::default()),
            model_path: model_path.to_path_buf(),
            head_path: head_path.to_path_buf(),
        }))
    }

    /// Infer 512-D BlazeGaze embedding + calibrated normalized gaze `(nx, ny)` in `[0, 1]`
    /// directly from a `512x128x3` raw byte buffer (BGR or RGB) + 6D head pose.
    pub fn infer_eye_patch(
        &self,
        pixels: &[u8],
        is_bgr: bool,
        head_vector: [f32; 3],
        face_origin_3d: [f32; 3],
        commit_fovea: bool,
        include_embedding: bool,
    ) -> Result<ReflexInferResult, String> {
        if pixels.len() != EYE_PATCH_BYTES {
            return Err(format!(
                "expected {} raw pixel bytes (128x512x3), got {}",
                EYE_PATCH_BYTES,
                pixels.len()
            ));
        }
        let t0 = Instant::now();
        let emb = {
            let mut scratch = self.scratch.lock();
            self.cnn.forward_u8(pixels, is_bgr, &mut scratch)
        };

        let mut feat = [0.0f32; MLP_IN_DIM];
        feat[..EMBED_DIM].copy_from_slice(&emb);
        feat[EMBED_DIM] = head_vector[0];
        feat[EMBED_DIM + 1] = head_vector[1];
        feat[EMBED_DIM + 2] = head_vector[2];
        feat[EMBED_DIM + 3] = face_origin_3d[0];
        feat[EMBED_DIM + 4] = face_origin_3d[1];
        feat[EMBED_DIM + 5] = face_origin_3d[2];

        let (gaze, adapted) = {
            let head = self.active_head.read();
            (head.predict_norm01(&feat), head.adapted)
        };
        let infer_ms = t0.elapsed().as_secs_f64() * 1000.0;

        let (fixation_ms, calls) = if commit_fovea {
            let mut fv = self.fovea.write();
            let now_ms = now_unix_ms();
            let dist = ((gaze[0] - fv.fixation_anchor_x).powi(2)
                + (gaze[1] - fv.fixation_anchor_y).powi(2))
            .sqrt();
            if fv.calls == 0 || dist > 0.065 || now_ms.saturating_sub(fv.updated_at_ms) > 1500 {
                fv.fixation_anchor_x = gaze[0];
                fv.fixation_anchor_y = gaze[1];
                fv.fixation_start = Instant::now();
            }
            fv.nx = gaze[0];
            fv.ny = gaze[1];
            fv.calls += 1;
            fv.last_ms = infer_ms;
            fv.updated_at_ms = now_ms;
            (fv.fixation_start.elapsed().as_secs_f64() * 1000.0, fv.calls)
        } else {
            let fv = self.fovea.read();
            (fv.fixation_start.elapsed().as_secs_f64() * 1000.0, fv.calls)
        };

        Ok(ReflexInferResult {
            gaze,
            embedding: include_embedding.then(|| emb.to_vec()),
            adapted,
            infer_ms,
            fixation_ms,
            calls,
        })
    }

    /// Few-shot MAML MLP adaptation (`518 -> 16 -> 16 -> 2` + damped 2x3 affine) with 5-fold CV.
    pub fn adapt(
        &self,
        features: &[Vec<f32>],
        targets_norm01: &[[f32; 2]],
        epochs: usize,
        lr: f32,
        persist: bool,
    ) -> Result<ReflexAdaptResult, String> {
        let n = features.len();
        if n < 3 {
            return Err(format!("need at least 3 calibration samples, got {n}"));
        }
        if n != targets_norm01.len() {
            return Err(format!(
                "features len ({n}) != targets len ({})",
                targets_norm01.len()
            ));
        }
        let mut x_mat: Vec<[f32; MLP_IN_DIM]> = Vec::with_capacity(n);
        for (idx, row) in features.iter().enumerate() {
            if row.len() != MLP_IN_DIM {
                return Err(format!(
                    "feature[{idx}] has len {}, expected {MLP_IN_DIM}",
                    row.len()
                ));
            }
            let mut arr = [0.0f32; MLP_IN_DIM];
            arr.copy_from_slice(row);
            x_mat.push(arr);
        }
        let y_centered: Vec<[f32; 2]> = targets_norm01
            .iter()
            .map(|t| [t[0] - 0.5, t[1] - 0.5])
            .collect();

        let t0 = Instant::now();
        let epochs_clamped = epochs.clamp(10, 300);
        let lr_clamped = lr.clamp(1e-4, 0.05);

        // 5-fold cross-validation when enough samples exist
        let cv_err = if n >= 10 {
            let k_folds = 5usize;
            let mut errs = Vec::with_capacity(n);
            for fold in 0..k_folds {
                let mut tr_x = Vec::with_capacity(n);
                let mut tr_y = Vec::with_capacity(n);
                let mut va_idx = Vec::new();
                for i in 0..n {
                    if i % k_folds == fold {
                        va_idx.push(i);
                    } else {
                        tr_x.push(x_mat[i]);
                        tr_y.push(y_centered[i]);
                    }
                }
                let fold_head = fit_mlp_head(&self.base_head, &tr_x, &tr_y, epochs_clamped, lr_clamped);
                for &vi in &va_idx {
                    let pred = fold_head.predict_centered(&x_mat[vi]);
                    let e = ((pred[0] - y_centered[vi][0]).powi(2)
                        + (pred[1] - y_centered[vi][1]).powi(2))
                    .sqrt();
                    errs.push(e);
                }
            }
            errs.iter().sum::<f32>() / (errs.len().max(1) as f32)
        } else {
            0.0
        };

        let mut fitted = fit_mlp_head(&self.base_head, &x_mat, &y_centered, epochs_clamped, lr_clamped);
        let mut train_sum = 0.0f32;
        for i in 0..n {
            let pred = fitted.predict_centered(&x_mat[i]);
            train_sum += ((pred[0] - y_centered[i][0]).powi(2)
                + (pred[1] - y_centered[i][1]).powi(2))
            .sqrt();
        }
        let train_err = train_sum / (n as f32);
        fitted.n_samples = n;
        fitted.cv_err = if n >= 10 { cv_err } else { train_err };
        fitted.train_err = train_err;
        fitted.adapted = true;

        let persisted = if persist {
            fitted.save_to_file(&self.head_path)?;
            true
        } else {
            false
        };

        *self.active_head.write() = fitted;
        let elapsed_ms = t0.elapsed().as_secs_f64() * 1000.0;

        Ok(ReflexAdaptResult {
            ok: true,
            n_samples: n,
            cv_err: if n >= 10 { cv_err } else { train_err },
            train_err,
            elapsed_ms,
            adapted: true,
            persisted,
        })
    }

    pub fn reset(&self) -> Result<(), String> {
        *self.active_head.write() = self.base_head.clone();
        if self.head_path.exists() {
            fs::remove_file(&self.head_path)
                .map_err(|e| format!("failed removing user head: {e}"))?;
        }
        Ok(())
    }

    /// Return live gaze fixation `(nx, ny)` in `[0, 1]` if updated within `max_age_ms`.
    pub fn fresh_fovea(&self, max_age_ms: u64) -> Option<(f32, f32)> {
        let fv = self.fovea.read();
        if fv.calls == 0 || fv.updated_at_ms == 0 {
            return None;
        }
        let age = now_unix_ms().saturating_sub(fv.updated_at_ms);
        if age <= max_age_ms {
            Some((fv.nx.clamp(0.0, 1.0), fv.ny.clamp(0.0, 1.0)))
        } else {
            None
        }
    }

    pub fn status(&self) -> ReflexStatus {
        let head = self.active_head.read();
        let fv = self.fovea.read();
        let now_ms = now_unix_ms();
        let age_ms = if fv.updated_at_ms > 0 {
            now_ms.saturating_sub(fv.updated_at_ms)
        } else {
            0
        };
        let fixation_ms = if fv.calls > 0 && age_ms <= 2000 {
            fv.fixation_start.elapsed().as_secs_f64() * 1000.0
        } else {
            0.0
        };
        ReflexStatus {
            ready: true,
            model_path: self.model_path.display().to_string(),
            head_path: self.head_path.display().to_string(),
            adapted: head.adapted,
            n_samples: head.n_samples,
            cv_err: head.cv_err,
            train_err: head.train_err,
            vram_mib: 0.0,
            device: "cpu-plane1",
            fovea: ReflexFoveaSnapshot {
                nx: fv.nx,
                ny: fv.ny,
                adapted: head.adapted,
                fixation_ms: (fixation_ms * 10.0).round() / 10.0,
                calls: fv.calls,
                last_ms: (fv.last_ms * 100.0).round() / 100.0,
                updated_at_ms: fv.updated_at_ms,
                age_ms,
            },
        }
    }
}

// ---------------------------------------------------------------------------
// AWRV binary tensor loader
// ---------------------------------------------------------------------------

struct RawTensor {
    dims: Vec<usize>,
    data: Vec<f32>,
}

fn load_awrv_tensors(path: &Path) -> Result<HashMap<String, RawTensor>, String> {
    let bytes = fs::read(path).map_err(|e| format!("failed to read {}: {e}", path.display()))?;
    if bytes.len() < 12 || &bytes[0..4] != AWRV_MAGIC {
        return Err(format!("invalid AWRV header in {}", path.display()));
    }
    let version = u32::from_le_bytes(bytes[4..8].try_into().unwrap());
    if version != 1 {
        return Err(format!("unsupported AWRV version {version}"));
    }
    let n_tensors = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
    let mut off = 12usize;
    let mut map = HashMap::with_capacity(n_tensors);

    for _ in 0..n_tensors {
        if off + 2 > bytes.len() {
            return Err("truncated AWRV name_len".into());
        }
        let nlen = u16::from_le_bytes(bytes[off..off + 2].try_into().unwrap()) as usize;
        off += 2;
        if off + nlen + 1 > bytes.len() {
            return Err("truncated AWRV name".into());
        }
        let name = std::str::from_utf8(&bytes[off..off + nlen])
            .map_err(|e| format!("invalid utf8 tensor name: {e}"))?
            .to_string();
        off += nlen;

        let ndim = bytes[off] as usize;
        off += 1;
        if off + ndim * 4 + 8 > bytes.len() {
            return Err("truncated AWRV dims".into());
        }
        let mut dims = Vec::with_capacity(ndim);
        for _ in 0..ndim {
            dims.push(u32::from_le_bytes(bytes[off..off + 4].try_into().unwrap()) as usize);
            off += 4;
        }
        let count = u64::from_le_bytes(bytes[off..off + 8].try_into().unwrap()) as usize;
        off += 8;
        let nbytes = count
            .checked_mul(4)
            .ok_or_else(|| "tensor size overflow".to_string())?;
        if off + nbytes > bytes.len() {
            return Err(format!("truncated AWRV tensor payload for {name}"));
        }
        let mut data = Vec::with_capacity(count);
        for chunk in bytes[off..off + nbytes].chunks_exact(4) {
            data.push(f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]));
        }
        off += nbytes;
        map.insert(name, RawTensor { dims, data });
    }
    Ok(map)
}

fn req_tensor<'a>(map: &'a HashMap<String, RawTensor>, name: &str) -> Result<&'a RawTensor, String> {
    map.get(name)
        .ok_or_else(|| format!("missing tensor `{name}` in blazegaze.awrv"))
}

fn load_conv(map: &HashMap<String, RawTensor>, prefix: &str, stride: usize) -> Result<ConvLayer, String> {
    let wt = req_tensor(map, &format!("{prefix}_W"))?;
    let bt = req_tensor(map, &format!("{prefix}_b"))?;
    if wt.dims.len() != 4 || wt.dims[2] != wt.dims[3] {
        return Err(format!("bad conv weight dims for {prefix}: {:?}", wt.dims));
    }
    let (c_out, c_in, k) = (wt.dims[0], wt.dims[1], wt.dims[2]);
    if bt.data.len() != c_out {
        return Err(format!("bad conv bias len for {prefix}"));
    }
    // Pack [O, I, KH, KW] -> [KH * KW * I, O]
    let mut packed = vec![0.0f32; k * k * c_in * c_out];
    for oc in 0..c_out {
        for ic in 0..c_in {
            for ky in 0..k {
                for kx in 0..k {
                    let src = ((oc * c_in + ic) * k + ky) * k + kx;
                    let dst = ((ky * k + kx) * c_in + ic) * c_out + oc;
                    packed[dst] = wt.data[src];
                }
            }
        }
    }
    Ok(ConvLayer {
        w: packed,
        b: bt.data.clone(),
        c_in,
        c_out,
        k,
        stride,
    })
}

fn load_dw(
    map: &HashMap<String, RawTensor>,
    prefix: &str,
    stride: usize,
) -> Result<DepthwiseConvLayer, String> {
    let wt = req_tensor(map, &format!("{prefix}_W"))?;
    let bt = req_tensor(map, &format!("{prefix}_b"))?;
    if wt.dims.len() != 4 || wt.dims[1] != 1 || wt.dims[2] != wt.dims[3] {
        return Err(format!("bad dw weight dims for {prefix}: {:?}", wt.dims));
    }
    let (c, k) = (wt.dims[0], wt.dims[2]);
    // Pack [C, 1, KH, KW] -> [KH * KW, C]
    let mut packed = vec![0.0f32; k * k * c];
    for ch in 0..c {
        for ky in 0..k {
            for kx in 0..k {
                let src = (ch * k + ky) * k + kx;
                let dst = (ky * k + kx) * c + ch;
                packed[dst] = wt.data[src];
            }
        }
    }
    Ok(DepthwiseConvLayer {
        w: packed,
        b: bt.data.clone(),
        c,
        k,
        stride,
    })
}

fn load_pw(map: &HashMap<String, RawTensor>, prefix: &str) -> Result<PointwiseConvLayer, String> {
    let wt = req_tensor(map, &format!("{prefix}_W"))?;
    let bt = req_tensor(map, &format!("{prefix}_b"))?;
    if wt.dims.len() != 4 || wt.dims[2] != 1 || wt.dims[3] != 1 {
        return Err(format!("bad pw weight dims for {prefix}: {:?}", wt.dims));
    }
    let (c_out, c_in) = (wt.dims[0], wt.dims[1]);
    // Pack [O, I, 1, 1] -> [I, O]
    let mut packed = vec![0.0f32; c_in * c_out];
    for oc in 0..c_out {
        for ic in 0..c_in {
            packed[ic * c_out + oc] = wt.data[oc * c_in + ic];
        }
    }
    Ok(PointwiseConvLayer {
        w: packed,
        b: bt.data.clone(),
        c_in,
        c_out,
    })
}

fn load_bn(map: &HashMap<String, RawTensor>, prefix: &str) -> Result<BatchNormLayer, String> {
    let g = &req_tensor(map, &format!("{prefix}_g"))?.data;
    let b = &req_tensor(map, &format!("{prefix}_b"))?.data;
    let m = &req_tensor(map, &format!("{prefix}_m"))?.data;
    let v = &req_tensor(map, &format!("{prefix}_v"))?.data;
    let c = g.len();
    let eps = 1e-3f32;
    let mut scale = Vec::with_capacity(c);
    let mut shift = Vec::with_capacity(c);
    for i in 0..c {
        let s = g[i] / (v[i] + eps).sqrt();
        scale.push(s);
        shift.push(b[i] - m[i] * s);
    }
    Ok(BatchNormLayer { scale, shift })
}

fn load_mlp_from_tensors(map: &HashMap<String, RawTensor>) -> Result<MlpHead, String> {
    let w0 = req_tensor(map, "mlp_W0")?.data.clone();
    let b0_t = &req_tensor(map, "mlp_b0")?.data;
    let w1_t = &req_tensor(map, "mlp_W1")?.data;
    let b1_t = &req_tensor(map, "mlp_b1")?.data;
    let w2_t = &req_tensor(map, "mlp_W2")?.data;
    let b2_t = &req_tensor(map, "mlp_b2")?.data;
    if w0.len() != MLP_IN_DIM * MLP_H1 || b0_t.len() != MLP_H1 || w1_t.len() != MLP_H1 * MLP_H2
        || b1_t.len() != MLP_H2 || w2_t.len() != MLP_H2 * MLP_OUT || b2_t.len() != MLP_OUT
    {
        return Err("unexpected BlazeGaze MLP tensor dimensions".into());
    }
    let mut b0 = [0.0f32; MLP_H1];
    b0.copy_from_slice(b0_t);
    let mut w1 = [0.0f32; MLP_H1 * MLP_H2];
    w1.copy_from_slice(w1_t);
    let mut b1 = [0.0f32; MLP_H2];
    b1.copy_from_slice(b1_t);
    let mut w2 = [0.0f32; MLP_H2 * MLP_OUT];
    w2.copy_from_slice(w2_t);
    let mut b2 = [0.0f32; MLP_OUT];
    b2.copy_from_slice(b2_t);
    Ok(MlpHead {
        w0,
        b0,
        w1,
        b1,
        w2,
        b2,
        affine: MlpHead::identity_affine(),
        adapted: false,
        n_samples: 0,
        cv_err: 0.0,
        train_err: 0.0,
    })
}

impl BlazeGazeCnn {
    fn from_tensors(map: &HashMap<String, RawTensor>) -> Result<Self, String> {
        Ok(Self {
            stem: load_conv(map, "conv2d", 2)?,
            s0: SingleBlazeBlock {
                dw: load_dw(map, "depthwise_conv2d", 1)?,
                pw: load_pw(map, "conv2d_1")?,
                skip_pw: None,
            },
            s1: SingleBlazeBlock {
                dw: load_dw(map, "depthwise_conv2d_1", 1)?,
                pw: load_pw(map, "conv2d_2")?,
                skip_pw: None,
            },
            s2: SingleBlazeBlock {
                dw: load_dw(map, "depthwise_conv2d_2", 2)?,
                pw: load_pw(map, "conv2d_3")?,
                skip_pw: Some(load_pw(map, "conv2d_4")?),
            },
            s3: SingleBlazeBlock {
                dw: load_dw(map, "depthwise_conv2d_3", 1)?,
                pw: load_pw(map, "conv2d_5")?,
                skip_pw: None,
            },
            s4: SingleBlazeBlock {
                dw: load_dw(map, "depthwise_conv2d_4", 1)?,
                pw: load_pw(map, "conv2d_6")?,
                skip_pw: None,
            },
            d5: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_5", 2)?,
                pw1: load_pw(map, "conv2d_7")?,
                dw2: load_dw(map, "depthwise_conv2d_6", 1)?,
                pw2: load_pw(map, "conv2d_8")?,
                skip_pw: Some(load_pw(map, "conv2d_9")?),
            },
            d6: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_7", 1)?,
                pw1: load_pw(map, "conv2d_10")?,
                dw2: load_dw(map, "depthwise_conv2d_8", 1)?,
                pw2: load_pw(map, "conv2d_11")?,
                skip_pw: None,
            },
            d7: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_9", 1)?,
                pw1: load_pw(map, "conv2d_12")?,
                dw2: load_dw(map, "depthwise_conv2d_10", 1)?,
                pw2: load_pw(map, "conv2d_13")?,
                skip_pw: None,
            },
            d8: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_11", 2)?,
                pw1: load_pw(map, "conv2d_14")?,
                dw2: load_dw(map, "depthwise_conv2d_12", 1)?,
                pw2: load_pw(map, "conv2d_15")?,
                skip_pw: Some(load_pw(map, "conv2d_16")?),
            },
            d9: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_13", 1)?,
                pw1: load_pw(map, "conv2d_17")?,
                dw2: load_dw(map, "depthwise_conv2d_14", 1)?,
                pw2: load_pw(map, "conv2d_18")?,
                skip_pw: None,
            },
            d10: DoubleBlazeBlock {
                dw1: load_dw(map, "depthwise_conv2d_15", 1)?,
                pw1: load_pw(map, "conv2d_19")?,
                dw2: load_dw(map, "depthwise_conv2d_16", 1)?,
                pw2: load_pw(map, "conv2d_20")?,
                skip_pw: None,
            },
            head1_conv: load_conv(map, "conv2d_21", 2)?,
            head1_bn: load_bn(map, "batch_normalization")?,
            head2_conv: load_conv(map, "conv2d_22", 2)?,
            head2_bn: load_bn(map, "batch_normalization_1")?,
        })
    }

    fn forward_u8(&self, pixels: &[u8], is_bgr: bool, sc: &mut BlazeScratch) -> [f32; EMBED_DIM] {
        // WebEyeTrack BlazeGaze was trained on OpenCV BGR frames (channels [B, G, R] in [0, 1]).
        // Pass BGR bytes straight through with zero swap; swap R<->B only when input is RGB.
        sc.input_f32.resize(EYE_PATCH_BYTES, 0.0);
        let inv255 = 1.0f32 / 255.0f32;
        if is_bgr {
            for (dst, &src) in sc.input_f32.iter_mut().zip(pixels.iter()) {
                *dst = src as f32 * inv255;
            }
        } else {
            for (dst, src) in sc.input_f32.chunks_exact_mut(3).zip(pixels.chunks_exact(3)) {
                dst[0] = src[2] as f32 * inv255;
                dst[1] = src[1] as f32 * inv255;
                dst[2] = src[0] as f32 * inv255;
            }
        }

        // Stem: [128, 512, 3] -> [64, 256, 24]
        let (mut h, mut w) = conv2d_same_upper(&sc.input_f32, EYE_PATCH_H, EYE_PATCH_W, &self.stem, true, &mut sc.buf_a);

        // Single BlazeBlocks: [64, 256, 24] -> [32, 128, 48]
        (h, w) = run_single(&sc.buf_a, h, w, &self.s0, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_single(&sc.buf_b, h, w, &self.s1, &mut sc.buf_a, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_single(&sc.buf_a, h, w, &self.s2, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_single(&sc.buf_b, h, w, &self.s3, &mut sc.buf_a, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_single(&sc.buf_a, h, w, &self.s4, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);

        // Double BlazeBlocks: [32, 128, 48] -> [16, 64, 96] -> [8, 32, 96]
        (h, w) = run_double(&sc.buf_b, h, w, &self.d5, &mut sc.buf_a, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_double(&sc.buf_a, h, w, &self.d6, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_double(&sc.buf_b, h, w, &self.d7, &mut sc.buf_a, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_double(&sc.buf_a, h, w, &self.d8, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_double(&sc.buf_b, h, w, &self.d9, &mut sc.buf_a, &mut sc.buf_c, &mut sc.buf_d);
        (h, w) = run_double(&sc.buf_a, h, w, &self.d10, &mut sc.buf_b, &mut sc.buf_c, &mut sc.buf_d);

        // Head1: [8, 32, 96] -> [4, 16, 64] (Conv -> ReLU -> BN)
        (h, w) = conv2d_same_upper(&sc.buf_b, h, w, &self.head1_conv, true, &mut sc.buf_a);
        apply_bn_inplace(&mut sc.buf_a, h * w, &self.head1_bn);

        // Head2: [4, 16, 64] -> [2, 8, 32] == 512 NHWC floats (Conv -> ReLU -> BN)
        let (oh, ow) = conv2d_same_upper(&sc.buf_a, h, w, &self.head2_conv, true, &mut sc.buf_b);
        apply_bn_inplace(&mut sc.buf_b, oh * ow, &self.head2_bn);

        let mut emb = [0.0f32; EMBED_DIM];
        emb.copy_from_slice(&sc.buf_b[..EMBED_DIM]);
        emb
    }
}

// ---------------------------------------------------------------------------
// NHWC SIMD-friendly CPU kernels
// ---------------------------------------------------------------------------

#[inline]
fn same_upper_pad(in_dim: usize, k: usize, stride: usize) -> (usize, isize) {
    let out_dim = in_dim.div_ceil(stride);
    let total = ((out_dim - 1) * stride + k).saturating_sub(in_dim);
    let pad_before = (total / 2) as isize;
    (out_dim, pad_before)
}

fn conv2d_same_upper(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    layer: &ConvLayer,
    relu: bool,
    out: &mut Vec<f32>,
) -> (usize, usize) {
    let (out_h, pad_t) = same_upper_pad(in_h, layer.k, layer.stride);
    let (out_w, pad_l) = same_upper_pad(in_w, layer.k, layer.stride);
    let c_in = layer.c_in;
    let c_out = layer.c_out;
    let k = layer.k;
    let stride = layer.stride;

    out.resize(out_h * out_w * c_out, 0.0);
    let row_stride = out_w * c_out;
    let n_threads = if out_h >= 16 { 4 } else { 1 };
    let rows_per_chunk = out_h.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * row_stride).enumerate() {
            let oy_start = chunk_idx * rows_per_chunk;
            let chunk_rows = out_chunk.len() / row_stride;
            let mut run_chunk = move || {
                for local_oy in 0..chunk_rows {
                    let oy = oy_start + local_oy;
                    let iy0 = (oy * stride) as isize - pad_t;
                    for ox in 0..out_w {
                        let ix0 = (ox * stride) as isize - pad_l;
                        let dst = &mut out_chunk
                            [(local_oy * out_w + ox) * c_out..(local_oy * out_w + ox + 1) * c_out];
                        dst.copy_from_slice(&layer.b);

                        for ky in 0..k {
                            let iy = iy0 + ky as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let row_base = (iy as usize) * in_w;
                            for kx in 0..k {
                                let ix = ix0 + kx as isize;
                                if ix < 0 || ix >= in_w as isize {
                                    continue;
                                }
                                let in_px = &input[(row_base + ix as usize) * c_in
                                    ..(row_base + ix as usize + 1) * c_in];
                                let w_base = (ky * k + kx) * c_in * c_out;
                                for ic in 0..c_in {
                                    let v = in_px[ic];
                                    if v == 0.0 {
                                        continue;
                                    }
                                    let w_row =
                                        &layer.w[w_base + ic * c_out..w_base + (ic + 1) * c_out];
                                    for oc in 0..c_out {
                                        dst[oc] += v * w_row[oc];
                                    }
                                }
                            }
                        }
                        if relu {
                            for v in dst.iter_mut() {
                                if *v < 0.0 {
                                    *v = 0.0;
                                }
                            }
                        }
                    }
                }
            };
            if n_threads > 1 {
                s.spawn(run_chunk);
            } else {
                run_chunk();
            }
        }
    });
    (out_h, out_w)
}

fn depthwise_same_upper(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    layer: &DepthwiseConvLayer,
    out: &mut Vec<f32>,
) -> (usize, usize) {
    let (out_h, pad_t) = same_upper_pad(in_h, layer.k, layer.stride);
    let (out_w, pad_l) = same_upper_pad(in_w, layer.k, layer.stride);
    let c = layer.c;
    let k = layer.k;
    let stride = layer.stride;

    out.resize(out_h * out_w * c, 0.0);
    let row_stride = out_w * c;
    let n_threads = if out_h >= 16 { 4 } else { 1 };
    let rows_per_chunk = out_h.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(rows_per_chunk * row_stride).enumerate() {
            let oy_start = chunk_idx * rows_per_chunk;
            let chunk_rows = out_chunk.len() / row_stride;
            let mut run_chunk = move || {
                for local_oy in 0..chunk_rows {
                    let oy = oy_start + local_oy;
                    let iy0 = (oy * stride) as isize - pad_t;
                    for ox in 0..out_w {
                        let ix0 = (ox * stride) as isize - pad_l;
                        let dst = &mut out_chunk
                            [(local_oy * out_w + ox) * c..(local_oy * out_w + ox + 1) * c];
                        dst.copy_from_slice(&layer.b);

                        for ky in 0..k {
                            let iy = iy0 + ky as isize;
                            if iy < 0 || iy >= in_h as isize {
                                continue;
                            }
                            let row_base = (iy as usize) * in_w;
                            for kx in 0..k {
                                let ix = ix0 + kx as isize;
                                if ix < 0 || ix >= in_w as isize {
                                    continue;
                                }
                                let in_px = &input
                                    [(row_base + ix as usize) * c..(row_base + ix as usize + 1) * c];
                                let w_k = &layer.w[(ky * k + kx) * c..(ky * k + kx + 1) * c];
                                for ch in 0..c {
                                    dst[ch] += in_px[ch] * w_k[ch];
                                }
                            }
                        }
                    }
                }
            };
            if n_threads > 1 {
                s.spawn(run_chunk);
            } else {
                run_chunk();
            }
        }
    });
    (out_h, out_w)
}

fn pointwise(
    input: &[f32],
    pixels: usize,
    layer: &PointwiseConvLayer,
    relu: bool,
    out: &mut Vec<f32>,
) {
    let c_in = layer.c_in;
    let c_out = layer.c_out;
    out.resize(pixels * c_out, 0.0);
    let n_threads = if pixels >= 1024 { 4 } else { 1 };
    let px_per_chunk = pixels.div_ceil(n_threads);

    std::thread::scope(|s| {
        for (chunk_idx, out_chunk) in out.chunks_mut(px_per_chunk * c_out).enumerate() {
            let p_start = chunk_idx * px_per_chunk;
            let chunk_px = out_chunk.len() / c_out;
            let mut run_chunk = move || {
                for lp in 0..chunk_px {
                    let p = p_start + lp;
                    let in_px = &input[p * c_in..(p + 1) * c_in];
                    let dst = &mut out_chunk[lp * c_out..(lp + 1) * c_out];
                    dst.copy_from_slice(&layer.b);
                    for ic in 0..c_in {
                        let v = in_px[ic];
                        if v == 0.0 {
                            continue;
                        }
                        let w_row = &layer.w[ic * c_out..(ic + 1) * c_out];
                        for oc in 0..c_out {
                            dst[oc] += v * w_row[oc];
                        }
                    }
                    if relu {
                        for v in dst.iter_mut() {
                            if *v < 0.0 {
                                *v = 0.0;
                            }
                        }
                    }
                }
            };
            if n_threads > 1 {
                s.spawn(run_chunk);
            } else {
                run_chunk();
            }
        }
    });
}

fn maxpool2x2_valid(input: &[f32], in_h: usize, in_w: usize, c: usize, out: &mut Vec<f32>) -> (usize, usize) {
    let out_h = in_h / 2;
    let out_w = in_w / 2;
    out.resize(out_h * out_w * c, 0.0);
    for oy in 0..out_h {
        let iy = oy * 2;
        for ox in 0..out_w {
            let ix = ox * 2;
            let p00 = &input[(iy * in_w + ix) * c..(iy * in_w + ix + 1) * c];
            let p01 = &input[(iy * in_w + ix + 1) * c..(iy * in_w + ix + 2) * c];
            let p10 = &input[((iy + 1) * in_w + ix) * c..((iy + 1) * in_w + ix + 1) * c];
            let p11 = &input[((iy + 1) * in_w + ix + 1) * c..((iy + 1) * in_w + ix + 2) * c];
            let dst = &mut out[(oy * out_w + ox) * c..(oy * out_w + ox + 1) * c];
            for ch in 0..c {
                dst[ch] = p00[ch].max(p01[ch]).max(p10[ch]).max(p11[ch]);
            }
        }
    }
    (out_h, out_w)
}

fn add_relu_inplace(dst: &mut [f32], other: &[f32]) {
    for (d, &o) in dst.iter_mut().zip(other.iter()) {
        let s = *d + o;
        *d = if s > 0.0 { s } else { 0.0 };
    }
}

fn apply_bn_inplace(buf: &mut [f32], pixels: usize, bn: &BatchNormLayer) {
    let c = bn.scale.len();
    for p in 0..pixels {
        let px = &mut buf[p * c..(p + 1) * c];
        for ch in 0..c {
            px[ch] = px[ch] * bn.scale[ch] + bn.shift[ch];
        }
    }
}

fn run_single(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    blk: &SingleBlazeBlock,
    out: &mut Vec<f32>,
    tmp1: &mut Vec<f32>,
    tmp2: &mut Vec<f32>,
) -> (usize, usize) {
    let (oh, ow) = depthwise_same_upper(input, in_h, in_w, &blk.dw, tmp1);
    pointwise(tmp1, oh * ow, &blk.pw, false, out);
    if let Some(skip_pw) = &blk.skip_pw {
        let (ph, pw_w) = maxpool2x2_valid(input, in_h, in_w, blk.dw.c, tmp1);
        pointwise(tmp1, ph * pw_w, skip_pw, false, tmp2);
        add_relu_inplace(out, tmp2);
    } else {
        add_relu_inplace(out, input);
    }
    (oh, ow)
}

fn run_double(
    input: &[f32],
    in_h: usize,
    in_w: usize,
    blk: &DoubleBlazeBlock,
    out: &mut Vec<f32>,
    tmp1: &mut Vec<f32>,
    tmp2: &mut Vec<f32>,
) -> (usize, usize) {
    let (oh, ow) = depthwise_same_upper(input, in_h, in_w, &blk.dw1, tmp1);
    pointwise(tmp1, oh * ow, &blk.pw1, true, tmp2);
    let (oh2, ow2) = depthwise_same_upper(tmp2, oh, ow, &blk.dw2, tmp1);
    pointwise(tmp1, oh2 * ow2, &blk.pw2, false, out);
    if let Some(skip_pw) = &blk.skip_pw {
        let (ph, pw_w) = maxpool2x2_valid(input, in_h, in_w, blk.dw1.c, tmp1);
        pointwise(tmp1, ph * pw_w, skip_pw, false, tmp2);
        add_relu_inplace(out, tmp2);
    } else {
        add_relu_inplace(out, input);
    }
    (oh2, ow2)
}

// ---------------------------------------------------------------------------
// Pure-Rust MAML few-shot Adam + damped 2x3 affine polish
// ---------------------------------------------------------------------------

fn fit_mlp_head(
    base: &MlpHead,
    xs: &[[f32; MLP_IN_DIM]],
    ys: &[[f32; 2]],
    epochs: usize,
    lr: f32,
) -> MlpHead {
    let n = xs.len();
    let inv_n = 1.0f32 / (n.max(1) as f32);
    let mut head = base.clone();
    head.affine = MlpHead::identity_affine();

    let wd = 5e-4f32;
    let b1 = 0.9f32;
    let b2 = 0.999f32;
    let eps = 1e-8f32;

    let mut m_w0 = vec![0.0f32; head.w0.len()];
    let mut v_w0 = vec![0.0f32; head.w0.len()];
    let mut m_b0 = [0.0f32; MLP_H1];
    let mut v_b0 = [0.0f32; MLP_H1];
    let mut m_w1 = [0.0f32; MLP_H1 * MLP_H2];
    let mut v_w1 = [0.0f32; MLP_H1 * MLP_H2];
    let mut m_b1 = [0.0f32; MLP_H2];
    let mut v_b1 = [0.0f32; MLP_H2];
    let mut m_w2 = [0.0f32; MLP_H2 * MLP_OUT];
    let mut v_w2 = [0.0f32; MLP_H2 * MLP_OUT];
    let mut m_b2 = [0.0f32; MLP_OUT];
    let mut v_b2 = [0.0f32; MLP_OUT];

    let mut g_w0 = vec![0.0f32; head.w0.len()];
    let mut g_b0 = [0.0f32; MLP_H1];
    let mut g_w1 = [0.0f32; MLP_H1 * MLP_H2];
    let mut g_b1 = [0.0f32; MLP_H2];
    let mut g_w2 = [0.0f32; MLP_H2 * MLP_OUT];
    let mut g_b2 = [0.0f32; MLP_OUT];

    let mut b1_pow = 1.0f32;
    let mut b2_pow = 1.0f32;

    for _ep in 0..epochs {
        g_w0.fill(0.0);
        g_b0.fill(0.0);
        g_w1.fill(0.0);
        g_b1.fill(0.0);
        g_w2.fill(0.0);
        g_b2.fill(0.0);

        for s in 0..n {
            let x = &xs[s];
            let y = ys[s];

            // Forward
            let mut h0 = head.b0;
            for i in 0..MLP_IN_DIM {
                let xv = x[i];
                if xv == 0.0 {
                    continue;
                }
                let row = &head.w0[i * MLP_H1..(i + 1) * MLP_H1];
                for j in 0..MLP_H1 {
                    h0[j] += xv * row[j];
                }
            }
            for v in &mut h0 {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }

            let mut h1 = head.b1;
            for i in 0..MLP_H1 {
                let av = h0[i];
                if av == 0.0 {
                    continue;
                }
                let row = &head.w1[i * MLP_H2..(i + 1) * MLP_H2];
                for j in 0..MLP_H2 {
                    h1[j] += av * row[j];
                }
            }
            for v in &mut h1 {
                if *v < 0.0 {
                    *v = 0.0;
                }
            }

            let mut pred = head.b2;
            for i in 0..MLP_H2 {
                let av = h1[i];
                if av == 0.0 {
                    continue;
                }
                pred[0] += av * head.w2[i * 2];
                pred[1] += av * head.w2[i * 2 + 1];
            }

            // Backward (MSE)
            let d2 = [(pred[0] - y[0]) * inv_n, (pred[1] - y[1]) * inv_n];
            g_b2[0] += d2[0];
            g_b2[1] += d2[1];
            let mut dh1 = [0.0f32; MLP_H2];
            for i in 0..MLP_H2 {
                let av = h1[i];
                g_w2[i * 2] += av * d2[0];
                g_w2[i * 2 + 1] += av * d2[1];
                if av > 0.0 {
                    dh1[i] = d2[0] * head.w2[i * 2] + d2[1] * head.w2[i * 2 + 1];
                }
            }

            let mut dh0 = [0.0f32; MLP_H1];
            for j in 0..MLP_H2 {
                g_b1[j] += dh1[j];
            }
            for i in 0..MLP_H1 {
                let av = h0[i];
                let row_w = &head.w1[i * MLP_H2..(i + 1) * MLP_H2];
                let row_g = &mut g_w1[i * MLP_H2..(i + 1) * MLP_H2];
                let mut acc = 0.0f32;
                for j in 0..MLP_H2 {
                    row_g[j] += av * dh1[j];
                    acc += dh1[j] * row_w[j];
                }
                if av > 0.0 {
                    dh0[i] = acc;
                }
            }

            for j in 0..MLP_H1 {
                g_b0[j] += dh0[j];
            }
            for i in 0..MLP_IN_DIM {
                let xv = x[i];
                if xv == 0.0 {
                    continue;
                }
                let row_g = &mut g_w0[i * MLP_H1..(i + 1) * MLP_H1];
                for j in 0..MLP_H1 {
                    row_g[j] += xv * dh0[j];
                }
            }
        }

        // L2 pull toward MAML base + global grad norm clip (5.0)
        let mut sq_norm = 0.0f32;
        for i in 0..head.w0.len() {
            g_w0[i] += wd * (head.w0[i] - base.w0[i]);
            sq_norm += g_w0[i] * g_w0[i];
        }
        for i in 0..MLP_H1 {
            g_b0[i] += wd * (head.b0[i] - base.b0[i]);
            sq_norm += g_b0[i] * g_b0[i];
        }
        for i in 0..head.w1.len() {
            g_w1[i] += wd * (head.w1[i] - base.w1[i]);
            sq_norm += g_w1[i] * g_w1[i];
        }
        for i in 0..MLP_H2 {
            g_b1[i] += wd * (head.b1[i] - base.b1[i]);
            sq_norm += g_b1[i] * g_b1[i];
        }
        for i in 0..head.w2.len() {
            g_w2[i] += wd * (head.w2[i] - base.w2[i]);
            sq_norm += g_w2[i] * g_w2[i];
        }
        for i in 0..MLP_OUT {
            g_b2[i] += wd * (head.b2[i] - base.b2[i]);
            sq_norm += g_b2[i] * g_b2[i];
        }
        let gnorm = sq_norm.sqrt();
        let clip = if gnorm > 5.0 { 5.0 / gnorm } else { 1.0 };

        b1_pow *= b1;
        b2_pow *= b2;
        let bc1 = 1.0 - b1_pow;
        let bc2 = 1.0 - b2_pow;

        let adam_step = |w: &mut [f32], g: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..w.len() {
                let gi = g[i] * clip;
                m[i] = b1 * m[i] + (1.0 - b1) * gi;
                v[i] = b2 * v[i] + (1.0 - b2) * gi * gi;
                let mh = m[i] / bc1;
                let vh = v[i] / bc2;
                w[i] -= lr * mh / (vh.sqrt() + eps);
            }
        };

        adam_step(&mut head.w0, &g_w0, &mut m_w0, &mut v_w0);
        adam_step(&mut head.b0, &g_b0, &mut m_b0, &mut v_b0);
        adam_step(&mut head.w1, &g_w1, &mut m_w1, &mut v_w1);
        adam_step(&mut head.b1, &g_b1, &mut m_b1, &mut v_b1);
        adam_step(&mut head.w2, &g_w2, &mut m_w2, &mut v_w2);
        adam_step(&mut head.b2, &g_b2, &mut m_b2, &mut v_b2);
    }

    // Damped 2x3 ridge-regularized affine polish (pulls toward identity with lambda=1e-2)
    if n >= 4 {
        let mut ata = [[0.0f64; 3]; 3];
        let mut aty = [[0.0f64; 2]; 3];
        for s in 0..n {
            let p = head.predict_centered(&xs[s]);
            let row = [p[0] as f64, p[1] as f64, 1.0f64];
            for r in 0..3 {
                for c in 0..3 {
                    ata[r][c] += row[r] * row[c];
                }
                aty[r][0] += row[r] * (ys[s][0] as f64);
                aty[r][1] += row[r] * (ys[s][1] as f64);
            }
        }
        let lam = 1e-2f64;
        ata[0][0] += lam;
        ata[1][1] += lam;
        ata[2][2] += lam;
        aty[0][0] += lam; // identity target: a00 = 1
        aty[1][1] += lam; // identity target: a11 = 1
        if let Some(sol) = solve_3x3_2rhs(ata, aty) {
            head.affine = [
                [sol[0][0] as f32, sol[1][0] as f32, sol[2][0] as f32],
                [sol[0][1] as f32, sol[1][1] as f32, sol[2][1] as f32],
            ];
        }
    }
    head
}

fn solve_3x3_2rhs(mut a: [[f64; 3]; 3], mut b: [[f64; 2]; 3]) -> Option<[[f64; 2]; 3]> {
    for col in 0..3 {
        let mut piv = col;
        let mut best = a[col][col].abs();
        for r in (col + 1)..3 {
            if a[r][col].abs() > best {
                best = a[r][col].abs();
                piv = r;
            }
        }
        if best < 1e-12 {
            return None;
        }
        if piv != col {
            a.swap(col, piv);
            b.swap(col, piv);
        }
        let diag = a[col][col];
        for c in col..3 {
            a[col][c] /= diag;
        }
        for k in 0..2 {
            b[col][k] /= diag;
        }
        for r in 0..3 {
            if r == col {
                continue;
            }
            let f = a[r][col];
            for c in col..3 {
                a[r][c] -= f * a[col][c];
            }
            for k in 0..2 {
                b[r][k] -= f * b[col][k];
            }
        }
    }
    Some(b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn synthetic_base_head() -> MlpHead {
        let mut w0 = vec![0.0f32; MLP_IN_DIM * MLP_H1];
        for i in 0..MLP_IN_DIM {
            for j in 0..MLP_H1 {
                w0[i * MLP_H1 + j] = (((i * 31 + j * 17) % 19) as f32 - 9.0) * 0.008;
            }
        }
        let mut w1 = [0.0f32; MLP_H1 * MLP_H2];
        for i in 0..w1.len() {
            w1[i] = (((i * 13 + 7) % 15) as f32 - 7.0) * 0.02;
        }
        let mut w2 = [0.0f32; MLP_H2 * MLP_OUT];
        for i in 0..w2.len() {
            w2[i] = (((i * 11 + 3) % 13) as f32 - 6.0) * 0.02;
        }
        MlpHead {
            w0,
            b0: [0.05; MLP_H1],
            w1,
            b1: [0.05; MLP_H2],
            w2,
            b2: [0.0; MLP_OUT],
            affine: MlpHead::identity_affine(),
            adapted: false,
            n_samples: 0,
            cv_err: 0.0,
            train_err: 0.0,
        }
    }

    #[test]
    fn pure_rust_adam_few_shot_mlp_converges() {
        let base = synthetic_base_head();
        let mut xs = Vec::new();
        let mut ys = Vec::new();
        for idx in 0..20 {
            let tx = (idx % 5) as f32 / 4.0 - 0.5;
            let ty = (idx / 5) as f32 / 3.0 - 0.5;
            let mut feat = [0.0f32; MLP_IN_DIM];
            for k in 0..16 {
                feat[k] = tx * (1.0 + 0.05 * k as f32);
                feat[16 + k] = ty * (1.0 + 0.05 * k as f32);
            }
            feat[EMBED_DIM] = tx * 0.3;
            feat[EMBED_DIM + 1] = ty * 0.3;
            xs.push(feat);
            ys.push([tx, ty]);
        }
        let fitted = fit_mlp_head(&base, &xs, &ys, 80, 0.01);
        let mut err = 0.0f32;
        for (x, y) in xs.iter().zip(ys.iter()) {
            let p = fitted.predict_centered(x);
            err += ((p[0] - y[0]).powi(2) + (p[1] - y[1]).powi(2)).sqrt();
        }
        err /= xs.len() as f32;
        assert!(err < 0.04, "expected adapted error < 0.04, got {err}");
    }

    #[test]
    fn blazegaze_golden_parity_against_onnxruntime() {
        let model_path = ReflexVisionRuntime::default_model_path();
        let golden_path = Path::new("/tmp/blazegaze_golden.bin");
        if !model_path.exists() || !golden_path.exists() {
            return;
        }
        let tmp_head = PathBuf::from("/tmp/test_blazegaze_head_nonexistent.awrv");
        let rt = ReflexVisionRuntime::load(&model_path, &tmp_head).expect("load blazegaze.awrv");
        let golden = fs::read(golden_path).expect("read golden");
        assert_eq!(golden.len(), EYE_PATCH_BYTES + EMBED_DIM * 4);
        let pixels = &golden[..EYE_PATCH_BYTES];
        let mut expected = [0.0f32; EMBED_DIM];
        for (i, ch) in golden[EYE_PATCH_BYTES..].chunks_exact(4).enumerate() {
            expected[i] = f32::from_le_bytes([ch[0], ch[1], ch[2], ch[3]]);
        }
        let res = rt
            .infer_eye_patch(pixels, true, [0.0, 0.0, -1.0], [0.0, 0.0, 50.0], false, true)
            .expect("infer");
        let got = res.embedding.expect("embedding");
        let max_diff = got
            .iter()
            .zip(expected.iter())
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        // Also time 5 warm iterations for live latency proof
        let mut best_ms = f64::MAX;
        for _ in 0..5 {
            let r = rt
                .infer_eye_patch(pixels, true, [0.0, 0.0, -1.0], [0.0, 0.0, 50.0], true, false)
                .expect("bench");
            best_ms = best_ms.min(r.infer_ms);
        }
        eprintln!(
            "BlazeGaze Rust CPU parity: max_abs_diff={max_diff:.2e}, best_infer_ms={best_ms:.2} ms"
        );
        assert!(
            max_diff < 1e-4,
            "Rust BlazeGaze CNN diverged from ORT! max_abs_diff={max_diff}, got_head={:?}, exp_head={:?}",
            &got[..6],
            &expected[..6]
        );
    }
}
