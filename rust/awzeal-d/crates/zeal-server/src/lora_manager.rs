//! Dynamic runtime LoRA adapter pool, path/seal validation, admin auth, and LRU slot registry.
//!
//! Designed for Plane 1 zero-restart multi-tenant customer LoRA hot-mounting:
//! - Boot-time `--lora` adapters are pinned (`dynamic = false`) and can never be evicted or unloaded.
//! - Dynamically loaded adapters (`dynamic = true`) are assigned monotonic external integer `id`s
//!   (never recycled after unload/eviction, preventing cross-tenant stale-ID hijack and Prefix-KV
//!   cache collisions) mapped onto recycled hardware adapter slots (`0..hw_max_adapters`).
//! - Dynamic adapters default to `active_default_scale = 0.0` so they never bleed into unrelated
//!   requests that omit `"lora"`; callers activate them explicitly per request via
//!   `"lora": [{"id": <id>, "scale": 1.0}]`.

use crate::backend::LoraAdapterEntry;
use http::{HeaderMap, StatusCode};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, HashSet};
use std::env;
use std::path::{Component, Path, PathBuf};
use std::process::Command;

pub const DEFAULT_MAX_DYNAMIC_LORAS: usize = 16;
pub const DEFAULT_AWSEAL_BIN: &str = "/usr/local/bin/awseal";

/// Runtime configuration for `POST /v1/loras/load` and `DELETE /v1/loras/{id}`.
#[derive(Debug, Clone)]
pub struct LoraHotloadConfig {
    pub max_dynamic_loras: usize,
    pub allowed_roots: Vec<PathBuf>,
    pub require_awseal: bool,
    pub awseal_bin: PathBuf,
    pub awseal_pubkey: Option<String>,
    pub admin_tokens: Vec<String>,
}

impl Default for LoraHotloadConfig {
    fn default() -> Self {
        Self {
            max_dynamic_loras: DEFAULT_MAX_DYNAMIC_LORAS,
            allowed_roots: Vec::new(),
            require_awseal: false,
            awseal_bin: PathBuf::from(DEFAULT_AWSEAL_BIN),
            awseal_pubkey: None,
            admin_tokens: Vec::new(),
        }
    }
}

fn env_truthy(key: &str) -> bool {
    matches!(
        env::var(key)
            .unwrap_or_default()
            .trim()
            .to_ascii_lowercase()
            .as_str(),
        "1" | "true" | "yes" | "on"
    )
}

impl LoraHotloadConfig {
    pub fn from_env() -> Self {
        let max_dynamic_loras = env::var("AWZEAL_MAX_DYNAMIC_LORAS")
            .ok()
            .and_then(|s| s.trim().parse::<usize>().ok())
            .unwrap_or(DEFAULT_MAX_DYNAMIC_LORAS)
            .max(1);

        let allowed_roots: Vec<PathBuf> = env::var("AWZEAL_LORA_ALLOWED_ROOTS")
            .unwrap_or_default()
            .split([':', ','])
            .map(str::trim)
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .collect();

        let require_awseal = env_truthy("AWZEAL_LORA_REQUIRE_AWSEAL");

        let awseal_bin = env::var("AWZEAL_AWSEAL_BIN")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from(DEFAULT_AWSEAL_BIN));

        let awseal_pubkey = env::var("AWZEAL_LORA_AWSEAL_PUBKEY")
            .ok()
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty());

        let mut admin_tokens = Vec::new();
        for key in ["AWZEAL_API_TOKEN", "AWZEAL_ADMIN_TOKEN", "AITHER_INTERNAL_SECRET"] {
            if let Ok(val) = env::var(key) {
                for part in val.split(',') {
                    let trimmed = part.trim();
                    if !trimmed.is_empty() && !admin_tokens.iter().any(|t| t == trimmed) {
                        admin_tokens.push(trimmed.to_string());
                    }
                }
            }
        }

        Self {
            max_dynamic_loras,
            allowed_roots,
            require_awseal,
            awseal_bin,
            awseal_pubkey,
            admin_tokens,
        }
    }
}

/// Request JSON body for `POST /v1/loras/load`.
#[derive(Debug, Clone, Deserialize)]
pub struct LoraLoadRequest {
    pub path: String,
    #[serde(default)]
    pub name: Option<String>,
    #[serde(default)]
    pub tenant_id: Option<String>,
    #[serde(default)]
    pub scale: Option<f32>,
    #[serde(default)]
    pub verify_awseal: Option<bool>,
    #[serde(default)]
    pub awseal_pubkey: Option<String>,
}

/// Response JSON body for `POST /v1/loras/load`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraLoadResponse {
    pub ok: bool,
    pub id: usize,
    pub name: String,
    pub tenant_id: Option<String>,
    pub path: String,
    pub architecture: String,
    pub rank: usize,
    pub alpha: f32,
    pub n_tensors: usize,
    pub scale: f32,
    pub dynamic: bool,
    pub sha256: String,
    pub already_loaded: bool,
    pub awseal_verified: bool,
    pub load_ms: f64,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub evicted_id: Option<usize>,
}

/// Response JSON body for `DELETE /v1/loras/{id}`.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoraUnloadResponse {
    pub ok: bool,
    pub id: usize,
    pub unloaded: bool,
}

/// Constant-time equality for secret token comparison.
fn constant_time_eq(a: &[u8], b: &[u8]) -> bool {
    if a.len() != b.len() {
        return false;
    }
    let mut diff: u8 = 0;
    for (&x, &y) in a.iter().zip(b.iter()) {
        diff |= x ^ y;
    }
    diff == 0
}

/// Enforce fail-closed `401 Unauthorized` when any admin token is configured.
pub fn check_admin_auth(
    headers: &HeaderMap,
    admin_tokens: &[String],
) -> Result<(), (StatusCode, String)> {
    if admin_tokens.is_empty() {
        return Ok(());
    }

    let mut presented: Vec<&str> = Vec::new();
    if let Some(auth) = headers.get(http::header::AUTHORIZATION).and_then(|v| v.to_str().ok()) {
        let trimmed = auth.trim();
        if let Some(rest) = trimmed
            .strip_prefix("Bearer ")
            .or_else(|| trimmed.strip_prefix("bearer "))
        {
            let tok = rest.trim();
            if !tok.is_empty() {
                presented.push(tok);
            }
        }
    }
    for hdr_name in [
        "x-aither-internal-secret",
        "x-internal-key",
        "x-awzeal-admin-token",
        "x-api-key",
    ] {
        if let Some(v) = headers.get(hdr_name).and_then(|v| v.to_str().ok()) {
            let tok = v.trim();
            if !tok.is_empty() {
                presented.push(tok);
            }
        }
    }

    for candidate in presented {
        for expected in admin_tokens {
            if constant_time_eq(candidate.as_bytes(), expected.as_bytes()) {
                return Ok(());
            }
        }
    }

    Err((
        StatusCode::UNAUTHORIZED,
        "unauthorized: missing or invalid admin token".to_string(),
    ))
}

/// Reject strings containing ASCII control characters (including NUL, CR, LF).
pub fn contains_control_chars(s: &str) -> bool {
    s.bytes().any(|b| b < 0x20 || b == 0x7f)
}

fn has_gguf_extension(p: &Path) -> bool {
    p.extension()
        .and_then(|e| e.to_str())
        .is_some_and(|ext| ext.eq_ignore_ascii_case("gguf"))
}

/// Validate a LoRA GGUF path for safety, canonicalize it, and enforce `allowed_roots` if configured.
pub fn validate_lora_path(
    raw_path: &str,
    allowed_roots: &[PathBuf],
) -> Result<PathBuf, (StatusCode, String)> {
    let trimmed = raw_path.trim();
    if trimmed.is_empty() {
        return Err((StatusCode::BAD_REQUEST, "path must not be empty".into()));
    }
    if contains_control_chars(trimmed) {
        return Err((
            StatusCode::BAD_REQUEST,
            "path contains forbidden control characters".into(),
        ));
    }

    let raw = Path::new(trimmed);
    for comp in raw.components() {
        if matches!(comp, Component::ParentDir) {
            return Err((
                StatusCode::BAD_REQUEST,
                "path must not contain '..' traversal segments".into(),
            ));
        }
    }

    if !has_gguf_extension(raw) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("LoRA path must end with .gguf, got '{trimmed}'"),
        ));
    }

    let canon = std::fs::canonicalize(raw).map_err(|e| {
        if e.kind() == std::io::ErrorKind::NotFound {
            (StatusCode::NOT_FOUND, format!("LoRA file not found: {trimmed}"))
        } else {
            (
                StatusCode::BAD_REQUEST,
                format!("failed to resolve LoRA path '{trimmed}': {e}"),
            )
        }
    })?;

    if !canon.is_file() {
        return Err((
            StatusCode::BAD_REQUEST,
            format!("LoRA path is not a regular file: {}", canon.display()),
        ));
    }
    if !has_gguf_extension(&canon) {
        return Err((
            StatusCode::BAD_REQUEST,
            format!(
                "canonical LoRA path must end with .gguf, got '{}'",
                canon.display()
            ),
        ));
    }

    if !allowed_roots.is_empty() {
        let mut matched = false;
        for root in allowed_roots {
            if let Ok(canon_root) = std::fs::canonicalize(root) {
                if canon.starts_with(&canon_root) {
                    matched = true;
                    break;
                }
            }
        }
        if !matched {
            return Err((
                StatusCode::FORBIDDEN,
                format!(
                    "LoRA path '{}' is outside AWZEAL_LORA_ALLOWED_ROOTS",
                    canon.display()
                ),
            ));
        }
    }

    Ok(canon)
}

/// Fail-closed verification of a sealed LoRA parent directory via `/usr/local/bin/awseal verify`.
pub fn verify_awseal_dir(
    lora_canonical_path: &Path,
    awseal_bin: &Path,
    expected_pubkey: Option<&str>,
) -> Result<(), (StatusCode, String)> {
    let parent_dir = lora_canonical_path.parent().ok_or_else(|| {
        (
            StatusCode::FORBIDDEN,
            format!(
                "awseal verification failed: cannot determine parent directory of '{}'",
                lora_canonical_path.display()
            ),
        )
    })?;

    if let Some(pk) = expected_pubkey {
        if contains_control_chars(pk) {
            return Err((
                StatusCode::BAD_REQUEST,
                "awseal_pubkey contains forbidden control characters".into(),
            ));
        }
    }

    let mut cmd = Command::new(awseal_bin);
    cmd.arg("verify").arg(parent_dir);
    if let Some(pk) = expected_pubkey.map(str::trim).filter(|s| !s.is_empty()) {
        cmd.arg("--key").arg(pk);
    }

    let output = cmd.output().map_err(|e| {
        (
            StatusCode::FORBIDDEN,
            format!(
                "awseal verification failed (could not execute '{}'): {e}",
                awseal_bin.display()
            ),
        )
    })?;

    if output.status.success() {
        Ok(())
    } else {
        let code = output.status.code().unwrap_or(-1);
        let stderr = String::from_utf8_lossy(&output.stderr).trim().to_string();
        let stdout = String::from_utf8_lossy(&output.stdout).trim().to_string();
        let detail = if !stderr.is_empty() {
            stderr
        } else if !stdout.is_empty() {
            stdout
        } else {
            format!("exit status {code}")
        };
        Err((
            StatusCode::FORBIDDEN,
            format!(
                "awseal verification failed (rc={code}) for '{}': {detail}",
                parent_dir.display()
            ),
        ))
    }
}

/// Derive a clean default adapter name from a LoRA file path.
pub fn default_adapter_name(path: &Path) -> String {
    let fname = path
        .file_name()
        .and_then(|s| s.to_str())
        .unwrap_or("adapter");
    let stripped = fname
        .strip_suffix(".lora.gguf")
        .or_else(|| fname.strip_suffix(".LORA.GGUF"))
        .or_else(|| fname.strip_suffix(".gguf"))
        .or_else(|| fname.strip_suffix(".GGUF"))
        .unwrap_or(fname);
    if stripped.is_empty() {
        "adapter".to_string()
    } else {
        stripped.to_string()
    }
}

/// One registered LoRA adapter slot tracked by `ContinuousBatchScheduler`.
#[derive(Debug, Clone)]
pub struct LoraSlotRecord {
    pub id: usize,
    pub hw_slot: usize,
    pub path: String,
    pub canonical_path: Option<PathBuf>,
    pub sha256: Option<String>,
    pub name: String,
    pub tenant_id: Option<String>,
    pub dynamic: bool,
    pub architecture: String,
    pub alpha: f32,
    pub rank: usize,
    pub n_tensors: usize,
    /// Configured / advertised scale (echoed in `/v1/loras/load` & `/lora-adapters`).
    pub configured_scale: f32,
    /// Global default scale applied when a `/v1/chat/completions` request omits `"lora"`.
    /// Always starts at `0.0` for dynamic multi-tenant adapters so they never bleed across requests.
    pub active_default_scale: f32,
    pub last_used_seq: u64,
    pub awseal_verified: bool,
}

impl LoraSlotRecord {
    pub fn to_api_entry(&self) -> LoraAdapterEntry {
        let display_scale = if self.dynamic {
            if self.active_default_scale.abs() > 1e-8 {
                self.active_default_scale
            } else {
                self.configured_scale
            }
        } else {
            self.active_default_scale
        };
        LoraAdapterEntry {
            id: self.id,
            path: self.path.clone(),
            name: self.name.clone(),
            tenant_id: self.tenant_id.clone(),
            dynamic: self.dynamic,
            architecture: self.architecture.clone(),
            alpha: self.alpha,
            rank: self.rank,
            n_tensors: self.n_tensors,
            scale: display_scale,
            sha256: self.sha256.clone(),
        }
    }
}

/// Thread-safe registry mapping monotonic external adapter `id`s onto hardware slots.
#[derive(Debug, Clone)]
pub struct LoraRegistry {
    slots: BTreeMap<usize, LoraSlotRecord>,
    hw_max_adapters: usize,
    next_id: usize,
    lru_clock: u64,
}

impl LoraRegistry {
    pub fn new(pinned: &[LoraAdapterEntry], hw_max_adapters: usize) -> Self {
        let mut slots = BTreeMap::new();
        let mut max_id_plus_1 = 0usize;
        for entry in pinned {
            let p = PathBuf::from(&entry.path);
            let canon = std::fs::canonicalize(&p).ok();
            let name = if entry.name.trim().is_empty() {
                default_adapter_name(&p)
            } else {
                entry.name.clone()
            };
            max_id_plus_1 = max_id_plus_1.max(entry.id + 1);
            slots.insert(
                entry.id,
                LoraSlotRecord {
                    id: entry.id,
                    hw_slot: entry.id,
                    path: entry.path.clone(),
                    canonical_path: canon,
                    sha256: entry.sha256.clone(),
                    name,
                    tenant_id: entry.tenant_id.clone(),
                    dynamic: false,
                    architecture: entry.architecture.clone(),
                    alpha: entry.alpha,
                    rank: entry.rank,
                    n_tensors: entry.n_tensors,
                    configured_scale: entry.scale,
                    active_default_scale: entry.scale,
                    last_used_seq: 0,
                    awseal_verified: false,
                },
            );
        }
        Self {
            slots,
            hw_max_adapters: hw_max_adapters.max(max_id_plus_1),
            next_id: max_id_plus_1,
            lru_clock: 1,
        }
    }

    pub fn hw_max_adapters(&self) -> usize {
        self.hw_max_adapters
    }

    pub fn pinned_count(&self) -> usize {
        self.slots.values().filter(|s| !s.dynamic).count()
    }

    pub fn dynamic_count(&self) -> usize {
        self.slots.values().filter(|s| s.dynamic).count()
    }

    pub fn effective_dynamic_cap(&self, configured_max_dynamic: usize) -> usize {
        let hw_room = self.hw_max_adapters.saturating_sub(self.pinned_count());
        configured_max_dynamic.min(hw_room)
    }

    pub fn get(&self, id: usize) -> Option<&LoraSlotRecord> {
        self.slots.get(&id)
    }

    pub fn list_entries(&self) -> Vec<LoraAdapterEntry> {
        self.slots.values().map(LoraSlotRecord::to_api_entry).collect()
    }

    pub fn touch(&mut self, id: usize) {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        let tick = self.lru_clock;
        if let Some(rec) = self.slots.get_mut(&id) {
            rec.last_used_seq = tick;
        }
    }

    /// Find an existing loaded adapter matching the canonical path / SHA-256 within the same tenant scope.
    /// Never aliases dynamic slots across two distinct tenants (`Some(t1) != Some(t2)`).
    pub fn find_idempotent(
        &self,
        canonical_path: &Path,
        sha256: &str,
        tenant_id: Option<&str>,
    ) -> Option<&LoraSlotRecord> {
        self.slots.values().find(|rec| {
            // Tenant-isolation guard: never return tenant A's dynamic slot ID to tenant B.
            if rec.dynamic {
                match (rec.tenant_id.as_deref(), tenant_id) {
                    (Some(a), Some(b)) if a != b => return false,
                    (None, Some(_)) => return false,
                    (Some(_), None) => {
                        // Allow unscoped idempotent lookup only if exact canonical path + sha256 match
                        // or exact same sha256 from a local copy without cross-tenant claim.
                    }
                    _ => {}
                }
            }
            if let Some(ref s) = rec.sha256 {
                if s == sha256 {
                    return true;
                }
            }
            if let Some(ref cp) = rec.canonical_path {
                if cp == canonical_path && rec.sha256.is_none() {
                    return true;
                }
            }
            false
        })
    }

    /// Pick the least-recently-used **unused** dynamic adapter for eviction.
    /// Never selects boot-time pinned slots or any adapter ID present in `in_use_ids`.
    pub fn pick_lru_eviction_victim(&self, in_use_ids: &HashSet<usize>) -> Option<LoraSlotRecord> {
        self.slots
            .values()
            .filter(|rec| rec.dynamic && !in_use_ids.contains(&rec.id))
            .min_by_key(|rec| (rec.last_used_seq, rec.id))
            .cloned()
    }

    /// Find the smallest unused hardware slot index in `0..hw_max_adapters`.
    pub fn allocate_free_hw_slot(&self) -> Option<usize> {
        let used: HashSet<usize> = self.slots.values().map(|r| r.hw_slot).collect();
        (0..self.hw_max_adapters).find(|hw| !used.contains(hw))
    }

    /// Allocate the next monotonic external adapter ID (never recycled).
    pub fn next_external_id(&mut self) -> usize {
        let id = self.next_id;
        self.next_id += 1;
        id
    }

    pub fn insert(&mut self, mut rec: LoraSlotRecord) -> LoraSlotRecord {
        self.lru_clock = self.lru_clock.wrapping_add(1);
        rec.last_used_seq = self.lru_clock;
        let out = rec.clone();
        self.slots.insert(rec.id, rec);
        out
    }

    pub fn remove(&mut self, id: usize) -> Option<LoraSlotRecord> {
        self.slots.remove(&id)
    }

    pub fn set_default_scales(
        &mut self,
        items: &[(usize, f32)],
    ) -> Result<Vec<LoraAdapterEntry>, String> {
        for &(aid, scale) in items {
            if !self.slots.contains_key(&aid) {
                return Err(format!("Unknown LoRA adapter id {aid}"));
            }
            if !scale.is_finite() {
                return Err(format!("Invalid non-finite LoRA scale for id {aid}"));
            }
        }
        for &(aid, scale) in items {
            if let Some(rec) = self.slots.get_mut(&aid) {
                rec.active_default_scale = scale;
                rec.configured_scale = scale;
            }
        }
        Ok(self.list_entries())
    }

    /// Active global default `(external_id, scale)` pairs for requests that omit `"lora"`.
    pub fn active_default_scales(&self) -> Vec<(usize, f32)> {
        self.slots
            .values()
            .filter(|r| r.active_default_scale.abs() > 1e-8)
            .map(|r| (r.id, r.active_default_scale))
            .collect()
    }

    /// Translate external `(id, scale)` pairs to hardware `(hw_slot, scale)` pairs.
    pub fn map_to_hw_scales(&self, external_scales: &[(usize, f32)]) -> Vec<(usize, f32)> {
        let mut out = Vec::with_capacity(external_scales.len());
        for &(ext_id, scale) in external_scales {
            if let Some(rec) = self.slots.get(&ext_id) {
                if scale.abs() > 1e-8 {
                    out.push((rec.hw_slot, scale));
                }
            }
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use http::HeaderValue;
    use std::fs;
    use std::sync::atomic::{AtomicU64, Ordering};

    static SEQ: AtomicU64 = AtomicU64::new(0);

    fn temp_dir(tag: &str) -> PathBuf {
        let n = SEQ.fetch_add(1, Ordering::Relaxed);
        let d = std::env::temp_dir().join(format!(
            "zeal_lora_mgr_{}_{}_{}",
            tag,
            std::process::id(),
            n
        ));
        fs::create_dir_all(&d).unwrap();
        d
    }

    #[test]
    fn path_validation_rejects_traversal_control_non_gguf_missing_and_outside_roots() {
        let root = temp_dir("allowed");
        let other = temp_dir("outside");
        let good = root.join("tenant_a.lora.gguf");
        let bad_ext = root.join("not_a_lora.bin");
        let outside = other.join("tenant_b.lora.gguf");
        fs::write(&good, b"GGUF").unwrap();
        fs::write(&bad_ext, b"GGUF").unwrap();
        fs::write(&outside, b"GGUF").unwrap();

        // Empty / control chars / traversal / wrong ext
        assert_eq!(validate_lora_path("", &[]).unwrap_err().0, StatusCode::BAD_REQUEST);
        assert_eq!(
            validate_lora_path("/tmp/a\nb.gguf", &[]).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_lora_path("/tmp/a\0b.gguf", &[]).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_lora_path("/tmp/../etc/x.gguf", &[]).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );
        assert_eq!(
            validate_lora_path(bad_ext.to_str().unwrap(), &[]).unwrap_err().0,
            StatusCode::BAD_REQUEST
        );

        // Missing file -> 404
        let missing = root.join("does_not_exist.gguf");
        assert_eq!(
            validate_lora_path(missing.to_str().unwrap(), &[]).unwrap_err().0,
            StatusCode::NOT_FOUND
        );

        // Allowed roots enforced -> outside gets 403, inside gets 200 canonical path
        assert_eq!(
            validate_lora_path(outside.to_str().unwrap(), std::slice::from_ref(&root))
                .unwrap_err()
                .0,
            StatusCode::FORBIDDEN
        );
        let resolved =
            validate_lora_path(good.to_str().unwrap(), std::slice::from_ref(&root)).unwrap();
        assert_eq!(resolved, fs::canonicalize(&good).unwrap());

        let _ = fs::remove_dir_all(&root);
        let _ = fs::remove_dir_all(&other);
    }

    #[test]
    fn admin_auth_guard_is_fail_closed_when_configured() {
        let tokens = vec!["secret-token-123".to_string()];
        let empty = HeaderMap::new();
        assert_eq!(
            check_admin_auth(&empty, &tokens).unwrap_err().0,
            StatusCode::UNAUTHORIZED
        );

        let mut bad = HeaderMap::new();
        bad.insert("x-aither-internal-secret", HeaderValue::from_static("wrong"));
        assert_eq!(
            check_admin_auth(&bad, &tokens).unwrap_err().0,
            StatusCode::UNAUTHORIZED
        );

        let mut ok_hdr = HeaderMap::new();
        ok_hdr.insert(
            "x-aither-internal-secret",
            HeaderValue::from_static("secret-token-123"),
        );
        assert!(check_admin_auth(&ok_hdr, &tokens).is_ok());

        let mut ok_bearer = HeaderMap::new();
        ok_bearer.insert(
            http::header::AUTHORIZATION,
            HeaderValue::from_static("Bearer secret-token-123"),
        );
        assert!(check_admin_auth(&ok_bearer, &tokens).is_ok());

        // When unconfigured, passes cleanly
        assert!(check_admin_auth(&empty, &[]).is_ok());
    }

    #[test]
    fn registry_lru_eviction_preserves_pinned_and_in_use_slots() {
        let pinned = vec![LoraAdapterEntry {
            id: 0,
            path: "/models/pinned.gguf".into(),
            name: "pinned".into(),
            tenant_id: None,
            dynamic: false,
            architecture: "qwen4exp".into(),
            alpha: 32.0,
            rank: 16,
            n_tensors: 10,
            scale: 0.0,
            sha256: Some("aaa".into()),
        }];
        let mut reg = LoraRegistry::new(&pinned, 4);
        assert_eq!(reg.pinned_count(), 1);
        assert_eq!(reg.effective_dynamic_cap(16), 3);

        let id1 = reg.next_external_id();
        let hw1 = reg.allocate_free_hw_slot().unwrap();
        assert_eq!((id1, hw1), (1, 1));
        reg.insert(LoraSlotRecord {
            id: id1,
            hw_slot: hw1,
            path: "/models/d1.gguf".into(),
            canonical_path: Some(PathBuf::from("/models/d1.gguf")),
            sha256: Some("111".into()),
            name: "d1".into(),
            tenant_id: Some("t1".into()),
            dynamic: true,
            architecture: "qwen35".into(),
            alpha: 16.0,
            rank: 8,
            n_tensors: 4,
            configured_scale: 1.0,
            active_default_scale: 0.0,
            last_used_seq: 0,
            awseal_verified: false,
        });

        let id2 = reg.next_external_id();
        let hw2 = reg.allocate_free_hw_slot().unwrap();
        assert_eq!((id2, hw2), (2, 2));
        reg.insert(LoraSlotRecord {
            id: id2,
            hw_slot: hw2,
            path: "/models/d2.gguf".into(),
            canonical_path: Some(PathBuf::from("/models/d2.gguf")),
            sha256: Some("222".into()),
            name: "d2".into(),
            tenant_id: Some("t2".into()),
            dynamic: true,
            architecture: "qwen35".into(),
            alpha: 16.0,
            rank: 8,
            n_tensors: 4,
            configured_scale: 1.0,
            active_default_scale: 0.0,
            last_used_seq: 0,
            awseal_verified: false,
        });

        // Touch id1 so id2 becomes LRU
        reg.touch(id1);
        let empty = HashSet::new();
        let victim = reg.pick_lru_eviction_victim(&empty).unwrap();
        assert_eq!(victim.id, id2);

        // Mark id2 as in-use -> must pick id1, NEVER pinned id 0
        let mut in_use = HashSet::new();
        in_use.insert(id2);
        let victim2 = reg.pick_lru_eviction_victim(&in_use).unwrap();
        assert_eq!(victim2.id, id1);

        // Mark both id1 & id2 as in-use -> no victim available (pinned id 0 protected)
        in_use.insert(id1);
        assert!(reg.pick_lru_eviction_victim(&in_use).is_none());

        // Cross-tenant idempotency isolation: same SHA-256 for different tenant MUST NOT alias!
        assert_eq!(
            reg.find_idempotent(Path::new("/models/d1.gguf"), "111", Some("t1"))
                .map(|r| r.id),
            Some(id1)
        );
        assert!(
            reg.find_idempotent(Path::new("/models/d1.gguf"), "111", Some("t_other"))
                .is_none()
        );
    }
}
