//! Plane-1 cooperative training yield/resume coordinator and in-engine KL gate.
//!
//! Coordinates GPU headroom cleanly with `AitherCompute` (`:8168`) and `AitherMicroScheduler`
//! (`:8150` `/gpu/lease/*`) so training jobs never race blind against resident inference weights.

use serde::{Deserialize, Serialize};
use std::sync::Mutex;
use std::time::{Instant, SystemTime, UNIX_EPOCH};
use zeal_ffi::lora_train::{KlGateVerdict, kl_divergence_bootstrap};

pub const DEFAULT_TRAIN_YIELD_TTL_S: u64 = 3600;
pub const MAX_TRAIN_YIELD_TTL_S: u64 = 4 * 3600;

#[derive(Debug, Clone, Deserialize)]
pub struct TrainYieldRequest {
    pub lease_token: String,
    #[serde(default)]
    pub job_id: String,
    #[serde(default)]
    pub reason: String,
    #[serde(default)]
    pub ttl_s: Option<u64>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainResumeRequest {
    #[serde(default)]
    pub lease_token: String,
    #[serde(default)]
    pub force: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct TrainKlProbeRequest {
    pub base_logprobs: Vec<Vec<f64>>,
    pub cand_logprobs: Vec<Vec<f64>>,
    #[serde(default = "default_max_kl_nats")]
    pub max_kl_nats: f64,
    #[serde(default = "default_n_boot")]
    pub n_boot: usize,
}

fn default_max_kl_nats() -> f64 {
    0.02
}

fn default_n_boot() -> usize {
    1000
}

#[derive(Debug, Clone, Serialize)]
pub struct TrainYieldStatus {
    pub yielded: bool,
    pub lease_token: Option<String>,
    pub job_id: Option<String>,
    pub reason: Option<String>,
    pub yielded_at_unix: Option<i64>,
    pub yielded_for_s: u64,
    pub ttl_remaining_s: u64,
}

struct ActiveYield {
    lease_token: String,
    job_id: String,
    reason: String,
    started: Instant,
    started_unix: i64,
    ttl_s: u64,
}

/// Lock-free-friendly coordinator (microsecond critical sections, never held across `.await`).
pub struct TrainPlaneCoordinator {
    inner: Mutex<Option<ActiveYield>>,
}

impl Default for TrainPlaneCoordinator {
    fn default() -> Self {
        Self::new()
    }
}

impl TrainPlaneCoordinator {
    pub fn new() -> Self {
        Self {
            inner: Mutex::new(None),
        }
    }

    fn unix_now() -> i64 {
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_secs() as i64)
            .unwrap_or(0)
    }

    fn expire_if_needed(guard: &mut Option<ActiveYield>) {
        if let Some(active) = guard.as_ref() {
            if active.started.elapsed().as_secs() >= active.ttl_s {
                *guard = None;
            }
        }
    }

    pub fn is_yielded(&self) -> bool {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire_if_needed(&mut guard);
        guard.is_some()
    }

    pub fn status(&self) -> TrainYieldStatus {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire_if_needed(&mut guard);
        match guard.as_ref() {
            Some(a) => {
                let elapsed = a.started.elapsed().as_secs();
                TrainYieldStatus {
                    yielded: true,
                    lease_token: Some(a.lease_token.clone()),
                    job_id: Some(a.job_id.clone()),
                    reason: Some(a.reason.clone()),
                    yielded_at_unix: Some(a.started_unix),
                    yielded_for_s: elapsed,
                    ttl_remaining_s: a.ttl_s.saturating_sub(elapsed),
                }
            }
            None => TrainYieldStatus {
                yielded: false,
                lease_token: None,
                job_id: None,
                reason: None,
                yielded_at_unix: None,
                yielded_for_s: 0,
                ttl_remaining_s: 0,
            },
        }
    }

    pub fn acquire_yield(&self, req: TrainYieldRequest) -> Result<TrainYieldStatus, (u16, String)> {
        let tok = req.lease_token.trim().to_string();
        if tok.is_empty() {
            return Err((400, "lease_token is required".to_string()));
        }
        let ttl_s = req
            .ttl_s
            .unwrap_or(DEFAULT_TRAIN_YIELD_TTL_S)
            .clamp(30, MAX_TRAIN_YIELD_TTL_S);

        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire_if_needed(&mut guard);
        if let Some(active) = guard.as_ref() {
            if active.lease_token != tok {
                return Err((
                    409,
                    format!(
                        "Engine already yielded to lease '{}' (job '{}')",
                        active.lease_token, active.job_id
                    ),
                ));
            }
            // Idempotent heartbeat renewal for the same lease token
            let elapsed = active.started.elapsed().as_secs();
            let job_id = if req.job_id.trim().is_empty() {
                active.job_id.clone()
            } else {
                req.job_id.trim().to_string()
            };
            let reason = if req.reason.trim().is_empty() {
                active.reason.clone()
            } else {
                req.reason.trim().to_string()
            };
            let started_unix = active.started_unix;
            *guard = Some(ActiveYield {
                lease_token: tok.clone(),
                job_id: job_id.clone(),
                reason: reason.clone(),
                started: Instant::now(),
                started_unix,
                ttl_s,
            });
            return Ok(TrainYieldStatus {
                yielded: true,
                lease_token: Some(tok),
                job_id: Some(job_id),
                reason: Some(reason),
                yielded_at_unix: Some(started_unix),
                yielded_for_s: elapsed,
                ttl_remaining_s: ttl_s,
            });
        }

        let now_u = Self::unix_now();
        let job_id = req.job_id.trim().to_string();
        let reason = if req.reason.trim().is_empty() {
            "training_lease".to_string()
        } else {
            req.reason.trim().to_string()
        };
        *guard = Some(ActiveYield {
            lease_token: tok.clone(),
            job_id: job_id.clone(),
            reason: reason.clone(),
            started: Instant::now(),
            started_unix: now_u,
            ttl_s,
        });
        Ok(TrainYieldStatus {
            yielded: true,
            lease_token: Some(tok),
            job_id: Some(job_id),
            reason: Some(reason),
            yielded_at_unix: Some(now_u),
            yielded_for_s: 0,
            ttl_remaining_s: ttl_s,
        })
    }

    pub fn release_yield(&self, req: TrainResumeRequest) -> Result<TrainYieldStatus, (u16, String)> {
        let mut guard = self.inner.lock().unwrap_or_else(|e| e.into_inner());
        Self::expire_if_needed(&mut guard);
        if let Some(active) = guard.as_ref() {
            let tok = req.lease_token.trim();
            if !req.force && !tok.is_empty() && tok != active.lease_token {
                return Err((
                    409,
                    format!(
                        "Cannot resume: lease_token '{}' does not match active holder '{}'",
                        tok, active.lease_token
                    ),
                ));
            }
            let elapsed = active.started.elapsed().as_secs();
            *guard = None;
            return Ok(TrainYieldStatus {
                yielded: false,
                lease_token: None,
                job_id: None,
                reason: None,
                yielded_at_unix: None,
                yielded_for_s: elapsed,
                ttl_remaining_s: 0,
            });
        }
        Ok(TrainYieldStatus {
            yielded: false,
            lease_token: None,
            job_id: None,
            reason: None,
            yielded_at_unix: None,
            yielded_for_s: 0,
            ttl_remaining_s: 0,
        })
    }

    pub fn evaluate_kl_probe(req: &TrainKlProbeRequest) -> Result<KlGateVerdict, String> {
        kl_divergence_bootstrap(
            &req.base_logprobs,
            &req.cand_logprobs,
            req.max_kl_nats,
            req.n_boot,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn yield_conflict_and_resume_lifecycle() {
        let coord = TrainPlaneCoordinator::new();
        assert!(!coord.is_yielded());

        let s1 = coord
            .acquire_yield(TrainYieldRequest {
                lease_token: "lease-1".into(),
                job_id: "job-rsi".into(),
                reason: "deepseek-rsi".into(),
                ttl_s: Some(120),
            })
            .unwrap();
        assert!(s1.yielded);
        assert_eq!(s1.lease_token.as_deref(), Some("lease-1"));

        // Different lease token rejected with 409
        let err = coord
            .acquire_yield(TrainYieldRequest {
                lease_token: "lease-2".into(),
                job_id: "job-other".into(),
                reason: "competing".into(),
                ttl_s: Some(120),
            })
            .unwrap_err();
        assert_eq!(err.0, 409);

        // Wrong token cannot resume without force
        let rerr = coord
            .release_yield(TrainResumeRequest {
                lease_token: "lease-2".into(),
                force: false,
            })
            .unwrap_err();
        assert_eq!(rerr.0, 409);

        // Correct token resumes cleanly
        let s2 = coord
            .release_yield(TrainResumeRequest {
                lease_token: "lease-1".into(),
                force: false,
            })
            .unwrap();
        assert!(!s2.yielded);
        assert!(!coord.is_yielded());
    }
}
