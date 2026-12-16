//! Native Plane 1 World Model runtime embedded inside `awzeal-d`.
//!
//! Exposes `libawzeal_worldmodel.so` (`"AWWM"` v1 TensorRT CUDA Graph rollouts) directly
//! from `awzeal-d` — zero Python, zero extra daemon hop, shared GPU lifecycle.

use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use serde_json::{json, Value};
use zeal_ffi::{
    WmDims, WmRolloutOutput, WmStatus, WorldModelEngine, WorldModelLib, AWWM_ARCH_JEPA,
    DEFAULT_TRT_LIB_DIR,
};

/// Embedded world model backend (real TensorRT/CUDA or deterministic mock for `--mock-engine`).
pub enum WorldModelRuntime {
    Real(Arc<WorldModelEngine>),
    Mock(MockWorldModel),
}

/// Deterministic in-process mock world model for `--mock-engine` HTTP & scheduler tests.
pub struct MockWorldModel {
    dims: WmDims,
    loaded: AtomicBool,
    total_rollouts: AtomicU64,
    total_futures_simulated: AtomicU64,
}

impl MockWorldModel {
    pub fn new(max_batch: usize, latent_dim: usize, action_dim: usize, max_horizon: usize) -> Self {
        Self {
            dims: WmDims {
                max_batch,
                latent_dim,
                action_dim,
                max_horizon,
                arch_flags: AWWM_ARCH_JEPA,
                gamma: 0.99,
            },
            loaded: AtomicBool::new(true),
            total_rollouts: AtomicU64::new(0),
            total_futures_simulated: AtomicU64::new(0),
        }
    }

    fn rollout(
        &self,
        z_init: &[f32],
        actions: &[f32],
        batch_size: usize,
        horizon: usize,
        gamma: f32,
        return_trajectory: bool,
    ) -> Result<WmRolloutOutput, String> {
        let d = self.dims.latent_dim;
        let a = self.dims.action_dim;
        if batch_size == 0 || batch_size > self.dims.max_batch {
            return Err(format!(
                "batch_size={batch_size} outside 1..={}",
                self.dims.max_batch
            ));
        }
        if horizon == 0 || horizon > self.dims.max_horizon {
            return Err(format!(
                "horizon={horizon} outside 1..={}",
                self.dims.max_horizon
            ));
        }
        if z_init.len() != batch_size * d || actions.len() != batch_size * horizon * a {
            return Err("z_init or actions length mismatch".into());
        }
        if !z_init.iter().all(|v| v.is_finite()) || !actions.iter().all(|v| v.is_finite()) {
            return Err("non-finite value in z_init or actions".into());
        }
        self.loaded.store(true, Ordering::Relaxed);

        let t0 = Instant::now();
        let mut z_final = z_init.to_vec();
        let mut z_traj = if return_trajectory {
            Some(Vec::with_capacity(batch_size * horizon * d))
        } else {
            None
        };
        let mut rewards = Vec::with_capacity(batch_size * horizon);
        let mut sigmas = Vec::with_capacity(batch_size * horizon);
        let mut dones = Vec::with_capacity(batch_size * horizon);
        let mut cum_reward = vec![0.0f32; batch_size];

        for b in 0..batch_size {
            let mut disc = 1.0f32;
            let mut alive = 1.0f32;
            for h in 0..horizon {
                let a_off = (b * horizon + h) * a;
                let act_sum: f32 = actions[a_off..a_off + a].iter().copied().sum();
                let z_off = b * d;
                for j in 0..d {
                    let act_j = actions[a_off + (j % a)];
                    z_final[z_off + j] = (z_final[z_off + j] * 0.95 + act_j * 0.1).tanh();
                }
                if let Some(ref mut traj) = z_traj {
                    traj.extend_from_slice(&z_final[z_off..z_off + d]);
                }
                let r = (act_sum * 0.1).tanh();
                let sigma = (0.05f32 + (act_sum.abs() * 0.01)).max(0.0);
                let done = (1.0f32 / (1.0f32 + (-(-2.0f32 + 0.05 * h as f32)).exp())).clamp(0.0, 1.0);
                rewards.push(r);
                sigmas.push(sigma);
                dones.push(done);
                cum_reward[b] += disc * alive * r;
                disc *= gamma;
                alive *= 1.0 - done;
            }
        }

        let exec_ms = t0.elapsed().as_secs_f64() * 1000.0;
        self.total_rollouts.fetch_add(1, Ordering::Relaxed);
        self.total_futures_simulated
            .fetch_add((batch_size * horizon) as u64, Ordering::Relaxed);

        let best_future_idx = cum_reward
            .iter()
            .enumerate()
            .max_by(|(_, x), (_, y)| x.total_cmp(y))
            .map(|(i, _)| i)
            .unwrap_or(0);

        Ok(WmRolloutOutput {
            batch_size,
            horizon,
            latent_dim: d,
            action_dim: a,
            gamma,
            z_final,
            z_trajectory: z_traj,
            rewards,
            uncertainty_sigma: sigmas,
            done_prob: dones,
            cumulative_reward: cum_reward,
            best_future_idx,
            exec_ms,
            per_step_ms: exec_ms / (horizon as f64),
            vram_mb: 0.0,
        })
    }

    fn status(&self) -> WmStatus {
        WmStatus {
            plan_path: "mock://wm-jepa".into(),
            lib_path: "mock://libawzeal_worldmodel.so".into(),
            device_id: -1,
            lane: "WM_LANE_P2",
            arch: self.dims.arch_name(),
            plan_tier: "mock",
            loaded: self.loaded.load(Ordering::Relaxed),
            on_demand: false,
            vram_bytes: 0,
            vram_mb: 0.0,
            max_batch: self.dims.max_batch,
            latent_dim: self.dims.latent_dim,
            action_dim: self.dims.action_dim,
            max_horizon: self.dims.max_horizon,
            gamma: self.dims.gamma,
            total_rollouts: self.total_rollouts.load(Ordering::Relaxed),
            total_futures_simulated: self.total_futures_simulated.load(Ordering::Relaxed),
            total_preempted: 0,
            last_latency_ms: 0.0,
        }
    }
}

impl WorldModelRuntime {
    pub fn load_real(
        lib_path: &str,
        plan_path: &str,
        trt_lib_dir: &str,
        device_id: i32,
        on_demand: bool,
    ) -> Result<Arc<Self>, String> {
        let trt_dir = if trt_lib_dir.trim().is_empty() {
            Path::new(DEFAULT_TRT_LIB_DIR)
        } else {
            Path::new(trt_lib_dir)
        };
        let lib = WorldModelLib::load(lib_path, Some(trt_dir))
            .map_err(|e| format!("failed to load libawzeal_worldmodel.so: {e}"))?;
        let engine = WorldModelEngine::load(lib, plan_path, device_id, on_demand)
            .map_err(|e| format!("failed to load AWWM plan {plan_path}: {e}"))?;
        Ok(Arc::new(Self::Real(engine)))
    }

    pub fn mock_default() -> Arc<Self> {
        Arc::new(Self::Mock(MockWorldModel::new(1024, 32, 8, 20)))
    }

    pub fn dims(&self) -> WmDims {
        match self {
            Self::Real(e) => e.dims(),
            Self::Mock(m) => m.dims,
        }
    }

    pub fn status(&self) -> WmStatus {
        match self {
            Self::Real(e) => e.status(),
            Self::Mock(m) => m.status(),
        }
    }

    pub fn unload(&self) {
        match self {
            Self::Real(e) => e.unload(),
            Self::Mock(m) => m.loaded.store(false, Ordering::Relaxed),
        }
    }

    pub fn reload(&self) -> Result<(), String> {
        match self {
            Self::Real(e) => e.reload().map_err(|err| err.to_string()),
            Self::Mock(m) => {
                m.loaded.store(true, Ordering::Relaxed);
                Ok(())
            }
        }
    }

    pub fn plan_tier(&self) -> &'static str {
        match self {
            Self::Real(e) => e.plan_tier(),
            Self::Mock(_) => "mock",
        }
    }

    /// Parse Plane-1 compatible `/v1/worldmodel/rollout` JSON payload and execute rollout.
    pub fn rollout_from_json(&self, body: &Value) -> Result<Value, (u16, String)> {
        let t_total = Instant::now();
        let dims = self.dims();
        let d = dims.latent_dim;
        let a = dims.action_dim;

        let req_batch = match body.get("batch").or_else(|| body.get("batch_size")) {
            Some(v) if !v.is_null() => {
                let u = v
                    .as_u64()
                    .ok_or_else(|| (400, "batch must be a positive integer".to_string()))?;
                Some(u as usize)
            }
            _ => None,
        };
        let req_horizon = match body.get("horizon") {
            Some(v) if !v.is_null() => {
                let u = v
                    .as_u64()
                    .ok_or_else(|| (400, "horizon must be a positive integer".to_string()))?;
                Some(u as usize)
            }
            _ => None,
        };

        // Infer batch from nested z_init if omitted
        let inferred_batch = body
            .get("z_init")
            .and_then(|v| v.as_array())
            .and_then(|arr| {
                if arr.first().and_then(|x| x.as_array()).is_some() {
                    Some(arr.len())
                } else if !arr.is_empty() && arr.len() % d == 0 {
                    Some(arr.len() / d)
                } else {
                    None
                }
            });

        let batch = req_batch.or(inferred_batch).unwrap_or(8);
        let horizon = req_horizon.unwrap_or(4);
        if batch == 0 || batch > dims.max_batch {
            return Err((
                400,
                format!("batch={batch} outside 1..={}", dims.max_batch),
            ));
        }
        if horizon == 0 || horizon > dims.max_horizon {
            return Err((
                400,
                format!("horizon={horizon} outside 1..={}", dims.max_horizon),
            ));
        }

        let gamma = match body.get("gamma") {
            Some(v) => {
                let g = v.as_f64().ok_or((400, "gamma must be a number".into()))? as f32;
                if !g.is_finite() || g <= 0.0 || g > 1.0 {
                    return Err((400, format!("gamma={g} must be in (0, 1]")));
                }
                g
            }
            None => dims.gamma,
        };

        let return_trajectory = match body.get("return_trajectory") {
            Some(Value::Null) | None => false,
            Some(v) => v
                .as_bool()
                .ok_or_else(|| (400, "return_trajectory must be a boolean".to_string()))?,
        };

        // World Models v2 controls (backward-compatible defaults for v1 callers)
        let risk_mode = match body.get("risk_mode") {
            Some(Value::Null) | None => "mean",
            Some(v) => match v.as_str() {
                Some("mean") => "mean",
                Some("cvar") => "cvar",
                Some("minimax") => "minimax",
                _ => {
                    return Err((
                        400,
                        "risk_mode must be one of 'mean', 'cvar', or 'minimax'".to_string(),
                    ))
                }
            },
        };
        let cvar_alpha = match body.get("cvar_alpha") {
            Some(Value::Null) | None => 0.25f32,
            Some(v) => {
                let alpha = v
                    .as_f64()
                    .ok_or_else(|| (400, "cvar_alpha must be a number".to_string()))?
                    as f32;
                if !alpha.is_finite() || alpha <= 0.0 || alpha > 1.0 {
                    return Err((400, format!("cvar_alpha={alpha} must be in (0, 1]")));
                }
                alpha
            }
        };
        let num_modes = match body.get("num_modes") {
            Some(Value::Null) | None => 1usize,
            Some(v) => {
                let k = v
                    .as_u64()
                    .ok_or_else(|| (400, "num_modes must be a positive integer".to_string()))?
                    as usize;
                if k == 0 || batch % k != 0 {
                    return Err((
                        400,
                        format!("num_modes={k} must be >= 1 and divide batch={batch}"),
                    ));
                }
                k
            }
        };
        let macro_stride = match body.get("macro_stride") {
            Some(Value::Null) | None => 1usize,
            Some(v) => {
                let s = v
                    .as_u64()
                    .ok_or_else(|| (400, "macro_stride must be a positive integer".to_string()))?
                    as usize;
                if s == 0 {
                    return Err((400, "macro_stride must be >= 1".to_string()));
                }
                s
            }
        };
        let num_slots = match body.get("num_slots") {
            Some(Value::Null) | None => None,
            Some(v) => {
                let n = v
                    .as_u64()
                    .ok_or_else(|| (400, "num_slots must be a positive integer".to_string()))?
                    as usize;
                if n == 0 || d % n != 0 {
                    return Err((
                        400,
                        format!("num_slots={n} must be >= 1 and divide latent_dim={d}"),
                    ));
                }
                Some(n)
            }
        };

        let z_init = match body.get("z_init") {
            Some(Value::Null) | None => vec![0.0f32; batch * d],
            Some(v) => flatten_f32_array(v, batch * d, "z_init")?,
        };
        let actions = match body.get("actions") {
            Some(Value::Null) | None => vec![0.0f32; batch * horizon * a],
            Some(v) => flatten_f32_array(v, batch * horizon * a, "actions")?,
        };

        let out = match self {
            Self::Real(e) => e
                .rollout(
                    &z_init,
                    &actions,
                    batch,
                    horizon,
                    Some(gamma),
                    return_trajectory,
                )
                .map_err(|err| (500, err.to_string()))?,
            Self::Mock(m) => m
                .rollout(&z_init, &actions, batch, horizon, gamma, return_trajectory)
                .map_err(|err| (400, err))?,
        };

        let total_ms = t_total.elapsed().as_secs_f64() * 1000.0;
        let round3 = |x: f64| (x * 1000.0).round() / 1000.0;
        let round2 = |x: f64| (x * 100.0).round() / 100.0;

        let z_final_2d = reshape_2d(&out.z_final, batch, d);
        let rewards_2d = reshape_2d(&out.rewards, batch, horizon);
        let sigmas_2d = reshape_2d(&out.uncertainty_sigma, batch, horizon);
        let dones_2d = reshape_2d(&out.done_prob, batch, horizon);

        let (risk_scores, risk_best_idx) =
            aggregate_risk_scores(&out.cumulative_reward, num_modes, risk_mode, cvar_alpha);

        let mut resp = json!({
            "z_final": z_final_2d,
            "rewards": rewards_2d,
            "uncertainty_sigma": sigmas_2d,
            "done_prob": dones_2d,
            "cumulative_reward": out.cumulative_reward,
            "best_future_idx": out.best_future_idx,
            "latency_ms": round2(total_ms),
            "plan_tier": self.plan_tier(),
            "awzeal": {
                "backend": "awzeal_wm_trt",
                "runtime": "rust-awzeal-d",
                "lane": "WM_LANE_P2",
                "arch": dims.arch_name(),
                "plan_tier": self.plan_tier(),
                "batch_size": out.batch_size,
                "horizon": out.horizon,
                "effective_horizon": out.horizon * macro_stride,
                "macro_stride": macro_stride,
                "num_modes": num_modes,
                "risk_mode": risk_mode,
                "cvar_alpha": cvar_alpha,
                "num_slots": num_slots,
                "gamma": out.gamma,
                "latent_dim": out.latent_dim,
                "action_dim": out.action_dim,
                "latency_ms": round3(out.exec_ms),
                "per_step_ms": round3(out.per_step_ms),
                "total_ms": round3(total_ms),
                "vram_mb": out.vram_mb,
            }
        });

        if num_modes > 1 || risk_mode != "mean" {
            resp["risk_adjusted_return"] = json!(risk_scores);
            resp["risk_best_candidate_idx"] = json!(risk_best_idx);
        }

        if let Some(traj) = out.z_trajectory {
            resp["z_trajectory"] = json!(reshape_3d(&traj, batch, horizon, d));
        }

        Ok(resp)
    }
}

/// Group `B` rollout returns into `B / K` candidates of `K` stochastic branches
/// and score each candidate by `"mean"`, `"cvar"` (bottom-alpha tail), or `"minimax"`.
fn aggregate_risk_scores(
    cum_rewards: &[f32],
    num_modes: usize,
    risk_mode: &str,
    cvar_alpha: f32,
) -> (Vec<f32>, usize) {
    let k = num_modes.max(1);
    let n_candidates = cum_rewards.len() / k;
    let mut scores = Vec::with_capacity(n_candidates);
    let mut best_idx = 0usize;
    let mut best_val = f32::NEG_INFINITY;

    for c in 0..n_candidates {
        let slice = &cum_rewards[c * k..(c + 1) * k];
        let val = match risk_mode {
            "minimax" => slice.iter().copied().fold(f32::INFINITY, f32::min),
            "cvar" => {
                let mut sorted = slice.to_vec();
                sorted.sort_by(|a, b| a.total_cmp(b));
                let tail_n = ((k as f32 * cvar_alpha).ceil() as usize).clamp(1, k);
                sorted[..tail_n].iter().copied().sum::<f32>() / tail_n as f32
            }
            _ => slice.iter().copied().sum::<f32>() / k as f32,
        };
        if val > best_val {
            best_val = val;
            best_idx = c;
        }
        scores.push(val);
    }
    (scores, best_idx)
}

fn flatten_f32_array(val: &Value, expected_len: usize, field: &str) -> Result<Vec<f32>, (u16, String)> {
    let mut out = Vec::with_capacity(expected_len);
    fn walk(v: &Value, out: &mut Vec<f32>, field: &str) -> Result<(), (u16, String)> {
        match v {
            Value::Number(n) => {
                let f = n
                    .as_f64()
                    .ok_or_else(|| (400, format!("{field}: non-numeric element")))?
                    as f32;
                if !f.is_finite() {
                    return Err((400, format!("{field}: non-finite float")));
                }
                out.push(f);
                Ok(())
            }
            Value::Array(arr) => {
                for elem in arr {
                    walk(elem, out, field)?;
                }
                Ok(())
            }
            _ => Err((400, format!("{field}: expected nested numeric array"))),
        }
    }
    walk(val, &mut out, field)?;
    if out.len() != expected_len {
        return Err((
            400,
            format!("{field}: got {} floats, expected {expected_len}", out.len()),
        ));
    }
    Ok(out)
}

fn reshape_2d(flat: &[f32], rows: usize, cols: usize) -> Vec<&[f32]> {
    (0..rows).map(|r| &flat[r * cols..(r + 1) * cols]).collect()
}

fn reshape_3d(flat: &[f32], d0: usize, d1: usize, d2: usize) -> Vec<Vec<&[f32]>> {
    (0..d0)
        .map(|i| {
            (0..d1)
                .map(|j| {
                    let off = (i * d1 + j) * d2;
                    &flat[off..off + d2]
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::json;

    #[test]
    fn rejects_non_integer_or_negative_batch_and_horizon() {
        let engine = WorldModelRuntime::mock_default();
        for bad in [
            json!({"batch": -1, "horizon": 4}),
            json!({"batch": 1.5, "horizon": 4}),
            json!({"batch": "8", "horizon": 4}),
            json!({"batch_size": -2, "horizon": 4}),
            json!({"batch": 4, "horizon": -1}),
            json!({"batch": 4, "horizon": 2.5}),
            json!({"batch": 4, "horizon": "4"}),
            json!({"batch": 0, "horizon": 4}),
            json!({"batch": 4, "horizon": 0}),
        ] {
            let err = engine.rollout_from_json(&bad).expect_err(&format!("expected 400 for {bad}"));
            assert_eq!(err.0, 400, "expected HTTP 400 for {bad}, got {err:?}");
        }
        let ok = engine
            .rollout_from_json(&json!({"batch": 2, "horizon": 3}))
            .expect("valid batch/horizon should succeed");
        assert_eq!(ok["awzeal"]["batch_size"], 2);
        assert_eq!(ok["awzeal"]["horizon"], 3);
    }

    #[test]
    fn v2_risk_cvar_minimax_macro_stride_and_slots() {
        let engine = WorldModelRuntime::mock_default();
        // Reject invalid v2 parameters & non-bool return_trajectory
        for bad in [
            json!({"batch": 4, "horizon": 2, "return_trajectory": "yes"}),
            json!({"batch": 4, "horizon": 2, "risk_mode": "yolo"}),
            json!({"batch": 4, "horizon": 2, "cvar_alpha": 0.0}),
            json!({"batch": 4, "horizon": 2, "cvar_alpha": 1.5}),
            json!({"batch": 5, "horizon": 2, "num_modes": 2}),
            json!({"batch": 4, "horizon": 2, "macro_stride": 0}),
            json!({"batch": 4, "horizon": 2, "num_slots": 7}),
        ] {
            let err = engine.rollout_from_json(&bad).expect_err(&format!("expected 400 for {bad}"));
            assert_eq!(err.0, 400, "expected HTTP 400 for {bad}, got {err:?}");
        }

        // Valid v2 rollout combining macro_stride, num_modes, cvar, and num_slots (32 / 8 = 4)
        let ok = engine
            .rollout_from_json(&json!({
                "batch": 8,
                "horizon": 4,
                "macro_stride": 10,
                "num_modes": 4,
                "risk_mode": "cvar",
                "cvar_alpha": 0.25,
                "num_slots": 8
            }))
            .expect("valid v2 rollout should succeed");
        assert_eq!(ok["awzeal"]["effective_horizon"], 40);
        assert_eq!(ok["awzeal"]["num_modes"], 4);
        assert_eq!(ok["awzeal"]["risk_mode"], "cvar");
        assert_eq!(ok["awzeal"]["num_slots"], 8);
        assert_eq!(ok["risk_adjusted_return"].as_array().unwrap().len(), 2);

        // Exact CVaR vs mean selection on a risky candidate [+10, -50, +10, +10] vs safe [+2, +2, +2, +2]
        let returns = vec![10.0, -50.0, 10.0, 10.0, 2.0, 2.0, 2.0, 2.0];
        let (_mean_scores, mean_best) = aggregate_risk_scores(&returns, 4, "mean", 0.25);
        let (cvar_scores, cvar_best) = aggregate_risk_scores(&returns, 4, "cvar", 0.25);
        let (mini_scores, mini_best) = aggregate_risk_scores(&returns, 4, "minimax", 0.25);
        assert_eq!(mean_best, 1); // safe mean (+2) vs risky mean (-5)
        assert_eq!(cvar_best, 1);
        assert_eq!(mini_best, 1);
        assert!((cvar_scores[0] - (-50.0)).abs() < 1e-5);
        assert!((cvar_scores[1] - 2.0).abs() < 1e-5);
        assert!((mini_scores[0] - (-50.0)).abs() < 1e-5);

        // Risky positive-mean trap: [+10, +10, +10, -15] (mean=+3.75) vs safe [+2, +2, +2, +2] (mean=+2.0)
        let trap = vec![10.0, 10.0, 10.0, -15.0, 2.0, 2.0, 2.0, 2.0];
        let (_, trap_mean_best) = aggregate_risk_scores(&trap, 4, "mean", 0.25);
        let (_, trap_cvar_best) = aggregate_risk_scores(&trap, 4, "cvar", 0.25);
        assert_eq!(trap_mean_best, 0); // mean takes the risky trap
        assert_eq!(trap_cvar_best, 1); // CVaR avoids the tail catastrophe
    }
}
