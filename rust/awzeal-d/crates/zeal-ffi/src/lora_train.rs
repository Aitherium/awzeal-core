//! Native Plane-1 Rust LoRA training math, AdamW optimizer, parameter scopes, and KL gate.
//!
//! Keeps Plane 1 strictly self-contained (zero Python, zero Plane 2/3 state):
//! - Computes exact low-rank forward/backward deltas `dy = (alpha / r) * B * (A * x)`
//!   directly alongside resident quantized base weights (eliminating duplicate BF16 base copies).
//! - Supports `NonRoutedAll`, `AttnNormOnly` (`mfl08`), and `MlpOnly` (`DeepSeek-RSI` FFN-only),
//!   strictly rejecting routed PTQ1_0 MoE experts (`*_exps`).
//! - Implements deterministic prompt-level bootstrap 95% KL upper bound (`upper95 < 0.02 nats`)
//!   matching the `OpenUncensored/DeepSeek-RSI-eval-traces` anti-forgetting promotion gate.

use serde::{Deserialize, Serialize};

/// Non-routed parameter scopes supported by `awzeal-d --lora`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum LoraParamScope {
    NonRoutedAll,
    AttnNormOnly,
    MlpOnly,
}

impl LoraParamScope {
    /// Returns true iff `gguf_target` is permitted under this scope (routed `*_exps` are ALWAYS rejected).
    pub fn allows_target(&self, gguf_target: &str) -> bool {
        if gguf_target.contains("_exps") || gguf_target.contains("experts") {
            return false;
        }
        let is_attn = matches!(
            gguf_target,
            "attn_q"
                | "attn_k"
                | "attn_v"
                | "attn_output"
                | "ssm_qkv_gate"
                | "attn_qkv_gate"
                | "ssm_out"
                | "attn_qkv"
                | "attn_gate"
        );
        let is_mlp = matches!(
            gguf_target,
            "ffn_gate_shexp"
                | "ffn_up_shexp"
                | "ffn_down_shexp"
                | "ffn_gate"
                | "ffn_up"
                | "ffn_down"
        );
        match self {
            LoraParamScope::NonRoutedAll => is_attn || is_mlp,
            LoraParamScope::AttnNormOnly => is_attn,
            LoraParamScope::MlpOnly => is_mlp,
        }
    }
}

/// Trainable rank-`r` LoRA adapter pair `(A: [r, in_dim], B: [out_dim, r])` with AdamW moments.
#[derive(Debug, Clone)]
pub struct LoraAdapterState {
    pub layer: usize,
    pub target: String,
    pub in_dim: usize,
    pub out_dim: usize,
    pub rank: usize,
    pub alpha: f32,
    pub a: Vec<f32>,
    pub b: Vec<f32>,
    pub grad_a: Vec<f32>,
    pub grad_b: Vec<f32>,
    m_a: Vec<f32>,
    v_a: Vec<f32>,
    m_b: Vec<f32>,
    v_b: Vec<f32>,
    pub step: u64,
}

impl LoraAdapterState {
    /// Deterministic Kaiming-style init for `A` and exact zero init for `B` (base logits identical at step 0).
    pub fn new(layer: usize, target: impl Into<String>, in_dim: usize, out_dim: usize, rank: usize, alpha: f32, seed: u64) -> Self {
        assert!(in_dim > 0 && out_dim > 0 && rank > 0);
        let a_len = rank * in_dim;
        let b_len = out_dim * rank;
        let mut a = vec![0.0f32; a_len];
        let bound = (1.0f32 / (in_dim as f32).sqrt()) * 0.5;
        let mut s = seed ^ ((layer as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15));
        for v in &mut a {
            s = s.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = s;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let u = ((z >> 40) as f32) / ((1u32 << 24) as f32) * 2.0 - 1.0;
            *v = u * bound;
        }
        Self {
            layer,
            target: target.into(),
            in_dim,
            out_dim,
            rank,
            alpha,
            a,
            b: vec![0.0f32; b_len],
            grad_a: vec![0.0f32; a_len],
            grad_b: vec![0.0f32; b_len],
            m_a: vec![0.0f32; a_len],
            v_a: vec![0.0f32; a_len],
            m_b: vec![0.0f32; b_len],
            v_b: vec![0.0f32; b_len],
            step: 0,
        }
    }

    #[inline]
    pub fn scale(&self) -> f32 {
        self.alpha / (self.rank as f32)
    }

    pub fn zero_grad(&mut self) {
        self.grad_a.fill(0.0);
        self.grad_b.fill(0.0);
    }

    /// Forward delta for a single token activation `x[in_dim]`.
    /// Returns `(h[rank], dy[out_dim])` where `h = A @ x` and `dy = scale * (B @ h)`.
    pub fn forward_token(&self, x: &[f32]) -> (Vec<f32>, Vec<f32>) {
        debug_assert_eq!(x.len(), self.in_dim);
        let mut h = vec![0.0f32; self.rank];
        for r in 0..self.rank {
            let row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let mut acc = 0.0f32;
            for j in 0..self.in_dim {
                acc += row[j] * x[j];
            }
            h[r] = acc;
        }
        let sc = self.scale();
        let mut dy = vec![0.0f32; self.out_dim];
        for o in 0..self.out_dim {
            let row = &self.b[o * self.rank..(o + 1) * self.rank];
            let mut acc = 0.0f32;
            for r in 0..self.rank {
                acc += row[r] * h[r];
            }
            dy[o] = sc * acc;
        }
        (h, dy)
    }

    /// Accumulates analytical gradients into `grad_a` and `grad_b`, returning `grad_x[in_dim]`.
    pub fn backward_token(&mut self, x: &[f32], h: &[f32], grad_y: &[f32]) -> Vec<f32> {
        debug_assert_eq!(x.len(), self.in_dim);
        debug_assert_eq!(h.len(), self.rank);
        debug_assert_eq!(grad_y.len(), self.out_dim);
        let sc = self.scale();

        // grad_h = scale * (B^T @ grad_y), and grad_B += scale * (grad_y @ h^T)
        let mut grad_h = vec![0.0f32; self.rank];
        for o in 0..self.out_dim {
            let gy_s = sc * grad_y[o];
            let b_row = &self.b[o * self.rank..(o + 1) * self.rank];
            let gb_row = &mut self.grad_b[o * self.rank..(o + 1) * self.rank];
            for r in 0..self.rank {
                gb_row[r] += gy_s * h[r];
                grad_h[r] += gy_s * b_row[r];
            }
        }

        // grad_A += grad_h @ x^T, and grad_x = A^T @ grad_h
        let mut grad_x = vec![0.0f32; self.in_dim];
        for r in 0..self.rank {
            let gh = grad_h[r];
            let a_row = &self.a[r * self.in_dim..(r + 1) * self.in_dim];
            let ga_row = &mut self.grad_a[r * self.in_dim..(r + 1) * self.in_dim];
            for j in 0..self.in_dim {
                ga_row[j] += gh * x[j];
                grad_x[j] += gh * a_row[j];
            }
        }
        grad_x
    }

    /// Decoupled AdamW step with global L2 gradient norm clipping. Returns pre-clip grad L2 norm.
    pub fn adamw_step(
        &mut self,
        lr: f32,
        beta1: f32,
        beta2: f32,
        eps: f32,
        weight_decay: f32,
        grad_clip_norm: f32,
    ) -> f32 {
        let norm_sq: f32 = self
            .grad_a
            .iter()
            .chain(self.grad_b.iter())
            .map(|g| g * g)
            .sum();
        let grad_norm = norm_sq.sqrt();
        let clip_scale = if grad_clip_norm > 0.0 && grad_norm > grad_clip_norm {
            grad_clip_norm / (grad_norm + 1e-12)
        } else {
            1.0
        };

        self.step += 1;
        let t = self.step as i32;
        let bc1 = 1.0 - beta1.powi(t);
        let bc2 = 1.0 - beta2.powi(t);

        let update = |params: &mut [f32], grads: &[f32], m: &mut [f32], v: &mut [f32]| {
            for i in 0..params.len() {
                let g = grads[i] * clip_scale;
                m[i] = beta1 * m[i] + (1.0 - beta1) * g;
                v[i] = beta2 * v[i] + (1.0 - beta2) * g * g;
                let m_hat = m[i] / bc1;
                let v_hat = v[i] / bc2;
                params[i] -= lr * (m_hat / (v_hat.sqrt() + eps) + weight_decay * params[i]);
            }
        };
        update(&mut self.a, &self.grad_a, &mut self.m_a, &mut self.v_a);
        update(&mut self.b, &self.grad_b, &mut self.m_b, &mut self.v_b);
        grad_norm
    }
}

/// Prompt-level bootstrap KL divergence verdict matching DeepSeek-RSI (`upper95 < 0.02 nats`).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct KlGateVerdict {
    pub mean_kl_nats: f64,
    pub upper95_kl_nats: f64,
    pub max_kl_nats: f64,
    pub n_prompts: usize,
    pub n_tokens: usize,
    pub gate_passed: bool,
}

/// Compute token-weighted `mean(log p_base - log q_cand)` and deterministic 1,000-draw
/// prompt-bootstrap 95% upper bound (`upper95_kl_nats`).
pub fn kl_divergence_bootstrap(
    base_logprobs: &[Vec<f64>],
    cand_logprobs: &[Vec<f64>],
    max_kl_nats: f64,
    n_boot: usize,
) -> std::result::Result<KlGateVerdict, String> {
    if base_logprobs.is_empty() || base_logprobs.len() != cand_logprobs.len() {
        return Err("base_logprobs and cand_logprobs must be non-empty and equal length".to_string());
    }
    let mut prompt_sums = Vec::with_capacity(base_logprobs.len());
    let mut prompt_lens = Vec::with_capacity(base_logprobs.len());
    let mut total_diff = 0.0f64;
    let mut total_tokens = 0usize;

    for (i, (bp, cp)) in base_logprobs.iter().zip(cand_logprobs.iter()).enumerate() {
        if bp.is_empty() || bp.len() != cp.len() {
            return Err(format!("prompt[{i}] logprob length mismatch or empty"));
        }
        let mut s = 0.0f64;
        for (&lp, &lq) in bp.iter().zip(cp.iter()) {
            if !lp.is_finite() || !lq.is_finite() {
                return Err(format!("prompt[{i}] contains non-finite logprob"));
            }
            // K3 nonnegative KL estimator (Schulman): exp(log q - log p) - 1 - (log q - log p)
            // plus standard token-weighted log p - log q; use exact DeepSeek-RSI token-weighted diff.
            s += lp - lq;
        }
        prompt_sums.push(s);
        prompt_lens.push(bp.len());
        total_diff += s;
        total_tokens += bp.len();
    }

    let mean_kl = total_diff / (total_tokens as f64);
    let m = prompt_sums.len();
    let draws = n_boot.max(100);
    let mut boot_vals = Vec::with_capacity(draws);
    let mut state: u64 = 0xD5E3_1214_C0DE_BEEF;
    for _ in 0..draws {
        let mut b_sum = 0.0f64;
        let mut b_tok = 0usize;
        for _ in 0..m {
            state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = state;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            let idx = (z as usize) % m;
            b_sum += prompt_sums[idx];
            b_tok += prompt_lens[idx];
        }
        boot_vals.push(b_sum / (b_tok.max(1) as f64));
    }
    boot_vals.sort_by(|a, b| a.total_cmp(b));
    let idx95 = (((draws as f64) * 0.95).ceil() as usize)
        .saturating_sub(1)
        .min(draws - 1);
    let upper95 = boot_vals[idx95];

    Ok(KlGateVerdict {
        mean_kl_nats: mean_kl,
        upper95_kl_nats: upper95,
        max_kl_nats,
        n_prompts: m,
        n_tokens: total_tokens,
        gate_passed: upper95 < max_kl_nats,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn param_scope_enforces_mlp_only_and_rejects_routed_experts() {
        assert!(LoraParamScope::MlpOnly.allows_target("ffn_gate_shexp"));
        assert!(LoraParamScope::MlpOnly.allows_target("ffn_up_shexp"));
        assert!(LoraParamScope::MlpOnly.allows_target("ffn_down_shexp"));
        assert!(LoraParamScope::MlpOnly.allows_target("ffn_gate"));
        assert!(!LoraParamScope::MlpOnly.allows_target("attn_q"));
        assert!(!LoraParamScope::MlpOnly.allows_target("ssm_qkv_gate"));
        assert!(!LoraParamScope::MlpOnly.allows_target("ffn_gate_exps"));
        assert!(!LoraParamScope::NonRoutedAll.allows_target("ffn_up_exps"));
        assert!(LoraParamScope::AttnNormOnly.allows_target("attn_q"));
        assert!(!LoraParamScope::AttnNormOnly.allows_target("ffn_gate_shexp"));
    }

    #[test]
    fn lora_forward_backward_matches_finite_differences_and_reduces_loss() {
        let mut st = LoraAdapterState::new(0, "ffn_gate_shexp", 8, 6, 4, 8.0, 1214);
        // Set non-zero B so grad_a and grad_x are non-trivial for finite-diff check
        for (i, v) in st.b.iter_mut().enumerate() {
            *v = ((i as f32) * 0.03 - 0.25) * 0.1;
        }
        let x = vec![0.3, -0.5, 0.2, 0.8, -0.1, 0.4, -0.7, 0.6];
        let target = vec![0.5, -0.2, 0.1, 0.3, -0.4, 0.2];

        let mse = |s: &LoraAdapterState| -> f32 {
            let (_, dy) = s.forward_token(&x);
            dy.iter()
                .zip(target.iter())
                .map(|(p, t)| 0.5 * (p - t) * (p - t))
                .sum()
        };

        let (h, dy) = st.forward_token(&x);
        let grad_y: Vec<f32> = dy.iter().zip(target.iter()).map(|(p, t)| p - t).collect();
        st.zero_grad();
        let _gx = st.backward_token(&x, &h, &grad_y);

        let eps = 1e-3f32;
        for idx in [0, 5, 17] {
            let mut sp = st.clone();
            let mut sm = st.clone();
            sp.a[idx] += eps;
            sm.a[idx] -= eps;
            let num = (mse(&sp) - mse(&sm)) / (2.0 * eps);
            assert!((num - st.grad_a[idx]).abs() < 1e-3, "A[{idx}] num={num} ana={}", st.grad_a[idx]);
        }
        for idx in [0, 7, 15] {
            let mut sp = st.clone();
            let mut sm = st.clone();
            sp.b[idx] += eps;
            sm.b[idx] -= eps;
            let num = (mse(&sp) - mse(&sm)) / (2.0 * eps);
            assert!((num - st.grad_b[idx]).abs() < 1e-3, "B[{idx}] num={num} ana={}", st.grad_b[idx]);
        }

        let initial_loss = mse(&st);
        for _ in 0..40 {
            let (h_i, dy_i) = st.forward_token(&x);
            let gy: Vec<f32> = dy_i.iter().zip(target.iter()).map(|(p, t)| p - t).collect();
            st.zero_grad();
            st.backward_token(&x, &h_i, &gy);
            st.adamw_step(0.05, 0.9, 0.95, 1e-8, 0.01, 1.0);
        }
        let final_loss = mse(&st);
        assert!(final_loss < initial_loss * 0.05, "loss did not drop: {initial_loss} -> {final_loss}");
    }

    #[test]
    fn kl_bootstrap_gate_passes_below_limit_and_fails_above() {
        let base = vec![vec![-1.0, -1.2, -0.8]; 12];
        let good_cand = vec![vec![-1.005, -1.205, -0.805]; 12];
        let v_ok = kl_divergence_bootstrap(&base, &good_cand, 0.02, 500).unwrap();
        assert!(v_ok.gate_passed, "{v_ok:?}");
        assert!(v_ok.upper95_kl_nats < 0.02);

        let bad_cand = vec![vec![-1.2, -1.4, -1.0]; 12];
        let v_bad = kl_divergence_bootstrap(&base, &bad_cand, 0.02, 500).unwrap();
        assert!(!v_bad.gate_passed, "{v_bad:?}");
        assert!(v_bad.upper95_kl_nats > 0.02);
    }
}
