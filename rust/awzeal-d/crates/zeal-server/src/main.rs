//! `awzeal-d` — Native Rust Plane 1 continuous-batching inference daemon for AitherOS.
//!
//! Hard TCB Boundary: Plane 1 GPU inference engine, scheduler, and telemetry only.

use clap::Parser;
use std::sync::Arc;
use tracing_subscriber::EnvFilter;
use zeal_server::backend::{MockBackend, MockTokenizer};
use zeal_server::config::{Cli, PkvConfig, SpecConfig};
use zeal_server::http::{AppState, spawn_http_server};
use zeal_server::loop_steer::LoopSteerConfig;
use zeal_server::nvml::{NvmlReader, run_nvml_helper_main};
use zeal_server::real_engine::RealQwen4Backend;
use zeal_server::reflex_vision::ReflexVisionRuntime;
use zeal_server::scheduler::{ContinuousBatchScheduler, SchedulerConfig};
use zeal_server::stillness::StillnessRuntime;
use zeal_server::worldmodel::WorldModelRuntime;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();

    // Isolated NVML helper sub-mode: runs direct dlopen("libnvidia-ml.so.1") in a single-threaded
    // process BEFORE any Tokio runtime or CUDA context is initialized (fast ~70ms init, immune to
    // WSL2 /dev/dxg deadlocks).
    if cli.nvml_helper {
        std::process::exit(run_nvml_helper_main(cli.nvml_device, cli.nvml_interval_s));
    }

    let worker_threads = std::thread::available_parallelism()
        .map(|n| n.get().clamp(2, 4))
        .unwrap_or(4);
    let rt = tokio::runtime::Builder::new_multi_thread()
        .worker_threads(worker_threads)
        .enable_all()
        .build()?;
    rt.block_on(async_main(cli))
}

async fn async_main(cli: Cli) -> Result<(), Box<dyn std::error::Error>> {
    tracing_subscriber::fmt()
        .with_env_filter(
            EnvFilter::try_from_default_env().unwrap_or_else(|_| EnvFilter::new("info")),
        )
        .with_target(false)
        .init();

    let kv_quant = cli.resolved_kv_quant();
    let spec_cfg = SpecConfig::from_env();
    let pkv_cfg = PkvConfig::from_env();
    let loop_steer_cfg = LoopSteerConfig::from_env();
    let sched_cfg = SchedulerConfig {
        model_id: cli.model_id.clone(),
        extra_aliases: cli.parsed_extra_aliases(),
        prefill_chunk: cli.prefill_chunk,
        prefill_chunk_busy: cli.prefill_chunk_busy,
        interactive_slots: cli.interactive_slots,
        bg_prefill_share: cli.bg_prefill_share,
        bg_prefill_share_interactive: cli.bg_prefill_share_interactive,
        prefill_aging_tps: cli.prefill_aging_tps,
        spec: spec_cfg,
        pkv: pkv_cfg.clone(),
        loop_steer: loop_steer_cfg,
    };

    let nvml = Arc::new(NvmlReader::start(
        cli.nvml_device,
        cli.nvml_interval_s,
        !cli.disable_nvml,
        true,
    ));

    let scheduler = if cli.mock_engine {
        let backend = MockBackend::new(
            cli.n_slots,
            cli.max_ctx,
            cli.max_pages,
            kv_quant,
            cli.mock_step_delay_ms,
            cli.mock_prefill_delay_ms,
            pkv_cfg.enabled,
        );
        let tok = Arc::new(MockTokenizer::default());
        ContinuousBatchScheduler::spawn(backend, tok, sched_cfg)
    } else {
        let (backend, tok) = RealQwen4Backend::load(&cli, &pkv_cfg, &sched_cfg.spec)?;
        ContinuousBatchScheduler::spawn(backend, tok, sched_cfg)
    };

    let worldmodel = if cli.wm_plan.trim().is_empty() {
        None
    } else if cli.mock_engine && cli.wm_plan.trim().eq_ignore_ascii_case("mock") {
        let wm = WorldModelRuntime::mock_default();
        tracing::info!(arch = wm.dims().arch_name(), "embedded mock worldmodel enabled");
        Some(wm)
    } else {
        let wm = WorldModelRuntime::load_real(
            &cli.wm_lib,
            &cli.wm_plan,
            &cli.wm_trt_lib_dir,
            cli.wm_device,
            cli.wm_on_demand,
        )
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        let d = wm.dims();
        tracing::info!(
            plan = %cli.wm_plan,
            arch = d.arch_name(),
            tier = wm.plan_tier(),
            max_batch = d.max_batch,
            latent_dim = d.latent_dim,
            action_dim = d.action_dim,
            max_horizon = d.max_horizon,
            on_demand = cli.wm_on_demand,
            "embedded native TensorRT worldmodel ready inside awzeal-d"
        );
        Some(wm)
    };

    let stillness = if cli.stillness.trim().is_empty() {
        None
    } else {
        let st = StillnessRuntime::load(
            &cli.stillness,
            &cli.stillness_lib,
            cli.stillness_max_k,
            cli.stillness_halt_threshold,
            !cli.mock_engine,
            cli.wm_device,
        )
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))?;
        let info = st.info();
        let pol = st.policy();
        tracing::info!(
            sidecar = %cli.stillness,
            base_model = %info.base_model_id,
            hidden_size = info.hidden_size,
            core_start = info.core_start,
            core_end = info.core_end,
            max_k = pol.max_k,
            halt_threshold = pol.halt_prob,
            "Anima Stillness Level 2 recurrent-depth sidecar ready inside awzeal-d"
        );
        Some(st)
    };

    let reflex_vision = {
        let env_disabled = std::env::var("AWZEAL_REFLEX_VISION")
            .ok()
            .map(|v| matches!(v.trim().to_ascii_lowercase().as_str(), "0" | "false" | "off" | "none"))
            .unwrap_or(false);
        let arg_trimmed = cli.reflex_vision_model.trim();
        let explicitly_off = env_disabled
            || matches!(arg_trimmed.to_ascii_lowercase().as_str(), "off" | "none" | "0");
        if explicitly_off {
            None
        } else {
            let model_path = if arg_trimmed.is_empty() {
                ReflexVisionRuntime::default_model_path()
            } else {
                std::path::PathBuf::from(arg_trimmed)
            };
            let head_path = if cli.reflex_vision_head.trim().is_empty() {
                ReflexVisionRuntime::default_head_path()
            } else {
                std::path::PathBuf::from(cli.reflex_vision_head.trim())
            };
            if model_path.exists() {
                match ReflexVisionRuntime::load(&model_path, &head_path) {
                    Ok(rv) => {
                        let st = rv.status();
                        tracing::info!(
                            model = %st.model_path,
                            head = %st.head_path,
                            adapted = st.adapted,
                            n_samples = st.n_samples,
                            vram_mib = st.vram_mib,
                            "Tier-1 Reflex Vision (BlazeGaze CPU) ready inside awzeal-d"
                        );
                        Some(rv)
                    }
                    Err(e) => {
                        if !arg_trimmed.is_empty() {
                            return Err(Box::new(std::io::Error::new(std::io::ErrorKind::Other, e)));
                        }
                        tracing::warn!(error = %e, path = %model_path.display(), "failed to auto-load reflex vision weights; continuing without reflex vision");
                        None
                    }
                }
            } else if !arg_trimmed.is_empty() {
                return Err(Box::new(std::io::Error::new(
                    std::io::ErrorKind::NotFound,
                    format!("reflex vision model not found: {}", model_path.display()),
                )));
            } else {
                None
            }
        }
    };

    if !cli.api_token.trim().is_empty() {
        let mut lcfg = scheduler.lora_hotload_config();
        for part in cli.api_token.split(',') {
            let trimmed = part.trim();
            if !trimmed.is_empty() && !lcfg.admin_tokens.iter().any(|t| t == trimmed) {
                lcfg.admin_tokens.push(trimmed.to_string());
            }
        }
        scheduler.set_lora_hotload_config(lcfg);
    }

    let has_tokens = !scheduler.lora_hotload_config().admin_tokens.is_empty();
    zeal_server::config::validate_bind_security(
        &cli.host,
        has_tokens,
        cli.allow_unauthenticated,
    )
    .map_err(|e| std::io::Error::new(std::io::ErrorKind::PermissionDenied, e))?;

    let state = Arc::new(AppState {
        scheduler: Arc::clone(&scheduler),
        nvml,
        worldmodel,
        stillness,
        reflex_vision,
    });

    let bind = format!("{}:{}", cli.host, cli.port);
    let cert_p = cli.tls_cert.trim();
    let key_p = cli.tls_key.trim();
    let ca_p = cli.tls_ca.trim();
    let tls_enabled = !cert_p.is_empty() || !key_p.is_empty();
    let srv = if tls_enabled {
        if cert_p.is_empty() || key_p.is_empty() {
            return Err(Box::new(std::io::Error::new(
                std::io::ErrorKind::InvalidInput,
                "both --tls-cert and --tls-key must be set together to enable TLS",
            )));
        }
        let tls_cfg = zeal_server::http::TlsServerConfig {
            cert_path: std::path::PathBuf::from(cert_p),
            key_path: std::path::PathBuf::from(key_p),
            ca_path: if ca_p.is_empty() {
                None
            } else {
                Some(std::path::PathBuf::from(ca_p))
            },
        };
        zeal_server::http::spawn_https_server(&bind, state, tls_cfg).await?
    } else {
        spawn_http_server(&bind, state).await?
    };
    tracing::info!(
        addr = %srv.local_addr,
        tls = tls_enabled,
        mtls = tls_enabled && !ca_p.is_empty(),
        auth = has_tokens,
        model = %cli.model_id,
        slots = cli.n_slots,
        interactive_slots = cli.interactive_slots,
        kv = kv_quant.as_str(),
        mock = cli.mock_engine,
        "awzeal-d listening"
    );

    wait_for_shutdown_signal().await;
    tracing::info!("awzeal-d shutting down cleanly");
    srv.shutdown().await;
    scheduler.shutdown();
    Ok(())
}

async fn wait_for_shutdown_signal() {
    #[cfg(unix)]
    {
        use tokio::signal::unix::{SignalKind, signal};
        let mut sigterm = signal(SignalKind::terminate()).expect("install SIGTERM handler");
        tokio::select! {
            _ = tokio::signal::ctrl_c() => {}
            _ = sigterm.recv() => {}
        }
    }
    #[cfg(not(unix))]
    {
        let _ = tokio::signal::ctrl_c().await;
    }
}
