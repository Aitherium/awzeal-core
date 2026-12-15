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
use zeal_server::scheduler::{ContinuousBatchScheduler, SchedulerConfig};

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

    let state = Arc::new(AppState {
        scheduler: Arc::clone(&scheduler),
        nvml,
    });

    let bind = format!("{}:{}", cli.host, cli.port);
    let srv = spawn_http_server(&bind, state).await?;
    tracing::info!(
        addr = %srv.local_addr,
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
