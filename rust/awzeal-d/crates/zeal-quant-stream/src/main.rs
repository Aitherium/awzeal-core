//! `awzeal-quant-stream` — Native zero-staging sliding-window GGUF streaming quantizer.

use clap::Parser;
use std::path::PathBuf;
use zeal_quant_stream::{QuantStreamConfig, run_quant_stream};

#[derive(Debug, Parser)]
#[command(
    name = "awzeal-quant-stream",
    about = "Zero-staging sliding-window streaming GGUF quantizer (MXFP4/Q8_0 -> PTQ1_0/LB2 v3 HYBRID_SPARSE)"
)]
struct Cli {
    /// JSON manifest of ordered split parts ([{name, size, url}, ...])
    #[arg(long)]
    parts_json: PathBuf,

    /// Optional file containing Bearer token for authenticated release URLs
    #[arg(long)]
    token_file: Option<PathBuf>,

    /// Bounded transient sliding-window cache directory
    #[arg(long)]
    cache_dir: PathBuf,

    /// Destination quantized GGUF v3 file path
    #[arg(long)]
    output_gguf: PathBuf,

    /// Number of hot routed experts per layer kept at PTQ1_0 (1.75 bpw)
    #[arg(long, default_value_t = 32)]
    hot_experts: usize,

    /// Target binary rank for cold routed experts (LB2 v3)
    #[arg(long, default_value_t = 640)]
    cold_rank: usize,

    /// Alternating (h, g) refinement iterations for LB2 factorization
    #[arg(long, default_value_t = 2)]
    refine_iters: usize,

    /// Coordinate-descent iterations for PTQ1_0 hot experts
    #[arg(long, default_value_t = 3)]
    ptq1_iters: usize,

    /// Lookahead prefetch window in parts (total cached parts <= 1 + prefetch)
    #[arg(long, default_value_t = 2)]
    prefetch: usize,

    /// Resume from existing .state.json checkpoint if compatible
    #[arg(long, default_value_t = true)]
    resume: bool,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let cli = Cli::parse();
    let cfg = QuantStreamConfig {
        parts_json: cli.parts_json,
        token_file: cli.token_file,
        cache_dir: cli.cache_dir,
        output_gguf: cli.output_gguf,
        hot_experts: cli.hot_experts,
        cold_rank: cli.cold_rank,
        refine_iters: cli.refine_iters,
        ptq1_iters: cli.ptq1_iters,
        prefetch: cli.prefetch,
        resume: cli.resume,
        max_tensors_stop: None,
    };
    let manifest = run_quant_stream(&cfg)?;
    println!("{}", serde_json::to_string_pretty(&manifest)?);
    Ok(())
}
