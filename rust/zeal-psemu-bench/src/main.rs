#[cfg(not(feature = "std"))]
fn main() {}

#[cfg(feature = "std")]
fn main() {
    use std::hint::black_box;
    use std::time::Instant;
    use zeal_psemu_bench::*;

    let args: Vec<String> = std::env::args().collect();
    let mut kernel = "all";
    let mut iters: usize = 5;
    let mut i = 1;
    while i < args.len() {
        match args[i].as_str() {
            "--kernel" if i + 1 < args.len() => {
                kernel = args[i + 1].as_str();
                i += 2;
            }
            "--iters" if i + 1 < args.len() => {
                iters = args[i + 1].parse().unwrap_or(5).max(1);
                i += 2;
            }
            _ => i += 1,
        }
    }

    if kernel == "all" || kernel == "mrl64" {
        let n_neurons: usize = 262_144; // 64 MiB per arena (fits cleanly in UK / psemu)
        let base = mrl64_embed(b"nominal host telemetry cpu=12% mem=48% gpu=ok");
        let alert = mrl64_embed(b"ALERT critical anomaly spike cpu=99% mem=96% thermal=92C");
        let mut prev = vec![0.0f32; n_neurons * MRL_DIM];
        let mut curr = vec![0.0f32; n_neurons * MRL_DIM];
        for idx in 0..n_neurons {
            let off = idx * MRL_DIM;
            prev[off..off + MRL_DIM].copy_from_slice(&base);
            curr[off..off + MRL_DIM].copy_from_slice(&base);
        }
        for idx in (0..n_neurons).step_by(1024) {
            let off = idx * MRL_DIM;
            curr[off..off + MRL_DIM].copy_from_slice(&alert);
        }
        // Warmup
        let _ = black_box(mrl64_wake_gate_scan(black_box(&prev), black_box(&curr), 0.20));
        let t0 = Instant::now();
        let mut last = (0u64, 0.0f32);
        for _ in 0..iters {
            last = black_box(mrl64_wake_gate_scan(black_box(&prev), black_box(&curr), 0.20));
        }
        let secs = t0.elapsed().as_secs_f64();
        let total_neurons = (n_neurons * iters) as f64;
        let bytes_read = total_neurons * (MRL_DIM as f64) * 4.0 * 2.0;
        println!(
            "mrl64_wake_gate_scan | neurons={}x{} | elapsed={:.3}ms | {:.2}M neurons/s | {:.2} GB/s | woken={} acc={:.2}",
            n_neurons,
            iters,
            secs * 1e3,
            (total_neurons / secs) / 1e6,
            (bytes_read / secs) / 1e9,
            last.0,
            last.1
        );
    }

    if kernel == "all" || kernel == "ptq1" {
        let n_elems: usize = 4 * 1024 * 1024; // 4M f32 weights = 16 MiB
        let mut w = vec![0.0f32; n_elems];
        let mut rng: u64 = 0x9E37_79B9_7F4A_7C15;
        for slot in &mut w {
            rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let u = ((rng >> 40) as f32) * (1.0 / 16_777_216.0) - 0.5;
            *slot = u * 2.0;
        }
        let mut packed = vec![0u8; (n_elems / PTQ1_GROUP_SIZE) * PTQ1_BLOCK_BYTES];
        let mut unpacked = vec![0.0f32; n_elems];

        let _ = black_box(ptq1_0_quantize_slice(black_box(&w), black_box(&mut packed), 3));
        let t0 = Instant::now();
        let mut n_b = 0usize;
        for _ in 0..iters {
            n_b = black_box(ptq1_0_quantize_slice(black_box(&w), black_box(&mut packed), 3));
        }
        let secs = t0.elapsed().as_secs_f64();
        let total_elems = (n_elems * iters) as f64;
        println!(
            "ptq1_0_quantize_slice | elems={}x{} | elapsed={:.3}ms | {:.2}M elems/s | {:.2} ns/elem | out_bytes={} chk={}",
            n_elems,
            iters,
            secs * 1e3,
            (total_elems / secs) / 1e6,
            (secs * 1e9) / total_elems,
            n_b,
            packed[0]
        );

        let _ = black_box(ptq1_0_unpack_slice(black_box(&packed), black_box(&mut unpacked)));
        let t1 = Instant::now();
        let mut n_e = 0usize;
        for _ in 0..iters {
            n_e = black_box(ptq1_0_unpack_slice(black_box(&packed), black_box(&mut unpacked)));
        }
        let secs2 = t1.elapsed().as_secs_f64();
        println!(
            "ptq1_0_unpack_slice   | elems={}x{} | elapsed={:.3}ms | {:.2}M elems/s | {:.2} ns/elem | out_elems={} chk={:.3}",
            n_elems,
            iters,
            secs2 * 1e3,
            (total_elems / secs2) / 1e6,
            (secs2 * 1e9) / total_elems,
            n_e,
            unpacked[0]
        );
    }

    if kernel == "all" || kernel == "mxfp4" {
        let n_elems: usize = 8 * 1024 * 1024; // 8M elems = 262,144 blocks (4.46 MiB packed -> 32 MiB f32)
        let n_blks = n_elems / MXFP4_GROUP_SIZE;
        let mut raw = vec![0u8; n_blks * MXFP4_BLOCK_BYTES];
        let mut rng: u64 = 0xD1B5_4A32_D192_ED03;
        for b in 0..n_blks {
            let off = b * MXFP4_BLOCK_BYTES;
            raw[off] = 127; // scale = 0.5
            for j in 1..17 {
                rng = rng.wrapping_mul(6364136223846793005).wrapping_add(1);
                raw[off + j] = (rng >> 56) as u8;
            }
        }
        let mut out = vec![0.0f32; n_elems];
        let _ = black_box(mxfp4_dequant_slice(black_box(&raw), black_box(&mut out)));
        let t0 = Instant::now();
        let mut n_e = 0usize;
        for _ in 0..iters {
            n_e = black_box(mxfp4_dequant_slice(black_box(&raw), black_box(&mut out)));
        }
        let secs = t0.elapsed().as_secs_f64();
        let total_elems = (n_elems * iters) as f64;
        let out_bytes = total_elems * 4.0;
        println!(
            "mxfp4_dequant_slice   | elems={}x{} | elapsed={:.3}ms | {:.2}M elems/s | {:.2} GB/s out | out_elems={} chk={:.3}",
            n_elems,
            iters,
            secs * 1e3,
            (total_elems / secs) / 1e6,
            (out_bytes / secs) / 1e9,
            n_e,
            out[0]
        );
    }
}
