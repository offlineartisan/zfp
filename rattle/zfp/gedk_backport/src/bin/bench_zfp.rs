//! Pinned baseline throughput benchmark for `zfp_gedk`.
//!
//! Run with: `taskset -c 0 cargo run --offline --release --bin bench_zfp`

use std::hint::black_box;
use std::time::Instant;
use zfp_gedk::dsp::{
    ZfpParams, ZfpType, zfp_compress_1d_f32, zfp_compress_1d_f64, zfp_compress_2d_f32,
    zfp_compress_2d_f64, zfp_decompress_1d_f32, zfp_decompress_1d_f64, zfp_decompress_2d_f32,
    zfp_decompress_2d_f64, zfp_max_compressed_bytes,
};

fn splitmix64_next(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

fn rand_uniform_signed(state: &mut u64) -> f64 {
    let r = splitmix64_next(state) >> 11;
    (r as f64 / (1u64 << 52) as f64) - 1.0
}

fn fill_d1_f32(out: &mut [f32], seed: u64) {
    let n = out.len();
    let mut rng = seed;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = i as f64 / n as f64;
        let sig = 0.65 * (2.0 * std::f64::consts::PI * 3.0 * t).sin()
            + 0.25 * (2.0 * std::f64::consts::PI * 17.0 * t + 0.4).cos()
            + 0.10 * (2.0 * std::f64::consts::PI * 53.0 * t - 0.9).sin()
            + 0.015 * rand_uniform_signed(&mut rng);
        *slot = sig as f32;
    }
}

fn fill_d1_f64(out: &mut [f64], seed: u64) {
    let n = out.len();
    let mut rng = seed;
    for (i, slot) in out.iter_mut().enumerate() {
        let t = i as f64 / n as f64;
        let env = 0.25 + 0.75 * (-2.5 * (t - 0.5) * (t - 0.5)).exp();
        *slot = env
            * (1.25 * (2.0 * std::f64::consts::PI * 5.0 * t).sin()
                + 0.40 * (2.0 * std::f64::consts::PI * 29.0 * t + 0.7).cos()
                + 0.08 * (2.0 * std::f64::consts::PI * 97.0 * t).sin())
            + 0.002 * rand_uniform_signed(&mut rng);
    }
}

fn fill_d2_f32(out: &mut [f32], nx: usize, ny: usize, seed: u64) {
    let mut rng = seed;
    for y in 0..ny {
        let vy = y as f64 / ny as f64;
        for x in 0..nx {
            let vx = x as f64 / nx as f64;
            let r2 = (vx - 0.35) * (vx - 0.35) + (vy - 0.60) * (vy - 0.60);
            let g = 2.0 * (-18.0 * r2).exp();
            let w = 0.5
                * (2.0 * std::f64::consts::PI * 2.0 * vx).sin()
                * (2.0 * std::f64::consts::PI * 3.0 * vy).cos()
                + 0.25 * (2.0 * std::f64::consts::PI * (4.0 * vx - 5.0 * vy)).sin()
                + 0.01 * rand_uniform_signed(&mut rng);
            out[y * nx + x] = (g + w) as f32;
        }
    }
}

fn fill_d2_f64(out: &mut [f64], nx: usize, ny: usize, seed: u64) {
    let mut rng = seed;
    for y in 0..ny {
        let vy = y as f64 / ny as f64;
        for x in 0..nx {
            let vx = x as f64 / nx as f64;
            let r2 = (vx - 0.35) * (vx - 0.35) + (vy - 0.60) * (vy - 0.60);
            let g = 2.0 * (-18.0 * r2).exp();
            let w = 0.5
                * (2.0 * std::f64::consts::PI * 2.0 * vx).sin()
                * (2.0 * std::f64::consts::PI * 3.0 * vy).cos()
                + 0.25 * (2.0 * std::f64::consts::PI * (4.0 * vx - 5.0 * vy)).sin()
                + 0.01 * rand_uniform_signed(&mut rng);
            out[y * nx + x] = g + w;
        }
    }
}

fn measure_pair(
    name: &str,
    input_bytes: usize,
    zbytes: usize,
    blocks: usize,
    rounds: usize,
    iters: usize,
    mut enc: impl FnMut() -> usize,
    mut dec: impl FnMut() -> usize,
) {
    // Warmup
    for _ in 0..iters {
        black_box(enc());
        black_box(dec());
    }

    let mut enc_ns = Vec::with_capacity(rounds);
    let mut dec_ns = Vec::with_capacity(rounds);
    for _ in 0..rounds {
        let t0 = Instant::now();
        for _ in 0..iters {
            black_box(enc());
        }
        enc_ns.push(t0.elapsed().as_nanos() as f64 / iters as f64);

        let t1 = Instant::now();
        for _ in 0..iters {
            black_box(dec());
        }
        dec_ns.push(t1.elapsed().as_nanos() as f64 / iters as f64);
    }

    enc_ns.sort_by(|a, b| a.total_cmp(b));
    dec_ns.sort_by(|a, b| a.total_cmp(b));
    let mid = rounds / 2;
    let p99 = ((rounds * 99) / 100).min(rounds - 1);

    let enc_med = enc_ns[mid];
    let enc_p99 = enc_ns[p99];
    let dec_med = dec_ns[mid];
    let dec_p99 = dec_ns[p99];

    let bytes_f = input_bytes as f64;
    let enc_mbs = (bytes_f / 1e6) / (enc_med / 1e9);
    let dec_mbs = (bytes_f / 1e6) / (dec_med / 1e9);
    let enc_ns_blk = enc_med / blocks as f64;
    let dec_ns_blk = dec_med / blocks as f64;
    let ratio = bytes_f / zbytes as f64;

    println!(
        "{name:<18} in={input_bytes:>6} B  zfp={zbytes:>5} B  ratio={ratio:>5.2}x | \
         enc: {enc_mbs:>7.2} MB/s ({enc_ns_blk:>6.1} ns/blk, p99={enc_p99:>8.0} ns) | \
         dec: {dec_mbs:>7.2} MB/s ({dec_ns_blk:>6.1} ns/blk, p99={dec_p99:>8.0} ns)"
    );
}

fn main() {
    const ROUNDS: usize = 15;
    const ITERS_4K: usize = 64;
    const ITERS_65K: usize = 8;

    println!("zfp_gedk baseline benchmark (pure Rust, release, pinned CPU recommended)");
    println!("rounds={ROUNDS}, iters_4k={ITERS_4K}, iters_65k={ITERS_65K}");

    // 1D f32 fixed-rate 8 b/v (4096)
    {
        let mut input = vec![0.0f32; 4096];
        fill_d1_f32(&mut input, 0x1020_3040_5060_7080);
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 4096];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d1_f32_rate8",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_1d_f32(&input, params, &mut zbuf),
            || zfp_decompress_1d_f32(&zslice, params, &mut out),
        );
    }

    // 1D f32 reversible (4096)
    {
        let mut input = vec![0.0f32; 4096];
        fill_d1_f32(&mut input, 0x2132_4354_6576_8798);
        let params = ZfpParams::reversible();
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 4096];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d1_f32_rev",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_1d_f32(&input, params, &mut zbuf),
            || zfp_decompress_1d_f32(&zslice, params, &mut out),
        );
    }

    // 1D f64 fixed-accuracy 1e-4 (4096)
    {
        let mut input = vec![0.0f64; 4096];
        fill_d1_f64(&mut input, 0x3141_5926_5358_9793);
        let (params, _) = ZfpParams::fixed_accuracy(1e-4);
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f64; 4096];
        let zsize = zfp_compress_1d_f64(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d1_f64_acc",
            input.len() * 8,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_1d_f64(&input, params, &mut zbuf),
            || zfp_decompress_1d_f64(&zslice, params, &mut out),
        );
    }

    // 1D f32 fixed-rate 8 b/v (65536)
    {
        let mut input = vec![0.0f32; 65536];
        fill_d1_f32(&mut input, 0xdead_beef_cafe_babe);
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let blocks = 65536 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 65536];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d1_f32_rate8_65k",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_65K,
            || zfp_compress_1d_f32(&input, params, &mut zbuf),
            || zfp_decompress_1d_f32(&zslice, params, &mut out),
        );
    }

    // 2D f32 fixed-rate 8 b/v (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f32; nx * ny];
        fill_d2_f32(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 2, false);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; nx * ny];
        let zsize = zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d2_f32_rate8",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf),
            || zfp_decompress_2d_f32(&zslice, nx, ny, params, &mut out),
        );
    }

    // 2D f32 fixed-precision 16 (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f32; nx * ny];
        fill_d2_f32(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let params = ZfpParams::fixed_precision(16);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; nx * ny];
        let zsize = zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d2_f32_prec16",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf),
            || zfp_decompress_2d_f32(&zslice, nx, ny, params, &mut out),
        );
    }

    // 2D f64 fixed-accuracy 1e-4 (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f64; nx * ny];
        fill_d2_f64(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let (params, _) = ZfpParams::fixed_accuracy(1e-4);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f64; nx * ny];
        let zsize = zfp_compress_2d_f64(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d2_f64_acc",
            input.len() * 8,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_2d_f64(&input, nx, ny, params, &mut zbuf),
            || zfp_decompress_2d_f64(&zslice, nx, ny, params, &mut out),
        );
    }

    // 2D f32 reversible (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f32; nx * ny];
        fill_d2_f32(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let params = ZfpParams::reversible();
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; nx * ny];
        let zsize = zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        measure_pair(
            "d2_f32_rev",
            input.len() * 4,
            zsize,
            blocks,
            ROUNDS,
            ITERS_4K,
            || zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf),
            || zfp_decompress_2d_f32(&zslice, nx, ny, params, &mut out),
        );
    }
}
