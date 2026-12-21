//! Unified parity dumper and single-round 3-way benchmark runner for `zfp_gedk`.
//!
//! Includes the untouched Stage 2 snapshot (`orig_snapshot/dsp.rs`) as `orig_dsp`
//! so `gedk-rust-orig`, `gedk-rust-backport`, and `gedk-rattle-opt` compile with
//! the exact same `rustc` flags (`opt-level=3`, `codegen-units=1`).

#[allow(dead_code)]
#[path = "../../orig_snapshot/dsp.rs"]
mod orig_dsp;

use std::env;
use std::fs;
use std::hint::black_box;
use std::path::Path;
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

fn read_f32_le(path: &Path) -> Vec<f32> {
    let bytes = fs::read(path).expect("read f32 input");
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f64_le(path: &Path) -> Vec<f64> {
    let bytes = fs::read(path).expect("read f64 input");
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn write_f32_le(path: &Path, data: &[f32]) {
    let mut bytes = Vec::with_capacity(data.len() * 4);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write f32 output");
}

fn write_f64_le(path: &Path, data: &[f64]) {
    let mut bytes = Vec::with_capacity(data.len() * 8);
    for &v in data {
        bytes.extend_from_slice(&v.to_le_bytes());
    }
    fs::write(path, bytes).expect("write f64 output");
}

fn to_orig_params(p: ZfpParams) -> orig_dsp::ZfpParams {
    orig_dsp::ZfpParams::expert(p.minbits, p.maxbits, p.maxprec, p.minexp)
}

fn dump_oracle(use_orig: bool, oracle_dir: &Path, out_dir: &Path) {
    fs::create_dir_all(out_dir).expect("mkdir out_dir");

    // 1. d1_f32_rate8
    {
        let input = read_f32_le(&oracle_dir.join("inputs/d1_f32_rate8.bin"));
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f32; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_1d_f32(&input, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_1d_f32(&input, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_1d_f32(&zbuf[..zsize], to_orig_params(params), &mut dec)
        } else {
            zfp_decompress_1d_f32(&zbuf[..zsize], params, &mut dec)
        };
        fs::write(out_dir.join("d1_f32_rate8.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f32_le(&out_dir.join("d1_f32_rate8.dec.bin"), &dec);
    }

    // 2. d1_f32_rev
    {
        let input = read_f32_le(&oracle_dir.join("inputs/d1_f32_rev.bin"));
        let params = ZfpParams::reversible();
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f32; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_1d_f32(&input, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_1d_f32(&input, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_1d_f32(&zbuf[..zsize], to_orig_params(params), &mut dec)
        } else {
            zfp_decompress_1d_f32(&zbuf[..zsize], params, &mut dec)
        };
        fs::write(out_dir.join("d1_f32_rev.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f32_le(&out_dir.join("d1_f32_rev.dec.bin"), &dec);
    }

    // 3. d1_f64_acc
    {
        let input = read_f64_le(&oracle_dir.join("inputs/d1_f64_acc.bin"));
        let (params, _) = ZfpParams::fixed_accuracy(1e-4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 1, input.len() / 4);
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f64; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_1d_f64(&input, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_1d_f64(&input, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_1d_f64(&zbuf[..zsize], to_orig_params(params), &mut dec)
        } else {
            zfp_decompress_1d_f64(&zbuf[..zsize], params, &mut dec)
        };
        fs::write(out_dir.join("d1_f64_acc.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f64_le(&out_dir.join("d1_f64_acc.dec.bin"), &dec);
    }

    // 4. d2_f32_prec16
    {
        let input = read_f32_le(&oracle_dir.join("inputs/d2_f32_prec16.bin"));
        let params = ZfpParams::fixed_precision(16);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, (64 / 4) * (64 / 4));
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f32; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_2d_f32(&input, 64, 64, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_2d_f32(&input, 64, 64, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_2d_f32(
                &zbuf[..zsize],
                64,
                64,
                to_orig_params(params),
                &mut dec,
            )
        } else {
            zfp_decompress_2d_f32(&zbuf[..zsize], 64, 64, params, &mut dec)
        };
        fs::write(out_dir.join("d2_f32_prec16.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f32_le(&out_dir.join("d2_f32_prec16.dec.bin"), &dec);
    }

    // 5. d1_f32_edge
    {
        let input = read_f32_le(&oracle_dir.join("inputs/d1_f32_edge.bin"));
        let params = ZfpParams::reversible();
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f32; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_1d_f32(&input, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_1d_f32(&input, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_1d_f32(&zbuf[..zsize], to_orig_params(params), &mut dec)
        } else {
            zfp_decompress_1d_f32(&zbuf[..zsize], params, &mut dec)
        };
        fs::write(out_dir.join("d1_f32_edge.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f32_le(&out_dir.join("d1_f32_edge.dec.bin"), &dec);
    }

    // 6. d1_f32_65k
    {
        let input = read_f32_le(&oracle_dir.join("inputs/d1_f32_65k.bin"));
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
        let mut zbuf = vec![0u8; max_b];
        let mut dec = vec![0.0f32; input.len()];
        let zsize = if use_orig {
            orig_dsp::zfp_compress_1d_f32(&input, to_orig_params(params), &mut zbuf)
        } else {
            zfp_compress_1d_f32(&input, params, &mut zbuf)
        };
        let _ = if use_orig {
            orig_dsp::zfp_decompress_1d_f32(&zbuf[..zsize], to_orig_params(params), &mut dec)
        } else {
            zfp_decompress_1d_f32(&zbuf[..zsize], params, &mut dec)
        };
        fs::write(out_dir.join("d1_f32_65k.zfp.bin"), &zbuf[..zsize]).unwrap();
        write_f32_le(&out_dir.join("d1_f32_65k.dec.bin"), &dec);
    }
}

fn bench_one_case(
    name: &str,
    input_bytes: usize,
    blocks: usize,
    iters: usize,
    mut enc: impl FnMut() -> usize,
    mut dec: impl FnMut() -> usize,
) {
    // Warm-up
    for _ in 0..iters.min(8) {
        black_box(enc());
        black_box(dec());
    }

    let t0 = Instant::now();
    for _ in 0..iters {
        black_box(enc());
    }
    let enc_ns = t0.elapsed().as_nanos();

    let t1 = Instant::now();
    for _ in 0..iters {
        black_box(dec());
    }
    let dec_ns = t1.elapsed().as_nanos();

    let total_blocks = blocks * iters;
    let total_bytes = input_bytes * iters;
    println!(
        "{name}_enc,{total_blocks},{total_bytes},{enc_ns},{:.4}",
        enc_ns as f64 / total_blocks as f64
    );
    println!(
        "{name}_dec,{total_blocks},{total_bytes},{dec_ns},{:.4}",
        dec_ns as f64 / total_blocks as f64
    );
}

fn run_bench_round(use_orig: bool) {
    const ITERS_4K: usize = 64;
    const ITERS_65K: usize = 8;

    // 1D f32 fixed-rate 8 b/v (4096)
    {
        let mut input = vec![0.0f32; 4096];
        fill_d1_f32(&mut input, 0x1020_3040_5060_7080);
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let op = to_orig_params(params);
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 4096];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d1_f32_rate8",
            input.len() * 4,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_1d_f32(&input, op, &mut zbuf)
                } else {
                    zfp_compress_1d_f32(&input, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_1d_f32(&zslice, op, &mut out)
                } else {
                    zfp_decompress_1d_f32(&zslice, params, &mut out)
                }
            },
        );
    }

    // 1D f32 reversible (4096)
    {
        let mut input = vec![0.0f32; 4096];
        fill_d1_f32(&mut input, 0x2132_4354_6576_8798);
        let params = ZfpParams::reversible();
        let op = to_orig_params(params);
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 4096];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d1_f32_rev",
            input.len() * 4,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_1d_f32(&input, op, &mut zbuf)
                } else {
                    zfp_compress_1d_f32(&input, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_1d_f32(&zslice, op, &mut out)
                } else {
                    zfp_decompress_1d_f32(&zslice, params, &mut out)
                }
            },
        );
    }

    // 1D f64 fixed-accuracy 1e-4 (4096)
    {
        let mut input = vec![0.0f64; 4096];
        fill_d1_f64(&mut input, 0x3141_5926_5358_9793);
        let (params, _) = ZfpParams::fixed_accuracy(1e-4);
        let op = to_orig_params(params);
        let blocks = 4096 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f64; 4096];
        let zsize = zfp_compress_1d_f64(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d1_f64_acc",
            input.len() * 8,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_1d_f64(&input, op, &mut zbuf)
                } else {
                    zfp_compress_1d_f64(&input, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_1d_f64(&zslice, op, &mut out)
                } else {
                    zfp_decompress_1d_f64(&zslice, params, &mut out)
                }
            },
        );
    }

    // 1D f32 fixed-rate 8 b/v (65536)
    {
        let mut input = vec![0.0f32; 65536];
        fill_d1_f32(&mut input, 0xdead_beef_cafe_babe);
        let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
        let op = to_orig_params(params);
        let blocks = 65536 / 4;
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; 65536];
        let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d1_f32_rate8_65k",
            input.len() * 4,
            blocks,
            ITERS_65K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_1d_f32(&input, op, &mut zbuf)
                } else {
                    zfp_compress_1d_f32(&input, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_1d_f32(&zslice, op, &mut out)
                } else {
                    zfp_decompress_1d_f32(&zslice, params, &mut out)
                }
            },
        );
    }

    // 2D f32 fixed-precision 16 (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f32; nx * ny];
        fill_d2_f32(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let params = ZfpParams::fixed_precision(16);
        let op = to_orig_params(params);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; nx * ny];
        let zsize = zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d2_f32_prec16",
            input.len() * 4,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_2d_f32(&input, nx, ny, op, &mut zbuf)
                } else {
                    zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_2d_f32(&zslice, nx, ny, op, &mut out)
                } else {
                    zfp_decompress_2d_f32(&zslice, nx, ny, params, &mut out)
                }
            },
        );
    }

    // 2D f64 fixed-accuracy 1e-4 (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f64; nx * ny];
        fill_d2_f64(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let (params, _) = ZfpParams::fixed_accuracy(1e-4);
        let op = to_orig_params(params);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f64; nx * ny];
        let zsize = zfp_compress_2d_f64(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d2_f64_acc",
            input.len() * 8,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_2d_f64(&input, nx, ny, op, &mut zbuf)
                } else {
                    zfp_compress_2d_f64(&input, nx, ny, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_2d_f64(&zslice, nx, ny, op, &mut out)
                } else {
                    zfp_decompress_2d_f64(&zslice, nx, ny, params, &mut out)
                }
            },
        );
    }

    // 2D f32 reversible (64x64)
    {
        let (nx, ny) = (64, 64);
        let mut input = vec![0.0f32; nx * ny];
        fill_d2_f32(&mut input, nx, ny, 0x2718_2818_2845_9045);
        let params = ZfpParams::reversible();
        let op = to_orig_params(params);
        let blocks = (nx / 4) * (ny / 4);
        let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, blocks);
        let mut zbuf = vec![0u8; max_b];
        let mut out = vec![0.0f32; nx * ny];
        let zsize = zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf);
        let zslice = zbuf[..zsize].to_vec();
        bench_one_case(
            "d2_f32_rev",
            input.len() * 4,
            blocks,
            ITERS_4K,
            || {
                if use_orig {
                    orig_dsp::zfp_compress_2d_f32(&input, nx, ny, op, &mut zbuf)
                } else {
                    zfp_compress_2d_f32(&input, nx, ny, params, &mut zbuf)
                }
            },
            || {
                if use_orig {
                    orig_dsp::zfp_decompress_2d_f32(&zslice, nx, ny, op, &mut out)
                } else {
                    zfp_decompress_2d_f32(&zslice, nx, ny, params, &mut out)
                }
            },
        );
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    if args.len() < 2 {
        eprintln!("usage: zfp_bench_runner dump <orig|current> <oracle_dir> <out_dir>");
        eprintln!("       zfp_bench_runner bench <orig|current>");
        std::process::exit(2);
    }
    match args[1].as_str() {
        "dump" => {
            let use_orig = args[2] == "orig";
            dump_oracle(use_orig, Path::new(&args[3]), Path::new(&args[4]));
        }
        "bench" => {
            let use_orig = args[2] == "orig";
            run_bench_round(use_orig);
        }
        other => {
            eprintln!("unknown subcommand: {other}");
            std::process::exit(2);
        }
    }
}
