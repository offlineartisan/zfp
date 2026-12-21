//! Bit-exact parity tests against all 6 frozen upstream `zfp 1.0.1` oracle vectors
//! plus algebraic transform/bijection and partial-block tests.

use std::fs;
use std::path::PathBuf;
use zfp_gedk::dsp::{
    ZfpParams, ZfpType, int2uint_i32, int2uint_i64, inv_xform_1d_i32, inv_xform_2d_i32,
    rev_fwd_xform_1d_i32, rev_fwd_xform_1d_i64, rev_fwd_xform_2d_i32, rev_fwd_xform_2d_i64,
    rev_inv_xform_1d_i32, rev_inv_xform_1d_i64, rev_inv_xform_2d_i32, rev_inv_xform_2d_i64,
    uint2int_u32, uint2int_u64, zfp_compress_1d_f32, zfp_compress_1d_f64, zfp_compress_2d_f32,
    zfp_compress_2d_f64, zfp_decompress_1d_f32, zfp_decompress_1d_f64, zfp_decompress_2d_f32,
    zfp_decompress_2d_f64, zfp_max_compressed_bytes,
};

fn oracle_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("..")
        .join("oracle")
}

fn read_f32_le(rel: &str) -> Vec<f32> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read oracle f32");
    assert_eq!(bytes.len() % 4, 0);
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_f64_le(rel: &str) -> Vec<f64> {
    let bytes = fs::read(oracle_dir().join(rel)).expect("read oracle f64");
    assert_eq!(bytes.len() % 8, 0);
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn f32_to_ordered_u32(x: f32) -> u32 {
    let u = x.to_bits();
    if u & 0x8000_0000 != 0 {
        0x8000_0000 - (u & 0x7fff_ffff)
    } else {
        u | 0x8000_0000
    }
}

fn f64_to_ordered_u64(x: f64) -> u64 {
    let u = x.to_bits();
    if u & 0x8000_0000_0000_0000 != 0 {
        0x8000_0000_0000_0000 - (u & 0x7fff_ffff_ffff_ffff)
    } else {
        u | 0x8000_0000_0000_0000
    }
}

fn assert_bytes_eq(case: &str, got: &[u8], expected: &[u8]) {
    assert_eq!(
        got.len(),
        expected.len(),
        "{case}: compressed byte length mismatch (got {}, expected {})",
        got.len(),
        expected.len()
    );
    let diffs = got
        .iter()
        .zip(expected.iter())
        .filter(|(a, b)| a != b)
        .count();
    if diffs != 0 {
        let first = got
            .iter()
            .zip(expected.iter())
            .position(|(a, b)| a != b)
            .unwrap();
        panic!(
            "{case}: {diffs} compressed byte diffs; first at offset {first} (got 0x{:02x}, expected 0x{:02x})",
            got[first], expected[first]
        );
    }
}

fn assert_f32_bit_exact(case: &str, label: &str, got: &[f32], expected: &[f32]) {
    assert_eq!(got.len(), expected.len());
    let mut raw_diffs = 0usize;
    let mut max_ulp = 0u64;
    let mut first = None;
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            raw_diffs += 1;
            let oa = f32_to_ordered_u32(a);
            let ob = f32_to_ordered_u32(b);
            let ulp = oa.abs_diff(ob) as u64;
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if first.is_none() {
                first = Some((i, a, b));
            }
        }
    }
    if raw_diffs != 0 {
        let (i, a, b) = first.unwrap();
        panic!(
            "{case} ({label}): {raw_diffs} f32 bit mismatches (max_ulp={max_ulp}); first at {i}: got {a:e} (0x{:08x}), expected {b:e} (0x{:08x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

fn assert_f64_bit_exact(case: &str, label: &str, got: &[f64], expected: &[f64]) {
    assert_eq!(got.len(), expected.len());
    let mut raw_diffs = 0usize;
    let mut max_ulp = 0u64;
    let mut first = None;
    for (i, (&a, &b)) in got.iter().zip(expected.iter()).enumerate() {
        if a.to_bits() != b.to_bits() {
            raw_diffs += 1;
            let oa = f64_to_ordered_u64(a);
            let ob = f64_to_ordered_u64(b);
            let ulp = oa.abs_diff(ob);
            if ulp > max_ulp {
                max_ulp = ulp;
            }
            if first.is_none() {
                first = Some((i, a, b));
            }
        }
    }
    if raw_diffs != 0 {
        let (i, a, b) = first.unwrap();
        panic!(
            "{case} ({label}): {raw_diffs} f64 bit mismatches (max_ulp={max_ulp}); first at {i}: got {a:e} (0x{:016x}), expected {b:e} (0x{:016x})",
            a.to_bits(),
            b.to_bits()
        );
    }
}

#[test]
fn parity_d1_f32_rate8() {
    let input = read_f32_le("inputs/d1_f32_rate8.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d1_f32_rate8.zfp.bin")).unwrap();
    let exp_dec = read_f32_le("golden/d1_f32_rate8.dec.bin");
    let (params, actual_rate) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);
    assert_eq!(params, ZfpParams::expert(32, 32, 64, -1074));
    assert_eq!(actual_rate, 8.0);

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
    assert_bytes_eq("d1_f32_rate8", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f32; input.len()];
    let dsize = zfp_decompress_1d_f32(&exp_z, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f32_bit_exact("d1_f32_rate8", "dec_vs_oracle", &dec, &exp_dec);
}

#[test]
fn parity_d1_f32_rev() {
    let input = read_f32_le("inputs/d1_f32_rev.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d1_f32_rev.zfp.bin")).unwrap();
    let exp_dec = read_f32_le("golden/d1_f32_rev.dec.bin");
    let params = ZfpParams::reversible();
    assert_eq!(params, ZfpParams::expert(1, 16658, 64, -1075));

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
    assert_bytes_eq("d1_f32_rev", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f32; input.len()];
    let dsize = zfp_decompress_1d_f32(&exp_z, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f32_bit_exact("d1_f32_rev", "dec_vs_oracle", &dec, &exp_dec);
    assert_f32_bit_exact("d1_f32_rev", "dec_vs_input", &dec, &input);
}

#[test]
fn parity_d1_f64_acc() {
    let input = read_f64_le("inputs/d1_f64_acc.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d1_f64_acc.zfp.bin")).unwrap();
    let exp_dec = read_f64_le("golden/d1_f64_acc.dec.bin");
    let (params, actual_acc) = ZfpParams::fixed_accuracy(1e-4);
    assert_eq!(params, ZfpParams::expert(1, 16658, 64, -14));
    assert_eq!(actual_acc, 6.103515625e-05);

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Double, 1, input.len() / 4);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_1d_f64(&input, params, &mut zbuf);
    assert_bytes_eq("d1_f64_acc", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f64; input.len()];
    let dsize = zfp_decompress_1d_f64(&exp_z, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f64_bit_exact("d1_f64_acc", "dec_vs_oracle", &dec, &exp_dec);
}

#[test]
fn parity_d2_f32_prec16() {
    let input = read_f32_le("inputs/d2_f32_prec16.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d2_f32_prec16.zfp.bin")).unwrap();
    let exp_dec = read_f32_le("golden/d2_f32_prec16.dec.bin");
    let params = ZfpParams::fixed_precision(16);
    assert_eq!(params, ZfpParams::expert(1, 16658, 16, -1074));

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, (64 / 4) * (64 / 4));
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_2d_f32(&input, 64, 64, params, &mut zbuf);
    assert_bytes_eq("d2_f32_prec16", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f32; input.len()];
    let dsize = zfp_decompress_2d_f32(&exp_z, 64, 64, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f32_bit_exact("d2_f32_prec16", "dec_vs_oracle", &dec, &exp_dec);
}

#[test]
fn parity_d1_f32_edge() {
    let input = read_f32_le("inputs/d1_f32_edge.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d1_f32_edge.zfp.bin")).unwrap();
    let exp_dec = read_f32_le("golden/d1_f32_edge.dec.bin");
    let params = ZfpParams::reversible();

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
    assert_bytes_eq("d1_f32_edge", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f32; input.len()];
    let dsize = zfp_decompress_1d_f32(&exp_z, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f32_bit_exact("d1_f32_edge", "dec_vs_oracle", &dec, &exp_dec);
    assert_f32_bit_exact("d1_f32_edge", "dec_vs_input", &dec, &input);
}

#[test]
fn parity_d1_f32_65k() {
    let input = read_f32_le("inputs/d1_f32_65k.bin");
    let exp_z = fs::read(oracle_dir().join("golden/d1_f32_65k.zfp.bin")).unwrap();
    let exp_dec = read_f32_le("golden/d1_f32_65k.dec.bin");
    let (params, _) = ZfpParams::fixed_rate(8.0, ZfpType::Float, 1, false);

    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 1, input.len() / 4);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_1d_f32(&input, params, &mut zbuf);
    assert_bytes_eq("d1_f32_65k", &zbuf[..zsize], &exp_z);

    let mut dec = vec![0.0f32; input.len()];
    let dsize = zfp_decompress_1d_f32(&exp_z, params, &mut dec);
    assert_eq!(dsize, exp_z.len());
    assert_f32_bit_exact("d1_f32_65k", "dec_vs_oracle", &dec, &exp_dec);
}

#[test]
fn negabinary_bijection_roundtrip() {
    let samples_i32 = [
        0,
        1,
        -1,
        2,
        -2,
        42,
        -42,
        0x3fff_ffff,
        -0x4000_0000,
        i32::MAX,
        i32::MIN,
    ];
    for &x in &samples_i32 {
        assert_eq!(uint2int_u32(int2uint_i32(x)), x);
    }
    let samples_i64 = [
        0,
        1,
        -1,
        2,
        -2,
        123_456_789,
        -123_456_789,
        i64::MAX,
        i64::MIN,
    ];
    for &x in &samples_i64 {
        assert_eq!(uint2int_u64(int2uint_i64(x)), x);
    }
}

#[test]
fn reversible_lift_exact_inverse_1d_2d() {
    let orig_1d_32 = [i32::MIN, i32::MAX, -1234567, 7654321];
    let mut v1_32 = orig_1d_32;
    rev_fwd_xform_1d_i32(&mut v1_32);
    rev_inv_xform_1d_i32(&mut v1_32);
    assert_eq!(v1_32, orig_1d_32);

    let orig_1d_64 = [i64::MIN, i64::MAX, -9876543210123, 1234567890123];
    let mut v1_64 = orig_1d_64;
    rev_fwd_xform_1d_i64(&mut v1_64);
    rev_inv_xform_1d_i64(&mut v1_64);
    assert_eq!(v1_64, orig_1d_64);

    let mut orig_2d_32 = [0i32; 16];
    for (i, slot) in orig_2d_32.iter_mut().enumerate() {
        *slot = (i as i32 * 997_311).wrapping_sub(3_000_000);
    }
    let mut v2_32 = orig_2d_32;
    rev_fwd_xform_2d_i32(&mut v2_32);
    rev_inv_xform_2d_i32(&mut v2_32);
    assert_eq!(v2_32, orig_2d_32);

    let mut orig_2d_64 = [0i64; 16];
    for (i, slot) in orig_2d_64.iter_mut().enumerate() {
        *slot = (i as i64 * -1_234_567_890_123i64).wrapping_add(42_000_000_000);
    }
    let mut v2_64 = orig_2d_64;
    rev_fwd_xform_2d_i64(&mut v2_64);
    rev_inv_xform_2d_i64(&mut v2_64);
    assert_eq!(v2_64, orig_2d_64);
}

#[test]
fn reversible_2d_and_partial_blocks_roundtrip() {
    let params = ZfpParams::reversible();

    // 2D partial f32 (7x5) including -0.0 and subnormal
    let (nx, ny) = (7, 5);
    let mut in2f = vec![0.0f32; nx * ny];
    for i in 0..in2f.len() {
        in2f[i] = ((i as f32) * 0.375) - 2.25;
    }
    in2f[0] = -0.0;
    in2f[nx * ny - 1] = f32::MIN_POSITIVE * 0.25;
    let max_b = zfp_max_compressed_bytes(params, ZfpType::Float, 2, 2 * 2);
    let mut zbuf = vec![0u8; max_b];
    let zsize = zfp_compress_2d_f32(&in2f, nx, ny, params, &mut zbuf);
    let mut out2f = vec![0.0f32; nx * ny];
    let dsize = zfp_decompress_2d_f32(&zbuf[..zsize], nx, ny, params, &mut out2f);
    assert_eq!(dsize, zsize);
    assert_f32_bit_exact("rev_2d_partial_f32", "roundtrip", &out2f, &in2f);

    // 2D partial f64 (5x6) including -0.0 and subnormal
    let (nx64, ny64) = (5, 6);
    let mut in2d = vec![0.0f64; nx64 * ny64];
    for i in 0..in2d.len() {
        in2d[i] = (i as f64).sin() * 1e-5;
    }
    in2d[3] = -0.0;
    in2d[17] = f64::from_bits(1);
    let max_b64 = zfp_max_compressed_bytes(params, ZfpType::Double, 2, 2 * 2);
    let mut zbuf64 = vec![0u8; max_b64];
    let zsize64 = zfp_compress_2d_f64(&in2d, nx64, ny64, params, &mut zbuf64);
    let mut out2d = vec![0.0f64; nx64 * ny64];
    let dsize64 = zfp_decompress_2d_f64(&zbuf64[..zsize64], nx64, ny64, params, &mut out2d);
    assert_eq!(dsize64, zsize64);
    assert_f64_bit_exact("rev_2d_partial_f64", "roundtrip", &out2d, &in2d);
}

#[test]
fn lossy_xform_sanity_no_panic() {
    let mut v1 = [100i32, 200, 300, 400];
    zfp_gedk::dsp::fwd_xform_1d_i32(&mut v1);
    inv_xform_1d_i32(&mut v1);
    for (&got, &exp) in v1.iter().zip([100i32, 200, 300, 400].iter()) {
        assert!((got - exp).abs() <= 4);
    }

    let mut v2 = [0i32; 16];
    for (i, slot) in v2.iter_mut().enumerate() {
        *slot = (i as i32) * 1000;
    }
    let orig = v2;
    zfp_gedk::dsp::fwd_xform_2d_i32(&mut v2);
    inv_xform_2d_i32(&mut v2);
    for (&got, &exp) in v2.iter().zip(orig.iter()) {
        assert!((got - exp).abs() <= 8);
    }
}

#[test]
fn gedk_linkage_anchor() {
    let sz = zfp_gedk::gedk_app_anchor();
    assert_eq!(sz.width.0, 0.0);
    assert_eq!(sz.height.0, 0.0);
}
