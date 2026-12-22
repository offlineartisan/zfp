//! C ABI staticlib wrapper exposing the pure-Rust Bucket-A backport in
//! `zfp_gedk::dsp_opt` (zero Rattle dependency, 100% safe inner kernels).

use std::slice;
use zfp_gedk::dsp::ZfpParams;
use zfp_gedk::dsp_opt;

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_compress_1d_f32(
    input: *const f32,
    input_len: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: *mut u8,
    out_len: usize,
) -> usize {
    let inp = unsafe { slice::from_raw_parts(input, input_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, out_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::compress_1d_f32_opt(inp, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_decompress_1d_f32(
    compressed: *const u8,
    compressed_len: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: *mut f32,
    output_len: usize,
) -> usize {
    let comp = unsafe { slice::from_raw_parts(compressed, compressed_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(output, output_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::decompress_1d_f32_opt(comp, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_compress_2d_f32(
    input: *const f32,
    input_len: usize,
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: *mut u8,
    out_len: usize,
) -> usize {
    let inp = unsafe { slice::from_raw_parts(input, input_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, out_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::compress_2d_f32_opt(inp, nx, ny, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_decompress_2d_f32(
    compressed: *const u8,
    compressed_len: usize,
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: *mut f32,
    output_len: usize,
) -> usize {
    let comp = unsafe { slice::from_raw_parts(compressed, compressed_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(output, output_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::decompress_2d_f32_opt(comp, nx, ny, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_compress_1d_f64(
    input: *const f64,
    input_len: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: *mut u8,
    out_len: usize,
) -> usize {
    let inp = unsafe { slice::from_raw_parts(input, input_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, out_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::compress_1d_f64_opt(inp, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_decompress_1d_f64(
    compressed: *const u8,
    compressed_len: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: *mut f64,
    output_len: usize,
) -> usize {
    let comp = unsafe { slice::from_raw_parts(compressed, compressed_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(output, output_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::decompress_1d_f64_opt(comp, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_compress_2d_f64(
    input: *const f64,
    input_len: usize,
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: *mut u8,
    out_len: usize,
) -> usize {
    let inp = unsafe { slice::from_raw_parts(input, input_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(out, out_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::compress_2d_f64_opt(inp, nx, ny, params, out_s)
}

#[unsafe(no_mangle)]
pub unsafe extern "C" fn zfp_backport_decompress_2d_f64(
    compressed: *const u8,
    compressed_len: usize,
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: *mut f64,
    output_len: usize,
) -> usize {
    let comp = unsafe { slice::from_raw_parts(compressed, compressed_len) };
    let out_s = unsafe { slice::from_raw_parts_mut(output, output_len) };
    let params = ZfpParams { minbits, maxbits, maxprec, minexp };
    dsp_opt::decompress_2d_f64_opt(comp, nx, ny, params, out_s)
}
