//! Opt-in Rattle FFI bindings and runtime selector `ZFP_RATTLE=rust|lift|bitplane|all|opt`.
//!
//! Default Cargo builds (`--no-default-features`) omit this module entirely and have
//! zero Rattle/Bazel/`.so` dependency.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kernel {
    Rust,
    Lift,
    Bitplane,
    All,
    Opt,
}

impl Kernel {
    pub fn active() -> Self {
        static SELECTED: OnceLock<Kernel> = OnceLock::new();
        *SELECTED.get_or_init(|| match std::env::var("ZFP_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("all") => Self::All,
            Ok("rust") => Self::Rust,
            Ok("lift") => Self::Lift,
            Ok("bitplane") => Self::Bitplane,
            Ok("opt") => Self::Opt,
            Ok(other) => {
                panic!("ZFP_RATTLE must be rust, lift, bitplane, all, or opt (got {other:?})")
            }
            Err(e) => panic!("invalid ZFP_RATTLE env var: {e}"),
        })
    }

    #[inline]
    pub fn use_lift() -> bool {
        Self::active() == Self::Lift
    }

    #[inline]
    pub fn use_bitplane() -> bool {
        Self::active() == Self::Bitplane
    }

    #[inline]
    pub fn use_all() -> bool {
        Self::active() == Self::All
    }

    #[inline]
    pub fn use_opt() -> bool {
        Self::active() == Self::Opt
    }
}

unsafe extern "C" {
    fn zfp_rattle_fwd_xform_1d_i32(p: *mut [i32; 4]);
    fn zfp_rattle_inv_xform_1d_i32(p: *mut [i32; 4]);
    fn zfp_rattle_rev_fwd_xform_1d_i32(p: *mut [i32; 4]);
    fn zfp_rattle_rev_inv_xform_1d_i32(p: *mut [i32; 4]);
    fn zfp_rattle_fwd_xform_2d_i32(p: *mut [i32; 16]);
    fn zfp_rattle_inv_xform_2d_i32(p: *mut [i32; 16]);
    fn zfp_rattle_rev_fwd_xform_2d_i32(p: *mut [i32; 16]);
    fn zfp_rattle_rev_inv_xform_2d_i32(p: *mut [i32; 16]);

    fn zfp_rattle_fwd_xform_1d_i64(p: *mut [i64; 4]);
    fn zfp_rattle_inv_xform_1d_i64(p: *mut [i64; 4]);
    fn zfp_rattle_rev_fwd_xform_1d_i64(p: *mut [i64; 4]);
    fn zfp_rattle_rev_inv_xform_1d_i64(p: *mut [i64; 4]);
    fn zfp_rattle_fwd_xform_2d_i64(p: *mut [i64; 16]);
    fn zfp_rattle_inv_xform_2d_i64(p: *mut [i64; 16]);
    fn zfp_rattle_rev_fwd_xform_2d_i64(p: *mut [i64; 16]);
    fn zfp_rattle_rev_inv_xform_2d_i64(p: *mut [i64; 16]);

    fn zfp_rattle_fwd_order_2d_i32(ublock: *mut [u32; 16], iblock: *const [i32; 16]);
    fn zfp_rattle_inv_order_2d_i32(ublock: *const [u32; 16], iblock: *mut [i32; 16]);
    fn zfp_rattle_fwd_order_2d_i64(ublock: *mut [u64; 16], iblock: *const [i64; 16]);
    fn zfp_rattle_inv_order_2d_i64(ublock: *const [u64; 16], iblock: *mut [i64; 16]);

    fn zfp_rattle_encode_ints_u32(
        out: *mut u8,
        out_len: usize,
        word_idx: *mut usize,
        buffer: *mut u64,
        bits: *mut u32,
        maxbits: u32,
        maxprec: u32,
        data: *const u32,
        data_len: usize,
    ) -> u32;
    fn zfp_rattle_decode_ints_u32(
        buf: *const u8,
        buf_len: usize,
        word_idx: *mut usize,
        buffer: *mut u64,
        bits: *mut u32,
        maxbits: u32,
        maxprec: u32,
        data: *mut u32,
        data_len: usize,
    ) -> u32;
    fn zfp_rattle_encode_ints_u64(
        out: *mut u8,
        out_len: usize,
        word_idx: *mut usize,
        buffer: *mut u64,
        bits: *mut u32,
        maxbits: u32,
        maxprec: u32,
        data: *const u64,
        data_len: usize,
    ) -> u32;
    fn zfp_rattle_decode_ints_u64(
        buf: *const u8,
        buf_len: usize,
        word_idx: *mut usize,
        buffer: *mut u64,
        bits: *mut u32,
        maxbits: u32,
        maxprec: u32,
        data: *mut u64,
        data_len: usize,
    ) -> u32;

    fn zfp_rattle_compress_1d_f32(
        input: *const f32,
        input_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        out: *mut u8,
        out_len: usize,
    ) -> usize;
    fn zfp_rattle_decompress_1d_f32(
        compressed: *const u8,
        compressed_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        output: *mut f32,
        output_len: usize,
    ) -> usize;
    fn zfp_rattle_compress_2d_f32(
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
    ) -> usize;
    fn zfp_rattle_decompress_2d_f32(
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
    ) -> usize;

    fn zfp_rattle_compress_1d_f64(
        input: *const f64,
        input_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        out: *mut u8,
        out_len: usize,
    ) -> usize;
    fn zfp_rattle_decompress_1d_f64(
        compressed: *const u8,
        compressed_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        output: *mut f64,
        output_len: usize,
    ) -> usize;
    fn zfp_rattle_compress_2d_f64(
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
    ) -> usize;
    fn zfp_rattle_decompress_2d_f64(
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
    ) -> usize;

    fn zfp_rattle_opt_compress_1d_f32(
        input: *const f32,
        input_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        out: *mut u8,
        out_len: usize,
    ) -> usize;
    fn zfp_rattle_opt_decompress_1d_f32(
        compressed: *const u8,
        compressed_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        output: *mut f32,
        output_len: usize,
    ) -> usize;
    fn zfp_rattle_opt_compress_2d_f32(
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
    ) -> usize;
    fn zfp_rattle_opt_decompress_2d_f32(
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
    ) -> usize;

    fn zfp_rattle_opt_compress_1d_f64(
        input: *const f64,
        input_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        out: *mut u8,
        out_len: usize,
    ) -> usize;
    fn zfp_rattle_opt_decompress_1d_f64(
        compressed: *const u8,
        compressed_len: usize,
        minbits: u32,
        maxbits: u32,
        maxprec: u32,
        minexp: i32,
        output: *mut f64,
        output_len: usize,
    ) -> usize;
    fn zfp_rattle_opt_compress_2d_f64(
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
    ) -> usize;
    fn zfp_rattle_opt_decompress_2d_f64(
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
    ) -> usize;
}

#[inline]
pub fn fwd_xform_1d_i32(p: &mut [i32; 4]) {
    unsafe { zfp_rattle_fwd_xform_1d_i32(p) }
}
#[inline]
pub fn inv_xform_1d_i32(p: &mut [i32; 4]) {
    unsafe { zfp_rattle_inv_xform_1d_i32(p) }
}
#[inline]
pub fn rev_fwd_xform_1d_i32(p: &mut [i32; 4]) {
    unsafe { zfp_rattle_rev_fwd_xform_1d_i32(p) }
}
#[inline]
pub fn rev_inv_xform_1d_i32(p: &mut [i32; 4]) {
    unsafe { zfp_rattle_rev_inv_xform_1d_i32(p) }
}
#[inline]
pub fn fwd_xform_2d_i32(p: &mut [i32; 16]) {
    unsafe { zfp_rattle_fwd_xform_2d_i32(p) }
}
#[inline]
pub fn inv_xform_2d_i32(p: &mut [i32; 16]) {
    unsafe { zfp_rattle_inv_xform_2d_i32(p) }
}
#[inline]
pub fn rev_fwd_xform_2d_i32(p: &mut [i32; 16]) {
    unsafe { zfp_rattle_rev_fwd_xform_2d_i32(p) }
}
#[inline]
pub fn rev_inv_xform_2d_i32(p: &mut [i32; 16]) {
    unsafe { zfp_rattle_rev_inv_xform_2d_i32(p) }
}

#[inline]
pub fn fwd_xform_1d_i64(p: &mut [i64; 4]) {
    unsafe { zfp_rattle_fwd_xform_1d_i64(p) }
}
#[inline]
pub fn inv_xform_1d_i64(p: &mut [i64; 4]) {
    unsafe { zfp_rattle_inv_xform_1d_i64(p) }
}
#[inline]
pub fn rev_fwd_xform_1d_i64(p: &mut [i64; 4]) {
    unsafe { zfp_rattle_rev_fwd_xform_1d_i64(p) }
}
#[inline]
pub fn rev_inv_xform_1d_i64(p: &mut [i64; 4]) {
    unsafe { zfp_rattle_rev_inv_xform_1d_i64(p) }
}
#[inline]
pub fn fwd_xform_2d_i64(p: &mut [i64; 16]) {
    unsafe { zfp_rattle_fwd_xform_2d_i64(p) }
}
#[inline]
pub fn inv_xform_2d_i64(p: &mut [i64; 16]) {
    unsafe { zfp_rattle_inv_xform_2d_i64(p) }
}
#[inline]
pub fn rev_fwd_xform_2d_i64(p: &mut [i64; 16]) {
    unsafe { zfp_rattle_rev_fwd_xform_2d_i64(p) }
}
#[inline]
pub fn rev_inv_xform_2d_i64(p: &mut [i64; 16]) {
    unsafe { zfp_rattle_rev_inv_xform_2d_i64(p) }
}

#[inline]
pub fn fwd_order_2d_i32(ublock: &mut [u32; 16], iblock: &[i32; 16]) {
    unsafe { zfp_rattle_fwd_order_2d_i32(ublock, iblock) }
}
#[inline]
pub fn inv_order_2d_i32(ublock: &[u32; 16], iblock: &mut [i32; 16]) {
    unsafe { zfp_rattle_inv_order_2d_i32(ublock, iblock) }
}
#[inline]
pub fn fwd_order_2d_i64(ublock: &mut [u64; 16], iblock: &[i64; 16]) {
    unsafe { zfp_rattle_fwd_order_2d_i64(ublock, iblock) }
}
#[inline]
pub fn inv_order_2d_i64(ublock: &[u64; 16], iblock: &mut [i64; 16]) {
    unsafe { zfp_rattle_inv_order_2d_i64(ublock, iblock) }
}

#[inline]
pub fn encode_ints_u32(
    out: &mut [u8],
    word_idx: &mut usize,
    buffer: &mut u64,
    bits: &mut u32,
    maxbits: u32,
    maxprec: u32,
    data: &[u32],
) -> u32 {
    unsafe {
        zfp_rattle_encode_ints_u32(
            out.as_mut_ptr(),
            out.len(),
            word_idx,
            buffer,
            bits,
            maxbits,
            maxprec,
            data.as_ptr(),
            data.len(),
        )
    }
}

#[inline]
pub fn decode_ints_u32(
    buf: &[u8],
    word_idx: &mut usize,
    buffer: &mut u64,
    bits: &mut u32,
    maxbits: u32,
    maxprec: u32,
    data: &mut [u32],
) -> u32 {
    unsafe {
        zfp_rattle_decode_ints_u32(
            buf.as_ptr(),
            buf.len(),
            word_idx,
            buffer,
            bits,
            maxbits,
            maxprec,
            data.as_mut_ptr(),
            data.len(),
        )
    }
}

#[inline]
pub fn encode_ints_u64(
    out: &mut [u8],
    word_idx: &mut usize,
    buffer: &mut u64,
    bits: &mut u32,
    maxbits: u32,
    maxprec: u32,
    data: &[u64],
) -> u32 {
    unsafe {
        zfp_rattle_encode_ints_u64(
            out.as_mut_ptr(),
            out.len(),
            word_idx,
            buffer,
            bits,
            maxbits,
            maxprec,
            data.as_ptr(),
            data.len(),
        )
    }
}

#[inline]
pub fn decode_ints_u64(
    buf: &[u8],
    word_idx: &mut usize,
    buffer: &mut u64,
    bits: &mut u32,
    maxbits: u32,
    maxprec: u32,
    data: &mut [u64],
) -> u32 {
    unsafe {
        zfp_rattle_decode_ints_u64(
            buf.as_ptr(),
            buf.len(),
            word_idx,
            buffer,
            bits,
            maxbits,
            maxprec,
            data.as_mut_ptr(),
            data.len(),
        )
    }
}

#[inline]
pub fn compress_1d_f32(
    input: &[f32],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_compress_1d_f32(
            input.as_ptr(),
            input.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn decompress_1d_f32(
    compressed: &[u8],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f32],
) -> usize {
    unsafe {
        zfp_rattle_decompress_1d_f32(
            compressed.as_ptr(),
            compressed.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn compress_2d_f32(
    input: &[f32],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_compress_2d_f32(
            input.as_ptr(),
            input.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn decompress_2d_f32(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f32],
) -> usize {
    unsafe {
        zfp_rattle_decompress_2d_f32(
            compressed.as_ptr(),
            compressed.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn compress_1d_f64(
    input: &[f64],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_compress_1d_f64(
            input.as_ptr(),
            input.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn decompress_1d_f64(
    compressed: &[u8],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f64],
) -> usize {
    unsafe {
        zfp_rattle_decompress_1d_f64(
            compressed.as_ptr(),
            compressed.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn compress_2d_f64(
    input: &[f64],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_compress_2d_f64(
            input.as_ptr(),
            input.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn decompress_2d_f64(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f64],
) -> usize {
    unsafe {
        zfp_rattle_decompress_2d_f64(
            compressed.as_ptr(),
            compressed.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn opt_compress_1d_f32(
    input: &[f32],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_opt_compress_1d_f32(
            input.as_ptr(),
            input.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn opt_decompress_1d_f32(
    compressed: &[u8],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f32],
) -> usize {
    unsafe {
        zfp_rattle_opt_decompress_1d_f32(
            compressed.as_ptr(),
            compressed.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn opt_compress_2d_f32(
    input: &[f32],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_opt_compress_2d_f32(
            input.as_ptr(),
            input.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn opt_decompress_2d_f32(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f32],
) -> usize {
    unsafe {
        zfp_rattle_opt_decompress_2d_f32(
            compressed.as_ptr(),
            compressed.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn opt_compress_1d_f64(
    input: &[f64],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_opt_compress_1d_f64(
            input.as_ptr(),
            input.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn opt_decompress_1d_f64(
    compressed: &[u8],
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f64],
) -> usize {
    unsafe {
        zfp_rattle_opt_decompress_1d_f64(
            compressed.as_ptr(),
            compressed.len(),
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}

#[inline]
pub fn opt_compress_2d_f64(
    input: &[f64],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    out: &mut [u8],
) -> usize {
    unsafe {
        zfp_rattle_opt_compress_2d_f64(
            input.as_ptr(),
            input.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            out.as_mut_ptr(),
            out.len(),
        )
    }
}

#[inline]
pub fn opt_decompress_2d_f64(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    minbits: u32,
    maxbits: u32,
    maxprec: u32,
    minexp: i32,
    output: &mut [f64],
) -> usize {
    unsafe {
        zfp_rattle_opt_decompress_2d_f64(
            compressed.as_ptr(),
            compressed.len(),
            nx,
            ny,
            minbits,
            maxbits,
            maxprec,
            minexp,
            output.as_mut_ptr(),
            output.len(),
        )
    }
}
