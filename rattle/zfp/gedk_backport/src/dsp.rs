//! Pure-Rust port of the `llnl/zfp` v1.0.1 1D and 2D floating-point codec core.
//!
//! Matches upstream `zfp 1.0.1` (`b37e01885fb06fb097e6180d4916ec7dc1ac22ea`) with
//! `stream_word_bits = 64`, `ZFP_ROUND_NEVER`, `ZFP_WITH_DAZ = false`,
//! `ZFP_HEADER_NONE`, and little-endian byte order.

/// Minimum number of bits per block (default).
pub const ZFP_MIN_BITS: u32 = 1;
/// Maximum number of bits per block (default).
pub const ZFP_MAX_BITS: u32 = 16658;
/// Maximum bit-plane precision supported.
pub const ZFP_MAX_PREC: u32 = 64;
/// Minimum floating-point base-2 exponent.
pub const ZFP_MIN_EXP: i32 = -1074;
/// Stream word width in bits.
pub const STREAM_WORD_BITS: u32 = 64;
/// Stream word width in bytes.
pub const STREAM_WORD_BYTES: usize = 8;

/// `f32` trait constants (`src/traitsf.h`).
pub const EBITS_F32: u32 = 8;
pub const PBITS_F32: u32 = 5;
pub const EBIAS_F32: i32 = (1 << (EBITS_F32 - 1)) - 1; // 127
pub const NBMASK_U32: u32 = 0xaaaa_aaaa;
pub const TCMASK_U32: u32 = 0x7fff_ffff;

/// `f64` trait constants (`src/traitsd.h`).
pub const EBITS_F64: u32 = 11;
pub const PBITS_F64: u32 = 6;
pub const EBIAS_F64: i32 = (1 << (EBITS_F64 - 1)) - 1; // 1023
pub const NBMASK_U64: u64 = 0xaaaa_aaaa_aaaa_aaaa;
pub const TCMASK_U64: u64 = 0x7fff_ffff_ffff_ffff;

/// 1D coefficient permutation ordered by polynomial degree (`src/template/codec1.c`).
pub const PERM_1: [usize; 4] = [0, 1, 2, 3];

/// 2D coefficient permutation ordered by `i + j`, then `i^2 + j^2` (`src/template/codec2.c`).
pub const PERM_2: [usize; 16] = [
    0,  // (0, 0) : 0
    1,  // (1, 0) : 1
    4,  // (0, 1) : 1
    5,  // (1, 1) : 2
    2,  // (2, 0) : 2
    8,  // (0, 2) : 2
    6,  // (2, 1) : 3
    9,  // (1, 2) : 3
    3,  // (3, 0) : 3
    12, // (0, 3) : 3
    10, // (2, 2) : 4
    7,  // (3, 1) : 4
    13, // (1, 3) : 4
    11, // (3, 2) : 5
    14, // (2, 3) : 5
    15, // (3, 3) : 6
];

/// Scalar type for parameter sizing.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ZfpType {
    Float,
    Double,
}

/// ZFP compression parameters mirroring `zfp_stream` (`minbits`, `maxbits`, `maxprec`, `minexp`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZfpParams {
    pub minbits: u32,
    pub maxbits: u32,
    pub maxprec: u32,
    pub minexp: i32,
}

impl ZfpParams {
    /// Mirror `zfp_stream_set_reversible`.
    pub const fn reversible() -> Self {
        Self {
            minbits: ZFP_MIN_BITS,
            maxbits: ZFP_MAX_BITS,
            maxprec: ZFP_MAX_PREC,
            minexp: ZFP_MIN_EXP - 1,
        }
    }

    /// Mirror `zfp_stream_set_precision`.
    pub const fn fixed_precision(precision: u32) -> Self {
        let maxprec = if precision == 0 {
            ZFP_MAX_PREC
        } else if precision < ZFP_MAX_PREC {
            precision
        } else {
            ZFP_MAX_PREC
        };
        Self {
            minbits: ZFP_MIN_BITS,
            maxbits: ZFP_MAX_BITS,
            maxprec,
            minexp: ZFP_MIN_EXP,
        }
    }

    /// Mirror `zfp_stream_set_rate`. Returns `(params, actual_rate)`.
    pub fn fixed_rate(rate: f64, scalar_type: ZfpType, dims: u32, align: bool) -> (Self, f64) {
        let n = 1u32 << (2 * dims);
        let mut bits = (n as f64 * rate + 0.5).floor() as u32;
        let min_hdr = match scalar_type {
            ZfpType::Float => 1 + EBITS_F32,
            ZfpType::Double => 1 + EBITS_F64,
        };
        if bits < min_hdr {
            bits = min_hdr;
        }
        if align {
            bits = round_up_u32(bits, STREAM_WORD_BITS);
        }
        let params = Self {
            minbits: bits,
            maxbits: bits,
            maxprec: ZFP_MAX_PREC,
            minexp: ZFP_MIN_EXP,
        };
        (params, bits as f64 / n as f64)
    }

    /// Mirror `zfp_stream_set_accuracy`. Returns `(params, actual_accuracy)`.
    pub fn fixed_accuracy(tolerance: f64) -> (Self, f64) {
        let mut emin = ZFP_MIN_EXP;
        if tolerance > 0.0 {
            let (_, e) = frexp_f64(tolerance);
            emin = e - 1;
        }
        let params = Self {
            minbits: ZFP_MIN_BITS,
            maxbits: ZFP_MAX_BITS,
            maxprec: ZFP_MAX_PREC,
            minexp: emin,
        };
        let actual = if tolerance > 0.0 {
            ldexp_pow2_f64(emin)
        } else {
            0.0
        };
        (params, actual)
    }

    /// Expert mode constructor.
    pub const fn expert(minbits: u32, maxbits: u32, maxprec: u32, minexp: i32) -> Self {
        Self {
            minbits,
            maxbits,
            maxprec,
            minexp,
        }
    }

    #[inline]
    pub const fn is_reversible(self) -> bool {
        self.minexp < ZFP_MIN_EXP
    }
}

#[inline]
const fn round_up_u32(size: u32, unit: u32) -> u32 {
    let s = size + unit - 1;
    s - (s % unit)
}

#[inline]
const fn round_up_usize(size: usize, unit: usize) -> usize {
    let s = size + unit - 1;
    s - (s % unit)
}

#[inline]
fn with_maxbits(maxbits: u32, maxprec: u32, size: u32) -> bool {
    (maxprec + 1) * size - 1 > maxbits
}

#[inline]
fn precision(maxexp: i32, maxprec: u32, minexp: i32, dims: u32) -> u32 {
    let p = (maxexp - minexp + 2 * dims as i32 + 2).max(0) as u32;
    maxprec.min(p)
}

/// Exact IEEE-754 `frexp` exponent for positive finite `f32` (matches C `frexpf`).
#[inline]
fn frexp_exp_f32(x: f32) -> i32 {
    let bits = x.to_bits();
    let biased = ((bits >> 23) & 0xff) as i32;
    if biased > 0 {
        biased - 126
    } else {
        // Subnormal: mantissa != 0 for x > 0.
        let mant = bits & 0x007f_ffff;
        let lz = mant.leading_zeros() as i32; // in [9, 31]
        // Leading 1 bit is at position 31 - lz; 2^(pos - 149) = 0.5 * 2^(pos - 148).
        (31 - lz) - 148
    }
}

/// Exact IEEE-754 `frexp` for positive finite `f64` (matches C `frexp`).
#[inline]
fn frexp_f64(x: f64) -> (f64, i32) {
    let bits = x.to_bits();
    let sign = bits & 0x8000_0000_0000_0000;
    let biased = ((bits >> 52) & 0x7ff) as i32;
    if biased > 0 {
        let exp = biased - 1022;
        let mant = bits & 0x000f_ffff_ffff_ffff;
        let frac = f64::from_bits(sign | (1022u64 << 52) | mant);
        (frac, exp)
    } else {
        let mant = bits & 0x000f_ffff_ffff_ffff;
        if mant == 0 {
            return (x, 0);
        }
        let lz = mant.leading_zeros() as i32; // in [12, 63]
        let pos = 63 - lz;
        let exp = pos - 1073;
        let norm_mant = (mant << (52 - pos)) & 0x000f_ffff_ffff_ffff;
        let frac = f64::from_bits(sign | (1022u64 << 52) | norm_mant);
        (frac, exp)
    }
}

/// Exact IEEE-754 `ldexpf(1.0, exp)`.
#[inline]
pub fn ldexp_pow2_f32(exp: i32) -> f32 {
    if exp >= -126 && exp <= 127 {
        f32::from_bits(((exp + 127) as u32) << 23)
    } else if exp >= -149 && exp < -126 {
        f32::from_bits(1u32 << (exp + 149))
    } else if exp < -149 {
        0.0
    } else {
        f32::INFINITY
    }
}

/// Exact IEEE-754 `ldexp(1.0, exp)`.
#[inline]
pub fn ldexp_pow2_f64(exp: i32) -> f64 {
    if exp >= -1022 && exp <= 1023 {
        f64::from_bits(((exp + 1023) as u64) << 52)
    } else if exp >= -1074 && exp < -1022 {
        f64::from_bits(1u64 << (exp + 1074))
    } else if exp < -1074 {
        0.0
    } else {
        f64::INFINITY
    }
}

/// Compute maximum compressed byte size matching `zfp_stream_maximum_size`.
pub fn zfp_max_compressed_bytes(
    params: ZfpParams,
    scalar_type: ZfpType,
    dims: u32,
    blocks: usize,
) -> usize {
    if dims == 0 || dims > 4 {
        return 0;
    }
    let values = 1u32 << (2 * dims);
    let mut maxbits = match (scalar_type, params.is_reversible()) {
        (ZfpType::Float, false) => 1 + 8,
        (ZfpType::Float, true) => 1 + 1 + 8 + 5,
        (ZfpType::Double, false) => 1 + 11,
        (ZfpType::Double, true) => 1 + 1 + 11 + 6,
    };
    let prec_bits = match scalar_type {
        ZfpType::Float => 32,
        ZfpType::Double => 64,
    };
    maxbits += values - 1 + values * params.maxprec.min(prec_bits);
    maxbits = maxbits.min(params.maxbits).max(params.minbits);
    let total_bits = 148usize + blocks * maxbits as usize;
    round_up_usize(total_bits, STREAM_WORD_BITS as usize) / 8
}

// ---------------------------------------------------------------------------
// 64-bit LSB-first bitstream (`include/zfp/bitstream.inl`)
// ---------------------------------------------------------------------------

/// LSB-first 64-bit word bitstream writer over a byte slice (zero allocation).
pub struct BitWriter<'a> {
    buf: &'a mut [u8],
    word_idx: usize,
    buffer: u64,
    bits: u32, // 0 <= bits < 64
}

impl<'a> BitWriter<'a> {
    /// Open a writer over `buf` (must be a multiple of 8 bytes and large enough).
    #[inline]
    pub fn new(buf: &'a mut [u8]) -> Self {
        Self {
            buf,
            word_idx: 0,
            buffer: 0,
            bits: 0,
        }
    }

    #[inline]
    fn write_word(&mut self, w: u64) {
        let off = self.word_idx * STREAM_WORD_BYTES;
        self.buf[off..off + STREAM_WORD_BYTES].copy_from_slice(&w.to_le_bytes());
        self.word_idx += 1;
    }

    /// Return bit offset of the next bit to be written.
    #[inline]
    pub fn wtell(&self) -> usize {
        self.word_idx * STREAM_WORD_BITS as usize + self.bits as usize
    }

    /// Return current flushed byte size of the stream.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.word_idx * STREAM_WORD_BYTES
    }

    /// Write a single bit (must be 0 or 1).
    #[inline]
    pub fn write_bit(&mut self, bit: u32) -> u32 {
        self.buffer = self.buffer.wrapping_add((bit as u64) << self.bits);
        self.bits += 1;
        if self.bits == STREAM_WORD_BITS {
            self.write_word(self.buffer);
            self.buffer = 0;
            self.bits = 0;
        }
        bit
    }

    /// Write `0 <= n <= 64` low bits of `value` and return remaining bits.
    #[inline]
    pub fn write_bits(&mut self, mut value: u64, mut n: u32) -> u64 {
        if n == 0 {
            return value;
        }
        self.buffer = self.buffer.wrapping_add(value << self.bits);
        self.bits += n;
        if self.bits >= STREAM_WORD_BITS {
            value >>= 1;
            n -= 1;
            self.bits -= STREAM_WORD_BITS;
            self.write_word(self.buffer);
            self.buffer = value >> (n - self.bits);
        }
        self.buffer &= (1u64 << self.bits) - 1;
        value >> n
    }

    /// Append `n` zero bits to the stream.
    #[inline]
    pub fn pad(&mut self, n: u32) {
        let mut total = self.bits as usize + n as usize;
        while total >= STREAM_WORD_BITS as usize {
            self.write_word(self.buffer);
            self.buffer = 0;
            total -= STREAM_WORD_BITS as usize;
        }
        self.bits = total as u32;
    }

    /// Flush remaining buffered bits and align to next 64-bit word boundary.
    #[inline]
    pub fn flush(&mut self) -> u32 {
        let rem = (STREAM_WORD_BITS - self.bits) % STREAM_WORD_BITS;
        if rem != 0 {
            self.pad(rem);
        }
        rem
    }
}

/// LSB-first 64-bit word bitstream reader over a byte slice (zero allocation).
pub struct BitReader<'a> {
    buf: &'a [u8],
    word_count: usize,
    word_idx: usize,
    buffer: u64,
    bits: u32, // 0 <= bits < 64
}

impl<'a> BitReader<'a> {
    #[inline]
    pub fn new(buf: &'a [u8]) -> Self {
        Self {
            buf,
            word_count: buf.len() / STREAM_WORD_BYTES,
            word_idx: 0,
            buffer: 0,
            bits: 0,
        }
    }

    #[inline]
    fn read_word_at(&self, idx: usize) -> u64 {
        if idx < self.word_count {
            let off = idx * STREAM_WORD_BYTES;
            let bytes: [u8; 8] = self.buf[off..off + STREAM_WORD_BYTES].try_into().unwrap();
            u64::from_le_bytes(bytes)
        } else {
            0
        }
    }

    #[inline]
    fn read_word(&mut self) -> u64 {
        let w = self.read_word_at(self.word_idx);
        self.word_idx += 1;
        w
    }

    /// Return bit offset of the next bit to be read.
    #[inline]
    pub fn rtell(&self) -> usize {
        self.word_idx * STREAM_WORD_BITS as usize - self.bits as usize
    }

    /// Return current byte position aligned to word boundaries.
    #[inline]
    pub fn size_bytes(&self) -> usize {
        self.word_idx * STREAM_WORD_BYTES
    }

    /// Seek to an absolute bit offset.
    #[inline]
    pub fn rseek(&mut self, offset: usize) {
        let n = (offset % STREAM_WORD_BITS as usize) as u32;
        self.word_idx = offset / STREAM_WORD_BITS as usize;
        if n != 0 {
            let w = self.read_word();
            self.buffer = w >> n;
            self.bits = STREAM_WORD_BITS - n;
        } else {
            self.buffer = 0;
            self.bits = 0;
        }
    }

    /// Skip `n` bits forward.
    #[inline]
    pub fn skip(&mut self, n: u32) {
        let target = self.rtell() + n as usize;
        self.rseek(target);
    }

    /// Align reader to the next 64-bit word boundary.
    #[inline]
    pub fn align(&mut self) -> u32 {
        let bits = self.bits;
        if bits != 0 {
            self.skip(bits);
        }
        bits
    }

    /// Read a single bit (0 or 1).
    #[inline]
    pub fn read_bit(&mut self) -> u32 {
        if self.bits == 0 {
            self.buffer = self.read_word();
            self.bits = STREAM_WORD_BITS;
        }
        self.bits -= 1;
        let bit = (self.buffer & 1) as u32;
        self.buffer >>= 1;
        bit
    }

    /// Read `0 <= n <= 64` bits into the low bits of the return value.
    #[inline]
    pub fn read_bits(&mut self, n: u32) -> u64 {
        if n == 0 {
            return 0;
        }
        let mut value = self.buffer;
        if self.bits < n {
            let w = self.read_word();
            self.buffer = w;
            value = value.wrapping_add(w << self.bits);
            self.bits += STREAM_WORD_BITS;
            self.bits -= n;
            if self.bits == 0 {
                self.buffer = 0;
            } else {
                self.buffer >>= STREAM_WORD_BITS - self.bits;
                value &= (2u64 << (n - 1)) - 1;
            }
        } else {
            self.bits -= n;
            self.buffer >>= n;
            value &= (1u64 << n) - 1;
        }
        value
    }
}

// ---------------------------------------------------------------------------
// Lifting transforms & negabinary bijection (`encode.c`, `decode.c`, `rev*`)
// ---------------------------------------------------------------------------

/// Map two's complement `i32` to negabinary `u32`.
#[inline]
pub fn int2uint_i32(x: i32) -> u32 {
    ((x as u32).wrapping_add(NBMASK_U32)) ^ NBMASK_U32
}

/// Map negabinary `u32` to two's complement `i32`.
#[inline]
pub fn uint2int_u32(x: u32) -> i32 {
    (x ^ NBMASK_U32).wrapping_sub(NBMASK_U32) as i32
}

/// Map two's complement `i64` to negabinary `u64`.
#[inline]
pub fn int2uint_i64(x: i64) -> u64 {
    ((x as u64).wrapping_add(NBMASK_U64)) ^ NBMASK_U64
}

/// Map negabinary `u64` to two's complement `i64`.
#[inline]
pub fn uint2int_u64(x: u64) -> i64 {
    (x ^ NBMASK_U64).wrapping_sub(NBMASK_U64) as i64
}

/// Forward lossy lifting transform of 4-element `i32` vector with stride `s`.
#[inline]
pub fn fwd_lift_i32(p: &mut [i32], base: usize, s: usize) {
    let mut x = p[base];
    let mut y = p[base + s];
    let mut z = p[base + 2 * s];
    let mut w = p[base + 3 * s];

    x = x.wrapping_add(w);
    x >>= 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y);
    z >>= 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z);
    x >>= 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y);
    w >>= 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);

    p[base] = x;
    p[base + s] = y;
    p[base + 2 * s] = z;
    p[base + 3 * s] = w;
}

/// Inverse lossy lifting transform of 4-element `i32` vector with stride `s`.
#[inline]
pub fn inv_lift_i32(p: &mut [i32], base: usize, s: usize) {
    let mut x = p[base] as u32;
    let mut y = p[base + s] as u32;
    let mut z = p[base + 2 * s] as u32;
    let mut w = p[base + 3 * s] as u32;

    y = y.wrapping_add(((w as i32) >> 1) as u32);
    w = w.wrapping_sub(((y as i32) >> 1) as u32);
    y = y.wrapping_add(w);
    w <<= 1;
    w = w.wrapping_sub(y);
    z = z.wrapping_add(x);
    x <<= 1;
    x = x.wrapping_sub(z);
    y = y.wrapping_add(z);
    z <<= 1;
    z = z.wrapping_sub(y);
    w = w.wrapping_add(x);
    x <<= 1;
    x = x.wrapping_sub(w);

    p[base] = x as i32;
    p[base + s] = y as i32;
    p[base + 2 * s] = z as i32;
    p[base + 3 * s] = w as i32;
}

/// Forward lossy lifting transform of 4-element `i64` vector with stride `s`.
#[inline]
pub fn fwd_lift_i64(p: &mut [i64], base: usize, s: usize) {
    let mut x = p[base];
    let mut y = p[base + s];
    let mut z = p[base + 2 * s];
    let mut w = p[base + 3 * s];

    x = x.wrapping_add(w);
    x >>= 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y);
    z >>= 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z);
    x >>= 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y);
    w >>= 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);

    p[base] = x;
    p[base + s] = y;
    p[base + 2 * s] = z;
    p[base + 3 * s] = w;
}

/// Inverse lossy lifting transform of 4-element `i64` vector with stride `s`.
#[inline]
pub fn inv_lift_i64(p: &mut [i64], base: usize, s: usize) {
    let mut x = p[base] as u64;
    let mut y = p[base + s] as u64;
    let mut z = p[base + 2 * s] as u64;
    let mut w = p[base + 3 * s] as u64;

    y = y.wrapping_add(((w as i64) >> 1) as u64);
    w = w.wrapping_sub(((y as i64) >> 1) as u64);
    y = y.wrapping_add(w);
    w <<= 1;
    w = w.wrapping_sub(y);
    z = z.wrapping_add(x);
    x <<= 1;
    x = x.wrapping_sub(z);
    y = y.wrapping_add(z);
    z <<= 1;
    z = z.wrapping_sub(y);
    w = w.wrapping_add(x);
    x <<= 1;
    x = x.wrapping_sub(w);

    p[base] = x as i64;
    p[base + s] = y as i64;
    p[base + 2 * s] = z as i64;
    p[base + 3 * s] = w as i64;
}

/// Reversible forward Lorenzo lifting transform of 4-element `i32` vector.
#[inline]
pub fn rev_fwd_lift_i32(p: &mut [i32], base: usize, s: usize) {
    let x = p[base] as u32;
    let mut y = p[base + s] as u32;
    let mut z = p[base + 2 * s] as u32;
    let mut w = p[base + 3 * s] as u32;

    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    y = y.wrapping_sub(x);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    w = w.wrapping_sub(z);

    p[base] = x as i32;
    p[base + s] = y as i32;
    p[base + 2 * s] = z as i32;
    p[base + 3 * s] = w as i32;
}

/// Reversible inverse Lorenzo lifting transform (P4 Pascal matrix) of 4-element `i32` vector.
#[inline]
pub fn rev_inv_lift_i32(p: &mut [i32], base: usize, s: usize) {
    let x = p[base] as u32;
    let mut y = p[base + s] as u32;
    let mut z = p[base + 2 * s] as u32;
    let mut w = p[base + 3 * s] as u32;

    w = w.wrapping_add(z);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    y = y.wrapping_add(x);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);

    p[base] = x as i32;
    p[base + s] = y as i32;
    p[base + 2 * s] = z as i32;
    p[base + 3 * s] = w as i32;
}

/// Reversible forward Lorenzo lifting transform of 4-element `i64` vector.
#[inline]
pub fn rev_fwd_lift_i64(p: &mut [i64], base: usize, s: usize) {
    let x = p[base] as u64;
    let mut y = p[base + s] as u64;
    let mut z = p[base + 2 * s] as u64;
    let mut w = p[base + 3 * s] as u64;

    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    y = y.wrapping_sub(x);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    w = w.wrapping_sub(z);

    p[base] = x as i64;
    p[base + s] = y as i64;
    p[base + 2 * s] = z as i64;
    p[base + 3 * s] = w as i64;
}

/// Reversible inverse Lorenzo lifting transform (P4 Pascal matrix) of 4-element `i64` vector.
#[inline]
pub fn rev_inv_lift_i64(p: &mut [i64], base: usize, s: usize) {
    let x = p[base] as u64;
    let mut y = p[base + s] as u64;
    let mut z = p[base + 2 * s] as u64;
    let mut w = p[base + 3 * s] as u64;

    w = w.wrapping_add(z);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    y = y.wrapping_add(x);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);

    p[base] = x as i64;
    p[base + s] = y as i64;
    p[base + 2 * s] = z as i64;
    p[base + 3 * s] = w as i64;
}

#[inline]
pub fn fwd_xform_1d_i32(p: &mut [i32; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::fwd_xform_1d_i32(p);
        return;
    }
    fwd_lift_i32(p, 0, 1);
}

#[inline]
pub fn inv_xform_1d_i32(p: &mut [i32; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::inv_xform_1d_i32(p);
        return;
    }
    inv_lift_i32(p, 0, 1);
}

#[inline]
pub fn fwd_xform_2d_i32(p: &mut [i32; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::fwd_xform_2d_i32(p);
        return;
    }
    for y in 0..4 {
        fwd_lift_i32(p, 4 * y, 1);
    }
    for x in 0..4 {
        fwd_lift_i32(p, x, 4);
    }
}

#[inline]
pub fn inv_xform_2d_i32(p: &mut [i32; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::inv_xform_2d_i32(p);
        return;
    }
    for x in 0..4 {
        inv_lift_i32(p, x, 4);
    }
    for y in 0..4 {
        inv_lift_i32(p, 4 * y, 1);
    }
}

#[inline]
pub fn fwd_xform_1d_i64(p: &mut [i64; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::fwd_xform_1d_i64(p);
        return;
    }
    fwd_lift_i64(p, 0, 1);
}

#[inline]
pub fn inv_xform_1d_i64(p: &mut [i64; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::inv_xform_1d_i64(p);
        return;
    }
    inv_lift_i64(p, 0, 1);
}

#[inline]
pub fn fwd_xform_2d_i64(p: &mut [i64; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::fwd_xform_2d_i64(p);
        return;
    }
    for y in 0..4 {
        fwd_lift_i64(p, 4 * y, 1);
    }
    for x in 0..4 {
        fwd_lift_i64(p, x, 4);
    }
}

#[inline]
pub fn inv_xform_2d_i64(p: &mut [i64; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::inv_xform_2d_i64(p);
        return;
    }
    for x in 0..4 {
        inv_lift_i64(p, x, 4);
    }
    for y in 0..4 {
        inv_lift_i64(p, 4 * y, 1);
    }
}

#[inline]
pub fn rev_fwd_xform_1d_i32(p: &mut [i32; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_fwd_xform_1d_i32(p);
        return;
    }
    rev_fwd_lift_i32(p, 0, 1);
}

#[inline]
pub fn rev_inv_xform_1d_i32(p: &mut [i32; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_inv_xform_1d_i32(p);
        return;
    }
    rev_inv_lift_i32(p, 0, 1);
}

#[inline]
pub fn rev_fwd_xform_2d_i32(p: &mut [i32; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_fwd_xform_2d_i32(p);
        return;
    }
    for y in 0..4 {
        rev_fwd_lift_i32(p, 4 * y, 1);
    }
    for x in 0..4 {
        rev_fwd_lift_i32(p, x, 4);
    }
}

#[inline]
pub fn rev_inv_xform_2d_i32(p: &mut [i32; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_inv_xform_2d_i32(p);
        return;
    }
    for x in 0..4 {
        rev_inv_lift_i32(p, x, 4);
    }
    for y in 0..4 {
        rev_inv_lift_i32(p, 4 * y, 1);
    }
}

#[inline]
pub fn rev_fwd_xform_1d_i64(p: &mut [i64; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_fwd_xform_1d_i64(p);
        return;
    }
    rev_fwd_lift_i64(p, 0, 1);
}

#[inline]
pub fn rev_inv_xform_1d_i64(p: &mut [i64; 4]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_inv_xform_1d_i64(p);
        return;
    }
    rev_inv_lift_i64(p, 0, 1);
}

#[inline]
pub fn rev_fwd_xform_2d_i64(p: &mut [i64; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_fwd_xform_2d_i64(p);
        return;
    }
    for y in 0..4 {
        rev_fwd_lift_i64(p, 4 * y, 1);
    }
    for x in 0..4 {
        rev_fwd_lift_i64(p, x, 4);
    }
}

#[inline]
pub fn rev_inv_xform_2d_i64(p: &mut [i64; 16]) {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_lift() {
        crate::rattle::rev_inv_xform_2d_i64(p);
        return;
    }
    for x in 0..4 {
        rev_inv_lift_i64(p, x, 4);
    }
    for y in 0..4 {
        rev_inv_lift_i64(p, 4 * y, 1);
    }
}

// ---------------------------------------------------------------------------
// Reordering & precision (`encode.c`, `decode.c`, `revencode.c`)
// ---------------------------------------------------------------------------

#[inline]
fn fwd_order_i32<const N: usize>(ublock: &mut [u32; N], iblock: &[i32; N], perm: &[usize; N]) {
    for i in 0..N {
        ublock[i] = int2uint_i32(iblock[perm[i]]);
    }
}

#[inline]
fn inv_order_i32<const N: usize>(ublock: &[u32; N], iblock: &mut [i32; N], perm: &[usize; N]) {
    for i in 0..N {
        iblock[perm[i]] = uint2int_u32(ublock[i]);
    }
}

#[inline]
fn fwd_order_i64<const N: usize>(ublock: &mut [u64; N], iblock: &[i64; N], perm: &[usize; N]) {
    for i in 0..N {
        ublock[i] = int2uint_i64(iblock[perm[i]]);
    }
}

#[inline]
fn inv_order_i64<const N: usize>(ublock: &[u64; N], iblock: &mut [i64; N], perm: &[usize; N]) {
    for i in 0..N {
        iblock[perm[i]] = uint2int_u64(ublock[i]);
    }
}

#[inline]
fn rev_precision_u32(block: &[u32]) -> u32 {
    let mut m = 0u32;
    for &v in block {
        m |= v;
    }
    if m == 0 { 0 } else { 32 - m.trailing_zeros() }
}

#[inline]
fn rev_precision_u64(block: &[u64]) -> u32 {
    let mut m = 0u64;
    for &v in block {
        m |= v;
    }
    if m == 0 { 0 } else { 64 - m.trailing_zeros() }
}

// ---------------------------------------------------------------------------
// Embedded bit-plane coder (`encode_few_ints*`, `decode_few_ints*`)
// ---------------------------------------------------------------------------

/// Compress sequence of `size <= 64` `u32` values under a `maxbits` rate budget.
pub fn encode_few_ints_u32(
    bs: &mut BitWriter<'_>,
    maxbits: u32,
    maxprec: u32,
    data: &[u32],
) -> u32 {
    const INTPREC: u32 = 32;
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut k = INTPREC;

    while bits != 0 && k > kmin {
        k -= 1;
        let mut x = 0u64;
        for (i, &val) in data.iter().enumerate() {
            x |= (((val >> k) & 1) as u64) << i;
        }
        let m = n.min(bits);
        bits -= m;
        x = bs.write_bits(x, m);
        while bits != 0 && n < size {
            bits -= 1;
            if bs.write_bit(u32::from(x != 0)) != 0 {
                while bits != 0 && n < size - 1 {
                    bits -= 1;
                    if bs.write_bit((x & 1) as u32) != 0 {
                        break;
                    }
                    x >>= 1;
                    n += 1;
                }
            } else {
                break;
            }
            x >>= 1;
            n += 1;
        }
    }

    maxbits - bits
}

/// Compress sequence of `size <= 64` `u32` values with no rate constraint.
pub fn encode_few_ints_prec_u32(bs: &mut BitWriter<'_>, maxprec: u32, data: &[u32]) -> u32 {
    const INTPREC: u32 = 32;
    let offset = bs.wtell();
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut n = 0u32;
    let mut k = INTPREC;

    while k > kmin {
        k -= 1;
        let mut x = 0u64;
        for (i, &val) in data.iter().enumerate() {
            x |= (((val >> k) & 1) as u64) << i;
        }
        x = bs.write_bits(x, n);
        while n < size && bs.write_bit(u32::from(x != 0)) != 0 {
            while n < size - 1 && bs.write_bit((x & 1) as u32) == 0 {
                x >>= 1;
                n += 1;
            }
            x >>= 1;
            n += 1;
        }
    }

    (bs.wtell() - offset) as u32
}

/// Decompress sequence of `size <= 64` `u32` values under a `maxbits` rate budget.
pub fn decode_few_ints_u32(
    bs: &mut BitReader<'_>,
    maxbits: u32,
    maxprec: u32,
    data: &mut [u32],
) -> u32 {
    const INTPREC: u32 = 32;
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut k = INTPREC;

    data.fill(0);

    while bits != 0 && k > kmin {
        k -= 1;
        let m = n.min(bits);
        bits -= m;
        let mut x = bs.read_bits(m);
        while bits != 0 && n < size {
            bits -= 1;
            if bs.read_bit() != 0 {
                while bits != 0 && n < size - 1 {
                    bits -= 1;
                    if bs.read_bit() != 0 {
                        break;
                    }
                    n += 1;
                }
                x |= 1u64 << n;
            } else {
                break;
            }
            n += 1;
        }
        let mut i = 0usize;
        while x != 0 {
            data[i] = data[i].wrapping_add(((x & 1) as u32) << k);
            i += 1;
            x >>= 1;
        }
    }

    maxbits - bits
}

/// Decompress sequence of `size <= 64` `u32` values with no rate constraint.
pub fn decode_few_ints_prec_u32(bs: &mut BitReader<'_>, maxprec: u32, data: &mut [u32]) -> u32 {
    const INTPREC: u32 = 32;
    let offset = bs.rtell();
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut n = 0u32;
    let mut k = INTPREC;

    data.fill(0);

    while k > kmin {
        k -= 1;
        let mut x = bs.read_bits(n);
        while n < size && bs.read_bit() != 0 {
            while n < size - 1 && bs.read_bit() == 0 {
                n += 1;
            }
            x |= 1u64 << n;
            n += 1;
        }
        let mut i = 0usize;
        while x != 0 {
            data[i] = data[i].wrapping_add(((x & 1) as u32) << k);
            i += 1;
            x >>= 1;
        }
    }

    (bs.rtell() - offset) as u32
}

/// Compress sequence of `size <= 64` `u64` values under a `maxbits` rate budget.
pub fn encode_few_ints_u64(
    bs: &mut BitWriter<'_>,
    maxbits: u32,
    maxprec: u32,
    data: &[u64],
) -> u32 {
    const INTPREC: u32 = 64;
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut k = INTPREC;

    while bits != 0 && k > kmin {
        k -= 1;
        let mut x = 0u64;
        for (i, &val) in data.iter().enumerate() {
            x |= ((val >> k) & 1) << i;
        }
        let m = n.min(bits);
        bits -= m;
        x = bs.write_bits(x, m);
        while bits != 0 && n < size {
            bits -= 1;
            if bs.write_bit(u32::from(x != 0)) != 0 {
                while bits != 0 && n < size - 1 {
                    bits -= 1;
                    if bs.write_bit((x & 1) as u32) != 0 {
                        break;
                    }
                    x >>= 1;
                    n += 1;
                }
            } else {
                break;
            }
            x >>= 1;
            n += 1;
        }
    }

    maxbits - bits
}

/// Compress sequence of `size <= 64` `u64` values with no rate constraint.
pub fn encode_few_ints_prec_u64(bs: &mut BitWriter<'_>, maxprec: u32, data: &[u64]) -> u32 {
    const INTPREC: u32 = 64;
    let offset = bs.wtell();
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut n = 0u32;
    let mut k = INTPREC;

    while k > kmin {
        k -= 1;
        let mut x = 0u64;
        for (i, &val) in data.iter().enumerate() {
            x |= ((val >> k) & 1) << i;
        }
        x = bs.write_bits(x, n);
        while n < size && bs.write_bit(u32::from(x != 0)) != 0 {
            while n < size - 1 && bs.write_bit((x & 1) as u32) == 0 {
                x >>= 1;
                n += 1;
            }
            x >>= 1;
            n += 1;
        }
    }

    (bs.wtell() - offset) as u32
}

/// Decompress sequence of `size <= 64` `u64` values under a `maxbits` rate budget.
pub fn decode_few_ints_u64(
    bs: &mut BitReader<'_>,
    maxbits: u32,
    maxprec: u32,
    data: &mut [u64],
) -> u32 {
    const INTPREC: u32 = 64;
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut k = INTPREC;

    data.fill(0);

    while bits != 0 && k > kmin {
        k -= 1;
        let m = n.min(bits);
        bits -= m;
        let mut x = bs.read_bits(m);
        while bits != 0 && n < size {
            bits -= 1;
            if bs.read_bit() != 0 {
                while bits != 0 && n < size - 1 {
                    bits -= 1;
                    if bs.read_bit() != 0 {
                        break;
                    }
                    n += 1;
                }
                x |= 1u64 << n;
            } else {
                break;
            }
            n += 1;
        }
        let mut i = 0usize;
        while x != 0 {
            data[i] = data[i].wrapping_add((x & 1) << k);
            i += 1;
            x >>= 1;
        }
    }

    maxbits - bits
}

/// Decompress sequence of `size <= 64` `u64` values with no rate constraint.
pub fn decode_few_ints_prec_u64(bs: &mut BitReader<'_>, maxprec: u32, data: &mut [u64]) -> u32 {
    const INTPREC: u32 = 64;
    let offset = bs.rtell();
    let size = data.len() as u32;
    let kmin = INTPREC.saturating_sub(maxprec);
    let mut n = 0u32;
    let mut k = INTPREC;

    data.fill(0);

    while k > kmin {
        k -= 1;
        let mut x = bs.read_bits(n);
        while n < size && bs.read_bit() != 0 {
            while n < size - 1 && bs.read_bit() == 0 {
                n += 1;
            }
            x |= 1u64 << n;
            n += 1;
        }
        let mut i = 0usize;
        while x != 0 {
            data[i] = data[i].wrapping_add((x & 1) << k);
            i += 1;
            x >>= 1;
        }
    }

    (bs.rtell() - offset) as u32
}

#[inline]
fn encode_ints_u32(bs: &mut BitWriter<'_>, maxbits: u32, maxprec: u32, data: &[u32]) -> u32 {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_bitplane() {
        return crate::rattle::encode_ints_u32(
            bs.buf,
            &mut bs.word_idx,
            &mut bs.buffer,
            &mut bs.bits,
            maxbits,
            maxprec,
            data,
        );
    }
    if with_maxbits(maxbits, maxprec, data.len() as u32) {
        encode_few_ints_u32(bs, maxbits, maxprec, data)
    } else {
        encode_few_ints_prec_u32(bs, maxprec, data)
    }
}

#[inline]
fn decode_ints_u32(bs: &mut BitReader<'_>, maxbits: u32, maxprec: u32, data: &mut [u32]) -> u32 {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_bitplane() {
        return crate::rattle::decode_ints_u32(
            bs.buf,
            &mut bs.word_idx,
            &mut bs.buffer,
            &mut bs.bits,
            maxbits,
            maxprec,
            data,
        );
    }
    if with_maxbits(maxbits, maxprec, data.len() as u32) {
        decode_few_ints_u32(bs, maxbits, maxprec, data)
    } else {
        decode_few_ints_prec_u32(bs, maxprec, data)
    }
}

#[inline]
fn encode_ints_u64(bs: &mut BitWriter<'_>, maxbits: u32, maxprec: u32, data: &[u64]) -> u32 {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_bitplane() {
        return crate::rattle::encode_ints_u64(
            bs.buf,
            &mut bs.word_idx,
            &mut bs.buffer,
            &mut bs.bits,
            maxbits,
            maxprec,
            data,
        );
    }
    if with_maxbits(maxbits, maxprec, data.len() as u32) {
        encode_few_ints_u64(bs, maxbits, maxprec, data)
    } else {
        encode_few_ints_prec_u64(bs, maxprec, data)
    }
}

#[inline]
fn decode_ints_u64(bs: &mut BitReader<'_>, maxbits: u32, maxprec: u32, data: &mut [u64]) -> u32 {
    #[cfg(feature = "rattle")]
    if crate::rattle::Kernel::use_bitplane() {
        return crate::rattle::decode_ints_u64(
            bs.buf,
            &mut bs.word_idx,
            &mut bs.buffer,
            &mut bs.bits,
            maxbits,
            maxprec,
            data,
        );
    }
    if with_maxbits(maxbits, maxprec, data.len() as u32) {
        decode_few_ints_u64(bs, maxbits, maxprec, data)
    } else {
        decode_few_ints_prec_u64(bs, maxprec, data)
    }
}

// ---------------------------------------------------------------------------
// Block floating-point conversion & reinterpretation (`encodef.c`, `rev*f.c`)
// ---------------------------------------------------------------------------

#[inline]
pub fn exponent_f32(x: f32) -> i32 {
    if x > 0.0 {
        frexp_exp_f32(x).max(1 - EBIAS_F32)
    } else {
        -EBIAS_F32
    }
}

#[inline]
pub fn exponent_block_f32(block: &[f32]) -> i32 {
    let mut max = 0.0f32;
    for &v in block {
        let f = v.abs();
        if max < f {
            max = f;
        }
    }
    exponent_f32(max)
}

#[inline]
pub fn exponent_f64(x: f64) -> i32 {
    if x > 0.0 {
        let (_, e) = frexp_f64(x);
        e.max(1 - EBIAS_F64)
    } else {
        -EBIAS_F64
    }
}

#[inline]
pub fn exponent_block_f64(block: &[f64]) -> i32 {
    let mut max = 0.0f64;
    for &v in block {
        let f = v.abs();
        if max < f {
            max = f;
        }
    }
    exponent_f64(max)
}

#[inline]
pub fn fwd_cast_f32<const N: usize>(iblock: &mut [i32; N], fblock: &[f32; N], emax: i32) {
    let s = ldexp_pow2_f32(30 - emax);
    for i in 0..N {
        iblock[i] = (s * fblock[i]) as i32;
    }
}

#[inline]
pub fn inv_cast_f32<const N: usize>(iblock: &[i32; N], fblock: &mut [f32; N], emax: i32) {
    let s = ldexp_pow2_f32(emax - 30);
    for i in 0..N {
        fblock[i] = s * (iblock[i] as f32);
    }
}

#[inline]
fn rev_fwd_cast_f32<const N: usize>(iblock: &mut [i32; N], fblock: &[f32; N], emax: i32) {
    if emax != -EBIAS_F32 {
        fwd_cast_f32(iblock, fblock, emax);
    } else {
        iblock.fill(0);
    }
}

#[inline]
fn rev_inv_cast_f32<const N: usize>(iblock: &[i32; N], fblock: &mut [f32; N], emax: i32) {
    if emax != -EBIAS_F32 {
        inv_cast_f32(iblock, fblock, emax);
    } else {
        fblock.fill(0.0);
    }
}

#[inline]
fn rev_fwd_reversible_f32<const N: usize>(iblock: &[i32; N], fblock: &[f32; N], emax: i32) -> bool {
    let mut gblock = [0.0f32; N];
    rev_inv_cast_f32(iblock, &mut gblock, emax);
    for i in 0..N {
        if fblock[i].to_bits() != gblock[i].to_bits() {
            return false;
        }
    }
    true
}

#[inline]
pub fn rev_fwd_reinterpret_f32<const N: usize>(iblock: &mut [i32; N], fblock: &[f32; N]) {
    for i in 0..N {
        let mut x = fblock[i].to_bits() as i32;
        if x < 0 {
            x = ((x as u32) ^ TCMASK_U32) as i32;
        }
        iblock[i] = x;
    }
}

#[inline]
pub fn rev_inv_reinterpret_f32<const N: usize>(iblock: &mut [i32; N], fblock: &mut [f32; N]) {
    for i in 0..N {
        let mut x = iblock[i];
        if x < 0 {
            x = ((x as u32) ^ TCMASK_U32) as i32;
        }
        fblock[i] = f32::from_bits(x as u32);
    }
}

#[inline]
pub fn fwd_cast_f64<const N: usize>(iblock: &mut [i64; N], fblock: &[f64; N], emax: i32) {
    let s = ldexp_pow2_f64(62 - emax);
    for i in 0..N {
        iblock[i] = (s * fblock[i]) as i64;
    }
}

#[inline]
pub fn inv_cast_f64<const N: usize>(iblock: &[i64; N], fblock: &mut [f64; N], emax: i32) {
    let s = ldexp_pow2_f64(emax - 62);
    for i in 0..N {
        fblock[i] = s * (iblock[i] as f64);
    }
}

#[inline]
fn rev_fwd_cast_f64<const N: usize>(iblock: &mut [i64; N], fblock: &[f64; N], emax: i32) {
    if emax != -EBIAS_F64 {
        fwd_cast_f64(iblock, fblock, emax);
    } else {
        iblock.fill(0);
    }
}

#[inline]
fn rev_inv_cast_f64<const N: usize>(iblock: &[i64; N], fblock: &mut [f64; N], emax: i32) {
    if emax != -EBIAS_F64 {
        inv_cast_f64(iblock, fblock, emax);
    } else {
        fblock.fill(0.0);
    }
}

#[inline]
fn rev_fwd_reversible_f64<const N: usize>(iblock: &[i64; N], fblock: &[f64; N], emax: i32) -> bool {
    let mut gblock = [0.0f64; N];
    rev_inv_cast_f64(iblock, &mut gblock, emax);
    for i in 0..N {
        if fblock[i].to_bits() != gblock[i].to_bits() {
            return false;
        }
    }
    true
}

#[inline]
pub fn rev_fwd_reinterpret_f64<const N: usize>(iblock: &mut [i64; N], fblock: &[f64; N]) {
    for i in 0..N {
        let mut x = fblock[i].to_bits() as i64;
        if x < 0 {
            x = ((x as u64) ^ TCMASK_U64) as i64;
        }
        iblock[i] = x;
    }
}

#[inline]
pub fn rev_inv_reinterpret_f64<const N: usize>(iblock: &mut [i64; N], fblock: &mut [f64; N]) {
    for i in 0..N {
        let mut x = iblock[i];
        if x < 0 {
            x = ((x as u64) ^ TCMASK_U64) as i64;
        }
        fblock[i] = f64::from_bits(x as u64);
    }
}

// ---------------------------------------------------------------------------
// Generic block encode/decode helpers (macro-free typed implementations)
// ---------------------------------------------------------------------------

#[inline]
fn encode_block_f32_lossy<const N: usize>(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    dims: u32,
    perm: &[usize; N],
    fwd_xform: fn(&mut [i32; N]),
    fblock: &[f32; N],
) -> u32 {
    let mut bits = 1u32;
    let emax = exponent_block_f32(fblock);
    let maxprec = precision(emax, params.maxprec, params.minexp, dims);
    let e = if maxprec != 0 {
        (emax + EBIAS_F32) as u32
    } else {
        0
    };
    if e != 0 {
        let mut iblock = [0i32; N];
        let mut ublock = [0u32; N];
        bits += EBITS_F32;
        bs.write_bits((2 * e + 1) as u64, bits);
        fwd_cast_f32(&mut iblock, fblock, emax);
        fwd_xform(&mut iblock);
        fwd_order_i32(&mut ublock, &iblock, perm);
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits - bits;
        let mut ibits = encode_ints_u32(bs, max_rem, maxprec, &ublock);
        if ibits < min_rem {
            bs.pad(min_rem - ibits);
            ibits = min_rem;
        }
        bits += ibits;
    } else {
        bs.write_bit(0);
        if params.minbits > bits {
            bs.pad(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

#[inline]
fn decode_block_f32_lossy<const N: usize>(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    dims: u32,
    perm: &[usize; N],
    inv_xform: fn(&mut [i32; N]),
    fblock: &mut [f32; N],
) -> u32 {
    let mut bits = 1u32;
    if bs.read_bit() != 0 {
        let mut iblock = [0i32; N];
        let mut ublock = [0u32; N];
        bits += EBITS_F32;
        let emax = bs.read_bits(EBITS_F32) as i32 - EBIAS_F32;
        let maxprec = precision(emax, params.maxprec, params.minexp, dims);
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits - bits;
        let mut ibits = decode_ints_u32(bs, max_rem, maxprec, &mut ublock);
        if ibits < min_rem {
            bs.skip(min_rem - ibits);
            ibits = min_rem;
        }
        bits += ibits;
        inv_order_i32(&ublock, &mut iblock, perm);
        inv_xform(&mut iblock);
        inv_cast_f32(&iblock, fblock, emax);
    } else {
        fblock.fill(0.0);
        if params.minbits > bits {
            bs.skip(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

#[inline]
fn encode_block_f32_rev<const N: usize>(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    perm: &[usize; N],
    rev_fwd_xform: fn(&mut [i32; N]),
    fblock: &[f32; N],
) -> u32 {
    let mut bits = 0u32;
    let mut iblock = [0i32; N];
    let emax = exponent_block_f32(fblock);
    rev_fwd_cast_f32(&mut iblock, fblock, emax);
    if rev_fwd_reversible_f32(&iblock, fblock, emax) {
        let e = (emax + EBIAS_F32) as u32;
        if e != 0 {
            bits += 2;
            bs.write_bits(1, 2);
            bits += EBITS_F32;
            bs.write_bits(e as u64, EBITS_F32);
        } else {
            bits += 1;
            bs.write_bit(0);
            return bits;
        }
    } else {
        rev_fwd_reinterpret_f32(&mut iblock, fblock);
        bits += 2;
        bs.write_bits(3, 2);
    }
    let min_rem = params.minbits.saturating_sub(bits);
    let max_rem = params.maxbits - bits;
    let mut ublock = [0u32; N];
    rev_fwd_xform(&mut iblock);
    fwd_order_i32(&mut ublock, &iblock, perm);
    let prec = rev_precision_u32(&ublock).min(params.maxprec).max(1);
    bs.write_bits((prec - 1) as u64, PBITS_F32);
    let mut ibits = PBITS_F32;
    ibits += encode_ints_u32(bs, max_rem - ibits, prec, &ublock);
    if ibits < min_rem {
        bs.pad(min_rem - ibits);
        ibits = min_rem;
    }
    bits + ibits
}

#[inline]
fn decode_block_f32_rev<const N: usize>(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    perm: &[usize; N],
    rev_inv_xform: fn(&mut [i32; N]),
    fblock: &mut [f32; N],
) -> u32 {
    let mut bits = 1u32;
    if bs.read_bit() != 0 {
        let mut iblock = [0i32; N];
        let mut ublock = [0u32; N];
        bits += 1;
        if bs.read_bit() != 0 {
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits - bits;
            let prec = bs.read_bits(PBITS_F32) as u32 + 1;
            let mut ibits = PBITS_F32;
            ibits += decode_ints_u32(bs, max_rem - ibits, prec, &mut ublock);
            if ibits < min_rem {
                bs.skip(min_rem - ibits);
                ibits = min_rem;
            }
            bits += ibits;
            inv_order_i32(&ublock, &mut iblock, perm);
            rev_inv_xform(&mut iblock);
            rev_inv_reinterpret_f32(&mut iblock, fblock);
        } else {
            bits += EBITS_F32;
            let emax = bs.read_bits(EBITS_F32) as i32 - EBIAS_F32;
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits - bits;
            let prec = bs.read_bits(PBITS_F32) as u32 + 1;
            let mut ibits = PBITS_F32;
            ibits += decode_ints_u32(bs, max_rem - ibits, prec, &mut ublock);
            if ibits < min_rem {
                bs.skip(min_rem - ibits);
                ibits = min_rem;
            }
            bits += ibits;
            inv_order_i32(&ublock, &mut iblock, perm);
            rev_inv_xform(&mut iblock);
            rev_inv_cast_f32(&iblock, fblock, emax);
        }
    } else {
        fblock.fill(0.0);
        if params.minbits > bits {
            bs.skip(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

#[inline]
fn encode_block_f64_lossy<const N: usize>(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    dims: u32,
    perm: &[usize; N],
    fwd_xform: fn(&mut [i64; N]),
    fblock: &[f64; N],
) -> u32 {
    let mut bits = 1u32;
    let emax = exponent_block_f64(fblock);
    let maxprec = precision(emax, params.maxprec, params.minexp, dims);
    let e = if maxprec != 0 {
        (emax + EBIAS_F64) as u32
    } else {
        0
    };
    if e != 0 {
        let mut iblock = [0i64; N];
        let mut ublock = [0u64; N];
        bits += EBITS_F64;
        bs.write_bits((2 * e + 1) as u64, bits);
        fwd_cast_f64(&mut iblock, fblock, emax);
        fwd_xform(&mut iblock);
        fwd_order_i64(&mut ublock, &iblock, perm);
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits - bits;
        let mut ibits = encode_ints_u64(bs, max_rem, maxprec, &ublock);
        if ibits < min_rem {
            bs.pad(min_rem - ibits);
            ibits = min_rem;
        }
        bits += ibits;
    } else {
        bs.write_bit(0);
        if params.minbits > bits {
            bs.pad(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

#[inline]
fn decode_block_f64_lossy<const N: usize>(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    dims: u32,
    perm: &[usize; N],
    inv_xform: fn(&mut [i64; N]),
    fblock: &mut [f64; N],
) -> u32 {
    let mut bits = 1u32;
    if bs.read_bit() != 0 {
        let mut iblock = [0i64; N];
        let mut ublock = [0u64; N];
        bits += EBITS_F64;
        let emax = bs.read_bits(EBITS_F64) as i32 - EBIAS_F64;
        let maxprec = precision(emax, params.maxprec, params.minexp, dims);
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits - bits;
        let mut ibits = decode_ints_u64(bs, max_rem, maxprec, &mut ublock);
        if ibits < min_rem {
            bs.skip(min_rem - ibits);
            ibits = min_rem;
        }
        bits += ibits;
        inv_order_i64(&ublock, &mut iblock, perm);
        inv_xform(&mut iblock);
        inv_cast_f64(&iblock, fblock, emax);
    } else {
        fblock.fill(0.0);
        if params.minbits > bits {
            bs.skip(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

#[inline]
fn encode_block_f64_rev<const N: usize>(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    perm: &[usize; N],
    rev_fwd_xform: fn(&mut [i64; N]),
    fblock: &[f64; N],
) -> u32 {
    let mut bits = 0u32;
    let mut iblock = [0i64; N];
    let emax = exponent_block_f64(fblock);
    rev_fwd_cast_f64(&mut iblock, fblock, emax);
    if rev_fwd_reversible_f64(&iblock, fblock, emax) {
        let e = (emax + EBIAS_F64) as u32;
        if e != 0 {
            bits += 2;
            bs.write_bits(1, 2);
            bits += EBITS_F64;
            bs.write_bits(e as u64, EBITS_F64);
        } else {
            bits += 1;
            bs.write_bit(0);
            return bits;
        }
    } else {
        rev_fwd_reinterpret_f64(&mut iblock, fblock);
        bits += 2;
        bs.write_bits(3, 2);
    }
    let min_rem = params.minbits.saturating_sub(bits);
    let max_rem = params.maxbits - bits;
    let mut ublock = [0u64; N];
    rev_fwd_xform(&mut iblock);
    fwd_order_i64(&mut ublock, &iblock, perm);
    let prec = rev_precision_u64(&ublock).min(params.maxprec).max(1);
    bs.write_bits((prec - 1) as u64, PBITS_F64);
    let mut ibits = PBITS_F64;
    ibits += encode_ints_u64(bs, max_rem - ibits, prec, &ublock);
    if ibits < min_rem {
        bs.pad(min_rem - ibits);
        ibits = min_rem;
    }
    bits + ibits
}

#[inline]
fn decode_block_f64_rev<const N: usize>(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    perm: &[usize; N],
    rev_inv_xform: fn(&mut [i64; N]),
    fblock: &mut [f64; N],
) -> u32 {
    let mut bits = 1u32;
    if bs.read_bit() != 0 {
        let mut iblock = [0i64; N];
        let mut ublock = [0u64; N];
        bits += 1;
        if bs.read_bit() != 0 {
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits - bits;
            let prec = bs.read_bits(PBITS_F64) as u32 + 1;
            let mut ibits = PBITS_F64;
            ibits += decode_ints_u64(bs, max_rem - ibits, prec, &mut ublock);
            if ibits < min_rem {
                bs.skip(min_rem - ibits);
                ibits = min_rem;
            }
            bits += ibits;
            inv_order_i64(&ublock, &mut iblock, perm);
            rev_inv_xform(&mut iblock);
            rev_inv_reinterpret_f64(&mut iblock, fblock);
        } else {
            bits += EBITS_F64;
            let emax = bs.read_bits(EBITS_F64) as i32 - EBIAS_F64;
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits - bits;
            let prec = bs.read_bits(PBITS_F64) as u32 + 1;
            let mut ibits = PBITS_F64;
            ibits += decode_ints_u64(bs, max_rem - ibits, prec, &mut ublock);
            if ibits < min_rem {
                bs.skip(min_rem - ibits);
                ibits = min_rem;
            }
            bits += ibits;
            inv_order_i64(&ublock, &mut iblock, perm);
            rev_inv_xform(&mut iblock);
            rev_inv_cast_f64(&iblock, fblock, emax);
        }
    } else {
        fblock.fill(0.0);
        if params.minbits > bits {
            bs.skip(params.minbits - bits);
            bits = params.minbits;
        }
    }
    bits
}

// ---------------------------------------------------------------------------
// Public block-level entry points
// ---------------------------------------------------------------------------

#[inline]
pub fn zfp_encode_block_f32_1d(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    fblock: &[f32; 4],
) -> u32 {
    if params.is_reversible() {
        encode_block_f32_rev(bs, params, &PERM_1, rev_fwd_xform_1d_i32, fblock)
    } else {
        encode_block_f32_lossy(bs, params, 1, &PERM_1, fwd_xform_1d_i32, fblock)
    }
}

#[inline]
pub fn zfp_decode_block_f32_1d(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    fblock: &mut [f32; 4],
) -> u32 {
    if params.is_reversible() {
        decode_block_f32_rev(bs, params, &PERM_1, rev_inv_xform_1d_i32, fblock)
    } else {
        decode_block_f32_lossy(bs, params, 1, &PERM_1, inv_xform_1d_i32, fblock)
    }
}

#[inline]
pub fn zfp_encode_block_f32_2d(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    fblock: &[f32; 16],
) -> u32 {
    if params.is_reversible() {
        encode_block_f32_rev(bs, params, &PERM_2, rev_fwd_xform_2d_i32, fblock)
    } else {
        encode_block_f32_lossy(bs, params, 2, &PERM_2, fwd_xform_2d_i32, fblock)
    }
}

#[inline]
pub fn zfp_decode_block_f32_2d(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    fblock: &mut [f32; 16],
) -> u32 {
    if params.is_reversible() {
        decode_block_f32_rev(bs, params, &PERM_2, rev_inv_xform_2d_i32, fblock)
    } else {
        decode_block_f32_lossy(bs, params, 2, &PERM_2, inv_xform_2d_i32, fblock)
    }
}

#[inline]
pub fn zfp_encode_block_f64_1d(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    fblock: &[f64; 4],
) -> u32 {
    if params.is_reversible() {
        encode_block_f64_rev(bs, params, &PERM_1, rev_fwd_xform_1d_i64, fblock)
    } else {
        encode_block_f64_lossy(bs, params, 1, &PERM_1, fwd_xform_1d_i64, fblock)
    }
}

#[inline]
pub fn zfp_decode_block_f64_1d(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    fblock: &mut [f64; 4],
) -> u32 {
    if params.is_reversible() {
        decode_block_f64_rev(bs, params, &PERM_1, rev_inv_xform_1d_i64, fblock)
    } else {
        decode_block_f64_lossy(bs, params, 1, &PERM_1, inv_xform_1d_i64, fblock)
    }
}

#[inline]
pub fn zfp_encode_block_f64_2d(
    bs: &mut BitWriter<'_>,
    params: ZfpParams,
    fblock: &[f64; 16],
) -> u32 {
    if params.is_reversible() {
        encode_block_f64_rev(bs, params, &PERM_2, rev_fwd_xform_2d_i64, fblock)
    } else {
        encode_block_f64_lossy(bs, params, 2, &PERM_2, fwd_xform_2d_i64, fblock)
    }
}

#[inline]
pub fn zfp_decode_block_f64_2d(
    bs: &mut BitReader<'_>,
    params: ZfpParams,
    fblock: &mut [f64; 16],
) -> u32 {
    if params.is_reversible() {
        decode_block_f64_rev(bs, params, &PERM_2, rev_inv_xform_2d_i64, fblock)
    } else {
        decode_block_f64_lossy(bs, params, 2, &PERM_2, inv_xform_2d_i64, fblock)
    }
}

// ---------------------------------------------------------------------------
// Partial-block padding (`encode.c: pad_block`)
// ---------------------------------------------------------------------------

#[inline]
fn pad_block<T: Copy + Default>(p: &mut [T], base: usize, n: usize, s: usize) {
    match n {
        0 => {
            p[base] = T::default();
            p[base + s] = p[base];
            p[base + 2 * s] = p[base + s];
            p[base + 3 * s] = p[base];
        }
        1 => {
            p[base + s] = p[base];
            p[base + 2 * s] = p[base + s];
            p[base + 3 * s] = p[base];
        }
        2 => {
            p[base + 2 * s] = p[base + s];
            p[base + 3 * s] = p[base];
        }
        3 => {
            p[base + 3 * s] = p[base];
        }
        _ => {}
    }
}

// ---------------------------------------------------------------------------
// Public 1D/2D array compress/decompress entry points
// ---------------------------------------------------------------------------

/// Compress a contiguous 1D `f32` slice into `out` (8-byte-aligned capacity). Returns compressed byte count.
pub fn zfp_compress_1d_f32(input: &[f32], params: ZfpParams, out: &mut [u8]) -> usize {
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_compress_1d_f32(
                input,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::compress_1d_f32(
                input,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::compress_1d_f32_opt(input, params, out);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::compress_1d_f32_opt(input, params, out);
    }
    #[allow(unreachable_code)]
    let mut bs = BitWriter::new(out);
    let nx = input.len();
    let mx = nx & !3;
    let mut x = 0;
    while x < mx {
        let block: [f32; 4] = input[x..x + 4].try_into().unwrap();
        zfp_encode_block_f32_1d(&mut bs, params, &block);
        x += 4;
    }
    if x < nx {
        let mut block = [0.0f32; 4];
        let rem = nx - x;
        block[..rem].copy_from_slice(&input[x..nx]);
        pad_block(&mut block, 0, rem, 1);
        zfp_encode_block_f32_1d(&mut bs, params, &block);
    }
    bs.flush();
    bs.size_bytes()
}

/// Decompress a 1D `f32` slice from `compressed`. Returns consumed byte count.
pub fn zfp_decompress_1d_f32(compressed: &[u8], params: ZfpParams, output: &mut [f32]) -> usize {
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_decompress_1d_f32(
                compressed,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::decompress_1d_f32(
                compressed,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::decompress_1d_f32_opt(compressed, params, output);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::decompress_1d_f32_opt(compressed, params, output);
    }
    #[allow(unreachable_code)]
    let mut bs = BitReader::new(compressed);
    let nx = output.len();
    let mx = nx & !3;
    let mut x = 0;
    let mut block = [0.0f32; 4];
    while x < mx {
        zfp_decode_block_f32_1d(&mut bs, params, &mut block);
        output[x..x + 4].copy_from_slice(&block);
        x += 4;
    }
    if x < nx {
        let rem = nx - x;
        zfp_decode_block_f32_1d(&mut bs, params, &mut block);
        output[x..nx].copy_from_slice(&block[..rem]);
    }
    bs.align();
    bs.size_bytes()
}

/// Compress a row-major contiguous 2D `f32` slice (`nx` columns by `ny` rows). Returns compressed byte count.
pub fn zfp_compress_2d_f32(
    input: &[f32],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    out: &mut [u8],
) -> usize {
    assert!(input.len() >= nx * ny);
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_compress_2d_f32(
                input,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::compress_2d_f32(
                input,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::compress_2d_f32_opt(input, nx, ny, params, out);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::compress_2d_f32_opt(input, nx, ny, params, out);
    }
    #[allow(unreachable_code)]
    let mut bs = BitWriter::new(out);
    let mut block = [0.0f32; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            if bx == 4 && by == 4 {
                for dy in 0..4 {
                    let row = (y + dy) * nx + x;
                    block[4 * dy..4 * dy + 4].copy_from_slice(&input[row..row + 4]);
                }
            } else {
                for dy in 0..by {
                    let row = (y + dy) * nx + x;
                    block[4 * dy..4 * dy + bx].copy_from_slice(&input[row..row + bx]);
                    pad_block(&mut block, 4 * dy, bx, 1);
                }
                for dx in 0..4 {
                    pad_block(&mut block, dx, by, 4);
                }
            }
            zfp_encode_block_f32_2d(&mut bs, params, &block);
            x += 4;
        }
        y += 4;
    }
    bs.flush();
    bs.size_bytes()
}

/// Decompress a row-major contiguous 2D `f32` slice (`nx` columns by `ny` rows). Returns consumed byte count.
pub fn zfp_decompress_2d_f32(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    output: &mut [f32],
) -> usize {
    assert!(output.len() >= nx * ny);
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_decompress_2d_f32(
                compressed,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::decompress_2d_f32(
                compressed,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::decompress_2d_f32_opt(compressed, nx, ny, params, output);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::decompress_2d_f32_opt(compressed, nx, ny, params, output);
    }
    #[allow(unreachable_code)]
    let mut bs = BitReader::new(compressed);
    let mut block = [0.0f32; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            zfp_decode_block_f32_2d(&mut bs, params, &mut block);
            for dy in 0..by {
                let row = (y + dy) * nx + x;
                output[row..row + bx].copy_from_slice(&block[4 * dy..4 * dy + bx]);
            }
            x += 4;
        }
        y += 4;
    }
    bs.align();
    bs.size_bytes()
}

/// Compress a contiguous 1D `f64` slice into `out`. Returns compressed byte count.
pub fn zfp_compress_1d_f64(input: &[f64], params: ZfpParams, out: &mut [u8]) -> usize {
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_compress_1d_f64(
                input,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::compress_1d_f64(
                input,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::compress_1d_f64_opt(input, params, out);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::compress_1d_f64_opt(input, params, out);
    }
    #[allow(unreachable_code)]
    let mut bs = BitWriter::new(out);
    let nx = input.len();
    let mx = nx & !3;
    let mut x = 0;
    while x < mx {
        let block: [f64; 4] = input[x..x + 4].try_into().unwrap();
        zfp_encode_block_f64_1d(&mut bs, params, &block);
        x += 4;
    }
    if x < nx {
        let mut block = [0.0f64; 4];
        let rem = nx - x;
        block[..rem].copy_from_slice(&input[x..nx]);
        pad_block(&mut block, 0, rem, 1);
        zfp_encode_block_f64_1d(&mut bs, params, &block);
    }
    bs.flush();
    bs.size_bytes()
}

/// Decompress a 1D `f64` slice from `compressed`. Returns consumed byte count.
pub fn zfp_decompress_1d_f64(compressed: &[u8], params: ZfpParams, output: &mut [f64]) -> usize {
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_decompress_1d_f64(
                compressed,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::decompress_1d_f64(
                compressed,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::decompress_1d_f64_opt(compressed, params, output);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::decompress_1d_f64_opt(compressed, params, output);
    }
    #[allow(unreachable_code)]
    let mut bs = BitReader::new(compressed);
    let nx = output.len();
    let mx = nx & !3;
    let mut x = 0;
    let mut block = [0.0f64; 4];
    while x < mx {
        zfp_decode_block_f64_1d(&mut bs, params, &mut block);
        output[x..x + 4].copy_from_slice(&block);
        x += 4;
    }
    if x < nx {
        let rem = nx - x;
        zfp_decode_block_f64_1d(&mut bs, params, &mut block);
        output[x..nx].copy_from_slice(&block[..rem]);
    }
    bs.align();
    bs.size_bytes()
}

/// Compress a row-major contiguous 2D `f64` slice (`nx` columns by `ny` rows). Returns compressed byte count.
pub fn zfp_compress_2d_f64(
    input: &[f64],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    out: &mut [u8],
) -> usize {
    assert!(input.len() >= nx * ny);
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_compress_2d_f64(
                input,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::compress_2d_f64(
                input,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                out,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::compress_2d_f64_opt(input, nx, ny, params, out);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::compress_2d_f64_opt(input, nx, ny, params, out);
    }
    #[allow(unreachable_code)]
    let mut bs = BitWriter::new(out);
    let mut block = [0.0f64; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            if bx == 4 && by == 4 {
                for dy in 0..4 {
                    let row = (y + dy) * nx + x;
                    block[4 * dy..4 * dy + 4].copy_from_slice(&input[row..row + 4]);
                }
            } else {
                for dy in 0..by {
                    let row = (y + dy) * nx + x;
                    block[4 * dy..4 * dy + bx].copy_from_slice(&input[row..row + bx]);
                    pad_block(&mut block, 4 * dy, bx, 1);
                }
                for dx in 0..4 {
                    pad_block(&mut block, dx, by, 4);
                }
            }
            zfp_encode_block_f64_2d(&mut bs, params, &block);
            x += 4;
        }
        y += 4;
    }
    bs.flush();
    bs.size_bytes()
}

/// Decompress a row-major contiguous 2D `f64` slice (`nx` columns by `ny` rows). Returns consumed byte count.
pub fn zfp_decompress_2d_f64(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    output: &mut [f64],
) -> usize {
    assert!(output.len() >= nx * ny);
    #[cfg(feature = "rattle")]
    {
        if crate::rattle::Kernel::use_opt() {
            return crate::rattle::opt_decompress_2d_f64(
                compressed,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if crate::rattle::Kernel::use_all() {
            return crate::rattle::decompress_2d_f64(
                compressed,
                nx,
                ny,
                params.minbits,
                params.maxbits,
                params.maxprec,
                params.minexp,
                output,
            );
        }
        if !crate::rattle::Kernel::use_lift() && !crate::rattle::Kernel::use_bitplane() {
            return crate::dsp_opt::decompress_2d_f64_opt(compressed, nx, ny, params, output);
        }
    }
    #[cfg(not(feature = "rattle"))]
    {
        return crate::dsp_opt::decompress_2d_f64_opt(compressed, nx, ny, params, output);
    }
    #[allow(unreachable_code)]
    let mut bs = BitReader::new(compressed);
    let mut block = [0.0f64; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            zfp_decode_block_f64_2d(&mut bs, params, &mut block);
            for dy in 0..by {
                let row = (y + dy) * nx + x;
                output[row..row + bx].copy_from_slice(&block[4 * dy..4 * dy + bx]);
            }
            x += 4;
        }
        y += 4;
    }
    bs.align();
    bs.size_bytes()
}
