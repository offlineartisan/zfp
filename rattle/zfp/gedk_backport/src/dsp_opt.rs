//! Bucket A pure-Rust backport of all portable optimizations discovered in `zfp_opt`.
//!
//! 100% safe Rust (`std` only, zero `unsafe`, zero Rattle dependency):
//! - Register-resident 64-bit LSB writer (`OptWriter::emit_masked`).
//! - Single-register unaligned-64-bit-peek reader (`peek57`, O(1) `skip`).
//! - LZCNT/TZCNT leading-zero bit-plane skip on encode and decode.
//! - Whole-plane CTZ group-test bit-packer (`pack_plane`) and unpackers
//!   (`unpack_plane_budget`, `unpack_plane_prec`) with saturated post-activation loops.
//! - Fused register-carried 1D/2D block lifting + negabinary + `PERM_2` reordering
//!   and sparse CTZ scatter on 2D decode.
//! - Single-`u64`-per-block fast path for fixed-rate 1D `f32` (`minbits == maxbits <= 56`)
//!   and branch-free interior 4x4 tile loops for 2D arrays.
//! - Bit-level `u32`/`u64` max for exponent extraction and fused reversible cast+verify.

use crate::dsp::{
    EBIAS_F32, EBIAS_F64, EBITS_F32, EBITS_F64, NBMASK_U32, NBMASK_U64, PBITS_F32, PBITS_F64,
    TCMASK_U32, TCMASK_U64, ZFP_MIN_EXP, ZfpParams, ldexp_pow2_f32, ldexp_pow2_f64,
};

#[inline(always)]
fn int2uint_i32(x: i32) -> u32 {
    ((x as u32).wrapping_add(NBMASK_U32)) ^ NBMASK_U32
}

#[inline(always)]
fn uint2int_u32(x: u32) -> i32 {
    (x ^ NBMASK_U32).wrapping_sub(NBMASK_U32) as i32
}

#[inline(always)]
fn int2uint_i64(x: i64) -> u64 {
    ((x as u64).wrapping_add(NBMASK_U64)) ^ NBMASK_U64
}

#[inline(always)]
fn uint2int_u64(x: u64) -> i64 {
    (x ^ NBMASK_U64).wrapping_sub(NBMASK_U64) as i64
}

#[inline(always)]
fn fwd_lift4_i32(mut x: i32, mut y: i32, mut z: i32, mut w: i32) -> (i32, i32, i32, i32) {
    x = x.wrapping_add(w) >> 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y) >> 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z) >> 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y) >> 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    (x, y, z, w)
}

#[inline(always)]
fn inv_lift4_i32(x0: i32, y0: i32, z0: i32, w0: i32) -> (i32, i32, i32, i32) {
    let mut x = x0 as u32;
    let mut y = y0 as u32;
    let mut z = z0 as u32;
    let mut w = w0 as u32;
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
    (x as i32, y as i32, z as i32, w as i32)
}

#[inline(always)]
fn rev_fwd_lift4_i32(x0: i32, y0: i32, z0: i32, w0: i32) -> (i32, i32, i32, i32) {
    let x = x0 as u32;
    let mut y = y0 as u32;
    let mut z = z0 as u32;
    let mut w = w0 as u32;
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    y = y.wrapping_sub(x);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    w = w.wrapping_sub(z);
    (x as i32, y as i32, z as i32, w as i32)
}

#[inline(always)]
fn rev_inv_lift4_i32(x0: i32, y0: i32, z0: i32, w0: i32) -> (i32, i32, i32, i32) {
    let x = x0 as u32;
    let mut y = y0 as u32;
    let mut z = z0 as u32;
    let mut w = w0 as u32;
    w = w.wrapping_add(z);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    y = y.wrapping_add(x);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    (x as i32, y as i32, z as i32, w as i32)
}

#[inline(always)]
fn fwd_lift4_i64(mut x: i64, mut y: i64, mut z: i64, mut w: i64) -> (i64, i64, i64, i64) {
    x = x.wrapping_add(w) >> 1;
    w = w.wrapping_sub(x);
    z = z.wrapping_add(y) >> 1;
    y = y.wrapping_sub(z);
    x = x.wrapping_add(z) >> 1;
    z = z.wrapping_sub(x);
    w = w.wrapping_add(y) >> 1;
    y = y.wrapping_sub(w);
    w = w.wrapping_add(y >> 1);
    y = y.wrapping_sub(w >> 1);
    (x, y, z, w)
}

#[inline(always)]
fn inv_lift4_i64(x0: i64, y0: i64, z0: i64, w0: i64) -> (i64, i64, i64, i64) {
    let mut x = x0 as u64;
    let mut y = y0 as u64;
    let mut z = z0 as u64;
    let mut w = w0 as u64;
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
    (x as i64, y as i64, z as i64, w as i64)
}

#[inline(always)]
fn rev_fwd_lift4_i64(x0: i64, y0: i64, z0: i64, w0: i64) -> (i64, i64, i64, i64) {
    let x = x0 as u64;
    let mut y = y0 as u64;
    let mut z = z0 as u64;
    let mut w = w0 as u64;
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    y = y.wrapping_sub(x);
    w = w.wrapping_sub(z);
    z = z.wrapping_sub(y);
    w = w.wrapping_sub(z);
    (x as i64, y as i64, z as i64, w as i64)
}

#[inline(always)]
fn rev_inv_lift4_i64(x0: i64, y0: i64, z0: i64, w0: i64) -> (i64, i64, i64, i64) {
    let x = x0 as u64;
    let mut y = y0 as u64;
    let mut z = z0 as u64;
    let mut w = w0 as u64;
    w = w.wrapping_add(z);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    y = y.wrapping_add(x);
    z = z.wrapping_add(y);
    w = w.wrapping_add(z);
    (x as i64, y as i64, z as i64, w as i64)
}

// ---------------------------------------------------------------------------
// Register-resident 64-bit LSB writer & unaligned-64-bit-peek reader
// ---------------------------------------------------------------------------

struct OptWriter<'a> {
    out: &'a mut [u8],
    word_idx: usize,
    buf: u64,
    bcnt: u32,
}

impl<'a> OptWriter<'a> {
    #[inline(always)]
    fn new(out: &'a mut [u8]) -> Self {
        Self {
            out,
            word_idx: 0,
            buf: 0,
            bcnt: 0,
        }
    }

    #[inline(always)]
    fn write_word(&mut self, word: u64) {
        let off = self.word_idx * 8;
        if off + 8 <= self.out.len() {
            self.out[off..off + 8].copy_from_slice(&word.to_le_bytes());
            self.word_idx += 1;
        }
    }

    #[inline(always)]
    fn emit_masked(&mut self, val: u64, n: u32) {
        if n == 0 {
            return;
        }
        self.buf |= val << self.bcnt;
        let total = self.bcnt + n;
        if total >= 64 {
            let word = self.buf;
            self.write_word(word);
            let rem = total - 64;
            if rem == 0 {
                self.buf = 0;
                self.bcnt = 0;
            } else {
                self.buf = val >> (64 - self.bcnt);
                self.bcnt = rem;
            }
        } else {
            self.bcnt = total;
        }
    }

    #[inline(always)]
    fn pad(&mut self, n: u32) {
        let mut total = self.bcnt as usize + n as usize;
        while total >= 64 {
            let word = self.buf;
            self.write_word(word);
            self.buf = 0;
            total -= 64;
        }
        self.bcnt = total as u32;
    }

    #[inline(always)]
    fn flush(mut self) -> usize {
        if self.bcnt != 0 {
            let word = self.buf;
            self.write_word(word);
        }
        self.word_idx * 8
    }
}

#[inline(never)]
fn peek_tail(buf: &[u8], byte_pos: usize, bit_off: u32) -> u64 {
    let limit = buf.len() & !7;
    let mut raw = 0u64;
    for k in 0..8usize {
        if byte_pos + k < limit {
            raw |= (buf[byte_pos + k] as u64) << (k * 8);
        }
    }
    raw >> bit_off
}

#[inline(always)]
fn peek57(buf: &[u8], bit_pos: usize) -> u64 {
    let byte_pos = bit_pos >> 3;
    let bit_off = (bit_pos & 7) as u32;
    let limit = buf.len() & !7;
    if byte_pos + 8 <= limit {
        let bytes: [u8; 8] = buf[byte_pos..byte_pos + 8].try_into().unwrap();
        u64::from_le_bytes(bytes) >> bit_off
    } else {
        peek_tail(buf, byte_pos, bit_off)
    }
}

#[inline(always)]
fn align_bytes(bit_pos: usize) -> usize {
    ((bit_pos + 63) / 64) * 8
}

// ---------------------------------------------------------------------------
// Whole-plane CTZ packer & unpackers
// ---------------------------------------------------------------------------

#[inline(always)]
fn pack_plane(x: u64, n: &mut u32, size: u32) -> (u64, u32) {
    let cur_n = *n;
    let mask = (1u64 << cur_n) - 1;
    let mut out_word = x & mask;
    let mut out_len = cur_n;
    let mut rem = x >> cur_n;
    let mut nn = cur_n;

    while nn < size {
        if rem == 0 {
            out_len += 1;
            break;
        }
        out_word |= 1u64 << out_len;
        out_len += 1;
        let rem_slots = size - 1 - nn;
        let tz = rem.trailing_zeros();
        if tz < rem_slots {
            out_len += tz;
            out_word |= 1u64 << out_len;
            out_len += 1;
            rem >>= tz + 1;
            nn += tz + 1;
        } else {
            out_len += rem_slots;
            nn = size;
            break;
        }
    }

    *n = nn;
    (out_word, out_len)
}

#[inline(always)]
fn unpack_plane_budget(mut peek: u64, n: &mut u32, size: u32, bits: &mut u32) -> (u64, u32) {
    let cur_n = *n;
    let mut rem_bits = *bits;
    let m = cur_n.min(rem_bits);
    let mut x = peek & ((1u64 << m) - 1);
    peek >>= m;
    rem_bits -= m;
    let mut consumed = m;
    let mut nn = cur_n;

    while rem_bits != 0 && nn < size {
        rem_bits -= 1;
        consumed += 1;
        let g = peek & 1;
        peek >>= 1;
        if g == 0 {
            break;
        }
        let rem_slots = size - 1 - nn;
        let max_steps = rem_bits.min(rem_slots);
        let tz = peek.trailing_zeros();
        if tz < max_steps {
            peek >>= tz + 1;
            rem_bits -= tz + 1;
            consumed += tz + 1;
            nn += tz;
            x |= 1u64 << nn;
            nn += 1;
        } else {
            if max_steps > 0 {
                peek >>= max_steps;
                rem_bits -= max_steps;
                consumed += max_steps;
                nn += max_steps;
            }
            x |= 1u64 << nn;
            nn += 1;
        }
    }

    *n = nn;
    *bits = rem_bits;
    (x, consumed)
}

#[inline(always)]
fn unpack_plane_prec(mut peek: u64, n: &mut u32, size: u32) -> (u64, u32) {
    let cur_n = *n;
    let mut x = peek & ((1u64 << cur_n) - 1);
    peek >>= cur_n;
    let mut consumed = cur_n;
    let mut nn = cur_n;

    while nn < size {
        consumed += 1;
        let g = peek & 1;
        peek >>= 1;
        if g == 0 {
            break;
        }
        let rem_slots = size - 1 - nn;
        let tz = peek.trailing_zeros();
        if tz < rem_slots {
            peek >>= tz + 1;
            consumed += tz + 1;
            nn += tz;
            x |= 1u64 << nn;
            nn += 1;
        } else {
            if rem_slots > 0 {
                peek >>= rem_slots;
                consumed += rem_slots;
                nn += rem_slots;
            }
            x |= 1u64 << nn;
            nn += 1;
        }
    }

    *n = nn;
    (x, consumed)
}

// ---------------------------------------------------------------------------
// Specialized 1D (N=4) & 2D (N=16) bit-plane coders
// ---------------------------------------------------------------------------

#[inline(always)]
fn extract_plane_4_u32(u0: u32, u1: u32, u2: u32, u3: u32, k: u32) -> u64 {
    (((u0 >> k) & 1) as u64)
        | ((((u1 >> k) & 1) as u64) << 1)
        | ((((u2 >> k) & 1) as u64) << 2)
        | ((((u3 >> k) & 1) as u64) << 3)
}

#[inline(always)]
fn extract_plane_4_u64(u0: u64, u1: u64, u2: u64, u3: u64, k: u32) -> u64 {
    ((u0 >> k) & 1) | (((u1 >> k) & 1) << 1) | (((u2 >> k) & 1) << 2) | (((u3 >> k) & 1) << 3)
}

#[inline(always)]
fn extract_plane_16_u32(u: &[u32; 16], k: u32) -> u64 {
    (((u[0] >> k) & 1) as u64)
        | ((((u[1] >> k) & 1) as u64) << 1)
        | ((((u[2] >> k) & 1) as u64) << 2)
        | ((((u[3] >> k) & 1) as u64) << 3)
        | ((((u[4] >> k) & 1) as u64) << 4)
        | ((((u[5] >> k) & 1) as u64) << 5)
        | ((((u[6] >> k) & 1) as u64) << 6)
        | ((((u[7] >> k) & 1) as u64) << 7)
        | ((((u[8] >> k) & 1) as u64) << 8)
        | ((((u[9] >> k) & 1) as u64) << 9)
        | ((((u[10] >> k) & 1) as u64) << 10)
        | ((((u[11] >> k) & 1) as u64) << 11)
        | ((((u[12] >> k) & 1) as u64) << 12)
        | ((((u[13] >> k) & 1) as u64) << 13)
        | ((((u[14] >> k) & 1) as u64) << 14)
        | ((((u[15] >> k) & 1) as u64) << 15)
}

#[inline(always)]
fn extract_plane_16_u64(u: &[u64; 16], k: u32) -> u64 {
    ((u[0] >> k) & 1)
        | (((u[1] >> k) & 1) << 1)
        | (((u[2] >> k) & 1) << 2)
        | (((u[3] >> k) & 1) << 3)
        | (((u[4] >> k) & 1) << 4)
        | (((u[5] >> k) & 1) << 5)
        | (((u[6] >> k) & 1) << 6)
        | (((u[7] >> k) & 1) << 7)
        | (((u[8] >> k) & 1) << 8)
        | (((u[9] >> k) & 1) << 9)
        | (((u[10] >> k) & 1) << 10)
        | (((u[11] >> k) & 1) << 11)
        | (((u[12] >> k) & 1) << 12)
        | (((u[13] >> k) & 1) << 13)
        | (((u[14] >> k) & 1) << 14)
        | (((u[15] >> k) & 1) << 15)
}

#[inline(always)]
fn with_maxbits(maxbits: u32, maxprec: u32, size: u32) -> bool {
    (maxprec as u64 + 1) * (size as u64) - 1 > maxbits as u64
}

#[inline(always)]
fn encode_4_u32_inline(
    mut blk_word: u64,
    init_len: u32,
    budget: u32,
    maxprec: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u64 {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut rem_bits = budget;
    let mut blk_len = init_len;
    let mut n = 0u32;

    let skip = (u0 | u1 | u2 | u3)
        .leading_zeros()
        .min(k - kmin)
        .min(rem_bits);
    blk_len += skip;
    rem_bits -= skip;
    k -= skip;

    while rem_bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        let (pword, plen) = pack_plane(x, &mut n, 4);
        let take = plen.min(rem_bits);
        let masked = pword & ((1u64 << take) - 1);
        blk_word |= masked << blk_len;
        blk_len += take;
        rem_bits -= take;
    }

    while rem_bits != 0 && k > kmin {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        let take = 4u32.min(rem_bits);
        let masked = x & ((1u64 << take) - 1);
        blk_word |= masked << blk_len;
        blk_len += take;
        rem_bits -= take;
    }

    blk_word
}

#[inline(always)]
fn decode_4_u32_inline(mut raw: u64, budget: u32, maxprec: u32) -> (u32, u32, u32, u32) {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut rem_bits = budget;
    let mut n = 0u32;
    let mut u0 = 0u32;
    let mut u1 = 0u32;
    let mut u2 = 0u32;
    let mut u3 = 0u32;

    let skip = raw.trailing_zeros().min(k - kmin).min(rem_bits);
    if skip > 0 {
        raw >>= skip;
        rem_bits -= skip;
        k -= skip;
    }

    while rem_bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let (x, consumed) = unpack_plane_budget(raw, &mut n, 4, &mut rem_bits);
        raw >>= consumed;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    while rem_bits != 0 && k > kmin {
        k -= 1;
        let take = 4u32.min(rem_bits);
        let x = raw & ((1u64 << take) - 1);
        raw >>= take;
        rem_bits -= take;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    (u0, u1, u2, u3)
}

#[inline(always)]
fn encode_4_u32_budget(
    w: &mut OptWriter<'_>,
    maxbits: u32,
    maxprec: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u32 {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let skip = (u0 | u1 | u2 | u3).leading_zeros().min(k - kmin).min(bits);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        let (pword, plen) = pack_plane(x, &mut n, 4);
        let take = plen.min(bits);
        w.emit_masked(pword & ((1u64 << take) - 1), take);
        bits -= take;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        let take = 4u32.min(bits);
        w.emit_masked(x & ((1u64 << take) - 1), take);
        bits -= take;
    }

    maxbits - bits
}

#[inline(always)]
fn encode_4_u32_prec(
    w: &mut OptWriter<'_>,
    maxprec: u32,
    u0: u32,
    u1: u32,
    u2: u32,
    u3: u32,
) -> u32 {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut n = 0u32;
    let mut emitted = 0u32;

    let skip = (u0 | u1 | u2 | u3).leading_zeros().min(k - kmin);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        emitted += skip;
    }

    while k > kmin && n < 4 {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        let (pword, plen) = pack_plane(x, &mut n, 4);
        w.emit_masked(pword, plen);
        emitted += plen;
    }

    while k > kmin {
        k -= 1;
        let x = extract_plane_4_u32(u0, u1, u2, u3, k);
        w.emit_masked(x, 4);
        emitted += 4;
    }

    emitted
}

#[inline(always)]
fn decode_4_u32_budget(
    buf: &[u8],
    bit_pos: &mut usize,
    maxbits: u32,
    maxprec: u32,
) -> (u32, u32, u32, u32, u32) {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut u0 = 0u32;
    let mut u1 = 0u32;
    let mut u2 = 0u32;
    let mut u3 = 0u32;

    let skip = peek57(buf, *bit_pos)
        .trailing_zeros()
        .min(k - kmin)
        .min(bits);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (x, consumed) = unpack_plane_budget(p, &mut n, 4, &mut bits);
        *bit_pos += consumed as usize;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let take = 4u32.min(bits);
        let x = peek57(buf, *bit_pos) & ((1u64 << take) - 1);
        *bit_pos += take as usize;
        bits -= take;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    (u0, u1, u2, u3, maxbits - bits)
}

#[inline(always)]
fn decode_4_u32_prec(buf: &[u8], bit_pos: &mut usize, maxprec: u32) -> (u32, u32, u32, u32, u32) {
    let start = *bit_pos;
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut n = 0u32;
    let mut u0 = 0u32;
    let mut u1 = 0u32;
    let mut u2 = 0u32;
    let mut u3 = 0u32;

    let skip = peek57(buf, *bit_pos).trailing_zeros().min(k - kmin);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
    }

    while k > kmin && n < 4 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (x, consumed) = unpack_plane_prec(p, &mut n, 4);
        *bit_pos += consumed as usize;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    while k > kmin {
        k -= 1;
        let x = peek57(buf, *bit_pos) & 0xf;
        *bit_pos += 4;
        u0 |= ((x & 1) as u32) << k;
        u1 |= (((x >> 1) & 1) as u32) << k;
        u2 |= (((x >> 2) & 1) as u32) << k;
        u3 |= (((x >> 3) & 1) as u32) << k;
    }

    (u0, u1, u2, u3, (*bit_pos - start) as u32)
}

#[inline(always)]
fn encode_4_u64_budget(
    w: &mut OptWriter<'_>,
    maxbits: u32,
    maxprec: u32,
    u0: u64,
    u1: u64,
    u2: u64,
    u3: u64,
) -> u32 {
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let skip = (u0 | u1 | u2 | u3).leading_zeros().min(k - kmin).min(bits);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let x = extract_plane_4_u64(u0, u1, u2, u3, k);
        let (pword, plen) = pack_plane(x, &mut n, 4);
        let take = plen.min(bits);
        w.emit_masked(pword & ((1u64 << take) - 1), take);
        bits -= take;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let x = extract_plane_4_u64(u0, u1, u2, u3, k);
        let take = 4u32.min(bits);
        w.emit_masked(x & ((1u64 << take) - 1), take);
        bits -= take;
    }

    maxbits - bits
}

#[inline(always)]
fn encode_4_u64_prec(
    w: &mut OptWriter<'_>,
    maxprec: u32,
    u0: u64,
    u1: u64,
    u2: u64,
    u3: u64,
) -> u32 {
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut n = 0u32;
    let mut emitted = 0u32;

    let skip = (u0 | u1 | u2 | u3).leading_zeros().min(k - kmin);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        emitted += skip;
    }

    while k > kmin && n < 4 {
        k -= 1;
        let x = extract_plane_4_u64(u0, u1, u2, u3, k);
        let (pword, plen) = pack_plane(x, &mut n, 4);
        w.emit_masked(pword, plen);
        emitted += plen;
    }

    while k > kmin {
        k -= 1;
        let x = extract_plane_4_u64(u0, u1, u2, u3, k);
        w.emit_masked(x, 4);
        emitted += 4;
    }

    emitted
}

#[inline(always)]
fn decode_4_u64_budget(
    buf: &[u8],
    bit_pos: &mut usize,
    maxbits: u32,
    maxprec: u32,
) -> (u64, u64, u64, u64, u32) {
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut bits = maxbits;
    let mut n = 0u32;
    let mut u0 = 0u64;
    let mut u1 = 0u64;
    let mut u2 = 0u64;
    let mut u3 = 0u64;

    let skip = peek57(buf, *bit_pos)
        .trailing_zeros()
        .min(57)
        .min(k - kmin)
        .min(bits);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 4 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (x, consumed) = unpack_plane_budget(p, &mut n, 4, &mut bits);
        *bit_pos += consumed as usize;
        u0 |= (x & 1) << k;
        u1 |= ((x >> 1) & 1) << k;
        u2 |= ((x >> 2) & 1) << k;
        u3 |= ((x >> 3) & 1) << k;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let take = 4u32.min(bits);
        let x = peek57(buf, *bit_pos) & ((1u64 << take) - 1);
        *bit_pos += take as usize;
        bits -= take;
        u0 |= (x & 1) << k;
        u1 |= ((x >> 1) & 1) << k;
        u2 |= ((x >> 2) & 1) << k;
        u3 |= ((x >> 3) & 1) << k;
    }

    (u0, u1, u2, u3, maxbits - bits)
}

#[inline(always)]
fn decode_4_u64_prec(buf: &[u8], bit_pos: &mut usize, maxprec: u32) -> (u64, u64, u64, u64, u32) {
    let start = *bit_pos;
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut n = 0u32;
    let mut u0 = 0u64;
    let mut u1 = 0u64;
    let mut u2 = 0u64;
    let mut u3 = 0u64;

    let skip = peek57(buf, *bit_pos).trailing_zeros().min(57).min(k - kmin);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
    }

    while k > kmin && n < 4 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (x, consumed) = unpack_plane_prec(p, &mut n, 4);
        *bit_pos += consumed as usize;
        u0 |= (x & 1) << k;
        u1 |= ((x >> 1) & 1) << k;
        u2 |= ((x >> 2) & 1) << k;
        u3 |= ((x >> 3) & 1) << k;
    }

    while k > kmin {
        k -= 1;
        let x = peek57(buf, *bit_pos) & 0xf;
        *bit_pos += 4;
        u0 |= (x & 1) << k;
        u1 |= ((x >> 1) & 1) << k;
        u2 |= ((x >> 2) & 1) << k;
        u3 |= ((x >> 3) & 1) << k;
    }

    (u0, u1, u2, u3, (*bit_pos - start) as u32)
}

#[inline(always)]
fn encode_16_u32_budget(w: &mut OptWriter<'_>, maxbits: u32, maxprec: u32, u: &[u32; 16]) -> u32 {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let or_all = u[0]
        | u[1]
        | u[2]
        | u[3]
        | u[4]
        | u[5]
        | u[6]
        | u[7]
        | u[8]
        | u[9]
        | u[10]
        | u[11]
        | u[12]
        | u[13]
        | u[14]
        | u[15];
    let skip = or_all.leading_zeros().min(k - kmin).min(bits);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 16 {
        k -= 1;
        let x = extract_plane_16_u32(u, k);
        let (pword, plen) = pack_plane(x, &mut n, 16);
        let take = plen.min(bits);
        w.emit_masked(pword & ((1u64 << take) - 1), take);
        bits -= take;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let x = extract_plane_16_u32(u, k);
        let take = 16u32.min(bits);
        w.emit_masked(x & ((1u64 << take) - 1), take);
        bits -= take;
    }

    maxbits - bits
}

#[inline(always)]
fn encode_16_u32_prec(w: &mut OptWriter<'_>, maxprec: u32, u: &[u32; 16]) -> u32 {
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut n = 0u32;
    let mut emitted = 0u32;

    let or_all = u[0]
        | u[1]
        | u[2]
        | u[3]
        | u[4]
        | u[5]
        | u[6]
        | u[7]
        | u[8]
        | u[9]
        | u[10]
        | u[11]
        | u[12]
        | u[13]
        | u[14]
        | u[15];
    let skip = or_all.leading_zeros().min(k - kmin);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        emitted += skip;
    }

    while k > kmin && n < 16 {
        k -= 1;
        let x = extract_plane_16_u32(u, k);
        let (pword, plen) = pack_plane(x, &mut n, 16);
        w.emit_masked(pword, plen);
        emitted += plen;
    }

    while k > kmin {
        k -= 1;
        let x = extract_plane_16_u32(u, k);
        w.emit_masked(x, 16);
        emitted += 16;
    }

    emitted
}

#[inline(always)]
fn decode_16_u32_budget(
    buf: &[u8],
    bit_pos: &mut usize,
    maxbits: u32,
    maxprec: u32,
    u: &mut [u32; 16],
) -> u32 {
    *u = [0u32; 16];
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let skip = peek57(buf, *bit_pos)
        .trailing_zeros()
        .min(k - kmin)
        .min(bits);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 16 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (px, consumed) = unpack_plane_budget(p, &mut n, 16, &mut bits);
        *bit_pos += consumed as usize;
        let mut x = px & 0xffff;
        let bit_k = 1u32 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let take = 16u32.min(bits);
        let mut x = peek57(buf, *bit_pos) & ((1u64 << take) - 1);
        *bit_pos += take as usize;
        bits -= take;
        let bit_k = 1u32 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    maxbits - bits
}

#[inline(always)]
fn decode_16_u32_prec(buf: &[u8], bit_pos: &mut usize, maxprec: u32, u: &mut [u32; 16]) -> u32 {
    let start = *bit_pos;
    *u = [0u32; 16];
    let kmin = 32u32.saturating_sub(maxprec);
    let mut k = 32u32;
    let mut n = 0u32;

    let skip = peek57(buf, *bit_pos).trailing_zeros().min(k - kmin);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
    }

    while k > kmin && n < 16 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (px, consumed) = unpack_plane_prec(p, &mut n, 16);
        *bit_pos += consumed as usize;
        let mut x = px & 0xffff;
        let bit_k = 1u32 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    while k > kmin {
        k -= 1;
        let mut x = peek57(buf, *bit_pos) & 0xffff;
        *bit_pos += 16;
        let bit_k = 1u32 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    (*bit_pos - start) as u32
}

#[inline(always)]
fn encode_16_u64_budget(w: &mut OptWriter<'_>, maxbits: u32, maxprec: u32, u: &[u64; 16]) -> u32 {
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let or_all = u[0]
        | u[1]
        | u[2]
        | u[3]
        | u[4]
        | u[5]
        | u[6]
        | u[7]
        | u[8]
        | u[9]
        | u[10]
        | u[11]
        | u[12]
        | u[13]
        | u[14]
        | u[15];
    let skip = or_all.leading_zeros().min(k - kmin).min(bits);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 16 {
        k -= 1;
        let x = extract_plane_16_u64(u, k);
        let (pword, plen) = pack_plane(x, &mut n, 16);
        let take = plen.min(bits);
        w.emit_masked(pword & ((1u64 << take) - 1), take);
        bits -= take;
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let x = extract_plane_16_u64(u, k);
        let take = 16u32.min(bits);
        w.emit_masked(x & ((1u64 << take) - 1), take);
        bits -= take;
    }

    maxbits - bits
}

#[inline(always)]
fn encode_16_u64_prec(w: &mut OptWriter<'_>, maxprec: u32, u: &[u64; 16]) -> u32 {
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut n = 0u32;
    let mut emitted = 0u32;

    let or_all = u[0]
        | u[1]
        | u[2]
        | u[3]
        | u[4]
        | u[5]
        | u[6]
        | u[7]
        | u[8]
        | u[9]
        | u[10]
        | u[11]
        | u[12]
        | u[13]
        | u[14]
        | u[15];
    let skip = or_all.leading_zeros().min(k - kmin);
    if skip > 0 {
        w.emit_masked(0, skip);
        k -= skip;
        emitted += skip;
    }

    while k > kmin && n < 16 {
        k -= 1;
        let x = extract_plane_16_u64(u, k);
        let (pword, plen) = pack_plane(x, &mut n, 16);
        w.emit_masked(pword, plen);
        emitted += plen;
    }

    while k > kmin {
        k -= 1;
        let x = extract_plane_16_u64(u, k);
        w.emit_masked(x, 16);
        emitted += 16;
    }

    emitted
}

#[inline(always)]
fn decode_16_u64_budget(
    buf: &[u8],
    bit_pos: &mut usize,
    maxbits: u32,
    maxprec: u32,
    u: &mut [u64; 16],
) -> u32 {
    *u = [0u64; 16];
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut bits = maxbits;
    let mut n = 0u32;

    let skip = peek57(buf, *bit_pos)
        .trailing_zeros()
        .min(57)
        .min(k - kmin)
        .min(bits);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
        bits -= skip;
    }

    while bits != 0 && k > kmin && n < 16 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (px, consumed) = unpack_plane_budget(p, &mut n, 16, &mut bits);
        *bit_pos += consumed as usize;
        let mut x = px & 0xffff;
        let bit_k = 1u64 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    while bits != 0 && k > kmin {
        k -= 1;
        let take = 16u32.min(bits);
        let mut x = peek57(buf, *bit_pos) & ((1u64 << take) - 1);
        *bit_pos += take as usize;
        bits -= take;
        let bit_k = 1u64 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    maxbits - bits
}

#[inline(always)]
fn decode_16_u64_prec(buf: &[u8], bit_pos: &mut usize, maxprec: u32, u: &mut [u64; 16]) -> u32 {
    let start = *bit_pos;
    *u = [0u64; 16];
    let kmin = 64u32.saturating_sub(maxprec);
    let mut k = 64u32;
    let mut n = 0u32;

    let skip = peek57(buf, *bit_pos).trailing_zeros().min(57).min(k - kmin);
    if skip > 0 {
        *bit_pos += skip as usize;
        k -= skip;
    }

    while k > kmin && n < 16 {
        k -= 1;
        let p = peek57(buf, *bit_pos);
        let (px, consumed) = unpack_plane_prec(p, &mut n, 16);
        *bit_pos += consumed as usize;
        let mut x = px & 0xffff;
        let bit_k = 1u64 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    while k > kmin {
        k -= 1;
        let mut x = peek57(buf, *bit_pos) & 0xffff;
        *bit_pos += 16;
        let bit_k = 1u64 << k;
        while x != 0 {
            let idx = (x.trailing_zeros() as usize) & 15;
            u[idx] |= bit_k;
            x &= x - 1;
        }
    }

    (*bit_pos - start) as u32
}

// ---------------------------------------------------------------------------
// Exponent extraction, fused 2D lifting + ordering, block & array entrypoints
// ---------------------------------------------------------------------------

#[inline(always)]
fn precision(maxexp: i32, maxprec: u32, minexp: i32, dims: u32) -> u32 {
    let p = (maxexp - minexp + 2 * dims as i32 + 2).max(0) as u32;
    maxprec.min(p)
}

#[inline(always)]
fn frexp_exp_f32_bits(abs_bits: u32) -> i32 {
    let biased = ((abs_bits >> 23) & 0xff) as i32;
    if biased > 0 {
        biased - 126
    } else if abs_bits == 0 {
        -EBIAS_F32
    } else {
        let lz = abs_bits.leading_zeros() as i32;
        ((31 - lz) - 148).max(1 - EBIAS_F32)
    }
}

#[inline(always)]
fn frexp_exp_f64_bits(abs_bits: u64) -> i32 {
    let biased = ((abs_bits >> 52) & 0x7ff) as i32;
    if biased > 0 {
        biased - 1022
    } else if abs_bits == 0 {
        -EBIAS_F64
    } else {
        let lz = abs_bits.leading_zeros() as i32;
        ((63 - lz) - 1073).max(1 - EBIAS_F64)
    }
}

#[inline(always)]
fn exponent_f32_4(f0: f32, f1: f32, f2: f32, f3: f32) -> i32 {
    let m0 = (f0.to_bits() & TCMASK_U32).max(f1.to_bits() & TCMASK_U32);
    let m1 = (f2.to_bits() & TCMASK_U32).max(f3.to_bits() & TCMASK_U32);
    frexp_exp_f32_bits(m0.max(m1))
}

#[inline(always)]
fn exponent_f32_16(b: &[f32; 16]) -> i32 {
    let mut m = 0u32;
    for &v in b {
        m = m.max(v.to_bits() & TCMASK_U32);
    }
    frexp_exp_f32_bits(m)
}

#[inline(always)]
fn exponent_f64_4(f0: f64, f1: f64, f2: f64, f3: f64) -> i32 {
    let m0 = (f0.to_bits() & TCMASK_U64).max(f1.to_bits() & TCMASK_U64);
    let m1 = (f2.to_bits() & TCMASK_U64).max(f3.to_bits() & TCMASK_U64);
    frexp_exp_f64_bits(m0.max(m1))
}

#[inline(always)]
fn exponent_f64_16(b: &[f64; 16]) -> i32 {
    let mut m = 0u64;
    for &v in b {
        m = m.max(v.to_bits() & TCMASK_U64);
    }
    frexp_exp_f64_bits(m)
}

#[inline(always)]
fn rev_reinterpret_f32(x: f32) -> i32 {
    let v = x.to_bits() as i32;
    if v < 0 {
        ((v as u32) ^ TCMASK_U32) as i32
    } else {
        v
    }
}

#[inline(always)]
fn rev_unreinterpret_f32(v: i32) -> f32 {
    let u = if v < 0 {
        (v as u32) ^ TCMASK_U32
    } else {
        v as u32
    };
    f32::from_bits(u)
}

#[inline(always)]
fn rev_reinterpret_f64(x: f64) -> i64 {
    let v = x.to_bits() as i64;
    if v < 0 {
        ((v as u64) ^ TCMASK_U64) as i64
    } else {
        v
    }
}

#[inline(always)]
fn rev_unreinterpret_f64(v: i64) -> f64 {
    let u = if v < 0 {
        (v as u64) ^ TCMASK_U64
    } else {
        v as u64
    };
    f64::from_bits(u)
}

#[inline(always)]
fn fused_fwd_2d_f32_lossy(fblock: &[f32; 16], s: f32) -> [u32; 16] {
    let (r00, r01, r02, r03) = fwd_lift4_i32(
        (s * fblock[0]) as i32,
        (s * fblock[1]) as i32,
        (s * fblock[2]) as i32,
        (s * fblock[3]) as i32,
    );
    let (r10, r11, r12, r13) = fwd_lift4_i32(
        (s * fblock[4]) as i32,
        (s * fblock[5]) as i32,
        (s * fblock[6]) as i32,
        (s * fblock[7]) as i32,
    );
    let (r20, r21, r22, r23) = fwd_lift4_i32(
        (s * fblock[8]) as i32,
        (s * fblock[9]) as i32,
        (s * fblock[10]) as i32,
        (s * fblock[11]) as i32,
    );
    let (r30, r31, r32, r33) = fwd_lift4_i32(
        (s * fblock[12]) as i32,
        (s * fblock[13]) as i32,
        (s * fblock[14]) as i32,
        (s * fblock[15]) as i32,
    );
    let (c00, c10, c20, c30) = fwd_lift4_i32(r00, r10, r20, r30);
    let (c01, c11, c21, c31) = fwd_lift4_i32(r01, r11, r21, r31);
    let (c02, c12, c22, c32) = fwd_lift4_i32(r02, r12, r22, r32);
    let (c03, c13, c23, c33) = fwd_lift4_i32(r03, r13, r23, r33);
    [
        int2uint_i32(c00),
        int2uint_i32(c01),
        int2uint_i32(c10),
        int2uint_i32(c11),
        int2uint_i32(c02),
        int2uint_i32(c20),
        int2uint_i32(c12),
        int2uint_i32(c21),
        int2uint_i32(c03),
        int2uint_i32(c30),
        int2uint_i32(c22),
        int2uint_i32(c13),
        int2uint_i32(c31),
        int2uint_i32(c23),
        int2uint_i32(c32),
        int2uint_i32(c33),
    ]
}

#[inline(always)]
fn fused_inv_2d_f32_lossy(u: &[u32; 16], s: f32, fblock: &mut [f32; 16]) {
    let (c00, c10, c20, c30) = inv_lift4_i32(
        uint2int_u32(u[0]),
        uint2int_u32(u[2]),
        uint2int_u32(u[5]),
        uint2int_u32(u[9]),
    );
    let (c01, c11, c21, c31) = inv_lift4_i32(
        uint2int_u32(u[1]),
        uint2int_u32(u[3]),
        uint2int_u32(u[7]),
        uint2int_u32(u[12]),
    );
    let (c02, c12, c22, c32) = inv_lift4_i32(
        uint2int_u32(u[4]),
        uint2int_u32(u[6]),
        uint2int_u32(u[10]),
        uint2int_u32(u[14]),
    );
    let (c03, c13, c23, c33) = inv_lift4_i32(
        uint2int_u32(u[8]),
        uint2int_u32(u[11]),
        uint2int_u32(u[13]),
        uint2int_u32(u[15]),
    );
    let (r00, r01, r02, r03) = inv_lift4_i32(c00, c01, c02, c03);
    let (r10, r11, r12, r13) = inv_lift4_i32(c10, c11, c12, c13);
    let (r20, r21, r22, r23) = inv_lift4_i32(c20, c21, c22, c23);
    let (r30, r31, r32, r33) = inv_lift4_i32(c30, c31, c32, c33);
    fblock[0] = s * (r00 as f32);
    fblock[1] = s * (r01 as f32);
    fblock[2] = s * (r02 as f32);
    fblock[3] = s * (r03 as f32);
    fblock[4] = s * (r10 as f32);
    fblock[5] = s * (r11 as f32);
    fblock[6] = s * (r12 as f32);
    fblock[7] = s * (r13 as f32);
    fblock[8] = s * (r20 as f32);
    fblock[9] = s * (r21 as f32);
    fblock[10] = s * (r22 as f32);
    fblock[11] = s * (r23 as f32);
    fblock[12] = s * (r30 as f32);
    fblock[13] = s * (r31 as f32);
    fblock[14] = s * (r32 as f32);
    fblock[15] = s * (r33 as f32);
}

#[inline(always)]
fn fused_rev_fwd_2d_i32(ib: &[i32; 16]) -> [u32; 16] {
    let (r00, r01, r02, r03) = rev_fwd_lift4_i32(ib[0], ib[1], ib[2], ib[3]);
    let (r10, r11, r12, r13) = rev_fwd_lift4_i32(ib[4], ib[5], ib[6], ib[7]);
    let (r20, r21, r22, r23) = rev_fwd_lift4_i32(ib[8], ib[9], ib[10], ib[11]);
    let (r30, r31, r32, r33) = rev_fwd_lift4_i32(ib[12], ib[13], ib[14], ib[15]);
    let (c00, c10, c20, c30) = rev_fwd_lift4_i32(r00, r10, r20, r30);
    let (c01, c11, c21, c31) = rev_fwd_lift4_i32(r01, r11, r21, r31);
    let (c02, c12, c22, c32) = rev_fwd_lift4_i32(r02, r12, r22, r32);
    let (c03, c13, c23, c33) = rev_fwd_lift4_i32(r03, r13, r23, r33);
    [
        int2uint_i32(c00),
        int2uint_i32(c01),
        int2uint_i32(c10),
        int2uint_i32(c11),
        int2uint_i32(c02),
        int2uint_i32(c20),
        int2uint_i32(c12),
        int2uint_i32(c21),
        int2uint_i32(c03),
        int2uint_i32(c30),
        int2uint_i32(c22),
        int2uint_i32(c13),
        int2uint_i32(c31),
        int2uint_i32(c23),
        int2uint_i32(c32),
        int2uint_i32(c33),
    ]
}

#[inline(always)]
fn fused_rev_inv_2d_i32_to_f32(
    u: &[u32; 16],
    reinterpret: bool,
    emax: i32,
    fblock: &mut [f32; 16],
) {
    let (c00, c10, c20, c30) = rev_inv_lift4_i32(
        uint2int_u32(u[0]),
        uint2int_u32(u[2]),
        uint2int_u32(u[5]),
        uint2int_u32(u[9]),
    );
    let (c01, c11, c21, c31) = rev_inv_lift4_i32(
        uint2int_u32(u[1]),
        uint2int_u32(u[3]),
        uint2int_u32(u[7]),
        uint2int_u32(u[12]),
    );
    let (c02, c12, c22, c32) = rev_inv_lift4_i32(
        uint2int_u32(u[4]),
        uint2int_u32(u[6]),
        uint2int_u32(u[10]),
        uint2int_u32(u[14]),
    );
    let (c03, c13, c23, c33) = rev_inv_lift4_i32(
        uint2int_u32(u[8]),
        uint2int_u32(u[11]),
        uint2int_u32(u[13]),
        uint2int_u32(u[15]),
    );
    let (r00, r01, r02, r03) = rev_inv_lift4_i32(c00, c01, c02, c03);
    let (r10, r11, r12, r13) = rev_inv_lift4_i32(c10, c11, c12, c13);
    let (r20, r21, r22, r23) = rev_inv_lift4_i32(c20, c21, c22, c23);
    let (r30, r31, r32, r33) = rev_inv_lift4_i32(c30, c31, c32, c33);
    if reinterpret {
        let vals = [
            r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, r30, r31, r32, r33,
        ];
        for i in 0..16 {
            fblock[i] = rev_unreinterpret_f32(vals[i]);
        }
    } else if emax != -EBIAS_F32 {
        let s = ldexp_pow2_f32(emax - 30);
        let vals = [
            r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, r30, r31, r32, r33,
        ];
        for i in 0..16 {
            fblock[i] = s * (vals[i] as f32);
        }
    } else {
        *fblock = [0.0; 16];
    }
}

#[inline(always)]
fn fused_fwd_2d_f64_lossy(fblock: &[f64; 16], s: f64) -> [u64; 16] {
    let (r00, r01, r02, r03) = fwd_lift4_i64(
        (s * fblock[0]) as i64,
        (s * fblock[1]) as i64,
        (s * fblock[2]) as i64,
        (s * fblock[3]) as i64,
    );
    let (r10, r11, r12, r13) = fwd_lift4_i64(
        (s * fblock[4]) as i64,
        (s * fblock[5]) as i64,
        (s * fblock[6]) as i64,
        (s * fblock[7]) as i64,
    );
    let (r20, r21, r22, r23) = fwd_lift4_i64(
        (s * fblock[8]) as i64,
        (s * fblock[9]) as i64,
        (s * fblock[10]) as i64,
        (s * fblock[11]) as i64,
    );
    let (r30, r31, r32, r33) = fwd_lift4_i64(
        (s * fblock[12]) as i64,
        (s * fblock[13]) as i64,
        (s * fblock[14]) as i64,
        (s * fblock[15]) as i64,
    );
    let (c00, c10, c20, c30) = fwd_lift4_i64(r00, r10, r20, r30);
    let (c01, c11, c21, c31) = fwd_lift4_i64(r01, r11, r21, r31);
    let (c02, c12, c22, c32) = fwd_lift4_i64(r02, r12, r22, r32);
    let (c03, c13, c23, c33) = fwd_lift4_i64(r03, r13, r23, r33);
    [
        int2uint_i64(c00),
        int2uint_i64(c01),
        int2uint_i64(c10),
        int2uint_i64(c11),
        int2uint_i64(c02),
        int2uint_i64(c20),
        int2uint_i64(c12),
        int2uint_i64(c21),
        int2uint_i64(c03),
        int2uint_i64(c30),
        int2uint_i64(c22),
        int2uint_i64(c13),
        int2uint_i64(c31),
        int2uint_i64(c23),
        int2uint_i64(c32),
        int2uint_i64(c33),
    ]
}

#[inline(always)]
fn fused_inv_2d_f64_lossy(u: &[u64; 16], s: f64, fblock: &mut [f64; 16]) {
    let (c00, c10, c20, c30) = inv_lift4_i64(
        uint2int_u64(u[0]),
        uint2int_u64(u[2]),
        uint2int_u64(u[5]),
        uint2int_u64(u[9]),
    );
    let (c01, c11, c21, c31) = inv_lift4_i64(
        uint2int_u64(u[1]),
        uint2int_u64(u[3]),
        uint2int_u64(u[7]),
        uint2int_u64(u[12]),
    );
    let (c02, c12, c22, c32) = inv_lift4_i64(
        uint2int_u64(u[4]),
        uint2int_u64(u[6]),
        uint2int_u64(u[10]),
        uint2int_u64(u[14]),
    );
    let (c03, c13, c23, c33) = inv_lift4_i64(
        uint2int_u64(u[8]),
        uint2int_u64(u[11]),
        uint2int_u64(u[13]),
        uint2int_u64(u[15]),
    );
    let (r00, r01, r02, r03) = inv_lift4_i64(c00, c01, c02, c03);
    let (r10, r11, r12, r13) = inv_lift4_i64(c10, c11, c12, c13);
    let (r20, r21, r22, r23) = inv_lift4_i64(c20, c21, c22, c23);
    let (r30, r31, r32, r33) = inv_lift4_i64(c30, c31, c32, c33);
    fblock[0] = s * (r00 as f64);
    fblock[1] = s * (r01 as f64);
    fblock[2] = s * (r02 as f64);
    fblock[3] = s * (r03 as f64);
    fblock[4] = s * (r10 as f64);
    fblock[5] = s * (r11 as f64);
    fblock[6] = s * (r12 as f64);
    fblock[7] = s * (r13 as f64);
    fblock[8] = s * (r20 as f64);
    fblock[9] = s * (r21 as f64);
    fblock[10] = s * (r22 as f64);
    fblock[11] = s * (r23 as f64);
    fblock[12] = s * (r30 as f64);
    fblock[13] = s * (r31 as f64);
    fblock[14] = s * (r32 as f64);
    fblock[15] = s * (r33 as f64);
}

#[inline(always)]
fn fused_rev_fwd_2d_i64(ib: &[i64; 16]) -> [u64; 16] {
    let (r00, r01, r02, r03) = rev_fwd_lift4_i64(ib[0], ib[1], ib[2], ib[3]);
    let (r10, r11, r12, r13) = rev_fwd_lift4_i64(ib[4], ib[5], ib[6], ib[7]);
    let (r20, r21, r22, r23) = rev_fwd_lift4_i64(ib[8], ib[9], ib[10], ib[11]);
    let (r30, r31, r32, r33) = rev_fwd_lift4_i64(ib[12], ib[13], ib[14], ib[15]);
    let (c00, c10, c20, c30) = rev_fwd_lift4_i64(r00, r10, r20, r30);
    let (c01, c11, c21, c31) = rev_fwd_lift4_i64(r01, r11, r21, r31);
    let (c02, c12, c22, c32) = rev_fwd_lift4_i64(r02, r12, r22, r32);
    let (c03, c13, c23, c33) = rev_fwd_lift4_i64(r03, r13, r23, r33);
    [
        int2uint_i64(c00),
        int2uint_i64(c01),
        int2uint_i64(c10),
        int2uint_i64(c11),
        int2uint_i64(c02),
        int2uint_i64(c20),
        int2uint_i64(c12),
        int2uint_i64(c21),
        int2uint_i64(c03),
        int2uint_i64(c30),
        int2uint_i64(c22),
        int2uint_i64(c13),
        int2uint_i64(c31),
        int2uint_i64(c23),
        int2uint_i64(c32),
        int2uint_i64(c33),
    ]
}

#[inline(always)]
fn fused_rev_inv_2d_i64_to_f64(
    u: &[u64; 16],
    reinterpret: bool,
    emax: i32,
    fblock: &mut [f64; 16],
) {
    let (c00, c10, c20, c30) = rev_inv_lift4_i64(
        uint2int_u64(u[0]),
        uint2int_u64(u[2]),
        uint2int_u64(u[5]),
        uint2int_u64(u[9]),
    );
    let (c01, c11, c21, c31) = rev_inv_lift4_i64(
        uint2int_u64(u[1]),
        uint2int_u64(u[3]),
        uint2int_u64(u[7]),
        uint2int_u64(u[12]),
    );
    let (c02, c12, c22, c32) = rev_inv_lift4_i64(
        uint2int_u64(u[4]),
        uint2int_u64(u[6]),
        uint2int_u64(u[10]),
        uint2int_u64(u[14]),
    );
    let (c03, c13, c23, c33) = rev_inv_lift4_i64(
        uint2int_u64(u[8]),
        uint2int_u64(u[11]),
        uint2int_u64(u[13]),
        uint2int_u64(u[15]),
    );
    let (r00, r01, r02, r03) = rev_inv_lift4_i64(c00, c01, c02, c03);
    let (r10, r11, r12, r13) = rev_inv_lift4_i64(c10, c11, c12, c13);
    let (r20, r21, r22, r23) = rev_inv_lift4_i64(c20, c21, c22, c23);
    let (r30, r31, r32, r33) = rev_inv_lift4_i64(c30, c31, c32, c33);
    if reinterpret {
        let vals = [
            r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, r30, r31, r32, r33,
        ];
        for i in 0..16 {
            fblock[i] = rev_unreinterpret_f64(vals[i]);
        }
    } else if emax != -EBIAS_F64 {
        let s = ldexp_pow2_f64(emax - 62);
        let vals = [
            r00, r01, r02, r03, r10, r11, r12, r13, r20, r21, r22, r23, r30, r31, r32, r33,
        ];
        for i in 0..16 {
            fblock[i] = s * (vals[i] as f64);
        }
    } else {
        *fblock = [0.0; 16];
    }
}

#[inline(always)]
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

#[inline(always)]
fn encode_block_f32_1d(w: &mut OptWriter<'_>, params: ZfpParams, f: [f32; 4]) {
    let [f0, f1, f2, f3] = f;
    if params.minexp < ZFP_MIN_EXP {
        let bits;
        let emax = exponent_f32_4(f0, f1, f2, f3);
        let (mut i0, mut i1, mut i2, mut i3) = (0i32, 0i32, 0i32, 0i32);
        let reversible = if emax != -EBIAS_F32 {
            let s = ldexp_pow2_f32(30 - emax);
            let s_inv = ldexp_pow2_f32(emax - 30);
            i0 = (s * f0) as i32;
            i1 = (s * f1) as i32;
            i2 = (s * f2) as i32;
            i3 = (s * f3) as i32;
            (s_inv * (i0 as f32)).to_bits() == f0.to_bits()
                && (s_inv * (i1 as f32)).to_bits() == f1.to_bits()
                && (s_inv * (i2 as f32)).to_bits() == f2.to_bits()
                && (s_inv * (i3 as f32)).to_bits() == f3.to_bits()
        } else {
            (f0.to_bits() | f1.to_bits() | f2.to_bits() | f3.to_bits()) == 0
        };
        if reversible {
            let e = (emax + EBIAS_F32) as u32;
            if e != 0 {
                bits = 2 + EBITS_F32;
                w.emit_masked(1 | ((e as u64) << 2), 2 + EBITS_F32);
            } else {
                w.emit_masked(0, 1);
                return;
            }
        } else {
            i0 = rev_reinterpret_f32(f0);
            i1 = rev_reinterpret_f32(f1);
            i2 = rev_reinterpret_f32(f2);
            i3 = rev_reinterpret_f32(f3);
            bits = 2;
            w.emit_masked(3, 2);
        }
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits.saturating_sub(bits);
        let (a0, a1, a2, a3) = rev_fwd_lift4_i32(i0, i1, i2, i3);
        let u0 = int2uint_i32(a0);
        let u1 = int2uint_i32(a1);
        let u2 = int2uint_i32(a2);
        let u3 = int2uint_i32(a3);
        let or_u = u0 | u1 | u2 | u3;
        let rp = if or_u == 0 {
            0
        } else {
            32 - or_u.trailing_zeros()
        };
        let prec = rp.min(params.maxprec).max(1);
        w.emit_masked((prec - 1) as u64, PBITS_F32);
        let mb = max_rem.saturating_sub(PBITS_F32);
        let eb = if with_maxbits(mb, prec, 4) {
            encode_4_u32_budget(w, mb, prec, u0, u1, u2, u3)
        } else {
            encode_4_u32_prec(w, prec, u0, u1, u2, u3)
        };
        let ibits = PBITS_F32 + eb;
        if ibits < min_rem {
            w.pad(min_rem - ibits);
        }
    } else {
        let emax = exponent_f32_4(f0, f1, f2, f3);
        let mp = precision(emax, params.maxprec, params.minexp, 1);
        let e = if mp != 0 {
            (emax + EBIAS_F32) as u32
        } else {
            0
        };
        if e != 0 {
            let bits = 1 + EBITS_F32;
            w.emit_masked((2 * e + 1) as u64, bits);
            let s = ldexp_pow2_f32(30 - emax);
            let (a0, a1, a2, a3) = fwd_lift4_i32(
                (s * f0) as i32,
                (s * f1) as i32,
                (s * f2) as i32,
                (s * f3) as i32,
            );
            let u0 = int2uint_i32(a0);
            let u1 = int2uint_i32(a1);
            let u2 = int2uint_i32(a2);
            let u3 = int2uint_i32(a3);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 4) {
                encode_4_u32_budget(w, max_rem, mp, u0, u1, u2, u3)
            } else {
                encode_4_u32_prec(w, mp, u0, u1, u2, u3)
            };
            if ibits < min_rem {
                w.pad(min_rem - ibits);
            }
        } else {
            w.emit_masked(0, 1);
            if params.minbits > 1 {
                w.pad(params.minbits - 1);
            }
        }
    }
}

#[inline(always)]
fn decode_block_f32_1d(buf: &[u8], bit_pos: &mut usize, params: ZfpParams) -> [f32; 4] {
    let hdr = peek57(buf, *bit_pos);
    if (hdr & 1) != 0 {
        if params.minexp < ZFP_MIN_EXP {
            if ((hdr >> 1) & 1) != 0 {
                let bits = 2u32;
                let prec = (((hdr >> 2) & 0x1f) as u32) + 1;
                *bit_pos += 7;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F32);
                let (u0, u1, u2, u3, db) = if with_maxbits(mb, prec, 4) {
                    decode_4_u32_budget(buf, bit_pos, mb, prec)
                } else {
                    decode_4_u32_prec(buf, bit_pos, prec)
                };
                let ibits = PBITS_F32 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                let (i0, i1, i2, i3) = rev_inv_lift4_i32(
                    uint2int_u32(u0),
                    uint2int_u32(u1),
                    uint2int_u32(u2),
                    uint2int_u32(u3),
                );
                [
                    rev_unreinterpret_f32(i0),
                    rev_unreinterpret_f32(i1),
                    rev_unreinterpret_f32(i2),
                    rev_unreinterpret_f32(i3),
                ]
            } else {
                let bits = 2 + EBITS_F32;
                let emax = (((hdr >> 2) & 0xff) as i32) - EBIAS_F32;
                let prec = (((hdr >> 10) & 0x1f) as u32) + 1;
                *bit_pos += 15;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F32);
                let (u0, u1, u2, u3, db) = if with_maxbits(mb, prec, 4) {
                    decode_4_u32_budget(buf, bit_pos, mb, prec)
                } else {
                    decode_4_u32_prec(buf, bit_pos, prec)
                };
                let ibits = PBITS_F32 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                let (i0, i1, i2, i3) = rev_inv_lift4_i32(
                    uint2int_u32(u0),
                    uint2int_u32(u1),
                    uint2int_u32(u2),
                    uint2int_u32(u3),
                );
                if emax != -EBIAS_F32 {
                    let s = ldexp_pow2_f32(emax - 30);
                    [
                        s * (i0 as f32),
                        s * (i1 as f32),
                        s * (i2 as f32),
                        s * (i3 as f32),
                    ]
                } else {
                    [0.0; 4]
                }
            }
        } else {
            let bits = 1 + EBITS_F32;
            let emax = (((hdr >> 1) & 0xff) as i32) - EBIAS_F32;
            *bit_pos += 9;
            let mp = precision(emax, params.maxprec, params.minexp, 1);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let (u0, u1, u2, u3, ibits) = if with_maxbits(max_rem, mp, 4) {
                decode_4_u32_budget(buf, bit_pos, max_rem, mp)
            } else {
                decode_4_u32_prec(buf, bit_pos, mp)
            };
            if ibits < min_rem {
                *bit_pos += (min_rem - ibits) as usize;
            }
            let (i0, i1, i2, i3) = inv_lift4_i32(
                uint2int_u32(u0),
                uint2int_u32(u1),
                uint2int_u32(u2),
                uint2int_u32(u3),
            );
            let s = ldexp_pow2_f32(emax - 30);
            [
                s * (i0 as f32),
                s * (i1 as f32),
                s * (i2 as f32),
                s * (i3 as f32),
            ]
        }
    } else {
        *bit_pos += params.minbits.max(1) as usize;
        [0.0; 4]
    }
}

#[inline(always)]
fn encode_block_f32_2d(w: &mut OptWriter<'_>, params: ZfpParams, fblock: &[f32; 16]) {
    if params.minexp < ZFP_MIN_EXP {
        let bits;
        let emax = exponent_f32_16(fblock);
        let mut ib = [0i32; 16];
        let reversible = if emax != -EBIAS_F32 {
            let s = ldexp_pow2_f32(30 - emax);
            let s_inv = ldexp_pow2_f32(emax - 30);
            let mut ok = true;
            for i in 0..16 {
                let q = (s * fblock[i]) as i32;
                ib[i] = q;
                if (s_inv * (q as f32)).to_bits() != fblock[i].to_bits() {
                    ok = false;
                }
            }
            ok
        } else {
            fblock.iter().all(|v| v.to_bits() == 0)
        };
        if reversible {
            let e = (emax + EBIAS_F32) as u32;
            if e != 0 {
                bits = 2 + EBITS_F32;
                w.emit_masked(1 | ((e as u64) << 2), 2 + EBITS_F32);
            } else {
                w.emit_masked(0, 1);
                return;
            }
        } else {
            for i in 0..16 {
                ib[i] = rev_reinterpret_f32(fblock[i]);
            }
            bits = 2;
            w.emit_masked(3, 2);
        }
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits.saturating_sub(bits);
        let ublock = fused_rev_fwd_2d_i32(&ib);
        let mut or_u = 0u32;
        for &v in &ublock {
            or_u |= v;
        }
        let rp = if or_u == 0 {
            0
        } else {
            32 - or_u.trailing_zeros()
        };
        let prec = rp.min(params.maxprec).max(1);
        w.emit_masked((prec - 1) as u64, PBITS_F32);
        let mb = max_rem.saturating_sub(PBITS_F32);
        let eb = if with_maxbits(mb, prec, 16) {
            encode_16_u32_budget(w, mb, prec, &ublock)
        } else {
            encode_16_u32_prec(w, prec, &ublock)
        };
        let ibits = PBITS_F32 + eb;
        if ibits < min_rem {
            w.pad(min_rem - ibits);
        }
    } else {
        let emax = exponent_f32_16(fblock);
        let mp = precision(emax, params.maxprec, params.minexp, 2);
        let e = if mp != 0 {
            (emax + EBIAS_F32) as u32
        } else {
            0
        };
        if e != 0 {
            let bits = 1 + EBITS_F32;
            w.emit_masked((2 * e + 1) as u64, bits);
            let s = ldexp_pow2_f32(30 - emax);
            let ublock = fused_fwd_2d_f32_lossy(fblock, s);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 16) {
                encode_16_u32_budget(w, max_rem, mp, &ublock)
            } else {
                encode_16_u32_prec(w, mp, &ublock)
            };
            if ibits < min_rem {
                w.pad(min_rem - ibits);
            }
        } else {
            w.emit_masked(0, 1);
            if params.minbits > 1 {
                w.pad(params.minbits - 1);
            }
        }
    }
}

#[inline(always)]
fn decode_block_f32_2d(buf: &[u8], bit_pos: &mut usize, params: ZfpParams, fblock: &mut [f32; 16]) {
    let hdr = peek57(buf, *bit_pos);
    if (hdr & 1) != 0 {
        let mut ublock = [0u32; 16];
        if params.minexp < ZFP_MIN_EXP {
            if ((hdr >> 1) & 1) != 0 {
                let bits = 2u32;
                let prec = (((hdr >> 2) & 0x1f) as u32) + 1;
                *bit_pos += 7;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F32);
                let db = if with_maxbits(mb, prec, 16) {
                    decode_16_u32_budget(buf, bit_pos, mb, prec, &mut ublock)
                } else {
                    decode_16_u32_prec(buf, bit_pos, prec, &mut ublock)
                };
                let ibits = PBITS_F32 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                fused_rev_inv_2d_i32_to_f32(&ublock, true, 0, fblock);
            } else {
                let bits = 2 + EBITS_F32;
                let emax = (((hdr >> 2) & 0xff) as i32) - EBIAS_F32;
                let prec = (((hdr >> 10) & 0x1f) as u32) + 1;
                *bit_pos += 15;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F32);
                let db = if with_maxbits(mb, prec, 16) {
                    decode_16_u32_budget(buf, bit_pos, mb, prec, &mut ublock)
                } else {
                    decode_16_u32_prec(buf, bit_pos, prec, &mut ublock)
                };
                let ibits = PBITS_F32 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                fused_rev_inv_2d_i32_to_f32(&ublock, false, emax, fblock);
            }
        } else {
            let bits = 1 + EBITS_F32;
            let emax = (((hdr >> 1) & 0xff) as i32) - EBIAS_F32;
            *bit_pos += 9;
            let mp = precision(emax, params.maxprec, params.minexp, 2);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 16) {
                decode_16_u32_budget(buf, bit_pos, max_rem, mp, &mut ublock)
            } else {
                decode_16_u32_prec(buf, bit_pos, mp, &mut ublock)
            };
            if ibits < min_rem {
                *bit_pos += (min_rem - ibits) as usize;
            }
            let s = ldexp_pow2_f32(emax - 30);
            fused_inv_2d_f32_lossy(&ublock, s, fblock);
        }
    } else {
        *fblock = [0.0; 16];
        *bit_pos += params.minbits.max(1) as usize;
    }
}

#[inline(always)]
fn encode_block_f64_1d(w: &mut OptWriter<'_>, params: ZfpParams, f: [f64; 4]) {
    let [f0, f1, f2, f3] = f;
    if params.minexp < ZFP_MIN_EXP {
        let bits;
        let emax = exponent_f64_4(f0, f1, f2, f3);
        let (mut i0, mut i1, mut i2, mut i3) = (0i64, 0i64, 0i64, 0i64);
        let reversible = if emax != -EBIAS_F64 {
            let s = ldexp_pow2_f64(62 - emax);
            let s_inv = ldexp_pow2_f64(emax - 62);
            i0 = (s * f0) as i64;
            i1 = (s * f1) as i64;
            i2 = (s * f2) as i64;
            i3 = (s * f3) as i64;
            (s_inv * (i0 as f64)).to_bits() == f0.to_bits()
                && (s_inv * (i1 as f64)).to_bits() == f1.to_bits()
                && (s_inv * (i2 as f64)).to_bits() == f2.to_bits()
                && (s_inv * (i3 as f64)).to_bits() == f3.to_bits()
        } else {
            (f0.to_bits() | f1.to_bits() | f2.to_bits() | f3.to_bits()) == 0
        };
        if reversible {
            let e = (emax + EBIAS_F64) as u32;
            if e != 0 {
                bits = 2 + EBITS_F64;
                w.emit_masked(1 | ((e as u64) << 2), 2 + EBITS_F64);
            } else {
                w.emit_masked(0, 1);
                return;
            }
        } else {
            i0 = rev_reinterpret_f64(f0);
            i1 = rev_reinterpret_f64(f1);
            i2 = rev_reinterpret_f64(f2);
            i3 = rev_reinterpret_f64(f3);
            bits = 2;
            w.emit_masked(3, 2);
        }
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits.saturating_sub(bits);
        let (a0, a1, a2, a3) = rev_fwd_lift4_i64(i0, i1, i2, i3);
        let u0 = int2uint_i64(a0);
        let u1 = int2uint_i64(a1);
        let u2 = int2uint_i64(a2);
        let u3 = int2uint_i64(a3);
        let or_u = u0 | u1 | u2 | u3;
        let rp = if or_u == 0 {
            0
        } else {
            64 - or_u.trailing_zeros()
        };
        let prec = rp.min(params.maxprec).max(1);
        w.emit_masked((prec - 1) as u64, PBITS_F64);
        let mb = max_rem.saturating_sub(PBITS_F64);
        let eb = if with_maxbits(mb, prec, 4) {
            encode_4_u64_budget(w, mb, prec, u0, u1, u2, u3)
        } else {
            encode_4_u64_prec(w, prec, u0, u1, u2, u3)
        };
        let ibits = PBITS_F64 + eb;
        if ibits < min_rem {
            w.pad(min_rem - ibits);
        }
    } else {
        let emax = exponent_f64_4(f0, f1, f2, f3);
        let mp = precision(emax, params.maxprec, params.minexp, 1);
        let e = if mp != 0 {
            (emax + EBIAS_F64) as u32
        } else {
            0
        };
        if e != 0 {
            let bits = 1 + EBITS_F64;
            w.emit_masked((2 * e + 1) as u64, bits);
            let s = ldexp_pow2_f64(62 - emax);
            let (a0, a1, a2, a3) = fwd_lift4_i64(
                (s * f0) as i64,
                (s * f1) as i64,
                (s * f2) as i64,
                (s * f3) as i64,
            );
            let u0 = int2uint_i64(a0);
            let u1 = int2uint_i64(a1);
            let u2 = int2uint_i64(a2);
            let u3 = int2uint_i64(a3);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 4) {
                encode_4_u64_budget(w, max_rem, mp, u0, u1, u2, u3)
            } else {
                encode_4_u64_prec(w, mp, u0, u1, u2, u3)
            };
            if ibits < min_rem {
                w.pad(min_rem - ibits);
            }
        } else {
            w.emit_masked(0, 1);
            if params.minbits > 1 {
                w.pad(params.minbits - 1);
            }
        }
    }
}

#[inline(always)]
fn decode_block_f64_1d(buf: &[u8], bit_pos: &mut usize, params: ZfpParams) -> [f64; 4] {
    let hdr = peek57(buf, *bit_pos);
    if (hdr & 1) != 0 {
        if params.minexp < ZFP_MIN_EXP {
            if ((hdr >> 1) & 1) != 0 {
                let bits = 2u32;
                let prec = (((hdr >> 2) & 0x3f) as u32) + 1;
                *bit_pos += 8;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F64);
                let (u0, u1, u2, u3, db) = if with_maxbits(mb, prec, 4) {
                    decode_4_u64_budget(buf, bit_pos, mb, prec)
                } else {
                    decode_4_u64_prec(buf, bit_pos, prec)
                };
                let ibits = PBITS_F64 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                let (i0, i1, i2, i3) = rev_inv_lift4_i64(
                    uint2int_u64(u0),
                    uint2int_u64(u1),
                    uint2int_u64(u2),
                    uint2int_u64(u3),
                );
                [
                    rev_unreinterpret_f64(i0),
                    rev_unreinterpret_f64(i1),
                    rev_unreinterpret_f64(i2),
                    rev_unreinterpret_f64(i3),
                ]
            } else {
                let bits = 2 + EBITS_F64;
                let emax = (((hdr >> 2) & 0x7ff) as i32) - EBIAS_F64;
                let prec = (((hdr >> 13) & 0x3f) as u32) + 1;
                *bit_pos += 19;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F64);
                let (u0, u1, u2, u3, db) = if with_maxbits(mb, prec, 4) {
                    decode_4_u64_budget(buf, bit_pos, mb, prec)
                } else {
                    decode_4_u64_prec(buf, bit_pos, prec)
                };
                let ibits = PBITS_F64 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                let (i0, i1, i2, i3) = rev_inv_lift4_i64(
                    uint2int_u64(u0),
                    uint2int_u64(u1),
                    uint2int_u64(u2),
                    uint2int_u64(u3),
                );
                if emax != -EBIAS_F64 {
                    let s = ldexp_pow2_f64(emax - 62);
                    [
                        s * (i0 as f64),
                        s * (i1 as f64),
                        s * (i2 as f64),
                        s * (i3 as f64),
                    ]
                } else {
                    [0.0; 4]
                }
            }
        } else {
            let bits = 1 + EBITS_F64;
            let emax = (((hdr >> 1) & 0x7ff) as i32) - EBIAS_F64;
            *bit_pos += 12;
            let mp = precision(emax, params.maxprec, params.minexp, 1);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let (u0, u1, u2, u3, ibits) = if with_maxbits(max_rem, mp, 4) {
                decode_4_u64_budget(buf, bit_pos, max_rem, mp)
            } else {
                decode_4_u64_prec(buf, bit_pos, mp)
            };
            if ibits < min_rem {
                *bit_pos += (min_rem - ibits) as usize;
            }
            let (i0, i1, i2, i3) = inv_lift4_i64(
                uint2int_u64(u0),
                uint2int_u64(u1),
                uint2int_u64(u2),
                uint2int_u64(u3),
            );
            let s = ldexp_pow2_f64(emax - 62);
            [
                s * (i0 as f64),
                s * (i1 as f64),
                s * (i2 as f64),
                s * (i3 as f64),
            ]
        }
    } else {
        *bit_pos += params.minbits.max(1) as usize;
        [0.0; 4]
    }
}

#[inline(always)]
fn encode_block_f64_2d(w: &mut OptWriter<'_>, params: ZfpParams, fblock: &[f64; 16]) {
    if params.minexp < ZFP_MIN_EXP {
        let bits;
        let emax = exponent_f64_16(fblock);
        let mut ib = [0i64; 16];
        let reversible = if emax != -EBIAS_F64 {
            let s = ldexp_pow2_f64(62 - emax);
            let s_inv = ldexp_pow2_f64(emax - 62);
            let mut ok = true;
            for i in 0..16 {
                let q = (s * fblock[i]) as i64;
                ib[i] = q;
                if (s_inv * (q as f64)).to_bits() != fblock[i].to_bits() {
                    ok = false;
                }
            }
            ok
        } else {
            fblock.iter().all(|v| v.to_bits() == 0)
        };
        if reversible {
            let e = (emax + EBIAS_F64) as u32;
            if e != 0 {
                bits = 2 + EBITS_F64;
                w.emit_masked(1 | ((e as u64) << 2), 2 + EBITS_F64);
            } else {
                w.emit_masked(0, 1);
                return;
            }
        } else {
            for i in 0..16 {
                ib[i] = rev_reinterpret_f64(fblock[i]);
            }
            bits = 2;
            w.emit_masked(3, 2);
        }
        let min_rem = params.minbits.saturating_sub(bits);
        let max_rem = params.maxbits.saturating_sub(bits);
        let ublock = fused_rev_fwd_2d_i64(&ib);
        let mut or_u = 0u64;
        for &v in &ublock {
            or_u |= v;
        }
        let rp = if or_u == 0 {
            0
        } else {
            64 - or_u.trailing_zeros()
        };
        let prec = rp.min(params.maxprec).max(1);
        w.emit_masked((prec - 1) as u64, PBITS_F64);
        let mb = max_rem.saturating_sub(PBITS_F64);
        let eb = if with_maxbits(mb, prec, 16) {
            encode_16_u64_budget(w, mb, prec, &ublock)
        } else {
            encode_16_u64_prec(w, prec, &ublock)
        };
        let ibits = PBITS_F64 + eb;
        if ibits < min_rem {
            w.pad(min_rem - ibits);
        }
    } else {
        let emax = exponent_f64_16(fblock);
        let mp = precision(emax, params.maxprec, params.minexp, 2);
        let e = if mp != 0 {
            (emax + EBIAS_F64) as u32
        } else {
            0
        };
        if e != 0 {
            let bits = 1 + EBITS_F64;
            w.emit_masked((2 * e + 1) as u64, bits);
            let s = ldexp_pow2_f64(62 - emax);
            let ublock = fused_fwd_2d_f64_lossy(fblock, s);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 16) {
                encode_16_u64_budget(w, max_rem, mp, &ublock)
            } else {
                encode_16_u64_prec(w, mp, &ublock)
            };
            if ibits < min_rem {
                w.pad(min_rem - ibits);
            }
        } else {
            w.emit_masked(0, 1);
            if params.minbits > 1 {
                w.pad(params.minbits - 1);
            }
        }
    }
}

#[inline(always)]
fn decode_block_f64_2d(buf: &[u8], bit_pos: &mut usize, params: ZfpParams, fblock: &mut [f64; 16]) {
    let hdr = peek57(buf, *bit_pos);
    if (hdr & 1) != 0 {
        let mut ublock = [0u64; 16];
        if params.minexp < ZFP_MIN_EXP {
            if ((hdr >> 1) & 1) != 0 {
                let bits = 2u32;
                let prec = (((hdr >> 2) & 0x3f) as u32) + 1;
                *bit_pos += 8;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F64);
                let db = if with_maxbits(mb, prec, 16) {
                    decode_16_u64_budget(buf, bit_pos, mb, prec, &mut ublock)
                } else {
                    decode_16_u64_prec(buf, bit_pos, prec, &mut ublock)
                };
                let ibits = PBITS_F64 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                fused_rev_inv_2d_i64_to_f64(&ublock, true, 0, fblock);
            } else {
                let bits = 2 + EBITS_F64;
                let emax = (((hdr >> 2) & 0x7ff) as i32) - EBIAS_F64;
                let prec = (((hdr >> 13) & 0x3f) as u32) + 1;
                *bit_pos += 19;
                let min_rem = params.minbits.saturating_sub(bits);
                let max_rem = params.maxbits.saturating_sub(bits);
                let mb = max_rem.saturating_sub(PBITS_F64);
                let db = if with_maxbits(mb, prec, 16) {
                    decode_16_u64_budget(buf, bit_pos, mb, prec, &mut ublock)
                } else {
                    decode_16_u64_prec(buf, bit_pos, prec, &mut ublock)
                };
                let ibits = PBITS_F64 + db;
                if ibits < min_rem {
                    *bit_pos += (min_rem - ibits) as usize;
                }
                fused_rev_inv_2d_i64_to_f64(&ublock, false, emax, fblock);
            }
        } else {
            let bits = 1 + EBITS_F64;
            let emax = (((hdr >> 1) & 0x7ff) as i32) - EBIAS_F64;
            *bit_pos += 12;
            let mp = precision(emax, params.maxprec, params.minexp, 2);
            let min_rem = params.minbits.saturating_sub(bits);
            let max_rem = params.maxbits.saturating_sub(bits);
            let ibits = if with_maxbits(max_rem, mp, 16) {
                decode_16_u64_budget(buf, bit_pos, max_rem, mp, &mut ublock)
            } else {
                decode_16_u64_prec(buf, bit_pos, mp, &mut ublock)
            };
            if ibits < min_rem {
                *bit_pos += (min_rem - ibits) as usize;
            }
            let s = ldexp_pow2_f64(emax - 62);
            fused_inv_2d_f64_lossy(&ublock, s, fblock);
        }
    } else {
        *fblock = [0.0; 16];
        *bit_pos += params.minbits.max(1) as usize;
    }
}

// ---------------------------------------------------------------------------
// Public backported whole-array entrypoints
// ---------------------------------------------------------------------------

pub fn compress_1d_f32_opt(input: &[f32], params: ZfpParams, out: &mut [u8]) -> usize {
    let mut w = OptWriter::new(out);
    let nx = input.len();
    let mx = nx & !3;

    if params.minexp >= ZFP_MIN_EXP
        && params.minbits == params.maxbits
        && params.minbits >= 9
        && params.minbits <= 56
    {
        let budget = params.minbits - 9;
        for chunk in input[..mx].chunks_exact(4) {
            let [f0, f1, f2, f3] = [chunk[0], chunk[1], chunk[2], chunk[3]];
            let emax = exponent_f32_4(f0, f1, f2, f3);
            let mp = precision(emax, params.maxprec, params.minexp, 1);
            let e = if mp != 0 {
                (emax + EBIAS_F32) as u32
            } else {
                0
            };
            let blk_word = if e != 0 {
                let s = ldexp_pow2_f32(30 - emax);
                let (a0, a1, a2, a3) = fwd_lift4_i32(
                    (s * f0) as i32,
                    (s * f1) as i32,
                    (s * f2) as i32,
                    (s * f3) as i32,
                );
                encode_4_u32_inline(
                    (2 * e + 1) as u64,
                    9,
                    budget,
                    mp,
                    int2uint_i32(a0),
                    int2uint_i32(a1),
                    int2uint_i32(a2),
                    int2uint_i32(a3),
                )
            } else {
                0
            };
            w.emit_masked(blk_word, params.minbits);
        }
    } else {
        for chunk in input[..mx].chunks_exact(4) {
            encode_block_f32_1d(&mut w, params, [chunk[0], chunk[1], chunk[2], chunk[3]]);
        }
    }

    if mx < nx {
        let mut block = [0.0f32; 4];
        let rem = nx - mx;
        block[..rem].copy_from_slice(&input[mx..nx]);
        pad_block(&mut block, 0, rem, 1);
        encode_block_f32_1d(&mut w, params, block);
    }
    w.flush()
}

pub fn decompress_1d_f32_opt(compressed: &[u8], params: ZfpParams, output: &mut [f32]) -> usize {
    let mut bit_pos = 0usize;
    let nx = output.len();
    let mx = nx & !3;

    if params.minexp >= ZFP_MIN_EXP
        && params.minbits == params.maxbits
        && params.minbits >= 9
        && params.minbits <= 56
    {
        let budget = params.minbits - 9;
        for chunk in output[..mx].chunks_exact_mut(4) {
            let raw = peek57(compressed, bit_pos);
            bit_pos += params.minbits as usize;
            if (raw & 1) != 0 {
                let emax = (((raw >> 1) & 0xff) as i32) - EBIAS_F32;
                let mp = precision(emax, params.maxprec, params.minexp, 1);
                let (u0, u1, u2, u3) = decode_4_u32_inline(raw >> 9, budget, mp);
                let (i0, i1, i2, i3) = inv_lift4_i32(
                    uint2int_u32(u0),
                    uint2int_u32(u1),
                    uint2int_u32(u2),
                    uint2int_u32(u3),
                );
                let s = ldexp_pow2_f32(emax - 30);
                chunk[0] = s * (i0 as f32);
                chunk[1] = s * (i1 as f32);
                chunk[2] = s * (i2 as f32);
                chunk[3] = s * (i3 as f32);
            } else {
                chunk[0] = 0.0;
                chunk[1] = 0.0;
                chunk[2] = 0.0;
                chunk[3] = 0.0;
            }
        }
    } else {
        for chunk in output[..mx].chunks_exact_mut(4) {
            let b = decode_block_f32_1d(compressed, &mut bit_pos, params);
            chunk.copy_from_slice(&b);
        }
    }

    if mx < nx {
        let rem = nx - mx;
        let b = decode_block_f32_1d(compressed, &mut bit_pos, params);
        output[mx..nx].copy_from_slice(&b[..rem]);
    }
    align_bytes(bit_pos)
}

pub fn compress_2d_f32_opt(
    input: &[f32],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    out: &mut [u8],
) -> usize {
    assert!(input.len() >= nx * ny);
    let mut w = OptWriter::new(out);
    let mut block = [0.0f32; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            if bx == 4 && by == 4 {
                let r0 = y * nx + x;
                let r1 = (y + 1) * nx + x;
                let r2 = (y + 2) * nx + x;
                let r3 = (y + 3) * nx + x;
                block[0..4].copy_from_slice(&input[r0..r0 + 4]);
                block[4..8].copy_from_slice(&input[r1..r1 + 4]);
                block[8..12].copy_from_slice(&input[r2..r2 + 4]);
                block[12..16].copy_from_slice(&input[r3..r3 + 4]);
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
            encode_block_f32_2d(&mut w, params, &block);
            x += 4;
        }
        y += 4;
    }
    w.flush()
}

pub fn decompress_2d_f32_opt(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    output: &mut [f32],
) -> usize {
    assert!(output.len() >= nx * ny);
    let mut bit_pos = 0usize;
    let mut block = [0.0f32; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            decode_block_f32_2d(compressed, &mut bit_pos, params, &mut block);
            if bx == 4 && by == 4 {
                let r0 = y * nx + x;
                let r1 = (y + 1) * nx + x;
                let r2 = (y + 2) * nx + x;
                let r3 = (y + 3) * nx + x;
                output[r0..r0 + 4].copy_from_slice(&block[0..4]);
                output[r1..r1 + 4].copy_from_slice(&block[4..8]);
                output[r2..r2 + 4].copy_from_slice(&block[8..12]);
                output[r3..r3 + 4].copy_from_slice(&block[12..16]);
            } else {
                for dy in 0..by {
                    let row = (y + dy) * nx + x;
                    output[row..row + bx].copy_from_slice(&block[4 * dy..4 * dy + bx]);
                }
            }
            x += 4;
        }
        y += 4;
    }
    align_bytes(bit_pos)
}

pub fn compress_1d_f64_opt(input: &[f64], params: ZfpParams, out: &mut [u8]) -> usize {
    let mut w = OptWriter::new(out);
    let nx = input.len();
    let mx = nx & !3;
    for chunk in input[..mx].chunks_exact(4) {
        encode_block_f64_1d(&mut w, params, [chunk[0], chunk[1], chunk[2], chunk[3]]);
    }
    if mx < nx {
        let mut block = [0.0f64; 4];
        let rem = nx - mx;
        block[..rem].copy_from_slice(&input[mx..nx]);
        pad_block(&mut block, 0, rem, 1);
        encode_block_f64_1d(&mut w, params, block);
    }
    w.flush()
}

pub fn decompress_1d_f64_opt(compressed: &[u8], params: ZfpParams, output: &mut [f64]) -> usize {
    let mut bit_pos = 0usize;
    let nx = output.len();
    let mx = nx & !3;
    for chunk in output[..mx].chunks_exact_mut(4) {
        let b = decode_block_f64_1d(compressed, &mut bit_pos, params);
        chunk.copy_from_slice(&b);
    }
    if mx < nx {
        let rem = nx - mx;
        let b = decode_block_f64_1d(compressed, &mut bit_pos, params);
        output[mx..nx].copy_from_slice(&b[..rem]);
    }
    align_bytes(bit_pos)
}

pub fn compress_2d_f64_opt(
    input: &[f64],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    out: &mut [u8],
) -> usize {
    assert!(input.len() >= nx * ny);
    let mut w = OptWriter::new(out);
    let mut block = [0.0f64; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            if bx == 4 && by == 4 {
                let r0 = y * nx + x;
                let r1 = (y + 1) * nx + x;
                let r2 = (y + 2) * nx + x;
                let r3 = (y + 3) * nx + x;
                block[0..4].copy_from_slice(&input[r0..r0 + 4]);
                block[4..8].copy_from_slice(&input[r1..r1 + 4]);
                block[8..12].copy_from_slice(&input[r2..r2 + 4]);
                block[12..16].copy_from_slice(&input[r3..r3 + 4]);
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
            encode_block_f64_2d(&mut w, params, &block);
            x += 4;
        }
        y += 4;
    }
    w.flush()
}

pub fn decompress_2d_f64_opt(
    compressed: &[u8],
    nx: usize,
    ny: usize,
    params: ZfpParams,
    output: &mut [f64],
) -> usize {
    assert!(output.len() >= nx * ny);
    let mut bit_pos = 0usize;
    let mut block = [0.0f64; 16];
    let mut y = 0;
    while y < ny {
        let by = (ny - y).min(4);
        let mut x = 0;
        while x < nx {
            let bx = (nx - x).min(4);
            decode_block_f64_2d(compressed, &mut bit_pos, params, &mut block);
            if bx == 4 && by == 4 {
                let r0 = y * nx + x;
                let r1 = (y + 1) * nx + x;
                let r2 = (y + 2) * nx + x;
                let r3 = (y + 3) * nx + x;
                output[r0..r0 + 4].copy_from_slice(&block[0..4]);
                output[r1..r1 + 4].copy_from_slice(&block[4..8]);
                output[r2..r2 + 4].copy_from_slice(&block[8..12]);
                output[r3..r3 + 4].copy_from_slice(&block[12..16]);
            } else {
                for dy in 0..by {
                    let row = (y + dy) * nx + x;
                    output[row..row + bx].copy_from_slice(&block[4 * dy..4 * dy + bx]);
                }
            }
            x += 4;
        }
        y += 4;
    }
    align_bytes(bit_pos)
}
