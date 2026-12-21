//! Pure-Rust GEDK port of `llnl/zfp` v1.0.1 (1D and 2D core).
//!
//! Covers:
//! - Lossy lifting transforms (`fwd_lift` / `inv_lift`) and reversible Lorenzo
//!   lifting transforms (`rev_fwd_lift` / `rev_inv_lift`) for `i32` and `i64`.
//! - Negabinary bijection (`int2uint` / `uint2int`) and frequency permutations
//!   (`PERM_1`, `PERM_2`).
//! - Block floating-point quantization/dequantization and reversible
//!   sign-magnitude <-> two's-complement reinterpretation (`-0.0`, subnormals,
//!   extremal finite floats).
//! - Embedded bit-plane coder (`encode_few_ints` / `decode_few_ints` and
//!   unconstrained `*_prec` variants) over a 64-bit LSB-first bitstream.
//! - Fixed-rate, fixed-precision, fixed-accuracy, reversible, and expert modes
//!   for 1D and 2D `f32`/`f64` arrays (`ZFP_ROUND_NEVER`, no DAZ, no header).

pub mod dsp;
pub mod dsp_opt;
#[cfg(feature = "rattle")]
pub mod rattle;
pub mod ui;

pub use dsp::*;
pub use ui::ZfpView;

/// Touch the pinned `gedk` dependency so the headless workspace verifies linkage.
pub fn gedk_app_anchor() -> gedk::Size {
    gedk::Size::new(gedk::Pixels(0.0), gedk::Pixels(0.0))
}
