//! Minimal headless-compatible GEDK view scaffold for the `zfp` codec.

use gedk::prelude::*;

/// Display snapshot for ZFP compression telemetry.
#[derive(Clone, Debug)]
pub struct ZfpView {
    pub mode_label: String,
    pub dims: u32,
    pub compression_ratio: f64,
    pub encode_mbs: f64,
    pub decode_mbs: f64,
}

impl Default for ZfpView {
    fn default() -> Self {
        Self {
            mode_label: String::from("fixed-rate 8 b/v"),
            dims: 1,
            compression_ratio: 4.0,
            encode_mbs: 0.0,
            decode_mbs: 0.0,
        }
    }
}

impl Render for ZfpView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div()
            .flex()
            .flex_col()
            .size_full()
            .p(px(16.0))
            .gap(px(8.0))
            .bg(rgb(0x14161a))
            .text_color(white())
            .child(format!("zfp codec ({}D) — {}", self.dims, self.mode_label))
            .child(format!("ratio: {:.3}x", self.compression_ratio))
            .child(format!(
                "throughput: enc {:.1} MB/s | dec {:.1} MB/s",
                self.encode_mbs, self.decode_mbs
            ))
    }
}
