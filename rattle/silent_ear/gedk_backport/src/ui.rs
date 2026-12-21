use gedk::prelude::*;

use crate::dsp::{DEFAULT_THRESHOLD, NUM_CHANNELS};

/// Minimal headless-safe GEDK view reporting active `silent_ear` configuration.
pub struct SilentEarView {
    pub backend: &'static str,
    pub channels: usize,
    pub threshold: f64,
    pub health_score: f64,
    pub active_anomalies: usize,
    pub scaled_rms: bool,
}

impl Default for SilentEarView {
    fn default() -> Self {
        Self {
            backend: "rust",
            channels: NUM_CHANNELS,
            threshold: DEFAULT_THRESHOLD,
            health_score: 1.0,
            active_anomalies: 0,
            scaled_rms: false,
        }
    }
}

impl Render for SilentEarView {
    fn render(&mut self, _window: &mut Window, _cx: &mut Context<Self>) -> impl IntoElement {
        div().flex().flex_col().child(format!(
            "silent_ear [{}] ch={} k={:.2} health={:.3} anom={} scaled={}",
            self.backend,
            self.channels,
            self.threshold,
            self.health_score,
            self.active_anomalies,
            self.scaled_rms,
        ))
    }
}
