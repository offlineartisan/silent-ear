//! Pure-Rust GEDK port of `silent-ear` (`neurabytelabs/silent-ear` v1.3.0).
//!
//! Strictly separates pure-Rust DSP kernels (`dsp`) from the minimal GEDK
//! view (`ui`). Zero extra crates.io dependencies beyond `gedk`.

pub mod dsp;
#[cfg(feature = "rattle")]
pub mod rattle_bridge;
pub mod ui;

pub use dsp::{
    AnomalyDetector, DEFAULT_SAMPLE_RATE_HZ, DEFAULT_THRESHOLD, DEFAULT_TRAIN_LIMIT, FATAL_LIMIT,
    NUM_CHANNELS, calculate_rms, calculate_rms_8ch, calculate_rms_block_8ch,
    calculate_rms_block_into, calculate_rms_into, calculate_rms_scaled, calculate_rms_scaled_8ch,
    calculate_rms_scaled_block_8ch, calculate_rms_scaled_into, detector_health_score,
    detector_infer_batch_into, detector_is_anomaly_u8_into, detector_train_flat_into,
};
pub use ui::SilentEarView;
