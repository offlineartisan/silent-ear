//! Opt-in Rattle bridge with runtime selector `SILENT_EAR_RATTLE=rust|base|opt|all`.
//! Default Cargo builds omit this module and have zero Rattle/Bazel dependency.

use std::sync::OnceLock;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Mode {
    Rust,
    Base,
    Opt,
}

impl Mode {
    pub fn active() -> Self {
        static MODE: OnceLock<Mode> = OnceLock::new();
        *MODE.get_or_init(|| match std::env::var("SILENT_EAR_RATTLE").as_deref() {
            Err(std::env::VarError::NotPresent) | Ok("opt") | Ok("all") => Self::Opt,
            Ok("base") => Self::Base,
            Ok("rust") => Self::Rust,
            Ok(other) => {
                panic!("SILENT_EAR_RATTLE must be rust, base, opt, or all (got {other:?})")
            }
            Err(e) => panic!("invalid SILENT_EAR_RATTLE env var: {e}"),
        })
    }
}

unsafe extern "C" {
    fn se_rattle_rms_block_8ch_base(
        frames_ptr: *const f64,
        frames_len: usize,
        num_frames: usize,
        frame_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn se_rattle_rms_scaled_block_8ch_base(
        frames_ptr: *const f64,
        frames_len: usize,
        num_frames: usize,
        frame_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn se_rattle_detector_train_8ch_base(
        flat_ptr: *const f64,
        flat_len: usize,
        num_samples: usize,
        mean_ptr: *mut f64,
        mean_len: usize,
        std_ptr: *mut f64,
        std_len: usize,
    );
    fn se_rattle_detector_infer_batch_8ch_base(
        readings_ptr: *const f64,
        readings_len: usize,
        num_frames: usize,
        mean_ptr: *const f64,
        mean_len: usize,
        std_ptr: *const f64,
        std_len: usize,
        thresh_ptr: *const f64,
        thresh_len: usize,
        health_ptr: *mut f64,
        health_len: usize,
        anom_ptr: *mut u8,
        anom_len: usize,
    );

    fn se_rattle_rms_block_8ch_opt(
        frames_ptr: *const f64,
        frames_len: usize,
        num_frames: usize,
        frame_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn se_rattle_rms_scaled_block_8ch_opt(
        frames_ptr: *const f64,
        frames_len: usize,
        num_frames: usize,
        frame_len: usize,
        out_ptr: *mut f64,
        out_len: usize,
    );
    fn se_rattle_detector_train_8ch_opt(
        flat_ptr: *const f64,
        flat_len: usize,
        num_samples: usize,
        mean_ptr: *mut f64,
        mean_len: usize,
        std_ptr: *mut f64,
        std_len: usize,
    );
    fn se_rattle_detector_infer_batch_8ch_opt(
        readings_ptr: *const f64,
        readings_len: usize,
        num_frames: usize,
        mean_ptr: *const f64,
        mean_len: usize,
        std_ptr: *const f64,
        std_len: usize,
        thresh_ptr: *const f64,
        thresh_len: usize,
        health_ptr: *mut f64,
        health_len: usize,
        anom_ptr: *mut u8,
        anom_len: usize,
    );
}

pub fn rms_block_8ch(
    frames: &[f64],
    num_frames: usize,
    frame_len: usize,
    out: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            se_rattle_rms_block_8ch_opt(
                frames.as_ptr(),
                frames.len(),
                num_frames,
                frame_len,
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            se_rattle_rms_block_8ch_base(
                frames.as_ptr(),
                frames.len(),
                num_frames,
                frame_len,
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

pub fn rms_scaled_block_8ch(
    frames: &[f64],
    num_frames: usize,
    frame_len: usize,
    out: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            se_rattle_rms_scaled_block_8ch_opt(
                frames.as_ptr(),
                frames.len(),
                num_frames,
                frame_len,
                out.as_mut_ptr(),
                out.len(),
            );
        } else {
            se_rattle_rms_scaled_block_8ch_base(
                frames.as_ptr(),
                frames.len(),
                num_frames,
                frame_len,
                out.as_mut_ptr(),
                out.len(),
            );
        }
    }
}

pub fn detector_train_8ch(
    flat_data: &[f64],
    num_samples: usize,
    out_mean: &mut [f64],
    out_std: &mut [f64],
    opt: bool,
) {
    unsafe {
        if opt {
            se_rattle_detector_train_8ch_opt(
                flat_data.as_ptr(),
                flat_data.len(),
                num_samples,
                out_mean.as_mut_ptr(),
                out_mean.len(),
                out_std.as_mut_ptr(),
                out_std.len(),
            );
        } else {
            se_rattle_detector_train_8ch_base(
                flat_data.as_ptr(),
                flat_data.len(),
                num_samples,
                out_mean.as_mut_ptr(),
                out_mean.len(),
                out_std.as_mut_ptr(),
                out_std.len(),
            );
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn detector_infer_batch_8ch(
    readings: &[f64],
    num_frames: usize,
    mean: &[f64],
    std_dev: &[f64],
    thresholds: &[f64],
    out_health: &mut [f64],
    out_anomalies: &mut [u8],
    opt: bool,
) {
    unsafe {
        if opt {
            se_rattle_detector_infer_batch_8ch_opt(
                readings.as_ptr(),
                readings.len(),
                num_frames,
                mean.as_ptr(),
                mean.len(),
                std_dev.as_ptr(),
                std_dev.len(),
                thresholds.as_ptr(),
                thresholds.len(),
                out_health.as_mut_ptr(),
                out_health.len(),
                out_anomalies.as_mut_ptr(),
                out_anomalies.len(),
            );
        } else {
            se_rattle_detector_infer_batch_8ch_base(
                readings.as_ptr(),
                readings.len(),
                num_frames,
                mean.as_ptr(),
                mean.len(),
                std_dev.as_ptr(),
                std_dev.len(),
                thresholds.as_ptr(),
                thresholds.len(),
                out_health.as_mut_ptr(),
                out_health.len(),
                out_anomalies.as_mut_ptr(),
                out_anomalies.len(),
            );
        }
    }
}
