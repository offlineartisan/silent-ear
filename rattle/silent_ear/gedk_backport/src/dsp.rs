//! Pure-Rust DSP kernels ported from `silent-ear` v1.3.0.
//!
//! Preserves exact upstream IEEE-754 `f64` operation ordering (Regime B, 0 ULP)
//! for `calculate_rms*` and `AnomalyDetector`, and additionally provides
//! overflow/underflow-safe scaled RMS kernels (`calculate_rms_scaled*`).
//!
//! Documented upstream semantics preserved verbatim in the baseline kernels:
//! - Naive `sum += x * x` in `calculate_rms*` (overflows to `Inf` above
//!   `sqrt(f64::MAX / frame_len)`). Use `calculate_rms_scaled*` for arbitrary
//!   finite ranges up to `f64::MAX`.
//! - `AnomalyDetector::train` uses population variance (`/ num_samples`).
//! - `AnomalyDetector::is_anomaly` checks upper bound strictly:
//!   `val > mean + std_dev * threshold_multiplier`.
//! - `AnomalyDetector::calculate_health_score` uses two-sided
//!   `max |val - mean| / std_dev`, skips channels where `std_dev == 0.0`, and
//!   uses hardcoded `FATAL_LIMIT = 15.0`.
//! - Fixed baseline after the first `train_limit` readings; in stream mode,
//!   training happens on arrival of frame `train_limit` and that frame is
//!   scored immediately against the newly trained model.

/// Default number of bearing vibration channels in `silent-ear`.
pub const NUM_CHANNELS: usize = 8;

/// Default sampling rate (Hz) documented in `silent-ear`.
pub const DEFAULT_SAMPLE_RATE_HZ: f64 = 20_000.0;

/// Default anomaly threshold multiplier (`k`).
pub const DEFAULT_THRESHOLD: f64 = 3.0;

/// Default number of initial healthy readings used to train the baseline model.
pub const DEFAULT_TRAIN_LIMIT: usize = 500;

/// Hardcoded fatal Z-score ceiling inside upstream `calculate_health_score`.
pub const FATAL_LIMIT: f64 = 15.0;

/// Computes per-channel RMS for an interleaved `[sample][channel]` frame using
/// upstream's exact naive `sum += x * x` accumulation order (0 ULP parity).
///
/// Returns the number of sample rows processed (`interleaved.len() / num_channels`).
/// If `count == 0`, writes `0.0` to all channels in `out`.
pub fn calculate_rms_into(interleaved: &[f64], num_channels: usize, out: &mut [f64]) -> usize {
    assert!(num_channels > 0, "num_channels must be > 0");
    assert_eq!(out.len(), num_channels, "out length must match channels");
    assert_eq!(
        interleaved.len() % num_channels,
        0,
        "interleaved slice length must be divisible by num_channels"
    );

    let count = interleaved.len() / num_channels;
    if count == 0 {
        out.fill(0.0);
        return 0;
    }

    out.fill(0.0);
    for row in interleaved.chunks_exact(num_channels) {
        for (sum, &val) in out.iter_mut().zip(row.iter()) {
            *sum += val * val;
        }
    }

    let inv_count_denom = count as f64;
    for sum in out.iter_mut() {
        *sum = (*sum / inv_count_denom).sqrt();
    }
    count
}

/// Allocating convenience wrapper around [`calculate_rms_into`].
pub fn calculate_rms(interleaved: &[f64], num_channels: usize) -> Vec<f64> {
    let mut out = vec![0.0; num_channels];
    calculate_rms_into(interleaved, num_channels, &mut out);
    out
}

/// Zero-allocation fixed 8-channel naive RMS kernel with exact upstream op order.
pub fn calculate_rms_8ch(interleaved: &[f64], out: &mut [f64; NUM_CHANNELS]) -> usize {
    assert_eq!(
        interleaved.len() % NUM_CHANNELS,
        0,
        "interleaved slice length must be divisible by 8"
    );

    let count = interleaved.len() / NUM_CHANNELS;
    if count == 0 {
        *out = [0.0; NUM_CHANNELS];
        return 0;
    }

    let mut sum0 = 0.0_f64;
    let mut sum1 = 0.0_f64;
    let mut sum2 = 0.0_f64;
    let mut sum3 = 0.0_f64;
    let mut sum4 = 0.0_f64;
    let mut sum5 = 0.0_f64;
    let mut sum6 = 0.0_f64;
    let mut sum7 = 0.0_f64;

    for row in interleaved.chunks_exact(NUM_CHANNELS) {
        let v0 = row[0];
        let v1 = row[1];
        let v2 = row[2];
        let v3 = row[3];
        let v4 = row[4];
        let v5 = row[5];
        let v6 = row[6];
        let v7 = row[7];
        sum0 += v0 * v0;
        sum1 += v1 * v1;
        sum2 += v2 * v2;
        sum3 += v3 * v3;
        sum4 += v4 * v4;
        sum5 += v5 * v5;
        sum6 += v6 * v6;
        sum7 += v7 * v7;
    }

    let denom = count as f64;
    out[0] = (sum0 / denom).sqrt();
    out[1] = (sum1 / denom).sqrt();
    out[2] = (sum2 / denom).sqrt();
    out[3] = (sum3 / denom).sqrt();
    out[4] = (sum4 / denom).sqrt();
    out[5] = (sum5 / denom).sqrt();
    out[6] = (sum6 / denom).sqrt();
    out[7] = (sum7 / denom).sqrt();
    count
}

/// Computes naive RMS across a contiguous block of `[frame][sample][channel]`
/// samples, writing `[frame][channel]` into `out`.
///
/// Returns the number of frames processed.
pub fn calculate_rms_block_into(
    frames: &[f64],
    frame_len: usize,
    num_channels: usize,
    out: &mut [f64],
) -> usize {
    assert!(frame_len > 0, "frame_len must be > 0");
    assert!(num_channels > 0, "num_channels must be > 0");
    let frame_stride = frame_len * num_channels;
    assert_eq!(
        frames.len() % frame_stride,
        0,
        "frames length must be divisible by frame_len * num_channels"
    );
    let num_frames = frames.len() / frame_stride;
    assert_eq!(
        out.len(),
        num_frames * num_channels,
        "out length must equal num_frames * num_channels"
    );

    for (frame, dst) in frames
        .chunks_exact(frame_stride)
        .zip(out.chunks_exact_mut(num_channels))
    {
        calculate_rms_into(frame, num_channels, dst);
    }
    num_frames
}

/// Computes naive RMS across a contiguous block of 8-channel
/// `[frame][sample][8]` samples, writing `[frame][8]` into `out`.
///
/// Returns the number of frames processed.
pub fn calculate_rms_block_8ch(frames: &[f64], frame_len: usize, out: &mut [f64]) -> usize {
    assert!(frame_len > 0, "frame_len must be > 0");
    let frame_stride = frame_len * NUM_CHANNELS;
    assert_eq!(
        frames.len() % frame_stride,
        0,
        "frames length must be divisible by frame_len * 8"
    );
    let num_frames = frames.len() / frame_stride;
    assert_eq!(
        out.len(),
        num_frames * NUM_CHANNELS,
        "out length must equal num_frames * 8"
    );

    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            crate::rattle_bridge::rms_block_8ch(frames, num_frames, frame_len, out, true);
            return num_frames;
        }
        crate::rattle_bridge::Mode::Base => {
            crate::rattle_bridge::rms_block_8ch(frames, num_frames, frame_len, out, false);
            return num_frames;
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    for (frame, dst) in frames
        .chunks_exact(frame_stride)
        .zip(out.chunks_exact_mut(NUM_CHANNELS))
    {
        let dst_arr: &mut [f64; NUM_CHANNELS] =
            dst.try_into().expect("chunk_exact_mut guarantees len 8");
        calculate_rms_8ch(frame, dst_arr);
    }
    num_frames
}

/// Overflow- and underflow-safe scaled RMS (single-pass Hammarling/LAPACK
/// `dnrm2`-style dynamic rescaling).
///
/// Unlike upstream's naive `sum += x * x`, this kernel remains finite and
/// accurate for any finite IEEE-754 `f64` magnitude up to `f64::MAX` and down
/// to subnormals without intermediate square overflow or underflow.
///
/// Note: Because rescaling reorders operations relative to naive `sum += x*x`,
/// this variant intentionally targets Regime C (exact on zero, exact on single
/// unit impulse, finite/accurate across extreme ranges), while
/// [`calculate_rms_into`] / [`calculate_rms_8ch`] preserve 0 ULP parity with
/// upstream.
pub fn calculate_rms_scaled_into(
    interleaved: &[f64],
    num_channels: usize,
    out: &mut [f64],
) -> usize {
    assert!(num_channels > 0, "num_channels must be > 0");
    assert_eq!(out.len(), num_channels, "out length must match channels");
    assert_eq!(
        interleaved.len() % num_channels,
        0,
        "interleaved slice length must be divisible by num_channels"
    );

    let count = interleaved.len() / num_channels;
    if count == 0 {
        out.fill(0.0);
        return 0;
    }

    let mut scales = vec![0.0_f64; num_channels];
    let mut ssq = vec![1.0_f64; num_channels];

    for row in interleaved.chunks_exact(num_channels) {
        for c in 0..num_channels {
            let a = row[c].abs();
            if a == 0.0 {
                continue;
            }
            if scales[c] < a {
                let r = scales[c] / a;
                ssq[c] = 1.0 + ssq[c] * (r * r);
                scales[c] = a;
            } else {
                let r = a / scales[c];
                ssq[c] += r * r;
            }
        }
    }

    let denom = count as f64;
    for c in 0..num_channels {
        out[c] = if scales[c] == 0.0 {
            0.0
        } else {
            scales[c] * (ssq[c] / denom).sqrt()
        };
    }
    count
}

/// Allocating convenience wrapper around [`calculate_rms_scaled_into`].
pub fn calculate_rms_scaled(interleaved: &[f64], num_channels: usize) -> Vec<f64> {
    let mut out = vec![0.0; num_channels];
    calculate_rms_scaled_into(interleaved, num_channels, &mut out);
    out
}

/// Zero-allocation fixed 8-channel overflow-safe scaled RMS kernel.
pub fn calculate_rms_scaled_8ch(interleaved: &[f64], out: &mut [f64; NUM_CHANNELS]) -> usize {
    assert_eq!(
        interleaved.len() % NUM_CHANNELS,
        0,
        "interleaved slice length must be divisible by 8"
    );

    let count = interleaved.len() / NUM_CHANNELS;
    if count == 0 {
        *out = [0.0; NUM_CHANNELS];
        return 0;
    }

    // Bucket A 2-pass max-abs + branchless normalized sum-of-squares (overflow/underflow-safe).
    let mut scales = [0.0_f64; NUM_CHANNELS];
    for row in interleaved.chunks_exact(NUM_CHANNELS) {
        for c in 0..NUM_CHANNELS {
            let a = row[c].abs();
            if a > scales[c] {
                scales[c] = a;
            }
        }
    }
    let mut safe_scale = [1.0_f64; NUM_CHANNELS];
    for c in 0..NUM_CHANNELS {
        if scales[c] != 0.0 {
            safe_scale[c] = scales[c];
        }
    }
    let mut ssq = [0.0_f64; NUM_CHANNELS];
    for row in interleaved.chunks_exact(NUM_CHANNELS) {
        for c in 0..NUM_CHANNELS {
            let r = row[c] / safe_scale[c];
            ssq[c] += r * r;
        }
    }
    let denom = count as f64;
    for c in 0..NUM_CHANNELS {
        out[c] = if scales[c] == 0.0 {
            0.0
        } else {
            scales[c] * (ssq[c] / denom).sqrt()
        };
    }
    count
}

/// Computes overflow-safe scaled RMS across a contiguous block of 8-channel
/// `[frame][sample][8]` samples, writing `[frame][8]` into `out`.
pub fn calculate_rms_scaled_block_8ch(frames: &[f64], frame_len: usize, out: &mut [f64]) -> usize {
    assert!(frame_len > 0, "frame_len must be > 0");
    let frame_stride = frame_len * NUM_CHANNELS;
    assert_eq!(
        frames.len() % frame_stride,
        0,
        "frames length must be divisible by frame_len * 8"
    );
    let num_frames = frames.len() / frame_stride;
    assert_eq!(
        out.len(),
        num_frames * NUM_CHANNELS,
        "out length must equal num_frames * 8"
    );

    #[cfg(feature = "rattle")]
    match crate::rattle_bridge::Mode::active() {
        crate::rattle_bridge::Mode::Opt => {
            crate::rattle_bridge::rms_scaled_block_8ch(frames, num_frames, frame_len, out, true);
            return num_frames;
        }
        crate::rattle_bridge::Mode::Base => {
            crate::rattle_bridge::rms_scaled_block_8ch(frames, num_frames, frame_len, out, false);
            return num_frames;
        }
        crate::rattle_bridge::Mode::Rust => {}
    }

    for (frame, dst) in frames
        .chunks_exact(frame_stride)
        .zip(out.chunks_exact_mut(NUM_CHANNELS))
    {
        let dst_arr: &mut [f64; NUM_CHANNELS] =
            dst.try_into().expect("chunk_exact_mut guarantees len 8");
        calculate_rms_scaled_8ch(frame, dst_arr);
    }
    num_frames
}

/// Trains baseline `mean` and population `std_dev` from flat row-major
/// `[sample][channel]` data using upstream's exact two-pass summation order.
///
/// If `num_samples == 0`, returns `false` without mutating outputs.
pub fn detector_train_flat_into(
    flat_data: &[f64],
    num_samples: usize,
    num_channels: usize,
    out_mean: &mut [f64],
    out_std_dev: &mut [f64],
) -> bool {
    if num_samples == 0 {
        return false;
    }
    assert!(num_channels > 0, "num_channels must be > 0");
    assert_eq!(flat_data.len(), num_samples * num_channels);
    assert_eq!(out_mean.len(), num_channels);
    assert_eq!(out_std_dev.len(), num_channels);

    #[cfg(feature = "rattle")]
    if num_channels == NUM_CHANNELS {
        match crate::rattle_bridge::Mode::active() {
            crate::rattle_bridge::Mode::Opt => {
                crate::rattle_bridge::detector_train_8ch(
                    flat_data,
                    num_samples,
                    out_mean,
                    out_std_dev,
                    true,
                );
                return true;
            }
            crate::rattle_bridge::Mode::Base => {
                crate::rattle_bridge::detector_train_8ch(
                    flat_data,
                    num_samples,
                    out_mean,
                    out_std_dev,
                    false,
                );
                return true;
            }
            crate::rattle_bridge::Mode::Rust => {}
        }
    }

    let denom = num_samples as f64;

    out_mean.fill(0.0);
    for sample in flat_data.chunks_exact(num_channels) {
        for (sum, &val) in out_mean.iter_mut().zip(sample.iter()) {
            *sum += val;
        }
    }
    for sum in out_mean.iter_mut() {
        *sum /= denom;
    }

    out_std_dev.fill(0.0);
    for sample in flat_data.chunks_exact(num_channels) {
        for ((sq_sum, &mean), &val) in out_std_dev
            .iter_mut()
            .zip(out_mean.iter())
            .zip(sample.iter())
        {
            let diff = val - mean;
            *sq_sum += diff * diff;
        }
    }
    for sq_sum in out_std_dev.iter_mut() {
        *sq_sum = (*sq_sum / denom).sqrt();
    }

    true
}

/// Evaluates upstream's upper-only strict inequality anomaly flag per channel
/// (`val > mean + std_dev * threshold_multiplier`) into `out` as `0`/`1`.
pub fn detector_is_anomaly_u8_into(
    sample: &[f64],
    mean: &[f64],
    std_dev: &[f64],
    threshold_multiplier: f64,
    is_trained: bool,
    out: &mut [u8],
) {
    assert_eq!(out.len(), sample.len());
    if !is_trained {
        out.fill(0);
        return;
    }
    assert!(mean.len() >= sample.len());
    assert!(std_dev.len() >= sample.len());

    for i in 0..sample.len() {
        let limit = mean[i] + (std_dev[i] * threshold_multiplier);
        out[i] = u8::from(sample[i] > limit);
    }
}

/// Evaluates upstream's piecewise-linear health score in `[0.0, 1.0]`.
///
/// Uses two-sided `max |val - mean| / std_dev`, skips channels with
/// `std_dev == 0.0`, and uses hardcoded [`FATAL_LIMIT`] (`15.0`).
pub fn detector_health_score(
    sample: &[f64],
    mean: &[f64],
    std_dev: &[f64],
    threshold_multiplier: f64,
    is_trained: bool,
) -> f64 {
    if !is_trained {
        return 1.0;
    }
    assert!(mean.len() >= sample.len());
    assert!(std_dev.len() >= sample.len());

    let mut max_z_score = 0.0_f64;
    for (i, &val) in sample.iter().enumerate() {
        if std_dev[i] == 0.0 {
            continue;
        }
        let z = (val - mean[i]).abs() / std_dev[i];
        if z > max_z_score {
            max_z_score = z;
        }
    }

    let threshold = threshold_multiplier;
    let fatal_limit = FATAL_LIMIT;

    if max_z_score <= threshold {
        1.0
    } else if max_z_score >= fatal_limit {
        0.0
    } else {
        1.0 - ((max_z_score - threshold) / (fatal_limit - threshold))
    }
}

/// Zero-allocation batch inference kernel for anomaly flags and health scores.
#[allow(clippy::too_many_arguments)]
pub fn detector_infer_batch_into(
    readings: &[f64],
    num_channels: usize,
    mean: &[f64],
    std_dev: &[f64],
    thresholds: &[f64],
    is_trained: bool,
    out_health: &mut [f64],
    out_anomalies: &mut [u8],
) {
    assert!(num_channels > 0, "num_channels must be > 0");
    assert_eq!(readings.len() % num_channels, 0);
    let num_frames = readings.len() / num_channels;
    assert_eq!(thresholds.len(), num_frames);
    assert_eq!(out_health.len(), num_frames);
    assert_eq!(out_anomalies.len(), readings.len());

    if !is_trained {
        out_anomalies.fill(0);
        out_health.fill(1.0);
        return;
    }

    #[cfg(feature = "rattle")]
    if num_channels == NUM_CHANNELS {
        match crate::rattle_bridge::Mode::active() {
            crate::rattle_bridge::Mode::Opt => {
                crate::rattle_bridge::detector_infer_batch_8ch(
                    readings,
                    num_frames,
                    mean,
                    std_dev,
                    thresholds,
                    out_health,
                    out_anomalies,
                    true,
                );
                return;
            }
            crate::rattle_bridge::Mode::Base => {
                crate::rattle_bridge::detector_infer_batch_8ch(
                    readings,
                    num_frames,
                    mean,
                    std_dev,
                    thresholds,
                    out_health,
                    out_anomalies,
                    false,
                );
                return;
            }
            crate::rattle_bridge::Mode::Rust => {}
        }
    }

    if num_channels == NUM_CHANNELS {
        let m: [f64; 8] = mean[..8].try_into().unwrap();
        let sd: [f64; 8] = std_dev[..8].try_into().unwrap();
        let mut nz = [false; 8];
        let mut safe_sd = [1.0_f64; 8];
        for c in 0..8 {
            if sd[c] != 0.0 {
                nz[c] = true;
                safe_sd[c] = sd[c];
            }
        }
        for (idx, ((row, anom), &thresh)) in readings
            .chunks_exact(8)
            .zip(out_anomalies.chunks_exact_mut(8))
            .zip(thresholds.iter())
            .enumerate()
        {
            let mut max_z = 0.0_f64;
            for c in 0..8 {
                let val = row[c];
                let limit = m[c] + sd[c] * thresh;
                anom[c] = u8::from(val > limit);
                let z = (val - m[c]).abs() / safe_sd[c];
                if nz[c] && z > max_z {
                    max_z = z;
                }
            }
            out_health[idx] = if max_z <= thresh {
                1.0
            } else if max_z >= FATAL_LIMIT {
                0.0
            } else {
                1.0 - ((max_z - thresh) / (FATAL_LIMIT - thresh))
            };
        }
        return;
    }

    for idx in 0..num_frames {
        let off = idx * num_channels;
        let sample = &readings[off..off + num_channels];
        let threshold = thresholds[idx];
        detector_is_anomaly_u8_into(
            sample,
            mean,
            std_dev,
            threshold,
            is_trained,
            &mut out_anomalies[off..off + num_channels],
        );
        out_health[idx] = detector_health_score(sample, mean, std_dev, threshold, is_trained);
    }
}

/// Statistical baseline anomaly detector ported directly from `silent-ear`.
#[derive(Debug, Clone)]
pub struct AnomalyDetector {
    pub mean: Vec<f64>,
    pub std_dev: Vec<f64>,
    pub threshold_multiplier: f64,
    pub is_trained: bool,
}

impl AnomalyDetector {
    pub fn new(threshold_multiplier: f64) -> Self {
        Self {
            mean: Vec::new(),
            std_dev: Vec::new(),
            threshold_multiplier,
            is_trained: false,
        }
    }

    /// Trains baseline `mean` and population `std_dev` from nested slices.
    pub fn train(&mut self, healthy_data: &[Vec<f64>]) {
        if healthy_data.is_empty() {
            return;
        }

        let num_features = healthy_data[0].len();
        let num_samples = healthy_data.len() as f64;

        let mut sums = vec![0.0_f64; num_features];
        for sample in healthy_data {
            for (i, &val) in sample.iter().enumerate() {
                sums[i] += val;
            }
        }

        let mean: Vec<f64> = sums.iter().map(|s| s / num_samples).collect();

        let mut sum_squared_diffs = vec![0.0_f64; num_features];
        for sample in healthy_data {
            for (i, &val) in sample.iter().enumerate() {
                let diff = val - mean[i];
                sum_squared_diffs[i] += diff * diff;
            }
        }

        let std_dev: Vec<f64> = sum_squared_diffs
            .iter()
            .map(|s| (s / num_samples).sqrt())
            .collect();

        self.mean = mean;
        self.std_dev = std_dev;
        self.is_trained = true;
    }

    /// Trains baseline `mean` and population `std_dev` from flat row-major
    /// `[sample][channel]` data.
    pub fn train_flat(&mut self, flat_data: &[f64], num_samples: usize, num_channels: usize) {
        if num_samples == 0 {
            return;
        }
        self.mean.resize(num_channels, 0.0);
        self.std_dev.resize(num_channels, 0.0);
        if detector_train_flat_into(
            flat_data,
            num_samples,
            num_channels,
            &mut self.mean,
            &mut self.std_dev,
        ) {
            self.is_trained = true;
        }
    }

    pub fn set_threshold(&mut self, new_threshold: f64) {
        self.threshold_multiplier = new_threshold;
    }

    /// Checks whether each channel exceeds `mean + std_dev * threshold_multiplier`.
    pub fn is_anomaly(&self, sample: &[f64]) -> Vec<bool> {
        if !self.is_trained {
            return vec![false; sample.len()];
        }

        sample
            .iter()
            .enumerate()
            .map(|(i, &val)| {
                let limit = self.mean[i] + (self.std_dev[i] * self.threshold_multiplier);
                val > limit
            })
            .collect()
    }

    /// Writes `0`/`1` anomaly flags into `out` with zero heap allocation.
    pub fn is_anomaly_u8_into(&self, sample: &[f64], out: &mut [u8]) {
        detector_is_anomaly_u8_into(
            sample,
            &self.mean,
            &self.std_dev,
            self.threshold_multiplier,
            self.is_trained,
            out,
        );
    }

    /// Calculates upstream's unified health score in `[0.0, 1.0]`.
    pub fn calculate_health_score(&self, sample: &[f64]) -> f64 {
        detector_health_score(
            sample,
            &self.mean,
            &self.std_dev,
            self.threshold_multiplier,
            self.is_trained,
        )
    }

    /// Runs upstream's exact `ProcessingEngine` schedule over a flat
    /// `[frame][channel]` reading stream, writing `health` and `anomalies`
    /// (`0`/`1`) into caller-supplied slices.
    pub fn run_stream_into(
        &mut self,
        readings: &[f64],
        num_channels: usize,
        train_limit: usize,
        thresholds: &[f64],
        out_health: &mut [f64],
        out_anomalies: &mut [u8],
    ) {
        assert!(num_channels > 0, "num_channels must be > 0");
        assert_eq!(readings.len() % num_channels, 0);
        let num_frames = readings.len() / num_channels;
        assert_eq!(thresholds.len(), num_frames);
        assert_eq!(out_health.len(), num_frames);
        assert_eq!(out_anomalies.len(), readings.len());

        for idx in 0..num_frames {
            self.set_threshold(thresholds[idx]);
            if idx == train_limit {
                self.train_flat(
                    &readings[..train_limit * num_channels],
                    train_limit,
                    num_channels,
                );
            }
            let off = idx * num_channels;
            let sample = &readings[off..off + num_channels];
            self.is_anomaly_u8_into(sample, &mut out_anomalies[off..off + num_channels]);
            out_health[idx] = self.calculate_health_score(sample);
        }
    }

    /// Writes `[mean[0..num_channels], std_dev[0..num_channels]]` into `out`,
    /// or all zeros when untrained.
    pub fn write_model_into(&self, num_channels: usize, out: &mut [f64]) {
        assert_eq!(out.len(), num_channels * 2);
        if self.is_trained {
            out[..num_channels].copy_from_slice(&self.mean[..num_channels]);
            out[num_channels..].copy_from_slice(&self.std_dev[..num_channels]);
        } else {
            out.fill(0.0);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rms_empty_and_impulse() {
        let mut out = [99.0_f64; NUM_CHANNELS];
        assert_eq!(calculate_rms_8ch(&[], &mut out), 0);
        assert_eq!(out, [0.0; NUM_CHANNELS]);

        let mut frame = vec![0.0_f64; 256 * NUM_CHANNELS];
        frame[3] = 1.0;
        assert_eq!(calculate_rms_8ch(&frame, &mut out), 256);
        assert_eq!(out[3], 0.0625);
        for (c, &v) in out.iter().enumerate() {
            if c != 3 {
                assert_eq!(v, 0.0);
            }
        }
    }

    #[test]
    fn scaled_rms_handles_overflow_and_underflow_ranges() {
        let frame_len = 256;
        let mut frame = vec![0.0_f64; frame_len * NUM_CHANNELS];
        let scales: [f64; NUM_CHANNELS] = [
            0.0,
            1e-308,
            1e-160,
            1.0,
            1e150,
            1e200,
            f64::MAX / 2.0,
            f64::MIN_POSITIVE,
        ];
        for s in 0..frame_len {
            let sign = if s % 2 == 0 { 1.0 } else { -1.0 };
            for c in 0..NUM_CHANNELS {
                frame[s * NUM_CHANNELS + c] = sign * scales[c];
            }
        }

        let mut naive = [0.0_f64; NUM_CHANNELS];
        let mut scaled = [0.0_f64; NUM_CHANNELS];
        calculate_rms_8ch(&frame, &mut naive);
        calculate_rms_scaled_8ch(&frame, &mut scaled);

        // Confirm naive overflows on 1e200 and f64::MAX / 2.0, underflows on 1e-308,
        // and suffers subnormal precision loss on 1e-160.
        assert!(naive[5].is_infinite());
        assert!(naive[6].is_infinite());
        assert_eq!(naive[1], 0.0);
        assert!((naive[2] - 1e-160).abs() / 1e-160 > 1e-6);

        // Scaled RMS remains exact/finite everywhere.
        assert_eq!(scaled[0], 0.0);
        for (c, &expected) in scales.iter().enumerate().skip(1) {
            assert!(scaled[c].is_finite(), "ch {c} must be finite");
            assert!(scaled[c] > 0.0, "ch {c} must stay positive");
            let rel_err = (scaled[c] - expected).abs() / expected;
            assert!(rel_err < 1e-14, "ch {c} rel_err={rel_err}");
        }
    }

    #[test]
    fn scaled_rms_matches_naive_on_normal_vibration() {
        let frame_len = 256;
        let mut frame = vec![0.0_f64; frame_len * NUM_CHANNELS];
        for s in 0..frame_len {
            for c in 0..NUM_CHANNELS {
                frame[s * NUM_CHANNELS + c] = ((s as f64) * 0.13 + (c as f64) * 0.7).sin() * 0.5;
            }
        }
        let mut naive = [0.0_f64; NUM_CHANNELS];
        let mut scaled = [0.0_f64; NUM_CHANNELS];
        calculate_rms_8ch(&frame, &mut naive);
        calculate_rms_scaled_8ch(&frame, &mut scaled);
        for c in 0..NUM_CHANNELS {
            let rel_err = (scaled[c] - naive[c]).abs() / naive[c].max(1e-30);
            assert!(rel_err < 1e-14, "ch {c} rel_err={rel_err}");
        }
    }

    #[test]
    fn detector_edge_cases_match_upstream() {
        let mut empty = AnomalyDetector::new(DEFAULT_THRESHOLD);
        empty.train(&[]);
        assert!(!empty.is_trained);
        assert_eq!(
            empty.is_anomaly(&[1.0; NUM_CHANNELS]),
            vec![false; NUM_CHANNELS]
        );
        assert_eq!(empty.calculate_health_score(&[1.0; NUM_CHANNELS]), 1.0);

        let mut single = AnomalyDetector::new(DEFAULT_THRESHOLD);
        single.train(&[vec![0.5; NUM_CHANNELS]]);
        assert!(single.is_trained);
        assert_eq!(single.std_dev, vec![0.0; NUM_CHANNELS]);
        assert_eq!(single.calculate_health_score(&[99.0; NUM_CHANNELS]), 1.0);
        assert_eq!(
            single.is_anomaly(&[0.5; NUM_CHANNELS]),
            vec![false; NUM_CHANNELS]
        );
        assert_eq!(
            single.is_anomaly(&[0.500001; NUM_CHANNELS]),
            vec![true; NUM_CHANNELS]
        );
    }
}
