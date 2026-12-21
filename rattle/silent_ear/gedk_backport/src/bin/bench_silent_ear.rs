//! Pinned single-core baseline benchmark for `silent_ear_gedk`.
//!
//! Run with:
//! `taskset -c 0 cargo run --offline --release --bin bench_silent_ear`

use std::f64::consts::TAU;
use std::hint::black_box;
use std::time::Instant;

use silent_ear_gedk::dsp::{
    AnomalyDetector, DEFAULT_SAMPLE_RATE_HZ, DEFAULT_THRESHOLD, DEFAULT_TRAIN_LIMIT, NUM_CHANNELS,
    calculate_rms_block_8ch, calculate_rms_scaled_block_8ch, detector_infer_batch_into,
    detector_train_flat_into,
};

const WARMUP_ROUNDS: usize = 5;
const MEASURED_ROUNDS: usize = 41;

const RMS_FRAMES: usize = 256;
const RMS_FRAME_LEN: usize = 256;
const RMS_TRAIN_LIMIT: usize = 128;

const DET_FRAMES: usize = 65_536;
const DET_TRAIN_LIMIT: usize = DEFAULT_TRAIN_LIMIT;

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn next_f64_unit(&mut self) -> f64 {
        ((self.next_u64() >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
    }

    fn next_f64_bipolar(&mut self) -> f64 {
        self.next_f64_unit() * 2.0 - 1.0
    }
}

fn gen_rms_block(frames: usize, frame_len: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    let freqs = [95.0, 110.0, 132.5, 162.2, 107.4, 141.2, 162.2, 214.8];
    let mut buf = vec![0.0_f64; frames * frame_len * NUM_CHANNELS];
    for f in 0..frames {
        let base_f = f * frame_len * NUM_CHANNELS;
        let progress = if f >= RMS_TRAIN_LIMIT {
            (f - RMS_TRAIN_LIMIT) as f64 / (frames - RMS_TRAIN_LIMIT) as f64
        } else {
            0.0
        };
        for s in 0..frame_len {
            let t = ((f * frame_len + s) as f64) / DEFAULT_SAMPLE_RATE_HZ;
            let row = base_f + s * NUM_CHANNELS;
            for c in 0..NUM_CHANNELS {
                let tone = 0.09 * (TAU * freqs[c] * t).sin();
                let noise = 0.04 * rng.next_f64_bipolar();
                let drift = if c >= 6 { progress * 0.5 } else { 0.0 };
                buf[row + c] = tone + noise + drift;
            }
        }
    }
    buf
}

fn gen_detector_stream(frames: usize, train_limit: usize, seed: u64) -> Vec<f64> {
    let mut rng = SplitMix64(seed);
    let mut buf = vec![0.0_f64; frames * NUM_CHANNELS];
    for i in 0..frames {
        let drift = if i < train_limit {
            0.0
        } else {
            let p = (i - train_limit) as f64 / (frames - train_limit) as f64;
            p * p
        };
        let row = i * NUM_CHANNELS;
        for c in 0..NUM_CHANNELS {
            let base = 0.1 + 0.015 * (c as f64);
            let noise = 0.008 * rng.next_f64_bipolar();
            let fault = if c >= 6 { drift * 0.28 } else { drift * 0.025 };
            buf[row + c] = base + noise + fault;
        }
    }
    buf
}

struct Stats {
    min_ns: u64,
    median_ns: u64,
    p99_ns: u64,
    max_ns: u64,
}

fn summarize(samples: &mut [u64]) -> Stats {
    samples.sort_unstable();
    let n = samples.len();
    let min_ns = samples[0];
    let max_ns = samples[n - 1];
    let median_ns = samples[n / 2];
    let p99_idx = ((n - 1) * 99) / 100;
    let p99_ns = samples[p99_idx];
    Stats {
        min_ns,
        median_ns,
        p99_ns,
        max_ns,
    }
}

fn bench<F: FnMut()>(name: &str, units: usize, unit_label: &str, mut f: F) {
    for _ in 0..WARMUP_ROUNDS {
        f();
    }
    let mut times = Vec::with_capacity(MEASURED_ROUNDS);
    for _ in 0..MEASURED_ROUNDS {
        let t0 = Instant::now();
        f();
        times.push(t0.elapsed().as_nanos() as u64);
    }
    let s = summarize(&mut times);
    let med_us = s.median_ns as f64 / 1_000.0;
    let p99_us = s.p99_ns as f64 / 1_000.0;
    let min_us = s.min_ns as f64 / 1_000.0;
    let max_us = s.max_ns as f64 / 1_000.0;
    let ns_per_unit = s.median_ns as f64 / units as f64;
    let munits_per_s = (units as f64 / (s.median_ns as f64 * 1e-9)) / 1e6;
    println!(
        "{name:<24} rounds={MEASURED_ROUNDS} min={min_us:8.2}us med={med_us:8.2}us p99={p99_us:8.2}us max={max_us:8.2}us | {ns_per_unit:6.3} ns/{unit_label} | {munits_per_s:8.2} M{unit_label}/s"
    );
}

fn main() {
    let rms_input = gen_rms_block(RMS_FRAMES, RMS_FRAME_LEN, 0x511e_7ea2_2026_0607);
    let mut rms_out = vec![0.0_f64; RMS_FRAMES * NUM_CHANNELS];
    let mut rms_scaled_out = vec![0.0_f64; RMS_FRAMES * NUM_CHANNELS];
    let rms_total_samples = rms_input.len();

    let det_input = gen_detector_stream(DET_FRAMES, DET_TRAIN_LIMIT, 0x511e_7ea2_2026_0708);
    let det_thresholds = vec![DEFAULT_THRESHOLD; DET_FRAMES];
    let mut det_mean = [0.0_f64; NUM_CHANNELS];
    let mut det_std = [0.0_f64; NUM_CHANNELS];
    let mut det_health = vec![0.0_f64; DET_FRAMES];
    let mut det_anom = vec![0_u8; DET_FRAMES * NUM_CHANNELS];

    let e2e_thresholds = vec![DEFAULT_THRESHOLD; RMS_FRAMES];
    let mut e2e_health = vec![0.0_f64; RMS_FRAMES];
    let mut e2e_anom = vec![0_u8; RMS_FRAMES * NUM_CHANNELS];
    let mut e2e_det = AnomalyDetector::new(DEFAULT_THRESHOLD);
    e2e_det.mean.resize(NUM_CHANNELS, 0.0);
    e2e_det.std_dev.resize(NUM_CHANNELS, 0.0);

    // Pre-train baseline for standalone inference benchmark.
    detector_train_flat_into(
        &det_input[..DET_TRAIN_LIMIT * NUM_CHANNELS],
        DET_TRAIN_LIMIT,
        NUM_CHANNELS,
        &mut det_mean,
        &mut det_std,
    );

    println!(
        "silent_ear_gedk pinned baseline (warmup={WARMUP_ROUNDS}, rounds={MEASURED_ROUNDS}, ch={NUM_CHANNELS})"
    );
    bench("rms_block_8ch_naive", rms_total_samples, "smp", || {
        let n = calculate_rms_block_8ch(black_box(&rms_input), RMS_FRAME_LEN, &mut rms_out);
        black_box((n, rms_out[0], rms_out[rms_out.len() - 1]));
    });

    bench("rms_block_8ch_scaled", rms_total_samples, "smp", || {
        let n = calculate_rms_scaled_block_8ch(
            black_box(&rms_input),
            RMS_FRAME_LEN,
            &mut rms_scaled_out,
        );
        black_box((
            n,
            rms_scaled_out[0],
            rms_scaled_out[rms_scaled_out.len() - 1],
        ));
    });

    bench(
        "detector_train_500",
        DET_TRAIN_LIMIT * NUM_CHANNELS,
        "smp",
        || {
            let ok = detector_train_flat_into(
                black_box(&det_input[..DET_TRAIN_LIMIT * NUM_CHANNELS]),
                DET_TRAIN_LIMIT,
                NUM_CHANNELS,
                &mut det_mean,
                &mut det_std,
            );
            black_box((ok, det_mean[0], det_std[0]));
        },
    );

    bench("detector_infer_65536", DET_FRAMES, "frm", || {
        detector_infer_batch_into(
            black_box(&det_input),
            NUM_CHANNELS,
            black_box(&det_mean),
            black_box(&det_std),
            black_box(&det_thresholds),
            true,
            &mut det_health,
            &mut det_anom,
        );
        black_box((
            det_health[0],
            det_health[DET_FRAMES - 1],
            det_anom[DET_FRAMES * NUM_CHANNELS - 1],
        ));
    });

    bench("e2e_rms_plus_detector", rms_total_samples, "smp", || {
        calculate_rms_block_8ch(black_box(&rms_input), RMS_FRAME_LEN, &mut rms_out);
        e2e_det.is_trained = false;
        e2e_det.set_threshold(DEFAULT_THRESHOLD);
        e2e_det.run_stream_into(
            &rms_out,
            NUM_CHANNELS,
            RMS_TRAIN_LIMIT,
            &e2e_thresholds,
            &mut e2e_health,
            &mut e2e_anom,
        );
        black_box((
            e2e_health[0],
            e2e_health[RMS_FRAMES - 1],
            e2e_anom[RMS_FRAMES * NUM_CHANNELS - 1],
        ));
    });
}
