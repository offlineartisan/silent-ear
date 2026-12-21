//! Bit-exact (0 ULP) parity tests against all 7 frozen Stage 1 oracle cases
//! (23 golden binary files) under `dsp_flow/silent_ear/oracle/`.

use std::fs;
use std::path::PathBuf;

use gedk::prelude::Render;
use silent_ear_gedk::dsp::{
    AnomalyDetector, DEFAULT_THRESHOLD, NUM_CHANNELS, calculate_rms_block_8ch,
    calculate_rms_block_into, calculate_rms_scaled_block_8ch,
};
use silent_ear_gedk::ui::SilentEarView;

fn oracle_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .parent()
        .expect("silent_ear dir")
        .join("oracle")
}

fn read_f64_bin(rel: &str) -> Vec<f64> {
    let path = oracle_root().join(rel);
    let bytes = fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    assert_eq!(
        bytes.len() % 8,
        0,
        "byte length must be multiple of 8 for {}",
        path.display()
    );
    bytes
        .chunks_exact(8)
        .map(|c| f64::from_le_bytes(c.try_into().unwrap()))
        .collect()
}

fn read_u8_bin(rel: &str) -> Vec<u8> {
    let path = oracle_root().join(rel);
    fs::read(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()))
}

struct F64Parity {
    max_ulp: u64,
}

fn ulp_distance(a: f64, b: f64) -> u64 {
    if a.to_bits() == b.to_bits() {
        return 0;
    }
    let ai = a.to_bits() as i64;
    let bi = b.to_bits() as i64;
    let a_ord = if ai < 0 { i64::MIN - ai } else { ai };
    let b_ord = if bi < 0 { i64::MIN - bi } else { bi };
    (a_ord as i128 - b_ord as i128).unsigned_abs() as u64
}

fn assert_f64_parity(label: &str, actual: &[f64], expected: &[f64]) -> F64Parity {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    let mut max_abs = 0.0_f64;
    let mut max_ulp = 0_u64;
    let mut nan_count = 0_usize;
    let mut inf_count = 0_usize;

    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        if a.is_nan() {
            nan_count += 1;
        } else if a.is_infinite() {
            inf_count += 1;
        }
        let abs = (a - e).abs();
        if abs > max_abs {
            max_abs = abs;
        }
        let ulp = ulp_distance(a, e);
        if ulp > max_ulp {
            max_ulp = ulp;
        }
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{label}[{i}]: got {a:.17e} (0x{:016x}), expected {e:.17e} (0x{:016x}), ulp={ulp}",
            a.to_bits(),
            e.to_bits()
        );
    }

    assert_eq!(nan_count, 0, "{label}: NaN produced");
    assert_eq!(inf_count, 0, "{label}: Inf produced");
    assert_eq!(max_abs, 0.0, "{label}: max_abs={max_abs:e}");
    assert_eq!(max_ulp, 0, "{label}: max_ulp={max_ulp}");

    println!(
        "PARITY {label:<42} n={:<7} max_abs={max_abs:.3e} max_ulp={max_ulp} nan={nan_count} inf={inf_count}",
        actual.len()
    );

    F64Parity { max_ulp }
}

fn assert_u8_parity(label: &str, actual: &[u8], expected: &[u8]) {
    assert_eq!(actual.len(), expected.len(), "{label}: length mismatch");
    for (i, (&a, &e)) in actual.iter().zip(expected.iter()).enumerate() {
        assert_eq!(a, e, "{label}[{i}]: got {a}, expected {e}");
    }
    println!("PARITY {label:<42} n={:<7} mismatches=0", actual.len());
}

fn verify_rms_and_detector_case(
    name: &str,
    frames: usize,
    frame_len: usize,
    train_limit: usize,
) -> usize {
    let input = read_f64_bin(&format!("inputs/{name}.f64.bin"));
    assert_eq!(input.len(), frames * frame_len * NUM_CHANNELS);

    let exp_rms = read_f64_bin(&format!("golden/{name}.f64.bin"));
    let exp_model = read_f64_bin(&format!("golden/{name}_model.f64.bin"));
    let exp_health = read_f64_bin(&format!("golden/{name}_health.f64.bin"));
    let exp_anomalies = read_u8_bin(&format!("golden/{name}_anomalies.u8.bin"));

    let mut rms_8ch = vec![0.0_f64; frames * NUM_CHANNELS];
    assert_eq!(
        calculate_rms_block_8ch(&input, frame_len, &mut rms_8ch),
        frames
    );
    let mut rms_gen = vec![0.0_f64; frames * NUM_CHANNELS];
    assert_eq!(
        calculate_rms_block_into(&input, frame_len, NUM_CHANNELS, &mut rms_gen),
        frames
    );
    let p_rms = assert_f64_parity(&format!("{name}.rms"), &rms_8ch, &exp_rms);
    assert_eq!(p_rms.max_ulp, 0);
    assert_f64_parity(&format!("{name}.rms_generic"), &rms_gen, &exp_rms);

    let thresholds = vec![DEFAULT_THRESHOLD; frames];
    let mut health = vec![0.0_f64; frames];
    let mut anomalies = vec![0_u8; frames * NUM_CHANNELS];
    let mut model = vec![0.0_f64; NUM_CHANNELS * 2];

    let mut det = AnomalyDetector::new(DEFAULT_THRESHOLD);
    det.run_stream_into(
        &rms_8ch,
        NUM_CHANNELS,
        train_limit,
        &thresholds,
        &mut health,
        &mut anomalies,
    );
    det.write_model_into(NUM_CHANNELS, &mut model);

    assert_f64_parity(&format!("{name}.model"), &model, &exp_model);
    assert_f64_parity(&format!("{name}.health"), &health, &exp_health);
    assert_u8_parity(&format!("{name}.anomalies"), &anomalies, &exp_anomalies);
    4
}

fn verify_detector_only_case(
    name: &str,
    frames: usize,
    train_limit: usize,
    thresholds: &[f64],
) -> usize {
    let input = read_f64_bin(&format!("inputs/{name}.f64.bin"));
    assert_eq!(input.len(), frames * NUM_CHANNELS);
    assert_eq!(thresholds.len(), frames);

    let exp_model = read_f64_bin(&format!("golden/{name}_model.f64.bin"));
    let exp_health = read_f64_bin(&format!("golden/{name}_health.f64.bin"));
    let exp_anomalies = read_u8_bin(&format!("golden/{name}_anomalies.u8.bin"));

    let mut health = vec![0.0_f64; frames];
    let mut anomalies = vec![0_u8; frames * NUM_CHANNELS];
    let mut model = vec![0.0_f64; NUM_CHANNELS * 2];

    let mut det = AnomalyDetector::new(thresholds[0]);
    det.run_stream_into(
        &input,
        NUM_CHANNELS,
        train_limit,
        thresholds,
        &mut health,
        &mut anomalies,
    );
    det.write_model_into(NUM_CHANNELS, &mut model);

    assert_f64_parity(&format!("{name}.model"), &model, &exp_model);
    assert_f64_parity(&format!("{name}.health"), &health, &exp_health);
    assert_u8_parity(&format!("{name}.anomalies"), &anomalies, &exp_anomalies);
    3
}

#[test]
fn oracle_parity_rms_vibration_multiframe() {
    let verified = verify_rms_and_detector_case("rms_vibration_multiframe", 128, 256, 64);
    assert_eq!(verified, 4);
}

#[test]
fn oracle_parity_rms_silence() {
    let verified = verify_rms_and_detector_case("rms_silence", 64, 256, 32);
    assert_eq!(verified, 4);
}

#[test]
fn oracle_parity_rms_impulse() {
    let verified = verify_rms_and_detector_case("rms_impulse", 16, 256, 8);
    assert_eq!(verified, 4);
}

#[test]
fn oracle_parity_rms_extreme() {
    let frames = 32;
    let frame_len = 256;
    let input = read_f64_bin("inputs/rms_extreme.f64.bin");
    let exp_rms = read_f64_bin("golden/rms_extreme.f64.bin");

    let mut rms_8ch = vec![0.0_f64; frames * NUM_CHANNELS];
    assert_eq!(
        calculate_rms_block_8ch(&input, frame_len, &mut rms_8ch),
        frames
    );
    let mut rms_gen = vec![0.0_f64; frames * NUM_CHANNELS];
    assert_eq!(
        calculate_rms_block_into(&input, frame_len, NUM_CHANNELS, &mut rms_gen),
        frames
    );
    assert_f64_parity("rms_extreme.rms", &rms_8ch, &exp_rms);
    assert_f64_parity("rms_extreme.rms_generic", &rms_gen, &exp_rms);

    // Also verify overflow-safe scaled RMS stays finite and non-negative on rms_extreme.
    let mut rms_scaled = vec![0.0_f64; frames * NUM_CHANNELS];
    assert_eq!(
        calculate_rms_scaled_block_8ch(&input, frame_len, &mut rms_scaled),
        frames
    );
    assert!(rms_scaled.iter().all(|&v| v.is_finite() && v >= 0.0));
}

#[test]
fn oracle_parity_detector_extremes() {
    let thresholds = read_f64_bin("inputs/detector_extremes_thresholds.f64.bin");
    let verified = verify_detector_only_case("detector_extremes", 256, 64, &thresholds);
    assert_eq!(verified, 3);
}

#[test]
fn oracle_parity_rms_long_horizon() {
    let verified = verify_rms_and_detector_case("rms_long_horizon", 256, 256, 128);
    assert_eq!(verified, 4);
}

#[test]
fn oracle_parity_detector_long_horizon() {
    let thresholds = vec![DEFAULT_THRESHOLD; 65_536];
    let verified = verify_detector_only_case("detector_long_horizon", 65_536, 500, &thresholds);
    assert_eq!(verified, 3);
}

#[test]
fn oracle_golden_file_count_is_complete() {
    let golden_dir = oracle_root().join("golden");
    let count = fs::read_dir(&golden_dir)
        .expect("read golden dir")
        .filter_map(|e| e.ok())
        .filter(|e| e.path().is_file())
        .count();
    assert_eq!(count, 23, "expected 23 frozen golden files across 7 cases");
}

#[test]
fn detector_nested_vec_train_matches_oracle_model() {
    let input = read_f64_bin("inputs/detector_extremes.f64.bin");
    let exp_model = read_f64_bin("golden/detector_extremes_model.f64.bin");
    let rows: Vec<Vec<f64>> = input[..64 * NUM_CHANNELS]
        .chunks_exact(NUM_CHANNELS)
        .map(|c| c.to_vec())
        .collect();
    let mut det = AnomalyDetector::new(DEFAULT_THRESHOLD);
    det.train(&rows);
    let mut model = vec![0.0_f64; NUM_CHANNELS * 2];
    det.write_model_into(NUM_CHANNELS, &mut model);
    assert_f64_parity("detector_extremes.model_vec_train", &model, &exp_model);
}

#[test]
fn view_implements_render() {
    fn assert_render<T: Render>() {}
    assert_render::<SilentEarView>();
    let v = SilentEarView::default();
    assert_eq!(v.backend, "rust");
    assert_eq!(v.channels, NUM_CHANNELS);
}
