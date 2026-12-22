//! Automatic quantization-type selection: `QuantizeParams::with_target`.

mod support;

use llama_cpp_4::quantize::{GgmlType, LlamaFtype, QuantTarget, QuantizeParams};

#[test]
fn bpw_target_accepts_only_the_upstream_range() {
    assert!(QuantTarget::bpw(0.0).is_some());
    assert!(QuantTarget::bpw(4.5).is_some());
    assert!(QuantTarget::bpw(16.0).is_some());
    assert!(QuantTarget::bpw(-0.1).is_none());
    assert!(QuantTarget::bpw(16.1).is_none());
    assert!(QuantTarget::bpw(f32::NAN).is_none());
}

#[test]
fn size_target_must_fit_a_signed_64_bit_field() {
    assert!(QuantTarget::size_bytes(0).is_some());
    assert!(QuantTarget::size_bytes(i64::MAX as u64).is_some());
    assert!(QuantTarget::size_bytes(u64::MAX).is_none());
}

#[test]
fn state_file_rejects_an_interior_nul() {
    assert!(QuantizeParams::new(LlamaFtype::MostlyQ4KM)
        .with_state_file("a\0b")
        .is_err());
}

/// The target reaches llama.cpp: without an imatrix it refuses to pick types,
/// where the same params minus the target would quantize normally.
#[test]
fn a_target_without_an_imatrix_is_refused() {
    let _backend = support::model::backend();
    let Some(fixture) = support::model::find_test_model().filter(|f| !f.vocab_only) else {
        eprintln!("SKIP: full model required");
        return;
    };
    let input = fixture.path.to_str().expect("model path is UTF-8");
    let out_path = std::env::temp_dir().join(format!("quant-target-{}.gguf", std::process::id()));
    let out = out_path.to_str().expect("temp path is UTF-8");
    let base = QuantizeParams::new(LlamaFtype::MostlyQ8_0).with_dry_run(true);

    assert_eq!(
        llama_cpp_4::model_quantize(input, out, &base),
        Ok(()),
        "the baseline dry run should succeed"
    );

    let targeted = base
        .with_target(QuantTarget::bpw(4.0).unwrap())
        .with_target_exclude(GgmlType::Q2K);
    assert!(
        llama_cpp_4::model_quantize(input, out, &targeted).is_err(),
        "llama.cpp requires an imatrix for a size target"
    );
    let _ = std::fs::remove_file(&out_path);
}
