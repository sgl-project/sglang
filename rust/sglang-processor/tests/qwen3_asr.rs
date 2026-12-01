//! Verify that WAV input uses the shared Qwen3-ASR processor and prompt layout.

#![cfg(feature = "mm")]

use sglang_processor::MmProcessor;
use sglang_processor::dynamo_multimodal::{
    audio::decode::DecodeLimits,
    models::qwen3_asr::{MAX_SAMPLES, Qwen3AsrSpec},
    processor::{PositionOutput, TensorData},
    registry::ProcessorSpec,
};
use sha2::{Digest, Sha256};

fn wav(sample_rate: u32, samples: u32) -> Vec<u8> {
    let bytes = 2 * samples;
    let mut wav = b"RIFF".to_vec();
    wav.extend((36 + bytes).to_le_bytes());
    wav.extend(b"WAVEfmt ");
    wav.extend(16u32.to_le_bytes());
    wav.extend(1u16.to_le_bytes()); // PCM
    wav.extend(1u16.to_le_bytes()); // mono
    wav.extend(sample_rate.to_le_bytes());
    wav.extend((2 * sample_rate).to_le_bytes());
    wav.extend(2u16.to_le_bytes()); // block alignment
    wav.extend(16u16.to_le_bytes());
    wav.extend(b"data");
    wav.extend(bytes.to_le_bytes());
    for index in 0..samples {
        wav.extend(((index % 251) as i16 * 16 - 2000).to_le_bytes());
    }
    wav
}

#[test]
fn wav_uses_the_shared_family_and_expands_the_prompt() {
    let processor = MmProcessor::from_spec(
        ProcessorSpec::Qwen3Asr(Qwen3AsrSpec {
            audio_token_id: 2,
            audio_start_id: 1,
            audio_end_id: 3,
        }),
        None,
    )
    .unwrap();
    let prompt = [7, 1, 2, 3, 9];
    let reference: serde_json::Value = serde_json::from_str(include_str!(
        "fixtures/audio_parity/qwen3-asr-0.6b.audio.json"
    ))
    .unwrap();
    let samples = u32::try_from(reference["samples"].as_u64().unwrap()).unwrap();
    let audio = wav(16_000, samples);
    let limits = DecodeLimits {
        max_bytes: 1 << 20,
        max_frames: MAX_SAMPLES,
    };
    let output = processor.process_audio(&prompt, &audio, &limits).unwrap();
    assert_eq!(
        output.input_ids,
        [&prompt[..2], &[2; 14], &prompt[3..]].concat()
    );
    let PositionOutput::MRope { positions, delta } = output.positions else {
        panic!("expected M-RoPE positions");
    };
    assert_eq!(delta, 0);
    assert_eq!(positions.len(), 3 * output.input_ids.len());
    for row in positions.chunks_exact(output.input_ids.len()) {
        assert!(row.iter().copied().eq(0..output.input_ids.len() as i64));
    }
    let [item] = &output.items[..] else {
        panic!("expected one audio item")
    };
    assert_eq!(item.offsets, [(2, 15)]);
    assert_eq!(item.feature.shape, [1, 128, 3000]);
    let [(name, mask)] = &item.aux[..] else {
        panic!("expected one audio mask")
    };
    assert_eq!(name, "feature_attention_mask");
    assert_eq!(mask.shape, [1, 3000]);
    let TensorData::I64(mask) = &mask.data else {
        panic!("expected an I64 mask")
    };
    assert!(mask[..101].iter().all(|&value| value == 1));
    assert!(mask[101..].iter().all(|&value| value == 0));

    fn sha256<const N: usize>(bytes: impl Iterator<Item = [u8; N]>) -> String {
        let mut digest = Sha256::new();
        for word in bytes {
            digest.update(word);
        }
        format!("{:x}", digest.finalize())
    }
    assert_eq!(
        sha256(mask.iter().map(|value| value.to_le_bytes())),
        reference["mask_sha256"].as_str().unwrap(),
    );
    let TensorData::F32(features) = &item.feature.data else {
        panic!("expected F32 log-mel features");
    };
    let stored_frames = reference["stored_frames"].as_u64().unwrap() as usize;
    let padding = reference["padding_value"].as_f64().unwrap();
    let max_limit = reference["max_abs_error"].as_f64().unwrap();
    let rms_limit = reference["rms_error"].as_f64().unwrap();
    let reference_bytes = include_bytes!("fixtures/audio_parity/qwen3-asr-0.6b.features.f32le");
    let reference_features: Vec<_> = reference_bytes
        .chunks_exact(4)
        .map(|bytes| f32::from_le_bytes(bytes.try_into().unwrap()))
        .collect();
    assert_eq!(reference_features.len(), 128 * stored_frames);

    // Compare every frame, including the constant padding. Numeric bounds
    // tolerate CPU FFT rounding while detecting changes to the full tensor.
    let compare = |actual: &[f32]| {
        assert_eq!(actual.len(), 128 * 3000);
        let mut max = 0.0_f64;
        let mut squared = 0.0;
        for (channel, frames) in actual.chunks_exact(3000).enumerate() {
            for (frame, &value) in frames.iter().enumerate() {
                if !value.is_finite() {
                    return (f64::INFINITY, f64::INFINITY);
                }
                let expected = if frame < stored_frames {
                    reference_features[channel * stored_frames + frame] as f64
                } else {
                    padding
                };
                let delta = (f64::from(value) - expected).abs();
                max = max.max(delta);
                squared += delta * delta;
            }
        }
        (max, (squared / actual.len() as f64).sqrt())
    };
    let (max, rms) = compare(features);
    assert!(
        max <= max_limit && rms <= rms_limit,
        "log-mel drift: max_abs={max}, rms={rms}"
    );
    eprintln!("log-mel parity: max_abs={max}, rms={rms}");
    let (zero_max, _) = compare(&vec![0.; features.len()]);
    assert!(zero_max > max_limit, "zeroed features must fail parity");
    let mut shifted = features.to_vec();
    shifted[0] += (4.0 * max_limit) as f32;
    let (shifted_max, _) = compare(&shifted);
    assert!(
        shifted_max > max_limit,
        "a feature outlier must fail parity"
    );

    assert!(
        processor
            .process_audio(&prompt, b"bad WAV", &limits)
            .is_err()
    );
    assert!(
        processor
            .process_audio(&prompt, &wav(8000, 1000), &limits)
            .is_err()
    );
    assert!(processor.process_audio(&[1, 3], &audio, &limits).is_err());
}
