//! Every `tests/fixtures/mm_parity/*.json` preprocesses as SGLang's Python CPU
//! path does, bit for bit. Fixtures come from
//! `tests/scripts/generate_mm_parity.py` (images),
//! `tests/scripts/generate_mm_dsv41_parity.py` (DeepSeek-V4.1 images) and
//! `tests/scripts/generate_mm_video_parity.py` (video, every stage).

#![cfg(feature = "mm")]

use std::path::{Path, PathBuf};

use std::collections::HashMap;

use serde_json::{Value, json};
use sglang_processor::dynamo_multimodal::image::decode::{DecodeLimits, decode_rgb};
use sglang_processor::dynamo_multimodal::image::resize::Resample;
use sglang_processor::dynamo_multimodal::models::qwen_vl::Resampler;
use sglang_processor::dynamo_multimodal::processor::Modality;
use sglang_processor::dynamo_multimodal::processor::{
    DecodedMedia, Geometry, PositionOutput, TensorData, TextEncoder,
};
use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;
use sglang_processor::dynamo_multimodal::video_decode::{
    FrameResize, RgbConversion, Video, VideoDecodeLimits,
};
use sglang_processor::dynamo_multimodal::{MmError, content_hash_bytes};
use sglang_processor::{
    MmDecoded, MmDirFamily, MmOutput, MmProcessor, MmVideo, VideoHints, VideoPolicy, VideoSampling,
    frame_indices, spec_from_model_dir,
};
use sha2::{Digest, Sha256};

fn fixtures() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/mm_parity")
}

#[test]
fn fixtures_match_sglang() {
    let mut failures = Vec::new();
    for entry in std::fs::read_dir(fixtures()).unwrap() {
        let path = entry.unwrap().path();
        if path.extension().is_some_and(|ext| ext == "json") {
            let fixture = serde_json::from_str(&std::fs::read_to_string(path).unwrap()).unwrap();
            failures.extend(check(&fixture));
        }
    }
    assert!(failures.is_empty(), "\n{}", failures.join("\n"));
}

fn check(fixture: &Value) -> Vec<String> {
    let model = fixture["model"].as_str().unwrap();
    let filter = recorded_presize_filter(fixture);
    let mut failures = Vec::new();
    for case in fixture["cases"].as_array().unwrap() {
        let name = format!("{model} {}", case["name"]);
        // Same contract as tests/parity.rs: a known gap must keep failing.
        let result = check_case(case, filter);
        if let Err(error) = &result
            && error.starts_with(NO_DECODER)
            && case["nvdec"] == true
        {
            eprintln!("{name}: {error}");
            continue;
        }
        match (result, case["known_gap"].as_str()) {
            (Ok(()), None) => {}
            (Err(error), None) => failures.push(format!("{name}: {error}")),
            (Err(_), Some(gap)) => eprintln!("{name}: known gap: {gap}"),
            (Ok(()), Some(_)) => {
                failures.push(format!("{name} now matches SGLang; drop its known_gap"))
            }
        }
    }
    failures
}

fn recorded_presize_filter(fixture: &Value) -> Option<Resample> {
    let reference = &fixture["reference"];
    let capability = reference["torch_cpu_capability"].as_str()?;
    assert_eq!(
        reference["machine"], "x86_64",
        "presize kernels mirror x86 torch only"
    );
    Some(match capability {
        "DEFAULT" => Resample::AtenF32Bilinear,
        "AVX2" | "AVX512" => Resample::AtenF32BilinearAvx2,
        other => panic!("no presize kernel mirrors torch's {other} dispatch"),
    })
}

fn check_case(case: &Value, filter: Option<Resample>) -> Result<(), String> {
    if case.get("videos").is_some() {
        return check_video_case(case, filter.expect("a video fixture records its dispatch"));
    }
    let spec: ProcessorSpec = serde_json::from_value(case["spec"].clone()).unwrap();
    let summarize: fn(&MmOutput) -> Value = match spec {
        ProcessorSpec::DeepseekV41(_) => rope1d_summary,
        _ => summary,
    };
    let images = fixture_bytes("images", &case["images"]);
    let images: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let input_ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();

    let output = MmProcessor::from_spec(spec, None)
        .and_then(|processor| processor.process(&input_ids, &images));
    match (output, case.get("error")) {
        (Ok(output), None) => compare(&summarize(&output), &case["expected"]),
        (Err(_), Some(_)) => Ok(()),
        (Ok(_), Some(error)) => Err(format!("SGLang rejects this case: {error}")),
        (Err(error), None) => Err(error.to_string()),
    }
}

/// H.264, HEVC and AV1 decode only on NVDEC, which a CPU-only host lacks.
const NO_DECODER: &str = "not run, no decoder here";

/// The generator's timestamp texts and their ids under the real tokenizer.
struct Timestamps(HashMap<String, Vec<i32>>);

impl TextEncoder for Timestamps {
    fn encode(&self, text: &str) -> sglang_processor::dynamo_multimodal::Result<Vec<i32>> {
        (self.0.get(text).cloned())
            .ok_or_else(|| MmError::invalid_input(format!("no recorded ids for {text:?}")))
    }
}

fn fixture_bytes(dir: &str, names: &Value) -> Vec<Vec<u8>> {
    (names.as_array().unwrap().iter())
        .map(|name| std::fs::read(fixtures().join(dir).join(name.as_str().unwrap())).unwrap())
        .collect()
}

/// Every stage of one case, in order: the frames each video samples, its
/// decoded and pre-resized frames, then the processor's output.
fn check_video_case(case: &Value, filter: Resample) -> Result<(), String> {
    let spec: ProcessorSpec = serde_json::from_value(case["spec"].clone()).unwrap();
    let sampling: Option<VideoSampling> =
        serde_json::from_value(case["spec"]["video_sampling"].clone()).unwrap();
    let videos = fixture_bytes("videos", &case["videos"]);
    let images = fixture_bytes("images", &case["images"]);
    let input_ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let hints: VideoHints = serde_json::from_value(case["video_hints"].clone()).unwrap();
    let media: Vec<MmVideo> = videos
        .iter()
        .map(|bytes| MmVideo { bytes, hints })
        .collect();
    let images: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let processor = MmProcessor::from_spec(spec, sampling.clone().map(VideoPolicy::Qwen))
        .map_err(|e| e.to_string())?
        .with_presize_filter(filter);
    let Some(expected) = case.get("expected") else {
        let empty = Timestamps(HashMap::new());
        return match processor.process_media(&input_ids, &images, &media, &empty) {
            Ok(_) => Err(format!("SGLang rejects this case: {}", case["error"])),
            Err(_) => Ok(()),
        };
    };
    let sampling = sampling.expect("a video case's spec samples video");
    let mut decoded: Vec<MmDecoded> =
        (images.iter().map(|bytes| decode_image(bytes))).collect::<Result<_, String>>()?;
    for (bytes, stages) in videos
        .iter()
        .zip(expected["video_stages"].as_array().unwrap())
    {
        decoded.push(check_video_stages(
            bytes, &sampling, &hints, filter, stages,
        )?);
    }
    let text = Timestamps(serde_json::from_value(expected["timestamp_ids"].clone()).unwrap());
    let output =
        (processor.process_media(&input_ids, &images, &media, &text)).map_err(|e| e.to_string())?;
    let actual = case_summary(&output);
    let from_decoded = (processor.process_decoded(&input_ids, decoded, &text))
        .map_err(|e| format!("process_decoded: {e}"))?;
    if case_summary(&from_decoded) != actual {
        return Err("process_decoded differs from process_media on the same frames".into());
    }
    let fields = [
        "input_ids_sha256",
        "num_input_ids",
        "modalities",
        "offsets",
        "grids",
        "feature_shapes",
        "feature_sha256",
        "mrope_sha256",
        "mrope_delta",
    ];
    let expected: serde_json::Map<String, Value> = fields
        .iter()
        .map(|&f| (f.to_owned(), expected[f].clone()))
        .collect();
    compare(&actual, &Value::Object(expected))
}

/// The stages Python records for one video, checked in order; returns the
/// pre-resized frames as `process_media` hands them to the model's family.
fn check_video_stages(
    bytes: &[u8],
    sampling: &VideoSampling,
    hints: &VideoHints,
    filter: Resample,
    expected: &Value,
) -> Result<MmDecoded, String> {
    let limits = VideoDecodeLimits::default();
    let config = sampling
        .config
        .with_hints(hints)
        .map_err(|e| e.to_string())?;
    let video = Video::open(&bytes, &limits).map_err(|e| e.to_string())?;
    let info = video.info();
    let num_frames = (sampling.num_frames(&config, info.frame_count, info.average_fps))
        .map_err(|e| e.to_string())?;
    let indices = frame_indices(info.frame_count, num_frames);
    let decoded =
        (video.decode_with(&indices, None, &limits, RgbConversion::Swscale)).map_err(|error| {
            match error {
                MmError::Unsupported { .. } => format!("{NO_DECODER}: {error}"),
                _ => error.to_string(),
            }
        })?;
    let (height, width) = sampling
        .presize(
            &config,
            indices.len(),
            info.height as usize,
            info.width as usize,
        )
        .map_err(|e| e.to_string())?;
    let presize = FrameResize {
        width: width as u32,
        height: height as u32,
        filter,
    };
    let presized = (video.decode_with(&indices, Some(&presize), &limits, RgbConversion::Swscale))
        .map_err(|e| e.to_string())?;
    let frames = |frames: &sglang_processor::dynamo_multimodal::frames::VideoFrames| {
        json!([frames.frame_count(), frames.height(), frames.width(), 3])
    };
    let actual = json!({
        "total_frames": info.frame_count,
        "fps": info.average_fps,
        "num_frames": num_frames,
        "indices": indices,
        "decoded_shape": frames(&decoded),
        "decoded_sha256": sha256(decoded.rgb().iter().copied()),
        "presized_shape": frames(&presized),
        "presized_sha256": sha256(presized.rgb().iter().copied()),
    });
    // JSON keeps Python's int-valued fps as an int; compare it as a number.
    let mut expected = expected.clone();
    expected["fps"] = json!(expected["fps"].as_f64());
    compare(&actual, &expected).map_err(|error| format!("video stages: {error}"))?;
    let (height, width) = (presized.height(), presized.width());
    Ok(MmDecoded {
        media: DecodedMedia::Video {
            rgb: presized.into_rgb(),
            height,
            width,
            frame_indices: indices,
            fps: info.average_fps,
        },
        hash: content_hash_bytes(bytes),
    })
}

/// An image as `process_media` hands it to the model's family.
fn decode_image(bytes: &[u8]) -> Result<MmDecoded, String> {
    let (rgb, height, width) =
        decode_rgb(bytes, &DecodeLimits::default()).map_err(|e| e.to_string())?;
    Ok(MmDecoded {
        media: DecodedMedia::Image { rgb, height, width },
        hash: content_hash_bytes(bytes),
    })
}

fn video_case(name: &str) -> (Value, Resample) {
    let fixture: Value = serde_json::from_slice(
        &std::fs::read(fixtures().join("qwen3-vl-2b-instruct.video.json")).unwrap(),
    )
    .unwrap();
    let case = (fixture["cases"].as_array().unwrap().iter())
        .find(|case| case["name"] == name)
        .unwrap()
        .clone();
    (case, recorded_presize_filter(&fixture).unwrap())
}

/// A video placeholder before an image one: items come back images first, then
/// videos, as Python's `mm_items`, each with its own prompt span.
#[test]
fn items_follow_python_order_when_a_video_comes_first() {
    let (case, _) = video_case("image then video");
    let spec: ProcessorSpec = serde_json::from_value(case["spec"].clone()).unwrap();
    let sampling: VideoSampling =
        serde_json::from_value(case["spec"]["video_sampling"].clone()).unwrap();
    let processor = MmProcessor::from_spec(spec, Some(VideoPolicy::Qwen(sampling))).unwrap();
    let image = fixture_bytes("images", &case["images"]).remove(0);
    let video = fixture_bytes("videos", &case["videos"]).remove(0);
    // `image then video`'s prompt is `[image block, video block, text..]`.
    let ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let swapped: Vec<i32> = [&ids[3..6], &ids[0..3], &ids[6..]].concat();
    let videos = [MmVideo {
        bytes: &video,
        hints: VideoHints::default(),
    }];
    let text =
        Timestamps(serde_json::from_value(case["expected"]["timestamp_ids"].clone()).unwrap());
    let output = processor
        .process_media(&swapped, &[&image], &videos, &text)
        .unwrap();
    let modalities: Vec<Modality> = output.items.iter().map(|item| item.modality).collect();
    assert_eq!(modalities, [Modality::Image, Modality::Video]);
    let (image, video) = (&output.items[0].offsets, &output.items[1].offsets);
    assert!(
        video.last().unwrap().1 < image[0].0,
        "{video:?} then {image:?}"
    );
}

/// Decoded items come back in the caller's order, each in its own modality's
/// placeholder, with the same spans, features and hashes as `process_media`.
#[test]
fn decoded_items_keep_the_callers_order() {
    let (case, filter) = video_case("image then video");
    let spec: ProcessorSpec = serde_json::from_value(case["spec"].clone()).unwrap();
    let sampling: VideoSampling =
        serde_json::from_value(case["spec"]["video_sampling"].clone()).unwrap();
    let processor = MmProcessor::from_spec(spec, Some(VideoPolicy::Qwen(sampling.clone())))
        .unwrap()
        .with_presize_filter(filter);
    let image = fixture_bytes("images", &case["images"]).remove(0);
    let video = fixture_bytes("videos", &case["videos"]).remove(0);
    let ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let text =
        Timestamps(serde_json::from_value(case["expected"]["timestamp_ids"].clone()).unwrap());
    let videos = [MmVideo {
        bytes: &video,
        hints: VideoHints::default(),
    }];
    let media = processor
        .process_media(&ids, &[&image], &videos, &text)
        .unwrap();
    let stages = &case["expected"]["video_stages"][0];
    let decoded = vec![
        check_video_stages(&video, &sampling, &VideoHints::default(), filter, stages).unwrap(),
        decode_image(&image).unwrap(),
    ];
    let output = processor.process_decoded(&ids, decoded, &text).unwrap();
    let modalities: Vec<Modality> = output.items.iter().map(|item| item.modality).collect();
    assert_eq!(modalities, [Modality::Video, Modality::Image]);
    assert_eq!(output.input_ids, media.input_ids);
    for (decoded, encoded) in output.items.iter().zip([&media.items[1], &media.items[0]]) {
        assert_eq!(decoded.offsets, encoded.offsets);
        assert_eq!(decoded.hash, encoded.hash);
        assert_eq!(decoded.feature.shape, encoded.feature.shape);
        let (TensorData::F32(decoded), TensorData::F32(encoded)) =
            (&decoded.feature.data, &encoded.feature.data)
        else {
            panic!("Qwen-VL features are f32");
        };
        assert_eq!(decoded, encoded);
    }
}

#[test]
fn decoded_items_must_fill_the_placeholders() {
    let (case, _) = video_case("image then video");
    let spec: ProcessorSpec = serde_json::from_value(case["spec"].clone()).unwrap();
    let processor = MmProcessor::from_spec(spec, None).unwrap();
    let image = fixture_bytes("images", &case["images"]).remove(0);
    let ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();
    let video = MmDecoded {
        media: DecodedMedia::Video {
            rgb: vec![0; 2 * 32 * 32 * 3],
            height: 32,
            width: 32,
            frame_indices: vec![0, 1],
            fps: 1.0,
        },
        hash: 0,
    };
    let items = vec![
        video,
        decode_image(&image).unwrap(),
        decode_image(&image).unwrap(),
    ];
    let empty = Timestamps(HashMap::new());
    let error = match processor.process_decoded(&ids, items, &empty) {
        Ok(_) => panic!("three items for two placeholders"),
        Err(error) => error.to_string(),
    };
    assert_eq!(
        error,
        "prompt has 1 image, 1 video placeholder(s) but the request has 1 video, 2 image item(s)"
    );
}

/// Encodes each text to one id and keeps the texts, in order.
#[derive(Default)]
struct Texts(std::sync::Mutex<Vec<String>>);

impl TextEncoder for Texts {
    fn encode(&self, text: &str) -> sglang_processor::dynamo_multimodal::Result<Vec<i32>> {
        self.0.lock().unwrap().push(text.to_owned());
        Ok(vec![0])
    }
}

fn glm(dir: &Path) -> MmProcessor {
    let (spec, video) = spec_from_model_dir(MmDirFamily::Glm5Next, dir, Resampler::AtenU8).unwrap();
    MmProcessor::from_spec(spec, video).unwrap()
}

/// GLM-5.3-Flash's spec from its checkpoint files, then a clip before a JPEG:
/// Python's grids and features, in the caller's order.
#[test]
fn glm_checkpoint_matches_python() {
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    // Python ignores `num_frames` on this path.
    let videos = [MmVideo {
        bytes: &clip,
        hints: VideoHints {
            num_frames: Some(4),
            ..Default::default()
        },
    }];
    let ids = [
        154822, 154824, 154827, 154832, 154855, 154833, 154830, 154854, 154831, 74198, 13,
    ];
    let texts = Texts::default();
    let output = glm(&fixtures().join("glm-5.3-flash"))
        .process_media(&ids, &[&image], &videos, &texts)
        .unwrap();
    assert_eq!(*texts.0.lock().unwrap(), ["0.0 seconds"]);
    let actual = case_summary(&output);
    assert_eq!(actual["modalities"], json!(["image", "video"]));
    assert_eq!(actual["grids"], json!([[1, 18, 24], [1, 8, 10]]));
    assert_eq!(
        actual["feature_sha256"],
        json!([
            "33e5b6b85c3e6bb41c48b126b25487db8f0fcff2c8d5a3a892f4d28987122fde",
            "b77b99ac12d33213648767fea806cd21d9aa2d6290dea321e96a2b19f3e83796",
        ])
    );
    let (image, video) = (&output.items[0].offsets, &output.items[1].offsets);
    assert!(
        video.last().unwrap().1 < image[0].0,
        "{video:?} then {image:?}"
    );
}

/// A request's videos share one token budget, so the family takes them in one
/// call: under a 32-token budget Python gives these grids, and per-video calls do not.
#[test]
fn glm_videos_share_the_request_budget() {
    let source = fixtures().join("glm-5.3-flash");
    let dir = std::env::temp_dir().join(format!("sglang-mm-glm-budget-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(source.join("config.json"), dir.join("config.json")).unwrap();
    let mut processor: Value =
        serde_json::from_slice(&std::fs::read(source.join("processor_config.json")).unwrap())
            .unwrap();
    processor["video_processor"]["max_image_tokens"] = json!(32);
    std::fs::write(dir.join("processor_config.json"), processor.to_string()).unwrap();
    let processor = glm(&dir);
    std::fs::remove_dir_all(&dir).unwrap();
    let clips = fixture_bytes(
        "videos",
        &json!(["vp9_64x48_300f.webm", "vp9_64x48_30f.webm"]),
    );
    let videos: Vec<MmVideo> = (clips.iter())
        .map(|bytes| MmVideo {
            bytes,
            hints: VideoHints::default(),
        })
        .collect();
    let ids = [
        154822, 154824, 154827, 154832, 154855, 154833, 154832, 154855, 154833, 74198, 13,
    ];
    let output = (processor.process_media(&ids, &[], &videos, &Texts::default())).unwrap();
    assert_eq!(
        case_summary(&output)["grids"],
        json!([[10, 2, 2], [1, 4, 6]])
    );
}

/// Python's GLM path honors a request's `fps` and `max_frames`, which the
/// crate does not take, so they are refused.
#[test]
fn glm_video_refuses_the_hints_python_honors() {
    let processor = glm(&fixtures().join("glm-5.3-flash"));
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    let ids = [154822, 154824, 154827, 154832, 154855, 154833, 74198, 13];
    for (hints, name) in [
        (
            VideoHints {
                fps: Some(1.0),
                ..Default::default()
            },
            "fps",
        ),
        (
            VideoHints {
                max_frames: Some(2),
                ..Default::default()
            },
            "max_frames",
        ),
    ] {
        let videos = [MmVideo {
            bytes: &clip,
            hints,
        }];
        let error = (processor.process_media(&ids, &[], &videos, &Texts::default()))
            .err()
            .map(|error| error.to_string());
        assert_eq!(
            error,
            Some(format!("video input does not take the `{name}` hint"))
        );
    }
}

/// `--image-processor-backend` can load another class than the checkpoint
/// declares; the class SGLang loaded picks the resampler.
#[test]
fn glm_resampler_follows_the_class_sglang_loaded() {
    let dir = fixtures().join("glm-5.3-flash");
    let resolved = spec_from_model_dir(MmDirFamily::Glm5Next, &dir, Resampler::Pil);
    let Ok((ProcessorSpec::Glm5NextImage(spec), _)) = resolved else {
        panic!("{resolved:?}");
    };
    assert_eq!(spec.resample, Resampler::Pil);
}

/// Transformers loads a `processor_config.json` that nests the image processor
/// before `preprocessor_config.json`, and the flat file when that entry is null.
#[test]
fn glm_processor_file_follows_transformers_order() {
    let source = fixtures().join("glm-5.3-flash");
    let dir = std::env::temp_dir().join(format!("sglang-mm-glm-flat-{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    std::fs::copy(source.join("config.json"), dir.join("config.json")).unwrap();
    let mut processor: Value =
        serde_json::from_slice(&std::fs::read(source.join("processor_config.json")).unwrap())
            .unwrap();
    let mut flat = processor["image_processor"].clone();
    flat["max_image_tokens"] = json!(16);
    let resolve = |nested: &Value, flat: &Value| {
        std::fs::write(dir.join("processor_config.json"), nested.to_string()).unwrap();
        std::fs::write(dir.join("preprocessor_config.json"), flat.to_string()).unwrap();
        spec_from_model_dir(MmDirFamily::Glm5Next, &dir, Resampler::AtenU8)
    };
    // A stale flat file is ignored, even one that config.json contradicts.
    let mut stale = flat.clone();
    stale["patch_size"] = json!(16);
    let ignored = resolve(&processor, &stale);
    processor["image_processor"] = Value::Null;
    let fallback = resolve(&processor, &flat);
    std::fs::remove_dir_all(&dir).unwrap();
    let expected = spec_from_model_dir(MmDirFamily::Glm5Next, &source, Resampler::AtenU8);
    assert_eq!(format!("{ignored:?}"), format!("{expected:?}"));
    let Ok((ProcessorSpec::Glm5NextImage(spec), _)) = fallback else {
        panic!("{fallback:?}");
    };
    assert_eq!(spec.planner.geometry.max_image_tokens, 16);
}

/// The Nemotron checkpoint with SGLang's values at `--context-length 16384`.
fn nemotron(video_pruning_rate: f64) -> (ProcessorSpec, Option<VideoPolicy>) {
    let family = MmDirFamily::NemotronVl {
        max_model_len: 16384,
        video_target_num_patches: 0,
        video_maintain_aspect_ratio: true,
        video_pruning_rate,
    };
    let dir = fixtures().join("nemotron-3.5-super-vl");
    spec_from_model_dir(family, &dir, Resampler::AtenU8).unwrap()
}

/// Nemotron 3.5 Super VL's spec from its checkpoint files: Python's bfloat16
/// features for a JPEG and for a clip.
#[test]
fn nemotron_checkpoint_matches_python() {
    let (spec, video) = nemotron(0.7);
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    let videos = [MmVideo {
        bytes: &clip,
        hints: VideoHints::default(),
    }];
    let feature = |output: MmOutput| {
        let feature = &output.items[0].feature;
        let TensorData::Bf16(bits) = &feature.data else {
            panic!("Nemotron features are bfloat16");
        };
        let bytes = bits.iter().flat_map(|bit| bit.to_le_bytes());
        (feature.shape.clone(), sha256(bytes))
    };
    let texts = Texts::default();
    let image = processor.process_media(&[18], &[&image], &[], &texts);
    let video = processor.process_media(&[18], &[], &videos, &texts);
    let (image, video) = (image.unwrap(), video.unwrap());
    assert_eq!(
        *texts.0.lock().unwrap(),
        ["Frame 1 sampled at 0.00 seconds and frame 2 sampled at 1.19 seconds: "]
    );
    // The drain builds the model kwargs from these.
    assert_eq!(image.items[0].feature_token_count, 270);
    assert!(matches!(
        &video.items[0].geometry,
        Some(Geometry::FrameGroups { tokens, .. }) if tokens == &[49]
    ));
    assert_eq!(
        feature(image),
        (
            vec![1, 3, 480, 576],
            "4989b646242f2645c7551e93bb96d76c8a136f1450d1ab4118a812541176b931".to_owned()
        )
    );
    assert_eq!(
        feature(video),
        (
            vec![2, 3, 224, 224],
            "73eb8acac857c793d625af838174152d1efc0db69f07a8ac1cab8530caa48cf7".to_owned()
        )
    );
}

/// Python merges a request's videos into one item and serves images with
/// videos; the family takes neither, so both are refused before any decode.
#[test]
fn nemotron_refuses_two_videos_and_mixed_requests() {
    let (spec, video) = nemotron(0.7);
    assert_eq!(video, Some(VideoPolicy::Nemotron));
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let empty = Timestamps(HashMap::new());
    let video = |bytes| MmVideo {
        bytes,
        hints: VideoHints::default(),
    };
    let error = |images: &[&[u8]], videos: &[MmVideo]| {
        (processor.process_media(&[18, 18], images, videos, &empty))
            .err()
            .map(|error| error.to_string())
    };
    // Not media: the refusal comes before any decode.
    assert_eq!(
        error(&[], &[video(b"a"), video(b"b")]),
        Some("a request with more than one video is not supported".into())
    );
    assert_eq!(
        error(&[b"a"], &[video(b"b")]),
        Some("a request with both images and videos is not supported".into())
    );
}

/// A tokenizer with one id per space-separated word.
struct Words(&'static [&'static str]);

impl TextEncoder for Words {
    fn encode(&self, text: &str) -> sglang_processor::dynamo_multimodal::Result<Vec<i32>> {
        (text.split_whitespace())
            .map(|word| {
                (self.0.iter().position(|known| *known == word))
                    .map(|id| id as i32)
                    .ok_or_else(|| MmError::invalid_input(format!("no id for {word:?}")))
            })
            .collect()
    }

    fn decode(&self, ids: &[i32]) -> sglang_processor::dynamo_multimodal::Result<String> {
        let words: Vec<&str> = ids.iter().map(|&id| self.0[id as usize]).collect();
        Ok(words.join(" "))
    }
}

/// `nano_nemotron_vl.py`'s text path: each of the request's videos takes the
/// next `<video>` as the image token (18), and the text between encodes alone.
#[test]
fn nemotron_rewrites_one_video_placeholder_per_video() {
    let (spec, video) = nemotron(0.7);
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let words = Words(&["<s>", "hi", "<video>", "there"]);
    let rewrite =
        |videos| (processor.rewrite_prompt(&[0, 1, 2, 3, 2], (0, videos), &words)).unwrap();
    assert_eq!(rewrite(2), Some(vec![0, 1, 18, 3, 18]));
    // A `<video>` past the request's videos stays text, as in Python.
    assert_eq!(rewrite(1), Some(vec![0, 1, 18, 3, 2]));
    assert_eq!(rewrite(0), None);
}

/// A server value the family refuses (here a pruning rate of 1) turns video
/// off; images still serve.
#[test]
fn nemotron_refused_video_values_serve_images() {
    let (spec, video) = nemotron(1.0);
    assert_eq!(video, None);
    let ProcessorSpec::NemotronVl(spec) = spec else {
        panic!("a Nemotron spec");
    };
    assert_eq!((spec.video, spec.max_model_len), (None, 16384));
}

/// The server's values replace the checkpoint's (16384 tokens, a 1024-patch
/// frame target, pruning rate 0.7): a `--json-model-override-args` pruning rate
/// left behind gives Rust a different video token count than Python.
#[test]
fn nemotron_server_values_replace_the_checkpoint_values() {
    let family = MmDirFamily::NemotronVl {
        max_model_len: 8192,
        video_target_num_patches: 0,
        video_maintain_aspect_ratio: false,
        video_pruning_rate: 0.0,
    };
    let dir = fixtures().join("nemotron-3.5-super-vl");
    let (spec, video) = spec_from_model_dir(family, &dir, Resampler::Pil).unwrap();
    assert!(video.is_some());
    let ProcessorSpec::NemotronVl(spec) = spec else {
        panic!("a Nemotron spec");
    };
    let video = spec.video.unwrap();
    assert_eq!(
        (
            spec.max_model_len,
            video.target_num_patches,
            video.maintain_aspect_ratio,
            video.pruning_rate,
        ),
        (8192, 0, false, 0.0)
    );
}

/// Inkling-Small's spec from its checkpoint files: Python's bfloat16 patches
/// for a JPEG, every feature position keeping the -101 placeholder.
#[test]
fn inkling_checkpoint_matches_python() {
    let dir = fixtures().join("inkling-small");
    let (spec, video) = spec_from_model_dir(MmDirFamily::Inkling, &dir, Resampler::AtenU8).unwrap();
    assert_eq!(video, None);
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let output = (MmProcessor::from_spec(spec, None).unwrap())
        .process(&[200005, -101, 61443, 13], &[&image])
        .unwrap();
    assert_eq!(
        rope1d_summary(&output),
        json!({
            "input_ids_sha256": "44b700498d4c7a08a74338ec492426dfd15c733f70f7cfcd4d1ff0f1c563ef23",
            "num_input_ids": 224,
            "offsets": [[[1, 221]]],
            "feature_shapes": [[221, 2, 40, 40, 3]],
            "feature_sha256": ["a6d3380beac609e0b8e2e00cd8fbf6b7add752712da443f5b0fe93de96ce4fef"],
            "model_kwargs": [{}],
        })
    );
}

/// Muse Spark Omni's spec from its checkpoint files: Python's float32 pixels
/// for a JPEG, its `<|patch|>` run between `<|image_start|>` and `<|image_end|>`.
#[test]
fn muse_spark_checkpoint_matches_python() {
    let dir = fixtures().join("muse-spark");
    let (spec, video) =
        spec_from_model_dir(MmDirFamily::MuseSpark, &dir, Resampler::AtenU8).unwrap();
    assert_eq!(video, None);
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let ids = [
        200022, 1556, 200023, 200092, 51212, 544, 26, 200008, 200022, 140680, 200023,
    ];
    let output = (MmProcessor::from_spec(spec, None).unwrap())
        .process(&ids, &[&image])
        .unwrap();
    assert_eq!(
        rope1d_summary(&output),
        json!({
            "input_ids_sha256": "b1f144e2f7f5fe9447b7b510e87315bfde1f27efe2220aa539573ac7808b6712",
            "num_input_ids": 120,
            "offsets": [[[4, 111]]],
            "feature_shapes": [[3, 252, 336]],
            "feature_sha256": ["9c990885e89ed3dbf994d74ee195cc815e503d0882080acb97c052fe9be9a4f1"],
            "model_kwargs": [{}],
        })
    );
}

/// Every field a video case compares, from one output.
fn case_summary(output: &MmOutput) -> Value {
    let mut actual = summary(output);
    actual["offsets"] = json!(
        output
            .items
            .iter()
            .map(|item| &item.offsets)
            .collect::<Vec<_>>()
    );
    actual["grids"] = actual["image_grid_thw"].take();
    actual["modalities"] = json!(
        (output.items.iter())
            .map(|item| format!("{:?}", item.modality).to_lowercase())
            .collect::<Vec<_>>()
    );
    actual["hashes"] = json!(
        output
            .items
            .iter()
            .map(|item| item.hash)
            .collect::<Vec<_>>()
    );
    actual
}

/// The fields of a family with 1-D positions, as `generate_mm_dsv41_parity.py`
/// records them: each feature in Python's dtype, and the scalar model kwargs.
fn rope1d_summary(output: &MmOutput) -> Value {
    assert!(matches!(output.positions, PositionOutput::Rope1D));
    let features = output.items.iter().map(|item| match &item.feature.data {
        TensorData::Bf16(bits) => sha256(bits.iter().flat_map(|bit| bit.to_le_bytes())),
        TensorData::F32(values) => sha256(values.iter().flat_map(|v| v.to_le_bytes())),
        _ => panic!("features are bfloat16 or float32"),
    });
    let model_kwargs = output.items.iter().map(|item| {
        (item.aux.iter())
            .map(|(name, tensor)| match (&tensor.data, &tensor.shape[..]) {
                (TensorData::I64(values), []) => (name.clone(), json!(values[0])),
                _ => panic!("{name} is a scalar i64"),
            })
            .collect::<serde_json::Map<_, _>>()
    });
    json!({
        "input_ids_sha256": sha256(output.input_ids.iter().flat_map(|id| id.to_le_bytes())),
        "num_input_ids": output.input_ids.len(),
        "offsets": output.items.iter().map(|item| &item.offsets).collect::<Vec<_>>(),
        "feature_shapes": output.items.iter().map(|item| &item.feature.shape).collect::<Vec<_>>(),
        "feature_sha256": features.collect::<Vec<_>>(),
        "model_kwargs": model_kwargs.collect::<Vec<_>>(),
    })
}

/// The fields `generate_mm_parity.py` records, computed from the Rust output.
fn summary(output: &MmOutput) -> Value {
    let (mrope, delta) = match &output.positions {
        PositionOutput::MRope { positions, delta } => (positions.clone(), *delta),
        _ => panic!("Qwen-VL uses M-RoPE"),
    };
    let grids: Vec<Value> = (output.items.iter())
        .map(|item| {
            let (_, grid) = (item.aux.iter())
                .find(|(name, _)| name.ends_with("_grid_thw"))
                .expect("missing a grid");
            let TensorData::I64(grid) = &grid.data else {
                panic!("image_grid_thw is i64");
            };
            json!(grid)
        })
        .collect();
    let features = output.items.iter().map(|item| match &item.feature.data {
        TensorData::F32(values) => values,
        _ => panic!("Qwen-VL features are f32"),
    });
    json!({
        "input_ids_sha256": sha256(output.input_ids.iter().flat_map(|id| id.to_le_bytes())),
        "num_input_ids": output.input_ids.len(),
        "offsets": output.items.iter().map(|item| item.offsets[0]).collect::<Vec<_>>(),
        "image_grid_thw": grids,
        "feature_shapes": output.items.iter().map(|item| &item.feature.shape).collect::<Vec<_>>(),
        "feature_sha256": features
            .map(|values| sha256(values.iter().flat_map(|v| v.to_le_bytes())))
            .collect::<Vec<_>>(),
        "mrope_sha256": sha256(mrope.iter().flat_map(|p| p.to_le_bytes())),
        "mrope_delta": delta,
    })
}

fn compare(actual: &Value, expected: &Value) -> Result<(), String> {
    let mismatches: Vec<String> = (expected.as_object().unwrap().iter())
        .filter(|(field, value)| actual[field.as_str()] != **value)
        .map(|(field, value)| format!("{field}: rust {} != python {value}", actual[field.as_str()]))
        .collect();
    if mismatches.is_empty() {
        Ok(())
    } else {
        Err(mismatches.join("; "))
    }
}

fn sha256(bytes: impl Iterator<Item = u8>) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes.collect::<Vec<u8>>());
    format!("{:x}", hasher.finalize())
}
