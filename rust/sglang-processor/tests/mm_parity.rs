//! Every `tests/fixtures/mm_parity/*.json` preprocesses as SGLang's Python CPU
//! path does, bit for bit. Fixtures come from
//! `tests/scripts/generate_mm_parity.py` (images) and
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
    DecodedMedia, PositionOutput, TensorData, TextEncoder,
};
use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;
use sglang_processor::dynamo_multimodal::video_decode::{
    FrameResize, RgbConversion, Video, VideoDecodeLimits,
};
use sglang_processor::dynamo_multimodal::{MmError, content_hash_bytes};
use sglang_processor::{
    MmDecoded, MmDirFamily, MmOutput, MmProcessor, MmVideo, SourceFrames, VideoHints, VideoPolicy,
    VideoSampling, frame_indices, spec_from_model_dir,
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
    let images = fixture_bytes("images", &case["images"]);
    let images: Vec<&[u8]> = images.iter().map(Vec::as_slice).collect();
    let input_ids: Vec<i32> = (case["input_ids"].as_array().unwrap().iter())
        .map(|id| id.as_i64().unwrap() as i32)
        .collect();

    let output = MmProcessor::from_spec(spec, None)
        .and_then(|processor| processor.process(&input_ids, &images));
    match (output, case.get("error")) {
        (Ok(output), None) => compare(&summary(&output), &case["expected"]),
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
        return match processor.process_media(&input_ids, &images, &media, &[], &empty) {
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
    let output = (processor.process_media(&input_ids, &images, &media, &[], &text))
        .map_err(|e| e.to_string())?;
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
        .process_media(&swapped, &[&image], &videos, &[], &text)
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
        .process_media(&ids, &[&image], &videos, &[], &text)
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
    let output = (processor.process_media(&ids, &[], &videos, &[], &Texts::default())).unwrap();
    assert_eq!(
        case_summary(&output)["grids"],
        json!([[10, 2, 2], [1, 4, 6]])
    );
}

/// A request's `fps` and `max_frames` lower the processor's 2 fps and 2048 frames,
/// as Python's GLM path does: 20 frames of the 10 s clip by default. Python's chat path
/// hands `{"fps": 1}` to the processor as `preprocess_kwargs`; these are its features.
#[test]
fn glm_video_takes_fps_and_max_frames_hints() {
    let processor = glm(&fixtures().join("glm-5.3-flash"));
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_300f.webm"])).remove(0);
    let ids = [154822, 154824, 154827, 154832, 154855, 154833, 74198, 13];
    let run = |fps, max_frames| {
        let hints = VideoHints {
            fps,
            max_frames,
            ..Default::default()
        };
        let videos = [MmVideo {
            bytes: &clip,
            hints,
        }];
        let output = (processor.process_media(&ids, &[], &videos, &[], &Texts::default())).unwrap();
        case_summary(&output)
    };
    assert_eq!(run(None, None)["grids"][0][0], 10);
    assert_eq!(run(None, Some(4))["grids"][0][0], 2);
    let chat_fps = run(Some(1.0), None);
    assert_eq!(chat_fps["grids"], json!([[5, 4, 6]]));
    assert_eq!(
        chat_fps["feature_sha256"],
        json!(["546b0e288bfc3838e9e18acc3a53d03f9bd76ce4d906b8cbbfffd7eed6b815d2"])
    );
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

/// The Nemotron checkpoint with SGLang's values at `--context-length 16384`.
fn nemotron(video_target_num_patches: u32) -> (ProcessorSpec, Option<VideoPolicy>) {
    let family = MmDirFamily::NemotronVl {
        max_model_len: 16384,
        video_target_num_patches,
        video_maintain_aspect_ratio: true,
        video_pruning_rate: 0.7,
        desired_fps: 2.0,
        max_frames: 128,
    };
    let dir = fixtures().join("nemotron-3.5-super-vl");
    spec_from_model_dir(family, &dir, Resampler::AtenU8).unwrap()
}

/// A request's `max_frames` lowers `nano_nemotron_vl.py`'s 128 frames.
#[test]
fn nemotron_video_takes_the_max_frames_hint() {
    let (spec, video) = nemotron(0);
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    let run = |max_frames| {
        let hints = VideoHints {
            max_frames,
            ..Default::default()
        };
        let videos = [MmVideo {
            bytes: &clip,
            hints,
        }];
        (processor.process_media(&[18], &[], &videos, &[], &Texts::default()))
            .map(|output| output.items[0].feature.shape.clone())
            .map_err(|error| error.to_string())
    };
    assert_eq!(run(None).unwrap(), [2, 3, 224, 224]);
    assert_eq!(run(Some(1)).unwrap(), [1, 3, 224, 224]);
    assert_eq!(
        run(Some(0)),
        Err("Nemotron video max_frames must be a positive finite number".to_owned())
    );
}

/// `generate.py`'s noise clip (frontend-crates `multimodal/tests/fixtures/nemotron_vl_video`):
/// byte `i` is `(((i + seed) * 2654435761) >> 20) & 255`, with the frames Python picks.
fn noise_video(name: &str, (height, width, fps): (usize, usize, f64), picked: &[u64]) -> MmDecoded {
    let seed: u64 = name.bytes().map(u64::from).sum();
    let frame = height * width * 3;
    let rgb = (picked.iter())
        .flat_map(|&index| (0..frame).map(move |i| index as usize * frame + i))
        .map(|i| (((i as u64 + seed) * 2_654_435_761) >> 20) as u8)
        .collect();
    let frame_indices = picked.to_vec();
    MmDecoded {
        media: DecodedMedia::Video {
            rgb,
            height,
            width,
            frame_indices,
            fps,
        },
        hash: seed,
    }
}

/// `nano_nemotron_vl.py` holds a request's videos in one item, and refuses videos whose
/// frames resize to different sizes. Values from `generate.py`'s clips through SGLang's processor.
#[test]
fn nemotron_merges_a_requests_videos_as_python() {
    let wide = || noise_video("wide", (90, 160, 30.0), &[0, 19, 39, 59]);
    let wide_b = noise_video("wide_b", (90, 160, 25.0), &[0, 19, 39]);
    let portrait = || noise_video("portrait_odd", (128, 96, 10.0), &[0, 6, 12, 18, 24]);
    let run = |target, videos| {
        let (spec, video) = nemotron(target);
        let processor = MmProcessor::from_spec(spec, video).unwrap();
        let output = (processor.process_decoded(&[18, 18], videos, &Texts::default()))
            .map_err(|error| error.to_string())?;
        let [item] = &output.items[..] else {
            panic!("{} items", output.items.len());
        };
        let counts: Vec<(&str, Vec<i64>)> = (item.aux.iter())
            .map(|(name, tensor)| match &tensor.data {
                TensorData::I64(values) => (name.as_str(), values.clone()),
                _ => panic!("{name} is not an int tensor"),
            })
            .collect();
        let spans: Vec<u32> = (item.offsets.iter())
            .map(|(start, end)| end - start + 1)
            .collect();
        Ok((item.feature.shape.clone(), spans, format!("{counts:?}")))
    };
    assert_eq!(
        run(1024, vec![wide(), wide_b]),
        Ok((
            vec![7, 3, 384, 672],
            vec![126; 4],
            r#"[("frames_per_video", [4, 3]), ("frame_groups", [2, 2])]"#.to_owned()
        ))
    );
    assert_eq!(
        run(0, vec![wide(), portrait()]),
        Ok((
            vec![9, 3, 224, 224],
            vec![24, 25, 16, 16, 17],
            r#"[("frames_per_video", [4, 5]), ("frame_groups", [2, 3])]"#.to_owned()
        ))
    );
    // Python: "Videos in one request must resize to the same frame size".
    assert_eq!(
        run(1024, vec![wide(), portrait()]),
        Err(
            "nemotron_vl: tile_rule = native_round sizes every video by the first one; \
             videos of different frame sizes are not supported"
                .to_owned()
        )
    );
}

/// Python serves images with videos; the family refuses them.
#[test]
fn nemotron_refuses_mixed_requests() {
    let (spec, video) = nemotron(0);
    let frames = SourceFrames::Nemotron {
        fps: 2.0,
        max_frames: 128,
    };
    assert_eq!(video, Some(VideoPolicy::AtSource(frames)));
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let items = vec![
        decode_image(&image).unwrap(),
        noise_video("wide", (90, 160, 30.0), &[0]),
    ];
    let error = processor.process_decoded(&[18, 18], items, &Timestamps(HashMap::new()));
    assert_eq!(
        error.err().map(|error| error.to_string()),
        Some("this family does not take mixed-modality prompts".into())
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
    let (spec, video) = nemotron(0);
    let processor = MmProcessor::from_spec(spec, video).unwrap();
    let words = Words(&["<s>", "hi", "<video>", "there"]);
    let rewrite =
        |videos| (processor.rewrite_prompt(&[0, 1, 2, 3, 2], (0, videos), &words)).unwrap();
    assert_eq!(rewrite(2), Some(vec![0, 1, 18, 3, 18]));
    // A `<video>` past the request's videos stays text, as in Python.
    assert_eq!(rewrite(1), Some(vec![0, 1, 18, 3, 2]));
    assert_eq!(rewrite(0), None);
}

/// The server's values replace the checkpoint's (16384 tokens, a 1024-patch frame target,
/// pruning rate 0.7, 2 fps and 128 frames), and a video value the family refuses turns video off.
#[test]
fn nemotron_server_values_replace_the_checkpoint_values() {
    let dir = fixtures().join("nemotron-3.5-super-vl");
    let cases = [
        ((8192, 0, false, 0.0), Some((0, false, 0.0))),
        ((16384, 0, true, 1.0), None),
    ];
    for ((max_model_len, patches, aspect, pruning), want) in cases {
        let family = MmDirFamily::NemotronVl {
            max_model_len,
            video_target_num_patches: patches,
            video_maintain_aspect_ratio: aspect,
            video_pruning_rate: pruning,
            desired_fps: 1.0,
            max_frames: -1,
        };
        let (spec, video) = spec_from_model_dir(family, &dir, Resampler::Pil).unwrap();
        let ProcessorSpec::NemotronVl(spec) = spec else {
            panic!("a Nemotron spec");
        };
        let frames = SourceFrames::Nemotron {
            fps: 1.0,
            max_frames: -1,
        };
        assert_eq!(video, want.map(|_| VideoPolicy::AtSource(frames)));
        let actual = (spec.video).map(|video| {
            (
                video.target_num_patches,
                video.maintain_aspect_ratio,
                video.pruning_rate,
            )
        });
        assert_eq!((spec.max_model_len, actual), (max_model_len, want));
    }
}

/// Muse Spark Omni from its checkpoint files.
fn muse_spark() -> MmProcessor {
    let dir = fixtures().join("muse-spark-open-816b-a42b-quark-mxfp4");
    let (spec, video) = spec_from_model_dir(MmDirFamily::MuseSpark, &dir, Resampler::Pil).unwrap();
    MmProcessor::from_spec(spec, video).unwrap()
}

/// A mono 24 kHz PCM16 WAV whose header declares `frames` frames over one real frame.
fn wav_declaring(frames: u32) -> Vec<u8> {
    let data = frames * 2;
    let mut wav = [b"RIFF".as_slice(), &(36 + data).to_le_bytes(), b"WAVEfmt "].concat();
    for field in [16, 0x0001_0001, 24_000, 48_000, 0x0010_0002] {
        wav.extend(u32::to_le_bytes(field));
    }
    [wav.as_slice(), b"data", &data.to_le_bytes(), &[0, 0]].concat()
}

/// `load_audio` serves at most `MAX_DECODED_BYTES` (1280 MiB) of mono float32: 335544320 frames
/// pass the frame limit and fail on the missing data, one more fails the limit. Containers
/// other than WAV and FLAC are refused: Python decodes them through FFmpeg.
#[test]
fn muse_spark_audio_takes_python_decoded_byte_budget() {
    let processor = muse_spark();
    let empty = Timestamps(HashMap::new());
    let error = |audio: &[u8]| {
        (processor.process_media(&[200038], &[], &[], &[audio], &empty))
            .err()
            .map(|error| error.to_string())
    };
    assert_eq!(
        error(&wav_declaring(335_544_320)),
        Some("audio: invalid packet".into())
    );
    assert_eq!(
        error(&wav_declaring(335_544_321)),
        Some("audio: declared frame limit exceeded".into())
    );
    let webm = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    assert_eq!(
        error(&webm),
        Some("audio: only WAV and FLAC input is supported".into())
    );
}

/// Python's Muse path reads no request video hints, and serves other audio through an
/// FFmpeg step Rust lacks; Rust ignores the hints and refuses that audio with a client error.
#[test]
fn muse_spark_omni_ignores_video_hints_and_refuses_other_audio() {
    let processor = muse_spark();
    let clip = fixture_bytes("videos", &json!(["vp9_64x48_30f.webm"])).remove(0);
    let text = Timestamps(HashMap::from([(
        "Time: 0.00s".to_owned(),
        vec![2256, 38, 220, 28, 26, 412, 95],
    )]));
    let run = |hints| {
        let videos = [MmVideo {
            bytes: &clip,
            hints,
        }];
        let output = (processor.process_media(&[200091], &[], &videos, &[], &text)).unwrap();
        let feature = &output.items[0].feature;
        (
            output.input_ids,
            feature.shape.clone(),
            feature_sha256(feature),
        )
    };
    let hints = VideoHints {
        fps: Some(1.0),
        num_frames: Some(3),
        min_frames: Some(2),
        max_frames: Some(1),
    };
    assert_eq!(run(hints), run(VideoHints::default()));
    let empty = Timestamps(HashMap::new());
    for (name, message) in [
        (
            "mono_16k_3200.wav",
            "muse_spark: audio must be resampled to 24000 Hz, not 16000 Hz",
        ),
        (
            "three_24k_960.wav",
            "audio: only mono and stereo streams are supported",
        ),
    ] {
        let audio = fixture_bytes("audios", &json!([name])).remove(0);
        let error = (processor.process_media(&[200038], &[], &[], &[&audio], &empty)).err();
        assert_eq!(
            error.map(|error| error.to_string()),
            Some(message.into()),
            "{name}"
        );
    }
}

/// Python's Muse processor expands a raw `<image>` marker (ids `[40, 3405, 42]`);
/// Rust has no raw-marker step, so the request is a client error.
#[test]
fn muse_spark_refuses_raw_marker_text() {
    let image = fixture_bytes("images", &json!(["rgb_333x251.jpg"])).remove(0);
    let error = muse_spark()
        .process(&[40, 3405, 42], &[&image])
        .err()
        .unwrap();
    let message = "muse_spark: the prompt has 0 media placeholder(s) but 1 media item(s)";
    assert!(
        matches!(&error, sglang_processor::ProcessorError::InvalidRequest(m) if m == message),
        "{error}"
    );
}

/// SGLang's items for one image of each binding, with Python's spans, feature shapes
/// and kwargs: Qwen's grid and the EXIF-transposed K2.5 grid with a batch axis, DeepSeek's
/// ViT grid as two scalars, and one Llama 4 item per feature run.
#[test]
fn items_bind_as_python_items() {
    let qwen: Value = serde_json::from_slice(
        &std::fs::read(fixtures().join("qwen2.5-vl-3b-instruct.json")).unwrap(),
    )
    .unwrap();
    let deepseek = json!({
        "family": "deepseek_v41", "image_token_id": 129264, "vision_patch_size": 14,
        "vision_downsample_ratio": 3, "vision_min_pixels": 295936, "vision_max_n_token": 1024,
        "vision_max_wh_ratio": null,
    });
    let kimi = json!({
        "family": "kimi_k25", "image_token_id": 163605, "patch_size": 14, "merge_kernel_size": 2,
        "in_patch_limit": 16384, "patch_limit_on_one_side": 512, "image_mean": [0.5, 0.5, 0.5],
        "image_std": [0.5, 0.5, 0.5], "fixed_output_tokens": null,
    });
    let llama = json!({
        "family": "llama4", "image_start_id": 200080, "image_end_id": 200081, "image_id": 200090,
        "patch_id": 200092, "tile_x_separator_id": 200084, "tile_y_separator_id": 200085,
        "tile_size": 336, "max_patches": 16, "tokens_per_tile": 144,
        "image_mean": [0.5, 0.5, 0.5], "image_std": [0.5, 0.5, 0.5],
    });
    let items = |spec: &Value, image: &str, ids: &[i32]| {
        let spec = serde_json::from_value(spec.clone()).unwrap();
        let image = fixture_bytes("images", &json!([image])).remove(0);
        let output = (MmProcessor::from_spec(spec, None).unwrap())
            .process(ids, &[&image])
            .unwrap();
        (output.items.iter())
            .map(|item| {
                let kwargs: Vec<Value> = (item.aux.iter())
                    .map(|(name, tensor)| match &tensor.data {
                        TensorData::I64(values) => json!([name, tensor.shape, values]),
                        _ => panic!("{name} is not int64"),
                    })
                    .collect();
                json!([item.offsets, item.feature.shape, kwargs])
            })
            .collect::<Vec<Value>>()
    };
    let qwen_ids = [151652, 151655, 151653, 74785, 13];
    assert_eq!(
        items(&qwen["cases"][0]["spec"], "rgb_96x80.png", &qwen_ids),
        [json!([
            [[1, 9]],
            [36, 1176],
            [["image_grid_thw", [1, 3], [1, 6, 6]]]
        ])]
    );
    let kimi_ids = [
        13258, 25, 220, 163602, 4017, 163603, 163605, 163604, 48848, 13,
    ];
    assert_eq!(
        items(&kimi, "exif_orientation6_64x48.jpg", &kimi_ids),
        [json!([
            [[6, 11]],
            [24, 3, 14, 14],
            [["image_grid_thw", [1, 3], [1, 6, 4]]]
        ])]
    );
    assert_eq!(
        items(&deepseek, "rgba_80x60.png", &[18948, 28, 129264, 72188, 16]),
        [json!([
            [[2, 195]],
            [1530, 3, 14, 14],
            [["n_vit_h", [], [34]], ["n_vit_w", [], [45]]]
        ])]
    );
    let llama_ids = [
        200000, 200005, 1556, 200006, 368, 200090, 51212, 26, 200008, 200005, 140680, 200006, 368,
    ];
    let runs = [6, 151, 296, 441, 586, 731, 877];
    let expected: Vec<Value> = (runs.iter())
        .map(|&start| json!([[[start, start + 143]], [1, 3, 336, 336], []]))
        .collect();
    assert_eq!(items(&llama, "large_800x600.jpg", &llama_ids), expected);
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

/// The feature's bytes, little-endian in its own dtype, by sha256.
fn feature_sha256(feature: &sglang_processor::dynamo_multimodal::processor::Tensor) -> String {
    match &feature.data {
        TensorData::F32(values) => sha256(values.iter().flat_map(|v| v.to_le_bytes())),
        TensorData::Bf16(bits) => sha256(bits.iter().flat_map(|b| b.to_le_bytes())),
        _ => panic!("a float feature"),
    }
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
