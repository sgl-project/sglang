//! Every `tests/fixtures/reasoning_parity/*.json` case splits as SGLang's
//! `ReasoningParser` does. Fixtures come from
//! `tests/scripts/generate_reasoning_parity.py`.

#![cfg(feature = "parser")]

use std::path::Path;

use serde_json::{Value, json};
use sglang_processor::{
    GEMMA4_REASONING_START, ReasoningOptions, ReasoningStreamSplitter, prompt_starts_in_reasoning,
    split_reasoning,
};

#[test]
fn prompt_starts_in_reasoning_matches_model_parsers() {
    assert!(prompt_starts_in_reasoning(
        Some("gemma4"),
        &format!("<|turn>model\n{GEMMA4_REASONING_START}")
    ));
    assert!(!prompt_starts_in_reasoning(
        Some("gemma4"),
        &format!("<|turn>model\n{GEMMA4_REASONING_START}\n")
    ));
    assert!(prompt_starts_in_reasoning(
        Some("qwen4"),
        "<|im_start|>assistant\n<think>\n"
    ));
    assert!(prompt_starts_in_reasoning(
        Some("qwen4"),
        "<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n<think>\nI was"
    ));
    assert!(!prompt_starts_in_reasoning(
        Some("qwen4"),
        "<|im_start|>assistant\n<think></think>\n"
    ));
    assert!(prompt_starts_in_reasoning(
        Some("deepseek-v4"),
        "<|Assistant|><think>\n"
    ));
    assert!(prompt_starts_in_reasoning(
        Some("deepseek-v41"),
        "<|Assistant|><think> \r\n"
    ));
    assert!(!prompt_starts_in_reasoning(
        Some("deepseek-v4"),
        "<|Assistant|>"
    ));
    assert!(prompt_starts_in_reasoning(
        Some("minimax-m3"),
        "]~b]ai\n<mm:think>\n"
    ));
    for rejected in [
        "deepseek_v4",
        "deepseekv4",
        "deepseek_v41",
        "deepseekv41",
        "minimax_m3",
        "kimi-k3",
        "gemma-4",
        "glm45",
        "qwen3",
        "kimi_k3",
    ] {
        assert!(
            !prompt_starts_in_reasoning(Some(rejected), "<|im_start|>assistant\n<think>\n"),
            "{rejected}"
        );
    }
    assert!(!prompt_starts_in_reasoning(None, "<think>\n"));
}

#[test]
fn fixtures_match_sglang() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reasoning_parity");
    for entry in std::fs::read_dir(dir).unwrap() {
        let fixture: Value =
            serde_json::from_str(&std::fs::read_to_string(entry.unwrap().path()).unwrap()).unwrap();
        let parser = fixture["parser"].as_str().unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let input = case["input"].as_u64().unwrap() as usize;
            let chunks: Vec<&str> = fixture["inputs"][input]["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap())
                .collect();
            let options = |stream_reasoning| ReasoningOptions {
                force_reasoning: Some(case["force"] == true),
                stream_reasoning,
                force_nonempty_content: case["nonempty"] == true,
                ..Default::default()
            };
            let mut streaming =
                ReasoningStreamSplitter::new(Some(parser), options(case["stream"] == true));
            let mut steps: Vec<_> = chunks
                .iter()
                .map(|c| streaming.split::<u32>(c, &[]))
                .collect();
            steps.push(streaming.finish());
            let unary =
                split_reasoning::<u32>(Some(parser), &options(false), &chunks.concat(), &[]);
            let got = json!({"steps": steps, "unary": unary});
            let want = json!({"steps": case["steps"], "unary": case["unary"]});
            assert_eq!(got, want, "{parser} {case}");
        }
    }
}

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }
}

fn char_boundaries(text: &str) -> Vec<usize> {
    let mut bounds: Vec<usize> = text.char_indices().map(|(i, _)| i).collect();
    bounds.push(text.len());
    bounds
}

fn stream_via_splitter<'a>(
    parser: &str,
    options: ReasoningOptions,
    chunks: impl IntoIterator<Item = &'a str>,
) -> (String, String) {
    let mut splitter = ReasoningStreamSplitter::new(Some(parser), options);
    let (mut reasoning, mut normal) = (String::new(), String::new());
    for chunk in chunks {
        let (r, n) = splitter.split::<u32>(chunk, &[]);
        reasoning.push_str(&r);
        normal.push_str(&n);
    }
    let (r, n) = splitter.finish();
    reasoning.push_str(&r);
    normal.push_str(&n);
    (reasoning, normal)
}

#[test]
fn streaming_chunk_split_property_matches_unary() {
    let tag_inputs = [
        "",
        "<think>αβγ🙂</think>café✓",
        "<think>αβγ🙂δ🚀<tool_call>fn(\"αβγ\")</tool_call></think>tail",
        "mention <tool_call> inline</think>ans",
        "reason\n<tool_call>call</think>",
        "partial utf8 🧠</thi",
        "partial tool 🚀<tool_",
    ];
    let kimi_inputs = [
        "",
        "<|open|>think<|sep|>αβγ🙂<|close|>think<|sep|><|open|>response<|sep|>café✓<|close|>response<|sep|><|close|>message<|sep|>",
        "<|open|>think<|sep|>plan<|close|>think<|sep|><|open|>tools<|sep|><|open|>call tool=\"f\"<|sep|>raw<|close|>tools<|sep|>",
        "<|open|>think<|sep|>r<|close|>think<|sep|><|open|>response<|sep|>a<|close|>think",
        "<|open|>think<|sep|>naïve<|close|>think",
        "<|open|>think<|sep|>cut <|close|>",
        "<|open|>think<|sep|>a<|open|>response<|sep|>b<|close|>response<|sep|><|close|>message<|sep|>",
    ];

    let corpora: [(&str, &[&str]); 3] = [
        ("glm45", &tag_inputs),
        ("qwen3", &tag_inputs),
        ("kimi_k3", &kimi_inputs),
    ];

    for (parser, inputs) in corpora {
        for &sample in inputs {
            let bounds = char_boundaries(sample);
            let one_char: Vec<&str> = bounds.windows(2).map(|w| &sample[w[0]..w[1]]).collect();
            let mut with_empties = vec![""];
            for ch in &one_char {
                with_empties.push(ch);
                with_empties.push("");
            }

            for force in [false, true] {
                for stream in [false, true] {
                    let options = || ReasoningOptions {
                        force_reasoning: Some(force),
                        stream_reasoning: stream,
                        ..Default::default()
                    };
                    let unary = split_reasoning::<u32>(Some(parser), &options(), sample, &[]);

                    assert_eq!(
                        stream_via_splitter(parser, options(), one_char.iter().copied()),
                        unary,
                        "{parser} 1-char force={force} stream={stream} sample={sample:?}"
                    );
                    assert_eq!(
                        stream_via_splitter(parser, options(), with_empties.iter().copied()),
                        unary,
                        "{parser} empty-chunks force={force} stream={stream} sample={sample:?}"
                    );

                    for seed in 1..=12 {
                        let mut rng = SplitMix64(seed);
                        let mut prng_chunks = Vec::new();
                        let mut idx = 0;
                        while idx + 1 < bounds.len() {
                            if rng.next_u64().is_multiple_of(4) {
                                prng_chunks.push("");
                            }
                            let remaining = bounds.len() - 1 - idx;
                            let step = (rng.next_u64() as usize % remaining.min(5)) + 1;
                            prng_chunks.push(&sample[bounds[idx]..bounds[idx + step]]);
                            idx += step;
                        }
                        if rng.next_u64().is_multiple_of(3) {
                            prng_chunks.push("");
                        }
                        assert_eq!(
                            stream_via_splitter(parser, options(), prng_chunks),
                            unary,
                            "{parser} seed={seed} force={force} stream={stream} sample={sample:?}"
                        );
                    }
                }
            }

            // Premature EOF prefix sweep + force_nonempty_content panic-freedom.
            for &end in &bounds {
                let prefix = &sample[..end];
                let p_bounds = char_boundaries(prefix);
                let p_chars: Vec<&str> = p_bounds.windows(2).map(|w| &prefix[w[0]..w[1]]).collect();
                for force in [false, true] {
                    for stream in [false, true] {
                        let opts = ReasoningOptions {
                            force_reasoning: Some(force),
                            stream_reasoning: stream,
                            ..Default::default()
                        };
                        let unary = split_reasoning::<u32>(Some(parser), &opts, prefix, &[]);
                        let streamed = stream_via_splitter(parser, opts, p_chars.iter().copied());
                        let post_response_partial = parser == "kimi_k3"
                            && prefix.contains("<|close|>response<|sep|>")
                            && prefix.len() < sample.len();
                        if !post_response_partial {
                            assert_eq!(
                                streamed, unary,
                                "{parser} eof@{end} force={force} stream={stream}"
                            );
                        }

                        // force_nonempty_content=true must never panic and must preserve
                        // single-shot output when stream_reasoning=false (except when
                        // `</think>` closes with empty trailing text, where streaming
                        // already emitted reasoning before seeing EOF, matching Python).
                        let nonempty_opts = ReasoningOptions {
                            force_reasoning: Some(force),
                            stream_reasoning: stream,
                            force_nonempty_content: true,
                            ..Default::default()
                        };
                        let streamed_ne = stream_via_splitter(
                            parser,
                            nonempty_opts.clone(),
                            p_chars.iter().copied(),
                        );
                        if !stream && !post_response_partial && !prefix.ends_with("</think>") {
                            let unary_ne =
                                split_reasoning::<u32>(Some(parser), &nonempty_opts, prefix, &[]);
                            assert_eq!(
                                streamed_ne, unary_ne,
                                "{parser} nonempty eof@{end} force={force}"
                            );
                        }
                    }
                }
            }
        }
    }

    // 1-byte splits across ASCII markers and partial suffixes.
    for (parser, ascii_sample) in [
        ("glm45", "<think>plan<tool_call>fn</think>ok"),
        ("qwen3", "plan</think>answer"),
        (
            "kimi_k3",
            "<|open|>think<|sep|>plan<|close|>think<|sep|><|open|>response<|sep|>ok<|close|>response<|sep|><|close|>message<|sep|>",
        ),
    ] {
        let one_byte: Vec<&str> = (0..ascii_sample.len())
            .map(|i| &ascii_sample[i..i + 1])
            .collect();
        for force in [false, true] {
            for stream in [false, true] {
                let opts = ReasoningOptions {
                    force_reasoning: Some(force),
                    stream_reasoning: stream,
                    ..Default::default()
                };
                let unary = split_reasoning::<u32>(Some(parser), &opts, ascii_sample, &[]);
                assert_eq!(
                    stream_via_splitter(parser, opts, one_byte.iter().copied()),
                    unary,
                    "{parser} 1-byte force={force} stream={stream}"
                );
            }
        }
    }
}

/// Replay both always-on (GLM-5.3) and toggleable (GLM-4.5) templates and
/// previous assistant content, as the Rust HTTP serving layer initializes each
/// response parser.
#[cfg(all(feature = "openai", feature = "render"))]
#[test]
fn glm_starts_in_the_serving_templates_reasoning_state() {
    let checkpoint: Value =
        serde_json::from_str(include_str!("fixtures/parity/glm-5.3-flash.json")).unwrap();
    let fixture: Value =
        serde_json::from_str(include_str!("fixtures/reasoning_parity/glm45.json")).unwrap();
    for case in fixture["serving"].as_array().unwrap() {
        let template = case["chat_template"]
            .as_str()
            .unwrap_or_else(|| checkpoint["chat_template"].as_str().unwrap());
        let formatter = sglang_processor::ChatFormatter::from_tokenizer_config(
            &json!({"chat_template": template}),
        )
        .unwrap();
        let model = sglang_processor::openai::ChatModel::for_formatter(&formatter);
        let request = &case["request"];
        let force = model.request_thinking(Some("glm45"), request, &Default::default());
        assert_eq!(force, case["force"].as_bool(), "{case}");
        let options = ReasoningOptions {
            force_reasoning: force,
            previous_content: (request["continue_final_message"] == true).then(|| {
                request["messages"].as_array().unwrap().last().unwrap()["content"]
                    .as_str()
                    .unwrap()
                    .to_owned()
            }),
            ..Default::default()
        };
        let mut splitter = ReasoningStreamSplitter::new(Some("glm45"), options.clone());
        let chunks: Vec<_> = case["chunks"]
            .as_array()
            .unwrap()
            .iter()
            .map(|c| c.as_str().unwrap())
            .collect();
        let mut steps: Vec<_> = chunks
            .iter()
            .map(|chunk| splitter.split::<u32>(chunk, &[]))
            .collect();
        steps.push(splitter.finish());
        assert_eq!(json!(steps), case["steps"], "{request}");
        let unary = split_reasoning::<u32>(Some("glm45"), &options, &chunks.concat(), &[]);
        assert_eq!(json!(unary), case["unary"], "{request}");
        let streamed_reasoning: String = steps.iter().map(|(r, _)| r.as_str()).collect();
        let streamed_content: String = steps.iter().map(|(_, c)| c.as_str()).collect();
        assert_eq!(
            (streamed_reasoning.as_str(), streamed_content.as_str()),
            (unary.0.as_str(), unary.1.as_str()),
            "GLM serving streaming aggregation diverged from unary: {case}"
        );
    }
}
