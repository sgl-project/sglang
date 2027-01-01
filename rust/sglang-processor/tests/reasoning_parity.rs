//! Every `tests/fixtures/reasoning_parity/*.json` case splits as SGLang's
//! `ReasoningParser` does. Fixtures come from
//! `tests/scripts/generate_reasoning_parity.py`.

#![cfg(feature = "parser")]

use std::path::Path;

use serde_json::{Value, json};
use sglang_processor::{ReasoningOptions, ReasoningStreamSplitter, split_reasoning};

#[test]
fn fixtures_match_sglang() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/reasoning_parity");
    for entry in std::fs::read_dir(dir).unwrap() {
        let fixture: Value =
            serde_json::from_str(&std::fs::read_to_string(entry.unwrap().path()).unwrap()).unwrap();
        let parser = fixture["parser"].as_str().unwrap();
        for case in fixture["cases"].as_array().unwrap() {
            let input = case["input"].as_u64().unwrap() as usize;
            let input_case = &fixture["inputs"][input];
            let chunks: Vec<&str> = input_case["chunks"]
                .as_array()
                .unwrap()
                .iter()
                .map(|c| c.as_str().unwrap())
                .collect();
            let previous_content = input_case["previous_content"].as_str().map(str::to_owned);
            let options = |stream_reasoning| ReasoningOptions {
                force_reasoning: Some(case["force"] == true),
                stream_reasoning,
                previous_content: previous_content.clone(),
                force_nonempty_content: case["nonempty"] == true,
            };
            let mut streaming =
                ReasoningStreamSplitter::new(Some(parser), options(case["stream"] == true))
                    .unwrap();
            let mut steps: Vec<_> = chunks
                .iter()
                .map(|c| streaming.split::<u32>(c, &[]))
                .collect();
            steps.push(streaming.finish());
            let unary =
                split_reasoning::<u32>(Some(parser), &options(false), &chunks.concat(), &[])
                    .unwrap();
            let got = json!({"steps": steps, "unary": unary});
            let want = json!({"steps": case["steps"], "unary": case["unary"]});
            assert_eq!(got, want, "{parser} {case}");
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
        let mut splitter = ReasoningStreamSplitter::new(Some("glm45"), options.clone()).unwrap();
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
        let unary = split_reasoning::<u32>(Some("glm45"), &options, &chunks.concat(), &[]).unwrap();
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
