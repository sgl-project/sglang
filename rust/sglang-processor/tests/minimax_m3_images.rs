//! MiniMax-M3 image chats render as SGLang does for reasoning history, and fall
//! back when a text input spells the image placeholder.

#![cfg(feature = "render")]

use std::collections::HashMap;
use std::path::Path;

use serde_json::{Value, json};
use sglang_processor::{ChatFormatter, TemplateError};

const IMAGE: &str = "]<]image[>[";

fn setup(name: &str) -> (ChatFormatter, Value) {
    let path = Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("tests/fixtures/parity")
        .join(format!("{name}.json"));
    let fixture: Value = serde_json::from_slice(&std::fs::read(path).unwrap()).unwrap();
    let mut config = fixture["special_tokens"].clone();
    config["chat_template"] = fixture["chat_template"].clone();
    let formatter =
        ChatFormatter::from_tokenizer_config_with_type(&config, Some("minimax_m3_vl")).unwrap();
    let case = fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == "image_reasoning_history")
        .unwrap();
    (formatter, case.clone())
}

fn history(model: &str, representation: &str) -> (Result<(String, usize), TemplateError>, String) {
    let (formatter, case) = setup(model);
    let mut request = case["request"].clone();
    let assistant = &mut request["messages"][1];
    let reasoning = assistant["reasoning_content"].take();
    let answer = assistant["content"].take();
    *assistant = match representation {
        "thinking" => json!({"role": "assistant", "content": [
            {"type": "thinking", "thinking": reasoning}, {"type": "text", "text": answer}
        ]}),
        "reasoning" => json!({"role": "assistant", "content": [
            {"type": "reasoning", "text": reasoning}, {"type": "text", "text": answer}
        ]}),
        "alias" => json!({"role": "assistant", "reasoning": reasoning, "content": answer}),
        _ => json!({"role": "assistant", "reasoning_content": reasoning, "content": answer}),
    };
    let mut expected = case["prompt"].as_str().unwrap().to_owned();
    if representation == "last" {
        request["messages"].as_array_mut().unwrap().pop();
        expected.truncate(expected.rfind("]~b]user\n").unwrap());
        expected.push_str("]~b]ai\n");
    }
    let rendered = formatter
        .render_request_with_media(request, &HashMap::new())
        .map(|rendered| {
            assert!(rendered.prefix.is_empty());
            assert_eq!(rendered.placeholders.image, Some(IMAGE));
            (rendered.prompt.as_str().to_owned(), rendered.media.len())
        });
    (rendered, expected)
}

#[test]
fn reasoning_history_renders_as_python_does() {
    for model in ["minimax-m3", "minimax-m3.1-flash"] {
        for (representation, images) in [("control", 2), ("alias", 2), ("last", 1)] {
            let (rendered, expected) = history(model, representation);
            assert_eq!(
                rendered.unwrap(),
                (expected, images),
                "{model} {representation}"
            );
        }
    }
}

#[test]
fn thinking_parts_fall_back() {
    for model in ["minimax-m3", "minimax-m3.1-flash"] {
        for representation in ["thinking", "reasoning"] {
            let (rendered, _) = history(model, representation);
            assert!(
                matches!(rendered, Err(TemplateError::NeedsRenderFallback { .. })),
                "{model} {representation}"
            );
        }
    }
}

fn skipped_system() -> Value {
    json!({"role": "system", "content": [
        {"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}
    ]})
}

fn falls_back(request: Value, defaults: HashMap<String, Value>) -> bool {
    let (formatter, _) = setup("minimax-m3");
    matches!(
        formatter.render_request_with_media(request, &defaults),
        Err(TemplateError::NeedsRenderFallback { .. })
    )
}

#[test]
fn a_placeholder_from_any_template_input_falls_back_when_an_image_is_dropped() {
    let dropped =
        json!({"model": "m", "messages": [{"role": "user", "content": "x"}, skipped_system()]});
    assert!(falls_back(dropped.clone(), HashMap::new()));

    let mut request_identity = dropped.clone();
    request_identity["chat_template_kwargs"] = json!({"model_identity": IMAGE});
    assert!(falls_back(request_identity, HashMap::new()));

    let default_identity = HashMap::from([("model_identity".to_owned(), json!(IMAGE))]);
    assert!(falls_back(dropped, default_identity));

    let arguments = r#"{"s":"]\u003c]image[\u003e["}"#;
    let parsed_arguments = json!({"model": "m", "messages": [
        {"role": "user", "content": "x"},
        {"role": "assistant", "content": "", "tool_calls": [
            {"type": "function", "id": "1", "function": {"name": "f", "arguments": arguments}}
        ]},
        {"role": "tool", "tool_call_id": "1", "content": "success"},
        skipped_system()
    ]});
    assert!(falls_back(parsed_arguments, HashMap::new()));
}
