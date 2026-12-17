//! Shared Python-generated inputs for the router and Rust server HTTP tests.
use std::path::{Path, PathBuf};

use serde_json::Value;

#[path = "../common/mod.rs"]
mod common;
#[allow(unused_imports)]
pub use common::token_digest;

#[allow(dead_code)]
pub fn fixture(name: &str) -> Value {
    let source = match name {
        "shared-jinja" => include_str!("parity/shared-jinja.json"),
        "legacy-bos" => include_str!("parity/legacy-bos.json"),
        "kimi-k3" => include_str!("parity/kimi-k3.json"),
        "qwen3.5-9b" => include_str!("parity/qwen3.5-9b.json"),
        _ => panic!("unknown fixture {name}"),
    };
    serde_json::from_str(source).unwrap()
}

#[allow(dead_code)]
pub fn case<'a>(fixture: &'a Value, name: &str) -> &'a Value {
    fixture["cases"]
        .as_array()
        .unwrap()
        .iter()
        .find(|case| case["name"] == name)
        .unwrap()
}

#[allow(dead_code)]
pub fn tokenizer_file(fixture: &Value, tiny: &str) -> Option<PathBuf> {
    if fixture["tokenizer_fixture"] == "tiny-chat" {
        return Some(Path::new(tiny).join("tokenizer.json"));
    }
    let model = fixture["model"].as_str().unwrap();
    let revision = fixture["revision"].as_str().unwrap();
    let file = sglang_processor::resolve_tokenizer_file(model, Some(revision));
    if file.is_none() {
        assert!(
            std::env::var_os("SGLANG_TEST_REQUIRE_TOKENIZERS").is_none(),
            "missing {model}@{revision}"
        );
        eprintln!("skipping host ID comparison for uncached {model}@{revision}");
    }
    file.map(Into::into)
}

#[allow(dead_code)]
pub fn assert_ids(ids: &[u32], case: &Value) {
    if let Some(expected) = case.get("token_ids") {
        assert_eq!(serde_json::json!(ids), *expected, "{}", case["name"]);
    }
    assert_eq!(ids.len() as u64, case["token_count"], "{}", case["name"]);
    assert_eq!(token_digest(ids), case["token_sha256"], "{}", case["name"]);
}
