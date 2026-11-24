//! Every `tests/fixtures/tokenizer_parity/*.json` encodes, through the server's
//! tokenizer load and pool, to the ids SGLang's Python path produces. Fixtures
//! come from `tests/scripts/generate_tokenizer_parity.py`; checkpoints missing
//! from the HF cache are skipped.

use std::path::Path;
use std::sync::Arc;

use serde_json::Value;
use sglang_processor::dynamo_renderer::RenderedPrompt;
use sha2::{Digest, Sha256};

use super::{TokenizerWorker, load_tokenizer};
use crate::message::request::{RenderedChat, Request, RequestKind, TokenizeInput};
use crate::message::response::{ResponseItem, ResponseSink};
use crate::runtime::Runnable;
use crate::utils::fsm::RequestState;

#[test]
fn fixtures_match_sglang() {
    let dir = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/tokenizer_parity");
    let mismatches: Vec<String> = std::fs::read_dir(dir)
        .unwrap()
        .flat_map(|entry| {
            let text = std::fs::read_to_string(entry.unwrap().path()).unwrap();
            check(&serde_json::from_str(&text).unwrap())
        })
        .collect();
    assert!(mismatches.is_empty(), "\n{}", mismatches.join("\n"));
}

fn check(fixture: &Value) -> Vec<String> {
    let model = fixture["model"].as_str().unwrap();
    let revision = fixture["revision"].as_str().unwrap();
    let tokenizer = match load_tokenizer(Some(model), Some(revision), false) {
        Ok(tokenizer) => tokenizer.unwrap(),
        Err(error) => {
            eprintln!("{model}@{revision}: {error}: skipped");
            return Vec::new();
        }
    };
    let cases = fixture["cases"].as_array().unwrap();
    let (req_tx, req_rx) = flume::unbounded();
    let replies: Vec<_> = cases
        .iter()
        .map(|case| {
            let (sink, reply) = tokio::sync::mpsc::channel(1);
            req_tx
                .send(Request {
                    rid: case["name"].as_str().unwrap().into(),
                    state: RequestState::Queued,
                    sink: ResponseSink::Local(sink),
                    kind: RequestKind::Tokenize(input(case)),
                })
                .unwrap();
            reply
        })
        .collect();
    drop(req_tx);
    TokenizerWorker::new(req_rx, flume::unbounded().0, Arc::new(tokenizer)).run();
    cases
        .iter()
        .zip(replies)
        .filter_map(|(case, mut reply)| {
            let name = format!("{model} {}", case["name"].as_str().unwrap());
            match reply.try_recv() {
                Ok(ResponseItem::TokenIds(ids)) => {
                    mismatch(case, &ids).map(|m| format!("{name}: {m}"))
                }
                other => Some(format!("{name}: no token ids: {other:?}")),
            }
        })
        .collect()
}

fn input(case: &Value) -> TokenizeInput {
    match case["kind"].as_str().unwrap() {
        "text" => TokenizeInput::Text {
            text: text(&case["text"]),
            add_special_tokens: case["add_special_tokens"].as_bool().unwrap(),
        },
        "chat" => TokenizeInput::Chat(Box::new(RenderedChat {
            prompt: RenderedPrompt::text(case["prompt"].as_str().unwrap().into()),
            continuation: case["continuation"].as_str().unwrap().into(),
            ids: None,
        })),
        kind => panic!("unknown case kind {kind}"),
    }
}

/// A long text is stored as `{"repeat", "times", "then"}` to keep fixtures small.
fn text(value: &Value) -> String {
    match value.as_str() {
        Some(text) => text.into(),
        None => {
            let times = value["times"].as_u64().unwrap() as usize;
            value["repeat"].as_str().unwrap().repeat(times) + value["then"].as_str().unwrap()
        }
    }
}

fn mismatch(case: &Value, ids: &[i64]) -> Option<String> {
    if let Some(expected) = case["ids"].as_array() {
        let expected: Vec<i64> = expected.iter().map(|id| id.as_i64().unwrap()).collect();
        return (ids != expected).then(|| format!("got {ids:?}, SGLang {expected:?}"));
    }
    let digest = ids.iter().fold(Sha256::new(), |hash, &id| {
        hash.chain_update((id as u32).to_le_bytes())
    });
    let same = ids.len() as u64 == case["token_count"]
        && format!("{:x}", digest.finalize()) == case["token_sha256"];
    (!same).then(|| format!("got {} ids, SGLang {}", ids.len(), case["token_count"]))
}
