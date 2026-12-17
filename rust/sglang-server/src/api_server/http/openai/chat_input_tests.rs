//! Raw and forwarded chat inputs at the HTTP and generation boundaries.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::Router;
use serde_json::{Value, json};
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, select_chat_formatter,
};

use super::test_utils::{app_state, body_json, chunk, intake_core_handle, post_json, server_args};
use super::{OpenAiChat, routes};
use crate::message::request::{RequestKind, TokenizeInput};
use crate::message::response::ResponseItem;
use crate::tokenizer_manager::wiring::TmEvent;

use super::host_parity as reference;
const TINY: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../sglang-processor/tests/fixtures/tiny-chat"
);

struct Intake {
    ids: Vec<i64>,
    pretokenized: bool,
    stops: Vec<String>,
    stop_token_ids: Option<Vec<i64>>,
    ignore_eos: bool,
    has_mm: bool,
}

fn app(
    fixture: &Value,
    source: &str,
    defaults: &Value,
    lowering: bool,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    let formatter = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: source.into(),
        model_path: source.into(),
        chat_template: fixture["chat_template_name"].as_str().map(str::to_owned),
        ..Default::default()
    })
    .0
    .unwrap();
    app_with_formatter(formatter, source, defaults, lowering, None)
}

fn app_with_formatter(
    formatter: ChatFormatter,
    source: &str,
    defaults: &Value,
    lowering: bool,
    tool_parser: Option<&str>,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    let tokenizer = Arc::new(DynamoTokenizer::load(source, None).unwrap());
    app_with_tokenizer(formatter, tokenizer, defaults, lowering, tool_parser)
}

fn app_with_tokenizer(
    formatter: ChatFormatter,
    tokenizer: Arc<DynamoTokenizer>,
    defaults: &Value,
    lowering: bool,
    tool_parser: Option<&str>,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    app_with_options(
        formatter,
        tokenizer,
        defaults,
        lowering,
        tool_parser,
        false,
        false,
    )
}

fn app_with_options(
    formatter: ChatFormatter,
    tokenizer: Arc<DynamoTokenizer>,
    defaults: &Value,
    lowering: bool,
    tool_parser: Option<&str>,
    is_multimodal: bool,
    fail_tokenize_overloaded: bool,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    let (observed, intake) = flume::unbounded();
    let (core, rx) = intake_core_handle(&server_args());
    let mut state = app_state(core);
    let settings = Arc::get_mut(&mut state).unwrap();
    let args = Arc::make_mut(&mut settings.server_args);
    args.tool_call_parser = tool_parser.map(str::to_owned);
    args.model_config.is_multimodal = is_multimodal;
    if defaults.is_object() {
        args.default_chat_template_kwargs = serde_json::from_value(defaults.clone()).unwrap();
    }
    if lowering {
        assert!(
            formatter.supports_openai_lowering(),
            "lowering=true requires a lowering-capable formatter"
        );
    }
    settings.openai_chat =
        lowering.then(|| OpenAiChat::new(&settings.server_args, &formatter, tokenizer.clone()));
    assert_eq!(settings.openai_chat.is_some(), lowering);
    settings.chat_formatter = Some(formatter);
    let encodes = Arc::new(AtomicUsize::new(0));
    let measured = encodes.clone();
    tokio::spawn(async move {
        while let Ok(TmEvent::Intake { request, admission }) = rx.recv_async().await {
            assert!(admission.try_accept());
            let encode = |prompt: &sglang_processor::PreparedChat| {
                measured.fetch_add(1, Ordering::Relaxed);
                prompt
                    .encode(tokenizer.as_ref())
                    .unwrap()
                    .into_iter()
                    .map(i64::from)
                    .collect()
            };
            let item = match &request.kind {
                RequestKind::Generate(generate) => {
                    let (ids, pretokenized) = match (&generate.input_ids, &generate.chat_prompt) {
                        (Some(ids), None) => (ids.clone(), true),
                        (None, Some(prompt)) => (encode(prompt), false),
                        _ => panic!("generation must have exactly one prompt source"),
                    };
                    observed
                        .send(Intake {
                            ids,
                            pretokenized,
                            stops: generate.sampling_params.stop_strs.clone(),
                            stop_token_ids: generate.sampling_params.stop_token_ids.clone(),
                            ignore_eos: generate.sampling_params.ignore_eos,
                            has_mm: generate.mm.is_some(),
                        })
                        .unwrap();
                    chunk(request.rid.as_str(), "ok", true)
                }
                RequestKind::Tokenize(TokenizeInput::Chat(prompt)) => {
                    if fail_tokenize_overloaded {
                        ResponseItem::Error(crate::utils::error::Error::QueueFull(
                            crate::utils::error::QueueStage::Tokenizer,
                        ))
                    } else {
                        ResponseItem::TokenIds(encode(prompt))
                    }
                }
                _ => panic!("unexpected intake"),
            };
            request.sink.try_send(item).unwrap();
        }
    });
    (
        routes()
            .merge(super::super::native_api::routes())
            .with_state(state),
        intake,
        encodes,
    )
}

#[tokio::test]
async fn python_chat_ids_reach_generation_from_messages_and_from_forwarded_ids() {
    for (name, cases) in [
        (
            "shared-jinja",
            &[
                "checkpoint_verbatim",
                "text_parts",
                "text_parts_continuation",
                "uppercase_system",
                "root_history",
                "latest_reminder_history",
            ][..],
        ),
        ("legacy-bos", &["legacy_bos", "legacy_continuation"]),
        (
            "qwen3.5-9b",
            &[
                "plain",
                "continued_parts",
                "explicit_no_thinking",
                "request_over_default",
                "late_system",
            ],
        ),
        ("kimi-k3", &["default", "control_tokens_in_text"]),
    ] {
        let fixture = reference::fixture(name);
        if name == "shared-jinja" {
            // Distinct roles must not collapse to identical [UNK] sequences.
            assert_ne!(
                reference::case(&fixture, "root_history")["token_ids"],
                reference::case(&fixture, "latest_reminder_history")["token_ids"]
            );
            assert_ne!(
                reference::case(&fixture, "uppercase_system")["token_ids"],
                reference::case(&fixture, "checkpoint_verbatim")["token_ids"]
            );
        }
        let Some(file) = reference::tokenizer_file(&fixture, TINY) else {
            continue;
        };
        let source = file.parent().unwrap().to_str().unwrap();
        let lowering_modes: &[bool] = if name == "legacy-bos" {
            &[false]
        } else {
            &[false, true]
        };
        for &lowering in lowering_modes {
            for &label in cases {
                let case = reference::case(&fixture, label);
                let defaults = &case["default_chat_template_kwargs"];
                let (app, intake, encodes) = if let Some(template) = case["chat_template"].as_str()
                {
                    let formatter =
                        super::test_utils::checkpoint_formatter(&fixture["config"], template);
                    app_with_formatter(formatter, source, defaults, lowering, None)
                } else {
                    app(&fixture, source, defaults, lowering)
                };
                let mut body = case["request"].clone();
                body["model"] = "model".into();
                let resp = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                if case.get("error").is_some() || case.get("render_fallback").is_some() {
                    assert_eq!(resp.status(), 400, "{name} {label}");
                    let err = body_json(resp).await;
                    let msg = err["error"]["message"].as_str().unwrap_or("");
                    if let Some(reason) = case["render_fallback"].as_str() {
                        assert!(msg.contains(reason), "{name} {label}: {err}");
                    } else {
                        let expected = case["error"]
                            .as_str()
                            .unwrap()
                            .strip_prefix("ValueError: ")
                            .unwrap()
                            .trim_end_matches('.');
                        assert!(
                            msg.contains(expected),
                            "{name} {label}: expected {expected:?} in {err}"
                        );
                    }
                    assert!(intake.is_empty());
                    continue;
                }
                let status = resp.status();
                assert_eq!(status, 200, "{name} {label}: {}", body_json(resp).await);
                let first = intake.try_recv().unwrap();
                if name == "legacy-bos" {
                    assert!(
                        first.stops.iter().any(|s| s == "[INST]"),
                        "raw legacy chat should merge template stops: {:?}",
                        first.stops
                    );
                }
                let ids: Vec<u32> = first
                    .ids
                    .into_iter()
                    .map(|id| u32::try_from(id).unwrap())
                    .collect();
                reference::assert_ids(&ids, case);
                let before = encodes.load(Ordering::Relaxed);
                // Append a sentinel token so `forwarded_ids != ids`: if either
                // the typed handler or `lowered::chat` re-encoded `messages`
                // instead of forwarding `input_ids`, the length mismatch fails.
                let mut forwarded_ids = ids.clone();
                forwarded_ids.push(7);
                body["input_ids"] = json!(forwarded_ids);
                body["n"] = 2.into();
                body["stop"] = json!(["end"]);
                let resp = post_json(app.clone(), "/v1/chat/completions", body).await;
                let status = resp.status();
                let response = body_json(resp).await;
                assert_eq!(status, 200, "{label}: {response}");
                assert_eq!(response["choices"].as_array().unwrap().len(), 2);
                for _ in 0..2 {
                    let observed = intake.try_recv().unwrap();
                    assert!(observed.pretokenized, "{label}");
                    assert_eq!(json!(observed.ids), json!(forwarded_ids));
                    assert!(observed.stops.iter().any(|s| s == "end"));
                    if name == "legacy-bos" {
                        assert!(
                            !observed.stops.iter().any(|s| s == "[INST]"),
                            "pretokenized input_ids must not inject legacy template stops: {:?}",
                            observed.stops
                        );
                    }
                }
                let resp = post_json(app, "/generate", json!({"input_ids": forwarded_ids})).await;
                assert_eq!(resp.status(), 200);
                let observed = intake.try_recv().unwrap();
                assert!(observed.pretokenized);
                assert_eq!(json!(observed.ids), json!(forwarded_ids));
                assert!(intake.is_empty());
                assert_eq!(
                    encodes.load(Ordering::Relaxed),
                    before,
                    "forwarded {label} encoded again"
                );
            }
        }
    }
}

#[tokio::test]
async fn legacy_template_stops_honor_ignore_eos() {
    // Legacy templates never enable OpenAI lowering (`supports_openai_lowering() == false`).
    let legacy = reference::fixture("legacy-bos");
    let (legacy_app, legacy_intake, _) = app(&legacy, TINY, &Value::Null, false);

    let resp = post_json(
        legacy_app.clone(),
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
            "ignore_eos": true,
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let observed = legacy_intake.try_recv().unwrap();
    assert!(
        observed.ignore_eos,
        "ignore_eos=true must propagate to sampling_params.ignore_eos"
    );
    assert!(
        !observed.stops.iter().any(|s| s == "[INST]"),
        "ignore_eos=true must skip legacy template stops: {:?}",
        observed.stops
    );

    let resp = post_json(
        legacy_app.clone(),
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
            "ignore_eos": false,
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let observed = legacy_intake.try_recv().unwrap();
    assert!(
        !observed.ignore_eos,
        "ignore_eos=false must keep sampling_params.ignore_eos=false"
    );
    assert!(
        observed.stops.iter().any(|s| s == "[INST]"),
        "ignore_eos=false should merge legacy template stops: {:?}",
        observed.stops
    );

    // Lowering-capable Jinja exercises both typed (`lowering=false`) and lowered (`lowering=true`)
    // `ignore_eos` propagation and validation.
    let jinja = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        let (app, intake, _) = app(&jinja, TINY, &Value::Null, lowering);
        for flag in [true, false] {
            let resp = post_json(
                app.clone(),
                "/v1/chat/completions",
                json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "red"}],
                    "ignore_eos": flag,
                }),
            )
            .await;
            assert_eq!(resp.status(), 200, "lowering={lowering} ignore_eos={flag}");
            let observed = intake.try_recv().unwrap();
            assert_eq!(observed.ignore_eos, flag, "lowering={lowering}");
        }

        // Invalid `ignore_eos` values (including explicit `null`) must be
        // rejected with 400 rather than ignored or coerced to false.
        for bad in [json!(null), json!("not-a-bool")] {
            let resp = post_json(
                app.clone(),
                "/v1/chat/completions",
                json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "red"}],
                    "ignore_eos": bad,
                }),
            )
            .await;
            assert_eq!(resp.status(), 400, "lowering={lowering} ignore_eos={bad}");
            let err = body_json(resp).await;
            let msg = err["error"]["message"].as_str().unwrap_or("");
            assert!(
                msg.contains("ignore_eos") && msg.contains("expected a boolean"),
                "lowering={lowering} ignore_eos={bad}: {err}"
            );
            assert!(intake.is_empty());
        }
    }
}

#[tokio::test]
async fn tool_schema_patterns_are_validated_on_raw_and_pretokenized_chat() {
    let fixture = reference::fixture("shared-jinja");
    for (name, expected_error) in [
        ("schema_valid_object", None),
        (
            "schema_invalid_type",
            Some("Tool 0 function has invalid 'parameters' schema"),
        ),
        ("schema_property_named_pattern", None),
        ("schema_pattern_declines", None),
        (
            "schema_pattern_then_invalid_tool",
            Some("Tool 1 function has invalid 'parameters' schema"),
        ),
    ] {
        let case = reference::case(&fixture, name);
        let template = case["chat_template"]
            .as_str()
            .unwrap_or(fixture["chat_template"].as_str().unwrap());
        for lowering in [false, true] {
            let formatter = super::test_utils::checkpoint_formatter(&fixture["config"], template);
            let (app, intake, encodes) =
                app_with_formatter(formatter, TINY, &Value::Null, lowering, Some("qwen25"));
            let mut body = case["request"].clone();
            body["model"] = "model".into();
            for supplied_ids in [false, true] {
                if supplied_ids {
                    body["input_ids"] = json!([2, 3]);
                }
                let before = encodes.load(Ordering::Relaxed);
                let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                let status = response.status();
                let result = body_json(response).await;
                if let Some(expected) = expected_error {
                    assert_eq!(
                        status, 400,
                        "{name} lowering={lowering} ids={supplied_ids}: {result}"
                    );
                    assert!(
                        result["error"]["message"]
                            .as_str()
                            .unwrap()
                            .contains(expected),
                        "{result}"
                    );
                    assert!(intake.is_empty());
                } else {
                    assert_eq!(
                        status, 200,
                        "{name} lowering={lowering} ids={supplied_ids}: {result}"
                    );
                    let observed = intake.try_recv().unwrap();
                    if supplied_ids {
                        assert_eq!(observed.ids, [2, 3]);
                        assert_eq!(encodes.load(Ordering::Relaxed), before);
                    } else {
                        assert_eq!(json!(observed.ids), case["token_ids"], "{name}");
                    }
                }
            }
        }
    }

    // Native Kimi K3 also respects `allow_unverified_schema_regex` while
    // rejecting invalid schemas; keep `[UNK]` non-special for its control guard.
    let kimi_tok_dir =
        std::env::temp_dir().join(format!("sglang-server-kimi-schema-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kimi_tok_dir);
    std::fs::create_dir_all(&kimi_tok_dir).unwrap();
    std::fs::write(
        kimi_tok_dir.join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"red":1},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    let kimi_tok = Arc::new(DynamoTokenizer::load(kimi_tok_dir.to_str().unwrap(), None).unwrap());
    let _ = std::fs::remove_dir_all(&kimi_tok_dir);
    for lowering in [false, true] {
        let (app, intake, _) = app_with_tokenizer(
            ChatFormatter::KimiK3,
            kimi_tok.clone(),
            &Value::Null,
            lowering,
            Some("kimi_k3"),
        );
        let regex_case = reference::case(&fixture, "schema_pattern_declines");
        let mut body = regex_case["request"].clone();
        body["model"] = "model".into();
        for supplied_ids in [false, true] {
            if supplied_ids {
                body["input_ids"] = json!([2, 3]);
            }
            let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
            assert_eq!(
                response.status(),
                200,
                "kimi_k3 regex lowering={lowering} ids={supplied_ids}: {}",
                body_json(response).await
            );
            let _ = intake.try_recv().unwrap();
        }

        let invalid_case = reference::case(&fixture, "schema_pattern_then_invalid_tool");
        let mut invalid = invalid_case["request"].clone();
        invalid["model"] = "model".into();
        let response = post_json(app, "/v1/chat/completions", invalid).await;
        assert_eq!(
            response.status(),
            400,
            "kimi_k3 invalid lowering={lowering}"
        );
        let result = body_json(response).await;
        assert!(
            result["error"]["message"]
                .as_str()
                .unwrap()
                .contains("Tool 1 function has invalid 'parameters' schema"),
            "{result}"
        );
        assert!(intake.is_empty());
    }
}

#[tokio::test]
async fn raw_roles_preserve_model_validation_and_full_history_on_fallback() {
    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    for lowering in [false, true] {
        let formatter = super::test_utils::checkpoint_formatter(
            &minimax["config"],
            minimax["chat_template"].as_str().unwrap(),
        );
        let (app, intake, _) = app_with_formatter(formatter, TINY, &Value::Null, lowering, None);
        for name in ["root_not_first", "two_roots"] {
            let case = reference::case(&minimax, name);
            let mut body = case["request"].clone();
            body["model"] = "model".into();
            let response = post_json(app.clone(), "/v1/chat/completions", body).await;
            assert_eq!(response.status(), 400);
            let message = body_json(response).await;
            let expected = case["error"]
                .as_str()
                .unwrap()
                .strip_prefix("ValueError: ")
                .unwrap();
            assert!(
                message["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains(expected),
                "{message}"
            );
        }
        assert!(intake.is_empty());

        // A compat-only formatter (`jinja: None`) declines strict rendering (`NeedsRenderFallback`).
        // Never render the empty message list from the generation-only view as a compatibility prompt.
        let compat_formatter = super::test_utils::checkpoint_formatter(
            &json!({"model_type":"llama"}),
            "[THINK]{{ reasoning_effort | default('') }}{{ messages[0].content }}",
        );
        let (app, intake, _) = app_with_formatter(
            compat_formatter,
            TINY,
            &Value::Null,
            lowering,
            Some("qwen25"),
        );
        let body = json!({"model":"model","messages":[{"role":"latest_reminder","content":"red"}]});
        let response = post_json(app.clone(), "/v1/chat/completions", body).await;
        assert_eq!(response.status(), 400);
        let error = body_json(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("unknown variant `latest_reminder`"),
            "{error}"
        );
        assert!(intake.is_empty());

        // Developer message-level tools cannot be silently dropped on compat fallback.
        let dev_tools = json!({
            "model": "model",
            "messages": [
                {
                    "role": "developer",
                    "content": "be brief",
                    "tools": [{"type": "function", "function": {"name": "ping"}}],
                },
                {"role": "user", "content": "red"},
            ],
        });
        let response = post_json(app.clone(), "/v1/chat/completions", dev_tools).await;
        assert_eq!(response.status(), 400, "lowering={lowering}");
        let error = body_json(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("non-system message-level tools"),
            "{error}"
        );
        assert!(intake.is_empty());

        // When lowering declines rendering (`render_declined`) on a
        // `ValidatedChat` history whose shape Dynamo also accepts (object
        // tool-call arguments with an `id`), compat rendering succeeds.
        let body = json!({
            "model": "model",
            "messages": [
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {"x": 1}}}
                ]},
            ],
        });
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), 200, "lowering={lowering}");
        let observed = intake.try_recv().unwrap();
        assert!(!observed.ids.is_empty());
        assert!(intake.is_empty());

        // Server-default `chat_template` override must fail rather than
        // silently rendering the compiled checkpoint template via compat.
        let strict_formatter = super::test_utils::checkpoint_formatter(
            &json!({"model_type":"llama"}),
            "{{ messages[0].content }}",
        );
        let (override_app, override_intake, _) = app_with_formatter(
            strict_formatter,
            TINY,
            &json!({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
            lowering,
            None,
        );
        let override_body =
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}]});
        let response = post_json(override_app, "/v1/chat/completions", override_body).await;
        assert_eq!(response.status(), 400, "lowering={lowering}");
        let error = body_json(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("chat_template_kwargs.chat_template"),
            "{error}"
        );
        assert!(override_intake.is_empty());
    }
}

#[tokio::test]
async fn raw_role_projection_keeps_message_tools_and_media_validation() {
    let fixture = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        let (app, intake, _) = app(&fixture, TINY, &Value::Null, lowering);
        let body = json!({"model":"model","messages":[
            {"role":"root","content":"red","tools":[{"type":"function","function":{"name":"ping"}}]},
            {"role":"user","content":"blue"}
        ]});
        let response = post_json(app.clone(), "/v1/chat/completions", body).await;
        assert_eq!(response.status(), 400);
        let error = body_json(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("tool-call-parser"),
            "{error}"
        );

        let body = json!({"model":"model","messages":[
            {"role":"developer","content":"red","tools":[{"type":"function","function":{"name":"ping"}}]},
            {"role":"user","content":"blue"}
        ]});
        let response = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
        assert_eq!(response.status(), 400);
        let error = body_json(response).await;
        assert!(
            error["error"]["message"]
                .as_str()
                .unwrap()
                .contains("tool-call-parser"),
            "{error}"
        );
        // With a tool parser configured, developer message-level tools succeed on
        // both raw rendering and pretokenized `input_ids`.
        let formatter = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: TINY.into(),
            ..Default::default()
        })
        .0
        .unwrap();
        let (with_parser, parser_intake, _) =
            app_with_formatter(formatter, TINY, &Value::Null, lowering, Some("qwen25"));
        let resp = post_json(with_parser.clone(), "/v1/chat/completions", body.clone()).await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let _ = parser_intake.try_recv().unwrap();
        let mut pretok = body;
        pretok["input_ids"] = json!([2, 3]);
        let resp = post_json(with_parser, "/v1/chat/completions", pretok).await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let _ = parser_intake.try_recv().unwrap();

        let body = json!({"model":"model","messages":[
            {"role":"latest_reminder","content":"red"},
            {"role":"user","content":[{"type":"image_url","image_url":{"url":"image.png"}}]}
        ]});
        let response = post_json(app, "/v1/chat/completions", body).await;
        assert_eq!(response.status(), 400);
        let error = body_json(response).await;
        let msg = error["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("image, audio, video, and file message content is not supported"),
            "{error}"
        );
        assert!(intake.is_empty());
    }
}

#[test]
fn configured_template_and_parsers_keep_the_worker_formatter() {
    let mut args = (*server_args()).clone();
    args.tokenizer_path = TINY.into();
    // On a non-Kimi HF Jinja checkpoint, `kimi_k3` keeps the checkpoint compat
    // formatter with strict Jinja disabled rather than emitting Kimi wire tags.
    args.tool_call_parser = Some("kimi_k3".into());
    let kimi_on_tiny = super::load_chat_support(&args).unwrap();
    assert!(kimi_on_tiny.allows_compat_fallback());
    let req = json!({"messages": [{"role": "user", "content": "red"}]});
    assert!(matches!(
        kimi_on_tiny.prepare_chat(&req, &Default::default()),
        Err(sglang_processor::TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests")
    ));

    // `tool_call_parser = "deepseekv32"` overrides a non-legacy checkpoint to
    // the DeepSeek-V3.2 compatibility formatter.
    args.tool_call_parser = Some("deepseekv32".into());
    let deepseek_v32 = super::load_chat_support(&args).unwrap();
    assert!(matches!(
        deepseek_v32,
        ChatFormatter::HuggingFace { jinja: None, .. }
    ));

    // `chat_template` selects the legacy formatter and `reasoning_parser` is
    // forwarded into formatter selection: `deepseek-r1` triggers a legacy
    // reasoning-prefix decline, whereas `None` renders directly.
    args.tool_call_parser = None;
    args.chat_template = Some("llama-2".into());
    args.reasoning_parser = Some("deepseek-r1".into());
    let legacy_with_reasoning = super::load_chat_support(&args).unwrap();
    assert!(matches!(legacy_with_reasoning, ChatFormatter::Legacy(_)));
    assert!(matches!(
        legacy_with_reasoning.prepare_chat(&req, &Default::default()),
        Err(sglang_processor::TemplateError::NeedsRenderFallback { message })
            if message.contains("Python legacy reasoning prefix")
    ));
    args.reasoning_parser = None;
    let legacy_without_reasoning = super::load_chat_support(&args).unwrap();
    assert!(
        legacy_without_reasoning
            .prepare_chat(&req, &Default::default())
            .is_ok()
    );
}

#[tokio::test]
async fn parallel_choices_encode_the_shared_raw_prompt_once() {
    let fixture = reference::fixture("legacy-bos");
    let case = reference::case(&fixture, "legacy_bos");
    let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, false);
    let mut body = case["request"].clone();
    body["model"] = "model".into();
    body["n"] = 2.into();
    assert_eq!(
        post_json(app, "/v1/chat/completions", body).await.status(),
        200
    );
    assert_eq!(encodes.load(Ordering::Relaxed), 1);
    for _ in 0..2 {
        let observed = intake.try_recv().unwrap();
        assert!(observed.pretokenized);
        assert_eq!(json!(observed.ids), case["token_ids"]);
    }
}

#[tokio::test]
async fn parallel_choices_check_the_prompt_budget_before_generation() {
    let fixture = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        // 20_000 tokens at n=128 sits strictly between `size_of::<Value>()`'s
        // 16_384 cap (`lowered::chat`) and `size_of::<i64>()`'s 65_536 cap (typed `chat.rs`).
        // Caller-supplied `input_ids` always falls back from `lowered::chat` to `chat.rs`,
        // so text under `lowering=true` hits 400 while typed text and `input_ids` succeed 200.
        for supplied in [true, false] {
            let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, lowering);
            let mut body = json!({
                "model": "model", "messages": [{"role": "user", "content": "red"}], "n": 128,
            });
            if supplied {
                body["input_ids"] = json!(vec![7; 20_000]);
            } else {
                body["messages"][0]["content"] = "red ".repeat(20_000).into();
            }
            let response = post_json(app, "/v1/chat/completions", body).await;
            if lowering && !supplied {
                assert_eq!(response.status(), 400, "lowering=true text");
                let err = body_json(response).await;
                let msg = err["error"]["message"]
                    .as_str()
                    .or_else(|| err["message"].as_str())
                    .unwrap_or("");
                assert!(msg.contains("broadcast"), "{err}");
                assert!(intake.is_empty());
                assert_eq!(encodes.load(Ordering::Relaxed), 0);
            } else {
                assert_eq!(
                    response.status(),
                    200,
                    "lowering={lowering} supplied={supplied}"
                );
                let payload = body_json(response).await;
                assert_eq!(payload["choices"].as_array().unwrap().len(), 128);
                assert_eq!(encodes.load(Ordering::Relaxed), usize::from(!supplied));
                for _ in 0..128 {
                    let observed = intake.try_recv().unwrap();
                    assert!(observed.pretokenized);
                }
                assert!(intake.is_empty());
            }
        }

        // 70_000 tokens at n=128 exceeds both caps on both paths.
        for supplied in [true, false] {
            let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, lowering);
            let mut body = json!({
                "model": "model", "messages": [{"role": "user", "content": "red"}], "n": 128,
            });
            if supplied {
                body["input_ids"] = json!(vec![7; 70_000]);
            } else {
                body["messages"][0]["content"] = "red ".repeat(70_000).into();
            }
            let response = post_json(app, "/v1/chat/completions", body).await;
            assert_eq!(
                response.status(),
                400,
                "lowering={lowering} supplied={supplied}"
            );
            let err = body_json(response).await;
            let msg = err["error"]["message"]
                .as_str()
                .or_else(|| err["message"].as_str())
                .unwrap_or("");
            assert!(msg.contains("broadcast"), "{err}");
            assert!(intake.is_empty());
            assert_eq!(
                encodes.load(Ordering::Relaxed),
                usize::from(!lowering && !supplied)
            );
        }
    }
}

#[tokio::test]
async fn empty_input_ids_returns_400_and_token_id_stops_keep_upstream_behavior() {
    let jinja = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        let (app, intake, _) = app(&jinja, TINY, &Value::Null, lowering);
        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "input_ids": [],
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("input_ids cannot be empty"),
            "{err}"
        );
        assert!(intake.is_empty());

        let resp = post_json(
            app,
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "stop": [1, 2],
            }),
        )
        .await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let observed = intake.try_recv().unwrap();
        assert_eq!(
            observed.stop_token_ids,
            Some(vec![1, 2]),
            "explicit token-id stops must reach sampling_params.stop_token_ids (lowering={lowering})"
        );
        assert!(
            observed.stops.is_empty(),
            "explicit token-id stops keep upstream behavior without injecting string stops: {:?}",
            observed.stops
        );
    }

    // Legacy templates also preserve token-id stops without merging string stops.
    let legacy = reference::fixture("legacy-bos");
    let (legacy_app, legacy_intake, _) = app(&legacy, TINY, &Value::Null, false);
    let resp = post_json(
        legacy_app,
        "/v1/chat/completions",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
            "stop": [1, 2],
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let observed = legacy_intake.try_recv().unwrap();
    assert_eq!(observed.stop_token_ids, Some(vec![1, 2]));
    assert!(observed.stops.is_empty());
}

#[tokio::test]
async fn tokenize_always_uses_tokenizer_pool_even_with_lowering_enabled() {
    let fixture = reference::fixture("shared-jinja");
    let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, true);
    let resp = post_json(
        app,
        "/v1/tokenize",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
        }),
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        body_json(resp).await["tokens"],
        reference::case(&fixture, "checkpoint_verbatim")["token_ids"]
    );
    assert!(intake.is_empty());
    assert_eq!(
        encodes.load(Ordering::Relaxed),
        1,
        "/v1/tokenize must route through the tokenizer pool"
    );
}

async fn assert_chat_modes_agree(
    label: &str,
    messages: &Value,
    mut build_app: impl FnMut(bool) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>),
) {
    let mut expected_ids = None;
    for (mode, lowering, force_fallback) in [
        ("lowered", true, false),
        ("typed", false, false),
        ("lowered_fallback", true, true),
    ] {
        let (app, intake, _) = build_app(lowering);
        let mut body = json!({"model": "model", "messages": messages});
        if force_fallback {
            body["return_meta_info"] = json!(true);
        }
        let resp = post_json(app, "/v1/chat/completions", body).await;
        let status = resp.status();
        let payload = body_json(resp).await;
        assert_eq!(status, 200, "{label} ({mode}): {payload}");
        let observed = intake.try_recv().unwrap();
        assert_eq!(
            observed.pretokenized,
            lowering && !force_fallback,
            "{label} ({mode}) took wrong path"
        );
        assert!(!observed.ids.is_empty(), "{label} ({mode})");
        if let Some(expected) = &expected_ids {
            assert_eq!(
                &observed.ids, expected,
                "{label} ({mode}) token ids drifted"
            );
        } else {
            expected_ids = Some(observed.ids);
        }
    }
}

#[tokio::test]
async fn sglang_message_shapes_agree_between_lowered_and_typed_chat() {
    let template = "{% for m in messages %}{{ m.role }} \
        {% if m.reasoning_content %}{{ m.reasoning_content }} {% endif %}\
        {% if m.content %}{{ m.content }} {% endif %}\
        {% if m.tool_calls %}{% for tc in m.tool_calls %}\
        {{ tc.function.name }} {{ tc.function.arguments }} {% endfor %}{% endif %}\
        {% endfor %}";
    let formatter =
        super::test_utils::checkpoint_formatter(&json!({"model_type": "llama"}), template);

    for (label, messages) in [
        (
            "assistant_thinking_part",
            json!([
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": [
                    {"type": "thinking", "thinking": "blue"},
                    {"type": "text", "text": "RED"},
                ]},
                {"role": "user", "content": "BLUE"},
            ]),
        ),
        (
            "assistant_reasoning_part",
            json!([
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": [
                    {"type": "reasoning", "text": "blue"},
                    {"type": "text", "text": "RED"},
                ]},
                {"role": "user", "content": "BLUE"},
            ]),
        ),
        (
            "system_null_content",
            json!([
                {"role": "system", "content": null},
                {"role": "user", "content": "red"},
            ]),
        ),
        (
            "system_omitted_content",
            json!([
                {"role": "system"},
                {"role": "user", "content": "red"},
            ]),
        ),
        (
            "developer_null_content",
            json!([
                {"role": "developer", "content": null},
                {"role": "user", "content": "red"},
            ]),
        ),
        (
            "tool_call_object_arguments",
            json!([
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"type": "function", "function": {"name": "red", "arguments": {"blue": "RED"}}}
                ]},
                {"role": "tool", "content": "blue"},
            ]),
        ),
    ] {
        assert_chat_modes_agree(label, &messages, |lowering| {
            app_with_formatter(formatter.clone(), TINY, &Value::Null, lowering, None)
        })
        .await;
    }

    // `tool_reference` content parts succeed identically on lowered, non-lowered,
    // and lowered-fallback paths for templates that accept them (MiniMax-M3).
    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    let minimax_formatter = super::test_utils::checkpoint_formatter(
        &minimax["config"],
        minimax["chat_template"].as_str().unwrap(),
    );
    let tool_ref_messages = json!([
        {"role": "user", "content": [
            {"type": "text", "text": "red"},
            {"type": "tool_reference", "name": "blue"},
        ]}
    ]);
    assert_chat_modes_agree("tool_reference", &tool_ref_messages, |lowering| {
        app_with_formatter(
            minimax_formatter.clone(),
            TINY,
            &Value::Null,
            lowering,
            None,
        )
    })
    .await;

    // Invalid thinking parts must still be rejected with 400 on both paths.
    for (label, messages, expected_substr) in [
        (
            "non_assistant_thinking",
            json!([{"role": "user", "content": [{"type": "thinking", "thinking": "blue"}]}]),
            "ChatCompletionRequestUserMessageContent",
        ),
        (
            "malformed_assistant_thinking",
            json!([
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]},
            ]),
            "invalid chat message at index 1",
        ),
    ] {
        for lowering in [false, true] {
            let (app, intake, _) =
                app_with_formatter(formatter.clone(), TINY, &Value::Null, lowering, None);
            let resp = post_json(
                app,
                "/v1/chat/completions",
                json!({"model": "model", "messages": messages}),
            )
            .await;
            assert_eq!(resp.status(), 400, "{label} lowering={lowering}");
            let err = body_json(resp).await;
            assert!(
                err["error"]["message"]
                    .as_str()
                    .unwrap_or("")
                    .contains(expected_substr),
                "{label} lowering={lowering}: {err}"
            );
            assert!(intake.is_empty());
        }
    }
}

#[tokio::test]
async fn user_message_tools_and_partial_match_across_lowered_and_fallback_chat() {
    let fixture = reference::fixture("shared-jinja");
    for (label, message) in [
        (
            "user_tools",
            json!({"role": "user", "content": "hi", "tools": []}),
        ),
        (
            "user_partial",
            json!({"role": "user", "content": "hi", "partial": false}),
        ),
        (
            "system_partial",
            json!({"role": "system", "content": "be brief", "partial": false}),
        ),
    ] {
        let messages = if label == "system_partial" {
            json!([message, {"role": "user", "content": "hi"}])
        } else {
            json!([message])
        };
        assert_chat_modes_agree(label, &messages, |lowering| {
            app(&fixture, TINY, &Value::Null, lowering)
        })
        .await;
    }
}

#[tokio::test]
async fn pretokenized_input_ids_validates_model_rules_and_media_gate() {
    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    let minimax_formatter = super::test_utils::checkpoint_formatter(
        &minimax["config"],
        minimax["chat_template"].as_str().unwrap(),
    );
    let jinja_formatter = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: TINY.into(),
        model_path: TINY.into(),
        ..Default::default()
    })
    .0
    .unwrap();
    let tokenizer = Arc::new(DynamoTokenizer::load(TINY, None).unwrap());

    for lowering in [false, true] {
        // (a) Pretokenized model validation rejects MiniMax-M3 `[user, root]` before intake.
        let (mm_app, mm_intake, _) = app_with_options(
            minimax_formatter.clone(),
            tokenizer.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        let resp = post_json(
            mm_app,
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [
                    {"role": "user", "content": "red"},
                    {"role": "root", "content": "sys"},
                ],
                "input_ids": [2, 3],
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("root"),
            "lowering={lowering}: {err}"
        );
        assert!(mm_intake.is_empty());

        // (a2) Untrusted per-request `chat_template_kwargs.chat_template` is rejected with `input_ids`.
        let (text_app, text_intake, _) = app_with_options(
            jinja_formatter.clone(),
            tokenizer.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        let resp = post_json(
            text_app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "chat_template_kwargs": {"chat_template": "{{ messages }}"},
                "input_ids": [2, 3],
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("Request-supplied chat_template is not allowed"),
            "lowering={lowering}: {err}"
        );
        assert!(text_intake.is_empty());

        // (a3) Model-specific pretokenized effort check (`gpt_oss` rejects kwargs `reasoning_effort: "none"`).
        let gpt_oss_formatter = super::test_utils::checkpoint_formatter(
            &json!({"model_type": "gpt_oss"}),
            "{{ messages[0].content }}",
        );
        let (gpt_app, gpt_intake, _) = app_with_options(
            gpt_oss_formatter,
            tokenizer.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        let resp = post_json(
            gpt_app,
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "chat_template_kwargs": {"reasoning_effort": "none"},
                "input_ids": [2, 3],
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("Harmony"),
            "lowering={lowering}: {err}"
        );
        assert!(gpt_intake.is_empty());

        // (b) Pretokenized `input_ids` + `image_url` is rejected on a text-only model.
        let media_pretok = json!({
            "model": "model",
            "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "image.png"}},
            ]}],
            "input_ids": [2, 3],
        });
        let resp = post_json(text_app, "/v1/chat/completions", media_pretok.clone()).await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("image, audio, video, and file message content is not supported"),
            "lowering={lowering}: {err}"
        );
        assert!(text_intake.is_empty());

        // (c) On a multimodal model, supplied `input_ids` with `image_url` succeeds
        // and forwards the IDs without collecting media (`mm == None`, `encodes == 0`).
        let (vl_app, vl_intake, vl_encodes) = app_with_options(
            jinja_formatter.clone(),
            tokenizer.clone(),
            &Value::Null,
            lowering,
            None,
            true,
            false,
        );
        let resp = post_json(vl_app, "/v1/chat/completions", media_pretok).await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let observed = vl_intake.try_recv().unwrap();
        assert!(observed.pretokenized, "lowering={lowering}");
        assert_eq!(observed.ids, [2, 3], "lowering={lowering}");
        assert!(
            !observed.has_mm,
            "pretokenized input_ids must not attach GenerateRequest.mm (lowering={lowering})"
        );
        assert_eq!(vl_encodes.load(Ordering::Relaxed), 0);
        assert!(vl_intake.is_empty());
    }
}

#[tokio::test]
async fn typed_chat_validates_metadata_flags_and_validated_history_retries_effort() {
    let fixture = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        let (app, intake, _) = app(&fixture, TINY, &Value::Null, lowering);

        // `ChatHistory::Typed` rejects metadata-only flags without `return_meta_info=true`.
        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "return_sampling_mask": true,
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("return_sampling_mask requires return_meta_info=true"),
            "lowering={lowering}: {err}"
        );

        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "return_meta_info": null,
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        let msg = err["error"]["message"].as_str().unwrap_or("");
        assert!(
            msg.contains("return_meta_info") && msg.contains("expected a boolean"),
            "lowering={lowering}: {err}"
        );
        assert!(intake.is_empty());

        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "return_sampling_mask": true,
                "return_meta_info": true,
            }),
        )
        .await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let _ = intake.try_recv().unwrap();

        // `deserialize_validated_chat_request` retries SGLang `reasoning_effort`
        // forms (`"off"`, numeric `0.5`) on `ChatHistory::Validated` (`root` and `input_ids`)
        // and rejects invalid effort values.
        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [
                    {"role": "root", "content": "sys"},
                    {"role": "user", "content": "red"},
                ],
                "reasoning_effort": "off",
            }),
        )
        .await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let _ = intake.try_recv().unwrap();

        let resp = post_json(
            app.clone(),
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "user", "content": "red"}],
                "input_ids": [2, 3],
                "reasoning_effort": 0.5,
            }),
        )
        .await;
        assert_eq!(resp.status(), 200, "lowering={lowering}");
        let observed = intake.try_recv().unwrap();
        assert!(observed.pretokenized);
        assert_eq!(observed.ids, [2, 3]);

        let resp = post_json(
            app,
            "/v1/chat/completions",
            json!({
                "model": "model",
                "messages": [{"role": "root", "content": "red"}],
                "reasoning_effort": "bogus",
            }),
        )
        .await;
        assert_eq!(resp.status(), 400, "lowering={lowering}");
        let err = body_json(resp).await;
        assert!(
            err["error"]["message"]
                .as_str()
                .unwrap_or("")
                .contains("invalid reasoning effort"),
            "lowering={lowering}: {err}"
        );
        assert!(intake.is_empty());
    }
}

#[tokio::test]
async fn parallel_choices_preserve_multimodal_path_and_propagate_tokenize_overload() {
    let formatter = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: TINY.into(),
        model_path: TINY.into(),
        ..Default::default()
    })
    .0
    .unwrap();
    let tokenizer = Arc::new(DynamoTokenizer::load(TINY, None).unwrap());

    // Multimodal `n = 2` keeps prompts on the MM path without calling `tokenize_chat`
    // (proven by `fail_tokenize_overloaded = true` still returning 200).
    let vl_formatter = super::test_utils::checkpoint_formatter(
        &json!({"model_type": "qwen2_vl"}),
        "{% for m in messages %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'image_url' %}<image>{% endif %}{% endfor %}{% endfor %}",
    );
    for lowering in [false, true] {
        let (vl_app, vl_intake, _) = app_with_options(
            vl_formatter.clone(),
            tokenizer.clone(),
            &Value::Null,
            lowering,
            None,
            true,
            true,
        );
        let resp = post_json(
            vl_app,
            "/v1/chat/completions",
            json!({
                "model": "model",
                "n": 2,
                "messages": [{"role": "user", "content": [
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                    {"type": "text", "text": "red"},
                ]}],
            }),
        )
        .await;
        let status = resp.status();
        let payload = body_json(resp).await;
        assert_eq!(status, 200, "lowering={lowering}: {payload}");
        assert_eq!(payload["choices"].as_array().unwrap().len(), 2);
        for _ in 0..2 {
            let observed = vl_intake.try_recv().unwrap();
            assert!(!observed.pretokenized, "lowering={lowering}");
            assert!(observed.has_mm, "lowering={lowering}");
        }
        assert!(vl_intake.is_empty());
    }

    // Text `n = 2` propagates 503 overload from `core.tokenize_chat` without submitting generation.
    let (overloaded_app, intake, _) =
        app_with_options(formatter, tokenizer, &Value::Null, false, None, false, true);
    let resp = post_json(
        overloaded_app,
        "/v1/chat/completions",
        json!({
            "model": "model",
            "n": 2,
            "messages": [{"role": "user", "content": "red"}],
        }),
    )
    .await;
    assert_eq!(resp.status(), 503);
    let err = body_json(resp).await;
    assert!(
        err["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("to_scheduler channel full"),
        "{err}"
    );
    assert!(intake.is_empty());
}
