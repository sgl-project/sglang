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

use super::host_parity as reference;
use super::test_utils::{
    app_state, body_json, checkpoint_formatter, chunk, intake_core_handle, post_json, server_args,
};
use super::{OpenAiChat, routes};
use crate::message::request::{RequestKind, TokenizeInput};
use crate::message::response::ResponseItem;
use crate::tokenizer_manager::wiring::TmEvent;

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

fn app_with(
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
        assert!(formatter.supports_openai_lowering());
    }
    settings.openai_chat =
        lowering.then(|| OpenAiChat::new(&settings.server_args, &formatter, tokenizer.clone()));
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
    let tokenizer = Arc::new(DynamoTokenizer::load(source, None).unwrap());
    app_with(formatter, tokenizer, defaults, lowering, None, false, false)
}

fn tiny_tok() -> Arc<DynamoTokenizer> {
    Arc::new(DynamoTokenizer::load(TINY, None).unwrap())
}

async fn assert_chat_400(
    app: Router,
    body: Value,
    expected: &str,
    intake: &flume::Receiver<Intake>,
) {
    let resp = post_json(app, "/v1/chat/completions", body).await;
    assert_eq!(resp.status(), 400);
    let err = body_json(resp).await;
    let msg = err["error"]["message"]
        .as_str()
        .or_else(|| err["message"].as_str())
        .unwrap_or("");
    assert!(msg.contains(expected), "expected {expected:?} in {err}");
    assert!(intake.is_empty());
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
                    let fmt = checkpoint_formatter(&fixture["config"], template);
                    let tok = Arc::new(DynamoTokenizer::load(source, None).unwrap());
                    app_with(fmt, tok, defaults, lowering, None, false, false)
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
                    let expected = case["render_fallback"].as_str().unwrap_or_else(|| {
                        case["error"]
                            .as_str()
                            .unwrap()
                            .strip_prefix("ValueError: ")
                            .unwrap()
                            .trim_end_matches('.')
                    });
                    assert!(msg.contains(expected), "{name} {label}: {err}");
                    assert!(intake.is_empty());
                    continue;
                }
                assert_eq!(resp.status(), 200, "{name} {label}");
                let first = intake.try_recv().unwrap();
                if name == "legacy-bos" {
                    assert!(first.stops.iter().any(|s| s == "[INST]"));
                }
                let ids: Vec<u32> = first
                    .ids
                    .into_iter()
                    .map(|id| u32::try_from(id).unwrap())
                    .collect();
                reference::assert_ids(&ids, case);
                let before = encodes.load(Ordering::Relaxed);
                let mut forwarded_ids = ids;
                forwarded_ids.push(7);
                body["input_ids"] = json!(forwarded_ids);
                body["n"] = 2.into();
                body["stop"] = json!(["end"]);
                let resp = post_json(app.clone(), "/v1/chat/completions", body).await;
                assert_eq!(resp.status(), 200, "{label}");
                assert_eq!(
                    body_json(resp).await["choices"].as_array().unwrap().len(),
                    2
                );
                for _ in 0..2 {
                    let obs = intake.try_recv().unwrap();
                    assert!(obs.pretokenized && json!(obs.ids) == json!(forwarded_ids));
                    assert!(obs.stops.iter().any(|s| s == "end"));
                    if name == "legacy-bos" {
                        assert!(!obs.stops.iter().any(|s| s == "[INST]"));
                    }
                }
                let resp = post_json(app, "/generate", json!({"input_ids": forwarded_ids})).await;
                assert_eq!(resp.status(), 200);
                let obs = intake.try_recv().unwrap();
                assert!(obs.pretokenized && json!(obs.ids) == json!(forwarded_ids));
                assert!(intake.is_empty());
                assert_eq!(encodes.load(Ordering::Relaxed), before);
            }
        }
    }
}

#[tokio::test]
async fn legacy_template_stops_and_ignore_eos_and_stop_token_ids() {
    let legacy = reference::fixture("legacy-bos");
    let (legacy_app, legacy_intake, _) = app(&legacy, TINY, &Value::Null, false);
    for ignore_eos in [true, false] {
        let resp = post_json(
            legacy_app.clone(),
            "/v1/chat/completions",
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "ignore_eos": ignore_eos}),
        )
        .await;
        assert_eq!(resp.status(), 200);
        let obs = legacy_intake.try_recv().unwrap();
        assert_eq!(obs.ignore_eos, ignore_eos);
        assert_eq!(obs.stops.iter().any(|s| s == "[INST]"), !ignore_eos);
    }
    let resp = post_json(
        legacy_app,
        "/v1/chat/completions",
        json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "stop": [1, 2]}),
    )
    .await;
    assert_eq!(resp.status(), 200);
    let obs = legacy_intake.try_recv().unwrap();
    assert_eq!(obs.stop_token_ids, Some(vec![1, 2]));
    assert!(obs.stops.is_empty());

    let jinja = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        let (app, intake, _) = app(&jinja, TINY, &Value::Null, lowering);
        for flag in [true, false] {
            let resp = post_json(
                app.clone(),
                "/v1/chat/completions",
                json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "ignore_eos": flag}),
            )
            .await;
            assert_eq!(resp.status(), 200);
            assert_eq!(intake.try_recv().unwrap().ignore_eos, flag);
        }
        for bad in [json!(null), json!("not-a-bool")] {
            assert_chat_400(
                app.clone(),
                json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "ignore_eos": bad}),
                "expected a boolean",
                &intake,
            )
            .await;
        }
        assert_chat_400(
            app.clone(),
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "input_ids": []}),
            "input_ids cannot be empty",
            &intake,
        )
        .await;
        let resp = post_json(
            app,
            "/v1/chat/completions",
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "stop": [1, 2]}),
        )
        .await;
        assert_eq!(resp.status(), 200);
        let obs = intake.try_recv().unwrap();
        assert_eq!(obs.stop_token_ids, Some(vec![1, 2]));
        assert!(obs.stops.is_empty());
    }
}

#[tokio::test]
async fn tool_schema_patterns_are_validated_on_raw_and_pretokenized_chat() {
    let fixture = reference::fixture("shared-jinja");
    let tok = tiny_tok();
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
            let fmt = checkpoint_formatter(&fixture["config"], template);
            let (app, intake, encodes) = app_with(
                fmt,
                tok.clone(),
                &Value::Null,
                lowering,
                Some("qwen25"),
                false,
                false,
            );
            let mut body = case["request"].clone();
            body["model"] = "model".into();
            for supplied_ids in [false, true] {
                if supplied_ids {
                    body["input_ids"] = json!([2, 3]);
                }
                let before = encodes.load(Ordering::Relaxed);
                if let Some(expected) = expected_error {
                    assert_chat_400(app.clone(), body.clone(), expected, &intake).await;
                } else {
                    let resp = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                    assert_eq!(
                        resp.status(),
                        200,
                        "{name} lowering={lowering} ids={supplied_ids}"
                    );
                    let obs = intake.try_recv().unwrap();
                    if supplied_ids {
                        assert_eq!(obs.ids, [2, 3]);
                        assert_eq!(encodes.load(Ordering::Relaxed), before);
                    } else {
                        assert_eq!(json!(obs.ids), case["token_ids"], "{name}");
                    }
                }
            }
        }
    }

    // Native Kimi K3 also honors standalone regex admission while rejecting invalid schemas.
    let kimi_dir =
        std::env::temp_dir().join(format!("sglang-server-kimi-schema-{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&kimi_dir);
    std::fs::create_dir_all(&kimi_dir).unwrap();
    std::fs::write(
        kimi_dir.join("tokenizer.json"),
        r#"{"version":"1.0","truncation":null,"padding":null,"added_tokens":[],"normalizer":null,"pre_tokenizer":{"type":"Whitespace"},"post_processor":null,"decoder":null,"model":{"type":"WordLevel","vocab":{"[UNK]":0,"red":1},"unk_token":"[UNK]"}}"#,
    )
    .unwrap();
    let kimi_tok = Arc::new(DynamoTokenizer::load(kimi_dir.to_str().unwrap(), None).unwrap());
    let _ = std::fs::remove_dir_all(&kimi_dir);
    for lowering in [false, true] {
        let (app, intake, _) = app_with(
            ChatFormatter::KimiK3,
            kimi_tok.clone(),
            &Value::Null,
            lowering,
            Some("kimi_k3"),
            false,
            false,
        );
        let mut body = reference::case(&fixture, "schema_pattern_declines")["request"].clone();
        body["model"] = "model".into();
        for supplied_ids in [false, true] {
            if supplied_ids {
                body["input_ids"] = json!([2, 3]);
            }
            assert_eq!(
                post_json(app.clone(), "/v1/chat/completions", body.clone())
                    .await
                    .status(),
                200
            );
            let _ = intake.try_recv().unwrap();
        }
        let mut invalid =
            reference::case(&fixture, "schema_pattern_then_invalid_tool")["request"].clone();
        invalid["model"] = "model".into();
        assert_chat_400(
            app,
            invalid,
            "Tool 1 function has invalid 'parameters' schema",
            &intake,
        )
        .await;
    }
}

#[tokio::test]
async fn raw_roles_preserve_model_validation_and_full_history_on_fallback() {
    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    let tok = tiny_tok();
    for lowering in [false, true] {
        let fmt = checkpoint_formatter(
            &minimax["config"],
            minimax["chat_template"].as_str().unwrap(),
        );
        let (mm_app, mm_intake, _) =
            app_with(fmt, tok.clone(), &Value::Null, lowering, None, false, false);
        for name in ["root_not_first", "two_roots"] {
            let case = reference::case(&minimax, name);
            let mut body = case["request"].clone();
            body["model"] = "model".into();
            let expected = case["error"]
                .as_str()
                .unwrap()
                .strip_prefix("ValueError: ")
                .unwrap();
            assert_chat_400(mm_app.clone(), body, expected, &mm_intake).await;
        }

        let compat_fmt = checkpoint_formatter(
            &json!({"model_type": "llama"}),
            "[THINK]{{ reasoning_effort | default('') }}{{ messages[0].content }}",
        );
        let (compat_app, compat_intake, _) = app_with(
            compat_fmt,
            tok.clone(),
            &Value::Null,
            lowering,
            Some("qwen25"),
            false,
            false,
        );
        assert_chat_400(
            compat_app.clone(),
            json!({"model": "model", "messages": [{"role": "latest_reminder", "content": "red"}]}),
            "unknown variant `latest_reminder`",
            &compat_intake,
        )
        .await;
        assert_chat_400(
            compat_app.clone(),
            json!({"model": "model", "messages": [
                {"role": "developer", "content": "be brief", "tools": [{"type": "function", "function": {"name": "ping"}}]},
                {"role": "user", "content": "red"},
            ]}),
            "non-system message-level tools",
            &compat_intake,
        )
        .await;
        let resp = post_json(
            compat_app,
            "/v1/chat/completions",
            json!({"model": "model", "messages": [
                {"role": "user", "content": "red"},
                {"role": "assistant", "content": null, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "ping", "arguments": {"x": 1}}}
                ]},
            ]}),
        )
        .await;
        assert_eq!(resp.status(), 200);
        assert!(!compat_intake.try_recv().unwrap().ids.is_empty());

        let (override_app, override_intake, _) = app_with(
            checkpoint_formatter(&json!({"model_type": "llama"}), "{{ messages[0].content }}"),
            tok.clone(),
            &json!({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
            lowering,
            None,
            false,
            false,
        );
        assert_chat_400(
            override_app,
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}]}),
            "chat_template_kwargs.chat_template",
            &override_intake,
        )
        .await;
    }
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
        assert_eq!(resp.status(), 200, "{label} ({mode})");
        let obs = intake.try_recv().unwrap();
        assert_eq!(
            obs.pretokenized,
            lowering && !force_fallback,
            "{label} ({mode})"
        );
        assert!(!obs.ids.is_empty());
        if let Some(expected) = &expected_ids {
            assert_eq!(&obs.ids, expected, "{label} ({mode}) drifted");
        } else {
            expected_ids = Some(obs.ids);
        }
    }
}

#[tokio::test]
async fn sglang_message_shapes_and_roles_agree_across_chat_paths() {
    let tok = tiny_tok();
    let template = "{% for m in messages %}{{ m.role }} \
        {% if m.reasoning_content %}{{ m.reasoning_content }} {% endif %}\
        {% if m.content %}{{ m.content }} {% endif %}\
        {% if m.tool_calls %}{% for tc in m.tool_calls %}\
        {{ tc.function.name }} {{ tc.function.arguments }} {% endfor %}{% endif %}\
        {% endfor %}";
    let fmt = checkpoint_formatter(&json!({"model_type": "llama"}), template);
    let shared = reference::fixture("shared-jinja");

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
            "system_and_dev_null_or_omitted_content",
            json!([
                {"role": "system"},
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
            app_with(
                fmt.clone(),
                tok.clone(),
                &Value::Null,
                lowering,
                None,
                false,
                false,
            )
        })
        .await;
    }

    for (label, messages) in [
        (
            "user_tools",
            json!([{"role": "user", "content": "hi", "tools": []}]),
        ),
        (
            "user_partial",
            json!([{"role": "user", "content": "hi", "partial": false}]),
        ),
        (
            "system_partial",
            json!([{"role": "system", "content": "be brief", "partial": false}, {"role": "user", "content": "hi"}]),
        ),
    ] {
        assert_chat_modes_agree(label, &messages, |lowering| {
            app(&shared, TINY, &Value::Null, lowering)
        })
        .await;
    }

    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    let minimax_fmt = checkpoint_formatter(
        &minimax["config"],
        minimax["chat_template"].as_str().unwrap(),
    );
    assert_chat_modes_agree(
        "tool_reference",
        &json!([{"role": "user", "content": [{"type": "text", "text": "red"}, {"type": "tool_reference", "name": "blue"}]}]),
        |lowering| {
            app_with(minimax_fmt.clone(), tok.clone(), &Value::Null, lowering, None, false, false)
        },
    )
    .await;

    for lowering in [false, true] {
        let (no_parser, intake, _) = app(&shared, TINY, &Value::Null, lowering);
        for role in ["root", "developer"] {
            assert_chat_400(
                no_parser.clone(),
                json!({"model": "model", "messages": [
                    {"role": role, "content": "red", "tools": [{"type": "function", "function": {"name": "ping"}}]},
                    {"role": "user", "content": "blue"},
                ]}),
                "tool-call-parser",
                &intake,
            )
            .await;
        }
        assert_chat_400(
            no_parser,
            json!({"model": "model", "messages": [
                {"role": "latest_reminder", "content": "red"},
                {"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image.png"}}]},
            ]}),
            "image, audio, video, and file message content is not supported",
            &intake,
        )
        .await;

        let tiny_fmt = select_chat_formatter(&ChatFormatterOptions {
            tokenizer_path: TINY.into(),
            ..Default::default()
        })
        .0
        .unwrap();
        let (with_parser, parser_intake, _) = app_with(
            tiny_fmt,
            tok.clone(),
            &Value::Null,
            lowering,
            Some("qwen25"),
            false,
            false,
        );
        let dev_tools = json!({"model": "model", "messages": [
            {"role": "developer", "content": "red", "tools": [{"type": "function", "function": {"name": "ping"}}]},
            {"role": "user", "content": "blue"},
        ]});
        assert_eq!(
            post_json(
                with_parser.clone(),
                "/v1/chat/completions",
                dev_tools.clone()
            )
            .await
            .status(),
            200
        );
        let _ = parser_intake.try_recv().unwrap();
        let mut pretok = dev_tools;
        pretok["input_ids"] = json!([2, 3]);
        assert_eq!(
            post_json(with_parser, "/v1/chat/completions", pretok)
                .await
                .status(),
            200
        );
        let _ = parser_intake.try_recv().unwrap();

        let (fmt_app, fmt_intake, _) = app_with(
            fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        for (messages, expected) in [
            (
                json!([{"role": "user", "content": [{"type": "thinking", "thinking": "blue"}]}]),
                "ChatCompletionRequestUserMessageContent",
            ),
            (
                json!([{"role": "user", "content": "red"}, {"role": "assistant", "content": [{"type": "thinking", "thinking": 123}]}]),
                "invalid chat message at index 1",
            ),
        ] {
            assert_chat_400(
                fmt_app.clone(),
                json!({"model": "model", "messages": messages}),
                expected,
                &fmt_intake,
            )
            .await;
        }
    }
}

#[test]
fn configured_template_and_parsers_keep_the_worker_formatter() {
    let mut args = (*server_args()).clone();
    args.tokenizer_path = TINY.into();
    let req = json!({"messages": [{"role": "user", "content": "red"}]});

    args.tool_call_parser = Some("kimi_k3".into());
    let kimi_on_tiny = super::load_chat_support(&args).unwrap();
    assert!(kimi_on_tiny.allows_compat_fallback());
    assert!(matches!(
        kimi_on_tiny.prepare_chat(&req, &Default::default()),
        Err(sglang_processor::TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests")
    ));

    args.tool_call_parser = Some("deepseekv32".into());
    let dsv32 = super::load_chat_support(&args).unwrap();
    assert!(matches!(dsv32, ChatFormatter::HuggingFace { .. }));
    assert!(matches!(
        dsv32.prepare_chat(&req, &Default::default()),
        Err(sglang_processor::TemplateError::NeedsRenderFallback { ref message })
            if message.contains("this formatter's requests")
    ));
    assert!(matches!(
        dsv32.prepare_chat_format(&req, &Default::default(), false, false, Default::default()),
        Err(sglang_processor::TemplateError::Renderer { ref message })
            if message == "add_generation_prompt is supported only with a Jinja chat template."
    ));

    args.tool_call_parser = None;
    args.chat_template = Some("llama-2".into());
    args.reasoning_parser = Some("deepseek-r1".into());
    let legacy_with_reasoning = super::load_chat_support(&args).unwrap();
    assert!(matches!(
        legacy_with_reasoning.prepare_chat(&req, &Default::default()),
        Err(sglang_processor::TemplateError::NeedsRenderFallback { message })
            if message.contains("Python legacy reasoning prefix")
    ));
    args.reasoning_parser = None;
    assert!(
        super::load_chat_support(&args)
            .unwrap()
            .prepare_chat(&req, &Default::default())
            .is_ok()
    );
}

#[tokio::test]
async fn parallel_choices_encode_once_check_budget_and_preserve_mm() {
    let legacy = reference::fixture("legacy-bos");
    let case = reference::case(&legacy, "legacy_bos");
    let (legacy_app, legacy_intake, encodes) = app(&legacy, TINY, &Value::Null, false);
    let mut body = case["request"].clone();
    body["model"] = "model".into();
    body["n"] = 2.into();
    assert_eq!(
        post_json(legacy_app, "/v1/chat/completions", body)
            .await
            .status(),
        200
    );
    assert_eq!(encodes.load(Ordering::Relaxed), 1);
    for _ in 0..2 {
        let obs = legacy_intake.try_recv().unwrap();
        assert!(obs.pretokenized && json!(obs.ids) == case["token_ids"]);
    }

    // 20_000 tokens at n=128 sits between `size_of::<Value>()` (lowered) and `size_of::<i64>()` (typed);
    // 70_000 exceeds both caps on both paths.
    let shared = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        for (len, supplied, expect_ok) in [
            (20_000, true, true),
            (20_000, false, !lowering),
            (70_000, true, false),
            (70_000, false, false),
        ] {
            let (app, intake, encodes) = app(&shared, TINY, &Value::Null, lowering);
            let mut body = json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "n": 128});
            if supplied {
                body["input_ids"] = json!(vec![7; len]);
            } else {
                body["messages"][0]["content"] = "red ".repeat(len).into();
            }
            if expect_ok {
                let resp = post_json(app, "/v1/chat/completions", body).await;
                assert_eq!(
                    resp.status(),
                    200,
                    "lowering={lowering} len={len} supplied={supplied}"
                );
                assert_eq!(
                    body_json(resp).await["choices"].as_array().unwrap().len(),
                    128
                );
                assert_eq!(encodes.load(Ordering::Relaxed), usize::from(!supplied));
                for _ in 0..128 {
                    assert!(intake.try_recv().unwrap().pretokenized);
                }
            } else {
                assert_chat_400(app, body, "broadcast", &intake).await;
            }
        }
    }

    // Multimodal `n = 2` bypasses `tokenize_chat` (succeeds despite overload); text `n = 2` returns 503.
    let tok = tiny_tok();
    let vl_fmt = checkpoint_formatter(
        &json!({"model_type": "qwen2_vl"}),
        "{% for m in messages %}{% for p in m.content %}{% if p.type == 'text' %}{{ p.text }}{% elif p.type == 'image_url' %}<image>{% endif %}{% endfor %}{% endfor %}",
    );
    for lowering in [false, true] {
        let (vl_app, vl_intake, _) = app_with(
            vl_fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            true,
            true,
        );
        let resp = post_json(
            vl_app,
            "/v1/chat/completions",
            json!({"model": "model", "n": 2, "messages": [{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAAA"}},
                {"type": "text", "text": "red"},
            ]}]}),
        )
        .await;
        assert_eq!(resp.status(), 200);
        for _ in 0..2 {
            let obs = vl_intake.try_recv().unwrap();
            assert!(!obs.pretokenized && obs.has_mm);
        }
    }

    let tiny_fmt = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: TINY.into(),
        model_path: TINY.into(),
        ..Default::default()
    })
    .0
    .unwrap();
    let (overloaded, intake, _) = app_with(tiny_fmt, tok, &Value::Null, false, None, false, true);
    let resp = post_json(
        overloaded,
        "/v1/chat/completions",
        json!({"model": "model", "n": 2, "messages": [{"role": "user", "content": "red"}]}),
    )
    .await;
    assert_eq!(resp.status(), 503);
    assert!(
        body_json(resp).await["error"]["message"]
            .as_str()
            .unwrap_or("")
            .contains("to_scheduler channel full")
    );
    assert!(intake.is_empty());
}

#[tokio::test]
async fn tokenize_always_uses_tokenizer_pool_even_with_lowering_enabled() {
    let fixture = reference::fixture("shared-jinja");
    let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, true);
    let resp = post_json(
        app,
        "/v1/tokenize",
        json!({"model": "model", "messages": [{"role": "user", "content": "red"}]}),
    )
    .await;
    assert_eq!(resp.status(), 200);
    assert_eq!(
        body_json(resp).await["tokens"],
        reference::case(&fixture, "checkpoint_verbatim")["token_ids"]
    );
    assert!(intake.is_empty());
    assert_eq!(encodes.load(Ordering::Relaxed), 1);
}

#[tokio::test]
async fn pretokenized_and_validated_chat_enforce_model_media_metadata_and_effort() {
    let minimax: Value = serde_json::from_str(include_str!(
        "../../../../../sglang-processor/tests/fixtures/parity/minimax-m3.json"
    ))
    .unwrap();
    let minimax_fmt = checkpoint_formatter(
        &minimax["config"],
        minimax["chat_template"].as_str().unwrap(),
    );
    let jinja_fmt = select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: TINY.into(),
        model_path: TINY.into(),
        ..Default::default()
    })
    .0
    .unwrap();
    let gpt_oss_fmt = checkpoint_formatter(
        &json!({"model_type": "gpt_oss"}),
        "{{ messages[0].content }}",
    );
    let tok = tiny_tok();

    for lowering in [false, true] {
        let (mm_app, mm_intake, _) = app_with(
            minimax_fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        assert_chat_400(
            mm_app,
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}, {"role": "root", "content": "sys"}], "input_ids": [2, 3]}),
            "root",
            &mm_intake,
        )
        .await;

        let (gpt_app, gpt_intake, _) = app_with(
            gpt_oss_fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        assert_chat_400(
            gpt_app,
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"reasoning_effort": "none"}, "input_ids": [2, 3]}),
            "Harmony",
            &gpt_intake,
        )
        .await;

        let (text_app, text_intake, _) = app_with(
            jinja_fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            false,
            false,
        );
        assert_chat_400(
            text_app.clone(),
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "chat_template_kwargs": {"chat_template": "{{ messages }}"}, "input_ids": [2, 3]}),
            "Request-supplied chat_template is not allowed",
            &text_intake,
        )
        .await;

        let media_pretok = json!({
            "model": "model",
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "image.png"}}]}],
            "input_ids": [2, 3],
        });
        assert_chat_400(
            text_app.clone(),
            media_pretok.clone(),
            "image, audio, video, and file message content is not supported",
            &text_intake,
        )
        .await;

        let (vl_app, vl_intake, vl_encodes) = app_with(
            jinja_fmt.clone(),
            tok.clone(),
            &Value::Null,
            lowering,
            None,
            true,
            false,
        );
        assert_eq!(
            post_json(vl_app, "/v1/chat/completions", media_pretok)
                .await
                .status(),
            200
        );
        let obs = vl_intake.try_recv().unwrap();
        assert!(obs.pretokenized && obs.ids == [2, 3] && !obs.has_mm);
        assert_eq!(vl_encodes.load(Ordering::Relaxed), 0);

        // Metadata flags + SGLang effort retry on `ChatHistory::Validated`.
        for (body, expected) in [
            (
                json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "return_sampling_mask": true}),
                "return_sampling_mask requires return_meta_info=true",
            ),
            (
                json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "return_meta_info": null}),
                "expected a boolean",
            ),
            (
                json!({"model": "model", "messages": [{"role": "root", "content": "red"}], "reasoning_effort": "bogus"}),
                "invalid reasoning effort",
            ),
        ] {
            assert_chat_400(text_app.clone(), body, expected, &text_intake).await;
        }
        for ok_body in [
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "return_sampling_mask": true, "return_meta_info": true}),
            json!({"model": "model", "messages": [{"role": "root", "content": "sys"}, {"role": "user", "content": "red"}], "reasoning_effort": "off"}),
            json!({"model": "model", "messages": [{"role": "user", "content": "red"}], "input_ids": [2, 3], "reasoning_effort": 0.5}),
        ] {
            assert_eq!(
                post_json(text_app.clone(), "/v1/chat/completions", ok_body)
                    .await
                    .status(),
                200
            );
            let _ = text_intake.try_recv().unwrap();
        }
    }
}
