//! Raw and forwarded chat inputs at the HTTP and generation boundaries.
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

use axum::Router;
use axum::body::Body;
use axum::http::Request;
use serde_json::{Value, json};
use sglang_processor::{
    ChatFormatter, ChatFormatterOptions, DynamoTokenizer, select_chat_formatter,
};

use super::test_utils::{body_json, chunk, oneshot, post_json, server_args};
use super::{AppState, OpenAiChat, routes};
use crate::api_server::handlers::{CoreConfig, CoreHandle, CoreMetadata};
use crate::message::config::ServerArgs;
use crate::message::request::{MmData, RequestKind, TokenizeInput};
use crate::message::response::ResponseItem;
use crate::message::types::TokenIds;
use crate::multi_modality::worker::{MediaError, MmProcessOutput, MmProcessor};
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
    rid: String,
    cache_salt: Option<String>,
    extra_key: Option<String>,
    top_k: i64,
    max_new_tokens: Option<i64>,
    bootstrap_room: Option<i64>,
}

struct NoMedia;

impl MmProcessor for NoMedia {
    fn process(&self, _input_ids: TokenIds, _mm: MmData) -> Result<MmProcessOutput, MediaError> {
        unreachable!("forwarded chat must reach generation with text only")
    }
}

fn app(
    fixture: &Value,
    source: &str,
    defaults: &Value,
    lowering: bool,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    app_with_formatter(
        fixture_formatter(fixture, source),
        source,
        defaults,
        lowering,
        None,
    )
}

fn fixture_formatter(fixture: &Value, source: &str) -> ChatFormatter {
    select_chat_formatter(&ChatFormatterOptions {
        tokenizer_path: source.into(),
        model_path: source.into(),
        chat_template: fixture["chat_template_name"].as_str().map(str::to_owned),
        ..Default::default()
    })
    .0
    .unwrap()
}

fn app_with_formatter(
    formatter: ChatFormatter,
    source: &str,
    defaults: &Value,
    lowering: bool,
    tool_parser: Option<&str>,
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    let tokenizer = Arc::new(DynamoTokenizer::load(source, None).unwrap());
    app_with_tokenizer(formatter, tokenizer, defaults, lowering, |args| {
        args.tool_call_parser = tool_parser.map(str::to_owned);
    })
}

fn forwarding_app(
    fixture: &Value,
    lowering: bool,
    configure: impl FnOnce(&mut ServerArgs),
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    app_with_tokenizer(
        fixture_formatter(fixture, TINY),
        Arc::new(DynamoTokenizer::load(TINY, None).unwrap()),
        &Value::Null,
        lowering,
        |args| {
            args.accept_forwarded_prompt_token_ids = true;
            configure(args);
        },
    )
}

fn app_with_tokenizer(
    formatter: ChatFormatter,
    tokenizer: Arc<DynamoTokenizer>,
    defaults: &Value,
    lowering: bool,
    configure: impl FnOnce(&mut ServerArgs),
) -> (Router, flume::Receiver<Intake>, Arc<AtomicUsize>) {
    let mut args = server_args();
    configure(Arc::make_mut(&mut args));
    if defaults.is_object() {
        Arc::make_mut(&mut args).default_chat_template_kwargs =
            serde_json::from_value(defaults.clone()).unwrap();
    }
    let (tx, rx) = flume::unbounded::<TmEvent>();
    let (observed, intake) = flume::unbounded();
    let core = CoreHandle::new(
        tx,
        flume::unbounded().0,
        CoreConfig {
            response_capacity: 8,
            response_activity: Default::default(),
            thread_panics: Default::default(),
            startup_ready: true,
            is_disaggregation: false,
            mm_limits: Default::default(),
            multimodal: args.model_config.is_multimodal,
            peer_endpoints: vec![],
            metadata: CoreMetadata::from(args.as_ref()),
            metrics: None,
            request_log: None,
            generate_validator: None,
            abort_hook: None,
        },
    );
    if args.model_config.is_multimodal {
        assert!(core.set_mm_processor(Arc::new(NoMedia)));
    }
    let state = Arc::new(AppState {
        core,
        generation_policy: args.as_ref().into(),
        openai_chat: (lowering && formatter.supports_openai_lowering())
            .then(|| OpenAiChat::new(&args, &formatter, tokenizer.clone())),
        chat_formatter: Some(formatter),
        generate_hook: None,
        generate_body_hook: None,
        server_args: args,
    });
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
                            rid: request.rid.client_facing().to_owned(),
                            cache_salt: generate.cache_salt.clone(),
                            extra_key: generate.extra_key.clone(),
                            top_k: generate.sampling_params.top_k,
                            max_new_tokens: generate.sampling_params.max_new_tokens,
                            bootstrap_room: generate.bootstrap_room,
                        })
                        .unwrap();
                    chunk(request.rid.as_str(), "ok", true)
                }
                RequestKind::Tokenize(TokenizeInput::Chat(prompt)) => {
                    ResponseItem::TokenIds(encode(prompt))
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
        for lowering in [false, true] {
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
                        assert!(observed.stops.iter().any(|s| s == "[INST]"));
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
    let fixture = reference::fixture("legacy-bos");
    for lowering in [false, true] {
        let (app, intake, _) = forwarding_app(&fixture, lowering, |_| {});
        for mut input in [
            json!({}),
            json!({"input_ids": [2, 3]}),
            json!({"kv_transfer_params": {"prompt_token_ids": [2, 3]}}),
        ] {
            input["model"] = "model".into();
            input["messages"] = json!([{"role": "user", "content": "red"}]);
            for (stop, client_stops) in [
                (None, &[][..]),
                (Some(json!("end")), &["end"]),
                (Some(json!(["end", "done"])), &["end", "done"]),
            ] {
                let mut body = input.clone();
                if let Some(stop) = stop {
                    body["stop"] = stop;
                }
                for ignore_eos in [false, true] {
                    body["ignore_eos"] = ignore_eos.into();
                    let resp = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                    assert_eq!(resp.status(), 200, "{body}: {}", body_json(resp).await);
                    let observed = intake.try_recv().unwrap();
                    let mut expected = Vec::new();
                    if !ignore_eos {
                        expected.extend(["[INST]", "[/INST]", "<<SYS>>", "<</SYS>>"]);
                    }
                    expected.extend_from_slice(client_stops);
                    assert_eq!(observed.ignore_eos, ignore_eos, "{body}");
                    assert_eq!(observed.stops, expected, "{body}");
                }
            }
        }

        // Invalid `ignore_eos` values (including explicit `null`) must be
        // rejected with 400 rather than ignored or coerced to false.
        for bad in [json!(null), json!("not-a-bool")] {
            assert_chat_rejected(
                &app,
                &json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": "red"}],
                    "ignore_eos": bad,
                }),
                "expected a boolean",
            )
            .await;
        }
        assert!(intake.is_empty());
    }
}

#[tokio::test]
async fn ignored_forwarding_params_render_messages() {
    let fixture = reference::fixture("shared-jinja");
    let case = reference::case(&fixture, "checkpoint_verbatim");
    for lowering in [false, true] {
        let (app, intake, _) = app(&fixture, TINY, &Value::Null, lowering);
        for params in [json!({"prompt_token_ids": [2, 3]}), json!("bad")] {
            let mut body = case["request"].clone();
            body["model"] = "model".into();
            body["kv_transfer_params"] = params;
            let resp = post_json(app.clone(), "/v1/chat/completions", body).await;
            assert_eq!(resp.status(), 200, "{}", body_json(resp).await);
            let observed = intake.try_recv().unwrap();
            assert_eq!(json!(observed.ids), case["token_ids"]);
            // Only the lowered path encodes ordinary messages before core intake.
            assert_eq!(observed.pretokenized, lowering);
        }
    }
}

#[tokio::test]
async fn forwarded_prompt_ids_reach_generation_without_rendering() {
    let fixture = reference::fixture("shared-jinja");
    let case = reference::case(&fixture, "checkpoint_verbatim");
    let ids = json!([0, server_args().model_config.vocab_size - 1, 2]);
    for lowering in [false, true] {
        for multimodal in [false, true] {
            let (app, intake, encodes) = forwarding_app(&fixture, lowering, |args| {
                args.model_config.is_multimodal = multimodal;
            });
            for (mut body, supplied) in [
                (json!({}), false),
                (json!({"kv_transfer_params": null}), false),
                (json!({"kv_transfer_params": {}}), false),
                (
                    json!({"kv_transfer_params": {"prompt_token_ids": null, "peer": "x"}}),
                    false,
                ),
                (json!({"input_ids": ids}), true),
                (
                    json!({"kv_transfer_params": {"prompt_token_ids": ids, "peer": "x"}}),
                    true,
                ),
                (
                    json!({"input_ids": ids, "kv_transfer_params": {"prompt_token_ids": ids}}),
                    true,
                ),
            ] {
                body["model"] = "model".into();
                body["messages"] = case["request"]["messages"].clone();
                let before = encodes.load(Ordering::Relaxed);
                let resp = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
                assert_eq!(resp.status(), 200, "{body}: {}", body_json(resp).await);
                let observed = intake.try_recv().unwrap();
                if supplied {
                    assert!(observed.pretokenized, "{body}");
                    assert_eq!(json!(observed.ids), ids, "{body}");
                    assert_eq!(encodes.load(Ordering::Relaxed), before, "{body}");
                } else {
                    assert_eq!(json!(observed.ids), case["token_ids"], "{body}");
                    assert_eq!(observed.pretokenized, lowering, "{body}");
                }
            }
        }
    }
}

#[tokio::test]
async fn lowered_forwarded_prompt_preserves_generation_and_routing_fields() {
    let fixture = reference::fixture("shared-jinja");
    let (app, intake, encodes) = forwarding_app(&fixture, true, |args| {
        args.enable_request_header_overrides = true;
    });
    let forwarded = json!({
        "messages": [{"role": "user", "content": "red"}],
        "kv_transfer_params": {"prompt_token_ids": [2, 3]},
    });
    let mut body = forwarded.clone();
    body["rid"] = "forwarded-rid".into();
    body["cache_salt"] = "tenant-a".into();
    body["extra_key"] = "prefix-a".into();
    body["top_k"] = 4.into();
    body["stop_token_ids"] = json!([5, 6]);
    body["max_tokens"] = 0.into();
    body["bootstrap_room"] = 700.into();
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .header("x-override-bootstrap-room", "900")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = oneshot(app.clone(), req).await;
    assert_eq!(resp.status(), 200, "{}", body_json(resp).await);
    let observed = intake.try_recv().unwrap();
    assert_eq!(observed.ids, [2, 3]);
    assert!(observed.pretokenized);
    assert_eq!(observed.rid, "forwarded-rid");
    assert_eq!(observed.cache_salt.as_deref(), Some("tenant-a"));
    assert_eq!(observed.extra_key.as_deref(), Some("prefix-a"));
    assert_eq!(observed.top_k, 4);
    assert_eq!(observed.stop_token_ids, Some(vec![5, 6]));
    assert_eq!(observed.max_new_tokens, Some(0));
    assert_eq!(observed.bootstrap_room, Some(900));

    let mut unloaded = forwarded.clone();
    unloaded["lora_path"] = "finance".into();
    assert_chat_rejected(&app, &unloaded, "LoRA adapter 'finance' is not loaded").await;
    assert!(intake.is_empty());

    let mut parallel = forwarded;
    parallel["n"] = 2.into();
    parallel["bootstrap_host"] = "127.0.0.1".into();
    parallel["bootstrap_port"] = 8998.into();
    parallel["bootstrap_room"] = 700.into();
    let resp = post_json(app, "/v1/chat/completions", parallel).await;
    assert_eq!(resp.status(), 200, "{}", body_json(resp).await);
    let mut rooms = Vec::new();
    for choice in intake.try_iter() {
        assert_eq!(choice.ids, [2, 3]);
        assert!(choice.pretokenized);
        rooms.push(choice.bootstrap_room.unwrap());
    }
    rooms.sort_unstable();
    assert_eq!(rooms, [700, 701]);
    assert_eq!(encodes.load(Ordering::Relaxed), 0);
}

#[tokio::test]
async fn forwarded_prompt_ids_survive_continuation_and_tool_choice() {
    let fixture = reference::fixture("shared-jinja");
    let continuation = &reference::case(&fixture, "text_parts_continuation")["request"];
    let mut tool_request = reference::case(&fixture, "schema_valid_object")["request"].clone();
    tool_request["tool_choice"] = json!("auto");
    for lowering in [false, true] {
        let (app, intake, _) = forwarding_app(&fixture, lowering, |args| {
            args.tool_call_parser = Some("qwen25".into());
        });
        for mut body in [continuation.clone(), tool_request.clone()] {
            body["model"] = "model".into();
            body["kv_transfer_params"] = json!({"prompt_token_ids": [2, 3]});
            let resp = post_json(app.clone(), "/v1/chat/completions", body.clone()).await;
            assert_eq!(resp.status(), 200, "{body}: {}", body_json(resp).await);
            let observed = intake.try_recv().unwrap();
            assert!(observed.pretokenized, "{body}");
            assert_eq!(observed.ids, [2, 3], "{body}");
        }
    }
}

async fn assert_chat_rejected(app: &Router, body: &impl std::fmt::Display, expected: &str) {
    let req = Request::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(body.to_string()))
        .unwrap();
    let resp = oneshot(app.clone(), req).await;
    assert_eq!(resp.status(), 400, "{body}");
    let err = body_json(resp).await;
    assert!(
        err.get("error").unwrap_or(&err)["message"]
            .as_str()
            .is_some_and(|message| message.contains(expected)),
        "{body}: {err}"
    );
}

#[tokio::test]
async fn forwarding_preserves_request_validation_and_rejects_invalid_ids() {
    let fixture = reference::fixture("shared-jinja");
    let vocab_size = server_args().model_config.vocab_size;
    let invalid_ids = "prompt_token_ids must be a nonempty list of in-vocabulary integers";
    for lowering in [false, true] {
        let (app, intake, _) = forwarding_app(&fixture, lowering, |args| {
            args.model_config.model_type = Some("minimax_m3_vl".into());
        });
        let mut body = json!({"model": "model", "messages": [{"role": "user", "content": "red"}]});
        for params in [json!("bad"), json!([1]), json!(123)] {
            body["kv_transfer_params"] = params;
            assert_chat_rejected(&app, &body, "kv_transfer_params must be an object").await;
        }
        for invalid in [
            json!([]),
            json!(1),
            json!([true]),
            json!([1.0]),
            json!([-1]),
            json!(["1"]),
            json!([1, null]),
            json!([vocab_size]),
        ] {
            body["kv_transfer_params"] = json!({"prompt_token_ids": invalid});
            assert_chat_rejected(&app, &body, invalid_ids).await;
        }
        body["kv_transfer_params"] = json!({"prompt_token_ids": [3]});
        for (field, value, expected) in [
            (
                "input_ids",
                json!(false),
                "input_ids must be an array of integers",
            ),
            ("input_ids", json!([]), "input_ids cannot be empty"),
            (
                "input_ids",
                json!([2]),
                "input_ids and forwarded prompt_token_ids differ",
            ),
            ("messages", json!([]), "messages cannot be empty"),
            (
                "chat_template_kwargs",
                json!({"chat_template": "{{ messages }}"}),
                "Request-supplied chat_template is not allowed.",
            ),
            (
                "web_search_options",
                json!({}),
                "audio, prediction, web search, and multimodal inputs are not supported",
            ),
            (
                "audio",
                json!({"voice": "alloy", "format": "wav"}),
                "audio, prediction, web search, and multimodal inputs are not supported",
            ),
            (
                "prediction",
                json!({"type": "content", "content": "hi"}),
                "audio, prediction, web search, and multimodal inputs are not supported",
            ),
            (
                "mm_processor_kwargs",
                json!({}),
                "audio, prediction, web search, and multimodal inputs are not supported",
            ),
            (
                "modalities",
                json!(["text", "audio"]),
                "audio, prediction, web search, and multimodal inputs are not supported",
            ),
            (
                "functions",
                json!([{"name": "ping", "parameters": {}}]),
                "deprecated function_call/functions are not supported",
            ),
            (
                "function_call",
                json!("none"),
                "deprecated function_call/functions are not supported",
            ),
            (
                "reasoning_effort",
                json!("ultra"),
                "reasoning_effort must be one of",
            ),
            (
                "model",
                json!("model:adapter"),
                if lowering {
                    "LoRA adapter 'adapter' is not loaded"
                } else {
                    "asks for LoRA adapter"
                },
            ),
            ("n", json!(0), "n must be at least 1"),
        ] {
            let mut invalid = body.clone();
            invalid[field] = value;
            assert_chat_rejected(&app, &invalid, expected).await;
        }
        assert!(intake.is_empty());
        // `max_tokens: 0` is valid in both typed and lowered chat (Python parity).
        let mut zero_limit = body.clone();
        zero_limit["max_tokens"] = json!(0);
        let resp = post_json(app.clone(), "/v1/chat/completions", zero_limit).await;
        assert_eq!(
            resp.status(),
            200,
            "max_tokens=0: {}",
            body_json(resp).await
        );
        let observed = intake.try_recv().unwrap();
        assert_eq!(observed.ids, [3]);
        assert_eq!(observed.max_new_tokens, Some(0));

        // Lowered chat preserves its own tool-without-parser admission instead of
        // downgrading valid forwarded IDs to the stricter typed handler.
        let mut tools_without_parser = body.clone();
        tools_without_parser["tools"] = json!([{"type": "function", "function": {"name": "ping"}}]);
        if lowering {
            let resp = post_json(app.clone(), "/v1/chat/completions", tools_without_parser).await;
            assert_eq!(resp.status(), 200, "tools: {}", body_json(resp).await);
            assert_eq!(intake.try_recv().unwrap().ids, [3]);
        } else {
            assert_chat_rejected(
                &app,
                &tools_without_parser,
                "tool calls require --tool-call-parser",
            )
            .await;
        }
        assert!(intake.is_empty());
    }
    for (vocab, id, expected) in [
        (0, "0", "invalid vocabulary size"),
        (u64::MAX, "4294967296", invalid_ids),
        (u64::MAX, "18446744073709551616", invalid_ids),
    ] {
        // Keep the integer literal intact through HTTP, including values above u64::MAX.
        let body = r#"{"model":"model","messages":[{"role":"user","content":"red"}],
            "kv_transfer_params":{"prompt_token_ids":[TOKEN_ID]}}"#
            .replace("TOKEN_ID", id);
        for lowering in [false, true] {
            let (app, intake, _) = forwarding_app(&fixture, lowering, |args| {
                args.model_config.vocab_size = vocab;
            });
            assert_chat_rejected(&app, &body, expected).await;
            assert!(intake.is_empty());
        }
    }
    // Python oracle phase order: missing/non-array/empty `messages` fails before
    // `kv_transfer_params`, and top-level `input_ids` mismatch fails before media inspection.
    for lowering in [false, true] {
        let (app, intake, _) = forwarding_app(&fixture, lowering, |_| {});
        for params in [json!("bad"), json!({"prompt_token_ids": []})] {
            assert_chat_rejected(
                &app,
                &json!({
                    "model": "model",
                    "messages": [],
                    "kv_transfer_params": params,
                }),
                "messages cannot be empty",
            )
            .await;
            assert_chat_rejected(
                &app,
                &json!({
                    "model": "model",
                    "kv_transfer_params": params,
                }),
                "missing field `messages`",
            )
            .await;
            assert_chat_rejected(
                &app,
                &json!({
                    "model": "model",
                    "messages": null,
                    "kv_transfer_params": params,
                }),
                "invalid type: null, expected a sequence",
            )
            .await;
        }
        assert_chat_rejected(
            &app,
            &json!({
                "model": "model",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}],
                "input_ids": [2],
                "kv_transfer_params": {"prompt_token_ids": [1]},
            }),
            "input_ids and forwarded prompt_token_ids differ",
        )
        .await;
        assert!(intake.is_empty());
    }
}

#[tokio::test]
async fn forwarded_prompt_ids_reject_media_on_text_and_multimodal_servers() {
    let fixture = reference::fixture("shared-jinja");
    for lowering in [false, true] {
        for multimodal in [false, true] {
            let (app, intake, _) = forwarding_app(&fixture, lowering, |args| {
                args.model_config.is_multimodal = multimodal;
            });
            for kind in [
                "image_url",
                "video_url",
                "audio_url",
                "input_image",
                "input_audio",
                "file",
            ] {
                let body = json!({
                    "model": "model",
                    "messages": [{"role": "user", "content": [{"type": kind}]}],
                    "kv_transfer_params": {"prompt_token_ids": [1]},
                });
                assert_chat_rejected(
                    &app,
                    &body,
                    "forwarded prompt_token_ids cannot be combined with media content",
                )
                .await;
            }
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
            |args| args.tool_call_parser = Some("kimi_k3".into()),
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

        // Server-default `chat_template` override declines strict rendering (`NeedsRenderFallback`).
        // Never render the empty message list from the generation-only view as a compatibility prompt.
        let formatter = super::test_utils::checkpoint_formatter(
            &json!({"model_type":"llama"}),
            "{{ messages[0].content }}",
        );
        let (app, intake, _) = app_with_formatter(
            formatter,
            TINY,
            &json!({"chat_template": "{% for m in messages %}{{ m.content }}{% endfor %}"}),
            lowering,
            None,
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
    let fixture = reference::fixture("legacy-bos");
    for lowering in [false, true] {
        let (app, intake, encodes) = app(&fixture, TINY, &Value::Null, lowering);
        for supplied in [true, false] {
            let mut body = json!({
                "model": "model", "messages": [{"role": "user", "content": "red"}], "n": 128,
            });
            if supplied {
                body["input_ids"] = json!(vec![7; 70_000]);
            } else {
                body["messages"][0]["content"] = "red ".repeat(70_000).into();
            }
            let response = post_json(app.clone(), "/v1/chat/completions", body).await;
            assert_eq!(response.status(), 400);
            assert!(
                body_json(response).await["error"]["message"]
                    .as_str()
                    .unwrap()
                    .contains("broadcast")
            );
            assert!(intake.is_empty());
            assert_eq!(encodes.load(Ordering::Relaxed), usize::from(!supplied));
        }
    }
}

#[tokio::test]
async fn empty_input_ids_returns_400_and_token_id_stops_keep_upstream_behavior() {
    let fixture = reference::fixture("legacy-bos");
    for lowering in [false, true] {
        let (app, intake, _) = app(&fixture, TINY, &Value::Null, lowering);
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
            "explicit token-id stops must reach sampling_params.stop_token_ids"
        );
        assert!(
            observed.stops.is_empty(),
            "explicit token-id stops keep upstream behavior without injecting string stops: {:?}",
            observed.stops
        );
    }
}

#[tokio::test]
async fn tokenize_always_uses_tokenizer_pool_even_with_lowering_enabled() {
    let fixture = reference::fixture("shared-jinja");
    let (app, intake, encodes) = forwarding_app(&fixture, true, |_| {});
    let resp = post_json(
        app,
        "/v1/tokenize",
        json!({
            "model": "model",
            "messages": [{"role": "user", "content": "red"}],
            "kv_transfer_params": {"prompt_token_ids": [2, 3]},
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
