use super::*;
use crate::api_server::handlers::health_probe_request;
use crate::message::finish_reason::{AbortReason, FinishKind, FinishReason};
use crate::message::ids::{HEALTH_CHECK_RID_PREFIX, Rid};
use crate::message::io_struct::LoggingConfig;
use crate::message::request::{GenerationPolicy, into_requests};
use crate::message::response::ChunkEvent;
use sglang_api_types::api::v1 as api;

/// Python's lines for the same requests, from
/// `test/registered/unit/utils/test_rust_request_log.py`, which checks this
/// file against Python's `RequestLogger`.
const FIXTURE: &str = include_str!("../../../../testdata/request_log.json");

/// The settings Python hands over in `format` at `level`.
fn config_in(fixture: &Value, format: &str, level: &str) -> RequestLogConfig {
    let settings = &fixture["levels"][format][level];
    let strings = |key: &str| -> Vec<String> {
        serde_json::from_value(settings[key].clone()).expect("a string list")
    };
    let openai_requests = settings["openai_requests"].as_bool().unwrap();
    let openai_fields = |key: &str| match openai_requests {
        true => serde_json::from_value(fixture["openai_fields"][key].clone()).unwrap(),
        false => Vec::new(),
    };
    RequestLogConfig {
        max_length: settings["max_length"].as_u64().unwrap() as usize,
        skip_names: strings("skip_names"),
        out_skip_names: strings("out_skip_names"),
        json: settings["json"].as_bool().unwrap(),
        class_name: settings["class_name"].as_str().unwrap().into(),
        fields: serde_json::from_value(settings["fields"].clone()).unwrap(),
        batch_item_fields: strings("batch_item_fields"),
        batch_shared_fields: strings("batch_shared_fields"),
        headers: strings("headers"),
        exceeded_ms: settings["exceeded_ms"].as_i64().unwrap(),
        openai_requests,
        chat_completion_fields: openai_fields("chat_completion_fields"),
        completion_fields: openai_fields("completion_fields"),
        stdout: true,
        files: Vec::new(),
    }
}

fn config(fixture: &Value, level: &str) -> RequestLogConfig {
    config_in(fixture, "text", level)
}

/// `line` with its JSON `timestamp` (the time it was logged) replaced by the
/// fixture's.
fn at_fixture_time(line: &str, fixture: &Value) -> String {
    const KEY: &str = "{\"timestamp\": \"";
    let Some(rest) = line.strip_prefix(KEY) else {
        return line.to_owned();
    };
    let end = rest.find('"').expect("a closed timestamp");
    format!(
        "{KEY}{}{}",
        fixture["timestamp"].as_str().unwrap(),
        &rest[end..]
    )
}

fn header_map(headers: &Value) -> http::HeaderMap {
    let mut map = http::HeaderMap::new();
    for (name, value) in headers.as_object().unwrap() {
        map.insert(
            http::HeaderName::from_bytes(name.as_bytes()).unwrap(),
            http::HeaderValue::from_str(value.as_str().unwrap()).unwrap(),
        );
    }
    map
}

/// A body through the native `/generate` path: snapshot, then normalization.
fn receive_body(
    log: &Arc<RequestLog>,
    body: &Value,
    headers: &http::HeaderMap,
) -> Vec<RequestRecord> {
    let snapshot = log.snapshot_body(body, None, headers);
    // A probe never comes in as a body: `into_requests` refuses its rid prefix.
    let (requests, batch) = match body["rid"].as_str() {
        Some(rid) if rid.starts_with(HEALTH_CHECK_RID_PREFIX) => (
            vec![health_probe_request(Rid::from(rid.to_owned()), false)],
            false,
        ),
        _ => {
            let decoded: api::GenerateRequest = serde_json::from_value(body.clone()).unwrap();
            into_requests(decoded, &GenerationPolicy::default()).unwrap()
        }
    };
    let received = ReceivedAs::Body {
        snapshot,
        started_at: None,
    };
    log.receive(&requests, received, batch, true)
}

/// Every fixture case renders exactly Python's `Receive` and `Finish` lines at
/// every level it lists, in both formats; and every OpenAI case Python's
/// `Receive OpenAI` line.
#[test]
fn lines_match_python_request_logger() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let mut checked = 0;
    for case in fixture["cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        for (format, expected) in case["expected"].as_object().unwrap() {
            for (level, expected) in expected.as_object().unwrap() {
                let log = RequestLog::for_test(Some(config_in(&fixture, format, level)), false);
                let records = receive_body(&log, &case["body"], &header_map(&case["headers"]));
                let item = case["batch_item"].as_u64().unwrap_or(0) as usize;
                let record = &records[item];
                let out = match case.get("core_output") {
                    // The Rust server's own frame of that output.
                    Some(output) => python_out(
                        core_output(output),
                        &record.rid,
                        output["e2e_latency"].as_f64().unwrap(),
                    ),
                    None => case["out"].as_object().unwrap().clone(),
                };
                assert_eq!(Value::Object(out.clone()), case["out"], "{name}: out");
                log.logger
                    .as_ref()
                    .unwrap()
                    .finished(&record.obj, &record.headers, &out, 1.0);
                let lines: Vec<String> = log
                    .logged_lines()
                    .iter()
                    .map(|line| at_fixture_time(line, &fixture))
                    .collect();
                // A batch's `Receive` is best effort and not compared.
                if !expected["receive"].is_null() {
                    assert_eq!(
                        lines[0], expected["receive"],
                        "{name} at {format} level {level}: Receive"
                    );
                }
                assert_eq!(
                    lines[1], expected["finish"],
                    "{name} at {format} level {level}: Finish"
                );
                checked += 1;
            }
        }
    }
    assert!(checked >= 42, "the fixture lost cases: {checked}");

    let mut checked = 0;
    for case in fixture["openai_cases"].as_array().unwrap() {
        let name = case["name"].as_str().unwrap();
        let request = match case["request"].as_str().unwrap() {
            "chat" => OpenAiRequest::ChatCompletion,
            _ => OpenAiRequest::Completion,
        };
        let body = serde_json::to_vec(&case["body"]).unwrap();
        for (format, expected) in case["expected"].as_object().unwrap() {
            for (level, expected) in expected.as_object().unwrap() {
                let log = RequestLog::for_test(Some(config_in(&fixture, format, level)), false);
                log.openai_received(request, &body, &header_map(&case["headers"]));
                let lines = log.logged_lines();
                assert_eq!(
                    at_fixture_time(&lines[0], &fixture),
                    *expected,
                    "{name} at {format} level {level}"
                );
                checked += 1;
            }
        }
        // Not logged below level 2.
        let log = RequestLog::for_test(Some(config(&fixture, "1")), false);
        log.openai_received(request, &body, &header_map(&case["headers"]));
        assert!(log.logged_lines().is_empty(), "{name} at level 1");
    }
    assert!(checked >= 8, "the fixture lost OpenAI cases: {checked}");
}

/// A chat request's media content parts give its `Receive OpenAI` line
/// Python's `multimodal` summary, in both formats.
#[test]
fn openai_multimodal_summary_matches_python() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let cases = fixture["openai_multimodal_cases"].as_array().unwrap();
    assert!(cases.len() >= 2, "the fixture lost OpenAI media cases");
    for case in cases {
        let name = case["name"].as_str().unwrap();
        let body = serde_json::to_vec(&case["body"]).unwrap();
        for (format, expected) in case["expected"].as_object().unwrap() {
            let log = RequestLog::for_test(Some(config_in(&fixture, format, "2")), false);
            log.openai_received(
                OpenAiRequest::ChatCompletion,
                &body,
                &http::HeaderMap::new(),
            );
            let lines = log.logged_lines();
            if format == "json" {
                let line: Value = serde_json::from_str(&lines[0]).unwrap();
                let summary = line.get("multimodal").cloned().unwrap_or(Value::Null);
                assert_eq!(summary, *expected, "{name} at json");
            } else {
                let segment = lines[0]
                    .find(", multimodal=")
                    .map_or("", |start| &lines[0][start..]);
                assert_eq!(segment, expected.as_str().unwrap(), "{name} at text");
            }
        }
    }
}

fn core_output(output: &Value) -> CoreOutput {
    CoreOutput {
        text: output["text"].as_str().unwrap().into(),
        token_ids: serde_json::from_value(output["token_ids"].clone()).unwrap(),
        prompt_tokens: output["prompt_tokens"].as_u64().unwrap() as u32,
        completion_tokens: output["completion_tokens"].as_u64().unwrap(),
        cached_tokens: output["cached_tokens"].as_u64().unwrap() as u32,
        finish_reason: serde_json::from_value(output["finish_reason"].clone()).unwrap(),
        weight_version: Some(Arc::from("default")),
        ..Default::default()
    }
}

/// The halves of a long string are Python's `s[:half]` and `s[-half:]` in
/// characters (all of `s` for `s[-0:]`), found without walking all of it.
#[test]
fn long_strings_cut_as_python_slices() {
    let python = |s: &str, max_length: usize| {
        let len = s.chars().count();
        (len > max_length).then(|| {
            let (head, tail) = halves(len, max_length);
            let head: String = s.chars().take(head).collect();
            (head, s.chars().skip(tail).collect::<String>())
        })
    };
    for s in [
        "",
        "a",
        "ab",
        "abc",
        "héllo wörld",
        "é",
        "éé",
        "日本語テキスト",
        "a😀b😀c",
    ] {
        for max_length in 0..12 {
            let cut = str_halves(s, max_length).map(|(h, t)| (h.to_owned(), t.to_owned()));
            assert_eq!(cut, python(s, max_length), "{s:?} at {max_length}");
        }
    }
}

/// Python `repr(float)` for the values a request or `meta_info` carries.
#[test]
fn floats_print_as_python_repr() {
    for (value, python) in [
        (0.0, "0.0"),
        (-0.0, "-0.0"),
        (1.0, "1.0"),
        (0.1, "0.1"),
        (1.0 / 3.0, "0.3333333333333333"),
        (123.456, "123.456"),
        (0.0001, "0.0001"),
        (1e-05, "1e-05"),
        (1.5e-07, "1.5e-07"),
        (1e15, "1000000000000000.0"),
        (1e16, "1e+16"),
        (2.5e20, "2.5e+20"),
        (1234567890.1234567, "1234567890.1234567"),
        (-1e300, "-1e+300"),
    ] {
        let mut out = String::new();
        write_float(&mut out, value);
        assert_eq!(out, python, "{value:e}");
    }
}

fn chunk(rid: &Rid, text: &str, ids: &[i64], finish: Option<FinishReason>) -> ChunkEvent {
    ChunkEvent {
        rid: rid.clone(),
        token_ids: ids.to_vec(),
        text: text.into(),
        completion_tokens: ids.len() as u64,
        prompt_tokens: 3,
        finish_reason: finish,
        ..Default::default()
    }
}

fn level1(fixture: &Value) -> RequestLogConfig {
    config(fixture, "1")
}

/// The record follows the call: `Finish` (abort included) and the crash-dump
/// entry come from the scheduler's terminal output.
#[test]
fn terminal_output_logs_finish_and_keeps_the_request() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = RequestLog::for_test(Some(level1(&fixture)), true);
    let body = serde_json::json!({"rid": "r-abort", "text": "hi"});
    let mut record = receive_body(&log, &body, &http::HeaderMap::new()).remove(0);
    let rid = Rid::from_client("r-abort");
    record.observe(&ResponseItem::Frame(chunk(&rid, "a", &[1], None)));
    let abort = FinishReason::from(FinishKind::Abort(Box::new(AbortReason {
        message: Some("Abort in waiting queue".into()),
        status_code: Some(503),
        err_type: None,
        error_frame: None,
        extra: Default::default(),
    })));
    record.observe(&ResponseItem::Done(chunk(&rid, "b", &[2], Some(abort))));

    let lines = log.logged_lines();
    assert!(lines[0].starts_with("Receive: obj=GenerateReqInput(rid='r-abort', "));
    let finish = &lines[1];
    assert!(finish.starts_with("Finish: obj=GenerateReqInput(rid='r-abort', "));
    assert!(
        finish.contains(", out={'meta_info': {'id': 'r-abort', ")
            && finish.contains(
                "'finish_reason': {'type': 'abort', 'message': 'Abort in waiting queue', \
                 'status_code': 503, 'err_type': None}"
            ),
        "{finish}"
    );

    let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
    assert_eq!(snapshot["unfinished"], serde_json::json!([]));
    let finished = &snapshot["finished"][0];
    assert_eq!(snapshot["bodies"][finished["body"].to_string()], body);
    assert_eq!(finished["batch_index"], Value::Null);
    assert_eq!(finished["rid"], "r-abort");
    assert_eq!(finished["out"]["text"], "ab");
    assert_eq!(finished["out"]["output_ids"], serde_json::json!([1, 2]));
    assert!(finished["finished_time"].as_f64() >= finished["created_time"].as_f64());
}

/// The `out` of a request with flat prompt top logprobs reports what its
/// response does: the flat keys and the selector's weights, in place of the
/// nested rows.
#[test]
fn out_reports_the_flat_top_logprob_keys() {
    let log = RequestLog::for_test(None, true);
    let body = serde_json::json!({
        "rid": "r-flat", "text": "hi", "return_logprob": true,
        "logprob_start_len": 0, "top_logprobs_num": 2,
        "return_flat_raw_top_logprobs": true,
    });
    let decoded: api::GenerateRequest = serde_json::from_value(body.clone()).unwrap();
    let (mut requests, batch) = into_requests(decoded, &GenerationPolicy::default()).unwrap();
    requests[0].flat_top_logprobs.prompt = true;
    let received = ReceivedAs::Body {
        snapshot: log.snapshot_body(&body, None, &http::HeaderMap::new()),
        started_at: None,
    };
    let mut record = log.receive(&requests, received, batch, true).remove(0);
    let rid = Rid::from_client("r-flat");
    let mut done = chunk(
        &rid,
        "a",
        &[1],
        Some(FinishReason::from(FinishKind::stop(None))),
    );
    done.extras = Some(Box::new(crate::message::response::ChunkExtras {
        in_top_val: [-0.5f32, -1.5, -0.25, -2.0][..].into(),
        in_top_idx: [7, 8, 9, 10][..].into(),
        in_top_lens: vec![0, 2, 2],
        in_top_weights: Some([0.5f32, 0.25, 1.0, 0.0][..].into()),
        ..Default::default()
    }));
    record.observe(&ResponseItem::Done(done));

    let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
    let meta_info = &snapshot["finished"][0]["out"]["meta_info"];
    assert_eq!(meta_info.get("input_top_logprobs"), None, "{meta_info}");
    assert_eq!(
        meta_info["input_top_logprobs_val_flat"],
        serde_json::json!([-0.5, -1.5, -0.25, -2.0])
    );
    assert_eq!(
        meta_info["input_top_logprobs_shape"],
        serde_json::json!([2, 2])
    );
    assert_eq!(meta_info["input_top_logprobs_null_prefix"], 1);
    assert_eq!(
        meta_info["input_top_logprobs_weights_flat"],
        serde_json::json!([0.5, 0.25, 1.0, 0.0])
    );
}

/// With `--incremental-streaming-output`, a stream's `Finish` shows its
/// terminal frame: the last delta, with the cumulative completion count and
/// the cached tokens by tier an earlier frame reported.
#[test]
fn incremental_stream_logs_last_delta() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = Arc::new(RequestLog {
        logger: Some(Arc::new(
            RequestLogger::new(config(&fixture, "3"), LogSink::Memory(Mutex::default())).unwrap(),
        )),
        recorder: None,
        dumper: None,
        server_added_custom_params: Vec::new(),
        default_priority: None,
        weight_version: Some(Arc::from("default")),
        dp_rank: None,
        incremental_streaming_output: true,
    });
    let body = serde_json::json!({"rid": "r-inc", "text": "hi", "stream": true});
    let mut record = receive_body(&log, &body, &http::HeaderMap::new()).remove(0);
    let rid = Rid::from_client("r-inc");
    let mut first = chunk(&rid, "a", &[1], None);
    first.extras = Some(Box::new(crate::message::response::ChunkExtras {
        cached_tokens_details: Some(crate::message::response::CachedTokensDetails {
            device: 1,
            host: 2,
            storage: None,
            storage_backend: None,
        }),
        ..Default::default()
    }));
    record.observe(&ResponseItem::Frame(first));
    record.observe(&ResponseItem::Done(chunk(&rid, "b", &[2], None)));

    let finish = log.logged_lines().remove(1);
    assert!(
        finish.contains(", out={'text': 'b', 'output_ids': [2], 'meta_info': {'id': 'r-inc', ")
            && finish.contains("'completion_tokens': 2, ")
            && finish.contains("'cached_tokens_details': {'device': 1, 'host': 2}"),
        "{finish}"
    );
}

/// A dotted skip name hides only the field it names: a bare entry never
/// matches below the top level, a list's items are never skipped, and the
/// field's siblings still log.
#[test]
fn dotted_skip_names_match_only_their_level() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let skips = || vec!["text".to_owned(), "video_config._question".to_owned()];
    let body = serde_json::json!({
        "rid": "r-nested",
        "text": "top-level prompt",
        "video_config": {
            "_question": "the question",
            "fps": 2.0,
            "nested": {"text": "deeper: no bare match below the top"},
            "items": [{"text": "in a list: never skipped"}],
        },
    });

    let log = RequestLog::for_test(
        Some(RequestLogConfig {
            skip_names: skips(),
            ..level1(&fixture)
        }),
        false,
    );
    let mut records = receive_body(&log, &body, &http::HeaderMap::new());
    let receive = log.logged_lines().remove(0);
    assert!(!receive.contains("top-level prompt"), "{receive}");
    assert!(!receive.contains("the question"), "{receive}");
    assert!(
        receive.contains(
            "video_config={'fps': 2.0, 'nested': {'text': 'deeper: no bare match below the top'}, \
             'items': [{'text': 'in a list: never skipped'}]}"
        ),
        "{receive}"
    );
    let rid = Rid::from_client("r-nested");
    records[0].observe(&ResponseItem::Done(chunk(&rid, "z", &[1], None)));
    let finish = log.logged_lines().remove(0);
    assert!(!finish.contains("the question"), "{finish}");
    assert!(
        finish.contains("'nested': {'text': 'deeper: no bare match below the top'}"),
        "{finish}"
    );

    let log = RequestLog::for_test(
        Some(RequestLogConfig {
            skip_names: skips(),
            ..config_in(&fixture, "json", "1")
        }),
        false,
    );
    let _records = receive_body(&log, &body, &http::HeaderMap::new());
    let receive = at_fixture_time(&log.logged_lines().remove(0), &fixture);
    assert!(!receive.contains("top-level prompt"), "{receive}");
    assert!(!receive.contains("the question"), "{receive}");
    assert!(
        receive.contains(
            r#""video_config": {"fps": 2.0, "nested": {"text": "deeper: no bare match below the top"}, "items": [{"text": "in a list: never skipped"}]}"#
        ),
        "{receive}"
    );
}

/// `SGLANG_LOG_REQUEST_EXCEEDED_MS` logs only the slow finishes.
#[test]
fn exceeded_ms_skips_fast_finishes() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = RequestLog::for_test(
        Some(RequestLogConfig {
            exceeded_ms: 500,
            ..level1(&fixture)
        }),
        false,
    );
    let logger = log.logger.as_ref().unwrap();
    let out = Map::new();
    logger.finished(&PyObj::default(), &[], &out, 0.499);
    logger.finished(&PyObj::default(), &[], &out, 0.5);
    let lines = log.logged_lines();
    assert_eq!(lines.len(), 1);
    assert!(lines[0].starts_with("Finish: "));
}

/// A key the server itself adds to `custom_params` never reaches a line; the
/// client's own custom params still do.
#[test]
fn server_added_custom_params_are_not_logged() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = RequestLog::for_test_omitting(Some(level1(&fixture)), false, &["server_only"]);
    let body = serde_json::json!({
        "rid": ["a", "b"],
        "text": ["x", "y"],
        "sampling_params": [
            {"custom_params": {"server_only": "srv-added-1", "client": 1}},
            {"custom_params": {"server_only": "srv-added-2"}},
        ],
    });
    let mut records = receive_body(&log, &body, &http::HeaderMap::new());
    let receive = log.logged_lines().remove(0);
    assert!(!receive.contains("server_only"), "{receive}");
    assert!(!receive.contains("srv-added"), "{receive}");
    assert!(receive.contains("'client': 1"), "{receive}");
    // The second item's `custom_params` held only the server's key.
    assert!(!receive.contains("'custom_params': {}"), "{receive}");
    let rid = Rid::from_client("a");
    records[0].observe(&ResponseItem::Done(chunk(&rid, "z", &[3], None)));
    let finish = log.logged_lines().remove(0);
    assert!(!finish.contains("srv-added"), "{finish}");
    assert!(finish.contains("'client': 1"), "{finish}");
}

/// A crash dump leaves the server-added `custom_params` keys out of a body
/// that carries them, whole or per batch item, and keeps the client's own;
/// a body without them is still written as it came.
#[test]
fn server_added_custom_params_are_not_dumped() {
    let log = RequestLog::for_test_omitting(None, true, &["server_only"]);
    let recorder = log.recorder.as_ref().unwrap();
    let dump = |raw: &'static [u8], rid: &str| {
        let body: Value = serde_json::from_slice(raw).unwrap();
        let raw = RawBody {
            bytes: Bytes::from_static(raw),
            overrides: None,
        };
        let snapshot = log.snapshot_body(&body, Some(raw), &http::HeaderMap::new());
        let request = DumpRequest {
            body: snapshot.unwrap().dump.unwrap(),
            batch_index: None,
            rid: rid.into(),
        };
        recorder.register(request, 1.0, Arc::default());
    };
    dump(
        br#"{"rid": ["a", "b"], "text": ["x", "y"], "sampling_params": [
            {"custom_params": {"server_only": "srv-added-1", "client": 1}},
            {"custom_params": {"server_only": "srv-added-2"}}]}"#,
        "a",
    );
    let untouched: &'static [u8] =
        br#"{ "rid" : "c", "sampling_params": {"custom_params": {"client": 2}} }"#;
    dump(untouched, "c");
    let snapshot = recorder.snapshot(2.0);
    let text = String::from_utf8(snapshot.clone()).unwrap();
    assert!(!text.contains("server_only"), "{text}");
    assert!(!text.contains("srv-added"), "{text}");
    let parsed: Value = serde_json::from_slice(&snapshot).unwrap();
    assert_eq!(
        parsed["bodies"]["0"]["sampling_params"][0]["custom_params"],
        serde_json::json!({"client": 1})
    );
    assert!(
        text.contains(std::str::from_utf8(untouched).unwrap()),
        "{text}"
    );
}

/// A request an HTTP layer held before `/generate` (work an `HttpLayer` does
/// before the handler runs) counts that wait in its `Finish` latency, so
/// `SGLANG_LOG_REQUEST_EXCEEDED_MS` doesn't drop it as fast.
#[test]
fn finish_latency_counts_the_wait_before_generate() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = RequestLog::for_test(
        Some(RequestLogConfig {
            exceeded_ms: 1000,
            ..level1(&fixture)
        }),
        false,
    );
    let body = serde_json::json!({"rid": "a", "text": "x"});
    let received = ReceivedAs::Body {
        snapshot: log.snapshot_body(&body, None, &http::HeaderMap::new()),
        started_at: Some(std::time::Instant::now() - std::time::Duration::from_secs(2)),
    };
    let decoded: api::GenerateRequest = serde_json::from_value(body).unwrap();
    let (requests, batch) = into_requests(decoded, &GenerationPolicy::default()).unwrap();
    let mut records = log.receive(&requests, received, batch, true);
    log.logged_lines();
    records[0].observe(&ResponseItem::Done(chunk(
        &Rid::from_client("a"),
        "z",
        &[3],
        None,
    )));
    let lines = log.logged_lines();
    assert_eq!(lines.len(), 1, "{lines:?}");
    assert!(lines[0].starts_with("Finish: "), "{lines:?}");
}

/// A batch logs one `Receive` with every rid and one `Finish` per item, and
/// each item's dump names its index in the shared body.
#[test]
fn batch_items_log_and_dump_separately() {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let log = RequestLog::for_test(Some(level1(&fixture)), true);
    let body = serde_json::json!({
        "rid": ["a", "b"],
        "text": ["x", "y"],
        "sampling_params": [{"max_new_tokens": 1}, {"max_new_tokens": 2}],
    });
    let mut records = receive_body(&log, &body, &http::HeaderMap::new());
    let receive = log.logged_lines().remove(0);
    assert!(receive.contains("rid=['a', 'b'], "), "{receive}");
    assert!(
        receive.contains("sampling_params=[{'max_new_tokens': 1}, {'max_new_tokens': 2}], "),
        "{receive}"
    );
    let rid = Rid::from_client("b");
    records[1].observe(&ResponseItem::Done(chunk(&rid, "z", &[3], None)));
    let finish = log.logged_lines().remove(0);
    assert!(finish.contains("(rid='b', "), "{finish}");
    assert!(
        finish.contains("sampling_params={'max_new_tokens': 2}, "),
        "{finish}"
    );

    // Both items name one copy of the body.
    let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
    assert_eq!(snapshot["bodies"].as_object().unwrap().len(), 1);
    let (finished, unfinished) = (&snapshot["finished"][0], &snapshot["unfinished"][0]);
    assert_eq!(finished["batch_index"], 1);
    assert_eq!(unfinished["batch_index"], 0);
    assert_eq!(unfinished["rid"], "a");
    assert_eq!(finished["body"], unfinished["body"]);
    assert_eq!(snapshot["bodies"][finished["body"].to_string()], body);
}

fn recorded(recorder: &CrashRecorder) -> (Vec<String>, Vec<Value>) {
    let snapshot: Value = serde_json::from_slice(&recorder.snapshot(0.0)).unwrap();
    let rids = |key: &str| {
        snapshot[key]
            .as_array()
            .unwrap()
            .iter()
            .map(|record| record["rid"].as_str().unwrap().to_owned())
            .collect::<Vec<_>>()
    };
    (
        rids("finished"),
        snapshot["unfinished"].as_array().unwrap().clone(),
    )
}

fn dump_request(recorder: &CrashRecorder, rid: &str) -> DumpRequest {
    DumpRequest {
        body: recorder.body(RawBody {
            bytes: Bytes::from_static(b"{}"),
            overrides: None,
        }),
        batch_index: None,
        rid: rid.into(),
    }
}

/// Python's window: a finished request stays five minutes after it finished;
/// the health probe (`log_metrics=False`) is never kept; an unfinished one
/// carries what it generated so far, and leaves when its call is dropped.
#[test]
fn recorder_keeps_five_minutes_and_the_unfinished() {
    let recorder = CrashRecorder::default();
    let output = || Arc::new(Mutex::new(CoreOutput::default()));
    let first = recorder.register(dump_request(&recorder, "first"), 1.0, output());
    let probe = recorder.register(dump_request(&recorder, "probe"), 1.0, output());
    let partial = output();
    lock(&partial).text = "so far".into();
    lock(&partial).token_ids = vec![4, 5];
    let _running = recorder.register(dump_request(&recorder, "running"), 1.0, partial);
    let dropped = recorder.register(dump_request(&recorder, "dropped"), 1.0, output());

    recorder.finish(first, Some(&Map::new()), 10.0);
    recorder.finish(probe, None, 10.0);
    recorder.unregister(dropped);
    let (finished, unfinished) = recorded(&recorder);
    assert_eq!(finished, ["first"]);
    assert_eq!(unfinished.len(), 1);
    assert_eq!(unfinished[0]["rid"], "running");
    assert_eq!(
        unfinished[0]["out"],
        serde_json::json!({"text": "so far", "output_ids": [4, 5]})
    );

    // Just inside the window, then out of it once a later request finishes.
    let second = recorder.register(dump_request(&recorder, "second"), 2.0, output());
    recorder.finish(second, Some(&Map::new()), 309.9);
    assert_eq!(recorded(&recorder).0, ["first", "second"]);
    let third = recorder.register(dump_request(&recorder, "third"), 3.0, output());
    recorder.finish(third, Some(&Map::new()), 310.0);
    assert_eq!(recorded(&recorder).0, ["second", "third"]);
}

/// A call dropped unfinished after admission (the client went away) is kept
/// with what it generated, as Python records an aborted request; one dropped
/// before the scheduler saw it (preprocessing failed) is not.
#[test]
fn dropped_records_leave_the_unfinished_set() {
    let log = RequestLog::for_test(None, true);
    let snapshot = |log: &RequestLog| -> Value {
        serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap()
    };
    let body = serde_json::json!({"rid": "gone", "text": "hi"});
    let mut admitted = receive_body(&log, &body, &http::HeaderMap::new()).remove(0);
    admitted.admit();
    admitted.observe(&ResponseItem::Frame(chunk(
        &Rid::from_client("gone"),
        "so",
        &[4],
        None,
    )));
    let rejected = receive_body(
        &log,
        &serde_json::json!({"rid": "rejected", "text": "hi"}),
        &http::HeaderMap::new(),
    )
    .remove(0);
    assert_eq!(snapshot(&log)["unfinished"].as_array().unwrap().len(), 2);

    drop(admitted);
    drop(rejected);
    let snapshot = snapshot(&log);
    assert_eq!(snapshot["unfinished"], serde_json::json!([]));
    let finished = snapshot["finished"].as_array().unwrap();
    assert_eq!(finished.len(), 1);
    assert_eq!(finished[0]["rid"], "gone");
    assert_eq!(finished[0]["out"]["text"], "so");
    assert_eq!(finished[0]["out"]["output_ids"], serde_json::json!([4]));
    assert_eq!(
        finished[0]["out"]["meta_info"]["finish_reason"],
        Value::Null
    );
}

/// A crash dump keeps the body's bytes as they came. With header overrides
/// it applies them only when written, and the dump is byte for byte the one
/// serializing the overridden body on every request gave.
#[test]
fn dump_keeps_the_raw_body() {
    // Spacing, escapes and number spellings that serializing changes.
    let raw = Bytes::from_static(
        br#"{ "rid" : "client", "text": "\u00e9", "input_ids": [1, 2,3],
            "sampling_params": {"temperature": 7E-1, "top_p": 1.0e0}, "stream": false }"#,
    );
    let dump = |body: &Value, raw: Option<RawBody>| -> Vec<u8> {
        let log = RequestLog::for_test(None, true);
        let snapshot = log.snapshot_body(body, raw, &http::HeaderMap::new());
        let recorder = log.recorder.as_ref().unwrap();
        let request = DumpRequest {
            body: snapshot.unwrap().dump.unwrap(),
            batch_index: None,
            rid: "r".into(),
        };
        recorder.register(request, 1.0, Arc::default());
        recorder.snapshot(2.0)
    };
    let mut body: Value = serde_json::from_slice(&raw).unwrap();
    let exact = RawBody {
        bytes: raw.clone(),
        overrides: None,
    };
    let expected = [br#"{"bodies":{"0":"#.as_slice(), &raw, b"},"].concat();
    assert!(dump(&body, Some(exact)).starts_with(&expected));

    // The native handler: one override replaces a field, one adds a field.
    let overrides = serde_json::json!({"rid": "router", "bootstrap_room": i64::MAX});
    let overrides = overrides.as_object().unwrap();
    for (field, value) in overrides {
        body.as_object_mut()
            .unwrap()
            .insert(field.clone(), value.clone());
    }
    let overridden = RawBody {
        bytes: raw,
        overrides: Some(overrides.clone()),
    };
    // `None` serializes `body`, as every overridden request used to.
    assert_eq!(
        String::from_utf8(dump(&body, Some(overridden))).unwrap(),
        String::from_utf8(dump(&body, None)).unwrap()
    );
}

/// A request an adapter built keeps its media in the dump, in the fields
/// Python's request takes them in; its log line summarizes the media a level
/// does not show, with or without the dump.
#[test]
fn built_request_keeps_its_media() {
    use crate::message::multimodal::MediaHints;
    use crate::message::request::MmData;

    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let request = || GenerateRequest {
        rid: Rid::from_client("with-media"),
        text: Some("look".into()),
        mm: Some(Box::new(MmData {
            image_data: vec![
                MmItem::Source("data:image/png;base64,AAAA".into()),
                MmItem::Ref {
                    url: "file:///i.png".into(),
                    hints: MediaHints {
                        detail: Some("low".into()),
                        ..Default::default()
                    },
                },
            ],
            video_data: vec![MmItem::Ref {
                url: "file:///v.mp4".into(),
                hints: MediaHints {
                    fps: Some(2.0),
                    num_frames: Some(8),
                    min_frames: Some(4),
                    max_frames: Some(16),
                    max_tokens_per_frame: Some(64),
                    ..Default::default()
                },
            }],
            ..Default::default()
        })),
        ..Default::default()
    };
    let summary = ", multimodal={'image': {'count': 2, 'payload_len': 39}, \
                   'video': {'count': 1, 'payload_len': 13}}";
    let unrecorded = RequestLog::for_test(Some(level1(&fixture)), false);
    let _record = unrecorded.receive(&[request()], ReceivedAs::without_headers(), false, true);
    let received = &unrecorded.logged_lines()[0];
    assert!(received.contains(summary), "{received}");

    let log = RequestLog::for_test(Some(level1(&fixture)), true);
    let _record = log
        .receive(&[request()], ReceivedAs::without_headers(), false, true)
        .remove(0);
    let received = &log.logged_lines()[0];
    assert!(received.contains(summary), "{received}");
    let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
    let body = &snapshot["bodies"][snapshot["unfinished"][0]["body"].to_string()];
    assert_eq!(
        body["image_data"],
        serde_json::json!([
            "data:image/png;base64,AAAA",
            {"url": "file:///i.png", "detail": "low"}
        ])
    );
    assert_eq!(
        body["video_data"],
        serde_json::json!([{
            "url": "file:///v.mp4", "fps": 2.0, "num_frames": 8, "min_frames": 4,
            "max_frames": 16, "max_tokens_per_frame": 64,
        }])
    );
    assert_eq!(body["audio_data"], Value::Null);
}

/// A target directory's file, written through the process writer, rolls over
/// as `TimedRotatingFileHandler(when="H")` rolls it: an hour after it was
/// opened (not on the hour), renamed after the hour that started, then an hour
/// after the rollover.
#[test]
fn log_file_rotates_hourly() {
    let dir = std::env::temp_dir().join(format!("request-log-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("host_3.log");
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let targets = Arc::new(
        Targets::open(&RequestLogConfig {
            stdout: false,
            files: vec![path.to_string_lossy().into_owned()],
            ..level1(&fixture)
        })
        .unwrap(),
    );
    LogSink::Targets(targets.clone()).emit("through the writer");
    flush_request_log();
    let written = std::fs::read_to_string(&path).unwrap();
    assert!(written.ends_with("] through the writer\n"), "{written}");

    let mut files = lock(&targets.files);
    let file = &mut files[0];
    let opened = file.rollover_at - ROTATE_INTERVAL;
    let later = opened + ROTATE_INTERVAL * 2 + Duration::from_secs(1);
    file.write_line(b"next hour\n", later).unwrap();
    assert_eq!(std::fs::read_to_string(&path).unwrap(), "next hour\n");
    let started: chrono::DateTime<chrono::Local> = opened.into();
    let rotated = format!("{}{}", path.display(), started.format(".%Y-%m-%d_%H"));
    assert_eq!(std::fs::read_to_string(rotated).unwrap(), written);
    assert_eq!(file.rollover_at, later + ROTATE_INTERVAL);
    drop(files);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A rollover names the file across a DST change as Python does, never
/// replaces an archive (Python takes a taken name as already rolled over and
/// keeps writing), outlives a log file deleted under it, and reads times in
/// whole seconds as Python does.
#[test]
fn rollover_keeps_archives_and_survives_a_deleted_file() {
    let dir = std::env::temp_dir().join(format!("request-log-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    let path = dir.join("host_0.log");
    let read = |suffix: &str| std::fs::read_to_string(format!("{}{suffix}", path.display()));
    // America/Los_Angeles, whose DST ends at 09:00 UTC on 2026-11-01.
    let dst_end = UNIX_EPOCH + Duration::from_secs(1_793_523_600);
    let la = |at: SystemTime| {
        let hours = if at < dst_end { 7 } else { 8 };
        chrono::FixedOffset::west_opt(hours * 3600).unwrap()
    };
    let utc = |minutes: u64| dst_end + Duration::from_secs(minutes * 60);
    let mut file = RotatingFile::open(path.clone(), SystemTime::now()).unwrap();
    let roll = |file: &mut RotatingFile, minutes, line: &[u8]| {
        file.rollover_at = utc(minutes);
        file.roll_over(utc(minutes), la).unwrap();
        file.write_line(line, utc(minutes)).unwrap();
    };
    file.write_line(b"01:30 PDT\n", SystemTime::now()).unwrap();
    // 01:30 PDT to 01:30 PST: named after 00:30 PDT, as Python shifts it.
    roll(&mut file, 30, b"01:30 PST\n");
    assert_eq!(read(".2026-11-01_00").unwrap(), "01:30 PDT\n");
    // So the repeated hour gets its own name.
    roll(&mut file, 90, b"02:30 PST\n");
    assert_eq!(read(".2026-11-01_01").unwrap(), "01:30 PST\n");
    // A taken name is left alone; the file keeps its lines.
    std::fs::write(format!("{}.2026-11-01_02", path.display()), "kept\n").unwrap();
    roll(&mut file, 150, b"03:30 PST\n");
    assert_eq!(read(".2026-11-01_02").unwrap(), "kept\n");
    assert_eq!(read("").unwrap(), "02:30 PST\n03:30 PST\n");
    // A deleted file is not renamed and is created again.
    std::fs::remove_file(&path).unwrap();
    roll(&mut file, 210, b"04:30 PST\n");
    assert_eq!(read("").unwrap(), "04:30 PST\n");
    assert!(read(".2026-11-01_03").is_err());

    // Australia/Lord_Howe, whose DST ends by half an hour at 15:00 UTC on
    // 2026-04-04: Python still shifts by a whole hour.
    let path = dir.join("host_1.log");
    let mut file = RotatingFile::open(path.clone(), SystemTime::now()).unwrap();
    let dst_end = UNIX_EPOCH + Duration::from_secs(1_775_314_800);
    let lord_howe = |at: SystemTime| {
        let minutes = if at < dst_end { 11 * 60 } else { 10 * 60 + 30 };
        chrono::FixedOffset::east_opt(minutes * 60).unwrap()
    };
    // 01:45 to 02:15 (+10:30), named after 00:45 (+11).
    file.rollover_at = dst_end + Duration::from_secs(45 * 60);
    file.roll_over(file.rollover_at, lord_howe).unwrap();
    assert!(std::fs::exists(format!("{}.2026-04-05_00", path.display())).unwrap());

    // Python reads the file time and the clock in whole seconds.
    let path = dir.join("host_2.log");
    let created = std::fs::File::create(&path).unwrap();
    created
        .set_modified(dst_end + Duration::from_millis(900))
        .unwrap();
    let mut file = RotatingFile::open(path, SystemTime::now()).unwrap();
    assert_eq!(file.rollover_at, dst_end + ROTATE_INTERVAL);
    let later = dst_end + ROTATE_INTERVAL * 2;
    file.write_line(b"x\n", later + Duration::from_millis(100))
        .unwrap();
    assert_eq!(file.rollover_at, later + ROTATE_INTERVAL);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A writer output that takes no line until it is released.
struct StuckSink {
    released: Arc<(Mutex<bool>, std::sync::Condvar)>,
    written: Arc<Mutex<Vec<String>>>,
}

impl std::io::Write for StuckSink {
    fn write(&mut self, line: &[u8]) -> std::io::Result<usize> {
        let (released, wake) = &*self.released;
        drop(wake.wait_while(lock(released), |released| !*released));
        lock(&self.written).push(String::from_utf8(line.to_vec()).unwrap());
        Ok(line.len())
    }

    fn flush(&mut self) -> std::io::Result<()> {
        Ok(())
    }
}

/// Writes `count` numbered lines from another thread to a writer whose output
/// is stuck, then releases it and stops the writer. Returns whether every
/// write returned while the output was stuck, the lines written out in the
/// end, and the lines dropped.
fn write_past_a_stuck_sink(full_buffer: FullBuffer, count: usize) -> (bool, Vec<String>, usize) {
    let released = Arc::new((Mutex::new(false), std::sync::Condvar::new()));
    let written = Arc::new(Mutex::new(Vec::new()));
    let targets = Arc::new(Targets {
        stdout: false,
        paths: Vec::new(),
        files: Mutex::default(),
    });
    let sink = StuckSink {
        released: released.clone(),
        written: written.clone(),
    };
    let writer = Writer::with_output(targets, full_buffer, sink);
    let mut lines = writer.writer.clone();
    let (done, finished) = mpsc::channel();
    std::thread::spawn(move || {
        for i in 0..count {
            lines.write_all(format!("{i}\n").as_bytes()).unwrap();
        }
        done.send(()).unwrap();
    });
    let returned_while_stuck = finished.recv_timeout(Duration::from_secs(2)).is_ok();
    *lock(&released.0) = true;
    released.1.notify_all();
    if !returned_while_stuck {
        finished.recv_timeout(Duration::from_secs(10)).unwrap();
    }
    let dropped = writer.writer.error_counter().dropped_lines();
    drop(writer);
    let written = std::mem::take(&mut *lock(&written));
    (returned_while_stuck, written, dropped)
}

/// Under `drop`, a stuck sink holds up no write: a line that does not fit is
/// dropped whole, and the drops reach the metric when the writer stops. The
/// lines kept are written out in order.
#[test]
fn a_full_buffer_drops_lines_without_waiting() {
    let before = dropped_lines_metric().value(&[]).unwrap_or(0);
    let count = BUFFERED_LINES + 100;
    let (returned_while_stuck, written, dropped) = write_past_a_stuck_sink(FullBuffer::Drop, count);
    assert!(returned_while_stuck);
    // The writer thread holds one line; the buffer holds the rest it keeps.
    assert!(dropped >= count - BUFFERED_LINES - 1, "{dropped} dropped");
    assert_eq!(written.len() + dropped, count);
    let numbers: Vec<usize> = written
        .iter()
        .map(|line| line.strip_suffix('\n').unwrap().parse().unwrap())
        .collect();
    assert!(numbers.is_sorted());
    // The reporter reports the last drops from its own thread.
    let deadline = Instant::now() + Duration::from_secs(10);
    while dropped_lines_metric().value(&[]) != Some(before + dropped as u64) {
        assert!(Instant::now() < deadline, "drops not reported");
        std::thread::sleep(Duration::from_millis(10));
    }
}

/// Under `wait`, a write waits for room while the sink is stuck, and no line
/// is lost.
#[test]
fn a_full_buffer_waits_until_the_sink_drains() {
    let count = BUFFERED_LINES + 2;
    let (returned_while_stuck, written, dropped) = write_past_a_stuck_sink(FullBuffer::Wait, count);
    assert!(!returned_while_stuck);
    assert_eq!(dropped, 0);
    let expected: Vec<String> = (0..count).map(|i| format!("{i}\n")).collect();
    assert_eq!(written, expected);
}

/// A converted request's sampling params are ones `/generate` takes back: its
/// stops kept, under the client's names.
#[test]
fn typed_sampling_params_can_be_sent_again() {
    let sent = serde_json::json!({"stop": "END", "stop_regex": ["a+"], "temperature": 0.0});
    let mut params: SamplingParams = serde_json::from_value(sent).unwrap();
    params.normalize(false, 1000).unwrap();
    let dict = sampling_params_dict(&params);
    assert_eq!(dict["stop"], serde_json::json!(["END"]));
    let mut again: SamplingParams = serde_json::from_value(dict).unwrap();
    again.normalize(false, 1000).unwrap();
    assert_eq!(again, params);
}

/// A server launched with request logging off, writing its log lines to
/// `log_file`, whose request logging and dumps can be changed.
fn changeable(log_file: &std::path::Path, crash_dump: bool) -> Arc<RequestLogControl> {
    let fixture: Value = serde_json::from_str(FIXTURE).unwrap();
    let modes = ["text", "json"]
        .into_iter()
        .flat_map(|format| (0..4).map(move |level: i64| (format, level)));
    RequestLogControl::from_server_args(&ServerArgs {
        crash_dump,
        runtime_logging: Some(crate::message::config::RuntimeLoggingConfig {
            log_requests_level: 2,
            json: false,
            modes: modes
                .map(|(format, level)| {
                    let config = RequestLogConfig {
                        stdout: false,
                        files: vec![log_file.to_string_lossy().into_owned()],
                        ..config_in(&fixture, format, &level.to_string())
                    };
                    (level, config)
                })
                .collect(),
            request_module: "sglang.srt.managers.io_struct".into(),
            request_defaults: ["rid", "text", "input_ids", "image_data"]
                .map(|name| (name.to_owned(), "null".to_owned()))
                .to_vec(),
        }),
        ..Default::default()
    })
    .unwrap()
}

/// Send one request through `control`'s log, and finish it.
fn serve_one(control: &RequestLogControl, rid: &str) {
    if let Some(mut record) = arrive(control, rid) {
        finish(&mut record);
    }
}

fn arrive(control: &RequestLogControl, rid: &str) -> Option<RequestRecord> {
    let body = serde_json::json!({"rid": rid, "text": "hi"});
    let log = control.current()?;
    receive_body(&log, &body, &http::HeaderMap::new()).pop()
}

fn finish(record: &mut RequestRecord) {
    let rid = Rid::from_client(&record.rid);
    let stop = FinishReason::from(FinishKind::stop(None));
    record.observe(&ResponseItem::Done(chunk(&rid, "z", &[3], Some(stop))));
}

fn waiting_dumps(control: &RequestLogControl) -> Vec<usize> {
    control
        .dumper()
        .unwrap()
        .waiting()
        .try_iter()
        .map(|dump| dump.len())
        .collect()
}

fn scratch_dir() -> PathBuf {
    let dir = std::env::temp_dir().join(format!("request-log-{}", uuid::Uuid::new_v4()));
    std::fs::create_dir(&dir).unwrap();
    dir
}

/// Logging turned on while the server runs logs each request that arrives from
/// then on, at the level and in the format asked for, and keeps what a change
/// does not name.
#[test]
fn logging_changes_while_the_server_runs() {
    let dir = scratch_dir();
    let path = dir.join("host_0.log");
    let control = changeable(&path, false);
    let change = |change: LoggingConfig| control.configure(&change).unwrap();
    assert!(control.current().is_none(), "nothing on, nothing kept");
    serve_one(&control, "before");
    change(LoggingConfig {
        log_requests: Some(true),
        ..Default::default()
    });
    serve_one(&control, "launch-level");
    let mut across = arrive(&control, "across").unwrap();
    change(LoggingConfig {
        log_requests_level: Some(0),
        log_requests_format: Some("json".into()),
        ..Default::default()
    });
    serve_one(&control, "level-0");
    change(LoggingConfig {
        log_requests: Some(false),
        ..Default::default()
    });
    assert!(control.current().is_none());
    serve_one(&control, "after");
    finish(&mut across);
    flush_request_log();

    let lines = std::fs::read_to_string(&path).unwrap();
    let lines: Vec<&str> = lines
        .lines()
        .map(|line| line.split_once("] ").unwrap().1)
        .collect();
    let starts = |i: usize, start: &str| assert!(lines[i].starts_with(start), "{}", lines[i]);
    assert_eq!(lines.len(), 6, "{lines:?}");
    starts(
        0,
        "Receive: obj=GenerateReqInput(rid='launch-level', session_id=None, text='hi'",
    );
    starts(1, "Finish: obj=GenerateReqInput(rid='launch-level', ");
    starts(2, "Receive: obj=GenerateReqInput(rid='across', ");
    let received: Value = serde_json::from_str(lines[3]).unwrap();
    assert_eq!(received["event"], "request.received");
    assert_eq!(received["rid"], "level-0");
    assert_eq!(
        received["obj"].get("text"),
        None,
        "level 0 leaves the prompt out"
    );
    assert!(lines[4].contains("request.finished"), "{}", lines[4]);
    // A request ends in the log it started in.
    starts(5, "Finish: obj=GenerateReqInput(rid='across', ");
    std::fs::remove_dir_all(dir).unwrap();
}

/// A dump is due at every `dump_requests_threshold` finished requests, over
/// changes of the folder or threshold; stopping writes nothing more, not even
/// for a request still running.
#[test]
fn requests_are_dumped_at_the_threshold() {
    let dir = scratch_dir();
    let control = changeable(&dir.join("host_0.log"), false);
    let change = |change: LoggingConfig| control.configure(&change).unwrap();
    let folder = |name: &str| Some(dir.join(name).to_string_lossy().into_owned());
    change(LoggingConfig {
        dump_requests_folder: folder("a/b"),
        dump_requests_threshold: Some(2),
        ..Default::default()
    });
    assert!(dir.join("a/b").is_dir(), "created when asked for");
    for rid in ["1", "2", "3"] {
        serve_one(&control, rid);
    }
    assert_eq!(waiting_dumps(&control), [2]);
    change(LoggingConfig {
        dump_requests_folder: folder("c"),
        dump_requests_threshold: Some(1),
        ..Default::default()
    });
    serve_one(&control, "4");
    let dump = control.dumper().unwrap().waiting().try_recv().unwrap();
    assert_eq!(
        (dump.folder().to_owned(), dump.len()),
        (folder("c").unwrap(), 2)
    );

    let mut running = arrive(&control, "5").unwrap();
    change(LoggingConfig {
        dump_requests_folder: Some(String::new()),
        ..Default::default()
    });
    assert!(control.current().is_none());
    finish(&mut running);
    assert!(waiting_dumps(&control).is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

/// Dumps no one writes do not pile up in the serving process.
#[test]
fn dumps_past_the_waiting_ones_are_dropped() {
    let dir = scratch_dir();
    let control = changeable(&dir.join("host_0.log"), false);
    control
        .configure(&LoggingConfig {
            dump_requests_folder: Some(dir.to_string_lossy().into_owned()),
            dump_requests_threshold: Some(1),
            ..Default::default()
        })
        .unwrap();
    let logs = crate::utils::logging::capture_logs();
    for i in 0..6 {
        serve_one(&control, &i.to_string());
    }
    assert_eq!(waiting_dumps(&control), [1; 4]);
    assert_eq!(logs.text().matches("request dump dropped").count(), 2);
    std::fs::remove_dir_all(dir).unwrap();
}

/// The crash dump keeps recording through a change, and a health probe is in
/// no dump.
#[test]
fn a_change_keeps_the_crash_dump_history() {
    let dir = scratch_dir();
    let control = changeable(&dir.join("host_0.log"), true);
    serve_one(&control, "before");
    control
        .configure(&LoggingConfig {
            dump_requests_folder: Some(dir.to_string_lossy().into_owned()),
            dump_requests_threshold: Some(1),
            ..Default::default()
        })
        .unwrap();
    serve_one(&control, "after");
    let log = control.current().unwrap();
    let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
    assert_eq!(snapshot["finished"][0]["rid"], "before");
    assert_eq!(snapshot["finished"][1]["rid"], "after");
    assert_eq!(waiting_dumps(&control), [1]);

    let probe = health_probe_request(Rid::from(format!("{HEALTH_CHECK_RID_PREFIX}1")), false);
    let mut records = log.receive(&[probe], ReceivedAs::without_headers(), false, false);
    finish(&mut records[0]);
    assert!(waiting_dumps(&control).is_empty());
    std::fs::remove_dir_all(dir).unwrap();
}

/// The dumps hold a chat request's prompt: its text until it is encoded, then
/// the ids alone, which are what ran.
#[test]
fn dumps_hold_the_chat_prompt() {
    let dir = scratch_dir();
    let control = changeable(&dir.join("host_0.log"), true);
    control
        .configure(&LoggingConfig {
            dump_requests_folder: Some(dir.to_string_lossy().into_owned()),
            dump_requests_threshold: Some(1),
            ..Default::default()
        })
        .unwrap();
    let mut request = GenerateRequest {
        rid: "chat".into(),
        chat_prompt: Some(Box::new(crate::message::request::RenderedChat::new(
            sglang_processor::dynamo_renderer::RenderedPrompt::text("<user>hi".into()),
            " there".into(),
        ))),
        ..Default::default()
    };
    let log = control.current().unwrap();
    let received = ReceivedAs::without_headers();
    let mut record = log
        .receive(std::slice::from_ref(&request), received, false, true)
        .pop()
        .unwrap();
    let crash_dump_body = || {
        let snapshot: Value = serde_json::from_slice(&log.crash_dump_snapshot().unwrap()).unwrap();
        let (_, body) = snapshot["bodies"]
            .as_object()
            .unwrap()
            .iter()
            .next()
            .unwrap();
        (body["text"].clone(), body["input_ids"].clone())
    };
    assert_eq!(crash_dump_body(), ("<user>hi there".into(), Value::Null));

    record.keep_inputs(&mut request);
    let encoded = request.chat_prompt_ids.unwrap();
    encoded.set([7, 8].into()).unwrap();
    let ids = serde_json::json!([7, 8]);
    assert_eq!(crash_dump_body(), (Value::Null, ids.clone()));
    finish(&mut record);
    let dump = control.dumper().unwrap().waiting().try_recv().unwrap();
    let dumped = dump.attributes();
    assert_eq!(dumped[0].get("text"), None);
    assert_eq!(dumped[0]["input_ids"], ids);
    std::fs::remove_dir_all(dir).unwrap();
}

/// A setting that cannot be applied is refused, and nothing changes.
#[test]
fn unusable_logging_settings_are_refused() {
    let dir = scratch_dir();
    let file = dir.join("file");
    std::fs::write(&file, "").unwrap();
    let under_a_file = file.join("dumps").to_string_lossy().into_owned();
    let control = changeable(&dir.join("host_0.log"), false);
    let on = LoggingConfig {
        log_requests: Some(true),
        ..Default::default()
    };
    for (change, refusal) in [
        (
            LoggingConfig {
                log_requests_level: Some(4),
                ..on.clone()
            },
            "invalid log_requests_level: 4",
        ),
        (
            LoggingConfig {
                log_requests_format: Some("xml".into()),
                ..on.clone()
            },
            "invalid log_requests_format: \"xml\"",
        ),
        (
            LoggingConfig {
                dump_requests_threshold: Some(0),
                ..on.clone()
            },
            "dump_requests_threshold must be at least 1, got 0",
        ),
        (
            LoggingConfig {
                dump_requests_folder: Some(under_a_file),
                ..on.clone()
            },
            "cannot write to dump_requests_folder",
        ),
        (
            LoggingConfig {
                crash_dump_folder: Some("/crash".into()),
                ..on.clone()
            },
            "crash_dump_folder is fixed at launch",
        ),
    ] {
        let error = control.configure(&change).unwrap_err();
        assert!(error.starts_with(refusal), "{error}");
        assert!(control.current().is_none(), "{refusal}: applied in part");
    }
    std::fs::remove_dir_all(dir).unwrap();
}
