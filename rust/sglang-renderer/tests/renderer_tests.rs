//! Behavioral parity and HTTP contract tests for the standalone CPU renderer:
//! - DeepSeek V4.1 image grid sizing matches `deepseek_v41_image_processing.py`
//! - Multi-image placeholder expansion yields exact inclusive offsets while literal
//!   image token text in user messages is never expanded
//! - Tool-call, reasoning effort, continuation state, and HTTP endpoints match the wire schema

use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};

use axum::body::Body;
use axum::http::{Request, StatusCode};
use serde_json::{Value, json};
use sglang_renderer::{
    ChatRenderer, ImageGrid, RenderResponse, RendererConfig, VisionConfig, build_router,
    plan_deepseek_v41_grid,
};
use tower::ServiceExt;

struct TempDir(PathBuf);

impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

static NEXT_DIR_ID: AtomicU64 = AtomicU64::new(0);

fn temp_dir(label: &str) -> TempDir {
    let seq = NEXT_DIR_ID.fetch_add(1, Ordering::Relaxed);
    let path = std::env::temp_dir().join(format!(
        "sglang-renderer-{label}-{}-{seq}",
        std::process::id()
    ));
    std::fs::create_dir_all(&path).unwrap();
    TempDir(path)
}

const TEST_IMAGE_TOKEN_ID: u32 = 15;

/// Minimal DeepSeek V4.1 checkpoint with a WordLevel vocab and all recipe special tokens.
fn write_deepseek_v41_checkpoint(label: &str) -> TempDir {
    let dir = temp_dir(label);

    let config = json!({
        "model_type": "deepseek_v41",
        "architectures": ["DeepseekV41ForCausalLM"],
        "image_token_id": TEST_IMAGE_TOKEN_ID,
        "vision_config": {
            "patch_size": 14,
            "downsample_ratio": 3,
            "max_image_tokens": 1024,
            "min_pixels": 295936
        }
    });
    std::fs::write(dir.0.join("config.json"), config.to_string()).unwrap();

    // Full ASCII + UTF-8 fallback via WordLevel would collapse unknown tokens into UNK;
    // build a WordLevel vocab with distinct words plus all required DeepSeek special tokens
    // so tests can inspect exact token boundaries cleanly.
    let words = [
        "[UNK]",
        "Compare",
        "and",
        "done",
        "look",
        "hello",
        "world",
        "weather",
        "Tokyo",
        "Reasoning",
    ];
    let mut vocab = serde_json::Map::new();
    for (idx, word) in words.iter().enumerate() {
        vocab.insert((*word).into(), json!(idx));
    }

    let specials = [
        (10u32, "<｜begin▁of▁sentence｜>"),
        (11, "<｜User｜>"),
        (12, "<｜Assistant｜>"),
        (13, "<think>"),
        (14, "</think>"),
        (TEST_IMAGE_TOKEN_ID, "<｜deepseek_image｜>"),
        (16, "<｜end▁of▁sentence｜>"),
    ];
    let mut added_tokens = Vec::new();
    for (id, content) in specials {
        vocab.insert(content.into(), json!(id));
        added_tokens.push(json!({
            "id": id,
            "content": content,
            "single_word": false,
            "lstrip": false,
            "rstrip": false,
            "normalized": false,
            "special": true
        }));
    }

    let tokenizer = json!({
        "version": "1.0",
        "added_tokens": added_tokens,
        "pre_tokenizer": {"type": "Whitespace"},
        "model": {
            "type": "WordLevel",
            "unk_token": "[UNK]",
            "vocab": vocab
        }
    });
    std::fs::write(dir.0.join("tokenizer.json"), tokenizer.to_string()).unwrap();
    std::fs::write(
        dir.0.join("tokenizer_config.json"),
        json!({"bos_token": "<｜begin▁of▁sentence｜>"}).to_string(),
    )
    .unwrap();
    dir
}

/// Cross-check against exact outputs of `deepseek_v41_image_processing.py::plan_image_grid`.
#[test]
fn deepseek_v41_grid_sizing_matches_python_reference() {
    let default_cfg = VisionConfig::default();
    // (width, height, vit_h, vit_w, grid_h, grid_w, num_tokens)
    let default_cases: &[(u32, u32, u32, u32, u32, u32, usize)] = &[
        (1, 1, 39, 39, 13, 13, 184),
        (14, 14, 39, 39, 13, 13, 184),
        (42, 42, 39, 39, 13, 13, 184),
        (100, 100, 39, 39, 13, 13, 184),
        (224, 224, 39, 39, 13, 13, 184),
        (320, 240, 34, 45, 12, 15, 194),
        (543, 543, 39, 39, 13, 13, 184),
        (544, 544, 39, 39, 13, 13, 184),
        (545, 545, 39, 39, 13, 13, 184),
        (560, 560, 40, 40, 14, 14, 212),
        (640, 480, 35, 46, 12, 16, 206),
        (700, 1000, 72, 50, 24, 17, 434),
        (1000, 700, 50, 72, 17, 24, 427),
        (1024, 768, 55, 74, 19, 25, 496),
        (1280, 720, 52, 92, 18, 31, 578),
        (1344, 1344, 93, 93, 31, 31, 994),
        (1302, 1302, 93, 93, 31, 31, 994),
        (1920, 1080, 69, 122, 23, 41, 968),
        (2048, 2048, 93, 93, 31, 31, 994),
        (3840, 2160, 69, 122, 23, 41, 968),
        (4096, 3072, 81, 108, 27, 36, 1001),
        (8000, 6000, 81, 108, 27, 36, 1001),
        (10, 50000, 1533, 3, 511, 1, 1024),
        (50000, 10, 3, 3063, 1, 1021, 1024),
        (100, 10000, 715, 8, 239, 3, 958),
        (10000, 100, 8, 715, 3, 239, 722),
        (50, 20000, 1200, 3, 400, 1, 802),
        (20000, 50, 4, 1429, 2, 477, 958),
        (43, 1345, 218, 7, 73, 3, 294),
        (1345, 43, 7, 218, 3, 73, 224),
        (1303, 1303, 93, 93, 31, 31, 994),
    ];

    for &(w, h, vit_h, vit_w, grid_h, grid_w, num_tokens) in default_cases {
        let got = plan_deepseek_v41_grid(w, h, &default_cfg).unwrap();
        assert_eq!(
            got,
            ImageGrid {
                vit_h,
                vit_w,
                grid_h,
                grid_w,
                num_tokens,
            },
            "mismatch for {w}x{h}"
        );
    }

    let custom_cfg = VisionConfig {
        patch_size: 14,
        downsample_ratio: 3,
        max_n_token: 512,
        min_pixels: 65_536,
        max_wh_ratio: Some(8),
        image_token_id: None,
    };
    let custom_cases: &[(u32, u32, u32, u32, u32, u32, usize)] = &[
        (100, 100, 19, 19, 7, 7, 58),
        (2000, 100, 8, 58, 3, 20, 65),
        (100, 2000, 143, 8, 48, 3, 194),
        (1920, 1080, 48, 85, 16, 29, 482),
        (4000, 200, 15, 115, 5, 39, 202),
        (800, 100, 8, 58, 3, 20, 65),
    ];
    for &(w, h, vit_h, vit_w, grid_h, grid_w, num_tokens) in custom_cases {
        let got = plan_deepseek_v41_grid(w, h, &custom_cfg).unwrap();
        assert_eq!(
            got,
            ImageGrid {
                vit_h,
                vit_w,
                grid_h,
                grid_w,
                num_tokens,
            },
            "custom mismatch for {w}x{h}"
        );
    }
}

#[test]
fn deepseek_v41_multi_image_expansion_and_literal_token_isolation() {
    let dir = write_deepseek_v41_checkpoint("dsv41-multi-img");
    let renderer =
        ChatRenderer::load(&RendererConfig::for_model_path(dir.0.to_str().unwrap())).unwrap();
    assert_eq!(renderer.image_token_id(), Some(TEST_IMAGE_TOKEN_ID));

    // Include literal `<｜deepseek_image｜>` in text alongside two real `image_metadata` parts:
    // only the two real image parts may expand into `TEST_IMAGE_TOKEN_ID` spans.
    let req = json!({
        "model": "deepseek-v4.1",
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": "Compare <｜deepseek_image｜>"},
                    {
                        "type": "image_metadata",
                        "image_metadata": {
                            "width": 1024,
                            "height": 768,
                            "content_hash": "aabbcc01"
                        }
                    },
                    {"type": "text", "text": "and"},
                    {
                        "type": "image_metadata",
                        "image_metadata": {
                            "width": 1920,
                            "height": 1080,
                            "content_hash": "ddeeff02"
                        }
                    },
                    {"type": "text", "text": "done"}
                ]
            }
        ]
    });

    let resp = renderer.render(req).unwrap();
    assert_eq!(resp.mm_items.len(), 2);
    assert!(!resp.require_reasoning);
    assert_eq!(resp.initial_reasoning_state, None);

    let first = &resp.mm_items[0];
    assert_eq!(first.modality, "image");
    assert_eq!(first.content_hash, "aabbcc01");
    assert_eq!(
        (
            first.vit_h,
            first.vit_w,
            first.grid_h,
            first.grid_w,
            first.num_tokens
        ),
        (55, 74, 19, 25, 496)
    );
    assert_eq!(first.offset_end, first.offset_start + first.num_tokens - 1);

    let second = &resp.mm_items[1];
    assert_eq!(second.modality, "image");
    assert_eq!(second.content_hash, "ddeeff02");
    assert_eq!(
        (
            second.vit_h,
            second.vit_w,
            second.grid_h,
            second.grid_w,
            second.num_tokens
        ),
        (69, 122, 23, 41, 968)
    );
    assert_eq!(
        second.offset_end,
        second.offset_start + second.num_tokens - 1
    );
    assert!(second.offset_start > first.offset_end + 1);

    // Every token inside [offset_start, offset_end] is TEST_IMAGE_TOKEN_ID,
    // and NO token outside the two spans is TEST_IMAGE_TOKEN_ID.
    let total_image_tokens = resp
        .input_ids
        .iter()
        .filter(|&&id| id == TEST_IMAGE_TOKEN_ID)
        .count();
    assert_eq!(total_image_tokens, first.num_tokens + second.num_tokens);
    assert!(
        resp.input_ids[first.offset_start..=first.offset_end]
            .iter()
            .all(|&id| id == TEST_IMAGE_TOKEN_ID)
    );
    assert!(
        resp.input_ids[second.offset_start..=second.offset_end]
            .iter()
            .all(|&id| id == TEST_IMAGE_TOKEN_ID)
    );
    // The "and" token sits strictly between the two image spans.
    assert_eq!(resp.input_ids[first.offset_end + 1], 2);
}

#[test]
fn deepseek_v41_tools_reasoning_effort_and_continuation_state() {
    let dir = write_deepseek_v41_checkpoint("dsv41-reasoning");
    let renderer =
        ChatRenderer::load(&RendererConfig::for_model_path(dir.0.to_str().unwrap())).unwrap();

    // 1. Float reasoning_effort + tools enables reasoning and appends `<think>` (id 13).
    let with_tools = json!({
        "model": "deepseek-v4.1",
        "messages": [
            {"role": "user", "content": "weather Tokyo"},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": "call_1",
                    "type": "function",
                    "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\"}"}
                }]
            },
            {"role": "tool", "tool_call_id": "call_1", "content": "sunny"}
        ],
        "tools": [{
            "type": "function",
            "function": {
                "name": "get_weather",
                "description": "Lookup city weather",
                "parameters": {
                    "type": "object",
                    "properties": {"city": {"type": "string"}},
                    "required": ["city"]
                }
            }
        }],
        "reasoning_effort": 0.5,
        "stop": ["END", "STOP"],
        "stop_token_ids": [16]
    });
    let resp = renderer.render(with_tools).unwrap();
    assert!(resp.require_reasoning);
    assert_eq!(resp.initial_reasoning_state, None);
    assert_eq!(resp.stop, vec!["END", "STOP"]);
    assert_eq!(resp.stop_token_ids, vec![16]);
    assert!(resp.mm_items.is_empty());
    assert_eq!(resp.input_ids.last().copied(), Some(13));

    // 2. Continuation inside open reasoning -> require_reasoning=true, initial_reasoning_state="open".
    let open_cont = json!({
        "model": "deepseek-v4.1",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hello world"}
        ],
        "continue_final_message": true,
        "chat_template_kwargs": {"thinking": true}
    });
    let open_resp = renderer.render(open_cont).unwrap();
    assert!(open_resp.require_reasoning);
    assert_eq!(open_resp.initial_reasoning_state.as_deref(), Some("open"));

    // 3. Continuation after `</think>` -> require_reasoning=false, initial_reasoning_state="closed".
    let closed_cont = json!({
        "model": "deepseek-v4.1",
        "messages": [
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "thought</think>done"}
        ],
        "continue_final_message": true,
        "chat_template_kwargs": {"thinking": true}
    });
    let closed_resp = renderer.render(closed_cont).unwrap();
    assert!(!closed_resp.require_reasoning);
    assert_eq!(
        closed_resp.initial_reasoning_state.as_deref(),
        Some("closed")
    );
}

#[test]
fn generic_hf_jinja_checkpoint_renders_text_and_images_and_legacy_stops() {
    let dir = temp_dir("jinja-vl");
    std::fs::write(
        dir.0.join("config.json"),
        json!({
            "model_type": "custom_vl",
            "image_token_id": 9,
            "vision_patch_size": 14,
            "vision_downsample_ratio": 3,
            "vision_max_n_token": 1024,
            "vision_min_pixels": 295936
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.0.join("tokenizer_config.json"),
        json!({
            "bos_token": "<s>",
            "chat_template": "{% for m in messages %}{{ m.role }}:{% if m.content is string %}{{ m.content }}{% else %}{% for p in m.content %}{% if p.type == 'image' or p.type == 'image_url' %}<|image_pad|>{% else %}{{ p.text }}{% endif %}{% endfor %}{% endif %}|{% endfor %}{% if add_generation_prompt %}assistant:{% endif %}"
        })
        .to_string(),
    )
    .unwrap();
    std::fs::write(
        dir.0.join("tokenizer.json"),
        json!({
            "version": "1.0",
            "added_tokens": [
                {"id": 0, "content": "<s>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 9, "content": "<|image_pad|>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true}
            ],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {
                "type": "WordLevel",
                "unk_token": "[UNK]",
                "vocab": {
                    "<s>": 0,
                    "[UNK]": 1,
                    "user:": 2,
                    "hi": 3,
                    "|": 4,
                    "assistant:": 5,
                    "<|image_pad|>": 9
                }
            }
        })
        .to_string(),
    )
    .unwrap();

    let renderer =
        ChatRenderer::load(&RendererConfig::for_model_path(dir.0.to_str().unwrap())).unwrap();
    let resp = renderer
        .render(json!({
            "model": "custom-vl",
            "messages": [{
                "role": "user",
                "content": [
                    {"type": "text", "text": " hi "},
                    {
                        "type": "image_metadata",
                        "image_metadata": {
                            "width": 560,
                            "height": 560,
                            "content_hash": "beef01",
                            "grid_h": 4,
                            "grid_w": 5
                        }
                    }
                ]
            }],
            "stop": "###"
        }))
        .unwrap();

    assert_eq!(resp.stop, vec!["###"]);
    assert_eq!(resp.mm_items.len(), 1);
    let item = &resp.mm_items[0];
    assert_eq!(item.content_hash, "beef01");
    assert_eq!(item.grid_h, 4);
    assert_eq!(item.grid_w, 5);
    assert_eq!(item.vit_h, 12);
    assert_eq!(item.vit_w, 15);
    assert_eq!(item.num_tokens, 4 * 6 + 2);
    assert_eq!(item.offset_end, item.offset_start + item.num_tokens - 1);
    assert!(
        resp.input_ids[item.offset_start..=item.offset_end]
            .iter()
            .all(|&id| id == 9)
    );

    // Built-in legacy chatml template merges template stop strings unless ignore_eos=true.
    let mut legacy_cfg = RendererConfig::for_model_path(dir.0.to_str().unwrap());
    legacy_cfg.chat_template = Some("chatml".into());
    let legacy = ChatRenderer::load(&legacy_cfg).unwrap();
    let with_stops = legacy
        .render(json!({
            "model": "chatml",
            "messages": [{"role": "user", "content": "hi"}],
            "stop": "<|im_end|>"
        }))
        .unwrap();
    assert_eq!(with_stops.stop, vec!["<|endoftext|>", "<|im_end|>"]);

    let ignored_eos = legacy
        .render(json!({
            "model": "chatml",
            "messages": [{"role": "user", "content": "hi"}],
            "ignore_eos": true,
            "stop": "CUSTOM"
        }))
        .unwrap();
    assert_eq!(ignored_eos.stop, vec!["CUSTOM"]);
}

#[tokio::test]
async fn http_endpoints_serve_health_render_and_validation_errors() {
    let dir = write_deepseek_v41_checkpoint("dsv41-http");
    let renderer = Arc::new(
        ChatRenderer::load(&RendererConfig::for_model_path(dir.0.to_str().unwrap())).unwrap(),
    );
    let app = build_router(renderer);

    // GET /health
    let health_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("GET")
                .uri("/health")
                .body(Body::empty())
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(health_resp.status(), StatusCode::OK);
    let health_bytes = axum::body::to_bytes(health_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let health_json: Value = serde_json::from_slice(&health_bytes).unwrap();
    assert_eq!(health_json, json!({"status": "ok"}));

    // POST /v1/chat/completions/render (valid multimodal request)
    let payload = json!({
        "model": "deepseek-v4.1",
        "messages": [{
            "role": "user",
            "content": [
                {"type": "text", "text": "look"},
                {
                    "type": "image_metadata",
                    "image_metadata": {
                        "width": 1280,
                        "height": 720,
                        "content_hash": "cafebabe"
                    }
                }
            ]
        }],
        "reasoning_effort": "high",
        "stop": "HALT",
        "stop_token_ids": [16]
    });
    let render_resp = app
        .clone()
        .oneshot(
            Request::builder()
                .method("POST")
                .uri("/v1/chat/completions/render")
                .header("content-type", "application/json")
                .body(Body::from(payload.to_string()))
                .unwrap(),
        )
        .await
        .unwrap();
    assert_eq!(render_resp.status(), StatusCode::OK);
    let render_bytes = axum::body::to_bytes(render_resp.into_body(), usize::MAX)
        .await
        .unwrap();
    let raw_json: Value = serde_json::from_slice(&render_bytes).unwrap();

    // Verify exact top-level response contract keys.
    let obj = raw_json.as_object().unwrap();
    for key in [
        "input_ids",
        "mm_items",
        "stop",
        "stop_token_ids",
        "require_reasoning",
        "initial_reasoning_state",
    ] {
        assert!(obj.contains_key(key), "missing key `{key}` in {raw_json}");
    }
    let parsed: RenderResponse = serde_json::from_value(raw_json).unwrap();
    assert!(parsed.require_reasoning);
    assert_eq!(parsed.initial_reasoning_state, None);
    assert_eq!(parsed.stop, vec!["HALT"]);
    assert_eq!(parsed.stop_token_ids, vec![16]);
    assert_eq!(parsed.mm_items.len(), 1);
    assert_eq!(parsed.mm_items[0].content_hash, "cafebabe");
    assert_eq!(parsed.mm_items[0].num_tokens, 578);
    assert_eq!(
        parsed.mm_items[0].offset_end,
        parsed.mm_items[0].offset_start + 577
    );

    // Invalid requests return 400 Bad Request with JSON error body.
    for (label, body) in [
        ("malformed_json", "{not-json".to_owned()),
        ("missing_messages", json!({"model": "m"}).to_string()),
        (
            "raw_image_url",
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/a.png"}}]}]
            })
            .to_string(),
        ),
        (
            "zero_width",
            json!({
                "model": "m",
                "messages": [{"role": "user", "content": [{"type": "image_metadata", "image_metadata": {"width": 0, "height": 512, "content_hash": "abc"}}]}]
            })
            .to_string(),
        ),
    ] {
        let resp = app
            .clone()
            .oneshot(
                Request::builder()
                    .method("POST")
                    .uri("/v1/chat/completions/render")
                    .header("content-type", "application/json")
                    .body(Body::from(body))
                    .unwrap(),
            )
            .await
            .unwrap();
        assert_eq!(resp.status(), StatusCode::BAD_REQUEST, "{label}");
        let bytes = axum::body::to_bytes(resp.into_body(), usize::MAX)
            .await
            .unwrap();
        let err: Value = serde_json::from_slice(&bytes).unwrap();
        assert_eq!(err["error"]["type"], "invalid_request_error", "{label}");
    }
}
