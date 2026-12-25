// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request validation, optional tokenization, and outgoing body preparation for
//! chat completions, completions, the native `/generate` endpoint, embeddings,
//! classify and rerank.

use super::pd_metadata::{Layout, PrefillMetadata};
use crate::config::{ConflictPolicy, ModelConfig, ParamSpec, SamplingField, SamplingOverrides};
use crate::discovery::ModelId;
pub(super) use crate::proxy::grpc::BootstrapFields;
use crate::proxy::grpc::{sampling_value, RoutingView};
use crate::server::error::ApiError;
use crate::server::metrics::{InputIdsForwarding, MediaCounts, MetricsRegistry};
use crate::server::mm_prefetch::image_meta::{
    compute_request_image_tokens, RequestImageTokenEstimate,
};
use crate::server::mm_prefetch::{
    may_carry_http_image, shared_media_url_policy, shared_mm_process_config, PrefetchedMedia,
};
use crate::state::kv_events::CacheNamespace;
use crate::tokenizer::chat_formatter::ChatTemplateKwargs;
use crate::tokenizer::prompt::{
    has_caller_input_ids, request_tokens_for, request_tokens_for_worker, RequestTokens, TokenSource,
};
use crate::tokenizer::{ForwardingScope, TokenizerRegistry};
use crate::workers::{MediaUrlPolicy, Worker};
use axum::http::HeaderMap;
use bytes::Bytes;
use serde::de::IgnoredAny;
use serde::Deserialize;
use serde_json::value::RawValue;
use serde_json::{json, Number, Value};
use sglang_processor::openai::{
    has_reasoning_alias, lower_chat, lower_completion, GenerateRequest, OpenAiHeaders,
    OpenAiSettings, Responder, ROUTING_KEY_HEADER,
};
use sglang_processor::VisionProfile;
use std::collections::HashMap;
use std::sync::Arc;

/// Startup-owned rendering and tokenization resources. Engine settings and routing
/// requirements are request snapshots, passed to methods rather than retained here.
pub struct Preprocessor {
    tokenizers: Arc<TokenizerRegistry>,
    sampling_overrides: SamplingOverrides,
    default_chat_template_kwargs: ChatTemplateKwargs,
    disable_input_ids_forwarding: bool,
    metrics: Arc<MetricsRegistry>,
}

impl Preprocessor {
    pub fn new(
        model: &ModelConfig,
        tokenizers: Arc<TokenizerRegistry>,
        metrics: Arc<MetricsRegistry>,
    ) -> Self {
        Self {
            tokenizers,
            sampling_overrides: model.sampling_overrides.clone(),
            default_chat_template_kwargs: model.default_chat_template_kwargs.clone(),
            disable_input_ids_forwarding: model.disable_input_ids_forwarding,
            metrics,
        }
    }

    /// Shared registry used by inference, tokenize/detokenize, and token counting.
    pub fn tokenizers(&self) -> &Arc<TokenizerRegistry> {
        &self.tokenizers
    }

    fn forwarding_scope(&self, model: &ModelId) -> ForwardingScope {
        if self.disable_input_ids_forwarding {
            return ForwardingScope::Never;
        }
        self.tokenizers.forwarding_scope(&model.0)
    }

    /// The `/generate` body and response builder SGLang's OpenAI layer would use,
    /// or why the request goes to the engine's own route.
    fn lower_openai(
        &self,
        settings: Option<&OpenAiSettings>,
        path: &str,
        model: &ModelId,
        headers: &HeaderMap,
        body: &[u8],
    ) -> Result<(GenerateRequest, Responder), &'static str> {
        let settings = settings.ok_or("engine_settings_unknown")?;
        let messages_stream = header_str(headers, super::MESSAGES_STREAM_HEADER) == Some("1");
        let headers = OpenAiHeaders {
            // The router owns DP ranks; a client's header is never forwarded.
            routing_key: header_str(headers, ROUTING_KEY_HEADER),
            custom_labels: settings
                .tokenizer_metrics_custom_labels_header
                .as_deref()
                .and_then(|name| header_str(headers, name)),
            sglext_ids: ["x-sglext-return-input-ids", "x-sglext-return-output-ids"]
                .iter()
                .any(|name| header_str(headers, name) == Some("1")),
        };
        let tokenizer = self.tokenizers.openai();
        if path == COMPLETIONS_PATH {
            return lower_completion(body, &headers, settings, tokenizer)
                .map(|(body, responder)| (body, Responder::Completion(Box::new(responder))))
                .map_err(|unsupported| unsupported.0);
        }
        // Only renderers verified against SGLang render every chat.
        if self.forwarding_scope(model) != ForwardingScope::AllText {
            return Err("chat_rendering_unverified");
        }
        let engine_kwargs = settings
            .default_chat_template_kwargs
            .clone()
            .unwrap_or_default();
        if engine_kwargs.into_iter().collect::<HashMap<_, _>>() != self.default_chat_template_kwargs
        {
            return Err("default_chat_template_kwargs_differ");
        }
        let render = |request: &Value| {
            self.tokenizers.encode_chat_for_worker(
                &model.0,
                request,
                false,
                settings.supports_mistral_common_thinking,
            )
        };
        let chat_model = self.tokenizers.chat_model();
        lower_chat(body, &headers, settings, chat_model, render, tokenizer)
            .map(|(body, mut responder)| {
                if messages_stream && chat_model.chat_encoding_spec.as_deref() == Some("kimi_k3") {
                    responder.use_kimi_messages_stream();
                }
                (body, Responder::Chat(Box::new(responder)))
            })
            .map_err(|unsupported| unsupported.0)
    }

    /// `text` as the engine's `input_ids`, of the same shape; `None` when the caller sent ids.
    fn tokenize_text(&self, model: &ModelId, value: &Value) -> Option<Value> {
        if has_caller_input_ids(value) || !self.tokenizers.can_encode_prompt(&model.0) {
            return None;
        }
        let encode = |text: &Value| self.tokenizers.encode_prompt(&model.0, text.as_str()?);
        match &value["text"] {
            // An empty batch stays text; as `input_ids: []` it would read as one empty prompt.
            // One handoff for the whole batch: each `encode_prompt` inside runs inline.
            Value::Array(texts) if !texts.is_empty() => crate::off_worker::run(|| {
                texts
                    .iter()
                    .map(encode)
                    .collect::<Option<Vec<_>>>()
                    .map(Value::from)
            }),
            text => encode(text).map(Value::from),
        }
    }

    /// Apply `--override-sampling-params` to each prompt's `sampling_params`, as chat
    /// does to its top-level fields; `true` when a default was added.
    fn apply_sampling_overrides(&self, value: &mut Value) -> Result<bool, ApiError> {
        let overrides = &self.sampling_overrides;
        if overrides.params.is_empty() {
            return Ok(false);
        }
        let params = &mut value["sampling_params"];
        if params.is_null() {
            *params = json!({});
        }
        let items: Vec<&mut Value> = match params {
            Value::Array(items) => items.iter_mut().collect(),
            params => vec![params],
        };
        let mut added = false;
        for params in items {
            let fields = RoutingFields::deserialize(&*params).map_err(|_| invalid_request())?;
            for (field, default) in resolve_sampling_defaults(overrides, &fields, &self.metrics)? {
                params[field.wire_name()] = default.into();
                added = true;
            }
        }
        Ok(added)
    }

    /// Whether `text` may reach the engine as `input_ids`: not when its processor expands
    /// multimodal placeholders from the text, nor under `--disable-input-ids-forwarding`.
    fn forwards_text_ids(&self, value: &Value) -> bool {
        let engine_inputs = ["input_embeds", "image_data", "video_data", "audio_data"];
        !self.disable_input_ids_forwarding && engine_inputs.iter().all(|key| value[key].is_null())
    }

    /// Text `input` as the engine's tokens, one row per prompt; `None` for other
    /// input and for text the engine rejects: mixed lists and blank prompts.
    fn tokenize_input_text(&self, model: &ModelId, input: &Value) -> Option<Vec<Vec<u32>>> {
        let texts = match input {
            Value::String(text) => vec![text.as_str()],
            Value::Array(items) if items.first()?.is_string() => {
                items.iter().map(Value::as_str).collect::<Option<_>>()?
            }
            _ => return None,
        };
        // Python's `str.strip()` also strips U+001C..U+001F.
        let blank = |text: &&str| {
            text.trim_matches(|c: char| c.is_whitespace() || ('\u{1c}'..='\u{1f}').contains(&c))
                .is_empty()
        };
        if texts.iter().any(blank) || !self.tokenizers.can_encode_prompt(&model.0) {
            return None;
        }
        // One handoff for the whole batch: each `encode_prompt` inside runs inline.
        crate::off_worker::run(|| {
            texts
                .into_iter()
                .map(|text| self.tokenizers.encode_prompt(&model.0, text))
                .collect()
        })
    }
}

/// SGLang upstream's coarse bytes-per-token estimate; only relative load ordering matters.
const BYTES_PER_TOKEN_ESTIMATE: usize = 4;

pub(super) const CHAT_PATH: &str = "/v1/chat/completions";
pub(super) const COMPLETIONS_PATH: &str = "/v1/completions";
pub(super) const GENERATE_PATH: &str = "/generate";
pub(super) const EMBEDDINGS_PATH: &str = "/v1/embeddings";
pub(super) const CLASSIFY_PATH: &str = "/v1/classify";
pub(super) const RERANK_PATH: &str = "/v1/rerank";

/// The engine's KV namespace for a request on `path`, from the fields SGLang
/// reads there: `model: "base:adapter"` (OpenAI routes) wins over `lora_path`,
/// and only generation honors `cache_salt`.
pub(super) fn cache_namespace(path: &str, body: &Value) -> CacheNamespace {
    let openai = matches!(path, CHAT_PATH | COMPLETIONS_PATH | EMBEDDINGS_PATH);
    let generates = matches!(path, CHAT_PATH | COMPLETIONS_PATH | GENERATE_PATH);
    let model_adapter = body["model"]
        .as_str()
        .filter(|_| openai)
        .and_then(|model| model.split_once(':'))
        .map(|(_, adapter)| adapter.trim())
        .filter(|adapter| !adapter.is_empty())
        .map(str::to_owned);
    let lora_name = match model_adapter {
        Some(adapter) => Ok(Some(adapter)),
        None if openai || generates => namespace_field(&body["lora_path"]),
        None => Ok(None),
    };
    let cache_salt = match generates {
        true => namespace_field(&body["cache_salt"]),
        false => Ok(None),
    };
    match (lora_name, cache_salt) {
        (Ok(lora_name), Ok(cache_salt)) => CacheNamespace {
            cache_salt,
            lora_name,
            ambiguous: false,
        },
        _ => CacheNamespace {
            ambiguous: true,
            ..CacheNamespace::default()
        },
    }
}

/// A namespace field's value; `Err` when a per-prompt list names several.
/// A uniform list counts as its one value, as SGLang normalizes it.
fn namespace_field(value: &Value) -> Result<Option<String>, ()> {
    let value = match value {
        Value::Array(items) if items.windows(2).any(|pair| pair[0] != pair[1]) => return Err(()),
        Value::Array(items) => items.first().unwrap_or(&Value::Null),
        value => value,
    };
    Ok(value.as_str().filter(|s| !s.is_empty()).map(str::to_owned))
}

/// Validated routing inputs and the original body, ready for worker selection.
///
/// Each `/generate` prompt and `n` sample is its own engine request: input and output
/// counts sum over them, while the sequence counts bound the longest.
pub(super) struct PreparedRequest {
    /// Engine endpoint the request is forwarded to.
    pub(super) path: &'static str,
    pub(super) model: ModelId,
    pub(super) streaming: bool,
    /// Output budget, for decode KV; unknown if any prompt leaves it unset.
    pub(super) output_tokens: Option<u64>,
    pub(super) body: Bytes,
    pub(super) tokens: Option<RequestTokens>,
    /// The engine KV namespace `tokens` are cached under.
    pub(super) cache_namespace: CacheNamespace,
    /// Token count for routing/load accounting; estimated from body size when unavailable.
    pub(super) input_token_count: usize,
    /// Raw JSON byte length occupied by `image_url` string literals in `body`
    /// (including JSON escapes such as `\/` or `\u002b`), subtracted before
    /// estimating text tokens from `body.len()` when untokenized.
    raw_image_url_bytes: usize,
    /// The longest prompt, for bucket and context checks.
    pub(super) sequence_token_count: usize,
    /// The longest prompt plus its own output budget.
    pub(super) expected_peak_sequence_tokens: Option<u64>,
    pub(super) caller_set_rid: bool,
    pub(super) fans_out: bool,
    /// Media items of chat `messages`, `/generate` or typed `Generate` media
    /// fields, or multimodal embeddings and rerank inputs, for the access log.
    pub(super) media: MediaCounts,
    /// Whether chat forwards `tokens` as `input_ids`; `None` for `/generate`,
    /// embeddings, classify and rerank, which prepare their own body.
    input_ids_forwarding: Option<InputIdsForwarding>,
    /// Set by the first outgoing body, so a retry does not book it again.
    forwarding_booked: bool,
    parsed_body: Option<Value>,
    engine_body: Option<EngineBody>,
    /// Per-model vision token computation profile resolved from `TokenizerRegistry`.
    vision_profile: Option<Arc<VisionProfile>>,
    sampling_defaults: Vec<(SamplingField, Number)>,
    /// Turns the engine's `/generate` response back into the OpenAI one.
    pub(super) responder: Option<Responder>,
    pub(super) prefill_metadata: PrefillMetadata,
}

struct EngineBody {
    bytes: Bytes,
    policy: MediaUrlPolicy,
}

impl Preprocessor {
    /// OpenAI chat and completions go to the engine's `/generate` when SGLang's
    /// OpenAI layer is reproduced for them, else to its own route as sent.
    #[allow(clippy::too_many_arguments)]
    pub(super) fn openai(
        &self,
        openai_settings: Option<&OpenAiSettings>,
        mistral_common: bool,
        mm_process_config: Option<&Value>,
        path: &'static str,
        model: ModelId,
        mut fields: RoutingFields,
        headers: &HeaderMap,
        mut body: Bytes,
        needs_request_tokens: bool,
        strict_lowering: bool,
    ) -> Result<PreparedRequest, ApiError> {
        // MiniMax-M3.1's thinking contract, before anything renders or forwards the
        // body, so the engine and the router's render see the same request.
        if path == CHAT_PATH && self.tokenizers.is_minimax_m31(&model.0) {
            if let Ok(mut value) = serde_json::from_slice::<Value>(&body) {
                if enforce_minimax_m31_thinking(&mut value)? {
                    body = Bytes::from(serde_json::to_vec(&value).map_err(|_| invalid_request())?);
                    if fields.image_url_bytes > 0 {
                        if let Ok(rewritten) = parse_routing_fields(&body) {
                            fields.image_url_bytes = rewritten.image_url_bytes;
                        }
                    }
                }
            }
        }
        // The fleet's sampling contract applies to the client's body on both routes.
        let sampling_defaults =
            resolve_sampling_defaults(&self.sampling_overrides, &fields, &self.metrics)?;
        let defaults: Vec<_> = sampling_defaults
            .iter()
            .map(|(field, value)| (field.wire_name(), value.to_string()))
            .collect();
        let with_defaults = append_fields(&body, &defaults).unwrap_or_else(|| body.clone());
        let lowered = self
            .lower_openai(openai_settings, path, &model, headers, &with_defaults)
            .and_then(|(generate, responder)| {
                let generate =
                    serde_json::to_value(generate).map_err(|_| "generate_serialization")?;
                Ok((generate, responder))
            });
        self.metrics
            .record_openai_route(&model.0, lowered.as_ref().err().copied());
        if let (true, Err(reason)) = (strict_lowering, &lowered) {
            return Err(ApiError::OpenAiLowering(reason));
        }
        if let Ok((mut generate, responder)) = lowered {
            // Null fields are `GenerateReqInput`'s defaults; dropping them keeps the
            // router's own `routed_dp_rank` and bootstrap fields from duplicating keys.
            if let Value::Object(fields) = &mut generate {
                fields.retain(|_, value| !value.is_null());
            }
            if path == CHAT_PATH {
                self.metrics
                    .record_input_ids_forwarding(&model.0, InputIdsForwarding::Forwarded);
            }
            return Ok(PreparedRequest {
                responder: Some(responder),
                media: fields.media,
                ..self.generate_value(model, generate, None)?
            });
        }
        // Router-rendered `input_ids` go only into chat; completions are forwarded as sent.
        let forwarding_scope = (path == CHAT_PATH).then(|| self.forwarding_scope(&model));
        let can_forward_input_ids =
            forwarding_scope.is_some_and(|scope| scope != ForwardingScope::Never);
        let needs_tokens = should_tokenize_request(can_forward_input_ids, needs_request_tokens);
        let vision_profile = Arc::new(
            self.tokenizers
                .vision_profile(&model.0)
                .with_mm_process_config(mm_process_config),
        );
        // Parse the full body when rendering/routing needs text tokens, when the
        // caller supplied `input_ids` (so we read their exact length without
        // tokenizing or adding visual tokens), or when the request carries
        // images and the model supports exact visual token computation.
        let needs_body_parse = needs_tokens
            || fields.has_caller_input_ids
            || (path == CHAT_PATH
                && fields.media.images > 0
                && vision_profile.supports_exact_computation());
        let parsed_body = if needs_tokens {
            Some(serde_json::from_slice(&body).map_err(|_| invalid_request())?)
        } else if needs_body_parse {
            serde_json::from_slice(&body).ok()
        } else {
            None
        };
        let tokens = if needs_tokens {
            parsed_body.as_ref().and_then(|parsed_body| {
                request_tokens_for_worker(&self.tokenizers, &model, parsed_body, mistral_common)
            })
        } else {
            parsed_body.as_ref().and_then(|parsed_body| {
                has_caller_input_ids(parsed_body)
                    .then(|| Deserialize::deserialize(&parsed_body["input_ids"]).ok())
                    .flatten()
                    .map(|ids: Vec<u32>| {
                        let prompt_token_count = ids.len();
                        let caller_placeholder_runs =
                            crate::tokenizer::prompt::count_placeholder_runs(
                                &ids,
                                self.tokenizers.media_token_ids(),
                            );
                        RequestTokens {
                            ids,
                            prompt_token_count,
                            rendered_from_chat: false,
                            source: TokenSource::CallerInputIds,
                            caller_placeholder_runs,
                        }
                    })
            })
        };
        // Routing tokens can replace engine tokenization only for supported chat templates.
        let forwarding = forwarding_scope
            .map(|scope| input_ids_forwarding(scope, parsed_body.as_ref(), tokens.as_ref()));
        let input_tokens = input_token_count(tokens.as_ref(), &body);
        let output_tokens = fields.requested_max_output_tokens();
        let streaming = fields.stream.unwrap_or(false);
        let fans_out = requests_multiple_samples(&fields, &sampling_defaults)
            || (path == COMPLETIONS_PATH && fields.prompt_batch);
        // The engine keeps one sample's tensor and sums `usage` over all of them.
        let merges_routed_experts = fields.return_routed_experts
            && !fields.routed_experts_start_unusable
            && !streaming
            && !fans_out;
        Ok(PreparedRequest {
            path,
            model,
            streaming,
            output_tokens,
            input_token_count: input_tokens,
            raw_image_url_bytes: fields.image_url_bytes,
            sequence_token_count: input_tokens,
            expected_peak_sequence_tokens: output_tokens
                .map(|output| (input_tokens as u64).saturating_add(output)),
            body,
            tokens,
            cache_namespace: parsed_body
                .as_ref()
                .map(|body| cache_namespace(path, body))
                .unwrap_or_default(),
            caller_set_rid: fields.caller_set_rid,
            fans_out,
            media: fields.media,
            input_ids_forwarding: forwarding,
            forwarding_booked: false,
            engine_body: None,
            vision_profile: Some(vision_profile),
            parsed_body,
            sampling_defaults,
            responder: None,
            prefill_metadata: PrefillMetadata {
                routed_experts_start: merges_routed_experts
                    .then(|| fields.routed_experts_start_len.unwrap_or(0)),
                layout: if path == CHAT_PATH && fields.return_meta_info {
                    Layout::OPENAI_META_INFO
                } else {
                    Layout::OPENAI
                },
                ..PrefillMetadata::default()
            },
        })
    }

    /// The engine's `GenerateReqInput`. With a tokenizer loaded, `text` becomes
    /// `input_ids` here, so the engine skips tokenizing and routing sees its tokens.
    pub(super) fn generate(
        &self,
        model: ModelId,
        body: Bytes,
    ) -> Result<PreparedRequest, ApiError> {
        let value = Value::Object(serde_json::from_slice(&body).map_err(|_| invalid_request())?);
        let input_logprobs = value["return_logprob"] == true;
        let routed_experts_start = (value["return_routed_experts"] == true)
            .then(|| routed_experts_start_len(&value["routed_experts_start_len"]))
            .flatten();
        let mut request = self.generate_value(model, value, Some(body))?;
        if !request.streaming {
            request.prefill_metadata = PrefillMetadata {
                input_logprobs: input_logprobs && !request.fans_out,
                routed_experts_start,
                layout: Layout::NATIVE,
            };
        }
        Ok(request)
    }

    /// [`Self::generate`] over a parsed body: the client's `body` gets the
    /// fleet's sampling overrides, while a lowered OpenAI body (`None`) had them
    /// applied to the OpenAI request.
    fn generate_value(
        &self,
        model: ModelId,
        mut value: Value,
        body: Option<Bytes>,
    ) -> Result<PreparedRequest, ApiError> {
        let stream =
            Option::<bool>::deserialize(&value["stream"]).map_err(|_| invalid_request())?;
        let mut rewrite = match body {
            Some(_) => self.apply_sampling_overrides(&mut value)?,
            None => true,
        };
        let text_ids = self.tokenize_text(&model, &value);
        // Routing sees `text` as the engine's ids, whether or not they are forwarded.
        let routed = text_ids.as_ref().map(|ids| json!({ "input_ids": ids }));
        let routed = routed.as_ref().unwrap_or(&value);
        let tokens = request_tokens_for(&self.tokenizers, &model, routed);
        let batch = batch_prompt_tokens(routed);
        if let Some(input_ids) = text_ids.filter(|_| self.forwards_text_ids(&value)) {
            let fields = value.as_object_mut().expect("parsed as an object");
            fields.remove("text");
            fields.insert("input_ids".into(), input_ids);
            rewrite = true;
        }
        let body = match body {
            Some(body) if !rewrite => body,
            _ => serde_json::to_vec(&value)
                .map_err(|error| ApiError::Internal(error.into()))?
                .into(),
        };
        let samples = parallel_samples(&value);
        let fans_out = batch.is_some() || samples > 1;
        let lengths = batch.unwrap_or_else(|| {
            let embeds = input_embeds(&value).map(|rows| rows.len().max(1));
            vec![embeds.unwrap_or_else(|| input_token_count(tokens.as_ref(), &body))]
        });
        let outputs: Option<Vec<u64>> = match &value["sampling_params"] {
            Value::Array(params) if params.len() == lengths.len() => params
                .iter()
                .map(|params| params["max_new_tokens"].as_u64())
                .collect(),
            Value::Array(_) => None, // The engine rejects the mismatch.
            params => params["max_new_tokens"]
                .as_u64()
                .map(|output| vec![output; lengths.len()]),
        };
        let sequence_tokens = lengths.iter().copied().max().unwrap_or(1);
        Ok(PreparedRequest {
            path: GENERATE_PATH,
            model,
            streaming: stream.unwrap_or(false),
            output_tokens: outputs.as_ref().map(|outputs| {
                let output = outputs.iter().fold(0, |sum: u64, &o| sum.saturating_add(o));
                output.saturating_mul(samples)
            }),
            input_token_count: lengths
                .iter()
                .sum::<usize>()
                .max(1)
                .saturating_mul(samples as usize),
            raw_image_url_bytes: 0,
            sequence_token_count: sequence_tokens,
            expected_peak_sequence_tokens: outputs.map(|outputs| {
                let peaks = lengths.iter().zip(outputs);
                let peaks = peaks.map(|(&input, output)| (input as u64).saturating_add(output));
                peaks.max().unwrap_or(sequence_tokens as u64)
            }),
            body,
            tokens,
            cache_namespace: cache_namespace(GENERATE_PATH, &value),
            caller_set_rid: !value["rid"].is_null(),
            fans_out,
            media: generate_media(&value),
            input_ids_forwarding: None,
            forwarding_booked: false,
            engine_body: None,
            vision_profile: None,
            parsed_body: Some(value),
            sampling_defaults: Vec::new(),
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
        })
    }

    /// The engine's OpenAI `EmbeddingRequest` or its `ClassifyRequest`, whose text
    /// `input` is forwarded as token IDs, as `/generate` forwards `text`.
    pub(super) fn embeddings(
        &self,
        path: &'static str,
        model: ModelId,
        mut body: Bytes,
        mut value: Value,
    ) -> Result<PreparedRequest, ApiError> {
        let batch = is_embedding_batch(&value["input"]);
        let media = embedding_media(&value["input"]);
        let text_ids = self.tokenize_input_text(&model, &value["input"]);
        let forward = !self.disable_input_ids_forwarding;
        // `ClassifyRequest` takes the token IDs of one prompt, not of a batch.
        let takes_ids = !(batch && path == CLASSIFY_PATH);
        if let Some(ids) = text_ids.as_ref().filter(|_| forward && takes_ids) {
            value["input"] = if batch { json!(ids) } else { json!(ids[0]) };
            body = serde_json::to_vec(&value)
                .map_err(|error| ApiError::Internal(error.into()))?
                .into();
        }
        let prompts = text_ids.or_else(|| caller_token_rows(&value["input"]));
        // Context limits apply to each prompt even when the engine must tokenize text.
        let estimate = |item: &Value| estimate_prefill_tokens(text_len(item));
        let lengths: Vec<_> = match (&prompts, &value["input"]) {
            (Some(prompts), _) => prompts.iter().map(|ids| ids.len().max(1)).collect(),
            (None, Value::Array(items)) => items.iter().map(estimate).collect(),
            (None, input) => vec![estimate(input)],
        };
        let tokens = prompts
            .filter(|_| !batch)
            .and_then(|prompts| prompts.into_iter().next())
            .map(|ids| {
                let prompt_token_count = ids.len();
                RequestTokens {
                    ids,
                    prompt_token_count,
                    rendered_from_chat: false,
                    source: TokenSource::ExtractedTextFallback,
                    caller_placeholder_runs: Vec::new(),
                }
            });
        Ok(PreparedRequest {
            tokens,
            cache_namespace: cache_namespace(path, &value),
            caller_set_rid: !value["rid"].is_null(),
            fans_out: batch,
            media,
            ..PreparedRequest::no_output(path, model, body, &lengths)
        })
    }
}

impl PreparedRequest {
    /// SGLang's `V1RerankReqInput`, forwarded as sent: the engine renders and
    /// tokenizes each query-document pair as its own prompt.
    pub(super) fn rerank(model: ModelId, body: Bytes) -> Result<Self, ApiError> {
        let value = Value::Object(serde_json::from_slice(&body).map_err(|_| invalid_request())?);
        // Qwen rerankers include the instruction in every query-document prompt.
        let shared = text_len(&value["instruct"]) + text_len(&value["query"]);
        let lengths: Vec<_> = value["documents"]
            .as_array()
            .into_iter()
            .flatten()
            .map(|document| estimate_prefill_tokens(shared + text_len(document)))
            .collect();
        Ok(Self {
            // Each document is its own engine request, and the engine reads no `rid`.
            fans_out: true,
            media: rerank_media(&value),
            ..Self::no_output(RERANK_PATH, model, body, &lengths)
        })
    }
}

impl Preprocessor {
    /// A single native gRPC prompt; additions travel as typed fields.
    pub(super) fn typed(
        &self,
        model: ModelId,
        view: &RoutingView,
    ) -> Result<PreparedRequest, ApiError> {
        let tokens = match (view.input_ids, view.text) {
            (Some(ids), _) => Some(
                ids.iter()
                    .map(|&id| u32::try_from(id))
                    .collect::<Result<Vec<_>, _>>()
                    .map_err(|_| {
                        ApiError::BadRequest(
                            "input_ids must contain unsigned 32-bit token IDs".into(),
                        )
                    })?,
            ),
            (None, Some(text)) => self.tokenizers.encode_prompt(&model.0, text),
            _ => None,
        };
        let estimate = || estimate_prefill_tokens(view.text.map_or(0, str::len));
        let input = tokens.as_ref().map_or_else(estimate, Vec::len).max(1);
        let tokens = tokens.map(|ids| {
            let prompt_token_count = ids.len();
            RequestTokens {
                ids,
                prompt_token_count,
                rendered_from_chat: false,
                source: TokenSource::ExtractedTextFallback,
                caller_placeholder_runs: Vec::new(),
            }
        });
        let caller_set_rid = view.rid.is_some();
        let fields = RoutingFields::typed(view);
        let sampling_defaults =
            resolve_sampling_defaults(&self.sampling_overrides, &fields, &self.metrics)?;
        let fans_out = requests_multiple_samples(&fields, &sampling_defaults);
        let samples = sample_count(&fields, &sampling_defaults);
        let output = view
            .sampling_params
            .and_then(|params| params.max_new_tokens);
        let output = output.and_then(|output| u64::try_from(output).ok());
        Ok(PreparedRequest {
            path: GENERATE_PATH,
            model,
            streaming: view.stream,
            output_tokens: output.map(|output| output.saturating_mul(samples)),
            body: Bytes::new(),
            tokens,
            input_token_count: input.saturating_mul(samples as usize),
            raw_image_url_bytes: 0,
            sequence_token_count: input,
            expected_peak_sequence_tokens: output
                .map(|output| (input as u64).saturating_add(output)),
            caller_set_rid,
            fans_out,
            media: view.media,
            input_ids_forwarding: None,
            forwarding_booked: false,
            engine_body: None,
            vision_profile: None,
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
            parsed_body: None,
            cache_namespace: CacheNamespace::default(),
            sampling_defaults,
        })
    }
}

impl PreparedRequest {
    /// Defaults the sampling contract adds, for a typed request's fields.
    pub(super) fn sampling_defaults(&self) -> Vec<(SamplingField, f64)> {
        let defaults = self.sampling_defaults.iter();
        defaults
            .filter_map(|(field, value)| Some((*field, value.as_f64()?)))
            .collect()
    }

    /// A request of `lengths` prompts that generates nothing. No PD serves it,
    /// so it keeps no parsed body for bootstrap fields.
    /// A single-prompt, single-sample text generation whose whole output is the
    /// at most one token a PD prefill samples itself.
    pub(super) fn wants_at_most_one_token(&self) -> bool {
        matches!(self.path, CHAT_PATH | COMPLETIONS_PATH | GENERATE_PATH)
            && !self.fans_out
            && matches!(self.output_tokens, Some(0 | 1))
    }

    /// A one-prompt `/generate` with this output budget, for dispatch tests.
    #[cfg(test)]
    pub(super) fn test_generate(output_tokens: Option<u64>) -> Self {
        Self {
            output_tokens,
            ..Self::no_output(GENERATE_PATH, ModelId("m".into()), Bytes::new(), &[4])
        }
    }

    fn no_output(path: &'static str, model: ModelId, body: Bytes, lengths: &[usize]) -> Self {
        let sequence_tokens = lengths.iter().copied().max().unwrap_or(1);
        Self {
            path,
            model,
            streaming: false,
            output_tokens: Some(0),
            input_token_count: lengths.iter().sum::<usize>().max(1),
            raw_image_url_bytes: 0,
            sequence_token_count: sequence_tokens,
            expected_peak_sequence_tokens: Some(sequence_tokens as u64),
            body,
            tokens: None,
            cache_namespace: CacheNamespace::default(),
            caller_set_rid: false,
            fans_out: false,
            media: MediaCounts::default(),
            input_ids_forwarding: None,
            forwarding_booked: false,
            engine_body: None,
            vision_profile: None,
            parsed_body: None,
            sampling_defaults: Vec::new(),
            responder: None,
            prefill_metadata: PrefillMetadata::default(),
        }
    }

    /// Whether the engine endpoint honors a routed DP rank; embeddings, classify
    /// and rerank take none.
    pub(super) fn accepts_dp_rank(&self) -> bool {
        !matches!(self.path, EMBEDDINGS_PATH | CLASSIFY_PATH | RERANK_PATH)
    }

    pub(super) fn engine_rid(&self) -> Option<String> {
        // Caller IDs are unsafe for prefix aborts; fan-out regenerates IDs.
        // PD shares the minted ID; prefill and decode both arm abort-on-drop.
        if self.caller_set_rid || self.fans_out {
            return None;
        }
        Some(uuid::Uuid::new_v4().simple().to_string())
    }

    /// Token span actually hashed by prefix lookup (`prompt_token_count`),
    /// independent of visual token expansion or `n` sampling fan-out.
    pub(super) fn prefix_query_tokens(&self) -> Option<u64> {
        self.tokens
            .as_ref()
            .map(|tokens| tokens.prompt_token_count as u64)
    }

    /// Update routing and bucket token counts once from the visual-token
    /// computation produced by [`Self::prepare_media`].
    ///
    /// - When both the chat template and every image's visual tokens are
    ///   computed **exactly**, updates `input_token_count`,
    ///   `sequence_token_count`, and `expected_peak_sequence_tokens` with the
    ///   exact expanded total so standard Bucket Selection sees the true
    ///   request length.
    /// - When visual tokens are **heuristic**, updates `input_token_count` for
    ///   load accounting, while keeping `sequence_token_count` and
    ///   `expected_peak_sequence_tokens` on the Base64-stripped text length so
    ///   unconfirmed visual estimates never trigger hard bucket rejections.
    pub(super) fn apply_image_token_estimate(&mut self, est: RequestImageTokenEstimate) {
        if est.image_count == 0 {
            return;
        }
        let per_seq_output = self
            .expected_peak_sequence_tokens
            .map(|peak| peak.saturating_sub(self.sequence_token_count as u64));
        if let Some(tokens) = &self.tokens {
            if tokens.source == TokenSource::CallerInputIds {
                let Some((load_delta, exact_delta)) =
                    caller_input_ids_visual_deltas(&tokens.caller_placeholder_runs, &est)
                else {
                    return;
                };
                let load_total = tokens.prompt_token_count.saturating_add(load_delta).max(1);
                let bucket_tokens = tokens.prompt_token_count.saturating_add(exact_delta).max(1);
                self.input_token_count = load_total;
                self.sequence_token_count = bucket_tokens;
                self.expected_peak_sequence_tokens =
                    per_seq_output.map(|output| (bucket_tokens as u64).saturating_add(output));
                return;
            }
        }
        let (base_text_tokens, placeholders_to_subtract, text_is_exact) = match &self.tokens {
            Some(tokens) => match tokens.source {
                TokenSource::CallerInputIds => unreachable!(),
                TokenSource::RenderedChat { image_placeholders } => (
                    tokens.prompt_token_count,
                    image_placeholders.min(est.image_count),
                    image_placeholders == est.image_count,
                ),
                TokenSource::ExtractedTextFallback => (tokens.prompt_token_count, 0, false),
            },
            // Untokenized request: strip raw JSON `image_url` string bytes
            // (including JSON escapes like `\/` or `\u002b`) before estimating
            // text tokens from `body.len()`.
            None => {
                let text_bytes = self.body.len().saturating_sub(self.raw_image_url_bytes);
                let est_text = (text_bytes / BYTES_PER_TOKEN_ESTIMATE).max(1);
                (est_text, 0, false)
            }
        };
        let load_total = base_text_tokens
            .saturating_sub(placeholders_to_subtract)
            .saturating_add(est.estimated_tokens)
            .max(1);
        // Preserve confirmed exact visual tokens as a lower bound for bucket
        // selection even when text fell back to heuristic or another image is
        // heuristic.
        let bucket_tokens = if est.exact_image_count > 0 {
            let subtract = if text_is_exact {
                placeholders_to_subtract.min(est.exact_image_count)
            } else {
                0
            };
            base_text_tokens
                .saturating_sub(subtract)
                .saturating_add(est.exact_tokens)
                .max(1)
        } else {
            base_text_tokens.max(1)
        };
        self.input_token_count = load_total;
        self.sequence_token_count = bucket_tokens;
        self.expected_peak_sequence_tokens =
            per_seq_output.map(|output| (bucket_tokens as u64).saturating_add(output));
    }

    /// Prepare multimodal media for a chat request in a single pass:
    /// 1. Optionally prefetch HTTP(S) images when `mm_prefetch` is enabled and
    ///    all candidate workers share a `MediaUrlPolicy`.
    /// 2. Compute visual tokens once across all images (reusing prefetched
    ///    `ImageMetadata` for HTTP URLs and decoding inline Base64 headers
    ///    once) and update request token counts.
    /// 3. Rewrite HTTP URLs to prefetched `data:` URLs and serialize the
    ///    engine body when prefetch succeeded.
    pub(super) async fn prepare_media(
        &mut self,
        ctx: &crate::server::app_context::AppContext,
    ) -> Result<(), ApiError> {
        if self.path != CHAT_PATH || self.body.is_empty() || self.media.images == 0 {
            return Ok(());
        }
        let workers = ctx.registry.workers_for(&self.model);
        let mut prefetched: Option<(PrefetchedMedia, MediaUrlPolicy)> = None;
        if let Some(prefetcher) = ctx.mm_prefetch.as_deref() {
            if let Some(policy) = shared_media_url_policy(&workers) {
                let value = match self.parsed_body.take() {
                    Some(value) => Some(value),
                    None if !may_carry_http_image(&self.body) => None,
                    None => {
                        // `parse_routing_fields` already accepted this body (for
                        // example an out-of-range float literal such as `1e400`
                        // that serde_json rejects). Skip prefetch and let the
                        // engine apply its own media URL policy.
                        crate::off_worker::run(|| serde_json::from_slice::<Value>(&self.body)).ok()
                    }
                };
                if let Some(value) = value {
                    if let Some(media) = prefetcher.prefetch(&value, &self.model.0, &policy).await?
                    {
                        prefetched = Some((media, policy));
                    }
                    self.parsed_body = Some(value);
                }
            }
        }
        let profile = self.vision_profile.clone().unwrap_or_else(|| {
            Arc::new(
                ctx.preprocessor
                    .tokenizers
                    .vision_profile(&self.model.0)
                    .with_mm_process_config(shared_mm_process_config(&workers)),
            )
        });
        match prefetched {
            Some((media, policy)) => {
                let value = self.parsed_body.take().expect("parsed_body set above");
                let (bytes, value, image_est) = crate::off_worker::run(|| {
                    let mut value = value;
                    let image_est = compute_request_image_tokens(&value, Some(&media), &profile);
                    media.apply(&mut value);
                    serde_json::to_vec(&value).map(|bytes| (Bytes::from(bytes), value, image_est))
                })
                .map_err(|e| {
                    ApiError::Internal(
                        anyhow::Error::new(e).context("serialize the prefetched body"),
                    )
                })?;
                self.apply_image_token_estimate(image_est);
                self.engine_body = Some(EngineBody { bytes, policy });
                self.parsed_body = Some(value);
            }
            None => {
                let image_est = if let Some(value) = self.parsed_body.as_ref() {
                    crate::off_worker::run_for_body(self.body.len(), || {
                        compute_request_image_tokens(value, None, &profile)
                    })
                } else {
                    let mut estimated_tokens = 0usize;
                    let mut exact_image_count = 0usize;
                    let mut exact_tokens = 0usize;
                    let mut all_exact = true;
                    for _ in 0..self.media.images {
                        let computed = profile.compute_image_tokens(None, None);
                        let tokens = computed.estimated();
                        estimated_tokens = estimated_tokens.saturating_add(tokens);
                        if computed.is_exact() {
                            exact_image_count += 1;
                            exact_tokens = exact_tokens.saturating_add(tokens);
                        } else {
                            all_exact = false;
                        }
                    }
                    RequestImageTokenEstimate {
                        image_count: self.media.images as usize,
                        estimated_tokens,
                        exact_image_count,
                        exact_tokens,
                        all_exact,
                        per_image: Vec::new(),
                    }
                };
                self.apply_image_token_estimate(image_est);
            }
        }
        Ok(())
    }

    pub(super) fn keep_prefetch_for<'w>(&mut self, mut workers: impl Iterator<Item = &'w Worker>) {
        let Some(engine_body) = &self.engine_body else {
            return;
        };
        if workers.all(|worker| worker.media_url_policy() == Some(&engine_body.policy)) {
            return;
        }
        self.engine_body = None;
        self.parsed_body = None;
    }

    /// The engine body for one dispatch attempt; each attempt brings its own
    /// bootstrap fields and rid.
    pub(super) fn outgoing_body(
        &mut self,
        metrics: &MetricsRegistry,
        bootstrap: Option<&BootstrapFields>,
        engine_rid: Option<&str>,
    ) -> Result<Bytes, ApiError> {
        if self.body.is_empty() {
            return Ok(self.body.clone());
        }
        let input_ids = self
            .tokens
            .as_ref()
            .filter(|_| self.input_ids_forwarding == Some(InputIdsForwarding::Forwarded))
            .map(|tokens| tokens.ids.as_slice());
        // The first attempt consumes the cached parse; a retry re-parses `body`.
        let body = build_outgoing_body(
            self.engine_body
                .as_ref()
                .map_or(&self.body, |engine_body| &engine_body.bytes),
            self.parsed_body.take(),
            input_ids,
            bootstrap,
            &self.sampling_defaults,
            engine_rid,
        )?;
        // Book only after the outgoing body exists; a request rejected here
        // (an f64-overflow literal re-parsed for PD bootstrap) was never dispatched.
        if let (Some(forwarding), false) = (self.input_ids_forwarding, self.forwarding_booked) {
            self.forwarding_booked = true;
            metrics.record_input_ids_forwarding(&self.model.0, forwarding);
            if forwarding == InputIdsForwarding::TokenizeFailed {
                metrics.record_ingress_tokenize_error(&self.model.0);
            }
        }
        Ok(body)
    }
}

fn header_str<'a>(headers: &'a HeaderMap, name: &str) -> Option<&'a str> {
    headers.get(name).and_then(|value| value.to_str().ok())
}

/// `input_embeds`, which the engine reads only without `text` and `input_ids`.
fn input_embeds(value: &Value) -> Option<&Vec<Value>> {
    value["input_embeds"]
        .as_array()
        .filter(|_| value["text"].is_null() && value["input_ids"].is_null())
}

/// Per-prompt token counts of a batch: exact for nested `input_ids` or
/// `input_embeds`, estimated for a `text` list. `None` for a single prompt.
fn batch_prompt_tokens(value: &Value) -> Option<Vec<usize>> {
    if let Some(texts) = value["text"].as_array() {
        let estimate = |text: &Value| estimate_prefill_tokens(text.as_str().map_or(0, str::len));
        return Some(texts.iter().map(estimate).collect());
    }
    let rows = value["input_ids"]
        .as_array()
        .filter(|rows| rows.first().is_some_and(Value::is_array))
        .or_else(|| {
            input_embeds(value).filter(|rows| rows.first().is_some_and(|r| r[0].is_array()))
        })?;
    Some(
        rows.iter()
            .map(|row| row.as_array().map_or(0, Vec::len).max(1))
            .collect(),
    )
}

/// Samples per prompt, at least one; beam search returns its `n` from one request.
fn parallel_samples(value: &Value) -> u64 {
    let params = match &value["sampling_params"] {
        Value::Array(batch) => batch.first().unwrap_or(&Value::Null),
        params => params,
    };
    match params["beam_width"].as_u64() {
        Some(width) if width > 1 => 1,
        _ => params["n"].as_u64().unwrap_or(1).max(1),
    }
}

/// An embeddings body and the model it names; chat completions also require one.
pub(super) fn parse_embedding_request(body: &Bytes) -> Result<(ModelId, Value), ApiError> {
    let value = Value::Object(serde_json::from_slice(body).map_err(|_| invalid_request())?);
    let model = Option::<String>::deserialize(&value["model"])
        .map_err(|_| invalid_request())?
        .ok_or_else(|| ApiError::BadRequest("missing `model` field".into()))?;
    Ok((ModelId(model), value))
}

/// Whether the engine runs an embedding `input` as a batch: any list but one
/// of token IDs or a single multimodal item (`serving_embedding.py`).
fn is_embedding_batch(input: &Value) -> bool {
    match input.as_array().map(Vec::as_slice) {
        Some([first, ..]) if first.is_number() => false,
        Some([only]) if only.is_object() => false,
        Some(items) => !items.is_empty(),
        None => false,
    }
}

/// Prompt text bytes of a string, a multimodal item or a list of content parts;
/// image tokens are the engine's to count.
fn text_len(content: &Value) -> usize {
    match content {
        Value::Array(parts) => parts.iter().map(text_len).sum(),
        content => content
            .as_str()
            .or(content["text"].as_str())
            .map_or(0, str::len),
    }
}

/// Caller token IDs, one flat list or a row per prompt; `None` if malformed,
/// which the engine reports.
fn caller_token_rows(input: &Value) -> Option<Vec<Vec<u32>>> {
    match input.as_array()?.first()? {
        Value::Number(_) => Some(vec![Vec::deserialize(input).ok()?]),
        Value::Array(_) => Vec::deserialize(input).ok(),
        _ => None,
    }
}

/// Routing and sampling fields retained by the lightweight request parser.
#[derive(Debug, Default)]
pub(super) struct RoutingFields {
    stream: Option<bool>,
    pub(super) model: Option<String>,
    max_tokens: Option<u64>,
    max_completion_tokens: Option<u64>,
    sampling: [SamplingValue; SamplingField::ALL.len()],
    // Preserve both string and list IDs without retaining their contents.
    caller_set_rid: bool,
    /// Caller supplied a non-null `input_ids` field.
    has_caller_input_ids: bool,
    /// A completions `prompt` listing several prompts, as strings or id lists.
    prompt_batch: bool,
    /// Media content parts of chat `messages`, counted without retaining them.
    media: MediaCounts,
    /// Total byte length of `image_url` strings seen in chat `messages`, used
    /// to strip inline Base64 data from body-length estimates when the full
    /// request body is not parsed.
    image_url_bytes: usize,
    return_routed_experts: bool,
    routed_experts_start_len: Option<i64>,
    /// The engine may still coerce a value serde cannot read as an integer.
    routed_experts_start_unusable: bool,
    /// Chat only: the engine moves the tensor into `choices[].meta_info`.
    return_meta_info: bool,
}

impl RoutingFields {
    /// A typed request's stream flag and sampling contract fields.
    fn typed(view: &RoutingView) -> Self {
        let mut fields = Self {
            stream: Some(view.stream),
            ..Self::default()
        };
        if let Some(params) = view.sampling_params {
            for field in SamplingField::ALL {
                if let Some(value) = sampling_value(params, field) {
                    fields.sampling[field.index()] = SamplingValue::Number(value);
                }
            }
        }
        fields
    }
}

/// Null is absent; unrepresentable values are rejected only under a sampling contract.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
enum SamplingValue {
    #[default]
    Absent,
    Number(f64),
    Unusable,
}

/// Cap numeric-string parsing and its stack buffer at 64 bytes.
const MAX_SAMPLING_NUMERIC_LEN: usize = 64;

/// Match engine coercion: trim ordinary numbers, but preserve whitespace for underscored ones.
fn parse_engine_numeric_string(input: &str) -> Option<f64> {
    let trimmed = input.trim();
    if trimmed.len() > MAX_SAMPLING_NUMERIC_LEN {
        return None;
    }
    if let Ok(number) = trimmed.parse::<f64>() {
        return Some(number);
    }
    if input.len() > MAX_SAMPLING_NUMERIC_LEN
        || !input.contains('_')
        || input.starts_with('_')
        || input.ends_with('_')
        || input.contains("__")
    {
        return None;
    }
    // Bound numeric parsing and keep underscore removal on the stack.
    let mut normalized = [0u8; MAX_SAMPLING_NUMERIC_LEN];
    let mut length = 0;
    for &byte in input.as_bytes() {
        if byte != b'_' {
            normalized[length] = byte;
            length += 1;
        }
    }
    std::str::from_utf8(&normalized[..length])
        .ok()?
        .parse()
        .ok()
}

impl<'de> Deserialize<'de> for SamplingValue {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct ValueVisitor;
        impl<'de> serde::de::Visitor<'de> for ValueVisitor {
            type Value = SamplingValue;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a sampling parameter value")
            }

            fn visit_i64<E>(self, v: i64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v as f64))
            }

            fn visit_u64<E>(self, v: u64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v as f64))
            }

            fn visit_f64<E>(self, v: f64) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(v))
            }

            fn visit_str<E>(self, v: &str) -> Result<SamplingValue, E> {
                Ok(parse_engine_numeric_string(v)
                    .map_or(SamplingValue::Unusable, SamplingValue::Number))
            }

            fn visit_unit<E>(self) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Absent)
            }

            fn visit_bool<E>(self, v: bool) -> Result<SamplingValue, E> {
                Ok(SamplingValue::Number(if v { 1.0 } else { 0.0 }))
            }

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<SamplingValue, A::Error> {
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(SamplingValue::Unusable)
            }

            fn visit_map<M: serde::de::MapAccess<'de>>(
                self,
                mut map: M,
            ) -> Result<SamplingValue, M::Error> {
                while map.next_entry::<IgnoredAny, IgnoredAny>()?.is_some() {}
                Ok(SamplingValue::Unusable)
            }
        }
        d.deserialize_any(ValueVisitor)
    }
}

#[derive(Debug, Clone, Copy)]
enum RoutingKey {
    Stream,
    Model,
    MaxTokens,
    MaxCompletionTokens,
}

impl RoutingKey {
    const fn bit(self) -> u8 {
        match self {
            Self::Stream => 1 << 0,
            Self::Model => 1 << 1,
            Self::MaxTokens => 1 << 2,
            Self::MaxCompletionTokens => 1 << 3,
        }
    }

    const fn wire_name(self) -> &'static str {
        match self {
            Self::Stream => "stream",
            Self::Model => "model",
            Self::MaxTokens => "max_tokens",
            Self::MaxCompletionTokens => "max_completion_tokens",
        }
    }
}

enum RequestKey {
    Routing(RoutingKey),
    Sampling(SamplingField),
    Rid,
    InputIds,
    Prompt,
    Messages,
    ReturnRoutedExperts,
    RoutedExpertsStartLen,
    ReturnMetaInfo,
    Other,
}

impl<'de> Deserialize<'de> for RequestKey {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct KeyVisitor;
        impl serde::de::Visitor<'_> for KeyVisitor {
            type Value = RequestKey;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a request field name")
            }

            fn visit_str<E>(self, v: &str) -> Result<RequestKey, E> {
                Ok(match v {
                    "stream" => RequestKey::Routing(RoutingKey::Stream),
                    "model" => RequestKey::Routing(RoutingKey::Model),
                    "max_tokens" => RequestKey::Routing(RoutingKey::MaxTokens),
                    "max_completion_tokens" => RequestKey::Routing(RoutingKey::MaxCompletionTokens),
                    "rid" => RequestKey::Rid,
                    "input_ids" => RequestKey::InputIds,
                    "prompt" => RequestKey::Prompt,
                    "messages" => RequestKey::Messages,
                    "return_routed_experts" => RequestKey::ReturnRoutedExperts,
                    "routed_experts_start_len" => RequestKey::RoutedExpertsStartLen,
                    "return_meta_info" => RequestKey::ReturnMetaInfo,
                    other => match SamplingField::from_wire_name(other) {
                        Some(field) => RequestKey::Sampling(field),
                        None => RequestKey::Other,
                    },
                })
            }
        }
        d.deserialize_str(KeyVisitor)
    }
}

struct RoutingFieldsVisitor {
    read_sampling: bool,
}

impl<'de> serde::de::Visitor<'de> for RoutingFieldsVisitor {
    type Value = RoutingFields;

    fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
        f.write_str("a JSON object")
    }

    fn visit_map<M: serde::de::MapAccess<'de>>(
        self,
        mut map: M,
    ) -> Result<RoutingFields, M::Error> {
        let mut fields = RoutingFields::default();
        let mut seen_routing_keys = 0u8;
        while let Some(key) = map.next_key::<RequestKey>()? {
            match key {
                RequestKey::Routing(field) => {
                    if seen_routing_keys & field.bit() != 0 {
                        return Err(serde::de::Error::custom(format_args!(
                            "duplicate field `{}`",
                            field.wire_name()
                        )));
                    }
                    // Track keys separately so even a repeated null is rejected.
                    seen_routing_keys |= field.bit();
                    match field {
                        RoutingKey::Stream => fields.stream = map.next_value()?,
                        RoutingKey::Model => fields.model = map.next_value()?,
                        RoutingKey::MaxTokens => fields.max_tokens = map.next_value()?,
                        RoutingKey::MaxCompletionTokens => {
                            fields.max_completion_tokens = map.next_value()?
                        }
                    }
                }
                RequestKey::Sampling(field) => {
                    // Match the engine's last-value-wins behavior for sampling fields.
                    fields.sampling[field.index()] = if self.read_sampling {
                        map.next_value()?
                    } else {
                        map.next_value::<IgnoredAny>()?;
                        SamplingValue::Unusable
                    };
                }
                RequestKey::Rid => {
                    fields.caller_set_rid = map.next_value::<Option<IgnoredAny>>()?.is_some();
                }
                RequestKey::InputIds => {
                    fields.has_caller_input_ids = map.next_value::<Option<IgnoredAny>>()?.is_some();
                }
                RequestKey::Prompt => {
                    let prompt = map.next_value::<Value>()?;
                    fields.prompt_batch =
                        prompt.get(0).is_some_and(|p| p.is_string() || p.is_array());
                }
                RequestKey::Messages => {
                    let MessagesMedia(media, image_url_bytes) = map.next_value()?;
                    fields.media = media;
                    fields.image_url_bytes = image_url_bytes;
                }
                RequestKey::ReturnRoutedExperts => {
                    fields.return_routed_experts = map.next_value::<Value>()? == true;
                }
                RequestKey::RoutedExpertsStartLen => {
                    let start = routed_experts_start_len(&map.next_value()?);
                    fields.routed_experts_start_unusable = start.is_none();
                    fields.routed_experts_start_len = start;
                }
                RequestKey::ReturnMetaInfo => {
                    fields.return_meta_info = map.next_value::<Value>()? == true;
                }
                RequestKey::Other => {
                    // Validate unrelated JSON without retaining its contents.
                    map.next_value::<IgnoredAny>()?;
                }
            }
        }
        Ok(fields)
    }
}

impl<'de> Deserialize<'de> for RoutingFields {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        d.deserialize_map(RoutingFieldsVisitor {
            read_sampling: true,
        })
    }
}

/// Preserve valid JSON with sampling numbers outside f64 range (for example, 1e400).
fn parse_without_sampling_values(body: &[u8]) -> Result<RoutingFields, serde_json::Error> {
    let mut de = serde_json::Deserializer::from_slice(body);
    let fields = serde::Deserializer::deserialize_map(
        &mut de,
        RoutingFieldsVisitor {
            read_sampling: false,
        },
    )?;
    de.end()?;
    Ok(fields)
}

impl RoutingFields {
    fn requested_max_output_tokens(&self) -> Option<u64> {
        self.max_completion_tokens.or(self.max_tokens)
    }

    fn sampling_field(&self, field: SamplingField) -> SamplingValue {
        self.sampling[field.index()]
    }
}

/// Tokens support engine offload, cache-aware policies, and bucket size checks.
fn should_tokenize_request(can_forward_input_ids: bool, needs_request_tokens: bool) -> bool {
    can_forward_input_ids || needs_request_tokens
}

/// Null is 0, as on the engine. A value serde cannot read as an integer is
/// None: the engine may still coerce it, so decode's response goes back as is.
fn routed_experts_start_len(value: &Value) -> Option<i64> {
    match value {
        Value::Null => Some(0),
        value => value.as_i64(),
    }
}

// Use the effective n, including injected defaults; unreadable values opt out.
fn requests_multiple_samples(
    fields: &RoutingFields,
    sampling_defaults: &[(SamplingField, Number)],
) -> bool {
    match fields.sampling_field(SamplingField::N) {
        SamplingValue::Number(n) => n > 1.0,
        SamplingValue::Unusable => true,
        SamplingValue::Absent => sampling_defaults
            .iter()
            .find(|(field, _)| *field == SamplingField::N)
            .and_then(|(_, value)| value.as_f64())
            .is_some_and(|n| n > 1.0),
    }
}

/// Samples per prompt: the caller's `n`, else the contract's default; at least one.
fn sample_count(fields: &RoutingFields, sampling_defaults: &[(SamplingField, Number)]) -> u64 {
    let n = match fields.sampling_field(SamplingField::N) {
        SamplingValue::Number(n) => Some(n),
        SamplingValue::Unusable => None,
        SamplingValue::Absent => sampling_defaults
            .iter()
            .find(|(field, _)| *field == SamplingField::N)
            .and_then(|(_, value)| value.as_f64()),
    };
    n.filter(|n| *n >= 1.0).map_or(1, |n| n as u64)
}

/// Keep load accounting available even when tokenization is unavailable.
fn input_token_count(tokens: Option<&RequestTokens>, body: &Bytes) -> usize {
    tokens
        .map(|tokens| tokens.prompt_token_count.max(1))
        .unwrap_or_else(|| estimate_prefill_tokens(body.len()))
}

fn estimate_prefill_tokens(bytes: usize) -> usize {
    // Never 0: a zero-load entry is invisible to the cache-aware imbalance fast path.
    (bytes / BYTES_PER_TOKEN_ESTIMATE).max(1)
}

/// The engine stores bootstrap rooms as signed int64 values.
pub(super) fn generate_room_id() -> u64 {
    rand::random::<u64>() & (i64::MAX as u64)
}

/// A room with `room % dp_ranks == rank`, which is how decode finds the prefill rank.
pub(super) fn generate_room_id_for_rank(rank: u32, dp_ranks: u32) -> u64 {
    let dp_ranks = u64::from(dp_ranks);
    (generate_room_id() >> 1) / dp_ranks * dp_ranks + u64::from(rank)
}

/// Append JSON-encoded `fields` before the closing brace, so they win over
/// earlier values of the same keys.
pub(super) fn append_fields(body: &Bytes, fields: &[(&str, String)]) -> Option<Bytes> {
    let open = body.iter().position(|&b| b == b'{')?;
    let close = body.iter().rposition(|&b| b == b'}')?;
    if close <= open {
        return None;
    }
    let mut wrote_any = body[open + 1..close]
        .iter()
        .any(|b| !b.is_ascii_whitespace());
    let budget: usize = fields
        .iter()
        .map(|(key, value)| key.len() + value.len() + 4)
        .sum();
    let mut output = Vec::with_capacity(body.len() + budget);
    output.extend_from_slice(&body[..close]);
    for (key, value) in fields {
        if wrote_any {
            output.push(b',');
        }
        output.extend_from_slice(format!("\"{key}\":{value}").as_bytes());
        wrote_any = true;
    }
    output.extend_from_slice(&body[close..]);
    Some(Bytes::from(output))
}

/// Preserve original bytes where possible; reuse parsed JSON for token or bootstrap injection.
fn build_outgoing_body(
    body: &Bytes,
    parsed_body: Option<Value>,
    input_ids: Option<&[u32]>,
    bootstrap: Option<&BootstrapFields>,
    sampling_defaults: &[(SamplingField, Number)],
    rid: Option<&str>,
) -> Result<Bytes, ApiError> {
    let needs_parse = input_ids.is_some() || bootstrap.is_some();
    if !needs_parse && sampling_defaults.is_empty() && rid.is_none() {
        // Cloning Bytes shares the original allocation when no injection is needed.
        return Ok(body.clone());
    }
    if !needs_parse {
        let defaults = sampling_defaults
            .iter()
            .map(|(field, value)| (field.wire_name(), value.to_string()));
        let rid = rid.map(|rid| ("rid", Value::from(rid).to_string()));
        let fields: Vec<_> = defaults.chain(rid).collect();
        if let Some(spliced) = append_fields(body, &fields) {
            return Ok(spliced);
        }
    }
    crate::off_worker::run_for_body(body.len(), || {
        let parsed = match parsed_body {
            Some(cached_body) => cached_body,
            None => serde_json::from_slice(body).map_err(|_| invalid_request())?,
        };
        let mut body_fields = match parsed {
            Value::Object(map) => map,
            _ => {
                return Err(invalid_request());
            }
        };
        if let Some(rid) = rid {
            body_fields.insert("rid".into(), Value::String(rid.to_owned()));
        }
        for (field, default) in sampling_defaults {
            body_fields.insert(field.wire_name().into(), default.clone().into());
        }
        if let Some(token_ids) = input_ids {
            body_fields.insert("input_ids".into(), json!(token_ids));
        }
        if let Some(bootstrap) = bootstrap {
            body_fields.insert("bootstrap_host".into(), json!(bootstrap.host));
            // A missing port must be JSON null, not omitted; the engine's validator distinguishes them.
            body_fields.insert("bootstrap_port".into(), json!(bootstrap.port));
            body_fields.insert("bootstrap_room".into(), json!(bootstrap.room));
        }
        let bytes = serde_json::to_vec(&body_fields).map_err(|e| {
            ApiError::Internal(anyhow::Error::new(e).context("re-serialize injected request body"))
        })?;
        Ok(Bytes::from(bytes))
    })
}

/// Forward generated IDs only for request shapes verified against the engine.
/// The engine uses `input_ids` verbatim, bypassing its chat-template processing.
///
/// Preserve caller-provided IDs. Exclude requests that may render differently
/// with dynamo-render:
/// - Non-leading system turns or consecutive users, which strict templates rewrite.
/// - Historical `reasoning_content` or its `reasoning` alias, which may be
///   injected into message content.
/// - Tools and tool-call history, which the engine merges and normalizes
///   before rendering.
/// - Non-string or missing content, which the engine flattens or blanks.
/// - Template overrides, kwargs, reasoning controls, or task selection.
/// - Assistant continuations, whose final turn the engine handles separately.
///
/// Matching model files and engine defaults are still required. Worker template
/// overrides and default kwargs cannot be inferred from the request.
/// `--disable-input-ids-forwarding` gates forwarding separately for such fleets.
fn can_forward_chat_tokens(value: &Value) -> bool {
    if has_caller_input_ids(value)
        || request_has_tools(value)
        || request_has_non_text_content(value)
        || request_has_reasoning_content(value)
        || request_has_role_rewrites(value)
    {
        return false;
    }
    // Request controls whose rendering has not been verified against the engine.
    for key in [
        "chat_template",
        "chat_template_kwargs",
        "reasoning",
        "reasoning_effort",
        "task",
    ] {
        if value.get(key).is_some_and(|v| !v.is_null()) {
            return false;
        }
    }
    if value
        .get("continue_final_message")
        .and_then(|v| v.as_bool())
        == Some(true)
    {
        return false;
    }
    !last_message_is_assistant(value)
}

/// Whether router-rendered `input_ids` replace engine tokenization.
///
/// Only chats with forwarding enabled that pass the forwarding guard are
/// eligible; an eligible chat without chat-rendered tokens is a failed offload.
/// Multimodal chats are reported apart from other guard exclusions;
/// `AllText` models skip the guard except for reasoning the engine folds
/// into `reasoning_content`.
fn input_ids_forwarding(
    scope: ForwardingScope,
    request_value: Option<&Value>,
    request_tokens: Option<&RequestTokens>,
) -> InputIdsForwarding {
    if scope == ForwardingScope::Never {
        return InputIdsForwarding::Disabled;
    }
    if request_value.is_some_and(request_has_multimodal_content) {
        return InputIdsForwarding::IneligibleMultimodal;
    }
    let eligible = request_value.is_some_and(|v| {
        v.get("messages").is_some_and(|m| m.is_array())
            && match scope {
                ForwardingScope::AllText => {
                    !has_caller_input_ids(v) && !request_has_reasoning_alias_or_thinking_parts(v)
                }
                _ => can_forward_chat_tokens(v),
            }
    });
    if !eligible {
        InputIdsForwarding::Ineligible
    } else if request_tokens.is_some_and(|t| t.rendered_from_chat) {
        InputIdsForwarding::Forwarded
    } else {
        InputIdsForwarding::TokenizeFailed
    }
}

/// Whether the final chat message has `role: "assistant"` (a prefix /
/// continuation turn the engine's template path special-cases).
fn last_message_is_assistant(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .and_then(|msgs| msgs.last())
        .and_then(|m| m.get("role"))
        .and_then(|r| r.as_str())
        == Some("assistant")
}

/// Tool schemas and tool-call history require engine normalization before
/// rendering: the engine merges message-level `tools` into the template's tools
/// and parses `tool_calls` arguments; dynamo-render does neither the same way.
fn request_has_tools(value: &Value) -> bool {
    let nonempty = |v: &Value| match v {
        Value::Array(a) => !a.is_empty(),
        Value::Null => false,
        _ => true,
    };
    if ["tools", "functions"]
        .iter()
        .any(|key| value.get(key).is_some_and(nonempty))
    {
        return true;
    }
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                message["role"] == "tool"
                    || ["tools", "tool_calls", "function_call"]
                        .iter()
                        .any(|key| message.get(key).is_some_and(nonempty))
            })
        })
}

/// dynamo-render may inject historical reasoning into content the engine leaves unchanged.
fn request_has_reasoning_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|messages| messages.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                ["reasoning_content", "reasoning"]
                    .iter()
                    .any(|key| message.get(key).is_some_and(|v| !v.is_null()))
            })
        })
}

/// Prior-turn reasoning the engine folds into `reasoning_content` and no
/// renderer does: the assistant `reasoning` alias and thinking content parts.
fn request_has_reasoning_alias_or_thinking_parts(value: &Value) -> bool {
    let thinking_part =
        |part: &Value| matches!(part["type"].as_str(), Some("thinking" | "reasoning"));
    value
        .get("messages")
        .and_then(|messages| messages.as_array())
        .is_some_and(|messages| {
            messages.iter().any(|message| {
                has_reasoning_alias(message)
                    || message["content"]
                        .as_array()
                        .is_some_and(|parts| parts.iter().any(thinking_part))
            })
        })
}

/// Message orders dynamo-render may rewrite for strict templates.
fn request_has_role_rewrites(value: &Value) -> bool {
    let Some(messages) = value.get("messages").and_then(|v| v.as_array()) else {
        return false;
    };
    messages.iter().skip(1).any(|m| m["role"] == "system")
        || messages
            .windows(2)
            .any(|pair| pair[0]["role"] == "user" && pair[1]["role"] == "user")
}

/// Detect non-string or missing content, which requires engine tokenization:
/// the engine normalizes arrays and nulls differently from dynamo-render.
fn request_has_non_text_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|msgs| {
            msgs.iter()
                .any(|m| !matches!(m.get("content"), Some(Value::String(_))))
        })
}

/// Image, video, and audio content parts need the engine's multimodal
/// processor, so such chats can never carry `input_ids`. Other non-string
/// parts (`refusal`, `thinking`, untyped) are ordinary guard exclusions.
fn request_has_multimodal_content(value: &Value) -> bool {
    value
        .get("messages")
        .and_then(|m| m.as_array())
        .is_some_and(|msgs| {
            msgs.iter().any(|m| {
                m.get("content")
                    .and_then(|c| c.as_array())
                    .is_some_and(|parts| {
                        parts.iter().any(|p| {
                            matches!(
                                p.get("type").and_then(|t| t.as_str()),
                                Some("image_url" | "video_url" | "audio_url" | "input_audio")
                            )
                        })
                    })
            })
        })
}

/// Media items of `/generate`'s `image_data`, `video_data` and `audio_data`:
/// one item, a list of items, or a batch's list of per-request lists.
fn generate_media(value: &Value) -> MediaCounts {
    fn items(field: &Value) -> u32 {
        let count = match field {
            Value::Null => 0,
            Value::Array(items) => items
                .iter()
                .map(|item| match item {
                    Value::Null => 0,
                    Value::Array(nested) => nested.iter().filter(|i| !i.is_null()).count(),
                    _ => 1,
                })
                .sum(),
            _ => 1,
        };
        u32::try_from(count).unwrap_or(u32::MAX)
    }
    MediaCounts {
        images: items(&value["image_data"]),
        videos: items(&value["video_data"]),
        audios: items(&value["audio_data"]),
    }
}

/// `MultimodalEmbeddingInput` items' `image` and `video`; text inputs have none.
fn embedding_media(input: &Value) -> MediaCounts {
    let mut counts = MediaCounts::default();
    for item in input.as_array().into_iter().flatten() {
        if !item["image"].is_null() {
            counts.images = counts.images.saturating_add(1);
        }
        if !item["video"].is_null() {
            counts.videos = counts.videos.saturating_add(1);
        }
    }
    counts
}

/// Media content parts of a rerank `query` and its `documents`, counted once
/// each as the client sent them; string contents have none.
fn rerank_media(value: &Value) -> MediaCounts {
    let documents = value["documents"].as_array().into_iter().flatten();
    let mut counts = MediaCounts::default();
    for content in std::iter::once(&value["query"]).chain(documents) {
        for part in content.as_array().into_iter().flatten() {
            if let Some(part_type) = part["type"].as_str() {
                counts.add_part(part_type);
            }
        }
    }
    counts
}

/// Media content parts of chat `messages`, counted as they deserialize so the
/// router never holds them. Shapes the engine rejects count nothing rather than
/// failing the parse, so the engine's own error still reaches the client.
#[derive(Default)]
struct MessagesMedia(MediaCounts, usize);

/// A chat message's media parts.
#[derive(Default)]
struct MessageMedia(MediaCounts, usize);

/// A message `content` value's media parts; string content has none.
#[derive(Default)]
struct ContentMedia(MediaCounts, usize);

/// One content part, counted by its `type` plus its `image_url` byte length.
#[derive(Default)]
struct PartMedia(MediaCounts, usize);

/// Byte length of an `image_url` value (`"..."` or `{"url": "..."}`) without
/// retaining the string.
#[derive(Default)]
struct ImageUrlLen(usize);

/// JSON of another type than the visitor expects counts nothing.
macro_rules! lenient_json_scalars {
    () => {
        fn visit_bool<E: serde::de::Error>(self, _: bool) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_i64<E: serde::de::Error>(self, _: i64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_u64<E: serde::de::Error>(self, _: u64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_f64<E: serde::de::Error>(self, _: f64) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_str<E: serde::de::Error>(self, _: &str) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
        fn visit_unit<E: serde::de::Error>(self) -> Result<Self::Value, E> {
            Ok(Self::Value::default())
        }
    };
}

impl<'de> Deserialize<'de> for MessagesMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = MessagesMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("chat messages")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                let mut url_bytes = 0usize;
                while let Some(MessageMedia(message, bytes)) = seq.next_element()? {
                    counts.add(message);
                    url_bytes = url_bytes.saturating_add(bytes);
                }
                Ok(MessagesMedia(counts, url_bytes))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_map(IgnoredAny, map).map(|_| Self::Value::default())
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for MessageMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = MessageMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a chat message")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_seq(IgnoredAny, seq).map(|_| Self::Value::default())
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                let mut url_bytes = 0usize;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "content" {
                        let ContentMedia(c, b) = map.next_value()?;
                        counts = c;
                        url_bytes = b;
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(MessageMedia(counts, url_bytes))
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for ContentMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = ContentMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("message content")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                let mut url_bytes = 0usize;
                while let Some(PartMedia(part, bytes)) = seq.next_element()? {
                    counts.add(part);
                    url_bytes = url_bytes.saturating_add(bytes);
                }
                Ok(ContentMedia(counts, url_bytes))
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                map: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_map(IgnoredAny, map).map(|_| Self::Value::default())
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for PartMedia {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = PartMedia;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("a content part")
            }

            lenient_json_scalars!();

            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                seq: A,
            ) -> Result<Self::Value, A::Error> {
                serde::de::Visitor::visit_seq(IgnoredAny, seq).map(|_| Self::Value::default())
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut counts = MediaCounts::default();
                let mut url_bytes = 0usize;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "type" {
                        // Last `type` wins, as it does for the engine's parser.
                        counts = MediaCounts::default();
                        if let Some(part_type) = map.next_value::<Value>()?.as_str() {
                            counts.add_part(part_type);
                        }
                    } else if key == "image_url" {
                        url_bytes = map.next_value::<ImageUrlLen>()?.0;
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(PartMedia(
                    counts,
                    if counts.images > 0 { url_bytes } else { 0 },
                ))
            }
        }
        d.deserialize_any(V)
    }
}

impl<'de> Deserialize<'de> for ImageUrlLen {
    fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
        let raw = <&RawValue>::deserialize(d)?;
        let slice = raw.get();
        if slice.starts_with('"') {
            return Ok(ImageUrlLen(slice.len()));
        }
        if !slice.starts_with('{') {
            return Ok(ImageUrlLen(0));
        }
        struct UrlObjVisitor;
        impl<'de> serde::de::Visitor<'de> for UrlObjVisitor {
            type Value = usize;

            fn expecting(&self, f: &mut std::fmt::Formatter) -> std::fmt::Result {
                f.write_str("an image_url object")
            }

            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut len = 0usize;
                while let Some(key) = map.next_key::<String>()? {
                    if key == "url" {
                        let url_raw = map.next_value::<&RawValue>()?;
                        if url_raw.get().starts_with('"') {
                            len = url_raw.get().len();
                        }
                    } else {
                        map.next_value::<IgnoredAny>()?;
                    }
                }
                Ok(len)
            }
        }
        let mut de = serde_json::Deserializer::from_str(slice);
        let len = serde::Deserializer::deserialize_map(&mut de, UrlObjVisitor)
            .map_err(serde::de::Error::custom)?;
        Ok(ImageUrlLen(len))
    }
}

/// Validate supplied values and return exact defaults for missing or null parameters.
fn resolve_sampling_defaults(
    overrides: &SamplingOverrides,
    fields: &RoutingFields,
    metrics: &MetricsRegistry,
) -> Result<Vec<(SamplingField, Number)>, ApiError> {
    let mut defaults = Vec::with_capacity(overrides.params.len());
    // Count every violated parameter, but report only the first to the client.
    let mut first_violation: Option<ApiError> = None;
    for (&field, spec) in &overrides.params {
        let provided = fields.sampling_field(field);
        if provided == SamplingValue::Absent {
            if let ParamSpec::Exact(value) = spec {
                defaults.push((field, value.clone()));
            }
            continue;
        }
        if overrides.conflict == ConflictPolicy::Allow {
            continue;
        }
        if let Some(detail) = sampling_violation(spec, provided) {
            let param = field.wire_name();
            metrics.record_sampling_contract_rejection(param);
            first_violation.get_or_insert(ApiError::SamplingContract { param, detail });
        }
    }
    match first_violation {
        Some(err) => Err(err),
        None => Ok(defaults),
    }
}

fn sampling_violation(spec: &ParamSpec, provided: SamplingValue) -> Option<String> {
    match (spec, provided) {
        (ParamSpec::Exact(expected), SamplingValue::Unusable) => Some(format!(
            "expected {expected} (or omit the field), got a non-numeric value"
        )),
        (ParamSpec::Range { lo, hi }, SamplingValue::Unusable) => Some(format!(
            "must be a number between {lo} and {hi}, got a non-numeric value"
        )),
        (ParamSpec::Exact(expected), SamplingValue::Number(provided))
            if Some(provided) != expected.as_f64() =>
        {
            Some(format!(
                "got {provided}, expected {expected} (or omit the field)"
            ))
        }
        (&ParamSpec::Range { lo, hi }, SamplingValue::Number(provided))
            if !(lo..=hi).contains(&provided) =>
        {
            Some(format!("must be between {lo} and {hi}, got {provided}"))
        }
        _ => None,
    }
}

pub(super) fn parse_routing_fields(body: &Bytes) -> Result<RoutingFields, ApiError> {
    let err = match serde_json::from_slice::<RoutingFields>(body) {
        Ok(fields) => return Ok(fields),
        Err(e) => e,
    };
    // Retry without numeric conversion so sampling rules can handle values such as 1e400.
    if let Ok(fields) = parse_without_sampling_values(body) {
        return Ok(fields);
    }
    // Keep deserialization details out of the client-visible error.
    tracing::debug!(error = %err, "chat-completions routing-fields deserialize failed");
    Err(invalid_request())
}

fn invalid_request() -> ApiError {
    ApiError::BadRequest("invalid request: body must be a JSON object".into())
}

/// MiniMax-M3.1's thinking contract (its inspection manual and MiniMax's Provider
/// Verifier, `m3_a_reasoning_effort`), which the engine does not enforce:
///
/// - thinking is always adaptive, so `thinking: {"type": "disabled"}` and
///   `chat_template_kwargs.thinking_mode: "disabled"` are a 400;
/// - `reasoning_effort: "none"` is not accepted — a 400;
/// - `reasoning_effort: "minimal"` is accepted and mapped to `low`.
///
/// The effort is read wherever the engine reads it: `reasoning_effort`,
/// `reasoning.effort` / `reasoning.reasoning_effort` and
/// `chat_template_kwargs.reasoning_effort`. Returns whether the request was
/// rewritten, so the caller re-serializes the forwarded body.
pub(crate) fn enforce_minimax_m31_thinking(value: &mut Value) -> Result<bool, ApiError> {
    let Some(obj) = value.as_object_mut() else {
        return Ok(false);
    };
    let is = |v: Option<&Value>, want: &str| {
        v.and_then(Value::as_str)
            .is_some_and(|s| s.eq_ignore_ascii_case(want))
    };
    if is(obj.get("thinking").and_then(|t| t.get("type")), "disabled")
        || is(
            obj.get("chat_template_kwargs")
                .and_then(|c| c.get("thinking_mode")),
            "disabled",
        )
    {
        return Err(ApiError::BadRequest(
            "thinking cannot be disabled for MiniMax-M3.1: thinking is always adaptive \
             (set its depth with reasoning_effort: low, medium, high, xhigh or max)"
                .into(),
        ));
    }
    fn effort(slot: Option<&mut Value>) -> Result<bool, ApiError> {
        let Some(effort) = slot else {
            return Ok(false);
        };
        match effort.as_str() {
            Some(s) if s.eq_ignore_ascii_case("none") => Err(ApiError::BadRequest(
                "reasoning_effort \"none\" is not supported for MiniMax-M3.1: thinking is always \
                 adaptive; use one of low, medium, high, xhigh, max"
                    .into(),
            )),
            Some(s) if s.eq_ignore_ascii_case("minimal") => {
                *effort = Value::from("low");
                Ok(true)
            }
            _ => Ok(false),
        }
    }
    let mut changed = effort(obj.get_mut("reasoning_effort"))?;
    if let Some(reasoning) = obj.get_mut("reasoning").and_then(Value::as_object_mut) {
        changed |= effort(reasoning.get_mut("effort"))?;
        changed |= effort(reasoning.get_mut("reasoning_effort"))?;
    }
    if let Some(kwargs) = obj
        .get_mut("chat_template_kwargs")
        .and_then(Value::as_object_mut)
    {
        changed |= effort(kwargs.get_mut("reasoning_effort"))?;
    }
    Ok(changed)
}

/// Compute `(load_delta, exact_delta)` to add to a caller-supplied `input_ids`
/// prompt length given its contiguous placeholder `runs` and per-image visual
/// token estimate `est`.
///
/// Walks `runs` left-to-right against `est.per_image`:
/// - `run == 1`: 1 unexpanded image placeholder -> adds `tokens - 1`.
/// - `run + 2 >= tokens` (accounts for 0..=2 framing tokens such as M3
///   `<image_start>`/`<image_end>`): 1 already-expanded image -> adds `0`.
/// - `img_idx + run <= image_count`: `run` adjacent unexpanded placeholders ->
///   adds `sum(tokens) - run`.
fn caller_input_ids_visual_deltas(
    runs: &[usize],
    est: &RequestImageTokenEstimate,
) -> Option<(usize, usize)> {
    if est.image_count == 0 || runs.is_empty() {
        return None;
    }
    let total_placeholders: usize = runs.iter().sum();
    if total_placeholders == est.image_count {
        let load_delta = est.estimated_tokens.saturating_sub(est.image_count);
        let exact_delta = est.exact_tokens.saturating_sub(est.exact_image_count);
        return Some((load_delta, exact_delta));
    }
    // Bound total DP cells to prevent client-controlled memory/CPU DoS.
    const MAX_CALLER_ID_ALIGNMENT_CELLS: usize = 65_536;
    if est.per_image.len() != est.image_count
        || runs.len() > est.image_count
        || runs.len().saturating_mul(est.image_count.saturating_add(1))
            > MAX_CALLER_ID_ALIGNMENT_CELLS
    {
        return None;
    }

    // Iterative bottom-up DP (O(image_count) space, zero recursion) from the
    // last run back to run 0. `next_row[i]` holds `(load_delta, exact_delta)`
    // for matching `runs[run_idx + 1..]` against `per_image[i..]`.
    let n = est.image_count;
    let mut next_row: Vec<Option<(usize, usize)>> = vec![None; n + 1];
    next_row[n] = Some((0, 0));
    let mut curr_row: Vec<Option<(usize, usize)>> = vec![None; n + 1];

    for &run in runs.iter().rev() {
        curr_row.fill(None);
        for img_idx in 0..n {
            let (tokens, is_exact) = est.per_image[img_idx];
            curr_row[img_idx] = if run == 1 {
                next_row[img_idx + 1].map(|(rest_load, rest_exact)| {
                    let d = tokens.saturating_sub(1);
                    (
                        rest_load.saturating_add(d),
                        if is_exact {
                            rest_exact.saturating_add(d)
                        } else {
                            rest_exact
                        },
                    )
                })
            } else {
                let matches_expanded =
                    !is_exact || (run <= tokens && tokens.saturating_sub(run) <= 2);
                let as_expanded = if matches_expanded {
                    next_row[img_idx + 1]
                } else {
                    None
                };
                as_expanded.or_else(|| {
                    let end = img_idx.checked_add(run)?;
                    if end > n {
                        return None;
                    }
                    next_row[end].map(|(rest_load, rest_exact)| {
                        let mut load = rest_load;
                        let mut exact_sum = rest_exact;
                        for &(t, exact) in &est.per_image[img_idx..end] {
                            let d = t.saturating_sub(1);
                            load = load.saturating_add(d);
                            if exact {
                                exact_sum = exact_sum.saturating_add(d);
                            }
                        }
                        (load, exact_sum)
                    })
                })
            };
        }
        std::mem::swap(&mut next_row, &mut curr_row);
    }

    next_row[0]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn minimax_m31_thinking_contract() {
        let run = |mut v: Value| enforce_minimax_m31_thinking(&mut v).map(|changed| (changed, v));
        for bad in [
            json!({"thinking": {"type": "disabled"}}),
            json!({"thinking": {"type": "Disabled"}, "reasoning_effort": "high"}),
            json!({"chat_template_kwargs": {"thinking_mode": "disabled"}}),
            json!({"reasoning_effort": "none"}),
            json!({"reasoning": {"effort": "none"}}),
            json!({"chat_template_kwargs": {"reasoning_effort": "NONE"}}),
        ] {
            assert!(
                matches!(run(bad.clone()), Err(ApiError::BadRequest(_))),
                "{bad} must be a 400"
            );
        }
        // minimal -> low, wherever the effort is given.
        let (changed, v) = run(json!({"reasoning_effort": "minimal", "messages": []})).unwrap();
        assert!(changed);
        assert_eq!(v["reasoning_effort"], "low");
        let (changed, v) = run(json!({
            "reasoning": {"effort": "minimal"},
            "chat_template_kwargs": {"reasoning_effort": "minimal"},
        }))
        .unwrap();
        assert!(changed);
        assert_eq!(v["reasoning"]["effort"], "low");
        assert_eq!(v["chat_template_kwargs"]["reasoning_effort"], "low");
        // Accepted as-is.
        for ok in [
            json!({}),
            json!({"reasoning_effort": "high", "thinking": {"type": "adaptive"}}),
            json!({"chat_template_kwargs": {"thinking_mode": "adaptive"}}),
            json!({"reasoning_effort": "max"}),
        ] {
            assert_eq!(run(ok.clone()).unwrap(), (false, ok));
        }
    }
    use crate::tokenizer::TokenizerRegistry;
    use std::sync::Arc;

    #[test]
    fn requested_token_metadata_requires_tokenization() {
        assert!(should_tokenize_request(false, true));
        assert!(!should_tokenize_request(false, false));
    }

    #[test]
    fn rank_aligned_room_ids_map_back_to_their_rank() {
        for _ in 0..1_000 {
            let room = generate_room_id_for_rank(6, 7);
            assert!(room <= i64::MAX as u64 && room % 7 == 6);
        }
    }

    /// The stub context with the tiny tokenizer, whose post-processor prepends BOS (id 256).
    fn tokenizer_ctx() -> Preprocessor {
        let tokenizer = std::fs::read_to_string("tests/fixtures/tiny_tokenizer.json").unwrap();
        let mut tokenizer: Value = serde_json::from_str(&tokenizer).unwrap();
        tokenizer["post_processor"] = json!({"type": "TemplateProcessing",
            "pair": [{"Sequence": {"id": "A", "type_id": 0}}, {"Sequence": {"id": "B", "type_id": 1}}],
            "single": [
            {"SpecialToken": {"id": "<|endoftext|>", "type_id": 0}},
            {"Sequence": {"id": "A", "type_id": 0}}],
            "special_tokens": {"<|endoftext|>": {"id": "<|endoftext|>", "ids": [256], "tokens": ["<|endoftext|>"]}}});
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("tokenizer.json");
        std::fs::write(&path, tokenizer.to_string()).unwrap();
        std::fs::write(dir.path().join("tokenizer_config.json"), "{}").unwrap();
        let mut ctx = crate::server::app_context::AppContext::stub();
        ctx.config.model.tokenizer_path = Some(path.to_str().unwrap().into());
        Preprocessor::new(
            &ctx.config.model,
            Arc::new(TokenizerRegistry::load_from_config(&ctx.config).unwrap()),
            ctx.metrics,
        )
    }

    /// A `/generate` request prepared with the tiny test tokenizer loaded.
    fn prepare_generate(body: Value) -> PreparedRequest {
        let body = Bytes::from(body.to_string());
        tokenizer_ctx()
            .generate(ModelId("stub-model".into()), body)
            .unwrap()
    }

    fn prepare_embeddings(preprocessor: &Preprocessor, input: Value) -> (PreparedRequest, Value) {
        let body = Bytes::from(json!({"model": "stub-model", "input": input}).to_string());
        let (model, value) = parse_embedding_request(&body).unwrap();
        let r = preprocessor
            .embeddings(EMBEDDINGS_PATH, model, body, value)
            .unwrap();
        let input = serde_json::from_slice::<Value>(&r.body).unwrap()["input"].take();
        (r, input)
    }

    /// Only a whole output of at most one token may skip decode: a second
    /// token, a second sample or prompt, an unknown budget, or a route that
    /// generates nothing must keep the PD path.
    #[test]
    fn at_most_one_token_needs_one_prompt_one_sample_and_a_known_budget() {
        let generate = |params: Value, text: Value| {
            prepare_generate(json!({"text": text, "sampling_params": params}))
                .wants_at_most_one_token()
        };
        assert!(generate(json!({"max_new_tokens": 1}), json!("hi")));
        assert!(generate(json!({"max_new_tokens": 0}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 2}), json!("hi")));
        assert!(!generate(json!({}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 1, "n": 2}), json!("hi")));
        assert!(!generate(json!({"max_new_tokens": 1}), json!(["a", "b"])));

        let (embeddings, _) = prepare_embeddings(&tokenizer_ctx(), json!("hi"));
        assert_eq!(embeddings.output_tokens, Some(0));
        assert!(!embeddings.wants_at_most_one_token());
    }

    #[test]
    fn typed_generate_counts_the_contract_default_n() {
        let mut ctx = crate::server::app_context::AppContext::stub().preprocessor;
        ctx.sampling_overrides = overrides_of(ConflictPolicy::Allow, r#"{"n": 4}"#);
        let view = RoutingView {
            input_ids: Some(&[1, 2, 3]),
            text: None,
            sampling_params: Some(&sglang_api_types::api::v1::SamplingParams {
                max_new_tokens: Some(10),
                ..Default::default()
            }),
            stream: false,
            rid: None,
            media: MediaCounts::default(),
        };
        let model = ModelId("stub-model".into());
        let r = ctx.typed(model, &view).unwrap();
        assert_eq!((r.input_token_count, r.output_tokens), (12, Some(40)));
        assert!(r.fans_out);
    }

    #[test]
    fn embeddings_and_rerank_count_media_inputs() {
        let ctx = crate::server::app_context::AppContext::stub().preprocessor;
        let input = json!([{"text":"a","image":"x"},{"image":"y","video":"v"},{"text":"b"}]);
        let (r, _) = prepare_embeddings(&ctx, input);
        let want = MediaCounts {
            images: 2,
            videos: 1,
            audios: 0,
        };
        assert_eq!(r.media, want);
        assert_eq!(
            prepare_embeddings(&ctx, json!("hi")).0.media,
            MediaCounts::default()
        );

        let image = json!({"type":"image_url","image_url":{"url":"x"}});
        let video = json!({"type":"video_url","video_url":{"url":"v"}});
        let body = json!({
            "query":[{"type":"text","text":"q"},image],
            "documents":["text only",[image, video]]
        });
        let r = PreparedRequest::rerank(ModelId("stub-model".into()), body.to_string().into());
        assert_eq!(r.unwrap().media, want);
    }

    #[test]
    fn embeddings_forward_text_input_as_token_ids() {
        let ctx = tokenizer_ctx();
        let hi = ctx.tokenizers.encode_prompt("stub-model", "hi").unwrap();
        let n = hi.len();
        // (input, forwarded input, fans out, (input total, longest prompt))
        for (sent, forwarded, fans_out, counts) in [
            (json!("hi"), json!(hi), false, (n, n)),
            // The engine runs any text list as a batch, even of one.
            (json!(["hi"]), json!([hi]), true, (n, n)),
            (json!([[5, 6], [7]]), json!([[5, 6], [7]]), true, (3, 2)),
        ] {
            let (r, input) = prepare_embeddings(&ctx, sent);
            let got = (r.input_token_count, r.sequence_token_count);
            assert_eq!((input, r.fans_out, got), (forwarded, fans_out, counts));
            assert_eq!(r.tokens.is_some(), !fans_out);
        }
    }

    #[test]
    fn embeddings_estimate_fallback_text_per_prompt() {
        let ctx = crate::server::app_context::AppContext::stub().preprocessor;
        for (input, total, longest) in [
            (json!("abcdefgh"), 2, 2),
            (json!(["abcd", "abcdefgh"]), 3, 2),
            // An image's bytes are not prompt text.
            (json!([{"text": "abcd", "image": "x".repeat(4096)}]), 1, 1),
        ] {
            let (r, forwarded) = prepare_embeddings(&ctx, input.clone());
            assert_eq!(forwarded, input);
            assert!(r.tokens.is_none());
            assert_eq!(r.input_token_count, total);
            assert_eq!(r.sequence_token_count, longest);
            assert_eq!(r.expected_peak_sequence_tokens, Some(longest as u64));
        }
    }

    #[test]
    fn embeddings_leave_other_input_to_the_engine() {
        let mut ctx = tokenizer_ctx();
        // The engine rejects blank and mixed lists, and renders multimodal items.
        for sent in [
            json!(["hi", " \u{1c}"]),
            json!(["hi", 5]),
            json!([{"text": "hi"}]),
        ] {
            let (r, input) = prepare_embeddings(&ctx, sent.clone());
            assert!(input == sent && r.tokens.is_none());
        }
        // Without forwarding, routing still sees the engine's tokens.
        ctx.disable_input_ids_forwarding = true;
        let (r, input) = prepare_embeddings(&ctx, json!("hi"));
        let ids = ctx.tokenizers.encode_prompt("stub-model", "hi");
        assert_eq!((input, r.tokens.map(|t| t.ids)), (json!("hi"), ids));
    }

    #[test]
    fn rerank_estimates_each_query_document_pair() {
        let image = json!({"type": "image_url", "image_url": {"url": "x".repeat(4096)}});
        let documents = json!(["abcd", [{"type": "text", "text": "abcdefgh"}, image]]);
        for (instruct, total, longest) in [(json!(null), 5, 3), (json!("abcdefgh"), 9, 5)] {
            let body = json!({"query": "abcd", "documents": documents, "instruct": instruct});
            let r = PreparedRequest::rerank(ModelId("stub-model".into()), body.to_string().into());
            let r = r.unwrap();
            assert_eq!(
                (r.input_token_count, r.sequence_token_count),
                (total, longest)
            );
        }
    }

    #[test]
    fn generate_counts_batches_per_prompt() {
        // (fans out, (input total, longest prompt, output total, longest peak))
        for (body, fans_out, counts) in [
            (
                json!({"input_ids": [1, 2], "sampling_params": {"max_new_tokens": 8}}),
                false,
                (2, 2, Some(8), Some(10)),
            ),
            (
                json!({"input_ids": [[1], [2, 3, 4]], "sampling_params": [{"max_new_tokens": 9}, {"max_new_tokens": 1}]}),
                true,
                (4, 3, Some(10), Some(10)),
            ),
            (
                json!({"input_embeds": [[[0.5]], [[0.5], [0.5], [0.5]]], "sampling_params": {"max_new_tokens": 2}}),
                true,
                (4, 3, Some(4), Some(5)),
            ),
            // The engine default bounds the second prompt, unseen by the router.
            (
                json!({"input_ids": [[1], [2]], "sampling_params": [{"max_new_tokens": 8}, {}]}),
                true,
                (2, 1, None, None),
            ),
            // Each sample is its own engine request, with its own KV.
            (
                json!({"input_ids": [1], "sampling_params": {"n": 2, "max_new_tokens": 8}}),
                true,
                (2, 1, Some(16), Some(9)),
            ),
            (
                json!({"input_ids": [1], "sampling_params": {"n": 2, "beam_width": 2}}),
                false,
                (1, 1, None, None),
            ),
            // The engine ignores embeddings next to token IDs.
            (
                json!({"input_ids": [1], "input_embeds": [[[0.5]], [[0.5]]]}),
                false,
                (1, 1, None, None),
            ),
        ] {
            let r = prepare_generate(body);
            let actual = (
                r.input_token_count,
                r.sequence_token_count,
                r.output_tokens,
                r.expected_peak_sequence_tokens,
            );
            assert_eq!((r.fans_out, actual), (fans_out, counts));
        }
    }

    #[test]
    fn generate_forwards_text_as_input_ids() {
        let body =
            |request: &PreparedRequest| serde_json::from_slice::<Value>(&request.body).unwrap();
        let single = prepare_generate(json!({"text": "hi", "stream": true}));
        let ids = single.tokens.as_ref().unwrap().ids.clone();
        assert_eq!(ids[0], 256);
        assert_eq!(body(&single), json!({"stream": true, "input_ids": ids}));
        let batch = prepare_generate(json!({"text": ["hi", "hi"]}));
        assert_eq!(body(&batch)["input_ids"], json!([ids, ids]));
        assert_eq!(batch.input_token_count, 2 * ids.len());
        let empty = prepare_generate(json!({"text": []}));
        assert_eq!(body(&empty), json!({"text": []}));
        // The processor expands multimodal placeholders from the text itself.
        let image = prepare_generate(json!({"text": "hi", "image_data": "a.png"}));
        assert_eq!(body(&image)["text"], "hi");
        // Text left to the engine still routes on its tokens, in a batch as for one prompt.
        assert_eq!(image.tokens.unwrap().ids, ids);
        let images = prepare_generate(json!({"text": ["hi", "hi"], "image_data": ["a", "b"]}));
        assert_eq!(images.input_token_count, 2 * ids.len());
    }

    #[test]
    fn generate_room_id_stays_in_63_bit_range() {
        for _ in 0..10_000 {
            let r = generate_room_id();
            assert!(
                r <= i64::MAX as u64,
                "generate_room_id() returned {r} > i64::MAX; would wrap negative as torch.int64",
            );
        }
    }

    #[test]
    fn outgoing_body_injects_tokens_and_bootstrap_without_losing_messages() {
        let body =
            Bytes::from_static(br#"{"model":"x","messages":[{"role":"user","content":"hi"}]}"#);
        let original: Value = serde_json::from_slice(&body).unwrap();
        let bootstrap = |port| BootstrapFields {
            host: "h".into(),
            port,
            room: 42,
        };
        for (ids, bootstrap, fields) in [
            (Some(&[1, 2, 3][..]), None, json!({"input_ids": [1, 2, 3]})),
            (
                None,
                Some(bootstrap(None)),
                json!({"bootstrap_host": "h", "bootstrap_port": null, "bootstrap_room": 42}),
            ),
            (
                None,
                Some(bootstrap(Some(9))),
                json!({"bootstrap_host": "h", "bootstrap_port": 9, "bootstrap_room": 42}),
            ),
            (
                Some(&[7, 8][..]),
                Some(bootstrap(Some(9))),
                json!({"input_ids": [7, 8], "bootstrap_host": "h", "bootstrap_port": 9, "bootstrap_room": 42}),
            ),
        ] {
            let mut expected = original.clone();
            expected
                .as_object_mut()
                .unwrap()
                .extend(fields.as_object().unwrap().clone());
            for value in [None, Some(original.clone())] {
                let out =
                    build_outgoing_body(&body, value, ids, bootstrap.as_ref(), &[], None).unwrap();
                assert_eq!(serde_json::from_slice::<Value>(&out).unwrap(), expected);
            }
        }
    }

    #[test]
    fn outgoing_body_without_injection_reuses_original_bytes() {
        for raw in [r#"{"model":"x"}"#, r#"{"model":"x","messages":[]}"#] {
            let body = Bytes::copy_from_slice(raw.as_bytes());
            for value in [None, Some(serde_json::from_slice(&body).unwrap())] {
                let out = build_outgoing_body(&body, value, None, None, &[], None).unwrap();
                assert_eq!(out, body);
                assert_eq!(out.as_ptr(), body.as_ptr());
            }
        }
    }

    #[test]
    fn request_has_tools_detects_tools_and_functions() {
        assert!(request_has_tools(&json!({"tools":[{"type":"function"}]})));
        assert!(request_has_tools(&json!({"functions":[{"name":"f"}]})));
        assert!(!request_has_tools(&json!({"tools":[]})));
        assert!(!request_has_tools(&json!({"messages":[]})));
        for message in [
            json!({"role":"system","content":"s","tools":[{"type":"function"}]}),
            json!({"role":"assistant","content":"","tool_calls":[{"function":{"name":"f","arguments":"{}"}}]}),
        ] {
            assert!(request_has_tools(&json!({"messages":[message]})));
        }
    }

    #[test]
    fn request_has_non_text_content_detects_non_string_content() {
        for content in [
            json!([{"type":"image_url","image_url":"x"}]),
            json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]),
            Value::Null,
        ] {
            assert!(
                request_has_non_text_content(&json!({
                    "messages":[{"role":"user","content":"hi"},{"role":"assistant","content":content}]
                })),
                "content {content} must block"
            );
        }
        assert!(request_has_non_text_content(&json!({
            "messages":[{"role":"assistant","tool_calls":[]}]
        })));
        assert!(!request_has_non_text_content(&json!({
            "messages":[{"role":"user","content":"hello"}]
        })));
    }

    #[test]
    fn request_has_multimodal_content_detects_media_parts() {
        for part in [
            json!({"type":"image_url","image_url":{"url":"x"}}),
            json!({"type":"video_url","video_url":{"url":"x"}}),
            json!({"type":"audio_url","audio_url":{"url":"x"}}),
            json!({"type":"input_audio","input_audio":{"data":"x"}}),
        ] {
            assert!(
                request_has_multimodal_content(&json!({
                    "messages":[{"role":"user","content":"hi"},{"role":"user","content":[part]}]
                })),
                "part {part} is multimodal"
            );
        }
        for content in [
            json!("hello"),
            json!([{"type":"text","text":"a"},{"type":"text","text":"b"}]),
            json!([{"type":"refusal","refusal":"no"}]),
            json!([{"type":"thinking","thinking":"hmm"}]),
            json!([{"text":"untyped"}]),
            json!(["bare string"]),
            Value::Null,
        ] {
            assert!(
                !request_has_multimodal_content(&json!({
                    "messages":[{"role":"user","content":content}]
                })),
                "content {content} is not multimodal"
            );
        }
    }

    #[test]
    fn reasoning_history_is_an_expected_forwarding_omission() {
        let mut value = json!({"messages": [
            {"role":"user", "content":"hi"},
            {"role":"assistant", "content":"answer", "reasoning_content":"prior reasoning"},
            {"role":"user", "content":"next"}
        ]});
        assert!(!can_forward_chat_tokens(&value));
        assert_eq!(
            input_ids_forwarding(ForwardingScope::Guarded, Some(&value), None),
            InputIdsForwarding::Ineligible
        );
        value["messages"][1]["reasoning_content"] = Value::Null;
        assert!(can_forward_chat_tokens(&value));
        value["messages"][1]
            .as_object_mut()
            .unwrap()
            .remove("reasoning_content");
        assert!(can_forward_chat_tokens(&value));
        value["messages"][1]["reasoning"] = "prior reasoning".into();
        assert!(!can_forward_chat_tokens(&value));
    }

    #[test]
    fn role_rewrites_are_expected_forwarding_omissions() {
        for roles in [
            vec!["user", "user"],
            vec!["system", "system", "user"],
            vec!["user", "assistant", "system", "user"],
        ] {
            let messages: Vec<_> = roles
                .iter()
                .map(|role| json!({"role": role, "content": "text"}))
                .collect();
            let value = json!({"messages": messages});
            assert!(!can_forward_chat_tokens(&value), "{roles:?}");
            assert_eq!(
                input_ids_forwarding(ForwardingScope::Guarded, Some(&value), None),
                InputIdsForwarding::Ineligible
            );
        }
        assert!(can_forward_chat_tokens(&json!({"messages": [
            {"role": "system", "content": "instructions"},
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "next"}
        ]})));
    }

    #[test]
    fn can_forward_chat_tokens_allows_plain_text_chat() {
        assert!(can_forward_chat_tokens(&json!({
            "messages": [{"role": "user", "content": "hello"}]
        })));
    }

    #[test]
    fn can_forward_chat_tokens_blocks_unreplicated_signals() {
        let blockers = [
            json!({"messages":[{"role":"user","content":"hi"}],"input_ids":[7, 8]}),
            json!({"messages":[{"role":"user","content":"hi"}],"input_ids":"bad"}),
            json!({"messages":[{"role":"user","content":"hi"}],"tools":[{"type":"function"}]}),
            json!({"messages":[{"role":"user","content":[{"type":"image_url","image_url":"x"}]}]}),
            json!({"messages":[{"role":"user","content":"hi"}],"chat_template":"{{ custom }}"}),
            json!({"messages":[{"role":"user","content":"hi"}],"chat_template_kwargs":{"enable_thinking":true}}),
            json!({"messages":[{"role":"user","content":"hi"}],"reasoning_effort":"high"}),
            json!({"messages":[{"role":"user","content":"hi"}],"reasoning":{"enabled":true}}),
            json!({"messages":[{"role":"user","content":"hi"}],"task":"generate"}),
            json!({"messages":[{"role":"user","content":"hi"}],"continue_final_message":true}),
            json!({"messages":[{"role":"user","content":"hi"},{"role":"assistant","content":"partial"}]}),
        ];
        for b in blockers {
            assert!(
                !can_forward_chat_tokens(&b),
                "must NOT forward input_ids for: {b}"
            );
        }
    }

    #[test]
    fn can_forward_chat_tokens_ignores_null_and_false_fields() {
        assert!(can_forward_chat_tokens(&json!({
            "messages": [{"role": "user", "content": "hi"}],
            "input_ids": null,
            "chat_template": null,
            "reasoning_effort": null,
            "chat_template_kwargs": null,
            "continue_final_message": false
        })));
    }

    #[test]
    fn input_ids_forwarding_outcome_per_request() {
        use InputIdsForwarding::*;
        let chat = json!({"messages":[{"role":"user","content":"hi"}]});
        let tools = json!({"messages":[{"role":"user","content":"hi"}], "tools":[{"type":"function","function":{"name":"f"}}]});
        let prompt = json!({"prompt":"hi"});
        let image = json!({"messages":[{"role":"user","content":[
            {"type":"text","text":"what is this?"},
            {"type":"image_url","image_url":{"url":"x"}}
        ]}]});
        let text_parts =
            json!({"messages":[{"role":"user","content":[{"type":"text","text":"hi"}]}]});
        let caller_ids = json!({"messages":[{"role":"user","content":"hi"}], "input_ids":[7]});
        let history = |assistant: Value| json!({"messages":[{"role":"user","content":"hi"}, assistant, {"role":"user","content":"next"}]});
        let reasoning_content =
            history(json!({"role":"assistant","content":"a","reasoning_content":"r"}));
        let reasoning_alias = history(json!({"role":"assistant","content":"a","reasoning":"r"}));
        let thinking_part = history(json!({"role":"assistant","content":[
            {"type":"thinking","thinking":"r"},
            {"type":"text","text":"a"}
        ]}));
        let (never, guarded, all) = (
            ForwardingScope::Never,
            ForwardingScope::Guarded,
            ForwardingScope::AllText,
        );
        for (scope, value, rendered, expected) in [
            (guarded, Some(&chat), Some(true), Forwarded),
            (guarded, Some(&chat), Some(false), TokenizeFailed),
            (guarded, Some(&chat), None, TokenizeFailed),
            (never, Some(&chat), Some(true), Disabled),
            (guarded, Some(&tools), Some(true), Ineligible),
            (guarded, Some(&prompt), None, Ineligible),
            (guarded, None, None, Ineligible),
            (guarded, Some(&image), None, IneligibleMultimodal),
            (never, Some(&image), None, Disabled),
            (guarded, Some(&text_parts), None, Ineligible),
            (all, Some(&tools), Some(true), Forwarded),
            (all, Some(&text_parts), Some(true), Forwarded),
            (all, Some(&image), None, IneligibleMultimodal),
            (all, Some(&caller_ids), Some(false), Ineligible),
            (all, Some(&reasoning_content), Some(true), Forwarded),
            (all, Some(&reasoning_alias), Some(true), Ineligible),
            (all, Some(&thinking_part), Some(true), Ineligible),
        ] {
            let tokens = rendered.map(|rendered_from_chat| RequestTokens {
                ids: vec![1, 2, 3],
                prompt_token_count: 3,
                rendered_from_chat,
                source: if rendered_from_chat {
                    TokenSource::RenderedChat {
                        image_placeholders: 0,
                    }
                } else {
                    TokenSource::ExtractedTextFallback
                },
                caller_placeholder_runs: Vec::new(),
            });
            assert_eq!(
                input_ids_forwarding(scope, value, tokens.as_ref()),
                expected,
                "scope={scope:?}, request={value:?}, rendered={rendered:?}"
            );
        }
    }

    #[test]
    fn routing_fields_parse_with_nested_messages() {
        for stream in [true, false] {
            for messages in [
                json!([]),
                json!([{"role":"user","content":[{"type":"text","text":"hi"}]}]),
            ] {
                let body =
                    json!({"model":"tiny", "stream":stream, "messages":messages}).to_string();
                let fields = fields_of(&body);
                assert_eq!(fields.stream, Some(stream));
                assert_eq!(fields.model.as_deref(), Some("tiny"));
                assert_eq!(fields.requested_max_output_tokens(), None);
            }
        }
        let fields = fields_of(r#"{"model":"tiny","messages":[]}"#);
        assert_eq!(fields.stream, None);
        assert_eq!(fields.model.as_deref(), Some("tiny"));
    }

    #[test]
    fn routing_fields_count_media_parts_without_rejecting_odd_shapes() {
        let fields = fields_of(
            r#"{"model":"tiny","messages":[
                {"role":"system","content":"text only"},
                {"role":"user","content":[
                    {"type":"text","text":"what is this?"},
                    {"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}},
                    {"type":"image_url","image_url":"https://x/y.png"},
                    {"type":"input_audio","input_audio":{"data":"BBBB","format":"wav"}},
                    {"type":"video_url","video_url":{"url":"https://x/v.mp4"}},
                    {"type":"audio_url","audio_url":{"url":"https://x/a.wav"}}
                ]}
            ]}"#,
        );
        assert_eq!(
            fields.media,
            MediaCounts {
                images: 2,
                videos: 1,
                audios: 2
            }
        );
        assert_eq!(
            fields_of(r#"{"model":"tiny","messages":[]}"#).media,
            MediaCounts::default()
        );
        // The engine rejects these; the router still forwards them, counting nothing.
        for body in [
            r#"{"model":"tiny","messages":"hi"}"#,
            r#"{"model":"tiny","messages":[1,"x",null,[{"type":"image_url"}]]}"#,
            r#"{"model":"tiny","messages":[{"role":"user","content":[1,"x",[],{"type":7}]}]}"#,
            r#"{"model":"tiny","messages":{"type":"image_url"}}"#,
        ] {
            assert_eq!(fields_of(body).media, MediaCounts::default(), "{body}");
        }
    }

    #[test]
    fn generate_media_counts_single_list_and_batch_fields() {
        let single = json!({"text":"a","image_data":"x","audio_data":"data:audio/wav;base64,BB"});
        assert_eq!(
            generate_media(&single),
            MediaCounts {
                images: 1,
                videos: 0,
                audios: 1
            }
        );
        let batch = json!({
            "text":["a","b","c"],
            "image_data":[["x","y"],null,"z"],
            "video_data":["v1","v2","v3"]
        });
        assert_eq!(
            generate_media(&batch),
            MediaCounts {
                images: 3,
                videos: 3,
                audios: 0
            }
        );
        assert_eq!(generate_media(&json!({"text":"a"})), MediaCounts::default());
    }

    #[test]
    fn routing_fields_prefer_modern_output_budget() {
        for body in [
            r#"{"model":"tiny","messages":[],"max_completion_tokens":256}"#,
            r#"{"model":"tiny","max_tokens":128,"max_completion_tokens":256}"#,
        ] {
            assert_eq!(fields_of(body).requested_max_output_tokens(), Some(256));
        }
    }

    #[test]
    fn routing_fields_reject_invalid_requests_without_exposing_parser_details() {
        for body in [
            "null",
            "[]",
            r#""hi""#,
            "42",
            "{not json}",
            r#"{"stream":"not-a-bool"}"#,
            r#"{"stream":true,"stream":false}"#,
        ] {
            let error = parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes())).unwrap_err();
            assert!(
                matches!(error, ApiError::BadRequest(ref message)
                if message == "invalid request: body must be a JSON object"),
                "{body}: {error:?}"
            );
        }
    }

    fn fields_of(body: &str) -> RoutingFields {
        parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes())).unwrap()
    }

    fn overrides_of(conflict: ConflictPolicy, json: &str) -> SamplingOverrides {
        crate::config::parse_sampling_overrides(json, conflict).expect("test config must parse")
    }

    fn metrics() -> Arc<MetricsRegistry> {
        MetricsRegistry::new()
    }

    fn assert_rejections(metrics: &MetricsRegistry, param: &str, count: usize) {
        let rendered = metrics.render();
        let expected =
            format!(r#"sgl_router_sampling_contract_rejections_total{{param="{param}"}} {count}"#);
        assert!(
            rendered.contains(&expected),
            "missing {expected}:\n{rendered}"
        );
    }

    #[test]
    fn unconfigured_sampling_overrides_inject_nothing() {
        let overrides = SamplingOverrides::default();
        let p = fields_of(r#"{"model":"x","temperature":0.7,"n":4}"#);
        assert_eq!(
            resolve_sampling_defaults(&overrides, &p, &metrics()).unwrap(),
            vec![]
        );
    }

    fn reject_overrides() -> SamplingOverrides {
        overrides_of(
            ConflictPolicy::Reject,
            r#"{"top_p": 0.95, "frequency_penalty": 0.0, "presence_penalty": 0.0,
                "n": 1, "temperature": {"min": 0, "max": 1}}"#,
        )
    }

    #[test]
    fn reject_mode_injects_missing_exact_values_but_not_ranges() {
        let inject = resolve_sampling_defaults(
            &reject_overrides(),
            &fields_of(r#"{"model":"x","messages":[]}"#),
            &metrics(),
        )
        .unwrap();
        assert_eq!(
            inject
                .iter()
                .map(|(f, v)| (f.wire_name(), v.to_string()))
                .collect::<Vec<_>>(),
            vec![
                ("top_p", "0.95".to_string()),
                ("frequency_penalty", "0.0".to_string()),
                ("presence_penalty", "0.0".to_string()),
                ("n", "1".to_string()),
            ]
        );
    }

    #[test]
    fn reject_mode_pins_configured_values_and_admits_a_band() {
        let overrides = reject_overrides();
        for (field, value, accepted) in [
            ("temperature", "0.0", true),
            ("temperature", "0.6", true),
            ("temperature", "1.0", true),
            ("temperature", "1.1", false),
            ("temperature", "2.0", false),
            ("temperature", "-0.1", false),
            ("top_p", "0.95", true),
            ("top_p", r#""0.95""#, true),
            ("top_p", "0.8", false),
            ("top_p", r#""0.8""#, false),
            ("top_p", r#""hot""#, false),
            ("presence_penalty", "0", true),
            ("presence_penalty", "0.5", false),
            ("frequency_penalty", "0", true),
            ("frequency_penalty", "0.5", false),
            ("n", "1", true),
            ("n", "true", true),
            ("n", "2", false),
        ] {
            let body = format!(r#"{{"model":"x","{field}":{value}}}"#);
            let result = resolve_sampling_defaults(&overrides, &fields_of(&body), &metrics());
            if accepted {
                let inject = result.unwrap_or_else(|error| panic!("{body}: {error:?}"));
                assert!(
                    !inject.iter().any(|(f, _)| f.wire_name() == field),
                    "{body}"
                );
            } else {
                assert!(
                    matches!(result, Err(ApiError::SamplingContract { .. })),
                    "{body}: {result:?}"
                );
            }
        }
    }

    #[test]
    fn exact_temperature_rejects_conflicts_and_injects_when_absent() {
        let exact = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1.0}"#);
        let p = fields_of(r#"{"model":"x","temperature":0.6}"#);
        assert!(resolve_sampling_defaults(&exact, &p, &metrics()).is_err());
        assert_eq!(
            resolve_sampling_defaults(&exact, &fields_of(r#"{"model":"x"}"#), &metrics()).unwrap(),
            vec![(SamplingField::Temperature, Number::from_f64(1.0).unwrap())]
        );
    }

    #[test]
    fn allow_mode_only_injects_missing_or_null_parameters() {
        let overrides = overrides_of(
            ConflictPolicy::Allow,
            r#"{"temperature":1,"top_p":0.95,"n":1}"#,
        );
        for (body, fields) in [
            (r#"{"model":"x"}"#, vec!["temperature", "top_p", "n"]),
            (r#"{"temperature":0.6,"top_p":0.8,"n":4}"#, vec![]),
            (r#"{"temperature":0.6}"#, vec!["top_p", "n"]),
            (
                r#"{"temperature":null,"top_p":0.95,"n":1}"#,
                vec!["temperature"],
            ),
            (r#"{"temperature":"abc","top_p":[1],"n":1}"#, vec![]),
        ] {
            let inject =
                resolve_sampling_defaults(&overrides, &fields_of(body), &metrics()).unwrap();
            assert_eq!(
                inject
                    .iter()
                    .map(|(f, _)| f.wire_name())
                    .collect::<Vec<_>>(),
                fields,
                "{body}"
            );
        }
    }

    #[test]
    fn outgoing_body_combines_sampling_defaults_and_input_ids() {
        let body =
            Bytes::from_static(br#"{"model":"x","messages":[{"role":"user","content":"hi"}]}"#);
        let overrides = overrides_of(
            ConflictPolicy::Reject,
            r#"{"top_p":0.95,"top_k":1000,"frequency_penalty":0.0,"presence_penalty":0.0,"n":1}"#,
        );
        let inject = resolve_sampling_defaults(
            &overrides,
            &parse_routing_fields(&body).unwrap(),
            &metrics(),
        )
        .unwrap();
        let out = build_outgoing_body(&body, None, Some(&[1, 2, 3]), None, &inject, None).unwrap();
        assert_eq!(
            serde_json::from_slice::<Value>(&out).unwrap(),
            json!({
                "model":"x", "messages":[{"role":"user","content":"hi"}],
                "input_ids":[1,2,3], "top_p":0.95, "top_k":1000,
                "frequency_penalty":0.0, "presence_penalty":0.0, "n":1
            })
        );
    }

    #[test]
    fn duplicate_sampling_key_takes_the_last_value_like_the_engine() {
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);

        let p = fields_of(r#"{"model":"x","temperature":0.5,"temperature":1}"#);
        assert!(resolve_sampling_defaults(&overrides, &p, &metrics()).is_ok());

        let p = fields_of(r#"{"model":"x","temperature":1,"temperature":0.5}"#);
        let err = resolve_sampling_defaults(&overrides, &p, &metrics()).unwrap_err();
        assert!(
            format!("{err}").contains("got 0.5"),
            "must judge the last value; got {err}"
        );
    }

    #[test]
    fn duplicate_routing_key_still_rejects() {
        for body in [
            r#"{"model":"a","model":"b"}"#,
            r#"{"stream":true,"stream":false}"#,
            r#"{"max_tokens":1,"max_tokens":2}"#,
            r#"{"max_completion_tokens":1,"max_completion_tokens":2}"#,
            r#"{"stream":null,"stream":true}"#,
        ] {
            let b = Bytes::copy_from_slice(body.as_bytes());
            assert!(
                parse_routing_fields(&b).is_err(),
                "{body} must be rejected as ambiguous"
            );
        }
    }

    #[test]
    fn oversized_non_numeric_sampling_value_is_drained_not_materialized() {
        let big_array = format!("[{}]", "1,".repeat(50_000) + "1");
        let big_string = format!("\"{}\"", "x".repeat(200_000));
        let big_object = format!("{{{}\"k\":1}}", "\"j\":[[[1]]],".repeat(10_000));
        for value in [&big_array, &big_string, &big_object] {
            let body = format!(r#"{{"model":"x","temperature":{value}}}"#);
            let fields = fields_of(&body);
            assert_eq!(
                fields.sampling_field(SamplingField::Temperature),
                SamplingValue::Unusable,
                "a non-numeric value must collapse to Unusable"
            );
            let allow = overrides_of(ConflictPolicy::Allow, r#"{"temperature": 1}"#);
            let inject = resolve_sampling_defaults(&allow, &fields, &metrics()).unwrap();
            assert!(inject.is_empty(), "must not inject over a client value");
            let reject = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
            assert!(
                resolve_sampling_defaults(&reject, &fields, &metrics()).is_err(),
                "reject must refuse a value it cannot read as a number"
            );
        }
    }

    #[test]
    fn sampling_values_normalize_to_numbers() {
        let p = fields_of(r#"{"model":"x","temperature":" 0.7 ","top_k":40,"min_p":0.05}"#);
        assert_eq!(
            p.sampling_field(SamplingField::Temperature),
            SamplingValue::Number(0.7)
        );
        assert_eq!(
            p.sampling_field(SamplingField::TopK),
            SamplingValue::Number(40.0)
        );
        assert_eq!(
            p.sampling_field(SamplingField::MinP),
            SamplingValue::Number(0.05)
        );
        assert_eq!(p.sampling_field(SamplingField::N), SamplingValue::Absent);
    }

    #[test]
    fn contract_rejection_has_its_own_error_code_and_counter() {
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"top_p": 0.95}"#);
        let metrics = metrics();
        let p = fields_of(r#"{"model":"x","top_p":0.5}"#);

        let err = resolve_sampling_defaults(&overrides, &p, &metrics).unwrap_err();
        let ApiError::SamplingContract { param, .. } = &err else {
            panic!("expected SamplingContract, got {err:?}");
        };
        assert_eq!(*param, "top_p");
        let msg = format!("{err}");
        assert!(msg.contains("top_p") && msg.contains("0.5"), "got {msg}");

        resolve_sampling_defaults(&overrides, &p, &metrics).unwrap_err();
        assert_rejections(&metrics, "top_p", 2);
    }

    #[test]
    fn sampling_splice_preserves_bytes_and_overrides_null_with_or_without_cached_json() {
        let config = overrides_of(ConflictPolicy::Reject, r#"{"temperature":1.0,"n":1}"#);
        for (raw, expected) in [
            (r#"{}"#, r#"{"temperature":1.0,"n":1}"#),
            (r#"{ }"#, r#"{ "temperature":1.0,"n":1}"#),
            (
                "\n\t {\"a\":1}",
                "\n\t {\"a\":1,\"temperature\":1.0,\"n\":1}",
            ),
            (r#"{"a":"}"}"#, r#"{"a":"}","temperature":1.0,"n":1}"#),
            ("{\"a\":1} \n", "{\"a\":1,\"temperature\":1.0,\"n\":1} \n"),
            (
                r#"{ "model" : "x" ,  "messages" : [ ] }"#,
                r#"{ "model" : "x" ,  "messages" : [ ] ,"temperature":1.0,"n":1}"#,
            ),
            (
                r#"{ "model" : "x" }"#,
                r#"{ "model" : "x" ,"temperature":1.0,"n":1}"#,
            ),
            (
                r#"{"model":"x","temperature":null}"#,
                r#"{"model":"x","temperature":null,"temperature":1.0,"n":1}"#,
            ),
        ] {
            let body = Bytes::copy_from_slice(raw.as_bytes());
            let inject = resolve_sampling_defaults(&config, &fields_of(raw), &metrics()).unwrap();
            assert_eq!(inject.len(), 2);
            for value in [None, Some(serde_json::from_slice(&body).unwrap())] {
                let out = build_outgoing_body(&body, value, None, None, &inject, None).unwrap();
                assert_eq!(std::str::from_utf8(&out).unwrap(), expected, "{raw}");
                let parsed: Value = serde_json::from_slice(&out).unwrap();
                assert_eq!(parsed["temperature"], json!(1.0));
                assert_eq!(parsed["n"], json!(1));
            }
        }
    }

    #[test]
    fn values_the_engine_reads_as_numbers_are_judged_not_waved_through() {
        for (body_value, engine_sees) in [("false", 0.0), ("true", 1.0), (r#""0.5_0""#, 0.5)] {
            let fields = fields_of(&format!(r#"{{"model":"x","temperature":{body_value}}}"#));
            assert_eq!(
                fields.sampling_field(SamplingField::Temperature),
                SamplingValue::Number(engine_sees),
                "{body_value} must be read as the number the engine will use"
            );

            let pinned_elsewhere = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 2}"#);
            assert!(
                resolve_sampling_defaults(&pinned_elsewhere, &fields, &metrics()).is_err(),
                "{body_value} differs from the pin and must be rejected"
            );

            let pinned_here = overrides_of(
                ConflictPolicy::Reject,
                &format!(r#"{{"temperature": {engine_sees}}}"#),
            );
            assert!(
                resolve_sampling_defaults(&pinned_here, &fields, &metrics()).is_ok(),
                "{body_value} IS the pinned value to the engine, so it must pass"
            );
        }
    }

    #[test]
    // Expected values were checked against pydantic 2.13.5 with Optional[float].
    fn numeric_strings_are_read_the_way_the_engine_reads_them() {
        #[rustfmt::skip]
        let cases: &[(&str, Option<f64>)] = &[
            ("1_0", Some(10.0_f64)),
            ("1_000.5", Some(1000.5_f64)),
            ("0.5_0", Some(0.5_f64)),
            ("1_0.5_0", Some(10.5_f64)),
            ("0.5e1_0", Some(5000000000.0_f64)),
            ("1_2_3", Some(123.0_f64)),
            ("1_000_000", Some(1000000.0_f64)),
            ("0_1", Some(1.0_f64)),
            ("1_0.0_1", Some(10.01_f64)),
            ("-1_0", Some(-10.0_f64)),
            ("+1_0", Some(10.0_f64)),
            ("1_0e1_0", Some(100000000000.0_f64)),
            ("1._5", Some(1.5_f64)),
            ("1_.5", Some(1.5_f64)),
            ("1e_5", Some(100000.0_f64)),
            ("1_e5", Some(100000.0_f64)),
            ("-_1", Some(-1.0_f64)),
            ("+_1", Some(1.0_f64)),
            ("._5", Some(0.5_f64)),
            ("-_.5", Some(-0.5_f64)),
            ("1_._5", Some(1.5_f64)),
            ("+_.5", Some(0.5_f64)),
            ("1_.", Some(1.0_f64)),
            ("_1", None),
            ("1_", None),
            ("1__0", None),
            ("_", None),
            ("__", None),
            ("._", None),
            ("-_", None),
            ("_.5", None),
            ("1e5_", None),
            ("_1.5", None),
            ("1.5_", None),
            ("0_x10", None),
            ("1_0e_1_0", Some(100000000000.0_f64)),
            (" 1_0 ", None),
            ("_ 1", None),
            ("1 _0", None),
            (" __1 ", None),
            ("\t1_0\n", None),
            ("0.5", Some(0.5_f64)),
            ("  1.5  ", Some(1.5_f64)),
            ("1e-1", Some(0.1_f64)),
            ("+1.5", Some(1.5_f64)),
            (".5", Some(0.5_f64)),
            ("1.", Some(1.0_f64)),
            ("-0", Some(-0.0_f64)),
            ("1E5", Some(100000.0_f64)),
            ("inf", Some(f64::INFINITY)),
            ("-inf", Some(f64::NEG_INFINITY)),
            ("Infinity", Some(f64::INFINITY)),
            ("nan", Some(f64::NAN)),
            ("NaN", Some(f64::NAN)),
            ("0x10", None),
            ("0b101", None),
            ("0o17", None),
            ("1,5", None),
            ("1.5f", None),
            ("", None),
            (" ", None),
            ("abc", None),
            ("1e400", Some(f64::INFINITY)),
        ];
        for &(input, want) in cases {
            let got = parse_engine_numeric_string(input);
            match (got, want) {
                (Some(g), Some(w)) if g.is_nan() && w.is_nan() => {}
                _ => assert_eq!(got, want, "parse_engine_numeric_string({input:?})"),
            }
        }
    }

    #[test]
    fn overlong_numeric_string_is_not_normalized_and_is_refused() {
        let long = format!("1{}", "_0".repeat(MAX_SAMPLING_NUMERIC_LEN));
        assert!(long.len() > MAX_SAMPLING_NUMERIC_LEN);
        assert_eq!(parse_engine_numeric_string(&long), None);

        let fields = fields_of(&format!(r#"{{"model":"x","temperature":"{long}"}}"#));
        let overrides = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&overrides, &fields, &metrics()).is_err());
    }

    #[test]
    fn unreadable_value_rejection_is_counted_and_named() {
        for (config, body, expected_detail) in [
            (
                r#"{"temperature": 1}"#,
                r#"{"model":"x","temperature":"abc"}"#,
                "expected 1 (or omit the field), got a non-numeric value",
            ),
            (
                r#"{"temperature": {"min": 0.5, "max": 1.5}}"#,
                r#"{"model":"x","temperature":{"a":1}}"#,
                "must be a number between 0.5 and 1.5, got a non-numeric value",
            ),
        ] {
            let overrides = overrides_of(ConflictPolicy::Reject, config);
            let metrics = metrics();
            let fields = fields_of(body);

            let err = resolve_sampling_defaults(&overrides, &fields, &metrics).unwrap_err();
            match &err {
                ApiError::SamplingContract { param, detail } => {
                    assert_eq!(*param, "temperature");
                    assert_eq!(detail, expected_detail);
                }
                other => panic!("expected SamplingContract, got {other:?}"),
            }
            assert_rejections(&metrics, "temperature", 1);
        }
    }

    #[test]
    fn out_of_range_number_literal_does_not_fail_parsing() {
        for body in [
            r#"{"model":"x","temperature":1e400}"#,
            r#"{"model":"x","temperature":-1e309}"#,
            r#"{"model":"x","top_k":1E1000,"stream":true}"#,
        ] {
            let fields = parse_routing_fields(&Bytes::copy_from_slice(body.as_bytes()))
                .unwrap_or_else(|e| panic!("{body} must still parse: {e:?}"));
            assert_eq!(fields.model.as_deref(), Some("x"), "{body}");
        }
        let fields = fields_of(r#"{"model":"x","temperature":1e400,"stream":true}"#);
        assert_eq!(fields.stream, Some(true));

        let fields = fields_of(r#"{"model":"x","temperature":1e400}"#);
        assert_eq!(
            fields.sampling_field(SamplingField::Temperature),
            SamplingValue::Unusable
        );
        let allow = overrides_of(ConflictPolicy::Allow, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&allow, &fields, &metrics())
            .unwrap()
            .is_empty());
        let reject = overrides_of(ConflictPolicy::Reject, r#"{"temperature": 1}"#);
        assert!(resolve_sampling_defaults(&reject, &fields, &metrics()).is_err());

        for bad in [
            r#"{"model":"x","stream":true,"stream":false}"#,
            "[]",
            "null",
            "{oops",
        ] {
            assert!(
                parse_routing_fields(&Bytes::copy_from_slice(bad.as_bytes())).is_err(),
                "{bad} must still be rejected"
            );
        }
    }

    #[test]
    fn every_violated_parameter_is_counted_not_just_the_first() {
        let overrides = overrides_of(
            ConflictPolicy::Reject,
            r#"{"temperature": 1, "top_p": 0.95, "n": 1}"#,
        );
        let metrics = metrics();
        let fields = fields_of(r#"{"model":"x","temperature":0.7,"top_p":0.8,"n":2}"#);

        let err = resolve_sampling_defaults(&overrides, &fields, &metrics).unwrap_err();
        let ApiError::SamplingContract { param, .. } = &err else {
            panic!("expected SamplingContract, got {err:?}");
        };
        assert_eq!(*param, "temperature");

        for name in ["temperature", "top_p", "n"] {
            assert_rejections(&metrics, name, 1);
        }
    }

    #[test]
    fn overlong_plain_numeric_string_is_not_parsed() {
        let long = "1".repeat(MAX_SAMPLING_NUMERIC_LEN + 1);
        assert_eq!(parse_engine_numeric_string(&long), None);
        assert_eq!(
            parse_engine_numeric_string(&"1".repeat(MAX_SAMPLING_NUMERIC_LEN)),
            "1".repeat(MAX_SAMPLING_NUMERIC_LEN).parse::<f64>().ok(),
            "a value at the cap is still read"
        );
    }

    #[test]
    fn abort_opt_outs_follow_caller_rid_and_effective_sample_count() {
        for raw in [r#"{"rid":"abc"}"#, r#"{"rid":["a","b"]}"#] {
            assert!(fields_of(raw).caller_set_rid);
        }
        assert!(!fields_of(r#"{"rid":null}"#).caller_set_rid);
        for (raw, fan_out) in [
            (r#"{}"#, false),
            (r#"{"n":1}"#, false),
            (r#"{"n":2}"#, true),
            (r#"{"n":"3"}"#, true),
            (r#"{"n":[2]}"#, true),
        ] {
            assert_eq!(
                requests_multiple_samples(&fields_of(raw), &[]),
                fan_out,
                "{raw}"
            );
        }
        for (config, fan_out) in [(r#"{"n":1}"#, false), (r#"{"n":4}"#, true)] {
            let fields = fields_of("{}");
            let defaults = resolve_sampling_defaults(
                &overrides_of(ConflictPolicy::Reject, config),
                &fields,
                &metrics(),
            )
            .unwrap();
            assert_eq!(requests_multiple_samples(&fields, &defaults), fan_out);
        }
    }

    #[test]
    fn cache_namespace_follows_sglang_resolution_per_route() {
        let ns = |path: &str, body: Value| {
            let ns = cache_namespace(path, &body);
            (ns.cache_salt, ns.lora_name, ns.ambiguous)
        };
        let some = |s: &str| Some(s.to_owned());
        let body = json!({"model": "m: b ", "lora_path": "a", "cache_salt": "t"});
        // `model: base:adapter` wins on OpenAI routes; only generation is salted.
        assert_eq!(ns(CHAT_PATH, body.clone()), (some("t"), some("b"), false));
        assert_eq!(
            ns(COMPLETIONS_PATH, body.clone()),
            (some("t"), some("b"), false)
        );
        assert_eq!(
            ns(GENERATE_PATH, body.clone()),
            (some("t"), some("a"), false)
        );
        assert_eq!(ns(EMBEDDINGS_PATH, body.clone()), (None, some("b"), false));
        assert_eq!(ns(CLASSIFY_PATH, body), (None, None, false));
        // Empty values mean none; a per-prompt list counts when uniform.
        let empty = json!({"model": "m:", "lora_path": "", "cache_salt": ""});
        assert_eq!(ns(CHAT_PATH, empty), (None, None, false));
        let uniform = json!({"lora_path": ["a", "a"], "cache_salt": ["t"]});
        assert_eq!(ns(GENERATE_PATH, uniform), (some("t"), some("a"), false));
        let mixed = json!({"lora_path": ["a", "b"]});
        assert_eq!(ns(GENERATE_PATH, mixed), (None, None, true));
    }

    #[test]
    fn image_token_estimate_updates_exact_bucket_counts_and_keeps_heuristic_out_of_buckets() {
        let mut req =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[20]);
        req.output_tokens = Some(100);
        req.expected_peak_sequence_tokens = Some(120);
        req.tokens = Some(RequestTokens {
            ids: vec![1; 20],
            prompt_token_count: 20,
            rendered_from_chat: false,
            source: TokenSource::RenderedChat {
                image_placeholders: 2,
            },
            caller_placeholder_runs: Vec::new(),
        });

        // Initial heuristic estimate before prefetch (2 images, unknown dimensions):
        // load accounting includes heuristic visual tokens, while bucket lengths stay on
        // base text tokens so heuristic estimates never trigger hard bucket rejections.
        let unknown = sglang_processor::UNKNOWN_IMAGE_TOKENS;
        req.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 2,
            estimated_tokens: 2 * unknown,
            exact_image_count: 0,
            exact_tokens: 0,
            all_exact: false,
            ..Default::default()
        });
        assert_eq!(req.input_token_count, 18 + 2 * unknown);
        assert_eq!(req.sequence_token_count, 20);
        assert_eq!(req.expected_peak_sequence_tokens, Some(120));
        assert_eq!(req.prefix_query_tokens(), Some(20));

        // Mixed request (1 exact known image = 2594, 1 unknown HTTP image = 1024):
        // load includes both; bucket preserves the confirmed exact image lower bound!
        req.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 2,
            estimated_tokens: 2594 + unknown,
            exact_image_count: 1,
            exact_tokens: 2594,
            all_exact: false,
            ..Default::default()
        });
        assert_eq!(req.input_token_count, 18 + 2594 + unknown);
        assert_eq!(req.sequence_token_count, 20 - 1 + 2594);
        assert_eq!(
            req.expected_peak_sequence_tokens,
            Some((19 + 2594 + 100) as u64)
        );

        // Refined exact computation after prefetch resolves dimensions (200 + 800 = 1000):
        // idempotently promotes both load accounting AND bucket lengths to the exact total.
        req.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 2,
            estimated_tokens: 1000,
            exact_image_count: 2,
            exact_tokens: 1000,
            all_exact: true,
            ..Default::default()
        });
        assert_eq!(req.input_token_count, 1018);
        assert_eq!(req.sequence_token_count, 1018);
        assert_eq!(req.expected_peak_sequence_tokens, Some(1118));
        assert_eq!(req.prefix_query_tokens(), Some(20));
    }

    #[test]
    fn image_token_estimate_distinguishes_text_only_caller_ids_and_untokenized_base64() {
        // Case 1: text-only fallback tokenization (`ExtractedTextFallback`)
        // must not subtract `image_count` and must not inflate bucket lengths.
        let mut text_only =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[5]);
        text_only.tokens = Some(RequestTokens {
            ids: vec![1; 5],
            prompt_token_count: 5,
            rendered_from_chat: false,
            source: TokenSource::ExtractedTextFallback,
            caller_placeholder_runs: Vec::new(),
        });
        text_only.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 3,
            estimated_tokens: 48,
            exact_image_count: 3,
            exact_tokens: 48,
            all_exact: true,
            ..Default::default()
        });
        assert_eq!(text_only.input_token_count, 5 + 48);
        // Confirmed exact visual tokens are preserved as bucket lower bound even
        // when text tokenization fell back to heuristic.
        assert_eq!(text_only.sequence_token_count, 5 + 48);

        // Adjacent unexpanded image placeholders (`[101, 10, 10, 102]`) count as
        // 2 placeholders and expand properly when `image_count == 2`.
        let adj_ids = vec![101, 10, 10, 102];
        let adj_runs = crate::tokenizer::prompt::count_placeholder_runs(&adj_ids, &[10]);
        assert_eq!(adj_runs, vec![2]);
        let mut adjacent_caller =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[4]);
        adjacent_caller.tokens = Some(RequestTokens {
            ids: adj_ids,
            prompt_token_count: 4,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds,
            caller_placeholder_runs: adj_runs,
        });
        adjacent_caller.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 2,
            estimated_tokens: 404,
            exact_image_count: 2,
            exact_tokens: 404,
            all_exact: true,
            per_image: vec![(202, true), (202, true)],
        });
        assert_eq!(adjacent_caller.input_token_count, 406);
        assert_eq!(adjacent_caller.sequence_token_count, 406);

        // Real M3-shaped mixed IDs: 1 expanded image (boundary + 200 image IDs + boundary)
        // + 1 unexpanded placeholder (total 206 tokens) -> expands to 407.
        let mut mixed_ids = vec![1, 100];
        mixed_ids.extend(std::iter::repeat_n(10, 200));
        mixed_ids.extend([101, 2, 10, 3]);
        assert_eq!(mixed_ids.len(), 206);
        let mixed_runs = crate::tokenizer::prompt::count_placeholder_runs(&mixed_ids, &[10]);
        assert_eq!(mixed_runs, vec![200, 1]);
        let mut mixed_caller =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[206]);
        mixed_caller.tokens = Some(RequestTokens {
            ids: mixed_ids,
            prompt_token_count: 206,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds,
            caller_placeholder_runs: mixed_runs,
        });
        mixed_caller.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 2,
            estimated_tokens: 404,
            exact_image_count: 2,
            exact_tokens: 404,
            all_exact: true,
            per_image: vec![(202, true), (202, true)],
        });
        assert_eq!(mixed_caller.input_token_count, 407);
        assert_eq!(mixed_caller.sequence_token_count, 407);

        // Real M3-shaped mixed + adjacent unexpanded IDs: 1 expanded image (200 IDs + 2 boundary)
        // + 2 adjacent unexpanded placeholders (total 207 tokens) -> expands to 609.
        let mut mixed_adj_ids = vec![1, 100];
        mixed_adj_ids.extend(std::iter::repeat_n(10, 200));
        mixed_adj_ids.extend([101, 2, 10, 10, 3]);
        assert_eq!(mixed_adj_ids.len(), 207);
        let mixed_adj_runs =
            crate::tokenizer::prompt::count_placeholder_runs(&mixed_adj_ids, &[10]);
        assert_eq!(mixed_adj_runs, vec![200, 2]);
        let mut mixed_adj_caller =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[207]);
        mixed_adj_caller.tokens = Some(RequestTokens {
            ids: mixed_adj_ids,
            prompt_token_count: 207,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds,
            caller_placeholder_runs: mixed_adj_runs,
        });
        mixed_adj_caller.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 3,
            estimated_tokens: 606,
            exact_image_count: 3,
            exact_tokens: 606,
            all_exact: true,
            per_image: vec![(202, true), (202, true), (202, true)],
        });
        assert_eq!(mixed_adj_caller.input_token_count, 609);
        assert_eq!(mixed_adj_caller.sequence_token_count, 609);

        // Case 1b: caller-supplied `input_ids` without unexpanded placeholders
        // (e.g. already expanded or text-only) skips visual token addition.
        let mut caller =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[3]);
        caller.tokens = Some(RequestTokens {
            ids: vec![1, 2, 3],
            prompt_token_count: 3,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds,
            caller_placeholder_runs: Vec::new(),
        });
        caller.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 1,
            estimated_tokens: 202,
            exact_image_count: 1,
            exact_tokens: 202,
            all_exact: true,
            per_image: vec![(202, true)],
        });
        assert_eq!(caller.input_token_count, 3);
        assert_eq!(caller.sequence_token_count, 3);

        // Case 1c: caller-supplied `input_ids` carrying 1 isolated image
        // placeholder (`[101, 10, 102]`) expands to 204 for both load and bucket.
        let mut caller_placeholder =
            PreparedRequest::no_output(CHAT_PATH, ModelId("m".into()), Bytes::new(), &[3]);
        caller_placeholder.tokens = Some(RequestTokens {
            ids: vec![101, 10, 102],
            prompt_token_count: 3,
            rendered_from_chat: false,
            source: TokenSource::CallerInputIds,
            caller_placeholder_runs: vec![1],
        });
        caller_placeholder.apply_image_token_estimate(RequestImageTokenEstimate {
            image_count: 1,
            estimated_tokens: 202,
            exact_image_count: 1,
            exact_tokens: 202,
            all_exact: true,
            per_image: vec![(202, true)],
        });
        assert_eq!(caller_placeholder.input_token_count, 204);
        assert_eq!(caller_placeholder.sequence_token_count, 204);

        // Case 2: untokenized (`tokens == None`) strips raw JSON `image_url`
        // bytes (including JSON escapes like `\/` and `\u002b`) for both load
        // and bucket length, and never injects heuristic visual tokens into
        // `sequence_token_count`.
        let small_body = Bytes::from(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,abc+/def"}}]}]}"#,
        );
        let escaped_body = Bytes::from(
            r#"{"model":"m","messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"data:image\/png;base64,abc\u002b\/def"}}]}]}"#,
        );
        let large_body = Bytes::from(format!(
            r#"{{"model":"m","messages":[{{"role":"user","content":[{{"type":"image_url","image_url":{{"url":"data:image/png;base64,{}"}}}}]}}]}}"#,
            "A".repeat(50_000)
        ));
        let mut results = Vec::new();
        for body in [&small_body, &escaped_body, &large_body] {
            let fields = parse_routing_fields(body).unwrap();
            let mut req = PreparedRequest::no_output(
                CHAT_PATH,
                ModelId("m".into()),
                body.clone(),
                &[estimate_prefill_tokens(body.len())],
            );
            req.raw_image_url_bytes = fields.image_url_bytes;
            req.apply_image_token_estimate(RequestImageTokenEstimate {
                image_count: 1,
                estimated_tokens: 16,
                exact_image_count: 0,
                exact_tokens: 0,
                all_exact: false,
                ..Default::default()
            });
            results.push(req);
        }
        // Compact, JSON-escaped (`\/` + `\u002b`), and 50KB Base64 bodies all
        // yield the exact same input and bucket token counts.
        assert_eq!(results[0].input_token_count, results[1].input_token_count);
        assert_eq!(results[0].input_token_count, results[2].input_token_count);
        assert_eq!(
            results[0].sequence_token_count,
            results[2].sequence_token_count
        );
        assert!(results[2].input_token_count < 100);
        assert!(results[2].sequence_token_count < results[2].input_token_count);
    }

    #[test]
    fn caller_input_ids_visual_deltas_handles_mixed_expanded_and_adjacent_placeholders() {
        let make_est = |per_image: Vec<(usize, bool)>| {
            let image_count = per_image.len();
            let estimated_tokens = per_image.iter().map(|(t, _)| *t).sum();
            let exact_image_count = per_image.iter().filter(|(_, e)| *e).count();
            let exact_tokens = per_image.iter().filter(|(_, e)| *e).map(|(t, _)| *t).sum();
            RequestImageTokenEstimate {
                image_count,
                estimated_tokens,
                exact_image_count,
                exact_tokens,
                all_exact: exact_image_count == image_count,
                per_image,
            }
        };

        // 8 adjacent single placeholders (first with max_long_side_pixel=112 -> 10 tokens)
        // BEFORE an already-expanded 200-token image (202 w/ framing): total prompt = 213.
        let before_normal = make_est(vec![
            (10, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
        ]);
        let (load_d, exact_d) = caller_input_ids_visual_deltas(&[8, 200], &before_normal).unwrap();
        assert_eq!(213 + load_d, 1629);
        assert_eq!(213 + exact_d, 1629);

        // Same order with the last of the 8 adjacent images being large (2594 tokens): 4021.
        let before_large = make_est(vec![
            (10, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (2594, true),
            (202, true),
        ]);
        let (load_d, exact_d) = caller_input_ids_visual_deltas(&[8, 200], &before_large).unwrap();
        assert_eq!(213 + load_d, 4021);
        assert_eq!(213 + exact_d, 4021);

        // Reverse order: already-expanded image BEFORE 8 adjacent single placeholders.
        let after_large = make_est(vec![
            (202, true),
            (10, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (202, true),
            (2594, true),
        ]);
        let (load_d, exact_d) = caller_input_ids_visual_deltas(&[200, 8], &after_large).unwrap();
        assert_eq!(213 + load_d, 4021);
        assert_eq!(213 + exact_d, 4021);

        // Already-expanded heuristic URL image (200 tokens, est 1024) + known inline large image.
        let heuristic_first = make_est(vec![(1024, false), (2594, true)]);
        let (load_d, exact_d) =
            caller_input_ids_visual_deltas(&[200, 1], &heuristic_first).unwrap();
        assert_eq!(206 + load_d, 2799);
        assert_eq!(206 + exact_d, 2799);

        // Oversized client-controlled runs/images fail closed immediately without OOM or stack overflow.
        let huge_runs = vec![2usize; 10_000];
        let huge_est = make_est(vec![(10, true); 10_000]);
        assert_eq!(caller_input_ids_visual_deltas(&huge_runs, &huge_est), None);
    }

    #[test]
    fn round_robin_passes_through_out_of_range_float_with_input_ids_or_images() {
        let ctx = crate::server::app_context::AppContext::stub();
        let preprocessor = Preprocessor::new(
            &ctx.config.model,
            Arc::clone(ctx.preprocessor.tokenizers()),
            Arc::clone(&ctx.metrics),
        );
        // Out-of-range float `1e400` with caller `input_ids` and an image URL:
        // round-robin does not require request tokens, so preparation must not
        // reject the body with 400.
        let body = Bytes::from_static(
            br#"{"model":"m","temperature":1e400,"input_ids":[1,2,3],"messages":[{"role":"user","content":[{"type":"image_url","image_url":{"url":"https://example.test/a.png"}}]}]}"#,
        );
        let fields = parse_routing_fields(&body).expect("routing fields parse tolerates 1e400");
        let req = preprocessor
            .openai(
                None,
                false,
                None,
                CHAT_PATH,
                ModelId("m".into()),
                fields,
                &HeaderMap::new(),
                body,
                false,
                false,
            )
            .expect("round-robin should pass through 1e400 body to engine");
        assert_eq!(req.media.images, 1);
    }
}
