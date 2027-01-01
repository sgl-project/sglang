//! `/v1/completions`, as `serving_completions.py` serves it.

use std::collections::HashMap;
use std::sync::Arc;

use serde::Deserialize;
use serde_json::{Map, Value, json};
use sglang_api_types::api::v1::{
    GenerateMetaInfo, GenerateRequest, GenerateResponse, GenerateStreamError, ImagesConfig,
    Int64List, LogprobEntry, NullableTopLogprobs, SamplingParams, SamplingParamsOrList, TokenIds,
    TokenIdsList, TokenIdsOrList, WatermarkRequestConfig, sampling_params_or_list,
    token_ids_or_list,
};

use super::request::{
    OneOrList, ResponseFormat, StreamOptions, custom_labels, default_model, format_json_schema,
    lora_path, one, usage_flags, yes,
};
use super::wire::{
    Reply, StreamState, abort_event, finish_fields, logprob_slice, logprobs_length, now,
    unary_reply, without_nulls,
};
use super::{OPENAI_MAX_N, OpenAiHeaders, OpenAiSettings, OpenAiTokenizer, Unsupported};

/// `CompletionRequest` with Pydantic's defaults. A body this rejects goes to
/// the engine, which answers with its own validation error.
#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(default = "default_model")]
    model: String,
    prompt: Prompt,
    #[allow(dead_code)]
    best_of: Option<i64>,
    #[serde(default)]
    echo: bool,
    #[serde(default)]
    frequency_penalty: f64,
    logit_bias: Option<HashMap<String, f64>>,
    logprobs: Option<i64>,
    #[serde(default = "default_max_tokens")]
    max_tokens: i64,
    #[serde(default = "one")]
    n: i64,
    #[serde(default)]
    presence_penalty: f64,
    seed: Option<i64>,
    stop: Option<OneOrList<String>>,
    #[serde(default)]
    stream: bool,
    stream_options: Option<StreamOptions>,
    #[allow(dead_code)]
    suffix: Option<String>,
    #[serde(default = "one_f64")]
    temperature: f64,
    #[serde(default = "one_f64")]
    top_p: f64,
    #[allow(dead_code)]
    user: Option<String>,
    // A default rather than `Option`, so an explicit `null`, which Python rejects, is not `false`.
    #[serde(default = "false_value")]
    return_hidden_states: Value,
    #[serde(default)]
    return_routed_experts: bool,
    #[serde(default)]
    routed_experts_start_len: i64,
    #[serde(default)]
    return_cached_tokens_details: bool,
    #[serde(default)]
    return_spec_tokens_details: bool,
    #[serde(default)]
    return_token_ids: bool,
    #[serde(default = "minus_one")]
    top_k: i64,
    #[serde(default)]
    min_p: f64,
    #[serde(default)]
    min_tokens: i64,
    json_schema: Option<String>,
    regex: Option<String>,
    ebnf: Option<String>,
    #[serde(default = "one_f64")]
    repetition_penalty: f64,
    stop_token_ids: Option<Int64List>,
    stop_regex: Option<OneOrList<String>>,
    #[serde(default)]
    no_stop_trim: bool,
    #[serde(default)]
    ignore_eos: bool,
    #[serde(default = "yes")]
    skip_special_tokens: bool,
    lora_path: Option<OneOrList<Option<String>>>,
    session_id: Option<String>,
    #[allow(dead_code)]
    session_params: Option<Map<String, Value>>,
    response_format: Option<ResponseFormat>,
    custom_params: Option<Map<String, Value>>,
    custom_logit_processor: Option<String>,
    watermark: Option<WatermarkRequestConfig>,
    images_config: Option<ImagesConfig>,
    rid: Option<OneOrList<String>>,
    extra_key: Option<OneOrList<String>>,
    cache_salt: Option<OneOrList<String>>,
    priority: Option<i64>,
    #[allow(dead_code)]
    custom_labels: Option<HashMap<String, String>>,
    bootstrap_host: Option<OneOrList<String>>,
    bootstrap_port: Option<OneOrList<Option<i64>>>,
    bootstrap_room: Option<OneOrList<i64>>,
    routed_dp_rank: Option<i64>,
    disagg_prefill_dp_rank: Option<i64>,
}

fn default_max_tokens() -> i64 {
    16
}
fn one_f64() -> f64 {
    1.0
}
fn minus_one() -> i64 {
    -1
}
fn false_value() -> Value {
    Value::Bool(false)
}

#[derive(Deserialize)]
#[serde(untagged)]
enum Prompt {
    Ids(Vec<u32>),
    IdBatch(Vec<Vec<u32>>),
    Text(String),
    TextBatch(Vec<String>),
}

/// Lower a completions body into a `/generate` body, as
/// `OpenAIServingCompletion._convert_to_internal_request` does.
pub fn lower_completion(
    body: &[u8],
    headers: &OpenAiHeaders<'_>,
    settings: &OpenAiSettings,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
) -> Result<(GenerateRequest, CompletionResponder), Unsupported> {
    let mut request: CompletionRequest =
        serde_json::from_slice(body).map_err(|_| Unsupported("unparsed_request"))?;
    if settings.completion_template.is_some() {
        return Err(Unsupported("completion_template"));
    }
    if request.max_tokens <= 0
        || !(1..=OPENAI_MAX_N).contains(&request.n)
        || prompt_is_empty(&request.prompt)
    {
        return Err(Unsupported("invalid_request"));
    }
    if request.return_hidden_states != false
        || request.return_routed_experts
        || request.return_cached_tokens_details
        || request.return_spec_tokens_details
    {
        return Err(Unsupported("sglext_output"));
    }
    let labels = custom_labels(headers, settings)?;
    if (request.echo || request.logprobs.is_some()) && tokenizer.is_none() {
        return Err(Unsupported("no_tokenizer"));
    }
    if let Some(schema) = format_json_schema(request.response_format.as_ref(), false)? {
        request.json_schema = Some(schema);
    }

    let echo_prompts = if request.echo {
        echo_prompts(&request.prompt, tokenizer.as_deref()).ok_or(Unsupported("echo_decode"))?
    } else {
        Vec::new()
    };
    let mut lowered = generate_body(&request, headers, settings);
    lowered.custom_labels = labels;
    let (include_usage, continuous_usage_stats) =
        usage_flags(request.stream_options.as_ref(), settings);
    let responder = CompletionResponder {
        model: request.model,
        n: request.n as usize,
        echo_prompts,
        logprobs: request.logprobs.is_some(),
        echo_logprobs: request.echo && request.logprobs.is_some_and(|n| n != 0),
        return_token_ids: request.return_token_ids,
        include_usage,
        continuous_usage_stats,
        settings: settings.clone(),
        tokenizer,
        created: now(),
        stream: StreamState::default(),
        token_id_counts: HashMap::new(),
    };
    Ok((lowered, responder))
}

fn generate_body(
    request: &CompletionRequest,
    headers: &OpenAiHeaders<'_>,
    settings: &OpenAiSettings,
) -> GenerateRequest {
    let sampling = SamplingParams {
        temperature: Some(request.temperature),
        max_new_tokens: Some(request.max_tokens),
        min_new_tokens: Some(request.min_tokens),
        stop: request.stop.clone().map(Into::into),
        stop_token_ids: request.stop_token_ids.clone(),
        stop_regex: request.stop_regex.clone().map(Into::into),
        top_p: Some(request.top_p),
        top_k: Some(request.top_k),
        min_p: Some(request.min_p),
        presence_penalty: Some(request.presence_penalty),
        frequency_penalty: Some(request.frequency_penalty),
        repetition_penalty: Some(request.repetition_penalty),
        regex: request.regex.clone(),
        json_schema: request.json_schema.clone(),
        ebnf: request.ebnf.clone(),
        n: Some(request.n),
        no_stop_trim: Some(request.no_stop_trim),
        ignore_eos: Some(request.ignore_eos),
        skip_special_tokens: Some(request.skip_special_tokens),
        logit_bias: request.logit_bias.clone().unwrap_or_default(),
        custom_params: request
            .custom_params
            .as_ref()
            .map(|v| serde_json::to_string(v).expect("JSON object")),
        sampling_seed: request.seed,
        watermark: request.watermark.clone(),
        ..Default::default()
    };
    let logprob_start_len = if request.echo && request.logprobs.is_some_and(|n| n != 0) {
        0
    } else {
        -1
    };
    GenerateRequest {
        sampling_params: Some(SamplingParamsOrList {
            value: Some(sampling_params_or_list::Value::One(sampling)),
        }),
        return_logprob: Some(OneOrList::One(request.logprobs.is_some()).into()),
        logprob_start_len: Some(OneOrList::One(logprob_start_len).into()),
        top_logprobs_num: Some(OneOrList::One(request.logprobs.unwrap_or(0)).into()),
        stream: Some(request.stream),
        return_text_in_logprobs: Some(true),
        lora_path: lora_path(
            &request.model,
            &request.lora_path,
            settings.served_model_name.as_deref(),
        ),
        bootstrap_host: request.bootstrap_host.clone().map(Into::into),
        bootstrap_port: request.bootstrap_port.clone().map(Into::into),
        bootstrap_room: request.bootstrap_room.clone().map(Into::into),
        routed_dp_rank: request.routed_dp_rank,
        disagg_prefill_dp_rank: request.disagg_prefill_dp_rank,
        rid: request.rid.clone().map(Into::into),
        session_id: request.session_id.clone(),
        extra_key: request.extra_key.clone().map(Into::into),
        cache_salt: request.cache_salt.clone().map(Into::into),
        priority: request.priority,
        routing_key: headers.routing_key.map(str::to_owned),
        custom_logit_processor: request
            .custom_logit_processor
            .clone()
            .map(|value| OneOrList::One(value).into()),
        images_config: request.images_config.clone(),
        return_prompt_token_ids: request.return_token_ids,
        routed_experts_start_len: request.routed_experts_start_len,
        text: match &request.prompt {
            Prompt::Text(v) => Some(OneOrList::One(v.clone()).into()),
            Prompt::TextBatch(v) => Some(OneOrList::List(v.clone()).into()),
            _ => None,
        },
        input_ids: match &request.prompt {
            Prompt::Ids(v) => Some(TokenIdsOrList {
                value: Some(token_ids_or_list::Value::One(TokenIds {
                    ids: v.iter().copied().map(i64::from).collect(),
                })),
            }),
            Prompt::IdBatch(v) => Some(TokenIdsOrList {
                value: Some(token_ids_or_list::Value::Many(TokenIdsList {
                    items: v
                        .iter()
                        .map(|v| TokenIds {
                            ids: v.iter().copied().map(i64::from).collect(),
                        })
                        .collect(),
                })),
            }),
            _ => None,
        },
        ..Default::default()
    }
}

fn prompt_is_empty(prompt: &Prompt) -> bool {
    match prompt {
        Prompt::Text(text) => text.is_empty(),
        Prompt::TextBatch(texts) => texts.iter().all(String::is_empty),
        // Python's `not 0` is true, so all-zero ids count as empty.
        Prompt::Ids(ids) => ids.iter().all(|&id| id == 0),
        Prompt::IdBatch(ids) => ids.iter().all(Vec::is_empty),
    }
}

/// `_prepare_echo_prompts`: the text echoed before each prompt's choices.
fn echo_prompts(prompt: &Prompt, tokenizer: Option<&dyn OpenAiTokenizer>) -> Option<Vec<String>> {
    Some(match prompt {
        Prompt::Text(text) => vec![text.clone()],
        Prompt::TextBatch(texts) => texts.clone(),
        Prompt::Ids(ids) => vec![tokenizer?.decode(ids)?],
        Prompt::IdBatch(ids) => ids
            .iter()
            .map(|ids| tokenizer?.decode(ids))
            .collect::<Option<_>>()?,
    })
}

/// Builds the OpenAI response from the engine's `/generate` output.
pub struct CompletionResponder {
    model: String,
    n: usize,
    echo_prompts: Vec<String>,
    logprobs: bool,
    echo_logprobs: bool,
    return_token_ids: bool,
    include_usage: bool,
    continuous_usage_stats: bool,
    settings: OpenAiSettings,
    tokenizer: Option<Arc<dyn OpenAiTokenizer>>,
    created: u64,
    stream: StreamState,
    token_id_counts: HashMap<u64, usize>,
}

impl CompletionResponder {
    /// `_handle_non_streaming_request` over a `/generate` response.
    pub fn unary(self, ret: Vec<GenerateResponse>) -> Option<Reply> {
        let mut choices = Vec::with_capacity(ret.len());
        for (index, item) in ret.iter().enumerate() {
            let default_meta = GenerateMetaInfo::default();
            let meta = item.meta_info.as_ref().unwrap_or(&default_meta);
            let mut text = item.text.clone();
            if let Some(echo) = self.echo_prompts.get(index / self.n) {
                text.insert_str(0, echo);
            }
            let logprobs = self.logprobs.then(|| {
                self.openai_logprobs(
                    self.echo_logprobs.then_some(meta),
                    meta.output_token_logprobs
                        .as_ref()
                        .map_or(&[], |p| &p.entries),
                    &meta.output_top_logprobs,
                )
            });
            choices.push(self.choice(index as u64, text, logprobs, meta, item));
        }
        unary_reply(
            &ret,
            self.n,
            self.settings.enable_cache_report,
            "text_completion",
            &self.model,
            choices,
        )
    }

    /// One decoded `/generate` stream item, as `_generate_completion_stream`
    /// handles it. `Err` replaces the whole stream, before anything was sent.
    pub fn stream_data(
        &mut self,
        data: Result<GenerateResponse, GenerateStreamError>,
    ) -> Result<Vec<String>, Reply> {
        if self.stream.done {
            return Ok(Vec::new());
        }
        let mut events = match data {
            Ok(content) => {
                self.stream.started = true;
                self.stream_chunk(&content).into_iter().collect()
            }
            Err(error) => self.stream.error(error)?,
        };
        if self.stream.ending() {
            events.extend(self.stream_end());
        }
        Ok(events)
    }

    /// Whether the stream has ended; later `/generate` frames are ignored.
    pub fn done(&self) -> bool {
        self.stream.done
    }

    fn stream_chunk(&mut self, content: &GenerateResponse) -> Option<String> {
        let state = &mut self.stream;
        let index = u64::from(content.index.unwrap_or(0));
        let default_meta = GenerateMetaInfo::default();
        let meta = content.meta_info.as_ref().unwrap_or(&default_meta);
        state.record(index, meta);
        let (finish_type, matched_stop) = finish_fields(meta.finish_reason.as_ref());
        let raw_text = content.text.as_str();

        let is_first_chunk = !state.text_offsets.contains_key(&index);
        let offset = state.text_offsets.get(&index).copied().unwrap_or(0);
        let incremental = self.settings.incremental_streaming_output;
        let mut delta = if incremental {
            raw_text.to_owned()
        } else {
            raw_text.chars().skip(offset).collect()
        };
        state.text_offsets.insert(index, raw_text.chars().count());
        if is_first_chunk && let Some(echo) = self.echo_prompts.get(index as usize / self.n) {
            delta.insert_str(0, echo);
        }

        let mut logprobs = Value::Null;
        if self.logprobs {
            let echo_input = is_first_chunk && self.echo_logprobs;
            let prev = state.logprob_counts.get(&index).copied().unwrap_or(0);
            let total = logprobs_length(meta, prev, incremental);
            if prev < total || echo_input {
                let output = meta
                    .output_token_logprobs
                    .as_ref()
                    .map_or(&[][..], |p| p.entries.as_slice());
                logprobs = self.openai_logprobs(
                    echo_input.then_some(meta),
                    logprob_slice(output, prev, total, incremental),
                    logprob_slice(&meta.output_top_logprobs, prev, total, incremental),
                );
            }
            self.stream.logprob_counts.insert(index, total);
        }

        let mut token_ids = None;
        let mut prompt_token_ids = None;
        if self.return_token_ids {
            let ids = content
                .output_ids
                .as_ref()
                .map(|ids| ids.ids.clone())
                .unwrap_or_default();
            token_ids = Some(match incremental {
                true => ids,
                false => {
                    let prev = self.token_id_counts.insert(index, ids.len()).unwrap_or(0);
                    ids.into_iter().skip(prev).collect()
                }
            });
            if is_first_chunk {
                prompt_token_ids = content.prompt_token_ids.as_ref();
            }
        }

        if let Some(event) = abort_event(meta.finish_reason.as_ref()) {
            self.stream.stopped = true;
            return Some(event);
        }

        let mut choice = json!({
            "index": index,
            "text": delta,
            "logprobs": logprobs,
            "finish_reason": finish_type,
            "matched_stop": matched_stop,
        });
        if let Some(ids) = token_ids {
            choice["token_ids"] = json!(ids);
        }
        if let Some(ids) = prompt_token_ids {
            choice["prompt_token_ids"] = json!(ids);
        }
        let usage_value = match self.continuous_usage_stats {
            true => self.stream.choice_usage(index, false),
            false => Value::Null,
        };
        let chunk = json!({
            "id": meta.id,
            "object": "text_completion",
            "created": self.created,
            "model": self.model,
            "choices": [choice],
            "usage": usage_value,
        });
        Some(format!("data: {chunk}\n\n"))
    }

    pub fn stream_end(&mut self) -> Vec<String> {
        if self.stream.done {
            return Vec::new();
        }
        self.stream.done = true;
        let mut events = Vec::new();
        let state = &self.stream;
        if self.include_usage && !state.failed && state.started {
            let chunk = json!({
                "id": state.last_id,
                "object": "text_completion",
                "created": self.created,
                "model": self.model,
                "choices": [],
                "usage": state.total_usage(self.n, self.settings.enable_cache_report),
            });
            events.push(format!("data: {}\n\n", without_nulls(chunk)));
        }
        events.push("data: [DONE]\n\n".into());
        events
    }

    fn choice(
        &self,
        index: u64,
        text: String,
        logprobs: Option<Value>,
        meta: &GenerateMetaInfo,
        item: &GenerateResponse,
    ) -> Value {
        let (finish_type, matched_stop) = finish_fields(meta.finish_reason.as_ref());
        let mut choice = json!({
            "index": index,
            "text": text,
            "logprobs": logprobs,
            "finish_reason": finish_type,
            "matched_stop": matched_stop,
        });
        if self.return_token_ids {
            for (key, ids) in [
                ("token_ids", item.output_ids.as_ref()),
                ("prompt_token_ids", item.prompt_token_ids.as_ref()),
            ] {
                if let Some(ids) = ids {
                    choice[key] = json!(ids);
                }
            }
        }
        choice
    }

    /// `to_openai_style_logprobs`.
    /// `echo_meta` adds the prompt's logprobs from its `meta_info`.
    fn openai_logprobs(
        &self,
        echo_meta: Option<&GenerateMetaInfo>,
        output: &[LogprobEntry],
        output_top: &[NullableTopLogprobs],
    ) -> Value {
        let input = echo_meta
            .and_then(|meta| meta.input_token_logprobs.as_ref())
            .map(|p| p.entries.as_slice());
        let input_top = echo_meta.map(|meta| meta.input_top_logprobs.as_slice());
        let mut text_offset = Vec::new();
        let mut token_logprobs = Vec::new();
        let mut tokens = Vec::new();
        let mut top_logprobs = Vec::new();
        for list in [input, Some(output)].into_iter().flatten() {
            for triple in list {
                tokens.push(json!(self.token_text(triple)));
                token_logprobs.push(triple.logprob);
                text_offset.push(json!(-1));
            }
        }
        for list in [input_top, Some(output_top)].into_iter().flatten() {
            for position in list {
                top_logprobs.push(match position.row.as_ref() {
                    Some(row) => Value::Object(
                        row.entries
                            .iter()
                            .map(|t| (self.token_text(t), json!(t.logprob)))
                            .collect(),
                    ),
                    None => Value::Null,
                });
            }
        }
        json!({
            "text_offset": text_offset,
            "token_logprobs": token_logprobs,
            "tokens": tokens,
            "top_logprobs": top_logprobs,
        })
    }

    /// `_lossless_token_text`: a fragment of a multi-byte character, shown as
    /// U+FFFD by the engine, is rendered as latin-1 so its bytes round-trip.
    fn token_text(&self, triple: &LogprobEntry) -> String {
        let text = triple.text.as_deref();
        if let Some(text) = text
            && !text.contains('\u{FFFD}')
        {
            return text.to_owned();
        }
        let fallback = text.unwrap_or_default().to_owned();
        let bytes = u32::try_from(triple.token_id)
            .ok()
            .and_then(|id| self.tokenizer.as_ref()?.byte_level_bytes(id));
        match bytes {
            Some(bytes) if std::str::from_utf8(&bytes).is_err() => {
                bytes.into_iter().map(char::from).collect()
            }
            _ => fallback,
        }
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    /// An `n` outside Python's `[1, OPENAI_MAX_N]` goes to the engine, whose
    /// request model refuses it.
    #[test]
    fn n_outside_python_bounds_goes_to_the_engine() {
        let lower = |n: i64| {
            let body = serde_json::to_vec(&json!({"model": "m", "prompt": "hi", "n": n})).unwrap();
            let settings = OpenAiSettings::default();
            lower_completion(&body, &OpenAiHeaders::default(), &settings, None).err()
        };
        assert!(lower(128).is_none());
        for n in [0, 129, i64::MAX] {
            assert_eq!(
                lower(n).map(|reason| reason.0),
                Some("invalid_request"),
                "n={n}"
            );
        }
    }

    /// A zero-token choice reports `"token_ids": []` unary and streamed, as Python does.
    #[test]
    fn zero_token_choice_reports_empty_token_ids() {
        let frame = || -> GenerateResponse {
            serde_json::from_value(json!({
                "text": "",
                "output_ids": [],
                "meta_info": {
                    "id": "r",
                    "finish_reason": {"type": "length", "length": 0},
                    "prompt_tokens": 2,
                    "completion_tokens": 0,
                },
            }))
            .unwrap()
        };
        let responder = |stream: bool| {
            let body = json!({"prompt": [1, 2], "return_token_ids": true, "stream": stream});
            let body = serde_json::to_vec(&body).unwrap();
            let settings = OpenAiSettings::default();
            lower_completion(&body, &OpenAiHeaders::default(), &settings, None)
                .unwrap()
                .1
        };

        let reply = responder(false).unary(vec![frame()]).expect("unary reply");
        let unary: Value = serde_json::from_str(&reply.body).unwrap();
        assert_eq!(unary["choices"][0]["token_ids"], json!([]), "{unary}");

        let events = responder(true).stream_data(Ok(frame())).unwrap();
        let chunk: Value = serde_json::from_str(events[0].strip_prefix("data: ").unwrap()).unwrap();
        assert_eq!(chunk["choices"][0]["token_ids"], json!([]), "{chunk}");
    }

    /// An explicit `include_usage` overrides `--stream-response-default-include-usage`;
    /// only an unset one falls back to it, as in Python's `should_include_usage`.
    #[test]
    fn explicit_include_usage_overrides_the_server_default() {
        let frame: GenerateResponse = serde_json::from_value(json!({
            "text": "a",
            "output_ids": [7],
            "meta_info": {
                "id": "r",
                "finish_reason": {"type": "length", "length": 1},
                "prompt_tokens": 2,
                "completion_tokens": 1,
            },
        }))
        .unwrap();
        let settings = OpenAiSettings {
            stream_response_default_include_usage: true,
            ..Default::default()
        };
        let sends_usage = |stream_options: Value| {
            let body = json!({"prompt": "hi", "stream": true, "stream_options": stream_options});
            let body = serde_json::to_vec(&body).unwrap();
            let mut responder = lower_completion(&body, &OpenAiHeaders::default(), &settings, None)
                .unwrap()
                .1;
            responder.stream_data(Ok(frame.clone())).unwrap();
            responder
                .stream_end()
                .iter()
                .any(|event| event.contains("\"usage\""))
        };
        assert!(!sends_usage(json!({"include_usage": false})));
        assert!(sends_usage(json!({"include_usage": true})));
        assert!(sends_usage(json!({"include_usage": null})));
        assert!(sends_usage(json!({})));
        assert!(sends_usage(Value::Null));
    }
}
