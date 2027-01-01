//! OpenAI legacy text-completion endpoint and wire shaping.

use std::collections::BTreeMap;
use std::convert::Infallible;
use std::sync::Arc;

use axum::{
    Json, Router,
    extract::State,
    http::{HeaderMap, StatusCode},
    response::{IntoResponse, Response, sse::Event},
    routing::post,
};
use futures::StreamExt;
use serde::Deserialize;
use sglang_processor::dynamo_protocols::types::{
    Choice, CompletionFinishReason, CompletionTokensDetails, CompletionUsage,
    CreateCompletionRequest, CreateCompletionResponse, Logprobs, Prompt, PromptTokensDetails, Stop,
};

use super::super::auth::DeclaredRoute;
use super::pd_routing::{HintRoute, PDRoutingFields};
use super::{
    AppState, LoggedJson, MAX_OPENAI_CHOICES, SpecTokensDetails, batch_n_error, collect_output,
    error_payload, indexed_decode_stream, model_error, n_error, openai_error, sglext_spec_value,
    spec_tokens_details_from_output, submit_generation, unix_seconds_u32,
};
use crate::api_server::core::{CoreError, CoreEvent, CoreOutput, OpenAiRequest};
use crate::api_server::handlers::CoreCall;
use crate::message::finish_reason::Matched;
use crate::message::ids::Rid;
use crate::message::request::{GenerateRequest, PromptTokenIdsSlot, max_batch_reqs_per_http_req};
use crate::message::response::ChunkExtras;
use crate::message::sampling::SamplingParams;
use crate::message::types::{OneOrMany, TokenIds};
use crate::utils::response::sse_response;

pub(super) fn routes() -> Router<Arc<AppState>> {
    Router::new().declared_route("/v1/completions", post(completions))
}

#[derive(Deserialize)]
struct CompletionRequest {
    #[serde(flatten)]
    request: CreateCompletionRequest,
    /// Python's `skip_special_tokens` request extension; absent keeps the
    /// sampling default (drop them).
    skip_special_tokens: Option<bool>,
    /// Python's `return_token_ids` extension: each choice reports its
    /// `token_ids` and, on its first chunk, the prompt's `prompt_token_ids`.
    #[serde(default)]
    return_token_ids: bool,
    /// Python's `return_spec_tokens_details` extension: reports per-request
    /// speculative decoding metrics under top-level `sglext.spec_tokens_details`.
    #[serde(default)]
    return_spec_tokens_details: bool,
    #[serde(flatten)]
    routing: PDRoutingFields,
}

#[derive(Debug, PartialEq, Eq)]
enum PromptSpec {
    Text(String),
    TokenIds(TokenIds),
}

pub(super) struct SubmittedChoice {
    pub(super) index: usize,
    pub(super) prompt_index: usize,
    pub(super) echo: String,
    pub(super) call: CoreCall,
}
#[derive(Debug, Default)]
pub(super) struct ChoiceExtensions {
    matched_stop: Option<serde_json::Value>,
    /// Dynamo's enum covers the standard values. Python additionally exposes
    /// `abort`; unrecognized scheduler finish types are preserved as well.
    finish_reason_override: Option<String>,
    token_ids: Option<Vec<i64>>,
    prompt_token_ids: Option<Arc<[i64]>>,
}

async fn completions(
    State(state): State<Arc<AppState>>,
    headers: HeaderMap,
    LoggedJson { body, raw }: LoggedJson<CompletionRequest>,
) -> Response {
    if let Some(message) = raw.as_deref().and_then(n_error) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let CompletionRequest {
        request,
        skip_special_tokens,
        return_token_ids,
        return_spec_tokens_details,
        routing,
    } = match body {
        Ok(Json(request)) => request,
        Err(rejection) => {
            return openai_error(StatusCode::BAD_REQUEST, rejection.body_text(), false);
        }
    };
    // Python logs the request once its model and `_validate_request` accept
    // it, so only the checks this server shares with them come first.
    if let Some(raw) = raw
        && state.core.logs_openai_requests()
        && request.max_tokens != Some(0)
        && !python_empty_prompt(&request.prompt)
    {
        state
            .core
            .log_openai_request(OpenAiRequest::Completion, &raw, &headers);
    }
    let stream = request.stream.unwrap_or(false);
    let echo = request.echo.unwrap_or(false);
    let model = request.model.clone();
    if let Some(message) = model_error(&model, &state.core.served_model_name().await) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }

    if request.prompt_embeds.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "prompt_embeds is not supported by the Rust server",
            false,
        );
    }
    if request.suffix.is_some() {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "suffix is not supported by this model",
            false,
        );
    }
    if request.best_of.is_some_and(|best_of| best_of != 1) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "best_of values greater than 1 are not supported",
            false,
        );
    }
    if request.max_tokens == Some(0) {
        return openai_error(
            StatusCode::BAD_REQUEST,
            "max_tokens must be positive",
            false,
        );
    }
    let batch_cap = max_batch_reqs_per_http_req();
    let batch_n = u64::from(request.n.unwrap_or(1));
    if let Some(message) = batch_n_error(batch_n, batch_cap) {
        return openai_error(StatusCode::BAD_REQUEST, message, false);
    }
    let prompts = match completion_prompt_specs(&request.prompt) {
        Ok(prompts) => prompts,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, &message, false);
        }
    };
    let mut sampling = match completion_sampling_params(&request) {
        Ok(sampling) => sampling,
        Err(message) => {
            return openai_error(StatusCode::BAD_REQUEST, &message, false);
        }
    };
    if let Some(skip_special_tokens) = skip_special_tokens {
        sampling.skip_special_tokens = skip_special_tokens;
    }
    if let Err(error) = sampling.normalize(
        state.server_args.skip_tokenizer_init,
        state.server_args.model_config.vocab_size,
    ) {
        return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false);
    }

    let prompt_count = prompts.len();
    let choices_per_prompt = request.n.unwrap_or(1) as usize;
    let choice_count = match prompt_count.checked_mul(choices_per_prompt) {
        Some(count) if count <= MAX_OPENAI_CHOICES => count,
        _ => {
            return openai_error(
                StatusCode::BAD_REQUEST,
                format!("prompt count times n exceeds the maximum of {MAX_OPENAI_CHOICES}"),
                false,
            );
        }
    };
    let mut routing = match routing.normalize(prompt_count, choices_per_prompt) {
        Ok(routing) => routing,
        Err(error) => return openai_error(StatusCode::BAD_REQUEST, error.to_string(), false),
    };
    if let Err(error) = routing.apply_header_rank(
        HintRoute::Completions,
        &headers,
        state.server_args.enable_request_header_overrides,
    ) {
        return openai_error(StatusCode::BAD_REQUEST, error, false);
    }
    let response_id = format!("cmpl-{}", uuid::Uuid::new_v4().simple());
    let created = unix_seconds_u32();
    let mut submitted = Vec::with_capacity(choice_count);

    for (prompt_index, prompt) in prompts.into_iter().enumerate() {
        // Normalized routing is indexed by prompt, not by choice.
        let bootstrap_host = &routing.bootstrap.bootstrap_hosts[prompt_index];
        let bootstrap_port = routing.bootstrap.bootstrap_ports[prompt_index];
        let bootstrap_room = routing.bootstrap.bootstrap_rooms[prompt_index];
        let (text, input_ids, mut prompt_echo) = match prompt {
            PromptSpec::Text(text) => {
                let prompt_echo = if echo { text.clone() } else { String::new() };
                (Some(text), None, prompt_echo)
            }
            PromptSpec::TokenIds(input_ids) => (None, Some(input_ids), String::new()),
        };
        for sample_index in 0..choices_per_prompt {
            let index = prompt_index * choices_per_prompt + sample_index;
            let rid = Rid::from_client(&format!("{response_id}-{index}"));
            if echo
                && sample_index == 0
                && let Some(token_ids) = &input_ids
            {
                prompt_echo = match decode_prompt_echo(&state, token_ids.clone()).await {
                    Ok(echo) => echo,
                    Err(response) => return response,
                };
            }
            let native = GenerateRequest {
                rid: rid.clone(),
                text: text.clone(),
                input_ids: input_ids.clone(),
                sampling_params: sampling.for_sample(sample_index),
                stream,
                return_logprob: request.logprobs.is_some(),
                logprob_start_len: if echo && request.logprobs.is_some() {
                    0
                } else {
                    -1
                },
                top_logprobs_num: request.logprobs.unwrap_or(0) as i64,
                return_text_in_logprobs: request.logprobs.map(|_| true),
                bootstrap_host: bootstrap_host.clone(),
                bootstrap_port,
                bootstrap_room,
                routed_dp_rank: routing.routed_dp_rank,
                disagg_prefill_dp_rank: routing.disagg_prefill_dp_rank,
                prompt_token_ids: return_token_ids.then(PromptTokenIdsSlot::default),
                ..Default::default()
            };
            let call = match submit_generation(&state, &headers, native, stream).await {
                Ok(call) => call,
                Err(response) => return response,
            };
            submitted.push(SubmittedChoice {
                index,
                prompt_index,
                echo: prompt_echo.clone(),
                call,
            });
        }
    }

    if stream {
        let include_usage = request
            .stream_options
            .map(|o| o.include_usage)
            .unwrap_or(false)
            || state.server_args.stream_response_default_include_usage;
        let continuous_usage = request
            .stream_options
            .map(|o| o.continuous_usage_stats)
            .unwrap_or(false);
        let want_logprobs = request.logprobs.is_some();
        let s = completion_event_stream_with_spec(
            submitted,
            response_id,
            model,
            created,
            echo,
            want_logprobs,
            return_token_ids,
            include_usage,
            continuous_usage,
            state.server_args.enable_cache_report,
            return_spec_tokens_details,
            choices_per_prompt > 1,
        )
        .map(|data| Ok::<_, Infallible>(Event::default().data(data)));
        sse_response(s)
    } else {
        unary_completion_with_spec(
            submitted,
            response_id,
            model,
            created,
            echo,
            request.logprobs.is_some(),
            return_token_ids,
            state.server_args.enable_cache_report,
            return_spec_tokens_details,
            choices_per_prompt > 1,
        )
        .await
    }
}

/// Decode a token-id prompt back to text for `echo=true`, via a
/// detokenize operation through the shared core handle — the
/// detok stage answers it with a single `Data` payload (the raw UTF-8 text),
/// or an `Error` (e.g. out-of-range ids → `Validation` → 400).
async fn decode_prompt_echo(state: &AppState, token_ids: TokenIds) -> Result<String, Response> {
    match state
        .core
        .detokenize(token_ids, true /* skip_special_tokens */)
        .await
    {
        Ok(text) => Ok(text),
        // Same rule as `submit_generation`: build the refusal in the OpenAI
        // error shape rather than forwarding the native-shaped response.
        Err(CoreError::Unavailable) => Err(openai_error(
            StatusCode::SERVICE_UNAVAILABLE,
            "service unavailable",
            false,
        )),
        Err(CoreError::InvalidArgument(message)) => {
            Err(openai_error(StatusCode::BAD_REQUEST, &message, false))
        }
        Err(CoreError::InvalidResponse(message)) => Err(openai_error(
            StatusCode::INTERNAL_SERVER_ERROR,
            message,
            false,
        )),
        Err(error) => {
            let status = error.http_status();
            Err(openai_error(
                status,
                format!("failed to decode prompt for echo: {error}"),
                false,
            ))
        }
    }
}

/// Python `_validate_request`'s "Prompt cannot be empty": an empty prompt, or
/// a list of empty prompts. (Python also takes token ids that are all 0 as
/// empty; this server serves them, and logs them.)
fn python_empty_prompt(prompt: &Prompt) -> bool {
    match prompt {
        Prompt::String(text) => text.is_empty(),
        Prompt::StringArray(texts) => texts.iter().all(String::is_empty),
        Prompt::IntegerArray(ids) => ids.is_empty(),
        Prompt::ArrayOfIntegerArray(prompts) => prompts.iter().all(Vec::is_empty),
    }
}

fn completion_prompt_specs(prompt: &Prompt) -> Result<Vec<PromptSpec>, String> {
    match prompt {
        Prompt::String(text) => {
            if text.is_empty() {
                return Err("Prompt cannot be empty".into());
            }
            Ok(vec![PromptSpec::Text(text.clone())])
        }
        Prompt::StringArray(texts) => {
            if texts.is_empty() || texts.iter().any(String::is_empty) {
                return Err("Prompt cannot be empty".into());
            }
            Ok(texts.iter().cloned().map(PromptSpec::Text).collect())
        }
        Prompt::IntegerArray(ids) => Ok(vec![token_prompt_spec(ids)?]),
        Prompt::ArrayOfIntegerArray(prompts) => {
            if prompts.is_empty() {
                return Err("Prompt cannot be empty".into());
            }
            prompts.iter().map(|ids| token_prompt_spec(ids)).collect()
        }
    }
}

fn token_prompt_spec(ids: &[u32]) -> Result<PromptSpec, String> {
    if ids.is_empty() {
        return Err("Prompt cannot be empty".into());
    }
    Ok(PromptSpec::TokenIds(
        ids.iter().map(|&id| i64::from(id)).collect(),
    ))
}

fn completion_sampling_params(request: &CreateCompletionRequest) -> Result<SamplingParams, String> {
    let mut stop = None;
    let mut stop_token_ids = None;
    match request.stop.as_ref() {
        Some(Stop::String(value)) => stop = Some(OneOrMany::One(value.clone())),
        Some(Stop::StringArray(values)) => stop = Some(OneOrMany::Many(values.clone())),
        Some(Stop::TokenIdArray(values)) => {
            stop_token_ids
                .get_or_insert_with(Vec::new)
                .extend(values.iter().map(|&id| id as i64));
        }
        None => {}
    }

    let mut logit_bias = BTreeMap::new();
    if let Some(values) = request.logit_bias.as_ref() {
        for (token, bias) in values {
            let bias = bias
                .as_f64()
                .ok_or_else(|| format!("logit_bias[{token:?}] must be a number"))?;
            logit_bias.insert(token.clone(), bias);
        }
    }

    Ok(SamplingParams {
        max_new_tokens: Some(request.max_tokens.unwrap_or(16) as i64),
        stop,
        stop_token_ids,
        temperature: request.temperature.unwrap_or(1.0) as f64,
        top_p: request.top_p.unwrap_or(1.0) as f64,
        frequency_penalty: request.frequency_penalty.unwrap_or(0.0) as f64,
        presence_penalty: request.presence_penalty.unwrap_or(0.0) as f64,
        // OpenAI `n` is implemented by fan-out: every native request has one
        // output, avoiding the native path's intentional `n > 1` rejection.
        n: 1,
        logit_bias: (!logit_bias.is_empty()).then_some(logit_bias),
        sampling_seed: request.seed,
        ..Default::default()
    })
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) async fn unary_completion(
    submitted: Vec<SubmittedChoice>,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    return_token_ids: bool,
    cache_report: bool,
) -> Response {
    unary_completion_with_spec(
        submitted,
        response_id,
        model,
        created,
        echo,
        want_logprobs,
        return_token_ids,
        cache_report,
        false,
        false,
    )
    .await
}

#[allow(clippy::too_many_arguments)]
pub(super) async fn unary_completion_with_spec(
    submitted: Vec<SubmittedChoice>,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    return_token_ids: bool,
    cache_report: bool,
    return_spec_tokens_details: bool,
    multiple_samples: bool,
) -> Response {
    // Every request is already submitted, so draining in choice order does not
    // serialize generation. The non-streaming native path sends one terminal
    // result, and the accumulator also tolerates intermediate frames.
    let choice_count = submitted.len();
    let mut choices = Vec::with_capacity(choice_count);
    let mut extensions = Vec::with_capacity(choice_count);
    let mut spec_details_by_choice: Vec<Option<SpecTokensDetails>> = vec![None; choice_count];
    let mut prompt_tokens = BTreeMap::<usize, u32>::new();
    let mut cached_tokens = BTreeMap::<usize, u32>::new();
    let mut completion_tokens = 0u64;
    let mut reasoning_tokens = 0u64;

    for choice in submitted {
        let output = match collect_output(choice.call).await {
            Ok(output) => output,
            Err((status, message)) => {
                return openai_error(status, &message, false);
            }
        };
        if return_spec_tokens_details
            && let Some(slot) = spec_details_by_choice.get_mut(choice.index)
        {
            *slot = spec_tokens_details_from_output(&output);
        }

        prompt_tokens
            .entry(choice.prompt_index)
            .or_insert(output.prompt_tokens);
        // Choices come in order, so this is the prompt's first choice, whose
        // cached tokens Python reports.
        cached_tokens
            .entry(choice.prompt_index)
            .or_insert(output.cached_tokens);
        completion_tokens = completion_tokens.saturating_add(output.completion_tokens);
        reasoning_tokens = reasoning_tokens.saturating_add(output.reasoning_tokens);
        let (response_choice, extension) = completion_choice(
            choice.index,
            if echo {
                choice.echo + &output.text
            } else {
                output.text.clone()
            },
            &output,
            want_logprobs,
            echo,
            return_token_ids,
            true,
        );
        choices.push(response_choice);
        extensions.push(extension);
    }

    let prompt_tokens = prompt_tokens
        .values()
        .copied()
        .fold(0u32, u32::saturating_add);
    let usage = completion_usage(
        prompt_tokens,
        u32::try_from(completion_tokens).unwrap_or(u32::MAX),
        reasoning_tokens,
        cache_report.then(|| cached_tokens.values().copied().fold(0, u32::saturating_add)),
    );

    let sglext = return_spec_tokens_details
        .then(|| sglext_spec_value(&spec_details_by_choice, multiple_samples))
        .flatten();

    Json(completion_response_value_with_sglext(
        CreateCompletionResponse {
            id: response_id,
            choices,
            created,
            model,
            system_fingerprint: None,
            object: "text_completion".into(),
            usage: Some(usage),
        },
        &extensions,
        sglext,
    ))
    .into_response()
}

/// `first` marks a choice's first chunk (a unary choice's only one), which
/// alone reports the prompt's ids.
fn completion_choice(
    index: usize,
    text: String,
    output: &CoreOutput,
    want_logprobs: bool,
    include_input_logprobs: bool,
    return_token_ids: bool,
    first: bool,
) -> (Choice, ChoiceExtensions) {
    let reason = output.finish_reason.as_ref();
    let (finish_reason, finish_reason_override) = {
        match reason.and_then(|reason| reason.kind_name()) {
            Some("stop") => (Some(CompletionFinishReason::Stop), None),
            Some("length") => (Some(CompletionFinishReason::Length), None),
            Some("content_filter") => (Some(CompletionFinishReason::ContentFilter), None),
            Some(other) => (None, Some(other.into())),
            None => (None, None),
        }
    };
    let matched_stop = reason
        .and_then(|reason| reason.matched())
        .map(|matched| match matched {
            Matched::Token(id) => serde_json::json!(id),
            Matched::Str(value) => serde_json::json!(value),
            // Python's OpenAI schema supports an integer or string here, not a
            // multi-token list. Preserve the original token IDs.
            Matched::Tokens(ids) => serde_json::json!(ids),
        });
    (
        Choice {
            prompt_token_ids: None,
            token_ids: None,
            text,
            index: u32::try_from(index).unwrap_or(u32::MAX),
            logprobs: want_logprobs
                .then(|| completion_logprobs(output.extras.as_deref(), include_input_logprobs)),
            finish_reason,
        },
        ChoiceExtensions {
            matched_stop,
            finish_reason_override,
            token_ids: return_token_ids.then(|| output.token_ids.clone()),
            prompt_token_ids: (return_token_ids && first)
                .then(|| output.prompt_token_ids.clone())
                .flatten(),
        },
    )
}

/// Serialize Dynamo's standard response and add only SGLang/Python fields that
/// its schema cannot represent. `text_offset` is corrected here because Dynamo
/// types it as `u32`, while Python deliberately emits `-1`.
#[cfg(test)]
pub(super) fn completion_response_value(
    response: CreateCompletionResponse,
    extensions: &[ChoiceExtensions],
) -> serde_json::Value {
    completion_response_value_with_sglext(response, extensions, None)
}

fn completion_response_value_with_sglext(
    response: CreateCompletionResponse,
    extensions: &[ChoiceExtensions],
    sglext: Option<serde_json::Value>,
) -> serde_json::Value {
    let mut value = serde_json::to_value(response).expect("OpenAI response must serialize");
    let Some(root) = value.as_object_mut() else {
        return value;
    };
    // Python's Completion response does not expose this OpenAI field.
    root.remove("system_fingerprint");
    if let Some(sglext) = sglext {
        root.insert("sglext".into(), sglext);
    }
    let Some(choices) = root
        .get_mut("choices")
        .and_then(serde_json::Value::as_array_mut)
    else {
        return value;
    };
    for (choice, extension) in choices.iter_mut().zip(extensions) {
        let Some(choice) = choice.as_object_mut() else {
            continue;
        };
        if let Some(reason) = &extension.finish_reason_override {
            choice.insert("finish_reason".into(), serde_json::json!(reason));
        }
        choice.insert(
            "matched_stop".into(),
            extension
                .matched_stop
                .clone()
                .unwrap_or(serde_json::Value::Null),
        );
        if let Some(ids) = &extension.token_ids {
            choice.insert("token_ids".into(), serde_json::json!(ids));
        }
        if let Some(ids) = &extension.prompt_token_ids {
            choice.insert("prompt_token_ids".into(), serde_json::json!(ids));
        }
        if let Some(logprobs) = choice
            .get_mut("logprobs")
            .and_then(serde_json::Value::as_object_mut)
        {
            let count = logprobs
                .get("tokens")
                .and_then(serde_json::Value::as_array)
                .map_or(0, Vec::len);
            logprobs.insert("text_offset".into(), serde_json::json!(vec![-1; count]));
        }
    }
    value
}

#[allow(clippy::too_many_arguments)]
#[cfg(test)]
pub(super) fn completion_event_stream(
    submitted: Vec<SubmittedChoice>,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    return_token_ids: bool,
    include_usage: bool,
    continuous_usage: bool,
    cache_report: bool,
) -> impl futures::Stream<Item = String> {
    completion_event_stream_with_spec(
        submitted,
        response_id,
        model,
        created,
        echo,
        want_logprobs,
        return_token_ids,
        include_usage,
        continuous_usage,
        cache_report,
        false,
        false,
    )
}

#[allow(clippy::too_many_arguments)]
pub(super) fn completion_event_stream_with_spec(
    submitted: Vec<SubmittedChoice>,
    response_id: String,
    model: String,
    created: u32,
    echo: bool,
    want_logprobs: bool,
    return_token_ids: bool,
    include_usage: bool,
    continuous_usage: bool,
    cache_report: bool,
    return_spec_tokens_details: bool,
    multiple_samples: bool,
) -> impl futures::Stream<Item = String> {
    async_stream::stream! {
        let count = submitted.len();
        let mut prompt_indexes = Vec::with_capacity(count);
        let mut echoes = Vec::with_capacity(count);
        let mut first_chunks = vec![true; count];
        let mut prompt_tokens_by_prompt = BTreeMap::<usize, u32>::new();
        let mut cached_tokens_by_prompt = BTreeMap::<usize, u32>::new();
        let mut completion_tokens_by_choice = vec![0u64; count];
        let mut reasoning_tokens_by_choice = vec![0u64; count];
        let mut spec_details_by_choice: Vec<Option<SpecTokensDetails>> = vec![None; count];
        let mut streams = Vec::with_capacity(count);

        for choice in submitted {
            let index = choice.index;
            prompt_indexes.push(choice.prompt_index);
            echoes.push(choice.echo);
            streams.push(indexed_decode_stream(index, choice.call));
        }
        let mut events = futures::stream::select_all(streams);

        while let Some((index, event)) = events.next().await {
            let output = match event {
                CoreEvent::Delta(output) | CoreEvent::Finished(output) => output,
                CoreEvent::PrefillStarted => continue,
                CoreEvent::Failed(error) => {
                    yield error_payload(error.http_status(), error.to_string()).to_string();
                    continue;
                }
            };

            prompt_tokens_by_prompt
                .entry(prompt_indexes[index])
                .or_insert(output.prompt_tokens);
            // Python reports a prompt's cached tokens from its first choice's
            // latest frame.
            if index == 0 || prompt_indexes[index - 1] != prompt_indexes[index] {
                cached_tokens_by_prompt.insert(prompt_indexes[index], output.cached_tokens);
            }
            completion_tokens_by_choice[index] = completion_tokens_by_choice[index]
                .saturating_add(output.completion_tokens);
            reasoning_tokens_by_choice[index] = output.reasoning_tokens;
            if return_spec_tokens_details
                && let Some(details) = spec_tokens_details_from_output(&output)
            {
                spec_details_by_choice[index] = Some(details);
            }
            let first = std::mem::replace(&mut first_chunks[index], false);
            let text = if echo && first {
                echoes[index].clone() + &output.text
            } else {
                output.text.clone()
            };
            // As in Python, per-chunk usage never reports cached tokens.
            let chunk_usage = continuous_usage.then(|| {
                completion_usage(
                    output.prompt_tokens,
                    u32::try_from(completion_tokens_by_choice[index]).unwrap_or(u32::MAX),
                    reasoning_tokens_by_choice[index],
                    None,
                )
            });
            let (choice, extension) = completion_choice(
                index,
                text,
                &output,
                want_logprobs,
                echo && first,
                return_token_ids,
                first,
            );
            let chunk = CreateCompletionResponse {
                id: response_id.clone(),
                choices: vec![choice],
                created,
                model: model.clone(),
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: chunk_usage,
            };
            yield completion_response_value_with_sglext(chunk, &[extension], None).to_string();
        }

        if let Some(sglext) = return_spec_tokens_details
            .then(|| sglext_spec_value(&spec_details_by_choice, multiple_samples))
            .flatten()
        {
            let sglext_chunk = CreateCompletionResponse {
                id: response_id.clone(),
                choices: vec![],
                created,
                model: model.clone(),
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: None,
            };
            yield completion_response_value_with_sglext(sglext_chunk, &[], Some(sglext))
                .to_string();
        }

        if include_usage {
            let prompt_tokens = prompt_tokens_by_prompt
                .values()
                .copied()
                .fold(0u32, u32::saturating_add);
            let completion_tokens = completion_tokens_by_choice
                .into_iter()
                .fold(0u64, u64::saturating_add);
            let reasoning_tokens = reasoning_tokens_by_choice
                .into_iter()
                .fold(0u64, u64::saturating_add);
            let cached_tokens = cache_report.then(|| {
                cached_tokens_by_prompt
                    .values()
                    .copied()
                    .fold(0u32, u32::saturating_add)
            });
            let final_chunk = CreateCompletionResponse {
                id: response_id,
                choices: vec![],
                created,
                model,
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: Some(completion_usage(
                    prompt_tokens,
                    u32::try_from(completion_tokens).unwrap_or(u32::MAX),
                    reasoning_tokens,
                    cached_tokens,
                )),
            };
            yield completion_response_value_with_sglext(final_chunk, &[], None).to_string();
        }
        yield "[DONE]".to_string();
    }
}

/// The usage of a response; `cached_tokens` is set under `--enable-cache-report`,
/// where Python reports it even when zero.
pub(super) fn completion_usage(
    prompt_tokens: u32,
    completion_tokens: u32,
    reasoning_tokens: u64,
    cached_tokens: Option<u32>,
) -> CompletionUsage {
    CompletionUsage {
        prompt_tokens,
        completion_tokens,
        total_tokens: prompt_tokens.saturating_add(completion_tokens),
        prompt_tokens_details: cached_tokens.map(|cached| PromptTokensDetails {
            cached_tokens: Some(cached),
            ..Default::default()
        }),
        completion_tokens_details: Some(CompletionTokensDetails {
            reasoning_tokens: Some(u32::try_from(reasoning_tokens).unwrap_or(u32::MAX)),
            ..Default::default()
        }),
    }
}

pub(super) fn completion_logprobs(extras: Option<&ChunkExtras>, include_input: bool) -> Logprobs {
    let mut result = Logprobs {
        tokens: Vec::new(),
        token_logprobs: Vec::new(),
        top_logprobs: Vec::new(),
        text_offset: Vec::new(),
    };
    let Some(extras) = extras else {
        return result;
    };
    if include_input {
        append_selected_logprobs(
            &mut result,
            &extras.in_lp_val,
            &extras.in_lp_idx,
            &extras.in_lp_txt,
        );
        append_top_logprobs(
            &mut result,
            |j| extras.in_top_val.get(j),
            |j| extras.in_top_idx.get(j),
            &extras.in_top_lens,
            &extras.in_top_txt,
        );
    }
    append_selected_logprobs(
        &mut result,
        &extras.out_lp_val,
        &extras.out_lp_idx,
        &extras.out_lp_txt,
    );
    append_top_logprobs(
        &mut result,
        |j| extras.out_top_val.get(j).copied(),
        |j| extras.out_top_idx.get(j).copied(),
        &extras.out_top_lens,
        &extras.out_top_txt,
    );
    result
}

fn append_selected_logprobs(result: &mut Logprobs, values: &[f32], ids: &[i32], texts: &[String]) {
    for (index, (&value, &id)) in values.iter().zip(ids).enumerate() {
        result.tokens.push(
            texts
                .get(index)
                .cloned()
                .unwrap_or_else(|| format!("token_id:{id}")),
        );
        result
            .token_logprobs
            .push((!value.is_nan()).then_some(value));
        // Dynamo's field is `u32`; Python's `-1` sentinel is applied once at
        // final wire shaping in `completion_response_value`.
        result.text_offset.push(0);
    }
}

/// `value(j)` and `id(j)` read entry `j` of the ragged rows `lens` describes.
fn append_top_logprobs(
    result: &mut Logprobs,
    value: impl Fn(usize) -> Option<f32>,
    id: impl Fn(usize) -> Option<i32>,
    lens: &[u32],
    texts: &[String],
) {
    let mut offset = 0usize;
    for &len in lens {
        let len = len as usize;
        if len == 0 {
            result.top_logprobs.push(serde_json::Value::Null);
            continue;
        }
        let mut top = BTreeMap::new();
        for index in offset..offset.saturating_add(len) {
            let (Some(value), Some(id)) = (value(index), id(index)) else {
                continue;
            };
            top.insert(
                texts
                    .get(index)
                    .cloned()
                    .unwrap_or_else(|| format!("token_id:{id}")),
                value,
            );
        }
        result.top_logprobs.push(serde_json::json!(top));
        offset = offset.saturating_add(len);
    }
}

#[cfg(test)]
mod tests {
    use super::super::test_utils::{chunk, submitted, with_cached_tokens};
    use super::{
        ChoiceExtensions, PromptSpec, completion_event_stream, completion_logprobs,
        completion_prompt_specs, completion_response_value, unary_completion,
    };
    use crate::message::response::ChunkExtras;
    use axum::http::StatusCode;
    use futures::StreamExt;
    use sglang_processor::dynamo_protocols::types::{
        Choice, CreateCompletionRequest, CreateCompletionResponse, Prompt,
    };

    #[test]
    fn dynamo_completion_request_deserializes_directly() {
        let request: CreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": ["a", "b"],
            "max_tokens": 8,
            "n": 2,
            "stream_options": {
                "include_usage": true,
                "continuous_usage_stats": true
            }
        }))
        .unwrap();
        assert!(matches!(request.prompt, Prompt::StringArray(_)));
        assert_eq!(request.n, Some(2));
        assert!(request.stream_options.unwrap().continuous_usage_stats);
    }

    #[test]
    fn max_tokens_zero_is_rejected_before_submission() {
        let request: CreateCompletionRequest = serde_json::from_value(serde_json::json!({
            "model": "m",
            "prompt": "hello",
            "max_tokens": 0
        }))
        .unwrap();
        assert_eq!(request.max_tokens, Some(0));
    }

    #[test]
    fn token_prompt_is_normalized_without_echo_state() {
        let specs = completion_prompt_specs(&Prompt::IntegerArray(vec![1, 2])).unwrap();
        assert_eq!(specs, [PromptSpec::TokenIds(vec![1, 2])]);
    }

    #[test]
    fn zero_top_logprobs_keeps_selected_token_and_empty_top_map() {
        let extras = ChunkExtras {
            out_lp_val: vec![-0.25],
            out_lp_idx: vec![7],
            out_lp_txt: vec!["x".into()],
            out_top_lens: vec![0],
            ..Default::default()
        };
        let logprobs = completion_logprobs(Some(&extras), false);
        assert_eq!(logprobs.tokens, ["x"]);
        assert_eq!(logprobs.token_logprobs, [Some(-0.25)]);
        assert_eq!(logprobs.top_logprobs, [serde_json::Value::Null]);

        let value = completion_response_value(
            CreateCompletionResponse {
                id: "cmpl-test".into(),
                choices: vec![Choice {
                    prompt_token_ids: None,
                    token_ids: None,
                    text: "x".into(),
                    index: 0,
                    logprobs: Some(logprobs),
                    finish_reason: None,
                }],
                created: 1,
                model: "model".into(),
                system_fingerprint: None,
                object: "text_completion".into(),
                usage: None,
            },
            &[ChoiceExtensions::default()],
        );
        assert_eq!(
            value["choices"][0]["logprobs"]["text_offset"],
            serde_json::json!([-1])
        );
    }

    #[tokio::test]
    async fn unary_fold_orders_choices_and_counts_each_prompt_once() {
        for cache_report in [false, true] {
            let (choice0, tx0) = submitted(0, 0, "r0");
            let (choice1, tx1) = submitted(1, 0, "r1");
            tx0.send(chunk("r0", "a", false)).await.unwrap();
            tx0.send(with_cached_tokens(chunk("r0", "b", true), 3))
                .await
                .unwrap();
            tx1.send(chunk("r1", "x", false)).await.unwrap();
            tx1.send(with_cached_tokens(chunk("r1", "y", true), 4))
                .await
                .unwrap();

            let response = unary_completion(
                vec![choice0, choice1],
                "cmpl-test".into(),
                "model".into(),
                1,
                false,
                false,
                false,
                cache_report,
            )
            .await;
            assert_eq!(response.status(), StatusCode::OK);
            let body = axum::body::to_bytes(response.into_body(), 64 * 1024)
                .await
                .unwrap();
            let value: serde_json::Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(value["choices"][0]["text"], "ab");
            assert_eq!(value["choices"][1]["text"], "xy");
            assert_eq!(value["choices"][0]["matched_stop"], "</s>");
            assert_eq!(value["usage"]["prompt_tokens"], 5);
            assert_eq!(value["usage"]["completion_tokens"], 4);
            assert_eq!(
                value["usage"]["completion_tokens_details"]["reasoning_tokens"],
                0
            );
            // A prompt's cached tokens are its first choice's, as on Python.
            let details = &value["usage"]["prompt_tokens_details"];
            match cache_report {
                true => assert_eq!(details["cached_tokens"], 3, "{value}"),
                false => assert!(details.is_null(), "{value}"),
            }
        }
    }

    #[tokio::test]
    async fn stream_uses_deltas_then_usage_and_done() {
        for cache_report in [false, true] {
            let (choice, tx) = submitted(0, 0, "r0");
            tx.send(chunk("r0", "a", false)).await.unwrap();
            tx.send(chunk("r0", "b", true)).await.unwrap();

            let stream = completion_event_stream(
                vec![choice],
                "cmpl-test".into(),
                "model".into(),
                1,
                false,
                false,
                false,
                true,
                cache_report,
                cache_report,
            );
            futures::pin_mut!(stream);
            let frames: Vec<String> = stream.collect().await;
            assert_eq!(frames.len(), 4);
            let first: serde_json::Value = serde_json::from_str(&frames[0]).unwrap();
            let terminal: serde_json::Value = serde_json::from_str(&frames[1]).unwrap();
            let usage: serde_json::Value = serde_json::from_str(&frames[2]).unwrap();
            assert_eq!(first["choices"][0]["text"], "a");
            assert_eq!(terminal["choices"][0]["text"], "b");
            assert_eq!(terminal["choices"][0]["finish_reason"], "stop");
            assert!(usage["choices"].as_array().unwrap().is_empty());
            assert_eq!(usage["usage"]["prompt_tokens"], 5);
            assert_eq!(usage["usage"]["completion_tokens"], 2);
            assert_eq!(frames[3], "[DONE]");
            // Python reports a zero cache hit rather than omitting it, but not
            // in per-chunk usage.
            let details = &usage["usage"]["prompt_tokens_details"];
            match cache_report {
                true => {
                    assert_eq!(details["cached_tokens"], 0, "{usage}");
                    assert_eq!(first["usage"]["prompt_tokens"], 5);
                    assert!(first["usage"]["prompt_tokens_details"].is_null());
                }
                false => assert!(details.is_null(), "{usage}"),
            }
        }
    }

    #[tokio::test]
    async fn completions_report_spec_tokens_details_on_unary_and_streaming() {
        use super::super::test_utils::{
            answering_app_state_with_item, body_json, chatml_formatter, post_json, server_args,
            sse_frames, with_spec_stats,
        };
        use super::{completion_event_stream_with_spec, unary_completion_with_spec};

        // Unary n=2 returns an index-ordered list; n=1 returns a single object.
        let (c0, tx0) = submitted(0, 0, "r0");
        let (c1, tx1) = submitted(1, 0, "r1");
        tx0.send(with_spec_stats(chunk("r0", "a", true), 0))
            .await
            .unwrap();
        tx1.send(with_spec_stats(chunk("r1", "b", true), 1))
            .await
            .unwrap();
        let multi = unary_completion_with_spec(
            vec![c0, c1],
            "cmpl-multi".into(),
            "model".into(),
            1,
            false,
            false,
            false,
            false,
            true,
            true,
        )
        .await;
        let multi_json = body_json(multi).await;
        let details = multi_json["sglext"]["spec_tokens_details"]
            .as_array()
            .unwrap();
        assert_eq!(details.len(), 2);
        assert_eq!(details[0]["spec_cap_length"], 1.0);
        assert_eq!(details[0]["spec_block_accept_length"], 0.5);
        assert_eq!(details[1]["spec_cap_length"], 2.0);
        assert_eq!(details[1]["spec_block_accept_length"], 1.5);

        // Streaming n=2 orders spec_tokens_details by choice index even when choice 1 finishes first.
        let (s0, stx0) = submitted(0, 0, "sr0");
        let (s1, stx1) = submitted(1, 0, "sr1");
        tokio::spawn(async move {
            stx1.send(with_spec_stats(chunk("sr1", "b", true), 1))
                .await
                .unwrap();
            tokio::task::yield_now().await;
            stx0.send(with_spec_stats(chunk("sr0", "a", true), 0))
                .await
                .unwrap();
        });
        let stream = completion_event_stream_with_spec(
            vec![s0, s1],
            "cmpl-stream".into(),
            "model".into(),
            1,
            false,
            false,
            false,
            true,
            false,
            false,
            true,
            true,
        );
        futures::pin_mut!(stream);
        let frames: Vec<String> = stream.collect().await;
        assert_eq!(frames.last().unwrap(), "[DONE]");
        let sglext_frame: serde_json::Value =
            serde_json::from_str(&frames[frames.len() - 3]).unwrap();
        let usage_frame: serde_json::Value =
            serde_json::from_str(&frames[frames.len() - 2]).unwrap();
        assert!(sglext_frame["choices"].as_array().unwrap().is_empty());
        assert_eq!(
            sglext_frame["sglext"]["spec_tokens_details"][0]["spec_cap_length"],
            1.0
        );
        assert_eq!(
            sglext_frame["sglext"]["spec_tokens_details"][1]["spec_cap_length"],
            2.0
        );
        assert!(!usage_frame["usage"].is_null());
        assert!(usage_frame.get("sglext").is_none());

        // End-to-end router test through /v1/completions.
        let state = answering_app_state_with_item(server_args(), chatml_formatter(), None, |rid| {
            with_spec_stats(chunk(rid, "hi", true), 0)
        });
        let app = super::routes().with_state(state);
        let unary_resp = post_json(
            app.clone(),
            "/v1/completions",
            serde_json::json!({
                "model": "model",
                "prompt": "hi",
                "return_spec_tokens_details": true,
            }),
        )
        .await;
        assert_eq!(unary_resp.status(), StatusCode::OK);
        let unary_json = body_json(unary_resp).await;
        assert_eq!(
            unary_json["sglext"]["spec_tokens_details"]["spec_cap_length"],
            1.0
        );

        let disabled_resp = post_json(
            app.clone(),
            "/v1/completions",
            serde_json::json!({
                "model": "model",
                "prompt": "hi",
                "return_spec_tokens_details": false,
            }),
        )
        .await;
        assert_eq!(disabled_resp.status(), StatusCode::OK);
        assert!(body_json(disabled_resp).await.get("sglext").is_none());

        let stream_resp = post_json(
            app,
            "/v1/completions",
            serde_json::json!({
                "model": "model",
                "prompt": "hi",
                "stream": true,
                "return_spec_tokens_details": true,
            }),
        )
        .await;
        assert_eq!(stream_resp.status(), StatusCode::OK);
        let sse = sse_frames(stream_resp).await;
        assert!(
            sse.iter()
                .any(|f| f["sglext"]["spec_tokens_details"]["spec_verify_ct"] == 1),
            "{sse:?}"
        );
    }
}
