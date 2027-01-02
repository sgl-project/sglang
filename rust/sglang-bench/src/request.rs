//! One request's lifetime: build the body, post it, and read the streamed
//! response into per-token timings.
//!
//! Each request is an independent task, so the response streams are parsed on
//! whichever Tokio worker thread polls them. That is the one structural
//! difference from the Python script, where a single asyncio thread parses
//! every stream and becomes the bottleneck well before the server does.
//!
//! The three wire protocols are read exactly as their Python counterparts in
//! `server_traffic.py` do, including where each one takes its timestamps and how it
//! attributes inter-token latency.

use std::time::Instant;

use bytes::BytesMut;
use futures::StreamExt;
use reqwest::header::HeaderMap;
use serde_json::{Map, Value};
use sglang_api_types::api::v1 as api;
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use tonic::transport::Channel;

use crate::args::Api;
use crate::dataset::{DatasetRow, Prompt};

/// The api.v1 client over one shared channel. Cloning shares the connection.
pub type GrpcClient = SglangServiceClient<Channel>;

/// Read buffer growth hint. The Python client raises aiohttp's read buffer to
/// 10 MB because cumulative `/generate` frames outgrow the 64 KB default under
/// load; reqwest hands us whatever the socket yields, so the only sizing
/// decision left is this crate's line buffer.
const LINE_BUFFER_HINT: usize = 64 * 1024;

#[derive(Clone, Debug, Default)]
pub struct RequestOutput {
    pub generated_text: String,
    pub success: bool,
    /// Seconds from the request's first byte out to its last chunk in.
    pub latency: f64,
    pub ttft: f64,
    /// One entry per generated token after the first.
    pub itl: Vec<f64>,
    /// Prompt length as the server reported it, else the dataset row's.
    pub prompt_len: usize,
    pub error: String,
    pub output_len: usize,
    /// Request start, in seconds from this process's time base. The peak
    /// windows in `metrics` place every request on this one timeline.
    pub start_time: f64,
    /// The dataset row's lengths. The input totals sum these, so one row
    /// counts once even where the server reports its own prompt length.
    pub dataset_prompt_len: usize,
    pub dataset_text_prompt_len: usize,
    pub dataset_vision_prompt_len: usize,
    /// Prompt tokens the server served from its prefix cache, when it reports
    /// them; `None` where it reports nothing, which is not a miss.
    pub cached_tokens: Option<usize>,
    /// The same hits by tier (`device`, `host`, `storage`), when reported.
    pub cached_tokens_details: Option<Value>,
}

/// Everything about a request body that does not vary per prompt.
#[derive(Clone, Debug)]
pub struct RequestTemplate {
    pub api: Api,
    pub api_url: String,
    pub model: String,
    pub stream: bool,
    pub temperature: f64,
    pub top_p: f64,
    pub ignore_eos: bool,
    pub return_logprob: bool,
    pub top_logprobs_num: u32,
    pub logprob_start_len: i64,
    pub extra_body: Map<String, Value>,
    pub headers: HeaderMap,
    /// Set for the gRPC backend; the HTTP backends leave it `None`.
    pub grpc: Option<GrpcClient>,
}

impl RequestTemplate {
    /// The JSON body for one row, with `--extra-request-body` merged last so a
    /// caller can override any default this builds.
    fn body(&self, row: &DatasetRow, output_len: usize) -> Value {
        // gRPC carries the same schema the native route decodes, so the body
        // is built once and the gRPC path deserializes it into the generated
        // request type.
        let mut body = match self.api {
            Api::SglangGenerate => {
                let mut sampling = serde_json::json!({
                    "temperature": self.temperature,
                    "max_new_tokens": output_len,
                    "ignore_eos": self.ignore_eos,
                });
                if self.top_p < 1.0 {
                    sampling["top_p"] = serde_json::json!(self.top_p);
                }
                let mut body = serde_json::json!({
                    "sampling_params": sampling,
                    "stream": self.stream,
                    "return_logprob": self.return_logprob,
                    "logprob_start_len": self.logprob_start_len,
                });
                match &row.prompt {
                    Prompt::Text(text) => body["text"] = serde_json::json!(text),
                    Prompt::TokenIds(ids) => body["input_ids"] = serde_json::json!(ids),
                }
                if self.top_logprobs_num > 0 {
                    body["top_logprobs_num"] = serde_json::json!(self.top_logprobs_num);
                }
                body
            }
            Api::OpenaiCompletions => {
                let prompt = match &row.prompt {
                    Prompt::Text(text) => serde_json::json!(text),
                    Prompt::TokenIds(ids) => serde_json::json!(ids),
                };
                let mut body = serde_json::json!({
                    "model": self.model,
                    "prompt": prompt,
                    "best_of": 1,
                    "max_tokens": output_len,
                    "stream": self.stream,
                });
                if !self.extra_body.contains_key("temperature") {
                    body["temperature"] = serde_json::json!(0.0);
                }
                if !self.extra_body.contains_key("ignore_eos") {
                    body["ignore_eos"] = serde_json::json!(self.ignore_eos);
                }
                if self.return_logprob && self.top_logprobs_num > 0 {
                    body["logprobs"] = serde_json::json!(self.top_logprobs_num);
                }
                body
            }
            Api::OpenaiChat => {
                let Prompt::Text(text) = &row.prompt else {
                    unreachable!("--tokenize-prompt is rejected for chat backends");
                };
                let mut body = serde_json::json!({
                    "model": self.model,
                    "messages": [{"role": "user", "content": text}],
                    "max_completion_tokens": output_len,
                    "stream": self.stream,
                });
                if !self.extra_body.contains_key("temperature") {
                    body["temperature"] = serde_json::json!(0.0);
                }
                if !self.extra_body.contains_key("ignore_eos") {
                    body["ignore_eos"] = serde_json::json!(self.ignore_eos);
                }
                body
            }
        };

        let Some(object) = body.as_object_mut() else {
            unreachable!("every branch builds a JSON object");
        };
        for (key, value) in &self.extra_body {
            object.insert(key.clone(), value.clone());
        }
        body
    }
}

/// Send one request and read its response to completion.
///
/// Never returns `Err`: a transport failure, a non-200 status, or a malformed
/// stream is recorded on the output as the Python script records it, so one
/// bad request does not end the run.
pub async fn send(
    http: &reqwest::Client,
    template: &RequestTemplate,
    row: &DatasetRow,
    base: Instant,
) -> RequestOutput {
    let mut output = RequestOutput {
        prompt_len: row.prompt_len,
        output_len: row.output_len,
        dataset_prompt_len: row.prompt_len,
        dataset_text_prompt_len: row.text_prompt_len,
        dataset_vision_prompt_len: row.vision_prompt_len,
        ..Default::default()
    };

    let body = template.body(row, row.output_len);
    if let Some(client) = &template.grpc {
        send_grpc(client.clone(), body, base, &mut output).await;
        return output;
    }
    let start = Instant::now();
    output.start_time = start.duration_since(base).as_secs_f64();

    let response = match http
        .post(&template.api_url)
        .headers(template.headers.clone())
        .json(&body)
        .send()
        .await
    {
        Ok(response) => response,
        Err(error) => {
            output.error = error.to_string();
            return output;
        }
    };

    let status = response.status();
    if !status.is_success() {
        let reason = status.canonical_reason().unwrap_or("");
        let text = response.text().await.unwrap_or_default();
        output.error = format!("{reason}: {text}");
        return output;
    }

    // A non-streaming chat reply is one JSON object, not a stream of deltas,
    // so it is read whole; the other protocols' non-streaming replies are a
    // single frame that the streaming parser already handles.
    if !template.stream && template.api == Api::OpenaiChat {
        match response.json::<Value>().await {
            Ok(data) => match frame_error(&data) {
                Some(error) => output.error = error,
                None => {
                    finish_non_streaming_chat(&data, start.elapsed().as_secs_f64(), &mut output)
                }
            },
            Err(error) => output.error = format!("response was not JSON: {error}"),
        }
        return output;
    }

    match read_stream(response, template.api, start, &mut output).await {
        Ok(()) => output.success = true,
        Err(error) => {
            output.success = false;
            output.error = error;
        }
    }
    output
}

/// One request over the api.v1 gRPC service. Each streamed frame is the typed
/// twin of a `/generate` SSE frame, so it is handed to the same accounting
/// through its JSON form; the generated types serialize to exactly the HTTP
/// shape, which is what keeps the two backends' metrics comparable.
async fn send_grpc(mut client: GrpcClient, body: Value, base: Instant, output: &mut RequestOutput) {
    let request: api::GenerateRequest = match serde_json::from_value(body) {
        Ok(request) => request,
        Err(error) => {
            output.error = format!("request does not fit the api.v1 schema: {error}");
            return;
        }
    };
    let start = Instant::now();
    output.start_time = start.duration_since(base).as_secs_f64();

    let mut stream = match client.generate(request).await {
        Ok(response) => response.into_inner(),
        Err(status) => {
            output.error = format!("{:?}: {}", status.code(), status.message());
            return;
        }
    };
    let mut state = StreamState::new(Api::SglangGenerate, output.output_len);
    loop {
        match stream.message().await {
            Ok(Some(api::GenerateStreamItem {
                item: Some(api::generate_stream_item::Item::Frame(frame)),
            })) => match serde_json::to_value(&frame) {
                Ok(data) => state.feed_value(&data, start, output),
                Err(error) => {
                    output.error = format!("frame does not serialize: {error}");
                    return;
                }
            },
            Ok(Some(api::GenerateStreamItem {
                item: Some(api::generate_stream_item::Item::Error(error)),
            })) => {
                let body = error.error.unwrap_or_default();
                output.error = format!("{}: {}", body.code, body.message);
                return;
            }
            // An item with neither arm is a protocol violation; skip it as
            // the SSE parser skips a frame it cannot read.
            Ok(Some(_)) => {}
            Ok(None) => break,
            Err(status) => {
                output.error = format!("stream failed: {:?}: {}", status.code(), status.message());
                return;
            }
        }
    }
    match state.finish(output) {
        Ok(()) => output.success = true,
        Err(error) => output.error = error,
    }
}

/// The failure a body reports inside an HTTP 200: a non-null `error`, or a
/// `/generate` abort with a 4xx/5xx `status_code`, the server's own error rule.
fn frame_error(data: &Value) -> Option<String> {
    let error = data
        .get("error")
        .filter(|error| !error.is_null())
        .or_else(|| {
            data.get("meta_info")?
                .get("finish_reason")
                .filter(|reason| {
                    reason["type"] == "abort"
                        && matches!(reason["status_code"].as_u64(), Some(400..600))
                })
        })?;
    let message = error
        .get("message")
        .and_then(Value::as_str)
        .or_else(|| error.as_str())
        .map(str::to_owned)
        .unwrap_or_else(|| error.to_string());
    Some(format!("server returned an error: {message}"))
}

/// Consume the response body line by line, feeding each line to the
/// protocol's parser. aiohttp's `async for chunk in response.content` yields
/// newline-delimited pieces, which is what the Python parsers assume, so the
/// framing is reproduced here rather than parsing raw socket chunks.
async fn read_stream(
    response: reqwest::Response,
    api: Api,
    start: Instant,
    output: &mut RequestOutput,
) -> Result<(), String> {
    let mut state = StreamState::new(api, output.output_len);
    let mut body = response.bytes_stream();
    let mut buffer = BytesMut::with_capacity(LINE_BUFFER_HINT);
    // Where the newline search left off. Without it a long cumulative frame
    // reassembled from many socket reads would be rescanned from the start on
    // every read, which is quadratic in the frame size.
    let mut scanned = 0usize;

    while let Some(chunk) = body.next().await {
        let chunk = chunk.map_err(|error| format!("stream read failed: {error}"))?;
        buffer.extend_from_slice(&chunk);
        while let Some(offset) = buffer[scanned..].iter().position(|&byte| byte == b'\n') {
            let end = scanned + offset;
            let line = buffer.split_to(end + 1);
            scanned = 0;
            state.feed(&line[..end], start, output)?;
        }
        scanned = buffer.len();
    }
    if !buffer.is_empty() {
        state.feed(&buffer, start, output)?;
    }

    state.finish(output)
}

/// The per-request parse state, one arm per wire protocol.
struct StreamState {
    api: Api,
    /// Latency of the most recent chunk, which becomes the request's latency.
    /// `None` means nothing arrived, which the Python script surfaces as a
    /// failure (its `latency` local stays unbound).
    latency: Option<f64>,
    /// Instant of the last counted token, for the next inter-token latency.
    most_recent: Instant,
    /// Tokens counted so far, for the `/generate` cumulative frames.
    last_output_len: usize,
    /// Falls back to the requested length until the server reports one.
    output_len: usize,
    generated_text: String,
    ttft: Option<f64>,
}

impl StreamState {
    fn new(api: Api, requested_output_len: usize) -> Self {
        Self {
            api,
            latency: None,
            most_recent: Instant::now(),
            last_output_len: 0,
            output_len: requested_output_len,
            generated_text: String::new(),
            ttft: None,
        }
    }

    fn feed(
        &mut self,
        line: &[u8],
        start: Instant,
        output: &mut RequestOutput,
    ) -> Result<(), String> {
        let line = trim(line);
        if line.is_empty() {
            return Ok(());
        }
        let payload = line.strip_prefix(b"data: ").unwrap_or(line);
        if payload == b"[DONE]" {
            self.latency = Some(start.elapsed().as_secs_f64());
            return Ok(());
        }
        let Ok(data) = serde_json::from_slice::<Value>(payload) else {
            // A frame this client cannot read is not the server's failure to
            // report; skip it as the Python parsers' `json.loads` would raise
            // and end the request.
            self.latency = Some(start.elapsed().as_secs_f64());
            return Ok(());
        };
        // HTTP headers may already be 200 when generation fails. Reject the
        // failure before counting tokens, including after a partial response.
        if let Some(error) = frame_error(&data) {
            return Err(error);
        }
        self.feed_value(&data, start, output);
        Ok(())
    }

    /// One decoded frame, from either transport.
    fn feed_value(&mut self, data: &Value, start: Instant, output: &mut RequestOutput) {
        self.latency = Some(start.elapsed().as_secs_f64());
        record_server_prompt_len(data, output);
        record_cache_hits(data, output);
        match self.api {
            Api::SglangGenerate => self.feed_generate(data, start, output),
            Api::OpenaiCompletions => self.feed_completions(data, start, output),
            Api::OpenaiChat => self.feed_chat(data, start, output),
        }
    }

    /// `/generate`: every frame carries the running token count, so a frame's
    /// inter-token latency is spread evenly over the tokens it added.
    ///
    /// Progress is read from the count, not the text: a server launched with
    /// `--skip-tokenizer-init` returns `output_ids` and an empty `text`, and a
    /// token is a token whether or not it was decoded. The count comes from
    /// `meta_info.completion_tokens` (cumulative on every server and mode),
    /// else from the `output_ids` the frame carried, else, for a server that
    /// reports neither, the first non-empty text marks the first token and
    /// no later frame can be attributed.
    fn feed_generate(&mut self, data: &Value, start: Instant, output: &mut RequestOutput) {
        let text = data.get("text").and_then(Value::as_str).unwrap_or_default();
        let completion_tokens = data
            .get("meta_info")
            .and_then(|meta| meta.get("completion_tokens"))
            .and_then(Value::as_u64)
            .map(|tokens| tokens as usize);
        let ids_carried = data
            .get("output_ids")
            .and_then(Value::as_array)
            .map(Vec::len)
            .unwrap_or(0);
        let reached = match completion_tokens {
            Some(count) => Some(count),
            None if ids_carried > 0 => Some(self.last_output_len + ids_carried),
            None => None,
        };
        let progressed = match reached {
            Some(count) => count > self.last_output_len,
            None => !text.is_empty() && self.ttft.is_none(),
        };

        if !text.is_empty() {
            // Cumulative text: the frame holds everything generated so far.
            self.generated_text.clear();
            self.generated_text.push_str(text);
        }
        if !progressed {
            return;
        }
        let timestamp = Instant::now();
        if let Some(count) = reached {
            self.output_len = count;
        }
        if self.ttft.is_none() {
            self.ttft = Some(timestamp.duration_since(start).as_secs_f64());
        } else if let Some(count) = reached {
            let new_tokens = count - self.last_output_len;
            let gap = timestamp.duration_since(self.most_recent).as_secs_f64();
            output
                .itl
                .extend(std::iter::repeat_n(gap / new_tokens as f64, new_tokens));
        }
        self.most_recent = timestamp;
        if let Some(count) = reached {
            self.last_output_len = count;
        }
    }

    /// `/v1/completions`: each frame carries one delta, so each frame after
    /// the first is one inter-token latency.
    fn feed_completions(&mut self, data: &Value, start: Instant, output: &mut RequestOutput) {
        let text = data
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("text"))
            .and_then(Value::as_str)
            .unwrap_or_default();
        if text.is_empty() {
            return;
        }
        self.count_delta(text, start, output);
        if let Some(tokens) = completion_tokens(data) {
            self.output_len = tokens;
        }
    }

    /// `/v1/chat/completions`: as completions, except the usage block may
    /// arrive on a frame with no choices, and reasoning models stream their
    /// thoughts in a sibling field that counts as content.
    fn feed_chat(&mut self, data: &Value, start: Instant, output: &mut RequestOutput) {
        if let Some(tokens) = completion_tokens(data) {
            self.output_len = tokens;
        }
        let Some(delta) = data
            .get("choices")
            .and_then(|choices| choices.get(0))
            .and_then(|choice| choice.get("delta"))
        else {
            return;
        };
        let content = chat_content(delta);
        if content.is_empty() {
            return;
        }
        self.count_delta(&content, start, output);
    }

    /// The shared delta accounting for the two OpenAI protocols.
    fn count_delta(&mut self, text: &str, start: Instant, output: &mut RequestOutput) {
        let timestamp = Instant::now();
        if self.ttft.is_none() {
            self.ttft = Some(timestamp.duration_since(start).as_secs_f64());
        } else {
            output
                .itl
                .push(timestamp.duration_since(self.most_recent).as_secs_f64());
        }
        self.most_recent = timestamp;
        self.generated_text.push_str(text);
    }

    /// Commit the parse to the output, or report why the response was unusable.
    fn finish(self, output: &mut RequestOutput) -> Result<(), String> {
        let Some(latency) = self.latency else {
            return Err("the response body was empty".to_owned());
        };
        output.generated_text = self.generated_text;
        output.latency = latency;
        output.output_len = self.output_len;
        // A 200 that produced no token is still a failed request: with no TTFT
        // there is nothing to report, and counting it would dilute every
        // latency percentile with a zero.
        match self.ttft {
            Some(ttft) => {
                output.ttft = ttft;
                Ok(())
            }
            None => Err("the response contained no generated tokens".to_owned()),
        }
    }
}

/// A non-streaming chat reply, whose content sits under `message` rather than
/// arriving as `delta` frames. TTFT is the whole latency, as in Python.
fn finish_non_streaming_chat(data: &Value, latency: f64, output: &mut RequestOutput) {
    record_server_prompt_len(data, output);
    record_cache_hits(data, output);
    let message = data
        .get("choices")
        .and_then(|choices| choices.get(0))
        .and_then(|choice| choice.get("message"));
    output.generated_text = message.map(chat_content).unwrap_or_default();
    output.latency = latency;
    output.ttft = latency;
    if let Some(tokens) = completion_tokens(data) {
        output.output_len = tokens;
    }
    output.success = true;
}

/// Reasoning models stream their thoughts in `reasoning_content`, and vLLM's
/// Kimi parser uses `reasoning`. Prefer the standard spelling so a server
/// exposing both aliases does not count the same tokens twice.
fn chat_content(message: &Value) -> String {
    let reasoning = message
        .get("reasoning_content")
        .and_then(Value::as_str)
        .or_else(|| message.get("reasoning").and_then(Value::as_str))
        .unwrap_or_default();
    let content = message
        .get("content")
        .and_then(Value::as_str)
        .unwrap_or_default();
    let mut combined = String::with_capacity(reasoning.len() + content.len());
    combined.push_str(reasoning);
    combined.push_str(content);
    combined
}

fn completion_tokens(data: &Value) -> Option<usize> {
    data.get("usage")?
        .get("completion_tokens")?
        .as_u64()
        .map(|tokens| tokens as usize)
}

/// Take the prompt length from the server, the only side that knows it:
/// `usage.prompt_tokens` on the OpenAI routes, `meta_info.prompt_tokens` on
/// the native one. A server that reports neither leaves the row's value.
fn record_server_prompt_len(data: &Value, output: &mut RequestOutput) {
    let reported = data.get("usage").or_else(|| data.get("meta_info"));
    let Some(tokens) = reported
        .and_then(|reported| reported.get("prompt_tokens"))
        .and_then(Value::as_u64)
    else {
        return;
    };
    if tokens > 0 {
        output.prompt_len = tokens as usize;
    }
}

/// Prefix-cache hits as the Python `--cache-report` reads them: the native
/// route reports `meta_info.cached_tokens` (and `cached_tokens_details` by
/// tier), the OpenAI routes only the tiers under `sglext`, summed here. They
/// arrive on every frame; the last value wins.
fn record_cache_hits(data: &Value, output: &mut RequestOutput) {
    if let Some(meta) = data.get("meta_info") {
        if let Some(tokens) = meta.get("cached_tokens").and_then(Value::as_u64) {
            output.cached_tokens = Some(tokens as usize);
        }
        if let Some(details) = meta.get("cached_tokens_details").filter(|d| d.is_object()) {
            output.cached_tokens_details = Some(details.clone());
        }
        return;
    }
    let Some(details) = data
        .get("sglext")
        .and_then(|ext| ext.get("cached_tokens_details"))
        .filter(|d| d.is_object())
    else {
        return;
    };
    let tier = |name: &str| details.get(name).and_then(Value::as_u64).unwrap_or(0) as usize;
    output.cached_tokens = Some(tier("device") + tier("host") + tier("storage"));
    output.cached_tokens_details = Some(details.clone());
}

fn trim(line: &[u8]) -> &[u8] {
    let start = line
        .iter()
        .position(|byte| !byte.is_ascii_whitespace())
        .unwrap_or(line.len());
    let end = line
        .iter()
        .rposition(|byte| !byte.is_ascii_whitespace())
        .map_or(start, |index| index + 1);
    &line[start..end]
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::dataset::DatasetRow;

    fn template(api: Api) -> RequestTemplate {
        RequestTemplate {
            api,
            api_url: "http://localhost/x".into(),
            model: "m".into(),
            stream: true,
            temperature: 0.0,
            top_p: 1.0,
            ignore_eos: true,
            return_logprob: false,
            top_logprobs_num: 0,
            logprob_start_len: -1,
            extra_body: Map::new(),
            headers: HeaderMap::new(),
            grpc: None,
        }
    }

    fn row(prompt: Prompt) -> DatasetRow {
        DatasetRow {
            prompt,
            prompt_len: 7,
            output_len: 16,
            text_prompt_len: 7,
            vision_prompt_len: 0,
            timestamp: None,
        }
    }

    fn feed_all(api: Api, lines: &[&str]) -> RequestOutput {
        let mut output = RequestOutput {
            output_len: 16,
            ..Default::default()
        };
        let start = Instant::now();
        let mut state = StreamState::new(api, 16);
        for line in lines {
            if let Err(error) = state.feed(line.as_bytes(), start, &mut output) {
                output.error = error;
                return output;
            }
        }
        let result = state.finish(&mut output);
        output.success = result.is_ok();
        if let Err(error) = result {
            output.error = error;
        }
        output
    }

    const GENERATE_TOKEN: &str = r#"data: {"text":"a","meta_info":{"completion_tokens":1}}"#;

    /// HTTP 200 commits the headers, not the generation's success: an error
    /// envelope fails the request, before or after output.
    #[test]
    fn error_frames_fail_the_request() {
        for (api, token) in [
            (Api::SglangGenerate, GENERATE_TOKEN),
            (
                Api::OpenaiCompletions,
                r#"data: {"choices":[{"text":"a"}]}"#,
            ),
            (
                Api::OpenaiChat,
                r#"data: {"choices":[{"delta":{"content":"a"}}]}"#,
            ),
        ] {
            for error in [
                r#"data: {"error":{"message":"scheduler unavailable","code":503}}"#,
                r#"data: {"error":"scheduler unavailable"}"#,
            ] {
                for lines in [
                    &[token, error, "data: [DONE]"][..],
                    &[error, "data: [DONE]"],
                ] {
                    let output = feed_all(api, lines);
                    assert!(!output.success, "{api:?} {lines:?}");
                    assert_eq!(
                        output.error,
                        "server returned an error: scheduler unavailable"
                    );
                }
            }
        }
    }

    /// `/generate` reports a server abort only in `finish_reason`; without a
    /// status code the abort is graceful and the request succeeded.
    #[test]
    fn generate_abort_fails_only_with_a_status_code() {
        let finish = |reason: &str| {
            let last = format!(
                r#"data: {{"text":"a","meta_info":{{"completion_tokens":1,"finish_reason":{reason}}}}}"#
            );
            feed_all(Api::SglangGenerate, &[GENERATE_TOKEN, &last])
        };
        let failed = finish(r#"{"type":"abort","message":"queue full","status_code":503}"#);
        assert!(!failed.success);
        assert_eq!(failed.error, "server returned an error: queue full");
        for reason in [
            r#"{"type":"abort","message":"m"}"#,
            r#"{"type":"abort","message":"m","status_code":null}"#,
        ] {
            let output = finish(reason);
            assert!(output.success, "{reason}: {}", output.error);
        }
    }

    #[test]
    fn a_null_error_field_is_not_a_failure() {
        let output = feed_all(
            Api::OpenaiCompletions,
            &[r#"data: {"choices":[{"text":"a"}],"error":null}"#],
        );
        assert!(output.success, "{}", output.error);
    }

    /// A failed 200 reply must stay out of the metrics on both read paths of
    /// `send`: the whole-body chat reply and the stream.
    #[tokio::test]
    async fn send_leaves_failed_200_replies_out_of_metrics() {
        use tokio::io::{AsyncBufReadExt, AsyncReadExt, AsyncWriteExt, BufReader};

        async fn request(api: Api, stream: bool, body: &str) -> RequestOutput {
            let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
            let addr = listener.local_addr().unwrap();
            let response = format!(
                "HTTP/1.1 200 OK\r\ncontent-length: {}\r\nconnection: close\r\n\r\n{body}",
                body.len(),
            );
            let server = tokio::spawn(async move {
                let (socket, _) = listener.accept().await.unwrap();
                let mut socket = BufReader::new(socket);
                let mut length = 0;
                loop {
                    let mut line = String::new();
                    assert_ne!(socket.read_line(&mut line).await.unwrap(), 0);
                    if line == "\r\n" {
                        break;
                    }
                    if let Some(value) = line.to_ascii_lowercase().strip_prefix("content-length:") {
                        length = value.trim().parse::<usize>().unwrap();
                    }
                }
                socket.read_exact(&mut vec![0; length]).await.unwrap();
                socket
                    .get_mut()
                    .write_all(response.as_bytes())
                    .await
                    .unwrap();
            });
            let mut template = template(api);
            template.stream = stream;
            template.api_url = format!("http://{addr}/");
            let output = send(
                &reqwest::Client::builder().no_proxy().build().unwrap(),
                &template,
                &row(Prompt::Text("hi".into())),
                Instant::now(),
            )
            .await;
            server.await.unwrap();
            output
        }

        let healthy = request(
            Api::OpenaiChat,
            false,
            r#"{"choices":[{"message":{"content":"a"}}],"usage":{"completion_tokens":1}}"#,
        )
        .await;
        assert!(healthy.success, "{}", healthy.error);
        let abort = r#"data: {"text":"ab","meta_info":{"completion_tokens":2,"finish_reason":{"type":"abort","message":"scheduler unavailable","status_code":503}}}"#;
        for (api, stream, body) in [
            (
                Api::OpenaiChat,
                false,
                r#"{"error":{"message":"scheduler unavailable"}}"#.to_owned(),
            ),
            (
                Api::SglangGenerate,
                true,
                format!("{GENERATE_TOKEN}\n\n{abort}\n\ndata: [DONE]\n\n"),
            ),
        ] {
            let failed = request(api, stream, &body).await;
            assert!(!failed.success, "{api:?} counted a failed reply as success");
            assert_eq!(
                failed.error,
                "server returned an error: scheduler unavailable"
            );
            let metrics = crate::metrics::calculate(&[healthy.clone(), failed], &[0, 0], 1.0);
            assert_eq!(metrics.completed, 1);
            assert_eq!(metrics.total_output, healthy.output_len);
            assert_eq!(metrics.e2e.mean, healthy.latency * 1e3);
        }
    }

    /// `/generate` sends `text` and `sampling_params`, and the token-id form
    /// switches the key rather than the value's type.
    #[test]
    fn generate_body_matches_the_native_route() {
        let template = template(Api::SglangGenerate);
        let body = template.body(&row(Prompt::Text("hi".into())), 8);
        assert_eq!(body["text"], "hi");
        assert_eq!(body["sampling_params"]["max_new_tokens"], 8);
        assert_eq!(body["sampling_params"]["ignore_eos"], true);
        assert_eq!(body["stream"], true);
        // top_p is only sent when it narrows the distribution.
        assert!(body["sampling_params"].get("top_p").is_none());

        let ids = template.body(&row(Prompt::TokenIds(vec![1, 2])), 8);
        assert_eq!(ids["input_ids"], serde_json::json!([1, 2]));
        assert!(ids.get("text").is_none());
    }

    /// `--extra-request-body` is merged last, so it overrides a default this
    /// crate chose, and suppresses the OpenAI temperature/ignore_eos defaults.
    #[test]
    fn extra_body_overrides_every_default() {
        let mut template = template(Api::OpenaiCompletions);
        template.extra_body =
            serde_json::from_str(r#"{"temperature": 0.9, "max_tokens": 3, "ignore_eos": false}"#)
                .unwrap();
        let body = template.body(&row(Prompt::Text("hi".into())), 8);
        assert_eq!(body["temperature"], 0.9);
        assert_eq!(body["max_tokens"], 3);
        assert_eq!(body["ignore_eos"], false);
    }

    #[test]
    fn chat_body_wraps_the_prompt_in_one_user_message() {
        let body = template(Api::OpenaiChat).body(&row(Prompt::Text("hi".into())), 8);
        assert_eq!(body["messages"][0]["role"], "user");
        assert_eq!(body["messages"][0]["content"], "hi");
        assert_eq!(body["max_completion_tokens"], 8);
    }

    /// The native route's frames are cumulative, so a frame that advances the
    /// token count by k contributes k inter-token latencies, each the frame's
    /// gap divided by k. Reporting one latency per frame instead would
    /// understate ITL on a server that batches tokens into a frame.
    #[test]
    fn generate_spreads_a_frame_gap_over_the_tokens_it_added() {
        let output = feed_all(
            Api::SglangGenerate,
            &[
                r#"data: {"text":"a","meta_info":{"completion_tokens":1,"prompt_tokens":5}}"#,
                r#"data: {"text":"abcd","meta_info":{"completion_tokens":4}}"#,
                "data: [DONE]",
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.generated_text, "abcd");
        assert_eq!(output.output_len, 4);
        // Three tokens arrived on the second frame, so three equal ITLs.
        assert_eq!(output.itl.len(), 3);
        assert!((output.itl[0] - output.itl[2]).abs() < 1e-12);
        // The server's prompt length wins over the row's.
        assert_eq!(output.prompt_len, 5);
        assert!(output.ttft > 0.0);
    }

    /// A frame that repeats the token count adds no latency sample.
    #[test]
    fn generate_ignores_a_frame_that_added_no_token() {
        let output = feed_all(
            Api::SglangGenerate,
            &[
                r#"data: {"text":"a","meta_info":{"completion_tokens":1}}"#,
                r#"data: {"text":"a","meta_info":{"completion_tokens":1}}"#,
                r#"data: {"text":"ab","meta_info":{"completion_tokens":2}}"#,
            ],
        );
        assert_eq!(output.itl.len(), 1);
        assert_eq!(output.output_len, 2);
    }

    /// The OpenAI routes send deltas, so the text concatenates and each frame
    /// after the first is exactly one inter-token latency.
    #[test]
    fn completions_concatenates_deltas() {
        let output = feed_all(
            Api::OpenaiCompletions,
            &[
                r#"data: {"choices":[{"text":"He"}],"usage":{"prompt_tokens":4}}"#,
                r#"data: {"choices":[{"text":"llo"}]}"#,
                r#"data: {"choices":[{"text":""}],"usage":{"completion_tokens":9}}"#,
                "data: [DONE]",
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.generated_text, "Hello");
        assert_eq!(output.itl.len(), 1);
        assert_eq!(output.prompt_len, 4);
        // An empty-text usage frame does not update the length, matching the
        // Python parser, which reads usage only beside a non-empty delta.
        assert_eq!(output.output_len, 16);
    }

    /// A chat stream may close with a usage-only frame that carries no
    /// choices; its token count must still be taken.
    #[test]
    fn chat_reads_a_usage_only_final_frame() {
        let output = feed_all(
            Api::OpenaiChat,
            &[
                r#"data: {"choices":[{"delta":{"content":"a"}}]}"#,
                r#"data: {"choices":[{"delta":{"content":"b"}}]}"#,
                r#"data: {"choices":[],"usage":{"completion_tokens":2,"prompt_tokens":3}}"#,
                "data: [DONE]",
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.generated_text, "ab");
        assert_eq!(output.output_len, 2);
        assert_eq!(output.prompt_len, 3);
        assert_eq!(output.itl.len(), 1);
    }

    /// Reasoning tokens count as generated content, and the standard spelling
    /// wins when a server exposes both aliases.
    #[test]
    fn chat_counts_reasoning_content_once() {
        let output = feed_all(
            Api::OpenaiChat,
            &[
                r#"data: {"choices":[{"delta":{"reasoning_content":"think","reasoning":"dup","content":"!"}}]}"#,
            ],
        );
        assert_eq!(output.generated_text, "think!");
    }

    /// The native route reports hits in `meta_info`, the OpenAI routes under
    /// `sglext`; a server that reports neither leaves `None`, not a zero that
    /// would read as a miss.
    #[test]
    fn cache_hits_are_read_from_meta_info_and_sglext() {
        let native = feed_all(
            Api::SglangGenerate,
            &[
                r#"data: {"text":"a","meta_info":{"completion_tokens":1,"cached_tokens":64}}"#,
                r#"data: {"text":"ab","meta_info":{"completion_tokens":2,"cached_tokens":64,"cached_tokens_details":{"device":64,"host":0,"storage":0}}}"#,
            ],
        );
        assert_eq!(native.cached_tokens, Some(64));
        assert_eq!(
            native
                .cached_tokens_details
                .as_ref()
                .and_then(|d| d["device"].as_u64()),
            Some(64)
        );

        let oai = feed_all(
            Api::OpenaiCompletions,
            &[
                r#"data: {"choices":[{"text":"He"}],"usage":{"prompt_tokens":4},"sglext":{"cached_tokens_details":{"device":128,"host":64,"storage":0}}}"#,
            ],
        );
        assert_eq!(oai.cached_tokens, Some(192));

        let silent = feed_all(
            Api::SglangGenerate,
            &[r#"data: {"text":"a","meta_info":{"completion_tokens":1}}"#],
        );
        assert_eq!(silent.cached_tokens, None);
        assert_eq!(silent.cached_tokens_details, None);
    }

    /// An empty body and a 200 that generated nothing are both failures: the
    /// first has no latency to report, the second no TTFT, and counting either
    /// as a success would pull every percentile toward zero.
    #[test]
    fn a_response_without_tokens_is_a_failure() {
        let empty = feed_all(Api::SglangGenerate, &[]);
        assert!(!empty.success);
        assert!(empty.error.contains("empty"));

        let no_tokens = feed_all(Api::OpenaiChat, &["data: [DONE]"]);
        assert!(!no_tokens.success);
        assert!(no_tokens.error.contains("no generated tokens"));
    }

    /// A server launched with `--skip-tokenizer-init` sends `output_ids` and
    /// an empty `text`. Tokens must be counted from the ids, or every such
    /// request reports zero tokens and is recorded as a failure.
    #[test]
    fn generate_counts_tokens_from_ids_when_there_is_no_text() {
        let output = feed_all(
            Api::SglangGenerate,
            &[
                r#"data: {"text":"","output_ids":[11],"meta_info":{"completion_tokens":1}}"#,
                r#"data: {"text":"","output_ids":[11,12,13],"meta_info":{"completion_tokens":3}}"#,
                "data: [DONE]",
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.output_len, 3);
        assert_eq!(output.itl.len(), 2);
        assert!(output.ttft > 0.0);
        assert!(output.generated_text.is_empty());
    }

    /// Without a count, the ids a frame carries stand in for it, read as
    /// deltas (the Python server's streaming shape).
    #[test]
    fn generate_falls_back_to_carried_ids_as_deltas() {
        let output = feed_all(
            Api::SglangGenerate,
            &[
                r#"data: {"output_ids":[11]}"#,
                r#"data: {"output_ids":[12,13]}"#,
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.output_len, 3);
        assert_eq!(output.itl.len(), 2);
    }

    /// A server reporting neither a count nor ids still gets a TTFT from its
    /// first text, and nothing more, since no later frame can be attributed.
    #[test]
    fn generate_without_counts_records_only_the_first_token() {
        let output = feed_all(
            Api::SglangGenerate,
            &[r#"data: {"text":"a"}"#, r#"data: {"text":"ab"}"#],
        );
        assert!(output.success, "{}", output.error);
        assert!(output.ttft > 0.0);
        assert!(output.itl.is_empty());
        assert_eq!(output.generated_text, "ab");
        // No count arrived, so the requested length stands.
        assert_eq!(output.output_len, 16);
    }

    /// The gRPC backend sends the body the native route would receive, so it
    /// must decode into the generated request type for both prompt forms.
    #[test]
    fn grpc_body_fits_the_api_v1_schema() {
        let template = template(Api::SglangGenerate);
        for prompt in [Prompt::Text("hi".into()), Prompt::TokenIds(vec![1, 2])] {
            let body = template.body(&row(prompt), 8);
            let request: api::GenerateRequest =
                serde_json::from_value(body).expect("native body is the api.v1 schema");
            assert_eq!(request.stream, Some(true));
        }
    }

    /// A typed gRPC frame serializes to the native JSON frame, which is what
    /// lets both transports share one accounting path.
    #[test]
    fn grpc_frame_serializes_to_the_native_frame() {
        let frame = api::GenerateResponse {
            text: "ab".into(),
            meta_info: Some(api::GenerateMetaInfo {
                id: "r".into(),
                prompt_tokens: 3,
                completion_tokens: 2,
                ..Default::default()
            }),
            output_ids: Some(api::TokenIds { ids: vec![7, 8] }),
            index: None,
            prompt_token_ids: None,
        };
        let data = serde_json::to_value(&frame).unwrap();
        assert_eq!(data["text"], "ab");
        assert_eq!(data["meta_info"]["completion_tokens"], 2);
        assert_eq!(data["output_ids"], serde_json::json!([7, 8]));

        let mut output = RequestOutput::default();
        let start = Instant::now();
        let mut state = StreamState::new(Api::SglangGenerate, 16);
        state.feed_value(&data, start, &mut output);
        assert!(state.finish(&mut output).is_ok());
        assert_eq!(output.output_len, 2);
        assert_eq!(output.prompt_len, 3);
    }

    /// SSE framing details: blank keep-alive lines are skipped, a frame with
    /// no `data: ` prefix is still parsed, and a frame this client cannot read
    /// does not abort the request.
    #[test]
    fn framing_tolerates_blank_and_bare_lines() {
        let output = feed_all(
            Api::OpenaiCompletions,
            &[
                "",
                "   ",
                r#"{"choices":[{"text":"x"}]}"#,
                "data: not json",
                r#"data: {"choices":[{"text":"y"}]}"#,
            ],
        );
        assert!(output.success, "{}", output.error);
        assert_eq!(output.generated_text, "xy");
    }

    #[test]
    fn non_streaming_chat_reports_latency_as_ttft() {
        let mut output = RequestOutput {
            output_len: 16,
            ..Default::default()
        };
        let data = serde_json::json!({
            "choices": [{"message": {"content": "hello"}}],
            "usage": {"completion_tokens": 2, "prompt_tokens": 6},
        });
        finish_non_streaming_chat(&data, 1.5, &mut output);
        assert!(output.success);
        assert_eq!(output.generated_text, "hello");
        assert_eq!(output.ttft, 1.5);
        assert_eq!(output.latency, 1.5);
        assert_eq!(output.output_len, 2);
        assert_eq!(output.prompt_len, 6);
        assert!(output.itl.is_empty());
    }
}
