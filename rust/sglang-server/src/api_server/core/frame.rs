//! The semantic events a call yields (incremental and terminal outputs, a
//! request-scoped failure, the health probe's result) and the rendering of an
//! output into the `api.v1` response types. The generated schema is the wire
//! shape for both adapters: HTTP serializes it through serde, gRPC encodes it
//! as protobuf, so a column added here reaches both the same way. No Axum,
//! SSE, Tonic, or scheduler-channel details.

use std::sync::Arc;

use sglang_api_types::api::v1 as api;

use super::CoreError;
use crate::message::finish_reason::{FinishKind, FinishReason, Matched};
use crate::message::response::{
    CachedTokensDetails, ChunkEvent, ChunkExtras, CustomizedInfo, HIDDEN_ROW_MATRIX_FIRST,
    HIDDEN_ROW_MATRIX_NEXT, HIDDEN_ROW_WHOLE, RequestStats, WeightVersionSpan,
};
use crate::message::types::TokenIds;

/// Canonical transport-neutral output payload for generation events.
///
/// The runtime correlation ID is deliberately absent: it is an implementation
/// detail used for scheduler routing, while adapters obtain the client-visible
/// identity from [`crate::api_server::handlers::CoreCall::public_id`]. Runtime-only
/// response variants such as raw control bytes are likewise hidden by
/// [`crate::api_server::handlers::CoreCall`].
#[derive(Clone, Debug, Default)]
pub(crate) struct CoreOutput {
    pub(crate) token_ids: TokenIds,
    pub(crate) finish_reason: Option<FinishReason>,
    pub(crate) prompt_tokens: u32,
    pub(crate) cached_tokens: u32,
    pub(crate) reasoning_tokens: u64,
    /// The launch weight version, which frames report until a terminal one's
    /// spans name the last; stamped by the core call.
    pub(crate) weight_version: Option<Arc<str>>,
    /// This listener's data-parallel rank, `None` without data parallelism;
    /// stamped by the core call.
    pub(crate) dp_rank: Option<u32>,
    /// The prompt's final token ids, when the request asked for them;
    /// stamped by the core call.
    pub(crate) prompt_token_ids: Option<Arc<[i64]>>,
    pub(crate) text: String,
    pub(crate) completion_tokens: u64,
    pub(crate) stop_token_trimmed: bool,
    pub(crate) extras: Option<Box<ChunkExtras>>,
}

impl From<ChunkEvent> for CoreOutput {
    fn from(output: ChunkEvent) -> Self {
        let ChunkEvent {
            rid: _,
            token_ids,
            finish_reason,
            prompt_tokens,
            cached_tokens,
            reasoning_tokens,
            spec_verify_ct: _,
            text,
            completion_tokens,
            stop_token_trimmed,
            extras,
        } = output;
        Self {
            token_ids,
            finish_reason,
            prompt_tokens,
            cached_tokens,
            reasoning_tokens,
            weight_version: None,
            dp_rank: None,
            prompt_token_ids: None,
            text,
            completion_tokens,
            stop_token_trimmed,
            extras,
        }
    }
}

impl CoreOutput {
    /// The token IDs behind `text`: `token_ids` without a matched stop token
    /// that the detokenizer left out of the text. Parsers that read IDs
    /// alongside the text use this view so the stop token stays out of their
    /// output too.
    pub(crate) fn stop_trimmed_token_ids(&self) -> &[i64] {
        let trimmed = usize::from(self.stop_token_trimmed);
        &self.token_ids[..self.token_ids.len().saturating_sub(trimmed)]
    }

    /// Fold one runtime delta into this cumulative native-generation output.
    ///
    /// Runtime events are always incremental. Native HTTP and `api.v1`
    /// gRPC independently decide whether to expose those deltas or the
    /// cumulative result, so the fold itself lives at their shared semantic
    /// boundary rather than in either wire adapter.
    pub(crate) fn append_delta(&mut self, delta: &Self) {
        self.fold(DeltaFields {
            text: &delta.text,
            token_ids: &delta.token_ids,
            finish_reason: delta.finish_reason.as_ref(),
            prompt_tokens: delta.prompt_tokens,
            cached_tokens: delta.cached_tokens,
            reasoning_tokens: delta.reasoning_tokens,
            weight_version: delta.weight_version.as_ref(),
            dp_rank: delta.dp_rank,
            prompt_token_ids: delta.prompt_token_ids.as_ref(),
            completion_tokens: delta.completion_tokens,
            stop_token_trimmed: delta.stop_token_trimmed,
            extras: delta.extras.as_deref(),
        });
    }

    /// [`Self::append_delta`] of a runtime chunk as converted and stamped
    /// with the listener's `dp_rank` (it carries no weight version or prompt
    /// ids), read in place instead of copied first.
    pub(crate) fn append_chunk(&mut self, chunk: &ChunkEvent, dp_rank: Option<u32>) {
        self.fold(DeltaFields {
            text: &chunk.text,
            token_ids: &chunk.token_ids,
            finish_reason: chunk.finish_reason.as_ref(),
            prompt_tokens: chunk.prompt_tokens,
            cached_tokens: chunk.cached_tokens,
            reasoning_tokens: chunk.reasoning_tokens,
            weight_version: None,
            dp_rank,
            prompt_token_ids: None,
            completion_tokens: chunk.completion_tokens,
            stop_token_trimmed: chunk.stop_token_trimmed,
            extras: chunk.extras.as_deref(),
        });
    }

    fn fold(&mut self, delta: DeltaFields<'_>) {
        self.text.push_str(delta.text);
        self.token_ids.extend_from_slice(delta.token_ids);
        self.completion_tokens += delta.completion_tokens;
        self.prompt_tokens = delta.prompt_tokens;
        self.cached_tokens = delta.cached_tokens;
        self.reasoning_tokens = delta.reasoning_tokens;
        self.dp_rank = delta.dp_rank;
        if let Some(finish_reason) = delta.finish_reason {
            self.finish_reason = Some(finish_reason.clone());
            self.stop_token_trimmed = delta.stop_token_trimmed;
        }
        if let Some(weight_version) = delta.weight_version {
            self.weight_version = Some(weight_version.clone());
        }
        if let Some(prompt_token_ids) = delta.prompt_token_ids {
            self.prompt_token_ids = Some(prompt_token_ids.clone());
        }

        let Some(delta_extras) = delta.extras else {
            return;
        };
        let extras = self
            .extras
            .get_or_insert_with(|| Box::new(ChunkExtras::default()));

        extras
            .out_lp_val
            .extend_from_slice(&delta_extras.out_lp_val);
        extras
            .out_lp_idx
            .extend_from_slice(&delta_extras.out_lp_idx);
        extras
            .out_top_val
            .extend_from_slice(&delta_extras.out_top_val);
        extras
            .out_top_idx
            .extend_from_slice(&delta_extras.out_top_idx);
        extras
            .out_top_lens
            .extend_from_slice(&delta_extras.out_top_lens);
        extras
            .out_tid_val
            .extend_from_slice(&delta_extras.out_tid_val);
        extras
            .out_tid_idx
            .extend_from_slice(&delta_extras.out_tid_idx);
        extras
            .out_tid_lens
            .extend_from_slice(&delta_extras.out_tid_lens);
        extras
            .out_lp_txt
            .extend_from_slice(&delta_extras.out_lp_txt);
        extras
            .out_top_txt
            .extend_from_slice(&delta_extras.out_top_txt);
        extras
            .out_tid_txt
            .extend_from_slice(&delta_extras.out_tid_txt);

        // Input logprobs arrive once (during prefill). A later non-empty value
        // replaces the earlier one, matching the existing native HTTP fold.
        if !delta_extras.in_lp_val.is_empty() {
            extras.in_lp_val = delta_extras.in_lp_val.clone();
            extras.in_lp_idx = delta_extras.in_lp_idx.clone();
            extras.in_lp_txt = delta_extras.in_lp_txt.clone();
        }
        if delta_extras.in_prompt_columns.is_some() {
            extras.in_prompt_columns = delta_extras.in_prompt_columns.clone();
        }
        // The values, ids and weights are slices of the frame: cloning them
        // copies no elements.
        if !delta_extras.in_top_lens.is_empty() {
            extras.in_top_val = delta_extras.in_top_val.clone();
            extras.in_top_idx = delta_extras.in_top_idx.clone();
            extras.in_top_lens = delta_extras.in_top_lens.clone();
            extras.in_top_txt = delta_extras.in_top_txt.clone();
            extras.in_top_weights = delta_extras.in_top_weights.clone();
        }
        if !delta_extras.in_tid_lens.is_empty() {
            extras.in_tid_val = delta_extras.in_tid_val.clone();
            extras.in_tid_idx = delta_extras.in_tid_idx.clone();
            extras.in_tid_lens = delta_extras.in_tid_lens.clone();
            extras.in_tid_txt = delta_extras.in_tid_txt.clone();
        }
        // Hidden states are non-cumulative: the latest complete set wins.
        if !delta_extras.hidden_lens.is_empty() {
            extras.hidden_val = delta_extras.hidden_val.clone();
            extras.hidden_lens = delta_extras.hidden_lens.clone();
            extras.hidden_kinds = delta_extras.hidden_kinds.clone();
        }
        if !delta_extras.weight_versions.is_empty() {
            extras.weight_versions = delta_extras.weight_versions.clone();
        }
        // A request's media counts never change; a frame without them (a
        // scheduler abort) keeps the ones the stream reported.
        for (count, delta_count) in [
            (&mut extras.image_tokens, delta_extras.image_tokens),
            (&mut extras.audio_tokens, delta_extras.audio_tokens),
            (&mut extras.video_tokens, delta_extras.video_tokens),
        ] {
            if delta_count != 0 {
                *count = delta_count;
            }
        }
        // Nor does its split by cache tier once its prompt is cached.
        if delta_extras.cached_tokens_details.is_some() {
            extras.cached_tokens_details = delta_extras.cached_tokens_details.clone();
        }
        // A finished request's stats ride its terminal output.
        if delta_extras.request_stats.is_some() {
            extras.request_stats = delta_extras.request_stats.clone();
        }
    }

    /// This delta as an incremental stream frame reports it, once folded into
    /// `accumulated`: with the cumulative completion-token count, as Python's
    /// incremental stream reports it, and the cached tokens by tier the
    /// stream already reported, which a scheduler abort does not carry.
    pub(crate) fn with_cumulative_counts(mut self, accumulated: &Self) -> Self {
        self.completion_tokens = accumulated.completion_tokens;
        if let Some(details) = accumulated
            .extras
            .as_deref()
            .and_then(|extras| extras.cached_tokens_details.as_ref())
        {
            self.extras
                .get_or_insert_with(Default::default)
                .cached_tokens_details = Some(details.clone());
        }
        self
    }
}

/// What [`CoreOutput::append_delta`] reads of a delta, borrowed from either
/// a [`CoreOutput`] or a [`ChunkEvent`].
struct DeltaFields<'a> {
    text: &'a str,
    token_ids: &'a [i64],
    finish_reason: Option<&'a FinishReason>,
    prompt_tokens: u32,
    cached_tokens: u32,
    reasoning_tokens: u64,
    weight_version: Option<&'a Arc<str>>,
    dp_rank: Option<u32>,
    prompt_token_ids: Option<&'a Arc<[i64]>>,
    completion_tokens: u64,
    stop_token_trimmed: bool,
    extras: Option<&'a ChunkExtras>,
}

/// Semantic result of a deep core health check.
///
/// Expected lifecycle states are values rather than transport errors so each
/// adapter can render them according to its own protocol.
/// Peers send it to each other msgpack-encoded (`HealthCheckReq`).
#[derive(Clone, Copy, Debug, Eq, PartialEq, serde::Serialize, serde::Deserialize)]
pub(crate) enum HealthStatus {
    Healthy,
    NotReady,
    Stalled,
    /// A runtime thread died of a panic; no probe was sent.
    ThreadPanicked,
    /// A graceful drain has begun; no probe was sent.
    Draining,
}

/// A semantic generation event before any transport-specific framing.
#[derive(Debug)]
pub(crate) enum CoreEvent {
    /// One incremental model-output update.
    Delta(CoreOutput),
    /// The final model-output update for this request.
    Finished(CoreOutput),
    /// Prefill first scheduled this request under deferred decode allocation.
    PrefillStarted,
    /// A request-scoped failure. Other requests in a batch may continue.
    Failed(CoreError),
}

impl CoreEvent {
    pub(crate) fn is_terminal(&self) -> bool {
        matches!(self, Self::Finished(_) | Self::Failed(_))
    }
}

impl CoreOutput {
    /// Move this delta's `customized_info` out. Only native `/generate`
    /// reports it, so the fold above does not accumulate it.
    pub(crate) fn take_customized_info(&mut self) -> CustomizedInfo {
        self.extras
            .as_deref_mut()
            .map(|extras| std::mem::take(&mut extras.customized_info))
            .unwrap_or_default()
    }

    /// The scheduler's decode latency for a finished non-streaming request,
    /// whose first token this frontend does not see. It rides only that
    /// request's terminal delta and is read off it there (for a model package's
    /// [`GenerateHook`](crate::GenerateHook)), so [`append_delta`](Self::append_delta)
    /// does not fold it into the cumulative output.
    pub(crate) fn scheduler_decode_latency(&self) -> Option<std::time::Duration> {
        let seconds = self.extras.as_deref()?.decode_latency?;
        std::time::Duration::try_from_secs_f64(seconds).ok()
    }

    /// Move a finished request's stats out, for native `/generate`, which
    /// reports them in `meta_info` (the schema does not model them).
    pub(crate) fn take_request_stats(&mut self) -> Option<RequestStats> {
        self.extras.as_deref_mut()?.request_stats.take()
    }

    /// One `/generate` frame. `index` is the batch position (batch form only);
    /// `e2e_latency` rides the terminal frame only.
    ///
    /// Consumes the output so `text` and `output_ids` move onto the wire: a
    /// delta or terminal frame never copies them. A cumulative intermediate
    /// frame is the one caller that must clone first, since the accumulated
    /// output has to stay behind for the next frame.
    pub(crate) fn frame(
        self,
        id: &str,
        index: Option<u32>,
        e2e_latency: Option<f64>,
    ) -> api::GenerateResponse {
        let meta_info = Some(self.meta_info(id, e2e_latency));
        api::GenerateResponse {
            text: self.text,
            meta_info,
            // Always present, as in Python's output dict: an empty list on a
            // frame without tokens (a zero-token finish, a text-only delta).
            output_ids: Some(api::TokenIds {
                ids: self.token_ids,
            }),
            index,
            prompt_token_ids: self
                .prompt_token_ids
                .map(|ids| api::TokenIds { ids: ids.to_vec() }),
        }
    }

    pub(crate) fn meta_info(&self, id: &str, e2e_latency: Option<f64>) -> api::GenerateMetaInfo {
        let mut meta = api::GenerateMetaInfo {
            id: id.to_owned(),
            prompt_tokens: self.prompt_tokens,
            completion_tokens: self.completion_tokens,
            finish_reason: self.finish_reason.as_ref().map(finish_reason),
            e2e_latency,
            cached_tokens: self.cached_tokens,
            reasoning_tokens: self.reasoning_tokens,
            weight_version: self.weight_version.as_deref().map(str::to_owned),
            // On device unless a chunk said otherwise.
            cached_tokens_details: self
                .extras
                .as_deref()
                .and_then(|extras| extras.cached_tokens_details.clone())
                .or_else(|| CachedTokensDetails::on_device(self.cached_tokens))
                .map(cached_tokens_details),
            dp_rank: self.dp_rank,
            ..Default::default()
        };
        let Some(extras) = self.extras.as_deref() else {
            return meta;
        };

        meta.weight_versions =
            visible_weight_versions(&extras.weight_versions, self.completion_tokens);
        if let Some(span) = meta.weight_versions.last() {
            meta.weight_version = Some(span.version.clone());
        }
        let nonzero = |count: u32| (count != 0).then_some(count);
        meta.image_tokens = nonzero(extras.image_tokens);
        meta.audio_tokens = nonzero(extras.audio_tokens);
        meta.video_tokens = nonzero(extras.video_tokens);

        // Python always sets input and output token logprobs together, including
        // the empty input list emitted by a disaggregated decode node.
        if !extras.out_lp_val.is_empty() || !extras.in_lp_val.is_empty() {
            meta.output_token_logprobs = Some(logprob_entries(
                &extras.out_lp_val,
                &extras.out_lp_idx,
                opt_texts(&extras.out_lp_txt),
            ));
            meta.input_token_logprobs = Some(logprob_entries(
                &extras.in_lp_val,
                &extras.in_lp_idx,
                opt_texts(&extras.in_lp_txt),
            ));
        }
        if !extras.out_top_lens.is_empty() {
            meta.output_top_logprobs = ragged_logprob_rows(
                |j| extras.out_top_val.get(j).copied(),
                |j| extras.out_top_idx.get(j).copied(),
                &extras.out_top_lens,
                opt_texts(&extras.out_top_txt),
            );
        }
        if !extras.in_top_lens.is_empty() {
            meta.input_top_logprobs = ragged_logprob_rows(
                |j| extras.in_top_val.get(j),
                |j| extras.in_top_idx.get(j),
                &extras.in_top_lens,
                opt_texts(&extras.in_top_txt),
            );
        }
        if !extras.out_tid_lens.is_empty() {
            meta.output_token_ids_logprobs = ragged_logprob_rows(
                |j| extras.out_tid_val.get(j).copied(),
                |j| extras.out_tid_idx.get(j).copied(),
                &extras.out_tid_lens,
                opt_texts(&extras.out_tid_txt),
            );
        }
        if !extras.in_tid_lens.is_empty() {
            meta.input_token_ids_logprobs = ragged_logprob_rows(
                |j| extras.in_tid_val.get(j).copied(),
                |j| extras.in_tid_idx.get(j).copied(),
                &extras.in_tid_lens,
                opt_texts(&extras.in_tid_txt),
            );
        }
        if !extras.hidden_lens.is_empty() {
            meta.hidden_states = Some(hidden_states(
                &extras.hidden_val,
                &extras.hidden_lens,
                &extras.hidden_kinds,
            ));
        }
        meta
    }
}

fn cached_tokens_details(details: CachedTokensDetails) -> api::CachedTokensDetails {
    api::CachedTokensDetails {
        device: details.device,
        host: details.host,
        storage: details.storage,
        storage_backend: details.storage_backend.as_deref().map(str::to_owned),
    }
}

/// Python's `add_weight_versions_to_meta_info`: the spans that start inside
/// the completion (and the first one, even for an empty completion), each
/// clipped to it.
fn visible_weight_versions(
    spans: &[WeightVersionSpan],
    completion_tokens: u64,
) -> Vec<api::WeightVersionSpan> {
    spans
        .iter()
        .filter(|span| span.start == 0 || span.start < completion_tokens)
        .map(|span| api::WeightVersionSpan {
            version: span.version.clone(),
            start: span.start as i64,
            end: span.end.min(completion_tokens) as i64,
        })
        .collect()
}

/// A decoded-text column becomes the entries' text source only when populated.
fn opt_texts(texts: &[String]) -> Option<&[String]> {
    (!texts.is_empty()).then_some(texts)
}

/// One `[logprob, token_id, text]` entry.
fn logprob_entry(value: f32, token_id: i32, text: Option<&String>) -> api::LogprobEntry {
    api::LogprobEntry {
        // The scheduler's NaN sentinel means "no logprob at this position".
        logprob: (!value.is_nan()).then(|| f64::from(value)),
        token_id: i64::from(token_id),
        text: text.cloned(),
    }
}

fn logprob_entries(
    values: &[f32],
    token_ids: &[i32],
    texts: Option<&[String]>,
) -> api::LogprobEntries {
    let entries = values
        .iter()
        .zip(token_ids)
        .enumerate()
        .map(|(j, (&value, &token_id))| {
            logprob_entry(value, token_id, texts.and_then(|texts| texts.get(j)))
        })
        .collect();
    api::LogprobEntries { entries }
}

/// Ragged top-k / requested-token rows: one per position, null where that
/// position's length is zero. `value(j)` and `token_id(j)` read entry `j`.
fn ragged_logprob_rows(
    value: impl Fn(usize) -> Option<f32>,
    token_id: impl Fn(usize) -> Option<i32>,
    lengths: &[u32],
    texts: Option<&[String]>,
) -> Vec<api::NullableTopLogprobs> {
    let mut rows = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for &length in lengths {
        let length = length as usize;
        let row = (length > 0).then(|| {
            // Bounds checks turn malformed parallel columns into a shortened
            // row instead of panicking a transport worker.
            let entries = (offset..offset + length)
                .filter_map(|j| {
                    Some(logprob_entry(
                        value(j)?,
                        token_id(j)?,
                        texts.and_then(|texts| texts.get(j)),
                    ))
                })
                .collect();
            api::TopLogprobRow { entries }
        });
        rows.push(api::NullableTopLogprobs { row });
        offset += length;
    }
    rows
}

/// Rebuild Python's hidden-state value from flat values and the rows' lengths
/// and kinds: the one vector of a `"last"` request, or a list whose items are
/// vectors (decode steps) and matrices (prefill steps).
fn hidden_states(values: &[f32], lengths: &[u32], kinds: &[u32]) -> api::HiddenStates {
    use api::{hidden_state_item::Value as Item, hidden_states::Value};
    let mut rows = Vec::with_capacity(lengths.len());
    let mut offset = 0usize;
    for &length in lengths {
        let length = length as usize;
        let values = values
            .get(offset..offset + length)
            .unwrap_or(&[])
            .iter()
            .copied()
            .map(f64::from)
            .collect();
        rows.push(api::HiddenStateRow { values });
        offset += length;
    }
    if kinds == [HIDDEN_ROW_WHOLE] {
        return api::HiddenStates {
            value: rows.pop().map(Value::Last),
        };
    }
    let mut items: Vec<api::HiddenStateItem> = Vec::with_capacity(rows.len());
    for (row, &kind) in rows.into_iter().zip(kinds) {
        let open = items.last_mut().and_then(|item| item.value.as_mut());
        let value = match (kind, open) {
            (HIDDEN_ROW_MATRIX_NEXT, Some(Item::Matrix(matrix))) => {
                matrix.rows.push(row);
                continue;
            }
            (HIDDEN_ROW_MATRIX_FIRST, _) => Item::Matrix(api::HiddenStateRows { rows: vec![row] }),
            // `HIDDEN_ROW_VECTOR`: `for_each_chunk` admits no other kind here,
            // and no `HIDDEN_ROW_MATRIX_NEXT` outside a matrix.
            _ => Item::Vector(row),
        };
        items.push(api::HiddenStateItem { value: Some(value) });
    }
    api::HiddenStates {
        value: Some(Value::Items(api::HiddenStateItems { items })),
    }
}

fn finish_reason(reason: &FinishReason) -> api::FinishReason {
    use api::finish_reason::Kind;
    let kind = match reason {
        FinishReason::Known(FinishKind::Stop(stop)) => Kind::Stop(api::FinishStop {
            matched: stop.matched.as_ref().map(matched_value),
        }),
        FinishReason::Known(FinishKind::Length {
            length,
            ignored_stop,
        }) => Kind::Length(api::FinishLength {
            length: *length,
            ignored_stop: ignored_stop.as_deref().map(|stop| api::IgnoredStop {
                position: stop.position,
            }),
        }),
        FinishReason::Known(FinishKind::Abort(abort)) if abort.extra.is_empty() => {
            Kind::Abort(Box::new(api::FinishAbort {
                message: abort.message.clone(),
                status_code: abort.status_code.map(u32::from),
                err_type: abort.err_type.clone(),
            }))
        }
        // The schema's abort has no other keys: written as the scheduler sent
        // it, less the `error_frame` a stream ends on.
        FinishReason::Known(FinishKind::Abort(_)) => {
            Kind::Unknown(serde_json::to_string(reason).unwrap_or_default())
        }
        // The passthrough arm keeps the raw map as JSON text, the proto's own
        // encoding for a `type` this build does not know.
        FinishReason::Unknown(fields) => {
            Kind::Unknown(serde_json::to_string(fields.as_ref()).unwrap_or_default())
        }
    };
    api::FinishReason { kind: Some(kind) }
}

fn matched_value(matched: &Matched) -> api::Matched {
    use api::matched::Value;
    let value = match matched {
        Matched::Token(token) => Value::Token(*token),
        Matched::Str(text) => Value::Str(text.clone()),
        Matched::Tokens(ids) => Value::Tokens(api::MatchedTokens { ids: ids.clone() }),
    };
    api::Matched { value: Some(value) }
}

/// One case of `testdata/frame_metadata.json` (built by Python's
/// `build_rust_frame_metadata_fixture`), and the events its frame decodes to.
#[cfg(test)]
pub(crate) fn frame_metadata_case(name: &str) -> (serde_json::Value, Vec<ChunkEvent>) {
    use crate::message::response::{for_each_chunk, frame_decode_batch_cols};

    let fixture: serde_json::Value =
        serde_json::from_str(include_str!("../../../testdata/frame_metadata.json")).unwrap();
    let case = fixture[name].clone();
    let bytes = |hex: &serde_json::Value| -> Vec<u8> {
        let hex = hex.as_str().unwrap_or_default();
        (0..hex.len())
            .step_by(2)
            .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
            .collect()
    };
    let data = bytes(&case["data"]);
    let framed = frame_decode_batch_cols(&bytes(&case["header"]), &[data.as_slice()]);
    let mut events = Vec::new();
    assert!(for_each_chunk(&framed.slice(1..), |event| events.push(event)).ok);
    (case, events)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::response::ChunkExtras;

    fn json<T: serde::Serialize>(value: &T) -> serde_json::Value {
        serde_json::to_value(value).unwrap()
    }

    /// Python parity pinned on the typed shape: a NaN logprob is a null slot,
    /// input logprobs are set together with output ones, and a zero-length
    /// top-k position is a null row rather than an empty one.
    #[test]
    fn meta_info_keeps_the_native_null_conventions() {
        let extras = ChunkExtras {
            out_lp_val: vec![f32::NAN, -0.5],
            out_lp_idx: vec![7, 8],
            out_top_val: vec![-0.1],
            out_top_idx: vec![9],
            out_top_lens: vec![0, 1],
            ..Default::default()
        };
        let output = CoreOutput {
            extras: Some(Box::new(extras)),
            ..Default::default()
        };

        let meta = output.meta_info("rid", None);
        let entries = meta.output_token_logprobs.unwrap().entries;
        assert_eq!(entries[0].logprob, None);
        assert_eq!(entries[1].logprob, Some(f64::from(-0.5_f32)));
        assert_eq!(entries[1].token_id, 8);
        assert_eq!(meta.input_token_logprobs.unwrap().entries, []);
        assert!(meta.output_top_logprobs[0].row.is_none());
        let row = meta.output_top_logprobs[1].row.as_ref().unwrap();
        assert_eq!(row.entries[0].token_id, 9);
        assert!(meta.input_top_logprobs.is_empty());
    }

    /// Hidden states leave with the nesting Python gave them: a prefill item
    /// is a matrix with one row per token, a decode item is one vector, and a
    /// `"last"` request's value is the vector itself.
    #[test]
    fn hidden_states_keep_python_nesting() {
        use crate::message::response::{
            HIDDEN_ROW_MATRIX_FIRST as MATRIX_FIRST, HIDDEN_ROW_MATRIX_NEXT as MATRIX_NEXT,
            HIDDEN_ROW_VECTOR as VECTOR, HIDDEN_ROW_WHOLE as WHOLE,
        };
        let meta = |hidden_val: Vec<f32>, hidden_lens, hidden_kinds| {
            let output = CoreOutput {
                extras: Some(Box::new(ChunkExtras {
                    hidden_val,
                    hidden_lens,
                    hidden_kinds,
                    ..Default::default()
                })),
                ..Default::default()
            };
            json(&output.meta_info("rid", None))
        };
        let values = vec![0.5, 0.25, -1.0, 2.0, 4.0, 8.0];
        // Two prefill tokens, then one decode step.
        assert_eq!(
            meta(
                values.clone(),
                vec![2, 2, 2],
                vec![MATRIX_FIRST, MATRIX_NEXT, VECTOR]
            )["hidden_states"],
            serde_json::json!([[[0.5, 0.25], [-1.0, 2.0]], [4.0, 8.0]])
        );
        // One prefill token (the rest of the prompt was cached) stays a matrix.
        assert_eq!(
            meta(
                values.clone(),
                vec![2, 2, 2],
                vec![MATRIX_FIRST, VECTOR, VECTOR]
            )["hidden_states"],
            serde_json::json!([[[0.5, 0.25]], [-1.0, 2.0], [4.0, 8.0]])
        );
        // A second prefill starts a new matrix.
        assert_eq!(
            meta(
                values.clone(),
                vec![2, 2, 2],
                vec![MATRIX_FIRST, MATRIX_FIRST, MATRIX_NEXT]
            )["hidden_states"],
            serde_json::json!([[[0.5, 0.25]], [[-1.0, 2.0], [4.0, 8.0]]])
        );
        assert_eq!(
            meta(values, vec![6], vec![WHOLE])["hidden_states"],
            serde_json::json!([0.5, 0.25, -1.0, 2.0, 4.0, 8.0])
        );
        assert!(meta(vec![], vec![], vec![]).get("hidden_states").is_none());
    }

    /// A request's cached tokens by tier survive the fold of a frame that
    /// carries none (a scheduler abort); before any, its hits are on device.
    #[test]
    fn cached_tokens_details_survive_an_abort() {
        let details = CachedTokensDetails {
            device: 1,
            host: 2,
            storage: Some(3),
            storage_backend: Some(Arc::from("HiCacheFile")),
        };
        let streamed = CoreOutput {
            cached_tokens: 6,
            extras: Some(Box::new(ChunkExtras {
                cached_tokens_details: Some(details),
                ..Default::default()
            })),
            ..Default::default()
        };
        let aborted = CoreOutput {
            cached_tokens: 6,
            extras: Some(Box::new(ChunkExtras {
                abort_output: true,
                ..Default::default()
            })),
            ..Default::default()
        };
        assert_eq!(
            json(&aborted.meta_info("rid", None))["cached_tokens_details"],
            serde_json::json!({"device": 6, "host": 0})
        );
        let mut output = CoreOutput::default();
        output.append_delta(&streamed);
        output.append_delta(&aborted);
        assert_eq!(
            json(&output.meta_info("rid", None))["cached_tokens_details"],
            serde_json::json!({"device": 1, "host": 2, "storage": 3, "storage_backend": "HiCacheFile"})
        );
    }

    /// The JSON the schema renders is SGLang's `[logprob, token_id, text]`
    /// tuple list, with the text slot null unless `return_text_in_logprobs`
    /// supplied a text column, and null positions in the ragged families.
    #[test]
    fn logprob_json_keeps_the_tuple_shape() {
        let texts = vec!["a".to_string(), "b".to_string()];
        assert_eq!(
            json(&logprob_entries(&[-0.5, -1.5], &[10, 20], None)),
            serde_json::json!([[-0.5f32, 10, null], [-1.5f32, 20, null]])
        );
        assert_eq!(
            json(&logprob_entries(&[-0.5, -1.5], &[10, 20], Some(&texts))),
            serde_json::json!([[-0.5f32, 10, "a"], [-1.5f32, 20, "b"]])
        );
        assert_eq!(
            json(&ragged_logprob_rows(
                |_| Some(-0.3),
                |_| Some(9),
                &[0, 1],
                None
            )),
            serde_json::json!([null, [[-0.3f32, 9, null]]])
        );
        // The NaN sentinel (the Python `None` logprob for the first prompt
        // token) is a null logprob with its token id preserved.
        assert_eq!(
            json(&ragged_logprob_rows(
                |_| Some(f32::NAN),
                |_| Some(7),
                &[1],
                None
            )),
            serde_json::json!([[[null, 7, null]]])
        );
        assert!(opt_texts(&[]).is_none());
        assert_eq!(opt_texts(&texts), Some(texts.as_slice()));
    }

    /// The weight-version, media-count, cached-token-split and request-stats
    /// columns, as Python's `push_generation` and `push_abort` send them,
    /// render the `meta_info` keys Python's TokenizerManager derives from the
    /// same values (`testdata/frame_metadata.json`, built by
    /// `build_rust_frame_metadata_fixture`): spans on a terminal frame, clipped
    /// to the completion the client received, the launch version before one,
    /// and only nonzero media counts, also behind a frame's logprob columns;
    /// the cached tokens by tier, with and without a storage tier attached,
    /// on device without a split; a finished request's stats, keys in
    /// Python's order, and none for a running request, a frame without the
    /// column, or the abort; the scheduler's decode latency reaches its row,
    /// and only the abort is marked as ended outside the output stream.
    #[test]
    fn frame_metadata_matches_python() {
        let keys = |output: &CoreOutput| {
            let meta = json(&output.meta_info("rid", None));
            let mut keys = serde_json::Map::new();
            for key in [
                "weight_version",
                "weight_versions",
                "image_tokens",
                "audio_tokens",
                "video_tokens",
                "cached_tokens_details",
            ] {
                if let Some(value) = meta.get(key) {
                    keys.insert(key.into(), value.clone());
                }
            }
            serde_json::Value::Object(keys)
        };
        let launch = Some(Arc::<str>::from("launch"));

        for name in [
            "batch",
            "logprob_batch",
            "host_tier",
            "storage_tier",
            "request_stats",
        ] {
            let (batch, events) = super::frame_metadata_case(name);
            assert_eq!(events.len(), batch["meta_info"].as_object().unwrap().len());
            for event in events {
                let rid = event.rid.as_str().to_owned();
                assert!(!event.extras.as_deref().is_some_and(|e| e.abort_output));
                let completion_tokens = event.token_ids.len() as u64;
                let mut output = CoreOutput::from(event);
                let request_stats = output.take_request_stats();
                let expected = &batch["request_stats"][&rid];
                assert_eq!(
                    request_stats
                        .as_ref()
                        .map(|RequestStats(stats)| stats.keys().collect()),
                    expected
                        .as_object()
                        .map(|stats| stats.keys().collect::<Vec<_>>()),
                    "{name} {rid}"
                );
                assert_eq!(
                    request_stats.map_or(serde_json::Value::Null, |RequestStats(stats)| {
                        serde_json::Value::Object(stats)
                    }),
                    *expected,
                    "{name} {rid}"
                );
                output.weight_version = launch.clone();
                output.completion_tokens = completion_tokens;
                assert_eq!(keys(&output), batch["meta_info"][&rid], "{name} {rid}");
                assert_eq!(
                    output.scheduler_decode_latency(),
                    batch["decode_latencies"][&rid]
                        .as_f64()
                        .map(std::time::Duration::from_secs_f64),
                    "{name} {rid}"
                );
                if rid == "logprobs" {
                    let meta = json(&output.meta_info(&rid, None));
                    assert_eq!(
                        meta["output_token_logprobs"],
                        serde_json::json!([[-0.5, 7, null], [-0.25, 8, null]])
                    );
                }
            }
        }

        // A scheduler abort folds into what the stream already sent, and its
        // spans are clipped to those tokens. Python reports no cached-token
        // details for it.
        let (abort, mut events) = super::frame_metadata_case("abort");
        let mut aborted = CoreOutput {
            weight_version: launch.clone(),
            completion_tokens: abort["completion_tokens"].as_u64().unwrap(),
            ..Default::default()
        };
        let event = events.pop().unwrap();
        assert!(
            event
                .extras
                .as_deref()
                .is_some_and(|e| e.abort_output && e.request_stats.is_none())
        );
        let mut delta = CoreOutput::from(event);
        delta.weight_version = launch;
        aborted.append_delta(&delta);
        let mut aborted_keys = keys(&aborted);
        aborted_keys
            .as_object_mut()
            .unwrap()
            .remove("cached_tokens_details");
        assert_eq!(aborted_keys, abort["meta_info"]);
    }

    /// `output_ids` is on every frame, as Python's `/generate` output dict
    /// always carries it: an empty list for a frame without tokens (a
    /// zero-token finish, such as a `max_new_tokens: 0` scoring read, or a
    /// text-only delta), so clients that require the key keep working.
    #[test]
    fn output_ids_stay_on_a_frame_without_tokens() {
        let finished = CoreOutput {
            finish_reason: serde_json::from_value(
                serde_json::json!({"type": "length", "length": 0}),
            )
            .expect("finish reason must parse"),
            prompt_tokens: 3,
            ..Default::default()
        };
        let frame = finished.frame("rid", None, Some(0.25));
        assert_eq!(frame.output_ids, Some(api::TokenIds { ids: Vec::new() }));
        let body = json(&frame);
        assert_eq!(body["output_ids"], serde_json::json!([]));
        assert_eq!(
            body.as_object().unwrap().keys().collect::<Vec<_>>(),
            ["text", "meta_info", "output_ids"]
        );

        let text_only = CoreOutput {
            text: "a".into(),
            ..Default::default()
        };
        let body = json(&text_only.frame("rid", Some(1), None));
        assert_eq!(body["output_ids"], serde_json::json!([]));
        assert_eq!(body["index"], 1);

        let with_tokens = CoreOutput {
            token_ids: vec![4, 5],
            ..Default::default()
        };
        assert_eq!(
            json(&with_tokens.frame("rid", None, None))["output_ids"],
            serde_json::json!([4, 5])
        );
    }

    /// A trimmed stop token stays in the accumulated `token_ids` but out of the
    /// parser view, which must line up with the accumulated text. A stop token
    /// kept in the text (`no_stop_trim`) stays in both.
    #[test]
    fn stop_trimmed_token_ids_exclude_only_a_trimmed_stop_token() {
        for (stop_token_trimmed, expected) in [(true, &[1, 2][..]), (false, &[1, 2, 3][..])] {
            let mut output = CoreOutput {
                token_ids: vec![1],
                ..Default::default()
            };
            assert_eq!(output.stop_trimmed_token_ids(), [1]);

            output.append_delta(&CoreOutput {
                token_ids: vec![2, 3],
                finish_reason: serde_json::from_value(
                    serde_json::json!({"type": "stop", "matched": 3}),
                )
                .expect("finish reason must parse"),
                stop_token_trimmed,
                ..Default::default()
            });
            assert_eq!(output.token_ids, [1, 2, 3]);
            assert_eq!(output.stop_trimmed_token_ids(), expected);
        }
    }

    /// A finish type this build does not know still reaches the client, as
    /// the JSON text the proto's passthrough arm carries.
    #[test]
    fn unknown_finish_reason_passes_through_as_json_text() {
        let reason: FinishReason =
            serde_json::from_value(serde_json::json!({"type": "novel", "detail": 3})).unwrap();
        let api::FinishReason {
            kind: Some(api::finish_reason::Kind::Unknown(text)),
        } = finish_reason(&reason)
        else {
            panic!("unknown type takes the passthrough arm");
        };
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            serde_json::json!({"type": "novel", "detail": 3})
        );
    }

    /// An abort maps to the schema's abort only without other keys, which
    /// `FinishAbort` cannot carry; with them it is the passthrough arm's JSON
    /// text, other keys kept and `error_frame` left out.
    #[test]
    fn abort_with_other_keys_passes_through_as_json_text() {
        let abort = serde_json::json!({
            "type": "abort",
            "message": "backend lost",
            "status_code": null,
            "err_type": "media",
        });
        let mut with_frame = abort.clone();
        with_frame["error_frame"] = serde_json::json!({"message": "unsanitized"});
        let reason: FinishReason = serde_json::from_value(with_frame).unwrap();
        assert_eq!(
            finish_reason(&reason).kind,
            Some(api::finish_reason::Kind::Abort(Box::new(
                api::FinishAbort {
                    message: Some("backend lost".into()),
                    status_code: None,
                    err_type: Some("media".into()),
                }
            )))
        );

        let mut with_keys = abort.clone();
        with_keys["origin"] = "backend-1".into();
        with_keys["error_frame"] = serde_json::json!({"message": "unsanitized"});
        let reason: FinishReason = serde_json::from_value(with_keys).unwrap();
        let api::FinishReason {
            kind: Some(api::finish_reason::Kind::Unknown(text)),
        } = finish_reason(&reason)
        else {
            panic!("an abort with other keys takes the passthrough arm");
        };
        let mut expected = abort;
        expected["origin"] = "backend-1".into();
        assert_eq!(
            serde_json::from_str::<serde_json::Value>(&text).unwrap(),
            expected
        );
    }
}
