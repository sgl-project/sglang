//! The `/generate` request path: the HTTP body and its per-request fan-out
//! ([`GenerateBody`] → [`GenerateRequest`]s).

use std::collections::{BTreeMap, HashSet};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, LazyLock, Mutex, MutexGuard, OnceLock, PoisonError};
use std::time::{Duration, SystemTime, UNIX_EPOCH};

use bytes::Bytes;
use itertools::izip;

use super::buffers::Buffer;
use super::io_struct::{ControlRequest, TokenizedGenerateReqInput};
use super::multimodal::{self, MmItem};
use super::response::ResponseSink;
use super::sampling::SamplingParams;
use super::types::{OneOrMany, OneOrManyItem, TokenIds};
use super::wire;
use crate::message::config::ServerArgs;
use crate::message::ids::Rid;
use crate::tokenizer_manager::channel::Unpushed;
use crate::utils::fsm::RequestState;
use crate::utils::{environ::env_i64, error::Error};
use sglang_api_types::api::v1 as api_v1;
use sglang_processor::dynamo_renderer::RenderedPrompt;

/// Hard cap on how many scheduler requests one `/generate` HTTP call may expand
/// into. Every column below is allocated per item before anything is dispatched,
/// so this bounds the work — and the resident memory — a single call can ask for.
///
/// NOT a concurrency limit: it is a pure function of the body being parsed, so
/// separate HTTP calls never interact with it.
///
/// Read once from `SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ` (registered in
/// `python/sglang/srt/environ.py`, which owns the default). Memoized because the
/// value is process-static — Python sets it before launching this server — and a
/// per-request `env::var` would take a lock on the hot path for a constant.
static MAX_BATCH_REQS_PER_HTTP_REQ: LazyLock<i64> =
    LazyLock::new(|| env_i64("SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ", 4096));

/// [`MAX_BATCH_REQS_PER_HTTP_REQ`]; a negative value disables it.
pub(crate) fn max_batch_reqs_per_http_req() -> i64 {
    *MAX_BATCH_REQS_PER_HTTP_REQ
}

fn batch_size_exceeds_limit(batch_size: usize, limit: i64) -> bool {
    limit >= 0 && batch_size as u128 > limit as u128
}

/// Hard cap on the total bytes a broadcast value may clone into the batch (see
/// the `One` arms of the fan-out).
const MAX_BROADCAST_CLONE_BYTES: usize = 64 << 20;

/// Live heap per byte of serialized JSON. Measured across shapes at 1.0–7.0×
/// (`serde_json::Value` pays for enum tags, `String` headers and map nodes that
/// the wire form does not); 8 is the ceiling of that range, not a worst case.
const JSON_TO_HEAP_FACTOR: usize = 8;

/// Validate, normalize and fan the `/generate` wire request into one
/// [`GenerateRequest`] per prompt + `is_batch` (list form -- a 1-element list
/// is still a batch -> JSON array response). The Rust counterpart of Python
/// `GenerateReqInput.normalize_batch_and_arguments`; an invalid/inconsistent
/// batch is [`Error::Validation`], which the HTTP adapter surfaces as 400.
///
/// The wire type is the generated `sglang_api_types` request (the schema is
/// the contract); its carriers become the internal ones through `message::wire`
/// on the way in.
#[derive(Clone, Debug, Default)]
pub struct GenerationPolicy {
    lora_ids: BTreeMap<String, String>,
    enable_strict_thinking: bool,
}

impl From<&ServerArgs> for GenerationPolicy {
    fn from(args: &ServerArgs) -> Self {
        Self {
            lora_ids: args.lora_ids.clone(),
            enable_strict_thinking: args.enable_strict_thinking,
        }
    }
}

/// Whether Python reads `value` (one value, or one per prompt) as set: `set`
/// holds for the value, or for the entry of one of a batch's `n` prompts
/// (Python reads no entry past them). A list sent with a single prompt is set
/// unless empty, as Python tests the list itself.
fn is_set<T: OneOrManyItem>(
    value: Option<OneOrMany<T>>,
    batch: Option<usize>,
    set: impl Fn(&T) -> bool,
) -> bool {
    match (value, batch) {
        (None, _) => false,
        (Some(OneOrMany::One(item)), _) => set(&item),
        (Some(OneOrMany::Many(items)), Some(n)) => items.iter().take(n).any(set),
        (Some(OneOrMany::Many(items)), None) => !items.is_empty(),
    }
}

/// `GenerateReqInput` fields outside the schema that Python acts on, so
/// dropping one would silently change the answer. Decoding drops unknown keys,
/// so the `/generate` handler checks these on the raw body: a set value is a
/// 400, and an unset one passes (`null`, `false`, `""`, a watermark config
/// with `enabled: false`, or a list of only those, as a batch sends one per
/// prompt). `test_parity.py` classifies every field outside the schema,
/// including the ones dropped by design.
pub(crate) const REFUSED_BODY_FIELDS: [&str; 4] = [
    "decision_layout",
    "token_ids_logprob_rows",
    "token_indices_to_pool",
    "watermark",
];

/// A 400 for the first of [`REFUSED_BODY_FIELDS`] a raw `/generate` body sets.
pub fn check_refused_body_fields(body: &serde_json::Value) -> Result<(), Error> {
    fn set(value: &serde_json::Value) -> bool {
        match value {
            serde_json::Value::Null | serde_json::Value::Bool(false) => false,
            serde_json::Value::String(text) => !text.is_empty(),
            serde_json::Value::Array(items) => items.iter().any(set),
            // Python serves a watermark config that turns watermarking off.
            serde_json::Value::Object(config) => {
                config.get("enabled") != Some(&serde_json::Value::Bool(false))
            }
            _ => true,
        }
    }
    let refused = REFUSED_BODY_FIELDS
        .into_iter()
        .find(|field| body.get(field).is_some_and(set));
    refused.map_or(Ok(()), |field| Err(unsupported_field(field)))
}

/// The 400 for a field Python acts on and this server does not.
fn unsupported_field(field: &str) -> Error {
    Error::Validation(format!("{field} is not supported by the Rust server"))
}

/// Python `_admit_rids`: the scheduler reads this prefix as a health probe, so
/// such a request is dropped while it is busy and never answered. Checked on
/// the RAW string, before `from_client` appends its suffix after the prefix.
fn reject_reserved_rid(rid: &str) -> Result<(), Error> {
    use crate::message::ids::HEALTH_CHECK_RID_PREFIX;
    if rid.starts_with(HEALTH_CHECK_RID_PREFIX) {
        return Err(Error::Validation(format!(
            "The rid must not start with the reserved prefix {HEALTH_CHECK_RID_PREFIX:?}."
        )));
    }
    Ok(())
}

pub fn into_requests(
    req: api_v1::GenerateRequest,
    policy: &GenerationPolicy,
) -> Result<(Vec<GenerateRequest>, bool), Error> {
    let api_v1::GenerateRequest {
        rid,
        text,
        input_ids,
        stream,
        sampling_params,
        return_logprob,
        logprob_start_len,
        top_logprobs_num,
        token_ids_logprob,
        return_hidden_states,
        return_text_in_logprobs,
        bootstrap_host,
        bootstrap_port,
        bootstrap_room,
        bootstrap_pair_key,
        decode_tp_size,
        routed_dp_rank,
        disagg_prefill_dp_rank,
        image_data,
        encoder_handoff,
        mm_hashes,
        mm_routing_labels,
        video_data,
        audio_data,
        lora_path,
        routing_key,
        priority,
        require_reasoning,
        initial_reasoning_state,
        max_thinking_tokens,
        kv_hints,
        extra_key,
        cache_salt,
        session_id,
        session_params,
        custom_logit_processor,
        return_sampling_mask,
        return_prompt_token_ids,
        // Named one by one, with no `..` rest, so a field the schema gains
        // fails to compile here until it is read, refused, or dropped below
        // with why.
        //
        // Ignored by design: Python adds these to its metric labels only under
        // `--tokenizer-metrics-allowed-custom-labels`, which Rust-server mode
        // refuses at startup.
        custom_labels: _,
        // Ignored by design: read only by multimodal processors (Unlimited-OCR
        // for `images_config`, LLaVA for `modalities`) of models with no Rust
        // pipeline, which Rust-server mode refuses at startup.
        images_config: _,
        modalities: _,
        // Ignored by design: Python reads it only with `return_routed_experts`
        // set, which matters only under `--enable-return-routed-experts`,
        // refused at startup. Known difference: with `return_routed_experts`
        // set, Python still 400s a start outside the prompt; this server
        // accepts it.
        routed_experts_start_len: _,
    } = req;
    if let Some(state) = initial_reasoning_state.as_deref()
        && !matches!(state, "closed" | "open" | "self_opened")
    {
        return Err(Error::Validation(format!(
            "invalid initial_reasoning_state {state:?}; expected 'closed', 'open', or 'self_opened'"
        )));
    }
    // Python's `SessionParams(**obj.session_params)`: an object with these
    // fields only, and never alongside the top-level `session_id`.
    let session_params = session_params
        .map(|text| SessionParams::parse(&text))
        .transpose()
        .map_err(Error::Validation)?;
    if session_id.is_some() && session_params.is_some() {
        return Err(Error::Validation(
            "session_id and session_params cannot both be set.".into(),
        ));
    }
    let in_session = session_params
        .as_ref()
        .is_some_and(|params| params.id.is_some());
    let rid = rid.and_then(wire::string_or_list);
    let text = text.and_then(wire::string_or_list);
    let input_ids = input_ids.and_then(wire::token_ids_or_list);
    let stream = stream.unwrap_or(false);
    let sampling_params = sampling_params
        .map(wire::sampling_params_or_list)
        .transpose()
        .map_err(Error::Validation)?
        .flatten();
    let return_logprob = return_logprob.and_then(wire::bool_or_list);
    let logprob_start_len = logprob_start_len.and_then(wire::int64_or_list);
    let top_logprobs_num = top_logprobs_num.and_then(wire::int64_or_list);
    let token_ids_logprob = token_ids_logprob.and_then(wire::token_ids_or_list);
    let return_hidden_states = return_hidden_states.and_then(wire::bool_or_list);
    let bootstrap_host = bootstrap_host.and_then(wire::optional_string_or_list);
    let bootstrap_port = bootstrap_port.and_then(wire::optional_int64_or_list);
    let bootstrap_room = bootstrap_room.and_then(wire::optional_int64_or_list);
    let bootstrap_pair_key = bootstrap_pair_key.and_then(wire::optional_string_or_list);
    let decode_tp_size = decode_tp_size.and_then(wire::optional_int64_or_list);
    let image_data = image_data.map(wire::media_input).transpose()?;
    let video_data = video_data.map(wire::media_input).transpose()?;
    let audio_data = audio_data.map(wire::media_input).transpose()?;
    let mm_hashes = mm_hashes.and_then(wire::string_list_or_list);
    let mm_routing_labels = mm_routing_labels.map(wire::mm_routing_labels);
    let extra_key = extra_key.and_then(wire::string_or_list);
    let cache_salt = cache_salt.and_then(wire::string_or_list);
    let lora_path = lora_path.and_then(wire::optional_string_or_list);

    if max_thinking_tokens.is_some() && !policy.enable_strict_thinking {
        return Err(Error::Validation(
            "max_thinking_tokens requires the server to be launched with --enable-strict-thinking"
                .into(),
        ));
    }

    // Cap the batch BEFORE the columns below allocate anything. Reading the
    // declared length off the input costs nothing; the previous placement (after
    // the match) had already allocated ~1.7 GiB for a 114 MiB body, most of it
    // the `vec![None; n]` twin column.
    let declared_n = match (&text, &input_ids) {
        (Some(OneOrMany::Many(v)), None) => v.len(),
        (None, Some(OneOrMany::Many(v))) => v.len(),
        _ => 1,
    };
    if batch_size_exceeds_limit(declared_n, *MAX_BATCH_REQS_PER_HTTP_REQ) {
        return Err(Error::Validation(format!(
            "batch size {declared_n} exceeds the maximum of {}",
            *MAX_BATCH_REQS_PER_HTTP_REQ
        )));
    }

    // Per-item (text, input_ids) columns + whether the input used list form.
    type Columns = (Vec<Option<String>>, Vec<Option<TokenIds>>, bool);
    // Exactly one of text / input_ids (Python `_validate_inputs`), and no
    // empty id list (Python `_determine_batch_size`).
    let (texts, id_lists, is_batch): Columns = match (text, input_ids) {
        (Some(_), Some(_)) => {
            return Err(Error::Validation(
                "provide either `text` or `input_ids`, not both".into(),
            ));
        }
        (None, None) => {
            return Err(Error::Validation(
                "either `text` or `input_ids` must be provided".into(),
            ));
        }
        (Some(OneOrMany::One(s)), None) => (vec![Some(s)], vec![None], false),
        (Some(OneOrMany::Many(v)), None) => {
            let n = v.len();
            (v.into_iter().map(Some).collect(), vec![None; n], true)
        }
        // `[]` parses as `One(vec![])` (one prompt with no ids), so the
        // `n == 0` guard below never sees it — reject it here, as Python's
        // `_determine_batch_size` does.
        (None, Some(OneOrMany::One(x))) => {
            // Inside a session the history may supply the whole prompt; the
            // scheduler rejects a request still empty after reconstruction.
            if x.is_empty() && !in_session {
                return Err(Error::Validation("input_ids cannot be empty".into()));
            }
            (vec![None], vec![Some(x)], false)
        }
        (None, Some(OneOrMany::Many(vv))) => {
            if vv.iter().any(|ids| ids.is_empty()) {
                return Err(Error::Validation(
                    "input_ids cannot be empty for any prompt in the batch".into(),
                ));
            }
            let n = vv.len();
            (vec![None; n], vv.into_iter().map(Some).collect(), true)
        }
    };
    let n = texts.len();
    if n == 0 {
        return Err(Error::Validation(
            "batch must contain at least one item".into(),
        ));
    }
    // Python acts on these, so dropping one would silently change the answer:
    // a value Python reads as set is a 400, and one it reads as unset passes:
    // `null`, `false`, an empty processor name, or a batch's list of those.
    let batch = is_batch.then_some(n);
    let unsupported = [
        (
            "custom_logit_processor",
            is_set(
                custom_logit_processor.and_then(wire::optional_string_or_list),
                batch,
                |name| name.as_deref().is_some_and(|name| !name.is_empty()),
            ),
        ),
        (
            "return_sampling_mask",
            is_set(
                return_sampling_mask.and_then(wire::bool_or_list),
                batch,
                |&on| on,
            ),
        ),
    ];
    if let Some((field, _)) = unsupported.iter().find(|(_, set)| *set) {
        return Err(unsupported_field(field));
    }

    // A list is per-item; a single object broadcasts to every item.
    let sps: Vec<SamplingParams> = match sampling_params {
        None => vec![SamplingParams::default(); n],
        Some(wire::SamplingInput::Many(v)) => {
            if v.len() != n {
                return Err(Error::Validation(format!(
                    "sampling_params list length {} does not match batch size {n}",
                    v.len()
                )));
            }
            v
        }
        Some(wire::SamplingInput::One(sp)) => {
            // Broadcasting deep-clones the client's params once per prompt,
            // heap and all — `stop`, `logit_bias` and `custom_params` (arbitrary
            // JSON) are still unnormalized client data here. The blow-up is
            // quadratic in the body: ~1 MB of `custom_params` broadcast to 200k
            // prompts is ~200 GB of clones, and a Rust allocation failure calls
            // `abort()`, which is uncatchable and takes the scheduler process
            // with it. Bound the product, not just `n`.
            // `n == 1` is not a broadcast, so skip the sizing entirely: measuring
            // it means serializing the client's whole `custom_params` to a
            // throwaway `String` on every single request. The callee's own
            // `n > 1` guard cannot prevent that — the cost is in the argument.
            if n > 1 {
                // Serialized bytes are NOT the clone cost: measured, 63.7 MiB of
                // JSON became ~1008 MiB of live heap once parsed into `Value`
                // nodes, `String`s and map entries. Scale by that measured factor
                // so the budget bounds memory rather than wire size.
                let per_clone = serde_json::to_string(&*sp)
                    .map_or(0, |s| s.len())
                    .saturating_mul(JSON_TO_HEAP_FACTOR);
                check_broadcast_budget(per_clone, n, "sampling_params")?;
            }
            vec![*sp; n]
        }
    };

    // rid: absent → mint one uuid per item here, so every request carries its
    // final rid from this point on; a single string fans out as `{rid}_{i}`
    // for a batch (Python `_normalize_batch`); a list is per-item.
    //
    // Every CLIENT-supplied rid goes through `Rid::from_client`, which appends a
    // uniquifier so two concurrent requests sharing an rid cannot collide on the
    // detok table. `client_facing` strips it back off for `meta_info.id`, so the
    // client sees exactly what it sent. Minted rids (`Rid::default`) are already
    // unique and are left bare.
    //
    // A session turn is the exception: the scheduler keys the session's turns
    // by rid, and a later turn names one through `session_params.rid`, so the
    // client's rid must reach the scheduler as sent. A collision is then the
    // client's to avoid, as it is under Python.
    //
    // So is an encoder handoff: the router's encoder keys its work by this rid,
    // and the receiver registers under it.
    let external_encoder = encoder_handoff.is_some();
    if external_encoder && rid.is_none() {
        return Err(Error::Validation(
            "encoder_handoff requires the rid the encoder was given".into(),
        ));
    }
    let client_rid = |r: &str| {
        if in_session || external_encoder {
            Rid::from(r.to_owned())
        } else {
            Rid::from_client(r)
        }
    };
    let rids: Vec<Rid> = match rid {
        None => (0..n).map(|_| Rid::default()).collect(),
        Some(OneOrMany::One(r)) if !is_batch => {
            reject_reserved_rid(&r)?;
            vec![client_rid(&r)]
        }
        Some(OneOrMany::One(r)) => {
            reject_reserved_rid(&r)?;
            check_broadcast_budget(r.len(), n, "rid")?;
            // Uniquify AFTER the `_{i}` split, so the split index stays part of
            // the rid the client gets back.
            (0..n).map(|i| client_rid(&format!("{r}_{i}"))).collect()
        }
        Some(OneOrMany::Many(v)) => {
            if !is_batch || v.len() != n {
                return Err(Error::Validation(format!(
                    "rid list length {} does not match batch size {n}",
                    v.len()
                )));
            }
            // Python `_validate_rid_uniqueness`. `from_client` below would make
            // even these unique, so this is parity rather than safety: Python
            // 400s a request that names one id twice, and echoing the same
            // `meta_info.id` on two entries of one batch response is useless to
            // the client regardless. Checked on the RAW strings, before the
            // uniquifier hides the duplication.
            {
                let mut seen = HashSet::with_capacity(v.len());
                let duplicates: Vec<&String> = v.iter().filter(|r| !seen.insert(*r)).collect();
                if !duplicates.is_empty() {
                    return Err(Error::Validation(format!(
                        "duplicate request IDs detected within the request: {duplicates:?}"
                    )));
                }
            }
            for r in &v {
                reject_reserved_rid(r)?;
            }
            v.iter().map(|r| client_rid(r)).collect()
        }
    };

    // Fans out exactly like the scalar options: one list broadcasts, a list of
    // lists is per item (Python `_normalize_batch`'s nested branch). Empties
    // are collapsed per item below, not here.
    let tid_logprobs = fan_out(token_ids_logprob, n, "token_ids_logprob")?;

    // Each logprob/hidden opt: absent → None for every item, a scalar
    // broadcasts, a list is per-item (Python `normalize_param`, plus a length
    // check Python lacks — it would `IndexError` later instead).
    let return_logprobs = fan_out(return_logprob, n, "return_logprob")?;
    let logprob_start_lens = fan_out(logprob_start_len, n, "logprob_start_len")?;
    let top_logprobs_nums = fan_out(top_logprobs_num, n, "top_logprobs_num")?;
    let return_hidden = fan_out(return_hidden_states, n, "return_hidden_states")?;

    let BootstrapColumns {
        bootstrap_hosts,
        bootstrap_ports,
        bootstrap_rooms,
    } = normalize_bootstrap_columns(bootstrap_host, bootstrap_port, bootstrap_room, n)?;
    let bootstrap_pair_keys = flatten_column(fan_out(bootstrap_pair_key, n, "bootstrap_pair_key")?);
    let decode_tp_sizes = flatten_column(fan_out(decode_tp_size, n, "decode_tp_size")?);
    // Python `_normalize_extra_key` / `_normalize_cache_salt`: one key
    // broadcasts, a list is per item (batch requests only), and an empty key
    // means none.
    let cache_key_column = |value: Option<OneOrMany<String>>, name: &str| {
        if !is_batch && matches!(value, Some(OneOrMany::Many(_))) {
            return Err(Error::Validation(format!(
                "{name} should be a string for a single request."
            )));
        }
        Ok::<Vec<Option<String>>, Error>(
            fan_out(value, n, name)?
                .into_iter()
                .map(|key| key.filter(|key| !key.is_empty()))
                .collect(),
        )
    };
    let extra_keys = cache_key_column(extra_key, "extra_key")?;
    let cache_salts = cache_key_column(cache_salt, "cache_salt")?;
    // `mm_hashes` has no batch form: honoring it only here would give the two
    // servers different prefix-cache keys for the same body. Reject instead of
    // dropping it silently as Python does — the field exists to align a
    // caller's keys, so ignoring it returns subtly wrong ones.
    let mm_hashes: Vec<String> = match mm_hashes {
        None => Vec::new(),
        Some(OneOrMany::One(hashes)) if hashes.is_empty() => Vec::new(),
        Some(_) if is_batch => {
            return Err(Error::Validation(
                "mm_hashes is not supported for batch requests; send one request per prompt".into(),
            ));
        }
        Some(OneOrMany::One(hashes)) => hashes,
        Some(OneOrMany::Many(_)) => {
            return Err(Error::Validation(
                "mm_hashes must be a flat list of hex strings for a single request".into(),
            ));
        }
    };
    // Multimodal columns; see `multimodal::fan_out` for the Python parity rules.
    let images = multimodal::fan_out(image_data, n, is_batch, "image_data")?;
    let videos = multimodal::fan_out(video_data, n, is_batch, "video_data")?;
    let audios = multimodal::fan_out(audio_data, n, is_batch, "audio_data")?;
    let routing_labels = mm_routing_labels_column(
        mm_routing_labels,
        is_batch,
        &images,
        &videos,
        &audios,
        encoder_handoff.as_deref(),
    )?;

    // Every column above is exactly `n` long, so zip them by value: each
    // request takes ownership of its cell, with no indexing or bounds checks.
    if let Some(value) = &routing_key {
        check_broadcast_budget(value.len(), n, "routing_key")?;
    }
    let lora_ids = flatten_column(fan_out(lora_path, n, "lora_path")?)
        .into_iter()
        .map(|name| resolve_lora_id(name, policy))
        .collect::<Result<Vec<_>, _>>()?;
    let kv_hints = kv_hints_column(kv_hints, n)?;
    let mut requests: Vec<GenerateRequest> = izip!(
        rids,
        texts,
        id_lists,
        sps,
        return_logprobs,
        logprob_start_lens,
        top_logprobs_nums,
        tid_logprobs,
        return_hidden,
        bootstrap_hosts,
        bootstrap_ports,
        bootstrap_rooms,
        bootstrap_pair_keys,
        decode_tp_sizes,
        extra_keys,
        cache_salts,
        images,
        videos,
        audios,
        routing_labels,
        lora_ids,
        kv_hints,
    )
    .map(
        |(
            rid,
            text,
            input_ids,
            sampling_params,
            return_logprob,
            logprob_start_len,
            top_logprobs_num,
            token_ids_logprob,
            return_hidden_states,
            bootstrap_host,
            bootstrap_port,
            bootstrap_room,
            bootstrap_pair_key,
            decode_tp_size,
            extra_key,
            cache_salt,
            image_data,
            video_data,
            audio_data,
            mm_routing_labels,
            lora_id,
            kv_hints,
        )| {
            let mut sampling_params = sampling_params;
            if let Some(max_thinking_tokens) = max_thinking_tokens {
                sampling_params
                    .custom_params
                    .get_or_insert_default()
                    .insert(
                        "thinking_budget".into(),
                        super::sampling::CustomParamValue::Unsigned(max_thinking_tokens),
                    );
            }
            GenerateRequest {
                rid,
                text,
                chat_prompt: None,
                input_ids,
                sampling_params,
                // The decoded request no longer shows which keys the client sent;
                // the adapter marks this from the body it received.
                max_new_tokens_defaulted: false,
                stream,
                // Python `GenerateReqInput` defaults.
                return_logprob: return_logprob.unwrap_or(false),
                logprob_start_len: logprob_start_len.unwrap_or(-1),
                top_logprobs_num: top_logprobs_num.unwrap_or(0),
                // `Some` here means "these ids were requested", so an empty list
                // collapses to None.
                token_ids_logprob: token_ids_logprob.filter(|ids| !ids.is_empty()),
                // A client that asks for the mask is refused above.
                return_sampling_mask: false,
                return_hidden_states: return_hidden_states.unwrap_or(false),
                return_text_in_logprobs,
                // Outside the schema: native `/generate` sets them from the body.
                flat_top_logprobs: FlatTopLogprobs::default(),
                bootstrap_host,
                bootstrap_port,
                bootstrap_room,
                bootstrap_pair_key,
                decode_tp_size,
                routed_dp_rank,
                disagg_prefill_dp_rank,
                extra_key,
                cache_salt,
                lora_id,
                session_id: session_id.clone(),
                session_params: session_params.clone(),
                routing_key: routing_key.clone(),
                priority,
                require_reasoning: require_reasoning.unwrap_or(false),
                initial_reasoning_state: initial_reasoning_state.clone(),
                prompt_token_ids: return_prompt_token_ids.then(PromptTokenIdsSlot::default),
                kv_hints,
                mm_routing_labels,
                mm: pack_mm(image_data, video_data, audio_data),
                mm_buffers: Vec::new(),
                // Native `/generate` sets it from a request extension.
                ext: None,
                // Native `/generate` sets it from its header.
                prefill_received_ts: None,
                dispatch_finish_time: DispatchFinishTime::default(),
                unpushed: None,
            }
        },
    )
    .collect();
    // The encoder pushes its embeddings to one receiver, keyed by this
    // request's rid. The scheduler reads the descriptor from this named buffer.
    if let Some(handoff) = encoder_handoff {
        let g = &mut requests[0];
        if is_batch || g.input_ids.is_none() || g.mm.is_some() || g.sampling_params.n != 1 {
            return Err(Error::Validation(
                "encoder_handoff requires one tokenized prompt, n=1 and no raw media".into(),
            ));
        }
        g.mm_buffers
            .push(Buffer::inline("epd.handoff", handoff.into_bytes()));
    }
    // Single requests only (batches rejected above). Malformed entries are
    // dropped here and warned about in `mm::apply_caller_hashes`, never a 400.
    if let Some(mm) = requests.first_mut().and_then(|req| req.mm.as_deref_mut()) {
        mm.mm_hashes = mm_hashes;
    }
    Ok((requests, is_batch))
}

/// Box the per-item mm values, `None` when the item has none — the common
/// text-only case keeps `GenerateRequest` slim.
fn pack_mm(
    image_data: Vec<MmItem>,
    video_data: Vec<MmItem>,
    audio_data: Vec<MmItem>,
) -> Option<Box<MmData>> {
    if image_data.is_empty() && video_data.is_empty() && audio_data.is_empty() {
        return None;
    }
    Some(Box::new(MmData {
        image_data,
        video_data,
        audio_data,
        ..Default::default()
    }))
}

/// Python's `MAX_MM_ROUTING_LABEL_BYTES`: each label is copied into every KV
/// event span that covers its item.
const MAX_MM_ROUTING_LABEL_BYTES: usize = 128;

/// One request's `mm_routing_labels`, one per media input: the image labels,
/// then the video and the audio ones, each in input order.
#[derive(Clone, Debug, PartialEq)]
pub struct MmRoutingLabels {
    labels: Vec<String>,
    /// The request's image, video and audio input counts.
    counts: [usize; 3],
}

impl MmRoutingLabels {
    const MODALITIES: [&'static str; 3] = ["image", "video", "audio"];

    pub fn labels(&self) -> &[String] {
        &self.labels
    }

    /// Python `mm_routing_labels_by_modality`: each present modality's labels.
    pub fn by_modality(&self) -> impl Iterator<Item = (&'static str, &[String])> {
        let mut start = 0;
        Self::MODALITIES
            .into_iter()
            .zip(self.counts)
            .filter(|&(_, count)| count > 0)
            .map(move |(modality, count)| {
                let labels = &self.labels[start..start + count];
                start += count;
                (modality, labels)
            })
    }
}

/// A map, as the scheduler's `Dict[str, List[str]]` decodes it.
impl serde::Serialize for MmRoutingLabels {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap;
        // A known length lets rmp-serde write the map without buffering it.
        let present = self.counts.iter().filter(|&&count| count > 0).count();
        let mut map = serializer.serialize_map(Some(present))?;
        for (modality, labels) in self.by_modality() {
            map.serialize_entry(modality, labels)?;
        }
        map.end()
    }
}

/// The error field name: `mm_routing_labels`, or `mm_routing_labels[i]` in a batch.
fn labels_field(batch_index: Option<usize>) -> String {
    match batch_index {
        Some(i) => format!("mm_routing_labels[{i}]"),
        None => "mm_routing_labels".to_owned(),
    }
}

/// Python `_check_mm_routing_labels`: one label per media input, each at most
/// [`MAX_MM_ROUTING_LABEL_BYTES`] in UTF-8.
fn check_mm_routing_labels(
    labels: &[String],
    batch_index: Option<usize>,
    inputs: usize,
) -> Result<(), Error> {
    if labels.len() != inputs {
        return Err(label_count_error(batch_index, labels.len(), inputs));
    }
    if labels
        .iter()
        .any(|label| label.len() > MAX_MM_ROUTING_LABEL_BYTES)
    {
        return Err(Error::Validation(format!(
            "{} has a label longer than {MAX_MM_ROUTING_LABEL_BYTES} bytes",
            labels_field(batch_index)
        )));
    }
    Ok(())
}

fn label_count_error(batch_index: Option<usize>, labels: usize, inputs: usize) -> Error {
    Error::Validation(format!(
        "{} has {labels} labels for {inputs} image, video and audio inputs",
        labels_field(batch_index)
    ))
}

/// An external encoder sends features straight to the scheduler. Count the
/// declared inputs in label order, independently of the part arrival order.
fn handoff_counts(json: &str) -> Result<[usize; 3], Error> {
    #[derive(serde::Deserialize)]
    struct Part {
        modality: String,
        items: u32,
    }
    #[derive(serde::Deserialize)]
    struct Handoff {
        parts: Vec<Part>,
    }
    let handoff: Handoff = serde_json::from_str(json)
        .map_err(|_| Error::Validation("invalid encoder_handoff parts".into()))?;
    let mut counts = [0; 3];
    for part in handoff.parts {
        let Some(i) = MmRoutingLabels::MODALITIES
            .iter()
            .position(|m| m.eq_ignore_ascii_case(&part.modality))
        else {
            return Err(Error::Validation("invalid encoder_handoff modality".into()));
        };
        if part.items == 0 || counts[i] != 0 {
            return Err(Error::Validation(
                "encoder_handoff parts must be nonempty and distinct".into(),
            ));
        }
        counts[i] = part.items as usize;
    }
    Ok(counts)
}

/// Per-request `mm_routing_labels`, checked against each request's media as
/// Python's single and batch normalization do. A single request takes a list
/// of strings; a batch one entry per request: a list, one label, or null.
fn mm_routing_labels_column(
    value: Option<Vec<Option<OneOrMany<String>>>>,
    is_batch: bool,
    images: &[Vec<MmItem>],
    videos: &[Vec<MmItem>],
    audios: &[Vec<MmItem>],
    handoff: Option<&str>,
) -> Result<Vec<Option<MmRoutingLabels>>, Error> {
    let n = images.len();
    let counts = |i: usize| [images[i].len(), videos[i].len(), audios[i].len()];
    let Some(entries) = value else {
        return Ok(vec![None; n]);
    };
    if !is_batch {
        // Python checks the count before the element type.
        let counts = match handoff {
            Some(_) if entries.is_empty() => return Ok(vec![None]),
            Some(json) => handoff_counts(json)?,
            None => counts(0),
        };
        let inputs = counts.iter().sum();
        if entries.len() != inputs {
            return Err(label_count_error(None, entries.len(), inputs));
        }
        let labels = entries
            .into_iter()
            .map(|entry| match entry {
                Some(OneOrMany::One(label)) => Ok(label),
                _ => Err(Error::Validation(
                    "mm_routing_labels must contain only strings".into(),
                )),
            })
            .collect::<Result<_, _>>()?;
        return Ok(vec![request_labels(labels, counts, None)?]);
    }
    if entries.len() != n {
        return Err(Error::Validation(
            "mm_routing_labels must be a list with one entry per request".into(),
        ));
    }
    entries
        .into_iter()
        .enumerate()
        .map(|(i, entry)| match entry {
            // A null batch entry leaves that request unlabeled, as in Python.
            None => Ok(None),
            Some(OneOrMany::One(label)) => request_labels(vec![label], counts(i), Some(i)),
            Some(OneOrMany::Many(labels)) => request_labels(labels, counts(i), Some(i)),
        })
        .collect()
}

/// One request's labels, checked against its media input counts.
fn request_labels(
    labels: Vec<String>,
    counts: [usize; 3],
    batch_index: Option<usize>,
) -> Result<Option<MmRoutingLabels>, Error> {
    check_mm_routing_labels(&labels, batch_index, counts.iter().sum())?;
    // Python `mm_routing_labels_by_modality`: no labels, no grouping.
    Ok((!labels.is_empty()).then_some(MmRoutingLabels { labels, counts }))
}

/// The owned request as it travels request stages (single owner, so `state` is
/// mutated lock-free). Common fields here; variant data in [`RequestKind`].
#[derive(Debug)]
pub struct Request {
    /// Runtime correlation ID. Client-provided IDs carry a private incarnation
    /// suffix; adapters recover the public ID through `CoreCall::public_id`.
    pub rid: Rid,
    pub state: RequestState,
    /// Back-channel to the client connection for response frames.
    pub sink: ResponseSink,
    /// Discriminant + variant body (generate vs control).
    pub kind: RequestKind,
}

/// One to_scheduler channel entry: the scalar `header` (msgpack; `input_ids`
/// and `token_ids_logprob` left nil) plus every non-scalar payload as a named
/// [`Buffer`], so nothing big goes through msgpack and nothing is copied on
/// the way to the drain. Empty for control requests.
#[derive(Debug)]
pub struct SchedulerRequest {
    pub header: Bytes,
    pub buffers: Vec<Buffer>,
}

/// Request variant — selects the request branch, scheduler wire message, and
/// response shape. Each owns its body, so generate/control fields stay type-separate.
#[derive(Debug)]
pub enum RequestKind {
    /// Generation: tokenize (if needed) then push a `TokenizedGenerateReqInput`.
    Generate(Box<GenerateRequest>),
    /// Internal runtime control operation: no tokenization, with one serialized
    /// result that the core boundary converts into a typed response.
    Control(Box<ControlRequest>),
    /// Internal service call: decode a complete token-id sequence to text. Walks
    /// the same FSM as every request (validate → register → Queued), but the
    /// stage that answers it is the detok shard itself, never the scheduler
    /// ring; the result arrives on the registered sink as one `Data` payload
    /// (the raw UTF-8 text). Callers: `/v1/completions` `echo` for token-id
    /// prompts, and `/v1/detokenize`.
    Detokenize {
        token_ids: TokenIds,
        skip_special_tokens: bool,
    },
    /// Internal service call: encode one text to token ids (`/v1/tokenize`).
    /// Walks the same FSM to `Queued`, then the tokenizer pool answers it
    /// through the request's own sink with one `TokenIds` payload. It never
    /// reaches a detok shard, so it is not registered with one.
    Tokenize(TokenizeInput),
    /// Internal service call: run a generate request's multimodal processing
    /// and nothing after it. Walks a generate request's FSM (its ids given,
    /// so `Tokenizing` is a no-op) through the MM pool and the final-id
    /// checks to `Queued`, where intake answers it through its own sink with
    /// one `Processed` (the expanded ids and the feature buffers) instead of
    /// pushing it to the scheduler. It never reaches a detok shard, so it is
    /// not registered with one.
    ProcessMultimodal { request: Box<GenerateRequest> },
}

impl RequestKind {
    /// The generate request of a `Generate` or a `ProcessMultimodal`.
    pub fn generate(&self) -> Option<&GenerateRequest> {
        match self {
            Self::Generate(request) | Self::ProcessMultimodal { request, .. } => Some(request),
            _ => None,
        }
    }

    /// [`Self::generate`], mutably.
    pub fn generate_mut(&mut self) -> Option<&mut GenerateRequest> {
        match self {
            Self::Generate(request) | Self::ProcessMultimodal { request, .. } => Some(request),
            _ => None,
        }
    }
}

#[derive(Debug)]
pub enum TokenizeInput {
    Text {
        text: String,
        add_special_tokens: bool,
    },
    Chat(Box<RenderedChat>),
}

/// A rendered chat prompt and the `continue_final_message` text after it.
#[derive(Debug, Clone)]
pub struct RenderedChat {
    pub prompt: RenderedPrompt,
    pub continuation: String,
    /// The ids a formatter that encodes its own prompts returned: DeepSeek-V4
    /// and V4.1 through deepseek-recipe (`ChatFormatter::encode_request`).
    pub ids: Option<Vec<u32>>,
}

impl RenderedChat {
    /// Python's chat encode, through the processor's tokenizer.
    pub fn encode(
        &self,
        tokenizer: &dyn sglang_processor::TextTokenizer,
    ) -> Result<Vec<i32>, sglang_processor::ProcessorError> {
        if let Some(ids) = &self.ids {
            return Ok(ids.iter().map(|&id| id as i32).collect());
        }
        let segments = self.prompt.encode_segments().unwrap_or_else(|| {
            vec![sglang_processor::dynamo_tokenizers::EncodeSegment::new(
                self.prompt.as_str(),
                true,
            )]
        });
        tokenizer.encode_chat(&segments, &self.continuation)
    }

    #[cfg(test)]
    pub fn into_text(self) -> String {
        self.prompt.into_text() + &self.continuation
    }
}

/// A single in-flight generation request (one item after adapter fan-out),
/// serialized to the scheduler wire once tokenized (see `to_header_msgpack`). Not a
/// wire type — built by the API adapters, never (de)serialized; `input_ids` is
/// supplied by an adapter or filled by the Tokenizer stage.
#[derive(Debug, Default)]
pub struct GenerateRequest {
    /// This item's final rid: the client's (normalized per item by `into_requests`) or a
    /// uuid minted there when none was sent. A [`Rid`], not a `String`: the wire
    /// forms stay textual (`GenerateBody` on the way in, `TokenizedGenerateReqInput`
    /// on the way out) but every in-process carrier names the type.
    ///
    /// Duplicates *within* one request are rejected by `into_requests` (Python
    /// `_validate_rid_uniqueness`). A collision with a *concurrent* request's rid
    /// cannot arise: [`Rid::from_client`] appends a uniquifier to every
    /// client-supplied rid, so this value is unique for the process's lifetime and
    /// only [`client_facing`](Rid::client_facing) is ever shown back.
    ///
    /// This diverges from Python, which 400s the second request ("Duplicate request
    /// ID detected"). Serving both is the friendlier answer and strictly safer —
    /// what the rejection protected against was one request evicting the other's
    /// detok sink, which is now unrepresentable.
    pub rid: Rid,
    pub text: Option<String>,
    /// A rendered chat prompt the Tokenizer stage encodes in place of `text`.
    pub chat_prompt: Option<Box<RenderedChat>>,
    /// Client-supplied token ids, or filled by the Tokenizer stage.
    pub input_ids: Option<TokenIds>,
    /// Sampling params (defaults when the client sent none, as in Python);
    /// normalized + verified, then serialized into the header.
    pub sampling_params: SamplingParams,
    /// `sampling_params.max_new_tokens` is not the client's: the request sent
    /// none, so it holds a launch-time preferred value, the launch default
    /// (HTTP), or the schema default (gRPC). Only a client's own value is
    /// checked against the context window, as the Python TokenizerManager
    /// does; this one reaches the scheduler as is, which clamps it to the
    /// window. A preferred or default value as large as the window would
    /// otherwise reject every request that leaves the limit to the server.
    pub max_new_tokens_defaulted: bool,
    /// Whether the caller requested incremental output.
    pub stream: bool,
    /// Logprob / hidden-state options. This path bypasses the Python
    /// `TokenizerManager`, so `into_requests` replicates its scalar
    /// normalization. Resolved to concrete values THERE rather than at the wire
    /// boundary: an `Option` surviving past construction invites two call sites
    /// to disagree about what absent means, and only the wire knew the answer.
    /// The defaults are `GenerateReqInput`'s own.
    pub return_logprob: bool,
    pub logprob_start_len: i64,
    pub top_logprobs_num: i64,
    /// This request's `token_ids_logprob` ids, fanned out by `into_requests` and
    /// collapsed to `None` when empty (the scheduler branches on `is not None`).
    /// Rides the ring as the `token_ids_logprob` buffer, nil in the header.
    pub token_ids_logprob: Option<TokenIds>,
    pub return_sampling_mask: bool,
    pub return_hidden_states: bool,
    /// Decode logprob token ids to text in each `[logprob, token_id, text]` tuple
    /// (default leaves the text slot null). Deliberately NOT in the scheduler
    /// header — Python's `TokenizedGenerateReqInput` has no such field either;
    /// it is consumed on the way out, by `register_detok` → `DetokMsg::Register`
    /// → the shard's `decode_logprob_texts`.
    pub return_text_in_logprobs: Option<bool>,
    /// Top logprobs as flat arrays plus their shape, instead of nested rows.
    /// Consumed on the way out by native `/generate`; only the prompt flag
    /// reaches the scheduler, which then assembles the prompt rows as arrays.
    pub flat_top_logprobs: FlatTopLogprobs,
    /// PD-disaggregation routing, forwarded verbatim to the scheduler (which
    /// fills a `None` port from `--disaggregation-bootstrap-port` and 400-aborts
    /// a room-less request in PD mode).
    pub bootstrap_host: Option<String>,
    pub bootstrap_port: Option<i64>,
    pub bootstrap_room: Option<i64>,
    pub bootstrap_pair_key: Option<String>,
    pub decode_tp_size: Option<i64>,
    /// DP routing hints. The embedded server is rank-0-only (no DP controller),
    /// so these are pure passthrough for the scheduler/LB protocol.
    pub routed_dp_rank: Option<i64>,
    pub disagg_prefill_dp_rank: Option<i64>,
    /// Prefix-cache namespace: requests share cached prefixes only under the
    /// same key.
    pub extra_key: Option<String>,
    /// The prefix cache's second namespace key.
    pub cache_salt: Option<String>,
    /// Scheduler/orchestrator controls forwarded by the native API. `lora_id`
    /// accepts the preloaded adapter identifier; dynamic LoRA loading remains
    /// owned by the Python registry and is intentionally not implied here.
    pub lora_id: Option<String>,
    /// Python's top-level `session_id`: a radix-native session
    /// (`--enable-session-radix-cache`).
    pub session_id: Option<String>,
    /// Python's `session_params`: this turn's place in a session opened
    /// with `/open_session`.
    pub session_params: Option<SessionParams>,
    pub routing_key: Option<String>,
    pub priority: Option<i64>,
    pub require_reasoning: bool,
    pub initial_reasoning_state: Option<String>,
    /// Set when the request asked for its prompt ids
    /// (`return_prompt_token_ids`): where intake leaves the final ids, which
    /// its core call reports on every frame.
    pub prompt_token_ids: Option<PromptTokenIdsSlot>,
    pub kv_hints: Option<KvHintsEnvelope>,
    /// The caller's routing labels for this request's media. Sent as the
    /// `mm_routing_labels` buffer by [`take_buffers`](Self::take_buffers); the
    /// scheduler's drain attaches them to the processed items.
    pub mm_routing_labels: Option<MmRoutingLabels>,
    /// Multimodal inputs. Consumed by the Encoding stage, which ships them to
    /// the MM worker pool; never read by the tokenizer or serialized onto the
    /// scheduler header. Boxed so the common text-only request doesn't grow
    /// every `Request` moved between stages.
    pub mm: Option<Box<MmData>>,
    /// What the MM worker produced (returned as `Encoded`): the feature tensors and their
    /// per-item metadata, already placed inline or in shm. Pushed to the scheduler channel
    /// with the request by [`take_buffers`](Self::take_buffers).
    pub mm_buffers: Vec<Buffer>,
    /// A layer's or body hook's data for the scheduler (see [`crate::GenerateExt`]),
    /// sent as the `ext` buffer by [`take_buffers`](Self::take_buffers).
    pub ext: Option<crate::GenerateExt>,
    /// When this P/D decode's prefill received the request, in epoch
    /// seconds: native `/generate` reads it from the router's
    /// `x-override-pd-prefill-received-ts`, and the time to first token
    /// counts from it. Never sent to the scheduler.
    pub prefill_received_ts: Option<f64>,
    /// When the request was handed to the scheduler, set by the stage that
    /// pushes it.
    pub dispatch_finish_time: DispatchFinishTime,
    /// Counts the request, with the input ids it was accepted with, as
    /// accepted and not pushed yet in `/v1/loads` (`num_unreceived_*`), from
    /// its acceptance until the stage that pushes it takes it, or until the
    /// request is dropped before that.
    pub unpushed: Option<Unpushed>,
}

/// Python's `return_flat_raw_top_logprobs` (prompt rows),
/// `return_flat_raw_output_top_logprobs` (output rows, on the finished
/// response only) and `return_flat_raw_top_logprobs_b64` (the flat arrays in
/// base64): request-level, so every item of a batch takes the same.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct FlatTopLogprobs {
    pub prompt: bool,
    pub output: bool,
    pub b64: bool,
}

/// When a request was handed to the scheduler channel: Python's
/// `APIServerReqTimeStats.api_server_dispatch_finish_time`, as wall time. A
/// shared cell, so a [`crate::GenerateHook`] that saw the request before it
/// moved on reads it later.
///
/// The stage that pushes the request stamps it just before the push, so the
/// stamp is in place before any response to the request exists, and clears it
/// when the push is refused.
#[derive(Clone, Debug, Default)]
pub struct DispatchFinishTime(Arc<AtomicU64>);

impl DispatchFinishTime {
    pub fn get(&self) -> Option<SystemTime> {
        match self.0.load(Ordering::Acquire) {
            0 => None,
            nanos => Some(UNIX_EPOCH + Duration::from_nanos(nanos)),
        }
    }

    /// Stamp now, in nanoseconds since the epoch (0 means unstamped).
    pub fn set_now(&self) {
        let nanos = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map_or(1, |since| {
                u64::try_from(since.as_nanos()).unwrap_or(u64::MAX)
            })
            .max(1);
        self.0.store(nanos, Ordering::Release);
    }

    /// Unstamp a request whose push was refused: it was never dispatched.
    pub fn clear(&self) {
        self.0.store(0, Ordering::Release);
    }
}

/// Python's `SessionParams`: where a turn sits in its session. Positional on
/// the wire (`array_like=True`): `[id, rid, offset, replace,
/// drop_previous_output, share_history]`.
#[derive(Debug, Clone, Default, PartialEq, serde::Deserialize)]
#[serde(deny_unknown_fields)]
pub struct SessionParams {
    /// The session to continue; `None` makes a stateless request.
    pub id: Option<String>,
    /// The turn (by its rid) to continue from.
    pub rid: Option<String>,
    /// Token-level insertion point into the accumulated context.
    pub offset: Option<i64>,
    /// Unsupported by the scheduler, which rejects a request setting it.
    pub replace: Option<bool>,
    /// Drop the previous turn's generated tokens from the context.
    pub drop_previous_output: Option<bool>,
    /// Every turn of a streaming session puts the session's history into the
    /// prefix cache; otherwise only its first prompt is shared.
    pub share_history: Option<bool>,
}

impl SessionParams {
    /// Python's `SessionParams(**session_params)`: an object with these
    /// fields; `null` is no session.
    pub fn parse(text: &str) -> Result<Self, String> {
        match serde_json::from_str::<serde_json::Value>(text) {
            Ok(serde_json::Value::Null) => Ok(Self::default()),
            Ok(value @ serde_json::Value::Object(_)) => {
                serde_json::from_value(value).map_err(|error| format!("session_params: {error}"))
            }
            Ok(_) => Err("session_params: Input should be a valid dictionary".into()),
            Err(error) => Err(format!("session_params: {error}")),
        }
    }
}

impl serde::Serialize for SessionParams {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeTuple;
        let mut tuple = serializer.serialize_tuple(6)?;
        tuple.serialize_element(&self.id)?;
        tuple.serialize_element(&self.rid)?;
        tuple.serialize_element(&self.offset)?;
        tuple.serialize_element(&self.replace)?;
        tuple.serialize_element(&self.drop_previous_output)?;
        tuple.serialize_element(&self.share_history)?;
        tuple.end()
    }
}

#[derive(Debug, Clone)]
pub struct KvHintsEnvelope {
    protocol_version: String,
    message_id: String,
    actions: Vec<KvHintAction>,
}

#[derive(Debug, Clone)]
struct KvHintAction {
    action_id: String,
    action_type: String,
    action_version: String,
    payload: serde_json::Value,
}

// Python's kv_hints structs are not `array_like`, so they must reach msgspec as
// maps; a derived Serialize goes through rmp_serde's struct-as-array encoding.
impl serde::Serialize for KvHintsEnvelope {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap; // codespell:ignore ser
        let mut map = serializer.serialize_map(Some(3))?;
        map.serialize_entry("protocol_version", &self.protocol_version)?;
        map.serialize_entry("message_id", &self.message_id)?;
        map.serialize_entry("actions", &self.actions)?;
        map.end()
    }
}

impl serde::Serialize for KvHintAction {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        use serde::ser::SerializeMap; // codespell:ignore ser
        let mut map = serializer.serialize_map(Some(4))?;
        map.serialize_entry("action_id", &self.action_id)?;
        map.serialize_entry("action_type", &self.action_type)?;
        map.serialize_entry("action_version", &self.action_version)?;
        map.serialize_entry("payload", &self.payload)?;
        map.end()
    }
}

impl TryFrom<api_v1::KvHintsEnvelope> for KvHintsEnvelope {
    type Error = Error;

    fn try_from(value: api_v1::KvHintsEnvelope) -> Result<Self, Self::Error> {
        let actions = value
            .actions
            .into_iter()
            .map(|action| {
                let payload: serde_json::Value = serde_json::from_str(
                    action.payload.as_deref().unwrap_or("{}"),
                )
                .map_err(|error| {
                    Error::Validation(format!("kv_hints action payload is not JSON: {error}"))
                })?;
                if !payload.is_object() {
                    return Err(Error::Validation(
                        "kv_hints action payload must be a JSON object".into(),
                    ));
                }
                Ok(KvHintAction {
                    action_id: action.action_id,
                    action_type: action.action_type,
                    action_version: action.action_version,
                    payload,
                })
            })
            .collect::<Result<Vec<_>, Error>>()?;
        Ok(Self {
            protocol_version: value.protocol_version,
            message_id: value.message_id,
            actions,
        })
    }
}

/// The multimodal fields of one request (see [`GenerateRequest::mm`]), each
/// modality already fanned out to this request's own item list. Also the MM
/// processor's input: the MM worker moves it out of the request whole, and
/// `payload::resolve_media_work` resolves it to bytes.
///
/// Constructed directly only by tests: `core::prefetch` fills its
/// `prefetched` field, everything else gets it packed inside a `GenerateRequest`.
#[derive(Debug, Default)]
pub struct MmData {
    pub image_data: Vec<MmItem>,
    pub video_data: Vec<MmItem>,
    pub audio_data: Vec<MmItem>,
    /// Bytes of `image_data`'s I/O-backed sources, resolved by
    /// `core::prefetch` in `payload::io_sources` order so MM workers
    /// never block on I/O. Out-of-band: the values above stay as the client
    /// sent them.
    pub prefetched: Vec<bytes::Bytes>,
    /// See [`GenerateBody::mm_hashes`]; applied by the MM worker.
    pub mm_hashes: Vec<String>,
    /// How admission handled the media, for the processor's own timing.
    pub admission: MediaAdmission,
    /// Cancelled by intake when the request is aborted while the MM pool
    /// holds it, so the processor can stop work nobody will read.
    pub cancellation: MmCancellation,
    /// What this server attached on the way in; empty unless a processor
    /// asked for it.
    pub ingress: MmIngress,
}

/// A request's media context only this server sets: read by a processor,
/// never decoded from a client's body.
#[derive(Clone, Debug, Default)]
pub struct MmIngress {
    pub(crate) received_body: Option<ReceivedBody>,
    pub(crate) context: Option<Arc<dyn std::any::Any + Send + Sync>>,
    pub(crate) request_end: Option<RequestEndToken>,
}

impl MmIngress {
    /// The native `/generate` body as the client sent it, when the processor
    /// asked for it ([`crate::MmProcessor::keeps_received_body`]).
    pub fn received_body(&self) -> Option<&ReceivedBody> {
        self.received_body.as_ref()
    }

    /// What a body hook attached for the processor ([`crate::MmRequestContext`]).
    pub fn context(&self) -> Option<&Arc<dyn std::any::Any + Send + Sync>> {
        self.context.as_ref()
    }

    /// Fires once the request's call ends, when the processor offloads
    /// ([`crate::MmProcessor::offload_limit`]).
    pub fn request_end(&self) -> Option<&RequestEndToken> {
        self.request_end.as_ref()
    }
}

/// A request body's bytes as received, before any decompression, with the
/// `x-body-compressed` header that names their encoding.
#[derive(Clone, Debug)]
pub struct ReceivedBody {
    bytes: Bytes,
    compression: Option<http::HeaderValue>,
}

impl ReceivedBody {
    pub(crate) fn new(bytes: Bytes, compression: Option<http::HeaderValue>) -> Self {
        Self { bytes, compression }
    }

    pub fn bytes(&self) -> &Bytes {
        &self.bytes
    }

    pub fn compression(&self) -> Option<&http::HeaderValue> {
        self.compression.as_ref()
    }
}

/// Fired when a request's call ends, however it ends (finished, failed, or
/// dropped by its client), shared by its clones. Callbacks registered with
/// [`Self::on_end`] run once, on the thread that fires (at once if it
/// already has), so they must not block. A callback that panics is logged
/// and does not stop the others: the call fires from its drop.
#[derive(Clone, Default)]
pub struct RequestEndToken(Arc<Mutex<RequestEndState>>);

#[derive(Default)]
struct RequestEndState {
    ended: bool,
    callbacks: Vec<Box<dyn FnOnce() + Send>>,
}

impl RequestEndToken {
    /// Idempotent: the first call runs the callbacks.
    pub(crate) fn fire(&self) {
        let callbacks = {
            let mut state = self.lock();
            if state.ended {
                return;
            }
            state.ended = true;
            std::mem::take(&mut state.callbacks)
        };
        for callback in callbacks {
            run_end_callback(callback);
        }
    }

    pub fn is_ended(&self) -> bool {
        self.lock().ended
    }

    pub fn on_end(&self, callback: impl FnOnce() + Send + 'static) {
        let mut state = self.lock();
        if state.ended {
            drop(state);
            run_end_callback(Box::new(callback));
        } else {
            state.callbacks.push(Box::new(callback));
        }
    }

    fn lock(&self) -> MutexGuard<'_, RequestEndState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

fn run_end_callback(callback: Box<dyn FnOnce() + Send>) {
    if let Err(payload) = std::panic::catch_unwind(std::panic::AssertUnwindSafe(callback)) {
        let message = payload
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| payload.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic payload");
        tracing::error!(panic = message, "a request-end callback panicked");
    }
}

impl std::fmt::Debug for RequestEndToken {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("RequestEndToken")
            .field("ended", &self.is_ended())
            .finish_non_exhaustive()
    }
}

/// A request's cancellation, shared by its clones. Callbacks registered with
/// [`Self::on_cancel`] run once, on the thread that cancels (at once if it
/// already has), so they must not block. A default one is cancelled only by
/// a holder of a clone calling [`Self::cancel`].
#[derive(Clone, Default)]
pub struct MmCancellation(Arc<Mutex<CancellationState>>);

#[derive(Default)]
struct CancellationState {
    cancelled: bool,
    callbacks: Vec<Box<dyn FnOnce() + Send>>,
}

impl MmCancellation {
    /// Idempotent: the first call runs the callbacks.
    pub fn cancel(&self) {
        let callbacks = {
            let mut state = self.lock();
            if state.cancelled {
                return;
            }
            state.cancelled = true;
            std::mem::take(&mut state.callbacks)
        };
        for callback in callbacks {
            callback();
        }
    }

    pub fn is_cancelled(&self) -> bool {
        self.lock().cancelled
    }

    pub fn on_cancel(&self, callback: impl FnOnce() + Send + 'static) {
        let mut state = self.lock();
        if state.cancelled {
            drop(state);
            callback();
        } else {
            state.callbacks.push(Box::new(callback));
        }
    }

    fn lock(&self) -> MutexGuard<'_, CancellationState> {
        self.0.lock().unwrap_or_else(PoisonError::into_inner)
    }
}

impl std::fmt::Debug for MmCancellation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MmCancellation")
            .field("cancelled", &self.is_cancelled())
            .finish_non_exhaustive()
    }
}

/// How admission handled one request's media before the MM processor runs:
/// the media prefetch, and the hand-off to the MM worker pool.
#[derive(Clone, Debug, Default)]
pub struct MediaAdmission {
    /// Wall time `core::prefetch` spent resolving the request's I/O-backed
    /// sources; zero when it had none.
    pub prefetch: std::time::Duration,
    /// The sources the processor resolved itself
    /// ([`crate::MmProcessor::fetch_media`]), in `payload::io_sources` order.
    pub processor_fetches: Vec<ProcessorFetch>,
    /// When the request was queued for the MM worker pool.
    pub queued_at: Option<std::time::Instant>,
}

/// One source the processor fetched: when its `fetch_media` call started,
/// how long it took, and the bytes it returned.
#[derive(Clone, Copy, Debug)]
pub struct ProcessorFetch {
    pub started: std::time::Instant,
    pub elapsed: std::time::Duration,
    pub bytes: usize,
}

/// A request's final prompt ids (tokenized, multimodal-expanded, truncated),
/// written once by intake and read by the request's core call.
pub type PromptTokenIdsSlot = Arc<OnceLock<Arc<[i64]>>>;

impl GenerateRequest {
    /// Leave the prompt ids for the request's frames, if it asked for them.
    /// Python captures them once tokenized, before the scheduler sees the
    /// request.
    pub(crate) fn report_prompt_token_ids(&self) {
        if let (Some(slot), Some(ids)) = (&self.prompt_token_ids, &self.input_ids) {
            slot.get_or_init(|| ids.as_slice().into());
        }
    }

    /// True when the client already supplied token ids → skip tokenization.
    pub fn already_tokenized(&self) -> bool {
        self.input_ids.as_ref().is_some_and(|v| !v.is_empty())
    }

    /// True when the request carries a usable multimodal payload — the mirror of
    /// Python `GenerateReqInput.contains_mm_input()`.
    pub fn has_multimodal(&self) -> bool {
        self.mm.as_ref().is_some_and(|mm| {
            !mm.image_data.is_empty() || !mm.video_data.is_empty() || !mm.audio_data.is_empty()
        })
    }

    pub fn encode_header(&self) -> Result<Bytes, Error> {
        TokenizedGenerateReqInput::from(self).encode()
    }

    /// Every non-scalar payload as a named buffer, in the shape the Python
    /// drain attaches: `input_ids` (already the scheduler's int64),
    /// `token_ids_logprob` when present, `ext` when a layer set one,
    /// `mm_routing_labels` (encoded here as a msgpack map) when labeled, then
    /// whatever the MM worker left in `mm_buffers`. No id is read here, and
    /// the header, the last thing built from this request, never carries them.
    pub fn take_buffers(&mut self) -> Vec<Buffer> {
        let mut buffers = Vec::with_capacity(4 + self.mm_buffers.len());
        buffers.push(Buffer::inline(
            "input_ids",
            self.input_ids.take().unwrap_or_default(),
        ));
        if let Some(ids) = self.token_ids_logprob.take() {
            buffers.push(Buffer::inline("token_ids_logprob", ids));
        }
        if let Some(ext) = self.ext.take() {
            buffers.push(Buffer::inline("ext", ext.0));
        }
        if let Some(labels) = &self.mm_routing_labels {
            let map = rmp_serde::to_vec(labels).expect("a string map encodes into a Vec");
            buffers.push(Buffer::inline("mm_routing_labels", map));
        }
        buffers.append(&mut self.mm_buffers);
        buffers
    }
}

/// Fan one scalar-or-list option out to `n` per-item values: absent → `None`
/// each, a scalar broadcasts, a list must match the batch size.
/// Bytes a broadcast value costs per clone. Only the heap matters — the inline
/// part is bounded by the type.
pub(super) trait HeapBytes {
    fn heap_bytes(&self) -> usize;
}
impl HeapBytes for bool {
    fn heap_bytes(&self) -> usize {
        0
    }
}
impl HeapBytes for i64 {
    fn heap_bytes(&self) -> usize {
        0
    }
}
impl HeapBytes for String {
    fn heap_bytes(&self) -> usize {
        self.len()
    }
}
impl HeapBytes for TokenIds {
    fn heap_bytes(&self) -> usize {
        self.len() * std::mem::size_of::<i64>()
    }
}
impl<T: HeapBytes> HeapBytes for Option<T> {
    fn heap_bytes(&self) -> usize {
        self.as_ref().map_or(0, HeapBytes::heap_bytes)
    }
}

/// Collapse `fan_out`'s nullable-element output: outer `None` (field absent /
/// scalar broadcast of nothing) and inner `None` (an explicit `null` list
/// element) both mean "not set".
fn flatten_column<T>(column: Vec<Option<Option<T>>>) -> Vec<Option<T>> {
    column.into_iter().map(Option::flatten).collect()
}

/// Reject `n` copies of one prompt (chat's `n` choices) before they are
/// cloned: the batch cap, and the clone budget a broadcast is held to for its
/// `ids` plus the list `fields` copied with them.
pub(crate) fn check_prompt_copies(
    ids: usize,
    fields: &[&serde_json::Value],
    n: usize,
) -> Result<(), Error> {
    // The OpenAI routes bound `n` by the same cap before they copy, so this
    // guards any other caller rather than them.
    if batch_size_exceeds_limit(n, *MAX_BATCH_REQS_PER_HTTP_REQ) {
        return Err(Error::Validation(format!(
            "batch size {n} exceeds the maximum of {}",
            *MAX_BATCH_REQS_PER_HTTP_REQ
        )));
    }
    let fields: usize = fields
        .iter()
        .map(|field| serde_json::to_vec(field).map_or(0, |json| json.len()))
        .sum();
    let per_clone = ids
        .saturating_mul(size_of::<serde_json::Value>())
        .saturating_add(fields.saturating_mul(JSON_TO_HEAP_FACTOR));
    check_broadcast_budget(per_clone, n, "prompt")
}

/// Reject a broadcast whose clones would exceed [`MAX_BROADCAST_CLONE_BYTES`].
pub(crate) fn check_broadcast_budget(per_clone: usize, n: usize, name: &str) -> Result<(), Error> {
    // `n == 1` is not a broadcast — there is one value and one prompt, so nothing
    // is duplicated. Charging it here rejected ordinary single requests with a
    // message about a batch they never sent.
    if n > 1 && per_clone.saturating_mul(n) > MAX_BROADCAST_CLONE_BYTES {
        return Err(Error::Validation(format!(
            "{name} ({per_clone} bytes) broadcast to {n} prompts would allocate more \
             than the {MAX_BROADCAST_CLONE_BYTES}-byte limit; send a shorter {name} \
             or a smaller batch"
        )));
    }
    Ok(())
}

/// Map a prompt's adapter name to its launch-time LoRA id. A missing or empty
/// name runs the base model, as Python treats a falsy `lora_path`.
fn resolve_lora_id(
    name: Option<String>,
    policy: &GenerationPolicy,
) -> Result<Option<String>, Error> {
    match name.as_deref() {
        None | Some("") => Ok(None),
        Some(name) => policy.lora_ids.get(name).cloned().map(Some).ok_or_else(|| {
            Error::Validation(format!(
                "LoRA adapter '{name}' is not loaded; loaded adapters: {:?}",
                policy.lora_ids.keys().collect::<Vec<_>>()
            ))
        }),
    }
}

/// Per-prompt `kv_hints`, following Python `_normalize_kv_hints`: one envelope
/// applies to every prompt, a list carries one nullable envelope per prompt.
fn kv_hints_column(
    value: Option<api_v1::KvHintsEnvelopeOrList>,
    n: usize,
) -> Result<Vec<Option<KvHintsEnvelope>>, Error> {
    use api_v1::kv_hints_envelope_or_list::Value;
    match value.and_then(|v| v.value) {
        None => Ok(vec![None; n]),
        Some(Value::One(envelope)) => {
            let envelope = KvHintsEnvelope::try_from(envelope)?;
            let per_clone = serde_json::to_vec(&envelope)
                .expect("KvHintsEnvelope contains only JSON-serializable values")
                .len()
                .saturating_mul(JSON_TO_HEAP_FACTOR);
            check_broadcast_budget(per_clone, n, "kv_hints")?;
            Ok(vec![Some(envelope); n])
        }
        Some(Value::Many(list)) => {
            if list.items.len() != n {
                return Err(Error::Validation(format!(
                    "kv_hints list length {} does not match batch size {n}",
                    list.items.len()
                )));
            }
            list.items
                .into_iter()
                .map(|item| item.envelope.map(KvHintsEnvelope::try_from).transpose())
                .collect()
        }
    }
}

fn fan_out<T: OneOrManyItem + Clone + HeapBytes>(
    value: Option<OneOrMany<T>>,
    n: usize,
    name: &str,
) -> Result<Vec<Option<T>>, Error> {
    match value {
        None => Ok(vec![None; n]),
        Some(OneOrMany::One(v)) => {
            // Same budget as the `sampling_params` broadcast: `vec![Some(v); n]`
            // deep-clones client data once per prompt, so a 16 MiB
            // `token_ids_logprob` fanned to 4096 prompts is ~64 GiB — an
            // allocation failure, which `abort()`s the scheduler process.
            check_broadcast_budget(v.heap_bytes(), n, name)?;
            Ok(vec![Some(v); n])
        }
        Some(OneOrMany::Many(v)) => {
            if v.len() != n {
                return Err(Error::Validation(format!(
                    "{name} list length {} does not match batch size {n}",
                    v.len()
                )));
            }
            Ok(v.into_iter().map(Some).collect())
        }
    }
}

/// Bootstrap metadata columns with matching lengths.
pub(crate) struct BootstrapColumns {
    pub(crate) bootstrap_hosts: Vec<Option<String>>,
    pub(crate) bootstrap_ports: Vec<Option<i64>>,
    pub(crate) bootstrap_rooms: Vec<Option<i64>>,
}

/// Normalize native and OpenAI bootstrap fields after wire decoding.
/// Missing values and null elements stay unset; lists must match the prompt count.
/// Scalars broadcast, except rooms advance once per prompt.
pub(crate) fn normalize_bootstrap_columns(
    hosts: Option<OneOrMany<Option<String>>>,
    ports: Option<OneOrMany<Option<i64>>>,
    rooms: Option<OneOrMany<Option<i64>>>,
    prompt_count: usize,
) -> Result<BootstrapColumns, Error> {
    let bootstrap_hosts = flatten_column(fan_out(hosts, prompt_count, "bootstrap_host")?);
    let bootstrap_ports = flatten_column(fan_out(ports, prompt_count, "bootstrap_port")?);
    let bootstrap_rooms = match rooms {
        // Wrapping preserves distinct pairing keys at the i64 boundary;
        // saturating would make multiple requests share a room.
        Some(OneOrMany::One(Some(room))) => (0..prompt_count)
            .map(|i| Some(room.wrapping_add(i as i64)))
            .collect(),
        other => flatten_column(fan_out(other, prompt_count, "bootstrap_room")?),
    };
    Ok(BootstrapColumns {
        bootstrap_hosts,
        bootstrap_ports,
        bootstrap_rooms,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::multimodal::MmDataInput;

    /// Vocab size for tests that aren't about the vocab bound (see
    /// `sampling::tests::TEST_VOCAB`).
    const TEST_VOCAB: u64 = 1000;

    fn requests(body: &str) -> Result<(Vec<GenerateRequest>, bool), Error> {
        requests_with_policy(body, &GenerationPolicy::default())
    }

    /// A request-end callback that panics, on the fire or registered after
    /// it, leaves the others to run and the caller unaffected.
    #[test]
    fn request_end_callbacks_survive_a_panicking_one() {
        let end = RequestEndToken::default();
        let ran = Arc::new(AtomicU64::new(0));
        end.on_end(|| panic!("first callback panicked"));
        let counted = ran.clone();
        end.on_end(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        });
        end.fire();
        assert!(end.is_ended());
        assert_eq!(ran.load(Ordering::SeqCst), 1);
        end.on_end(|| panic!("late callback panicked"));
        let counted = ran.clone();
        end.on_end(move || {
            counted.fetch_add(1, Ordering::SeqCst);
        });
        end.fire();
        assert_eq!(ran.load(Ordering::SeqCst), 2);
    }

    fn requests_with_policy(
        body: &str,
        policy: &GenerationPolicy,
    ) -> Result<(Vec<GenerateRequest>, bool), Error> {
        into_requests(
            serde_json::from_str::<api_v1::GenerateRequest>(body).unwrap(),
            policy,
        )
    }

    #[test]
    fn handoff_labels_follow_modality_order_without_raw_media() {
        let body = r#"{"rid":"r","input_ids":[4,2,4],"encoder_handoff":{"encoder_url":"http://e","parts":[{"modality":"video","items":1},{"modality":"IMAGE","items":2}]},"mm_routing_labels":["a","b","clip"]}"#;
        let (parsed, _) = requests(body).unwrap();
        let labels = parsed[0].mm_routing_labels.as_ref().unwrap();
        assert_eq!(
            serde_json::to_value(labels).unwrap(),
            serde_json::json!({"image":["a","b"],"video":["clip"]})
        );
        assert!(requests(&body.replace(r#","clip""#, "")).is_err());
        assert!(requests(&body.replace("IMAGE", "video")).is_err());
    }

    #[test]
    fn stop_token_ids_only_forwarded_through_into_requests() {
        let (mut parsed, _) = requests(
            r#"{"text":"hi","sampling_params":{"stop_token_ids":[99],"stop_token_ids_only":true}}"#,
        )
        .unwrap();
        assert!(parsed[0].sampling_params.stop_token_ids_only);
        assert_eq!(
            parsed[0].sampling_params.stop_token_ids.as_deref(),
            Some(&[99][..])
        );
        parsed[0].sampling_params.normalize(false, 1024).unwrap();
        for bad in [
            r#"{"text":"hi","sampling_params":{"stop_token_ids_only":true}}"#,
            r#"{"text":"hi","sampling_params":{"stop_token_ids":[99],"stop_token_ids_only":true,"ignore_eos":true}}"#,
        ] {
            let (mut reqs, _) = requests(bad).unwrap();
            let err = reqs[0]
                .sampling_params
                .normalize(false, 1024)
                .unwrap_err()
                .to_string();
            assert!(err.contains("stop_token_ids_only"), "{err}");
        }
    }

    #[test]
    fn encoder_handoff_keeps_unexpanded_ids_without_media_work() {
        let (mut parsed, _) = requests(
            r#"{"rid":"r1","input_ids":[4,2,4],"encoder_handoff":{"encoder_url":"http://e:30000"}}"#,
        )
        .unwrap();
        let g = &mut parsed[0];
        // The encoder was given this rid, so it reaches the scheduler as sent.
        assert_eq!(g.rid.as_str(), "r1");
        assert!(g.mm.is_none());
        assert_eq!(g.input_ids.as_deref(), Some(&[4, 2, 4][..]));
        let names: Vec<_> = g
            .mm_buffers
            .iter()
            .map(|buffer| buffer.name.as_str())
            .collect();
        assert_eq!(names, ["epd.handoff"]);
        for body in [
            r#"{"rid":"r","input_ids":[4],"encoder_handoff":{},"image_data":"source"}"#,
            r#"{"rid":"r","input_ids":[[4]],"encoder_handoff":{}}"#,
            r#"{"rid":"r","input_ids":[4],"encoder_handoff":{},"sampling_params":{"n":2}}"#,
            r#"{"rid":"r","text":"image","encoder_handoff":{}}"#,
            r#"{"input_ids":[4],"encoder_handoff":{}}"#,
            r#"{"rid":"r","input_ids":[4],"encoder_handoff":{},"mm_routing_labels":["x"]}"#,
        ] {
            assert!(
                requests(body)
                    .unwrap_err()
                    .to_string()
                    .contains("encoder_handoff")
            );
        }
    }

    #[test]
    fn launch_policy_is_applied_before_scheduler_submission() {
        let mut lora_ids = BTreeMap::new();
        lora_ids.insert("adapter".into(), "stable-id".into());
        let policy = GenerationPolicy {
            lora_ids,
            enable_strict_thinking: true,
        };
        let (requests, _) = requests_with_policy(
            r#"{"text":"hi","lora_path":"adapter","max_thinking_tokens":23}"#,
            &policy,
        )
        .unwrap();
        assert_eq!(requests[0].lora_id.as_deref(), Some("stable-id"));
        assert!(matches!(
            requests[0]
                .sampling_params
                .custom_params
                .as_ref()
                .and_then(|params| params.get("thinking_budget")),
            Some(super::super::sampling::CustomParamValue::Unsigned(23))
        ));

        let error =
            requests_with_policy(r#"{"text":"hi","lora_path":"missing"}"#, &policy).unwrap_err();
        assert!(error.to_string().contains("not loaded"), "{error}");
    }

    #[test]
    fn max_thinking_tokens_requires_strict_thinking() {
        let error = requests(r#"{"text":"hi","max_thinking_tokens":23}"#).unwrap_err();
        assert!(
            error.to_string().contains("--enable-strict-thinking"),
            "{error}"
        );
    }

    #[test]
    fn orchestrator_scalar_broadcasts_are_bounded() {
        let prompts = vec!["x"; 4096];
        let routing_key = "k".repeat(MAX_BROADCAST_CLONE_BYTES / prompts.len() + 1);
        let body = serde_json::json!({"text": prompts, "routing_key": routing_key});
        let error = requests(&body.to_string()).unwrap_err();
        assert!(error.to_string().contains("routing_key"), "{error}");

        let payload = "v".repeat(MAX_BROADCAST_CLONE_BYTES / 8 / 4096 + 1);
        let body = serde_json::json!({
            "text": vec!["x"; 4096],
            "kv_hints": {
                "protocol_version": "1",
                "message_id": "m",
                "actions": [{
                    "action_id": "a",
                    "action_type": "t",
                    "action_version": "1",
                    "payload": serde_json::json!({"value": payload}).to_string()
                }]
            }
        });
        let error = requests(&body.to_string()).unwrap_err();
        assert!(error.to_string().contains("kv_hints"), "{error}");
    }

    /// Scalar `text` → one item, not a batch (response stays a single object).
    #[test]
    fn scalar_text_is_single() {
        let (ps, is_batch) = requests(r#"{"text": "hi"}"#).unwrap();
        assert!(!is_batch);
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].text.as_deref(), Some("hi"));
    }

    /// List `text` → batch (even length 1); each prompt becomes its own payload.
    #[test]
    fn list_text_is_batch() {
        let (ps, is_batch) = requests(r#"{"text": ["a", "b"]}"#).unwrap();
        assert!(is_batch);
        assert_eq!(ps.len(), 2);
        assert_eq!(ps[0].text.as_deref(), Some("a"));
        assert_eq!(ps[1].text.as_deref(), Some("b"));

        let (ps, is_batch) = requests(r#"{"text": ["only"]}"#).unwrap();
        assert!(is_batch, "single-element list is still a batch");
        assert_eq!(ps.len(), 1);
    }

    /// Scalar `sampling_params` broadcasts to every item; a list maps per item.
    #[test]
    fn sampling_params_broadcast_and_per_item() {
        let (ps, _) =
            requests(r#"{"text": ["a", "b"], "sampling_params": {"temperature": 0.5}}"#).unwrap();
        assert_eq!(ps[0].sampling_params, ps[1].sampling_params);
        assert_eq!(ps[0].sampling_params.temperature, 0.5);

        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "sampling_params": [{"temperature": 0.1}, {"temperature": 0.9}]}"#,
        )
        .unwrap();
        assert_ne!(ps[0].sampling_params, ps[1].sampling_params);
    }

    /// A per-item `sampling_params` list whose length ≠ batch size is a 400.
    #[test]
    fn sampling_params_length_mismatch_errors() {
        let err = requests(r#"{"text": ["a", "b"], "sampling_params": [{}]}"#).unwrap_err();
        assert!(err.to_string().contains("length"), "{err}");
    }

    /// `input_ids` batch (list of lists) fans out; scalar (list of ints) is single.
    #[test]
    fn input_ids_scalar_vs_batch() {
        let (ps, is_batch) = requests(r#"{"input_ids": [1, 2, 3]}"#).unwrap();
        assert!(!is_batch);
        assert_eq!(ps[0].input_ids, Some(vec![1, 2, 3]));

        let (ps, is_batch) = requests(r#"{"input_ids": [[1, 2], [3]]}"#).unwrap();
        assert!(is_batch);
        assert_eq!(ps.len(), 2);
        assert_eq!(ps[1].input_ids, Some(vec![3]));
    }

    /// A bad element inside `input_ids` is reported against the field with
    /// serde's type text (the wire decoder settles the list form from its
    /// first element, so the element index is not part of the path), and a
    /// malformed body is a rejection, not a panic.
    #[test]
    fn input_ids_rejections_name_the_field() {
        for body in [
            r#"{"input_ids":[true]}"#,
            r#"{"input_ids":[[1,true]]}"#,
            r#"{"input_ids":[[1],[2,true]]}"#,
        ] {
            let error =
                axum::Json::<api_v1::GenerateRequest>::from_bytes(body.as_bytes()).unwrap_err();
            let text = error.body_text();
            assert!(
                text.contains("input_ids") && text.contains("boolean"),
                "{text}"
            );
        }
        for body in [
            r#"{"input_ids":null,"input_ids":[1]}"#,
            r#"{"input_ids":[1],"input_ids":[2]}"#,
            r#"{"input_ids":[1]} {}"#,
        ] {
            assert!(axum::Json::<api_v1::GenerateRequest>::from_bytes(body.as_bytes()).is_err());
        }
    }
    #[test]
    fn split_validates_inputs() {
        assert!(requests(r#"{"text": "a", "input_ids": [1]}"#).is_err());
        assert!(requests(r#"{"stream": true}"#).is_err());
        // Parallel sampling is rejected where Python reads it — in the params,
        // at normalization, not here.
        let (mut ps, _) = requests(r#"{"text": "a", "sampling_params": {"n": 2}}"#).unwrap();
        assert!(ps[0].sampling_params.normalize(false, TEST_VOCAB).is_err());
    }

    /// Remaining unported `GenerateReqInput` fields are IGNORED, not rejected.
    ///
    /// These are all real fields on Python's `GenerateReqInput` that this server
    /// has not ported. `deny_unknown_fields` turned every one of them into a 400,
    /// so a client that worked against the Python server broke here — and the
    /// wire-compat fields (`image_data`, `return_routed_experts`) had to be
    /// declared and dropped by hand just to let `server_traffic` through.
    /// FastAPI's pydantic dataclass drops extras, so ignoring them is the parity
    /// behavior; a typo being silently ignored is the same trade Python makes.
    /// `session_id` only names a radix-native session, which this server does
    /// not run, so Python without `--enable-session-radix-cache` ignores it too.
    /// The exceptions are the fields Python acts on, where dropping one would
    /// silently change the answer: `custom_logit_processor` and
    /// `return_sampling_mask` are a 400 when Python reads them as set, and
    /// pass when it reads them as unset (`null`, `false`, `""`, or a batch's
    /// list of those; a list sent with one prompt is set).
    #[test]
    fn unported_generate_req_input_fields_are_ignored() {
        for field in [
            r#""session_id": "s""#,
            r#""session_params": null"#,
            r#""return_sampling_mask": false"#,
            r#""return_sampling_mask": null"#,
            r#""custom_logit_processor": null"#,
            r#""custom_logit_processor": """#,
            r#""lora_path": null"#,
            r#""image_data": "base64""#,
            r#""return_routed_experts": true"#,
            // Python has no top-level `n` either, and ignores it just the same.
            r#""n": 1"#,
            r#""totally_made_up": 1"#,
        ] {
            let body = format!(r#"{{"text": "hi", {field}}}"#);
            let (ps, _) = requests(&body)
                .unwrap_or_else(|e| panic!("{field} must be ignored, not rejected: {e}"));
            assert_eq!(ps.len(), 1, "{field}");
            assert_eq!(ps[0].text.as_deref(), Some("hi"), "{field}");
        }
        // Python reads no entry past the batch's prompts.
        let batch = r#""text": ["a", "b"], "return_sampling_mask": [false, false, true], "custom_logit_processor": [null, null, "cls"]"#;
        assert_eq!(requests(&format!("{{{batch}}}")).unwrap().0.len(), 2);
        for (field, body) in [
            (
                "custom_logit_processor",
                r#""text": "hi", "custom_logit_processor": "cls""#,
            ),
            (
                "custom_logit_processor",
                r#""text": ["a", "b"], "custom_logit_processor": [null, "cls"]"#,
            ),
            (
                "return_sampling_mask",
                r#""text": "hi", "return_sampling_mask": true"#,
            ),
            (
                "return_sampling_mask",
                r#""text": ["a", "b"], "return_sampling_mask": [false, true]"#,
            ),
            (
                "custom_logit_processor",
                r#""text": "hi", "custom_logit_processor": [null]"#,
            ),
            (
                "return_sampling_mask",
                r#""text": "hi", "return_sampling_mask": [false]"#,
            ),
        ] {
            let err = requests(&format!("{{{body}}}")).unwrap_err().to_string();
            assert_eq!(
                err,
                format!("{field} is not supported by the Rust server"),
                "{body}"
            );
        }
    }

    /// A session turn carries Python's `SessionParams`, keeps the client's
    /// rid as sent (the scheduler keys the session's turns by it), may send
    /// no input (the history supplies it), and never also sets the
    /// top-level `session_id`; an unknown key or a non-object is a 400.
    #[test]
    fn session_params_are_parsed_and_keep_the_clients_rid() {
        let body = r#"{"rid": "turn-2", "input_ids": [], "session_params": {"id": "s", "rid": "turn-1", "offset": -1, "drop_previous_output": true, "share_history": true}}"#;
        let (ps, _) = requests(body).unwrap();
        assert_eq!(
            ps[0].rid.as_str(),
            "turn-2",
            "no uniquifier inside a session"
        );
        assert_eq!(
            ps[0].session_params,
            Some(SessionParams {
                id: Some("s".into()),
                rid: Some("turn-1".into()),
                offset: Some(-1),
                replace: None,
                drop_previous_output: Some(true),
                share_history: Some(true),
            })
        );
        assert_eq!(ps[0].input_ids.as_deref(), Some([].as_slice()));
        let (ps, _) = requests(r#"{"text": "hi", "rid": "r", "session_id": "s"}"#).unwrap();
        assert_eq!(ps[0].session_id.as_deref(), Some("s"));
        assert_eq!(ps[0].rid.client_facing(), "r");
        assert_ne!(ps[0].rid.as_str(), "r", "uniquified outside a session");
        for body in [
            r#"{"text": "hi", "session_id": "s", "session_params": {"id": "s"}}"#,
            r#"{"text": "hi", "session_params": {"id": "s", "bogus": 1}}"#,
            r#"{"text": "hi", "session_params": [1]}"#,
            r#"{"input_ids": [], "session_params": {"rid": "t"}}"#,
        ] {
            assert!(requests(body).is_err(), "{body}");
        }
    }

    /// Client-supplied rid semantics mirror Python's `_normalize_batch`: a
    /// single string passes through for a single request, fans out as
    /// `{rid}_{i}` for a batch, and a list must match the batch length. An
    /// absent rid is minted here, one uuid per item.
    ///
    /// Asserted on `client_facing()`, which is what `meta_info.id` echoes: the
    /// internal rid additionally carries the `from_client` uniquifier, and that
    /// suffix must never be visible in the parity-defined shape.
    #[test]
    fn split_rid_matches_python_normalize() {
        let (ps, _) = requests(r#"{"text": "a", "rid": "r"}"#).unwrap();
        assert_eq!(ps[0].rid.client_facing(), "r");

        let (ps, _) = requests(r#"{"text": ["a", "b"], "rid": "base"}"#).unwrap();
        assert_eq!(ps[0].rid.client_facing(), "base_0");
        assert_eq!(ps[1].rid.client_facing(), "base_1");

        let (ps, _) = requests(r#"{"text": ["a", "b"], "rid": ["x", "y"]}"#).unwrap();
        assert_eq!(ps[0].rid.client_facing(), "x");
        assert_eq!(ps[1].rid.client_facing(), "y");

        let (ps, _) = requests(r#"{"text": ["a", "b"]}"#).unwrap();
        // Absent → `into_requests` mints one uuid per item, all distinct.
        assert_eq!(ps[0].rid.len(), 32);
        assert_ne!(ps[0].rid, ps[1].rid);

        assert!(
            requests(r#"{"text": ["a", "b"], "rid": ["x"]}"#).is_err(),
            "rid list length must match batch size"
        );
        assert!(
            requests(r#"{"text": "a", "rid": ["x"]}"#).is_err(),
            "rid list with a single (non-batch) prompt is rejected"
        );
    }

    /// The native `server_traffic` payload (a `GenerateReqInput` superset) parses:
    /// its optional `lora_path` is null, `return_routed_experts` is
    /// accepted-but-ignored, and a null `image_data` means "no multimodal
    /// input", so `split` succeeds while the real fields survive.
    #[test]
    fn accepts_server_traffic_payload() {
        let (ps, is_batch) = requests(
            r#"{"text": "hi", "sampling_params": {"max_new_tokens": 8},
                "stream": true, "lora_path": null, "return_logprob": false,
                "return_routed_experts": false, "logprob_start_len": -1,
                "image_data": null}"#,
        )
        .unwrap();
        assert!(!is_batch);
        assert_eq!(ps.len(), 1);
        assert_eq!(ps[0].text.as_deref(), Some("hi"));
        assert!(ps[0].stream);
        assert!(!ps[0].has_multimodal());
    }

    /// Mm columns fan out per Python `_normalize_{image,video}_data`: a single
    /// request keeps its items; a batch broadcasts a scalar to every item, maps
    /// a list per item with matching lengths, and treats `null`/`[]` as absent.
    #[test]
    fn split_mm_fanout_matches_python_normalize() {
        let src = |s: &str| MmItem::Source(s.to_owned());
        let images_of = |p: &GenerateRequest| p.mm.as_ref().unwrap().image_data.clone();

        // Single request: one item, or a flat list, kept as sent.
        let (ps, _) = requests(r#"{"text": "a", "image_data": "http://x/i.jpg"}"#).unwrap();
        assert_eq!(images_of(&ps[0]), vec![src("http://x/i.jpg")]);
        assert!(ps[0].has_multimodal());
        let (ps, _) = requests(r#"{"text": "a", "image_data": ["u1", {"url": "u2"}]}"#).unwrap();
        assert_eq!(
            images_of(&ps[0]),
            vec![
                src("u1"),
                MmItem::Ref {
                    url: "u2".into(),
                    hints: Default::default(),
                },
            ]
        );

        // Batch + scalar image: broadcast, one image per item.
        let (ps, _) = requests(r#"{"text": ["a", "b"], "image_data": "u"}"#).unwrap();
        for p in &ps {
            assert_eq!(images_of(p), vec![src("u")]);
            assert!(p.has_multimodal());
        }

        // Batch + per-item list: element i goes to item i; nested lists are
        // per-item lists.
        let (ps, _) = requests(r#"{"text": ["a", "b"], "image_data": ["u1", "u2"]}"#).unwrap();
        assert_eq!(images_of(&ps[0]), vec![src("u1")]);
        assert_eq!(images_of(&ps[1]), vec![src("u2")]);
        let (ps, _) =
            requests(r#"{"text": ["a", "b"], "image_data": [["u1", "u2"], null]}"#).unwrap();
        assert_eq!(images_of(&ps[0]), vec![src("u1"), src("u2")]);
        assert!(!ps[1].has_multimodal());

        // Batch + wrong-length list is a 400, as is the batch shape on a single.
        assert!(requests(r#"{"text": ["a", "b"], "image_data": ["u1"]}"#).is_err());
        assert!(requests(r#"{"text": "a", "image_data": [["u1"]]}"#).is_err());

        // null / [] mean "no multimodal input".
        let (ps, _) = requests(r#"{"text": "a", "image_data": null}"#).unwrap();
        assert!(!ps[0].has_multimodal());
        let (ps, _) = requests(r#"{"text": "a", "image_data": []}"#).unwrap();
        assert!(!ps[0].has_multimodal());

        // Batch + scalar video broadcasts too (Python leaves it unwrapped, but
        // every request's input is an item list here).
        let (ps, _) = requests(r#"{"text": ["a", "b"], "video_data": "v"}"#).unwrap();
        assert_eq!(ps[1].mm.as_ref().unwrap().video_data, vec![src("v")]);
        assert!(ps[1].has_multimodal());
    }

    #[test]
    fn oversized_mm_broadcast_rejected() {
        let big = MmItem::Source("x".repeat(MAX_BROADCAST_CLONE_BYTES / 2 + 1));
        let err = multimodal::fan_out(Some(MmDataInput::One(big.clone())), 2, true, "image_data")
            .err()
            .unwrap();
        assert!(err.to_string().contains("broadcast"), "{err}");
        // A per-item list of the same total size moves, not clones: accepted.
        let list = MmDataInput::Many(vec![Some(big), Some(MmItem::Source("y".into()))]);
        assert!(multimodal::fan_out(Some(list), 2, true, "image_data").is_ok());
        // Small scalars broadcast fine.
        let small = MmDataInput::One(MmItem::Source("u1".into()));
        assert!(multimodal::fan_out(Some(small), 2, true, "audio_data").is_ok());
    }

    /// `mm_hashes` rides only on single requests (Python `__getitem__`
    /// parity: batches drop it) and lives in the mm data.
    #[test]
    fn mm_hashes_single_only() {
        let (ps, _) =
            requests(r#"{"text": "a", "image_data": "u", "mm_hashes": ["a1b2", "0xff"]}"#).unwrap();
        assert_eq!(ps[0].mm.as_ref().unwrap().mm_hashes, vec!["a1b2", "0xff"]);

        // A batch cannot carry hashes (Python drops them), so it is rejected,
        // as is the nested batch shape on a single request...
        for body in [
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_hashes": [["x"], ["y"]]}"#,
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_hashes": ["x", "y"]}"#,
            r#"{"text": "a", "image_data": "u", "mm_hashes": [["x"]]}"#,
        ] {
            let err = requests(body).err().unwrap();
            assert!(matches!(err, Error::Validation(_)), "{body}: {err:?}");
        }
        // ...while an absent or empty field is not a payload and must still pass.
        for body in [
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_hashes": null}"#,
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_hashes": []}"#,
        ] {
            assert!(requests(body).is_ok(), "{body}");
        }
    }

    fn labels_by_modality(req: &GenerateRequest) -> Vec<(&str, Vec<&str>)> {
        req.mm_routing_labels
            .as_ref()
            .map_or_else(Vec::new, |labels| {
                labels
                    .by_modality()
                    .map(|(modality, labels)| {
                        (modality, labels.iter().map(String::as_str).collect())
                    })
                    .collect()
            })
    }

    /// Python `mm_routing_labels_by_modality`: images, then videos, then audio,
    /// a null media entry being no input; no labels carry nothing.
    #[test]
    fn mm_routing_labels_group_by_modality() {
        let (ps, _) = requests(
            r#"{"text": "a", "image_data": ["i1", null, "i2"], "audio_data": "a1",
                "mm_routing_labels": ["x", "", "z"]}"#,
        )
        .unwrap();
        assert_eq!(
            labels_by_modality(&ps[0]),
            [("image", vec!["x", ""]), ("audio", vec!["z"])]
        );
        for body in [
            r#"{"text": "a", "mm_routing_labels": []}"#,
            r#"{"text": "a", "image_data": "u", "mm_routing_labels": null}"#,
        ] {
            assert_eq!(
                requests(body).unwrap().0[0].mm_routing_labels,
                None,
                "{body}"
            );
        }
    }

    /// Labels ride as a msgpack map buffer holding only the present
    /// modalities, Python's `Dict[str, List[str]]`; unlabeled requests send none.
    #[test]
    fn mm_routing_labels_ride_as_a_map_buffer() {
        use crate::message::buffers::{BufferData, BufferStore, find};
        let (mut ps, _) = requests(
            r#"{"input_ids": [1], "image_data": ["a", "b"], "audio_data": "c",
                "mm_routing_labels": ["x", "", "y"]}"#,
        )
        .unwrap();
        let buffers = ps[0].take_buffers();
        let Some(BufferStore::Inline(BufferData::U8(map))) =
            find(&buffers, "mm_routing_labels").map(|b| &b.store)
        else {
            panic!("labels must ride as an inline u8 buffer");
        };
        let list = |labels: &[&str]| rmpv::Value::Array(labels.iter().map(|&l| l.into()).collect());
        assert_eq!(
            rmpv::decode::read_value(&mut &map[..]).unwrap(),
            rmpv::Value::Map(vec![
                ("image".into(), list(&["x", ""])),
                ("audio".into(), list(&["y"])),
            ])
        );
        let (mut ps, _) = requests(r#"{"input_ids": [1], "image_data": "a"}"#).unwrap();
        let buffers = ps[0].take_buffers();
        assert!(find(&buffers, "mm_routing_labels").is_none());
    }

    /// A batch takes one entry per request: a list, one label, or null, each
    /// checked against that request's own media.
    #[test]
    fn batch_mm_routing_labels_split_per_request() {
        for body in [
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_routing_labels": [["x"], ["y"]]}"#,
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_routing_labels": ["x", "y"]}"#,
        ] {
            let (ps, _) = requests(body).unwrap();
            assert_eq!(labels_by_modality(&ps[0]), [("image", vec!["x"])], "{body}");
            assert_eq!(labels_by_modality(&ps[1]), [("image", vec!["y"])], "{body}");
        }
        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "image_data": [["u", "v"], []], "video_data": [null, "w"],
                "mm_routing_labels": [["x", "y"], ["z"]]}"#,
        )
        .unwrap();
        assert_eq!(labels_by_modality(&ps[0]), [("image", vec!["x", "y"])]);
        assert_eq!(labels_by_modality(&ps[1]), [("video", vec!["z"])]);
        // Python's mixed and null entries: null leaves a request with media unlabeled.
        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "image_data": [["u"], ["v", "w"]], "mm_routing_labels": ["x", ["y", "z"]]}"#,
        )
        .unwrap();
        assert_eq!(labels_by_modality(&ps[0]), [("image", vec!["x"])]);
        assert_eq!(labels_by_modality(&ps[1]), [("image", vec!["y", "z"])]);
        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "image_data": ["u", "v"], "mm_routing_labels": [null, ["x"]]}"#,
        )
        .unwrap();
        assert_eq!(ps[0].mm_routing_labels, None);
        assert_eq!(labels_by_modality(&ps[1]), [("image", vec!["x"])]);
    }

    /// Rejections match Python's `GenerateReqInput` messages; the byte cap
    /// counts UTF-8 bytes, not chars.
    #[test]
    fn mm_routing_labels_reject_as_python_does() {
        let at_cap = "a".repeat(MAX_MM_ROUTING_LABEL_BYTES);
        let over_cap = "\u{e9}".repeat(MAX_MM_ROUTING_LABEL_BYTES / 2 + 1);
        let single = |labels: &str| {
            format!(r#"{{"text": "a", "image_data": "u", "mm_routing_labels": {labels}}}"#)
        };
        assert!(requests(&single(&format!(r#"["{at_cap}"]"#))).is_ok());
        let batch = |labels: &str| {
            format!(
                r#"{{"text": ["a", "b"], "image_data": ["u", "v"], "mm_routing_labels": {labels}}}"#
            )
        };
        for (body, message) in [
            (
                r#"{"text": "a", "image_data": ["u", "v"], "mm_routing_labels": ["x"]}"#.to_owned(),
                "mm_routing_labels has 1 labels for 2 image, video and audio inputs",
            ),
            (
                r#"{"text": "a", "mm_routing_labels": ["x"]}"#.to_owned(),
                "mm_routing_labels has 1 labels for 0 image, video and audio inputs",
            ),
            (
                single(r#"[["x"]]"#),
                "mm_routing_labels must contain only strings",
            ),
            (
                single(&format!(r#"["{over_cap}"]"#)),
                "mm_routing_labels has a label longer than 128 bytes",
            ),
            (
                batch(r#"[["x"]]"#),
                "mm_routing_labels must be a list with one entry per request",
            ),
            (
                batch("[]"),
                "mm_routing_labels must be a list with one entry per request",
            ),
            (
                batch(r#"[["x"], ["y", "z"]]"#),
                "mm_routing_labels[1] has 2 labels for 1 image, video and audio inputs",
            ),
            (
                single("[null]"),
                "mm_routing_labels must contain only strings",
            ),
            // `[]` is zero labels, not null: a request with media must label each input.
            (
                batch(r#"[[], ["x"]]"#),
                "mm_routing_labels[0] has 0 labels for 1 image, video and audio inputs",
            ),
        ] {
            match requests(&body) {
                Err(Error::Validation(error)) => assert_eq!(error, message, "{body}"),
                other => panic!("{body}: {other:?}"),
            }
        }
    }

    /// The body limit is disabled, so an unbounded batch turns a small body into an
    /// unbounded allocation. Worse, broadcasting `sampling_params` deep-clones the
    /// client's `custom_params`/`logit_bias`/`stop` once per prompt, so the blow-up
    /// is quadratic in the body — and a Rust allocation failure `abort()`s the
    /// scheduler process rather than raising. Both the count and the product are
    /// capped before any column is built.
    #[test]
    fn oversized_batches_are_rejected_before_allocating() {
        let cap = usize::try_from(*MAX_BATCH_REQS_PER_HTTP_REQ).unwrap();
        let texts: Vec<String> = (0..cap + 1).map(|i| i.to_string()).collect();
        let body = serde_json::json!({ "text": texts }).to_string();
        let err = requests(&body).unwrap_err().to_string();
        assert!(err.contains("exceeds the maximum"), "{err}");

        // At the cap it is accepted.
        let texts: Vec<String> = (0..cap).map(|i| i.to_string()).collect();
        let (reqs, _) = requests(&serde_json::json!({ "text": texts }).to_string()).unwrap();
        assert_eq!(reqs.len(), cap);

        // A small batch with a huge broadcast `custom_params` is the quadratic case:
        // few items, but each clone carries the whole blob. The item count is a
        // literal because this half asserts the BYTE budget, not the item cap —
        // it therefore assumes the default `SGLANG_MAX_BATCH_REQS_PER_HTTP_REQ`, since
        // a cap below 200 would trip the item check first and report that instead.
        let blob = "x".repeat(1 << 20); // 1 MiB
        let body = serde_json::json!({
            "text": vec!["hi"; 200],
            "sampling_params": { "custom_params": { "k": blob } },
        })
        .to_string();
        let err = requests(&body).unwrap_err().to_string();
        assert!(err.contains("would allocate more than"), "{err}");
    }

    #[test]
    fn negative_batch_limit_disables_the_item_cap() {
        assert!(!batch_size_exceeds_limit(usize::MAX, -1));
        assert!(batch_size_exceeds_limit(11, 10));
        assert!(!batch_size_exceeds_limit(10, 10));
    }

    /// `token_ids_logprob` mirrors Python `_normalize_batch`'s nested-structure
    /// branch: a flat list broadcasts to every prompt, a list of lists is
    /// per-prompt. Regression — the whole value used to be cloned to every item.
    #[test]
    fn token_ids_logprob_broadcasts_flat_and_splits_nested() {
        let (ps, _) = requests(r#"{"text": ["a", "b"], "token_ids_logprob": [1, 2]}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, Some(vec![1, 2]));
        assert_eq!(ps[1].token_ids_logprob, Some(vec![1, 2]));

        let (ps, _) =
            requests(r#"{"text": ["a", "b"], "token_ids_logprob": [[1], [2, 3]]}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, Some(vec![1]));
        assert_eq!(ps[1].token_ids_logprob, Some(vec![2, 3]));

        let err = requests(r#"{"text": ["a", "b"], "token_ids_logprob": [[1]]}"#).unwrap_err();
        assert!(
            err.to_string().contains("does not match batch size"),
            "{err}"
        );

        let (ps, _) = requests(r#"{"text": ["a", "b"]}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, None);
    }

    /// An empty `token_ids_logprob` means "none requested" and must reach the
    /// scheduler as None, whose guards are `x is not None` — `Some([])` enters the
    /// token-ids-logprob path and computes nothing. The collapse is per item, so it
    /// covers every shape: Python only collapses the outer value
    /// (`if not self.token_ids_logprob`, io_struct.py:439,612) and passes inner
    /// empties through its nested branch verbatim.
    #[test]
    fn empty_token_ids_logprob_collapses_to_none() {
        let (ps, _) = requests(r#"{"text": "a", "token_ids_logprob": []}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, None);

        let (ps, _) = requests(r#"{"text": ["a", "b"], "token_ids_logprob": []}"#).unwrap();
        assert!(ps.iter().all(|p| p.token_ids_logprob.is_none()));

        // Nested, every item empty — Python would ship four `[]`s here.
        let (ps, _) =
            requests(r#"{"text": ["a", "b", "c", "d"], "token_ids_logprob": [[], [], [], []]}"#)
                .unwrap();
        assert!(ps.iter().all(|p| p.token_ids_logprob.is_none()));

        // Nested and mixed: only the empty cell collapses.
        let (ps, _) = requests(r#"{"text": ["a", "b"], "token_ids_logprob": [[], [7]]}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, None);
        assert_eq!(ps[1].token_ids_logprob, Some(vec![7]));

        // A non-empty list is untouched.
        let (ps, _) = requests(r#"{"text": "a", "token_ids_logprob": [7]}"#).unwrap();
        assert_eq!(ps[0].token_ids_logprob, Some(vec![7]));
    }

    /// The logprob/hidden options take Python's batch form too
    /// (`Union[List[T], T]`): a scalar broadcasts, a list is per-prompt.
    #[test]
    fn logprob_options_broadcast_scalar_and_split_list() {
        let (ps, _) =
            requests(r#"{"text": ["a", "b"], "return_logprob": true, "top_logprobs_num": 3}"#)
                .unwrap();
        assert!(ps[0].return_logprob);
        assert_eq!(ps[1].top_logprobs_num, 3);

        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "return_logprob": [true, false],
                "logprob_start_len": [0, 2], "return_hidden_states": [false, true]}"#,
        )
        .unwrap();
        assert!(ps[0].return_logprob);
        assert!(!ps[1].return_logprob);
        assert_eq!(ps[0].logprob_start_len, 0);
        assert_eq!(ps[1].logprob_start_len, 2);
        assert!(ps[1].return_hidden_states);

        let err = requests(r#"{"text": ["a", "b"], "return_logprob": [true]}"#).unwrap_err();
        assert!(
            err.to_string().contains("does not match batch size"),
            "{err}"
        );
    }

    /// `{"input_ids": []}` parses as one prompt with no ids, so the batch-size
    /// guard misses it; Python's `_determine_batch_size` raises "input_ids cannot
    /// be empty." Regression — it used to reach the tokenizer with no text.
    #[test]
    fn empty_input_ids_is_rejected() {
        let err = requests(r#"{"input_ids": []}"#).unwrap_err();
        assert!(
            err.to_string().contains("input_ids cannot be empty"),
            "{err}"
        );

        let err = requests(r#"{"input_ids": [[1, 2], []]}"#).unwrap_err();
        assert!(err.to_string().contains("cannot be empty"), "{err}");

        assert!(requests(r#"{"input_ids": [1, 2]}"#).is_ok());
        assert!(requests(r#"{"input_ids": [[1], [2]]}"#).is_ok());
    }

    /// Two items in one request cannot share an rid. Mirrors Python
    /// `_validate_rid_uniqueness` — and it must be checked on the RAW strings,
    /// because `Rid::from_client` would otherwise make the duplicates distinct and
    /// the client would get two response entries carrying the same `meta_info.id`.
    #[test]
    fn duplicate_rids_within_one_request_are_rejected() {
        let err = requests(r#"{"text": ["a", "b"], "rid": ["x", "x"]}"#).unwrap_err();
        assert!(err.to_string().contains("duplicate request IDs"), "{err}");

        assert!(requests(r#"{"text": ["a", "b"], "rid": ["x", "y"]}"#).is_ok());
        let (ps, _) = requests(r#"{"text": ["a", "b"], "rid": "x"}"#).unwrap();
        assert_eq!(ps[0].rid.client_facing(), "x_0");
        assert_eq!(ps[1].rid.client_facing(), "x_1");
    }

    /// The scheduler treats a `HEALTH_CHECK` rid as a probe: dropped while busy,
    /// run with the client's parameters when idle. A client may not send one,
    /// alone, as a batch base, in a list, or on the paths that keep the rid bare.
    #[test]
    fn client_rids_with_the_health_check_prefix_are_rejected() {
        for body in [
            r#"{"text": "a", "rid": "HEALTH_CHECK_0"}"#,
            r#"{"text": "a", "rid": "HEALTH_CHECK"}"#,
            r#"{"text": ["a", "b"], "rid": "HEALTH_CHECK_x"}"#,
            r#"{"text": ["a", "b"], "rid": ["x", "HEALTH_CHECK_1"]}"#,
            r#"{"input_ids": [4], "rid": "HEALTH_CHECK_e",
                "encoder_handoff": {"encoder_url": "http://e:30000"}}"#,
        ] {
            let err = requests(body).unwrap_err();
            assert!(err.to_string().contains("reserved prefix"), "{body}: {err}");
        }
        let (ps, _) = requests(r#"{"text": "a", "rid": "xHEALTH_CHECK"}"#).unwrap();
        assert_eq!(ps[0].rid.client_facing(), "xHEALTH_CHECK");
    }

    /// The collision this whole scheme exists to prevent: two CONCURRENT requests
    /// naming the same rid. They must end up with different internal `Rid`s — the
    /// detok table is keyed on it, and `Register` is an insert-overwrite, so equal
    /// rids would evict the first client's sink and deliver its remaining chunks to
    /// the second's connection. Both still see their own rid echoed back.
    #[test]
    fn concurrent_requests_sharing_an_rid_get_distinct_internal_rids() {
        let (a, _) = requests(r#"{"text": "a", "rid": "same"}"#).unwrap();
        let (b, _) = requests(r#"{"text": "b", "rid": "same"}"#).unwrap();
        assert_ne!(
            a[0].rid, b[0].rid,
            "a shared client rid must not become a shared internal rid"
        );
        assert_eq!(a[0].rid.client_facing(), "same");
        assert_eq!(b[0].rid.client_facing(), "same");
    }

    /// PD bootstrap fields fan out like Python `_normalize_bootstrap_params`:
    /// scalars broadcast, except a scalar `bootstrap_room` which becomes
    /// `room + i` (each batch item needs a distinct room — rooms are the P↔D
    /// pairing key); lists are per-item and must match the batch length.
    #[test]
    fn bootstrap_fields_fan_out() {
        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "bootstrap_host": "h", "bootstrap_port": 8998,
                "bootstrap_room": 7, "routed_dp_rank": 1}"#,
        )
        .unwrap();
        for (i, p) in ps.iter().enumerate() {
            assert_eq!(p.bootstrap_host.as_deref(), Some("h"));
            assert_eq!(p.bootstrap_port, Some(8998));
            assert_eq!(p.bootstrap_room, Some(7 + i as i64));
            assert_eq!(p.routed_dp_rank, Some(1));
        }

        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "bootstrap_host": ["h1", "h2"],
                "bootstrap_room": [10, 20]}"#,
        )
        .unwrap();
        assert_eq!(ps[0].bootstrap_host.as_deref(), Some("h1"));
        assert_eq!(ps[1].bootstrap_host.as_deref(), Some("h2"));
        assert_eq!(ps[0].bootstrap_room, Some(10));
        assert_eq!(ps[1].bootstrap_room, Some(20));

        let err = requests(r#"{"text": ["a", "b"], "bootstrap_room": [1, 2, 3]}"#).unwrap_err();
        assert!(err.to_string().contains("bootstrap_room"), "{err}");
    }

    /// `extra_key` fans out like Python `_normalize_extra_key` (and
    /// `cache_salt` like `_normalize_cache_salt`, the same rules): one key
    /// broadcasts, a list is per item and must match the batch (and needs a
    /// batch), and an empty key means none.
    #[test]
    fn cache_keys_fan_out() {
        let (ps, _) = requests(r#"{"text": "a", "extra_key": "salt"}"#).unwrap();
        assert_eq!(ps[0].extra_key.as_deref(), Some("salt"));
        let (ps, _) = requests(r#"{"text": ["a", "b"], "extra_key": "salt"}"#).unwrap();
        assert!(ps.iter().all(|p| p.extra_key.as_deref() == Some("salt")));
        let (ps, _) = requests(r#"{"text": ["a", "b"], "extra_key": ["k", ""]}"#).unwrap();
        assert_eq!(ps[0].extra_key.as_deref(), Some("k"));
        assert_eq!(ps[1].extra_key, None);
        let (ps, _) = requests(r#"{"text": "a", "extra_key": ""}"#).unwrap();
        assert_eq!(ps[0].extra_key, None);
        assert!(requests(r#"{"text": "a", "extra_key": ["k"]}"#).is_err());

        let err = requests(r#"{"text": ["a", "b"], "extra_key": ["k"]}"#).unwrap_err();
        assert!(err.to_string().contains("extra_key"), "{err}");

        let (ps, _) = requests(r#"{"text": ["a", "b"], "cache_salt": ["s", ""]}"#).unwrap();
        assert_eq!(ps[0].cache_salt.as_deref(), Some("s"));
        assert_eq!(ps[1].cache_salt, None);
        assert!(requests(r#"{"text": "a", "cache_salt": ["s"]}"#).is_err());
        let (ps, _) =
            requests(r#"{"text": ["a", "b"], "cache_salt": "s", "require_reasoning": true}"#)
                .unwrap();
        assert!(ps.iter().all(|p| p.cache_salt.as_deref() == Some("s")));
        assert!(ps.iter().all(|p| p.require_reasoning));
    }

    /// The PD router (mini_lb) and PD-warmup payload shapes must parse. The
    /// router sends `bootstrap_port: [null, …]` when no port was configured
    /// (the scheduler fills its default) — null list elements must parse.
    #[test]
    fn accepts_pd_router_and_warmup_payloads() {
        let (ps, _) = requests(
            r#"{"text": ["a", "b"], "bootstrap_host": ["h", "h"],
                "bootstrap_port": [null, null],
                "bootstrap_room": [123456789, 987654321]}"#,
        )
        .unwrap();
        assert_eq!(ps[0].bootstrap_host.as_deref(), Some("h"));
        assert_eq!(ps[0].bootstrap_port, None);
        assert_eq!(ps[1].bootstrap_room, Some(987654321));

        let (ps, is_batch) = requests(
            r#"{"sampling_params": {"temperature": 0.0, "max_new_tokens": 8,
                                    "ignore_eos": true},
                "bootstrap_host": "2.2.2.2", "bootstrap_room": 0,
                "input_ids": [10, 11, 12, 13], "routed_dp_rank": 0}"#,
        )
        .unwrap();
        assert!(!is_batch);
        assert_eq!(ps[0].bootstrap_host.as_deref(), Some("2.2.2.2"));
        assert_eq!(ps[0].bootstrap_room, Some(0));
        assert_eq!(ps[0].routed_dp_rank, Some(0));
    }
}
