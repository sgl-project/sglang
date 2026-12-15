//! The worker pool: drain requests in `Encoding`, run the selected processor,
//! and hand each request back with the expanded ids and the named feature
//! buffers that ride the ring with it.

use std::any::Any;
use std::collections::BTreeMap;
use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use futures::FutureExt;
use futures::future::BoxFuture;
use tokio::sync::{OwnedSemaphorePermit, Semaphore};

use sglang_mm::pipeline::{Tensor, TensorData};
use sglang_processor::MmOutput;
use sglang_processor::dynamo_multimodal::audio::decode::DecodeLimits as AudioDecodeLimits;
use sglang_processor::dynamo_multimodal::processor::{self as dynamo, PositionOutput};

use super::encoded::{MRope, MmEncodedEntry, MmEncodedItem, MmMeta, MmMetaValue, MmModality};
use crate::message::buffers::{Buffer, BufferData, BufferStore, ExternalBuffer};
use crate::message::config::MmSpec;
use crate::message::finish_reason::AbortReason;
use crate::message::multimodal::{MediaHints, MmItem};
use crate::message::request::{MmData, Request, RequestKind};
use crate::message::types::TokenIds;
use crate::tokenizer_manager::to_scheduler::{Limits, input_length_error};
use crate::tokenizer_manager::wiring::TmEvent;
use crate::utils::error::Error;
use crate::utils::fsm::Event;
use crate::utils::runtime::Runnable;
use crate::utils::threads::ThreadPanics;

/// Preserve legacy routing hints for observers. These do not override the
/// full content identity computed by `make_buffers` for cache equality.
fn apply_caller_hashes<'a>(hashes: impl ExactSizeIterator<Item = &'a mut u64>, caller: &[String]) {
    if caller.is_empty() {
        return;
    }
    if caller.len() != hashes.len() {
        tracing::warn!(
            caller = caller.len(),
            items = hashes.len(),
            "mm_hashes length != mm item count; ignoring caller hashes"
        );
        return;
    }
    for (hash, entry) in hashes.zip(caller) {
        match parse_caller_hash(entry) {
            Some(v) => *hash = v,
            None => tracing::warn!(%entry, "malformed mm_hashes entry; keeping computed hash"),
        }
    }
}

/// Hex of any width, as Python's `int(hex_hash, 16)` takes it (a full SHA-256
/// being the common case), keeping the low 64 bits in this legacy field only.
fn parse_caller_hash(entry: &str) -> Option<u64> {
    let hex = entry.strip_prefix("0x").unwrap_or(entry);
    if hex.is_empty() || !hex.bytes().all(|b| b.is_ascii_hexdigit()) {
        return None;
    }
    u64::from_str_radix(&hex[hex.len().saturating_sub(16)..], 16).ok()
}

/// Complete result of one multimodal processor invocation.
pub struct MmProcessOutput {
    /// The final placeholder-expanded prompt ids.
    pub input_ids: TokenIds,
    pub result: MmEncodedEntry,
    /// Whatever the processor hands itself from [`MmProcessor::process`] to
    /// [`MmProcessor::processed`]; dropped before the request is queued.
    pub extension: Option<Box<dyn std::any::Any + Send>>,
}

/// The request a multimodal result belongs to (see [`MmProcessor::processed`]).
#[derive(Clone, Copy, Debug)]
pub struct MmRequestInfo<'a> {
    /// The rid the client sent (or the minted one), not the scheduler's
    /// uniquified rid.
    pub rid: &'a str,
    /// The uniquified rid, unique among the process's requests: the
    /// [`crate::GenerateRequest::rid`] a [`crate::GenerateHook`] saw.
    pub runtime_rid: &'a str,
    pub bootstrap_room: Option<i64>,
    /// The request's [`MmIngress::context`](crate::MmIngress::context) (a
    /// body hook's or an in-process multimodal processing's
    /// [`crate::MmRequestContext`]), for the hooks that do not get its
    /// [`MmData`]; never decoded from a client's body.
    pub context: Option<&'a (dyn Any + Send + Sync)>,
}

/// Client/server class of a media preparation or processing failure,
/// mirroring Python's loader and processor contract: `ValueError` is a 400,
/// any other exception a 500.
#[derive(Clone, Debug, PartialEq, Eq, thiserror::Error)]
pub enum MediaError {
    /// Bad input from the client (400).
    #[error("{0}")]
    Client(String),
    /// A fault on the server side, e.g. a media backend that is down (500).
    #[error("{0}")]
    Server(String),
    /// A failure the processor answers as a scheduler abort would: its
    /// status, `err_type`, other keys and native stream `error_frame`.
    #[error("{}", .0.client_message())]
    Status(Arc<AbortReason>),
}

/// Multimodal processor shared by built-in and external implementations.
/// Implementations run on the fixed Rust worker pool and must not retain
/// request-scoped Python objects. `input_ids` arrive tokenized (the FSM runs
/// `Tokenizing` before `Encoding` for a text prompt), so a processor never
/// tokenizes: it expands placeholders in ids. `mm` is the request's media,
/// owned.
///
/// The media hooks run earlier, during admission on the API runtime, before
/// any media is fetched or the request reaches the worker pool.
pub trait MmProcessor: Send + Sync {
    /// `Err` is the request's media refused (`Client`, e.g. an undecodable
    /// image) or the processor's own failure (`Server`).
    fn process(&self, input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError>;

    /// Reject a request's media before any of it is fetched, e.g. a modality
    /// the served model cannot encode. `Err` is a client error (400). Runs on
    /// an async worker, so it must not block.
    fn check_media(&self, _mm: &MmData) -> Result<(), String> {
        Ok(())
    }

    /// Validate media and any caller-supplied token IDs before prefetch. This
    /// runs on the async admission path, so it must not block. An `Err` rejects
    /// the request as invalid input (HTTP 400). Overrides must call
    /// [`Self::check_media`] to preserve the processor's prefetch checks.
    ///
    /// Text prompts have no token IDs at admission. The built-in processor
    /// calls this hook again after tokenization, with the IDs available.
    fn check_media_with_prompt(
        &self,
        mm: &MmData,
        _input_ids: Option<&[i64]>,
    ) -> Result<(), String> {
        self.check_media(mm)
    }

    /// A processor may lower the whole-request media budget before fetch.
    /// The prefetch layer charges I/O sources. Processors overriding this
    /// hook can pass its return value to [`crate::resolve_media_work_with_budget`]
    /// in `process` to apply the same cap to inline input.
    fn media_byte_limit(&self) -> Option<u64> {
        None
    }

    /// One I/O-backed source the processor already holds (e.g. in a cache),
    /// its bytes charged to `budget`. Runs on an async worker before the
    /// source's blocking fetch is scheduled, so it must not block. `None`
    /// leaves the source to [`MmProcessor::fetch_media`], which also reports
    /// any failure.
    fn cached_media(
        &self,
        _source: &str,
        _modality: MmModality,
        _budget: &crate::MediaByteBudget,
    ) -> Option<bytes::Bytes> {
        None
    }

    /// Fetch one I/O-backed source, charging its bytes to `budget`; runs on
    /// the API runtime's blocking pool. `Ok(None)` leaves the source to the
    /// built-in fetcher (`http(s)://`, `file://` and absolute paths), which
    /// rejects every other URI scheme.
    fn fetch_media(
        &self,
        _source: &str,
        _modality: MmModality,
        _budget: &crate::MediaByteBudget,
    ) -> Result<Option<bytes::Bytes>, MediaError> {
        Ok(None)
    }

    /// How long one source's blocking fetch (this processor's, then the
    /// built-in fetcher's) may take before the request fails without
    /// waiting for it; the fetch thread finishes on its own. `None` waits
    /// for the fetch to return.
    fn media_fetch_deadline(&self) -> Option<std::time::Duration> {
        None
    }

    /// Finish item layout after caller hash overrides, before feature publication.
    /// An item whose feature, auxiliary tensors, or metadata change here must
    /// not keep a precomputed `identity`.
    fn finalize(&self, _entry: &mut MmEncodedEntry) -> Result<(), String> {
        Ok(())
    }

    /// Observe a request's final result, as the scheduler will receive it
    /// (with the caller's `mm_hashes` applied, finalized, validated, each
    /// item's `identity` filled in, and its ids fitted to the context), on the
    /// worker before the request is queued for the scheduler. Lets an
    /// implementation hand the result on without waiting for the scheduler to
    /// drain the request. The default does nothing.
    fn processed(&self, _request: MmRequestInfo<'_>, _output: &MmProcessOutput) {}

    /// [`processed`](Self::processed), able to fail the request: `Err`
    /// rejects it with the error's class, as a [`process`](Self::process)
    /// error does, instead of queuing it for the scheduler. For an
    /// implementation that hands the result on and must not leave the request
    /// running when it cannot. The default observes the result with
    /// `processed` and queues the request.
    fn try_processed(
        &self,
        request: MmRequestInfo<'_>,
        output: &MmProcessOutput,
    ) -> Result<(), MediaError> {
        self.processed(request, output);
        Ok(())
    }

    /// Publish one request's item features in the processor's own transport
    /// (e.g. a device memory pool the scheduler reads) instead of the worker's
    /// inline or shm buffers: one entry per item, in order, `None` for a
    /// feature it leaves to the worker (the default, for all of them), which
    /// the worker lays out as if nothing were published. Runs on the worker
    /// after [`try_processed`](Self::try_processed); `Err` fails the request
    /// (500).
    fn publish_features(
        &self,
        items: &[MmEncodedItem],
    ) -> Result<Vec<Option<Box<dyn ExternalBuffer>>>, String> {
        Ok(items.iter().map(|_| None).collect())
    }

    /// Threads that run [`publish_features`](Self::publish_features), and lay
    /// out the request's buffers, off the workers: a worker hands each request
    /// on once [`try_processed`](Self::try_processed) accepted it, and
    /// processes its next request while that one's features are published. 0
    /// (the default) publishes on the worker.
    fn feature_publishers(&self) -> usize {
        0
    }

    /// Whether native `/generate` request `parts` (a single POST or PUT that
    /// no wrapper rewrote) keeps its body as received, for
    /// [`MmIngress::received_body`](crate::MmIngress::received_body). Asked
    /// only when the server was started with `keep_received_body`.
    fn keeps_received_body(&self, _parts: &http::request::Parts) -> bool {
        false
    }

    /// Whether this processor resolves the request's media itself (in
    /// [`offload`](Self::offload)), so admission fetches none of it. Asked
    /// after [`check_media_with_prompt`](Self::check_media_with_prompt).
    fn resolves_media(&self, _mm: &MmData) -> bool {
        false
    }

    /// How many [`offload`](Self::offload) futures may be in flight at once,
    /// across the pool; past it a request fails as the pool's queue being
    /// full. `None` (the default): this processor never offloads.
    fn offload_limit(&self) -> Option<usize> {
        None
    }

    /// Asynchronous work for one request, run on the API runtime before the
    /// request is processed: `Ok(None)` processes it with
    /// [`process`](Self::process), a future with
    /// [`process_offloaded`](Self::process_offloaded) once the future
    /// resolves, and `Err` fails the request at once, before it takes an
    /// offload slot. Runs on the worker only when
    /// [`offload_limit`](Self::offload_limit) is set. The future may be
    /// dropped unpolled (the limit is reached) or mid-flight (the request is
    /// cancelled), so it must do nothing that needs undoing before it is
    /// first polled.
    fn offload(&self, _request: OffloadRequest<'_>) -> Result<Option<OffloadFuture>, MediaError> {
        Ok(None)
    }

    /// [`process`](Self::process) for a request whose
    /// [`offload`](Self::offload) future resolved to `offloaded`.
    fn process_offloaded(
        &self,
        _input_ids: TokenIds,
        _mm: MmData,
        _offloaded: Box<dyn Any + Send>,
    ) -> Result<MmProcessOutput, MediaError> {
        Err(MediaError::Server(
            "the processor offloaded a request it cannot process".into(),
        ))
    }
}

/// What [`MmProcessor::offload`] gets for one request.
pub struct OffloadRequest<'a> {
    pub request: MmRequestInfo<'a>,
    /// The unexpanded prompt ids.
    pub input_ids: &'a [i64],
    pub mm: &'a MmData,
    /// The API runtime, which runs the returned future.
    pub runtime: &'a tokio::runtime::Handle,
}

/// The future [`MmProcessor::offload`] returns.
pub type OffloadFuture = BoxFuture<'static, Result<Box<dyn Any + Send>, MediaError>>;

/// The built-in path: SGLang's pipeline (`sglang_processor::mm`) over the
/// request's resolved media bytes.
struct BuiltinMmProcessor {
    pipeline: sglang_processor::MmProcessor,
    audio: Option<AudioInput>,
    /// Encodes the text an expansion inserts, such as a video's timestamps or a
    /// Kimi-K3 image's size; `None` without a tokenizer, as under `skip_tokenizer_init`.
    text: Option<ExpansionText>,
    /// A video spec and a tokenizer; without both, video is refused.
    takes_video: bool,
    /// The family reads a chat video's `preprocess_kwargs` hints.
    preprocess_hints: bool,
    /// The family refuses a `/generate` video object.
    refuses_video_objects: bool,
    /// The video hints the family takes and ignores.
    dropped_hints: &'static [&'static str],
}

impl BuiltinMmProcessor {
    /// A video's hints as the family reads them; Python's processor ignores a chat
    /// video's `preprocess_kwargs` unless it is GLM's.
    fn read_hints<'a>(&self, hints: &'a MediaHints) -> Option<&'a MediaHints> {
        (!hints.preprocess || self.preprocess_hints).then_some(hints)
    }
}

/// Admission data for a single audio item with a start/pad/end placeholder.
struct AudioInput {
    limits: AudioDecodeLimits,
    placeholder: [i64; 3],
}

impl AudioInput {
    /// Mirrors `Qwen3AsrProcessor::layout_with_counts` in dynamo-multimodal.
    /// Recheck its single-item placeholder rule when updating the dependency.
    fn accepts_prompt(&self, ids: &[i64]) -> bool {
        let [start, pad, end] = self.placeholder;
        let mut parts = ids.split(|&id| id == pad);
        matches!(
            (parts.next(), parts.next(), parts.next()),
            (Some(before), Some(after), None)
                if before.last() == Some(&start) && after.first() == Some(&end)
        )
    }
}

/// The server's tokenizer as the Python processors encode the text an expansion
/// inserts: `tokenizer.encode(text, add_special_tokens=False)`.
struct ExpansionText(Arc<sglang_processor::DynamoTokenizer>);

impl dynamo::TextEncoder for ExpansionText {
    fn encode(&self, text: &str) -> sglang_processor::dynamo_multimodal::Result<Vec<i32>> {
        use sglang_processor::TextTokenizer;
        (self.0.encode(text, false))
            .map_err(|e| sglang_processor::dynamo_multimodal::MmError::internal(e.to_string()))
    }

    /// `tokenizer.decode(ids, skip_special_tokens=False)`, as `nano_nemotron_vl.py`
    /// reads a prompt of ids before its text path.
    fn decode(&self, ids: &[i32]) -> sglang_processor::dynamo_multimodal::Result<String> {
        let ids: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
        (self.0.tokenizer().decode(&ids, false))
            .map(String::from)
            .map_err(|e| sglang_processor::dynamo_multimodal::MmError::internal(e.to_string()))
    }
}

impl MmProcessor for BuiltinMmProcessor {
    fn media_byte_limit(&self) -> Option<u64> {
        self.audio
            .as_ref()
            .map(|audio| audio.limits.max_bytes as u64)
    }

    fn check_media(&self, mm: &MmData) -> Result<(), String> {
        if self.audio.is_some() {
            if mm.audio_data.len() != 1 || !mm.image_data.is_empty() || !mm.video_data.is_empty() {
                return Err(
                    "native audio accepts exactly one audio item and no image/video".into(),
                );
            }
            if let MmItem::Ref { hints, .. } = &mm.audio_data[0]
                && *hints != MediaHints::default()
            {
                return Err("native audio does not accept media hints".into());
            }
            return Ok(());
        }
        if !mm.audio_data.is_empty() && !self.pipeline.takes_audio() {
            return Err("unsupported modality: audio input".into());
        }
        // Python's `load_audio` refuses an audio object.
        if (mm.audio_data.iter()).any(|item| matches!(item, MmItem::Ref { .. })) {
            return Err("unsupported audio input type: an audio object".into());
        }
        for item in &mm.video_data {
            let Some(hints) = (match item {
                MmItem::Ref { hints, .. } => self.read_hints(hints),
                MmItem::Source(_) => None,
            }) else {
                continue;
            };
            if self.refuses_video_objects {
                return Err("unsupported video input type: a video object".into());
            }
            let budgets = [
                ("max_tokens_per_frame", hints.max_tokens_per_frame),
                ("max_image_tokens", hints.max_image_tokens),
            ];
            let ignored = (hints.detail.is_some().then_some("detail").into_iter())
                .chain(
                    budgets
                        .iter()
                        .filter_map(|(field, budget)| budget.map(|_| *field)),
                )
                .chain(hints.unread.iter().copied())
                .find(|hint| !self.dropped_hints.contains(hint));
            if let Some(field) = ignored {
                return Err(format!("video input does not take the `{field}` hint"));
            }
            // `glm4v.py` refuses a budget below 1.
            if let Some((field, _)) = budgets
                .iter()
                .find(|(_, budget)| budget.is_some_and(|b| b < 1))
            {
                return Err(format!(
                    "GLM video {field} must be a positive finite number"
                ));
            }
        }
        if !mm.video_data.is_empty() && !self.takes_video {
            return Err("unsupported modality: this server takes no video input".into());
        }
        Ok(())
    }

    fn check_media_with_prompt(
        &self,
        mm: &MmData,
        input_ids: Option<&[i64]>,
    ) -> Result<(), String> {
        self.check_media(mm)?;
        if let (Some(audio), Some(ids)) = (&self.audio, input_ids)
            && !audio.accepts_prompt(ids)
        {
            return Err("native audio expects one start/pad/end placeholder".into());
        }
        Ok(())
    }

    fn process(&self, input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
        self.check_media_with_prompt(&mm, Some(&input_ids))
            .map_err(MediaError::Client)?;
        let media = crate::resolve_media_work_with_budget(input_ids, mm, self.media_byte_limit())?;
        let input_ids = (media.input_ids.iter())
            .map(|&id| {
                i32::try_from(id)
                    .map_err(|_| MediaError::Server(format!("mm: token id {id} out of range")))
            })
            .collect::<Result<Vec<_>, _>>()?;
        if let Some(audio) = &self.audio {
            let output = self
                .pipeline
                .process_audio(&input_ids, &media.audios[0], &audio.limits)
                .map_err(media_error)?;
            return encode_output(output).map_err(MediaError::Server);
        }
        let input_ids = match &self.text {
            Some(text) if !media.videos.is_empty() => (self.pipeline)
                .rewrite_prompt(&input_ids, (media.images.len(), media.videos.len()), text)
                .map_err(media_error)?
                .unwrap_or(input_ids),
            _ => input_ids,
        };
        let images: Vec<&[u8]> = media.images.iter().map(|image| image.as_ref()).collect();
        let videos: Vec<sglang_processor::MmVideo> = (media.videos.iter())
            .zip(&media.video_hints)
            .map(|(bytes, hints)| sglang_processor::MmVideo {
                bytes,
                hints: (self.read_hints(hints)).map_or_else(Default::default, |hints| {
                    sglang_processor::VideoHints {
                        fps: hints.fps,
                        num_frames: hints.num_frames,
                        min_frames: hints.min_frames,
                        max_frames: hints.max_frames,
                    }
                }),
            })
            .collect();
        let audios: Vec<&[u8]> = media.audios.iter().map(|audio| audio.as_ref()).collect();
        let text: &dyn dynamo::TextEncoder = match &self.text {
            Some(text) => text,
            None => &sglang_processor::NoText,
        };
        let output = (self.pipeline)
            .process_media(&input_ids, &images, &videos, &audios, text)
            .map_err(media_error)?;
        encode_output(output).map_err(MediaError::Server)
    }
}

/// A pipeline error as the request's fault, or the server's when internal.
fn media_error(error: sglang_processor::ProcessorError) -> MediaError {
    match error {
        sglang_processor::ProcessorError::Internal(message) => MediaError::Server(message),
        other => MediaError::Client(other.to_string()),
    }
}

/// Map the pipeline's output straight onto the common encoded result: each
/// feature tensor is moved with its own shape and dtype, the per-item span
/// and hash ride along. A scalar integer kwarg rides in the item's metadata;
/// every other aux tensor keeps its shape.
fn encode_output(output: MmOutput) -> Result<MmProcessOutput, String> {
    let MmOutput {
        input_ids,
        items,
        positions,
    } = output;
    let items = items
        .into_iter()
        .map(|item| {
            let mut model_specific_data = BTreeMap::new();
            let mut auxiliary_tensors = BTreeMap::new();
            for (name, aux) in item.aux {
                match tensor(aux)? {
                    Tensor {
                        shape,
                        data: TensorData::I64(values),
                    } if shape.is_empty() => {
                        model_specific_data.insert(name, MmMetaValue::Int(values[0]));
                    }
                    aux => {
                        auxiliary_tensors.insert(name, aux);
                    }
                }
            }
            Ok(MmEncodedItem {
                modality: match item.modality {
                    dynamo::Modality::Image => MmModality::Image,
                    dynamo::Modality::Video => MmModality::Video,
                    dynamo::Modality::Audio => MmModality::Audio,
                    other => return Err(format!("mm: no scheduler modality for {other:?}")),
                },
                feature: tensor(item.feature)?,
                hash: item.hash,
                identity: None,
                descriptor_identity: None,
                offsets: item.offsets,
                model_specific_data,
                auxiliary_tensors,
            })
        })
        .collect::<Result<Vec<_>, String>>()?;
    let mrope = match positions {
        PositionOutput::MRope { positions, delta } => Some(MRope { positions, delta }),
        _ => None,
    };
    Ok(MmProcessOutput {
        input_ids: input_ids.into_iter().map(i64::from).collect(),
        result: MmEncodedEntry {
            items,
            token_ids: None,
            mrope,
        },
        extension: None,
    })
}

/// Dynamo's tensor as the one every processor hands the worker.
fn tensor(tensor: dynamo::Tensor) -> Result<Tensor, String> {
    let data = match tensor.data {
        dynamo::TensorData::F32(values) => TensorData::F32(values),
        dynamo::TensorData::I64(values) => TensorData::I64(values),
        dynamo::TensorData::Bf16(values) => TensorData::Bf16(values),
        _ => return Err("mm: unsupported tensor dtype from dynamo-multimodal".into()),
    };
    Ok(Tensor {
        shape: tensor.shape,
        data,
    })
}

/// Shared state of the multimodal path, built once at worker startup.
pub struct MmContext {
    pub processor: Arc<dyn MmProcessor>,
    /// Place the feature tensors the processor does not publish in POSIX
    /// shm. Set by the Python launcher (`RustMmProcessor._use_feature_shm`,
    /// or an embedding package's own rule) exactly when the scheduler
    /// broadcasts across ranks and will unwrap `ShmPointerMMData`.
    pub feature_shm: bool,
    /// The intake limits for the expanded ids (`None`: unchecked).
    pub limits: Option<Limits>,
}

impl MmContext {
    pub fn new(
        spec: MmSpec,
        tokenizer: Option<Arc<sglang_processor::DynamoTokenizer>>,
    ) -> Result<Self, String> {
        use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;

        let audio = match (spec.audio, &spec.pipeline) {
            (None, ProcessorSpec::Qwen3Asr(_)) => {
                return Err("an audio processor requires audio limits".into());
            }
            (None, _) => None,
            (Some(limits), ProcessorSpec::Qwen3Asr(profile)) => Some(AudioInput {
                limits,
                placeholder: [
                    profile.audio_start_id,
                    profile.audio_token_id,
                    profile.audio_end_id,
                ]
                .map(i64::from),
            }),
            (Some(_), _) => return Err("audio limits require an audio processor".into()),
        };
        let takes_video = spec.video.is_some() && tokenizer.is_some();
        let preprocess_hints = (spec.video.as_ref())
            .is_some_and(sglang_processor::VideoPolicy::reads_preprocess_kwargs);
        let refuses_video_objects =
            (spec.video.as_ref()).is_some_and(sglang_processor::VideoPolicy::refuses_video_objects);
        let dropped_hints =
            (spec.video.as_ref()).map_or(&[][..], sglang_processor::VideoPolicy::dropped_hints);
        let pipeline = sglang_processor::MmProcessor::from_spec(spec.pipeline, spec.video)
            .map_err(|e| e.to_string())?;
        Ok(Self {
            processor: Arc::new(BuiltinMmProcessor {
                pipeline,
                audio,
                text: tokenizer.map(ExpansionText),
                takes_video,
                preprocess_hints,
                refuses_video_objects,
                dropped_hints,
            }),
            feature_shm: spec.feature_shm,
            limits: None,
        })
    }

    pub fn with_processor(processor: Arc<dyn MmProcessor>, feature_shm: bool) -> Self {
        Self {
            processor,
            feature_shm,
            limits: None,
        }
    }

    pub fn with_limits(self, limits: Limits) -> Self {
        Self {
            limits: Some(limits),
            ..self
        }
    }
}

fn tensor_data(data: TensorData) -> BufferData {
    match data {
        TensorData::F32(v) => BufferData::F32(v),
        TensorData::I64(v) => BufferData::I64(v),
        TensorData::Bf16(v) => BufferData::U16(v),
    }
}

/// Lay each item's feature tensor out as `mm.feature.{i}`: in its own shm
/// segment when `shm` is set -- the unit Python's `ShmPointerMMData` maps --
/// else inline. An empty tensor stays inline even under `shm`: a zero-length
/// segment cannot be mapped on either side, and there is nothing to share.
/// Any shm failure (`/dev/shm` full) falls the whole request back to inline,
/// as Python's `_wrap_shm_or_inline` does: degrade to the slow path, never
/// fail the request. `segment_name` names each item's segment.
fn place_features(
    features: Vec<Tensor>,
    shm: bool,
    mut segment_name: impl FnMut(usize) -> String,
) -> Vec<Buffer> {
    let name = |i: usize| format!("mm.feature.{i}");
    let features: Vec<(Vec<usize>, BufferData)> = features
        .into_iter()
        .map(|t| (t.shape, tensor_data(t.data)))
        .collect();
    if shm {
        let parked: Result<Vec<Buffer>, String> = features
            .iter()
            .enumerate()
            .map(|(i, (shape, data))| match data.len() {
                0 => Buffer::inline_shaped(name(i), shape.clone(), BufferData::empty(data.dtype())),
                _ => Buffer::shm(name(i), segment_name(i), shape.clone(), data),
            })
            .collect();
        match parked {
            Ok(buffers) => return buffers,
            Err(error) => {
                tracing::warn!(%error, "mm: shm feature transport failed; falling back to inline");
            }
        }
    }
    features
        .into_iter()
        .enumerate()
        .map(|(i, (shape, data))| Buffer {
            name: name(i),
            shape,
            store: BufferStore::Inline(data),
        })
        .collect()
}

/// Each item's feature as `mm.feature.{i}` with its tensor's shape, in item
/// order: the processor's published buffer, else the tensor as
/// [`place_features`] lays out the unpublished ones (in shm under `shm`).
fn published_features(
    features: Vec<Tensor>,
    published: Vec<Option<Box<dyn ExternalBuffer>>>,
    shm: bool,
    segment_name: impl FnMut(usize) -> String,
) -> Vec<Buffer> {
    let mut unpublished = Vec::new();
    let slots: Vec<Option<Buffer>> = features
        .into_iter()
        .zip(published)
        .enumerate()
        .map(|(i, (feature, external))| match external {
            Some(external) => Some(Buffer {
                name: format!("mm.feature.{i}"),
                shape: feature.shape,
                store: BufferStore::External(external),
            }),
            None => {
                unpublished.push((i, feature));
                None
            }
        })
        .collect();
    let (indices, tensors): (Vec<usize>, Vec<Tensor>) = unpublished.into_iter().unzip();
    let mut placed = place_features(tensors, shm, segment_name)
        .into_iter()
        .zip(indices)
        .map(|(buffer, i)| Buffer {
            name: format!("mm.feature.{i}"),
            ..buffer
        });
    slots
        .into_iter()
        .filter_map(|slot| slot.or_else(|| placed.next()))
        .collect()
}

/// The ring's named buffers for one result: the per-item features (see
/// [`published_features`]), inline auxiliary tensors, the M-RoPE positions,
/// and the `mm.meta` sidecar --
/// always last, so a reader that finds it knows the rest is present.
fn make_buffers(
    entry: MmEncodedEntry,
    feature_shm: bool,
    processor: &dyn MmProcessor,
) -> Result<Vec<Buffer>, String> {
    let meta = MmMeta::of(&entry)?.encode()?;
    let MmEncodedEntry { items, mrope, .. } = entry;
    let published = processor.publish_features(&items)?;
    if published.len() != items.len() {
        return Err(format!(
            "the processor published {} entries for {} features",
            published.len(),
            items.len()
        ));
    }
    let mut features = Vec::with_capacity(items.len());
    let mut auxiliary = Vec::new();
    for (index, item) in items.into_iter().enumerate() {
        features.push(item.feature);
        for (ordinal, tensor) in item.auxiliary_tensors.into_values().enumerate() {
            auxiliary.push(Buffer::inline_shaped(
                format!("mm.aux.{index}.{ordinal}"),
                tensor.shape,
                tensor_data(tensor.data),
            )?);
        }
    }
    let mut buffers = published_features(features, published, feature_shm, |_| {
        crate::utils::shm::unique_name("mm")
    });
    buffers.extend(auxiliary);
    if let Some(mrope) = mrope {
        let len = mrope.positions.len() / 3;
        buffers.push(Buffer::inline_shaped(
            "mm.mrope",
            vec![3, len],
            mrope.positions,
        )?);
    }
    buffers.push(Buffer::inline("mm.meta", meta));
    Ok(buffers)
}

/// One request's result once [`MmProcessor::try_processed`] accepted it,
/// before its buffers exist.
struct Processed {
    input_ids: TokenIds,
    result: MmEncodedEntry,
}

impl Processed {
    /// The final expanded ids and the buffers to ride the ring; an
    /// unplaceable buffer is the server's fault, `Internal` (a 500).
    fn into_buffers(self, ctx: &MmContext) -> Result<(TokenIds, Vec<Buffer>), Error> {
        let buffers = make_buffers(self.result, ctx.feature_shm, ctx.processor.as_ref())
            .map_err(Error::Internal)?;
        Ok((self.input_ids, buffers))
    }

    fn feature_spans(&self) -> Vec<(u32, u32)> {
        (self.result.items.iter())
            .flat_map(|item| item.offsets.iter().copied())
            .collect()
    }
}

/// Run the processor for one request, up to its buffers
/// ([`Processed::into_buffers`]). `Err` rejects the request back to the
/// client: the processor's [`MediaError`] as `Encode`, which keeps its status
/// class, expanded ids over the context as `Validation` (a 400), and a
/// malformed processor result -- the server's fault -- as `Internal` (a 500).
fn process(
    ctx: &MmContext,
    request: MmRequestInfo<'_>,
    input_ids: TokenIds,
    mut mm: MmData,
) -> Result<Processed, Error> {
    let caller_hashes = std::mem::take(&mut mm.mm_hashes);
    let output = ctx
        .processor
        .process(input_ids, mm)
        .map_err(Error::Encode)?;
    finish_processed(ctx, request, output, &caller_hashes)
}

/// [`process`] for a request whose offload future resolved to `offloaded`.
fn process_offloaded(
    ctx: &MmContext,
    request: MmRequestInfo<'_>,
    input_ids: TokenIds,
    mut mm: MmData,
    offloaded: Box<dyn Any + Send>,
) -> Result<Processed, Error> {
    let caller_hashes = std::mem::take(&mut mm.mm_hashes);
    let output = ctx
        .processor
        .process_offloaded(input_ids, mm, offloaded)
        .map_err(Error::Encode)?;
    finish_processed(ctx, request, output, &caller_hashes)
}

/// A processor's output, checked, finalized and accepted as [`process`]
/// describes.
fn finish_processed(
    ctx: &MmContext,
    request: MmRequestInfo<'_>,
    mut output: MmProcessOutput,
    caller_hashes: &[String],
) -> Result<Processed, Error> {
    output
        .result
        .validate(output.input_ids.len())
        .map_err(Error::Internal)?;
    apply_caller_hashes(
        output.result.items.iter_mut().map(|item| &mut item.hash),
        caller_hashes,
    );
    ctx.processor
        .finalize(&mut output.result)
        .map_err(Error::Internal)?;
    output
        .result
        .validate(output.input_ids.len())
        .map_err(Error::Internal)?;
    output
        .result
        .resolve_identities()
        .map_err(Error::Internal)?;
    // Reject before `processed`, so it never sees a prompt intake rejects.
    if let Some(limits) = &ctx.limits
        && let Some(error) = input_length_error(output.input_ids.len(), limits, true)
    {
        return Err(Error::Validation(error));
    }
    ctx.processor
        .try_processed(request, &output)
        .map_err(Error::Encode)?;
    Ok(Processed {
        input_ids: output.input_ids,
        result: output.result,
    })
}

/// Run `step` of one request on a thread of pool `pool`. A panic in it fails
/// the request as an internal error and is counted in [`ThreadPanics`].
/// Health is not affected, and the thread goes on, so the requests queued
/// behind it are still answered.
fn guarded<T>(
    panics: &ThreadPanics,
    pool: &str,
    step: impl FnOnce() -> Result<T, Error>,
) -> Result<T, Error> {
    // The thread serves on after a panic here, so state shared across
    // requests must tolerate poisoning (a poisoned lock is taken with
    // `PoisonError::into_inner`), and a lazy init a request can reach must be
    // infallible.
    catch_unwind(AssertUnwindSafe(step)).unwrap_or_else(|payload| {
        panics.record_request_panic(pool, &*payload);
        Err(Error::Internal("media processing panicked".into()))
    })
}

/// Write a request's outcome back and advance its FSM: on success, the
/// expanded ids and the buffers laid out from `processed` (`EncodeDone` ->
/// PreSendValidating); else `Error` -> Failed, which intake rejects to the
/// client with the error's class. Runs on a thread of pool `pool`; a panic
/// laying out the buffers fails only this request (see [`guarded`]).
fn complete(
    ctx: &MmContext,
    panics: &ThreadPanics,
    pool: &str,
    req: &mut Request,
    processed: Result<Processed, Error>,
) {
    let spans = processed
        .as_ref()
        .map_or_else(|_| Vec::new(), Processed::feature_spans);
    let outcome =
        processed.and_then(|processed| guarded(panics, pool, || processed.into_buffers(ctx)));
    let event = match (outcome, req.kind.generate_mut()) {
        (Ok((input_ids, buffers)), Some(g)) => {
            tracing::debug!(rid = %req.rid, tokens = input_ids.len(), "mm: processed");
            g.input_ids = Some(input_ids);
            g.mm_buffers = buffers;
            g.mm_feature_spans = spans;
            Event::EncodeDone
        }
        // Only a generate request gets processed.
        (Ok(_), None) => Event::Error(Error::Internal(
            "non-generate request in the mm pool".into(),
        )),
        // Intake logs the failure when it fails the request.
        (Err(error), _) => Event::Error(error),
    };
    let _ = req.state.apply(event);
}

/// Boot-time wiring of the MM path, held privately by the `Runtime` for the
/// late pool spawn (`Runtime::start_mm_workers`, once Python has resolved
/// the spec).
pub struct MmWiring {
    /// Requests in `Encoding`, drained by the worker pool. Stays empty for
    /// non-multimodal models -- nothing routes to it.
    pub mm_rx: flume::Receiver<Request>,
    /// Back-channel for the workers' `Encoded` into the to-scheduler loop.
    pub tm_tx: flume::Sender<TmEvent>,
    /// Intake's limits, for the pool's [`MmContext::with_limits`].
    pub limits: Limits,
    /// The server's tokenizer, for the text the built-in pipeline's expansions insert.
    pub tokenizer: Option<Arc<sglang_processor::DynamoTokenizer>>,
    /// The API runtime, which runs a processor's offload futures.
    pub runtime: tokio::runtime::Handle,
    /// The stage channels' capacity, which also caps the offloads in flight.
    pub stage_channel_cap: usize,
}

/// The MM worker pool's name, its threads' prefix and its panics' label.
pub(crate) const MM_WORKER_POOL: &str = "mm-worker";

/// The feature publisher pool's name, its threads' prefix and its panics'
/// label.
pub(crate) const MM_PUBLISHER_POOL: &str = "mm-publisher";

/// The offloaded requests a worker takes back before it looks at a new one.
const RESUME_BURST: usize = 4;

/// One MM worker, spawned via `Runtime::start_mm_workers` (which owns the
/// pinning policy for this pool — see its docs).
pub struct MmWorker {
    mm_rx: flume::Receiver<Request>,
    tm_tx: flume::Sender<TmEvent>,
    ctx: Arc<MmContext>,
    panics: Arc<ThreadPanics>,
    /// The feature publishers' queue, when the processor has publishers
    /// ([`MmProcessor::feature_publishers`]).
    publish_tx: Option<flume::Sender<Publication>>,
    /// The pool's offloads, when the processor offloads
    /// ([`MmProcessor::offload_limit`]).
    offload: Option<OffloadLane>,
}

impl MmWorker {
    pub(crate) fn new(
        mm_rx: flume::Receiver<Request>,
        tm_tx: flume::Sender<TmEvent>,
        ctx: Arc<MmContext>,
        panics: Arc<ThreadPanics>,
    ) -> Self {
        Self {
            mm_rx,
            tm_tx,
            ctx,
            panics,
            publish_tx: None,
            offload: None,
        }
    }

    /// Hand each processed request to the [`MmPublisher`]s behind
    /// `publish_tx` instead of laying out its buffers here.
    pub(crate) fn publishing_to(self, publish_tx: flume::Sender<Publication>) -> Self {
        Self {
            publish_tx: Some(publish_tx),
            ..self
        }
    }

    /// Run the processor's offload futures on `lane`, shared by the pool.
    pub(crate) fn offloading(self, lane: OffloadLane) -> Self {
        Self {
            offload: Some(lane),
            ..self
        }
    }

    /// Process one request and hand it on (see [`Self::hand_on`]).
    fn serve(&self, mut req: Request) -> bool {
        // A request is never dropped here: a kind this pool cannot serve
        // goes back as `Failed`, so intake rejects it and releases its
        // tracking entry instead of leaving the client hung.
        let processed = if let Some(g) = req.kind.generate_mut() {
            // Move the processor's inputs out: the unexpanded ids (always
            // present by `Encoding`; the expanded ids replace them) and the
            // media, so the processor owns the bytes without a copy. `text`
            // stays for the scheduler header; nothing reads `mm` after this.
            let input_ids = g.input_ids.take().unwrap_or_default();
            let mm = g.mm.take().map(|m| *m).unwrap_or_default();
            let context = mm.ingress.context().cloned();
            let request = MmRequestInfo {
                rid: req.rid.client_facing(),
                runtime_rid: req.rid.as_str(),
                bootstrap_room: g.bootstrap_room,
                context: context.as_deref(),
            };
            guarded(&self.panics, MM_WORKER_POOL, || {
                process(&self.ctx, request, input_ids, mm)
            })
        } else {
            tracing::error!(rid = %req.rid, "mm pool received a non-generate request");
            Err(Error::Internal(
                "non-generate request in the mm pool".into(),
            ))
        };
        self.hand_on(req, processed)
    }

    /// Return `req` as `Encoded` (see [`complete`]), or with publishers hand
    /// a processed one to them, and they finish it. `false` once the
    /// receiving side is gone: shutdown.
    fn hand_on(&self, mut req: Request, processed: Result<Processed, Error>) -> bool {
        let processed = match (processed, &self.publish_tx) {
            (Ok(processed), Some(publish_tx)) => {
                return publish_tx.send(Publication { req, processed }).is_ok();
            }
            (processed, _) => processed,
        };
        complete(&self.ctx, &self.panics, MM_WORKER_POOL, &mut req, processed);
        self.tm_tx.send(TmEvent::Encoded(req)).is_ok()
    }

    /// [`Runnable::run`] for a processor that offloads: a request whose
    /// offload future runs leaves the worker, which serves the next one
    /// meanwhile, and comes back on the lane, a few at a time ahead of new
    /// requests so neither starves. Once the mm channel closes, the worker
    /// takes back the offloads still in flight and exits when none is left.
    fn run_offloading(&self, lane: OffloadLane) {
        let OffloadLane {
            runtime,
            permits,
            resume_tx,
            resume_rx,
        } = lane;
        loop {
            for _ in 0..RESUME_BURST {
                let Ok(resume) = resume_rx.try_recv() else {
                    break;
                };
                if !self.resume(resume) {
                    return;
                }
            }
            // Only take the message here: a selector serving it would still
            // hold the other channel's wake-up, which no idle worker then sees.
            let work = flume::Selector::new()
                .recv(&resume_rx, |resume| {
                    Work::Resume(resume.expect("the worker holds a resume sender"))
                })
                .recv(&self.mm_rx, |req| req.map_or(Work::InputClosed, Work::New))
                .wait();
            let served = match work {
                Work::Resume(resume) => self.resume(resume),
                Work::New(req) => self.start_offload(req, &runtime, &permits, &resume_tx),
                Work::InputClosed => break,
            };
            if !served {
                return;
            }
        }
        // The lane disconnects once every worker has dropped its sender and
        // every offload in flight has come back.
        drop(resume_tx);
        while let Ok(resume) = resume_rx.recv() {
            if !self.resume(resume) {
                return;
            }
        }
    }

    /// Start `req`'s offload future on `runtime`, process it here when the
    /// processor offloads none, or fail it when the processor refuses it,
    /// holding no permit (see [`MmProcessor::offload`]).
    fn start_offload(
        &self,
        mut req: Request,
        runtime: &tokio::runtime::Handle,
        permits: &Arc<Semaphore>,
        resume_tx: &flume::Sender<Box<Resume>>,
    ) -> bool {
        // An in-process multimodal processing has no request end to bound an
        // offload by: it is processed here, and any other kind fails there.
        let RequestKind::Generate(g) = &mut req.kind else {
            return self.serve(req);
        };
        let input_ids = g.input_ids.take().unwrap_or_default();
        let mm = g.mm.take().map(|m| *m).unwrap_or_default();
        if mm.cancellation.is_cancelled() {
            return self.hand_on(req, Err(Error::Disconnected));
        }
        let bootstrap_room = g.bootstrap_room;
        let context = mm.ingress.context().cloned();
        let request = MmRequestInfo {
            rid: req.rid.client_facing(),
            runtime_rid: req.rid.as_str(),
            bootstrap_room,
            context: context.as_deref(),
        };
        let offload = guarded(&self.panics, MM_WORKER_POOL, || {
            self.ctx
                .processor
                .offload(OffloadRequest {
                    request,
                    input_ids: &input_ids,
                    mm: &mm,
                    runtime,
                })
                .map_err(Error::Encode)
        });
        let future = match offload {
            Ok(Some(future)) => future,
            Ok(None) => {
                let processed = guarded(&self.panics, MM_WORKER_POOL, || {
                    process(&self.ctx, request, input_ids, mm)
                });
                return self.hand_on(req, processed);
            }
            Err(error) => return self.hand_on(req, Err(error)),
        };
        let Ok(permit) = permits.clone().try_acquire_owned() else {
            return self.hand_on(req, Err(Error::MmOffloadFull));
        };
        let (cancel_tx, cancel_rx) = tokio::sync::oneshot::channel::<()>();
        mm.cancellation.on_cancel(move || {
            let _ = cancel_tx.send(());
        });
        let in_flight = InFlightOffload {
            parts: Some(Box::new(Resume {
                req,
                input_ids,
                mm,
                bootstrap_room,
                outcome: OffloadOutcome::Dropped,
                permit,
            })),
            resume_tx: resume_tx.clone(),
        };
        runtime.spawn(async move {
            let outcome = tokio::select! {
                biased;
                _ = cancel_rx => OffloadOutcome::Dropped,
                resolved = AssertUnwindSafe(future).catch_unwind() => match resolved {
                    Ok(result) => OffloadOutcome::Resolved(result),
                    Err(payload) => OffloadOutcome::Panicked(payload),
                },
            };
            in_flight.resume(outcome);
        });
        true
    }

    /// Finish an offloaded request on its future's outcome and hand it on.
    /// A cancelled one goes back failed, for intake to drop.
    fn resume(&self, resume: Box<Resume>) -> bool {
        let Resume {
            req,
            input_ids,
            mm,
            bootstrap_room,
            outcome,
            permit: _permit,
        } = *resume;
        let cancelled = mm.cancellation.is_cancelled();
        let processed = match outcome {
            OffloadOutcome::Panicked(payload) => {
                self.panics.record_request_panic(MM_WORKER_POOL, &*payload);
                Err(match cancelled {
                    true => Error::Disconnected,
                    false => Error::Internal("media processing panicked".into()),
                })
            }
            _ if cancelled => Err(Error::Disconnected),
            OffloadOutcome::Dropped => Err(Error::Disconnected),
            OffloadOutcome::Resolved(Err(error)) => Err(Error::Encode(error)),
            OffloadOutcome::Resolved(Ok(offloaded)) => {
                let context = mm.ingress.context().cloned();
                let request = MmRequestInfo {
                    rid: req.rid.client_facing(),
                    runtime_rid: req.rid.as_str(),
                    bootstrap_room,
                    context: context.as_deref(),
                };
                guarded(&self.panics, MM_WORKER_POOL, || {
                    process_offloaded(&self.ctx, request, input_ids, mm, offloaded)
                })
            }
        };
        self.hand_on(req, processed)
    }
}

impl Runnable for MmWorker {
    /// Drain until the mm channel closes (to-scheduler drops its sender on
    /// shutdown). One request at a time, so the pool size bounds MM
    /// concurrency. Mirrors `TokenizerWorker`: carve the work out of the
    /// request, process, write the result back, advance the FSM
    /// (see [`complete`]), and return the request as `Encoded`. With
    /// publishers, a processed request goes to them instead, and they finish
    /// it. A panic fails only its request (see [`guarded`]).
    fn run(mut self) {
        if let Some(lane) = self.offload.take() {
            return self.run_offloading(lane);
        }
        while let Ok(req) = self.mm_rx.recv() {
            if !self.serve(req) {
                return; // shutdown
            }
        }
    }
}

/// The pool's offload futures in flight, bounded by `permits`, and the
/// channel their requests come back on (see [`MmWorker::run_offloading`]).
#[derive(Clone)]
pub(crate) struct OffloadLane {
    runtime: tokio::runtime::Handle,
    permits: Arc<Semaphore>,
    resume_tx: flume::Sender<Box<Resume>>,
    resume_rx: flume::Receiver<Box<Resume>>,
}

impl OffloadLane {
    pub(crate) fn new(runtime: tokio::runtime::Handle, limit: usize) -> Self {
        let (resume_tx, resume_rx) = flume::unbounded();
        Self {
            runtime,
            permits: Arc::new(Semaphore::new(limit)),
            resume_tx,
            resume_rx,
        }
    }
}

/// What a worker takes from its channels.
enum Work {
    Resume(Box<Resume>),
    New(Request),
    InputClosed,
}

/// An offloaded request back on the lane.
pub(crate) struct Resume {
    req: Request,
    input_ids: TokenIds,
    mm: MmData,
    bootstrap_room: Option<i64>,
    outcome: OffloadOutcome,
    /// Released once the worker has finished the request.
    permit: OwnedSemaphorePermit,
}

enum OffloadOutcome {
    Resolved(Result<Box<dyn Any + Send>, MediaError>),
    Panicked(Box<dyn Any + Send>),
    /// Cancelled, or dropped with its task before it resolved.
    Dropped,
}

/// An offloaded request while its future runs. However the task ends,
/// dropped unpolled with the runtime included, the request goes back on the
/// lane, so intake always answers it.
struct InFlightOffload {
    parts: Option<Box<Resume>>,
    resume_tx: flume::Sender<Box<Resume>>,
}

impl InFlightOffload {
    fn resume(mut self, outcome: OffloadOutcome) {
        self.send(outcome);
    }

    fn send(&mut self, outcome: OffloadOutcome) {
        if let Some(mut resume) = self.parts.take() {
            resume.outcome = outcome;
            // Unbounded, so it never blocks the runtime; it fails only once
            // every worker has exited.
            let _ = self.resume_tx.send(resume);
        }
    }
}

impl Drop for InFlightOffload {
    fn drop(&mut self) {
        self.send(OffloadOutcome::Dropped);
    }
}

/// A processed request on its way to a publisher.
pub(crate) struct Publication {
    req: Request,
    processed: Processed,
}

/// One feature publisher ([`MmProcessor::feature_publishers`]), spawned with
/// the workers by `Runtime::start_mm_workers_with_processor`: lays out each
/// processed request's buffers, publishing its features, and returns it as
/// `Encoded`.
pub(crate) struct MmPublisher {
    publish_rx: flume::Receiver<Publication>,
    tm_tx: flume::Sender<TmEvent>,
    ctx: Arc<MmContext>,
    panics: Arc<ThreadPanics>,
}

impl MmPublisher {
    pub(crate) fn new(
        publish_rx: flume::Receiver<Publication>,
        tm_tx: flume::Sender<TmEvent>,
        ctx: Arc<MmContext>,
        panics: Arc<ThreadPanics>,
    ) -> Self {
        Self {
            publish_rx,
            tm_tx,
            ctx,
            panics,
        }
    }
}

impl Runnable for MmPublisher {
    /// Drain until every worker, each holding a sender, is gone.
    fn run(self) {
        while let Ok(Publication { mut req, processed }) = self.publish_rx.recv() {
            complete(
                &self.ctx,
                &self.panics,
                MM_PUBLISHER_POOL,
                &mut req,
                Ok(processed),
            );
            if self.tm_tx.send(TmEvent::Encoded(req)).is_err() {
                return; // to-scheduler gone: shutdown
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use std::collections::BTreeMap;

    use sglang_processor::MmOutputItem;
    use sglang_processor::dynamo_multimodal::processor as dynamo;
    use sglang_processor::dynamo_multimodal::registry::ProcessorSpec;

    use super::*;
    use crate::message::buffers::find;
    use crate::message::config::HiddenStatesMode;
    use crate::utils::shm::{shm_path, unique_name};

    /// An external-style processor: one image item with a caller-shaped
    /// feature and spans, no M-RoPE.
    struct ExternalProcessor {
        shape: Vec<usize>,
        offsets: Vec<(u32, u32)>,
    }

    impl MmProcessor for ExternalProcessor {
        fn process(&self, input_ids: TokenIds, _mm: MmData) -> Result<MmProcessOutput, MediaError> {
            Ok(MmProcessOutput {
                input_ids,
                result: MmEncodedEntry {
                    items: vec![MmEncodedItem {
                        modality: MmModality::Image,
                        feature: Tensor {
                            shape: self.shape.clone(),
                            data: TensorData::F32(vec![1.0]),
                        },
                        hash: 7,
                        identity: None,
                        descriptor_identity: None,
                        offsets: self.offsets.clone(),
                        model_specific_data: BTreeMap::from([(
                            "clip_index".to_owned(),
                            MmMetaValue::Int(3),
                        )]),
                        auxiliary_tensors: BTreeMap::new(),
                    }],
                    token_ids: None,
                    mrope: None,
                },
                extension: None,
            })
        }
    }

    fn dynamo_tensor(shape: Vec<usize>, data: dynamo::TensorData) -> dynamo::Tensor {
        dynamo::Tensor { shape, data }
    }

    /// The pipeline's output maps onto the encoded result without any
    /// reconstruction: feature tensors keep their shape and dtype, spans and
    /// hashes ride per item, scalar integer aux becomes metadata while other aux
    /// tensors keep their shape, and M-RoPE carries over; 1-D positions leave `mrope` empty.
    #[test]
    fn pipeline_output_maps_directly() {
        let item = |shape: Vec<usize>, hash, offsets| MmOutputItem {
            modality: dynamo::Modality::Image,
            feature: dynamo_tensor(shape, dynamo::TensorData::F32(vec![0.5; 12])),
            aux: vec![
                (
                    "image_grid_thw".into(),
                    dynamo_tensor(vec![1, 3], dynamo::TensorData::I64(vec![1, 2, 3])),
                ),
                (
                    "clip_index".into(),
                    dynamo_tensor(vec![], dynamo::TensorData::I64(vec![7])),
                ),
            ],
            offsets,
            hash,
        };
        let output = MmOutput {
            input_ids: vec![1, 2, 2, 3],
            items: vec![
                item(vec![6, 2], 11, vec![(1, 2)]),
                item(vec![2, 6], 22, vec![(3, 3)]),
            ],
            positions: PositionOutput::MRope {
                positions: vec![0; 12],
                delta: -2,
            },
        };
        let encoded = encode_output(output).unwrap();
        assert_eq!(encoded.input_ids, [1, 2, 2, 3]);
        let items = &encoded.result.items;
        assert_eq!(items[0].feature.shape, [6, 2], "shape kept, not rebuilt");
        assert_eq!(items[1].feature.shape, [2, 6]);
        assert_eq!((items[0].hash, items[1].hash), (11, 22));
        assert_eq!(items[0].offsets, [(1, 2)]);
        assert_eq!(items[1].offsets, [(3, 3)]);
        let grid = &items[0].auxiliary_tensors["image_grid_thw"];
        assert_eq!(grid.shape, [1, 3]);
        assert!(matches!(&grid.data, TensorData::I64(v) if v == &[1, 2, 3]));
        assert_eq!(
            items[0].model_specific_data["clip_index"],
            MmMetaValue::Int(7)
        );
        let mrope = encoded.result.mrope.as_ref().unwrap();
        assert_eq!((mrope.positions.len(), mrope.delta), (12, -2));

        let plain = MmOutput {
            input_ids: vec![1],
            items: vec![],
            positions: PositionOutput::Rope1D,
        };
        assert!(encode_output(plain).unwrap().result.mrope.is_none());
    }

    /// A video item keeps its modality and one span per temporal patch.
    #[test]
    fn video_output_keeps_modality_and_spans() {
        let output = MmOutput {
            input_ids: vec![9; 8],
            items: vec![MmOutputItem {
                modality: dynamo::Modality::Video,
                feature: dynamo_tensor(vec![2, 1], dynamo::TensorData::F32(vec![0.0; 2])),
                aux: vec![(
                    "video_grid_thw".into(),
                    dynamo_tensor(vec![3], dynamo::TensorData::I64(vec![2, 1, 1])),
                )],
                offsets: vec![(2, 2), (5, 5)],
                hash: 3,
            }],
            positions: PositionOutput::Rope1D,
        };
        let item = &encode_output(output).unwrap().result.items[0];
        assert_eq!(item.modality, MmModality::Video);
        assert_eq!(item.offsets, [(2, 2), (5, 5)]);
    }

    /// The family's prompt rewrite splits the decoded prompt at `<video>`, so decode
    /// keeps special tokens, as `nano_nemotron_vl.py` does.
    #[test]
    fn decode_keeps_special_tokens() {
        let file = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/special_token_tokenizer.json"
        );
        let tokenizer = sglang_processor::dynamo_tokenizers::Tokenizer::from_file(file).unwrap();
        let text = ExpansionText(Arc::new(sglang_processor::DynamoTokenizer::new(
            tokenizer.clone(),
            tokenizer,
        )));
        assert_eq!(
            dynamo::TextEncoder::decode(&text, &[0, 3, 1]).unwrap(),
            "a<eot>b"
        );
    }

    /// A bfloat16 feature rides as its bits (numpy uint16), with no aux and no M-RoPE.
    #[test]
    fn bf16_feature_carries_over() {
        let bits = vec![0x3F80, 0xBF80, 0x0000, 0x7F80, 0x3F81, 0x0001];
        let output = MmOutput {
            input_ids: vec![9; 12],
            items: vec![MmOutputItem {
                modality: dynamo::Modality::Video,
                feature: dynamo_tensor(vec![3, 1, 1, 2], dynamo::TensorData::Bf16(bits.clone())),
                aux: vec![],
                offsets: vec![(2, 4), (8, 9)],
                hash: 4,
            }],
            positions: PositionOutput::Rope1D,
        };
        let mut encoded = encode_output(output).unwrap();
        assert!(encoded.result.mrope.is_none());
        let item = encoded.result.items.remove(0);
        assert_eq!(item.feature.shape, [3, 1, 1, 2]);
        let TensorData::Bf16(carried) = &item.feature.data else {
            panic!("bf16 stays bf16");
        };
        assert_eq!(carried, &bits);
        assert!(item.model_specific_data.is_empty());
        let buffers = place_features(vec![item.feature], false, |_| unreachable!());
        assert_eq!(buffers[0].shape, [3, 1, 1, 2]);
        let BufferStore::Inline(BufferData::U16(values)) = &buffers[0].store else {
            panic!("a bf16 feature is a u16 buffer");
        };
        assert_eq!(values, &bits);
    }

    /// Video is refused before any fetch when the pipeline cannot honor it: a
    /// `MediaRef` hint it does not read, or no video on this spec or server.
    #[test]
    fn builtin_check_media_refuses_unhonored_video() {
        let ctx = MmContext::new(qwen_spec(), None).unwrap();
        let video = |hints| MmData {
            video_data: vec![MmItem::Ref {
                url: "v".into(),
                hints,
            }],
            ..Default::default()
        };
        let unread = crate::message::multimodal::MediaHints {
            unread: vec!["max_pixels"],
            ..Default::default()
        };
        let error = ctx.processor.check_media(&video(unread)).unwrap_err();
        assert!(error.contains("`max_pixels`"), "{error}");
        let per_frame_cap = crate::message::multimodal::MediaHints {
            max_tokens_per_frame: Some(64),
            ..Default::default()
        };
        let error = ctx
            .processor
            .check_media(&video(per_frame_cap))
            .unwrap_err();
        assert!(error.contains("`max_tokens_per_frame`"), "{error}");
        let error = ctx
            .processor
            .check_media(&video(Default::default()))
            .unwrap_err();
        assert!(error.contains("takes no video"), "{error}");
        let images = MmData {
            image_data: vec![MmItem::Source("i".into())],
            ..Default::default()
        };
        assert!(ctx.processor.check_media(&images).is_ok());
    }

    /// Python's chat path hands a video's hints to every processor as `preprocess_kwargs`
    /// and only GLM's reads them; GLM refuses a token budget below 1 and ignores the others.
    #[test]
    fn chat_video_hints_reach_only_glm() {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::Resampler;
        let fixture: serde_json::Value = serde_json::from_str(include_str!(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/mm_parity/qwen3.5-0.8b.video.json"
        )))
        .unwrap();
        let qwen_video = &fixture["cases"][0]["spec"];
        let qwen_spec = MmSpec {
            feature_shm: false,
            pipeline: serde_json::from_value(qwen_video.clone()).unwrap(),
            video: Some(sglang_processor::VideoPolicy::Qwen(
                serde_json::from_value(qwen_video["video_sampling"].clone()).unwrap(),
            )),
            audio: None,
        };
        let tokenizer = sglang_processor::dynamo_tokenizers::Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/special_token_tokenizer.json"
        ))
        .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::new(
            tokenizer.clone(),
            tokenizer,
        ));
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/mm_parity/glm-5.3-flash"
        );
        let (pipeline, video) = sglang_processor::spec_from_model_dir(
            sglang_processor::MmDirFamily::Glm5Next,
            std::path::Path::new(dir),
            Resampler::AtenU8,
        )
        .unwrap();
        let spec = MmSpec {
            feature_shm: false,
            pipeline,
            video,
            audio: None,
        };
        let glm = MmContext::new(spec, Some(tokenizer.clone())).unwrap();
        let qwen = MmContext::new(qwen_spec, Some(tokenizer)).unwrap();
        let video = |hints| MmData {
            video_data: vec![MmItem::Ref {
                url: "v".into(),
                hints,
            }],
            ..Default::default()
        };
        let chat = video(MediaHints {
            unread: vec!["max_pixels"],
            preprocess: true,
            ..Default::default()
        });
        assert_eq!(
            glm.processor.check_media(&chat),
            Err("video input does not take the `max_pixels` hint".into())
        );
        assert_eq!(qwen.processor.check_media(&chat), Ok(()));
        for preprocess in [true, false] {
            let budgets = video(MediaHints {
                max_tokens_per_frame: Some(64),
                max_image_tokens: Some(64),
                preprocess,
                ..Default::default()
            });
            assert_eq!(glm.processor.check_media(&budgets), Ok(()));
        }
        let zero_per_frame = video(MediaHints {
            max_tokens_per_frame: Some(0),
            ..Default::default()
        });
        assert_eq!(
            glm.processor.check_media(&zero_per_frame),
            Err("GLM video max_tokens_per_frame must be a positive finite number".into())
        );
        let zero_total = video(MediaHints {
            max_image_tokens: Some(0),
            ..Default::default()
        });
        assert_eq!(
            glm.processor.check_media(&zero_total),
            Err("GLM video max_image_tokens must be a positive finite number".into())
        );
    }

    /// A Qwen image spec whose placeholder is 1.
    fn qwen_spec() -> MmSpec {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::{QwenVlSpec, Resampler};
        MmSpec {
            feature_shm: false,
            pipeline: ProcessorSpec::QwenVl(QwenVlSpec {
                image_token_id: 1,
                patch_size: 2,
                merge_size: 2,
                temporal_patch_size: 2,
                min_pixels: 4,
                max_pixels: 1 << 20,
                image_mean: [0.5; 3],
                image_std: [0.5; 3],
                resample: Resampler::AtenU8,
                vision_start_token_id: None,
                vision_end_token_id: None,
                video: None,
                exif_transpose: false,
            }),
            video: None,
            audio: None,
        }
    }

    /// The Muse Spark Omni fixture checkpoint with a timestamp tokenizer.
    fn muse_spark() -> MmContext {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::Resampler;
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/mm_parity/muse-spark-open-816b-a42b-quark-mxfp4"
        );
        let (pipeline, video) = sglang_processor::spec_from_model_dir(
            sglang_processor::MmDirFamily::MuseSpark,
            std::path::Path::new(dir),
            Resampler::Pil,
        )
        .unwrap();
        let spec = MmSpec {
            feature_shm: false,
            pipeline,
            video,
            audio: None,
        };
        let words = sglang_processor::dynamo_tokenizers::Tokenizer::from_file(concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/testdata/special_token_tokenizer.json"
        ))
        .unwrap();
        let tokenizer = Arc::new(sglang_processor::DynamoTokenizer::new(words.clone(), words));
        MmContext::new(spec, Some(tokenizer)).unwrap()
    }

    /// Python's `load_video` refuses a `/generate` video object, hinted or not, while a
    /// chat video reaches it as `VideoData` and Muse ignores its hints.
    #[test]
    fn muse_spark_refuses_native_video_objects() {
        let muse = muse_spark();
        let video = |hints| MmData {
            video_data: vec![MmItem::Ref {
                url: "v".into(),
                hints,
            }],
            ..Default::default()
        };
        for fps in [None, Some(1.0)] {
            let native = MediaHints {
                fps,
                ..Default::default()
            };
            assert_eq!(
                muse.processor.check_media(&video(native)),
                Err("unsupported video input type: a video object".into())
            );
        }
        let chat = MediaHints {
            fps: Some(1.0),
            preprocess: true,
            ..Default::default()
        };
        assert_eq!(muse.processor.check_media(&video(chat)), Ok(()));
        let source = MmData {
            video_data: vec![MmItem::Source("v".into())],
            ..Default::default()
        };
        assert_eq!(muse.processor.check_media(&source), Ok(()));
    }

    /// A Muse Spark Omni checkpoint takes audio beside images, one `<|audio|>` run
    /// per WAV, and refuses an audio object as `load_audio` does; a spec without audio
    /// refuses audio.
    #[test]
    fn muse_spark_omni_takes_audio_beside_images() {
        let muse = muse_spark();
        let with_image = |audio| MmData {
            image_data: vec![MmItem::Source("i".into())],
            audio_data: vec![audio],
            ..Default::default()
        };
        assert_eq!(
            muse.processor
                .check_media(&with_image(MmItem::Source("a".into()))),
            Ok(())
        );
        let hinted = MediaHints {
            fps: Some(1.0),
            ..Default::default()
        };
        for hints in [MediaHints::default(), hinted] {
            let object = MmItem::Ref {
                url: "a".into(),
                hints,
            };
            assert_eq!(
                muse.processor.check_media(&with_image(object)),
                Err("unsupported audio input type: an audio object".into())
            );
        }
        let qwen = MmContext::new(qwen_spec(), None).unwrap();
        assert_eq!(
            qwen.processor
                .check_media(&with_image(MmItem::Source("a".into()))),
            Err("unsupported modality: audio input".into())
        );
        let audio = MmData {
            audio_data: vec![MmItem::Source("/mono_24k_4801.wav".into())],
            prefetched: vec![bytes::Bytes::from_static(include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../sglang-processor/tests/fixtures/mm_parity/audios/mono_24k_4801.wav"
            )))],
            ..Default::default()
        };
        let output = muse.processor.process(vec![9, 200038, 13], audio).unwrap();
        assert_eq!(
            output.input_ids,
            [9, 201463, 200038, 200038, 200038, 201464, 13]
        );
        let item = &output.result.items[0];
        assert_eq!(item.modality, MmModality::Audio);
        assert_eq!(item.offsets, [(2, 4)]);
    }

    /// An image-only spec whose expansion encodes text (Kimi-K3 prints each image's
    /// size) gets the server's tokenizer, and still refuses video.
    #[test]
    fn image_only_spec_encodes_text_with_the_server_tokenizer() {
        use sglang_processor::dynamo_multimodal::models::qwen_vl::Resampler;
        let dir = concat!(
            env!("CARGO_MANIFEST_DIR"),
            "/../sglang-processor/tests/fixtures/mm_parity/kimi-k3"
        );
        let (pipeline, video) = sglang_processor::spec_from_model_dir(
            sglang_processor::MmDirFamily::KimiK3,
            std::path::Path::new(dir),
            Resampler::Pil,
        )
        .unwrap();
        // One id per control token; every word is [UNK] (4).
        let vocab = r#"{
            "version": "1.0",
            "added_tokens": [
                {"id": 4, "content": "[UNK]", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 5, "content": "<|media_begin|>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 6, "content": "<|media_content|>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false},
                {"id": 7, "content": "<|media_end|>", "special": true, "single_word": false, "lstrip": false, "rstrip": false, "normalized": false}
            ],
            "pre_tokenizer": {"type": "Whitespace"},
            "model": {"type": "WordLevel", "vocab": {"[UNK]": 4, "<|media_begin|>": 5, "<|media_content|>": 6, "<|media_end|>": 7}, "unk_token": "[UNK]"}
        }"#;
        let path =
            std::env::temp_dir().join(format!("sglang-k3-tokenizer-{}.json", std::process::id()));
        std::fs::write(&path, vocab).unwrap();
        let tokenizer =
            sglang_processor::dynamo_tokenizers::Tokenizer::from_file(path.to_str().unwrap())
                .unwrap();
        std::fs::remove_file(&path).unwrap();
        let tokenizer = sglang_processor::DynamoTokenizer::new(tokenizer.clone(), tokenizer);
        let spec = MmSpec {
            feature_shm: false,
            pipeline,
            video,
            audio: None,
        };
        let kimi = MmContext::new(spec, Some(Arc::new(tokenizer))).unwrap();
        let image = MmData {
            image_data: vec![MmItem::Source("/tiny_10x10.png".into())],
            prefetched: vec![bytes::Bytes::from_static(include_bytes!(concat!(
                env!("CARGO_MANIFEST_DIR"),
                "/../sglang-processor/tests/fixtures/mm_parity/images/tiny_10x10.png"
            )))],
            ..Default::default()
        };
        let output = kimi.processor.process(vec![9, 163605, 13], image).unwrap();
        // `<|media_begin|>image 10x10<|media_content|>`, one feature token, `<|media_end|>`.
        assert_eq!(output.input_ids, [9, 5, 4, 4, 6, 163605, 7, 13]);
        let video = MmData {
            video_data: vec![MmItem::Source("v".into())],
            ..Default::default()
        };
        assert_eq!(
            kimi.processor.check_media(&video),
            Err("unsupported modality: this server takes no video input".into())
        );
    }

    /// Two Qwen-shaped items with grid tensors, spans and M-RoPE.
    fn qwen_entry() -> MmEncodedEntry {
        let item = |rows: usize, feature: Vec<f32>, grid: [i64; 3], hash, span| MmEncodedItem {
            modality: MmModality::Image,
            feature: Tensor {
                shape: vec![rows, 2],
                data: TensorData::F32(feature),
            },
            hash,
            identity: None,
            descriptor_identity: None,
            offsets: vec![span],
            model_specific_data: BTreeMap::new(),
            auxiliary_tensors: BTreeMap::from([(
                "image_grid_thw".to_owned(),
                Tensor {
                    shape: vec![1, 3],
                    data: TensorData::I64(grid.to_vec()),
                },
            )]),
        };
        MmEncodedEntry {
            items: vec![
                item(2, vec![1.0, 2.0, 3.0, 4.0], [1, 2, 1], 11, (1, 2)),
                item(1, vec![5.0, 6.0], [1, 1, 1], 22, (3, 3)),
            ],
            token_ids: None,
            mrope: Some(MRope {
                positions: vec![0, 1, 2, 0, 1, 2, 0, 1, 2],
                delta: -1,
            }),
        }
    }

    fn decoded_meta(buffers: &[Buffer]) -> rmpv::Value {
        let BufferStore::Inline(BufferData::U8(bytes)) = &find(buffers, "mm.meta").unwrap().store
        else {
            panic!("mm.meta must be an inline byte buffer")
        };
        rmpv::decode::read_value(&mut bytes.as_slice()).unwrap()
    }

    /// A feature a [`Publishing`] processor took, counting its drops.
    #[derive(Debug)]
    struct Published(Arc<std::sync::atomic::AtomicUsize>);

    impl Drop for Published {
        fn drop(&mut self) {
            self.0.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        }
    }

    impl ExternalBuffer for Published {
        fn into_py(
            self: Box<Self>,
            _py: pyo3::Python<'_>,
        ) -> pyo3::PyResult<pyo3::Py<pyo3::PyAny>> {
            unreachable!("these tests never cross to Python")
        }
    }

    /// Publishes the features `take` selects, by item index; `entries`
    /// overrides how many entries it returns.
    struct Publishing {
        take: fn(usize) -> bool,
        entries: Option<usize>,
        dropped: Arc<std::sync::atomic::AtomicUsize>,
    }

    impl Publishing {
        fn new(take: fn(usize) -> bool, dropped: &Arc<std::sync::atomic::AtomicUsize>) -> Self {
            Self {
                take,
                entries: None,
                dropped: dropped.clone(),
            }
        }
    }

    impl MmProcessor for Publishing {
        fn process(&self, _ids: TokenIds, _mm: MmData) -> Result<MmProcessOutput, MediaError> {
            unreachable!("make_buffers only publishes")
        }

        fn publish_features(
            &self,
            items: &[MmEncodedItem],
        ) -> Result<Vec<Option<Box<dyn ExternalBuffer>>>, String> {
            Ok((0..self.entries.unwrap_or(items.len()))
                .map(|i| {
                    (self.take)(i).then(|| {
                        Box::new(Published(self.dropped.clone())) as Box<dyn ExternalBuffer>
                    })
                })
                .collect())
        }
    }

    /// Published features ride as `mm.feature.{i}` external buffers with
    /// their tensors' shapes; the M-RoPE positions and the sidecar stay inline
    /// and last, exactly as without publication.
    #[test]
    fn published_features_ride_as_external_buffers() {
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let publisher = Publishing::new(|_| true, &dropped);
        let buffers = make_buffers(qwen_entry(), false, &publisher).unwrap();
        let names: Vec<&str> = buffers.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "mm.feature.0",
                "mm.feature.1",
                "mm.aux.0.0",
                "mm.aux.1.0",
                "mm.mrope",
                "mm.meta"
            ]
        );
        let shapes: Vec<&[usize]> = buffers[..2].iter().map(|b| b.shape.as_slice()).collect();
        assert_eq!(shapes, [&[2, 2][..], &[1, 2][..]]);
        assert!(
            buffers[..2]
                .iter()
                .all(|b| matches!(b.store, BufferStore::External(_)))
        );
        let inline =
            make_buffers(qwen_entry(), false, &Publishing::new(|_| false, &dropped)).unwrap();
        assert_eq!(decoded_meta(&buffers), decoded_meta(&inline));
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 0);
        drop(buffers);
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 2);
    }

    /// A feature the processor leaves is laid out beside the published ones
    /// as if nothing were published: in its own shm segment under
    /// `feature_shm`, else inline, under its own name and shape in item
    /// order. A wrong entry count fails the request and drops (frees) what
    /// was published.
    #[test]
    fn unpublished_features_take_the_worker_layout_and_a_miscount_fails() {
        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let second_only = Publishing::new(|i| i == 1, &dropped);
        let buffers = make_buffers(qwen_entry(), true, &second_only).unwrap();
        let names: Vec<&str> = buffers.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "mm.feature.0",
                "mm.feature.1",
                "mm.aux.0.0",
                "mm.aux.1.0",
                "mm.mrope",
                "mm.meta"
            ]
        );
        let BufferStore::Shm { segment, .. } = &buffers[0].store else {
            panic!("under feature_shm the unpublished feature parks in shm");
        };
        let segment = segment.name().to_owned();
        assert_eq!(buffers[0].shape, [2, 2]);
        assert_eq!(
            std::fs::read(shm_path(&segment)).unwrap(),
            bytemuck::cast_slice::<f32, u8>(&[1.0, 2.0, 3.0, 4.0])
        );
        assert!(matches!(buffers[1].store, BufferStore::External(_)));
        drop(buffers);
        assert!(!shm_path(&segment).exists(), "drop unlinks");
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 1);

        let buffers = make_buffers(qwen_entry(), false, &second_only).unwrap();
        assert!(matches!(
            &find(&buffers, "mm.feature.0").unwrap().store,
            BufferStore::Inline(BufferData::F32(v)) if v == &[1.0, 2.0, 3.0, 4.0]
        ));
        drop(buffers);

        let short = Publishing {
            entries: Some(1),
            ..Publishing::new(|_| true, &dropped)
        };
        let error = make_buffers(qwen_entry(), false, &short).unwrap_err();
        assert!(
            error.contains("published 1 entries for 2 features"),
            "{error}"
        );
        assert_eq!(dropped.load(std::sync::atomic::Ordering::Relaxed), 3);
    }

    /// Inline: one shaped `mm.feature.{i}` per item owning its own tensor, the
    /// M-RoPE positions as `[3, len]`, and the sidecar last, decoding to named
    /// maps with the item metadata in order.
    #[test]
    fn buffers_are_shaped_features_mrope_and_meta_sidecar() {
        let buffers = make_buffers(
            qwen_entry(),
            false,
            &Publishing::new(|_| false, &Arc::default()),
        )
        .unwrap();
        let names: Vec<&str> = buffers.iter().map(|b| b.name.as_str()).collect();
        assert_eq!(
            names,
            [
                "mm.feature.0",
                "mm.feature.1",
                "mm.aux.0.0",
                "mm.aux.1.0",
                "mm.mrope",
                "mm.meta"
            ]
        );
        let feature1 = find(&buffers, "mm.feature.1").unwrap();
        assert_eq!(feature1.shape, [1, 2]);
        assert!(
            matches!(&feature1.store, BufferStore::Inline(BufferData::F32(v)) if v == &[5.0, 6.0])
        );
        assert_eq!(find(&buffers, "mm.mrope").unwrap().shape, [3, 3]);

        let meta = decoded_meta(&buffers);
        let get = |m: &rmpv::Value, key: &str| {
            m.as_map()
                .unwrap()
                .iter()
                .find(|(k, _)| k.as_str() == Some(key))
                .map(|(_, v)| v.clone())
                .unwrap()
        };
        let items = get(&meta, "items");
        let items = items.as_array().unwrap();
        assert_eq!(items.len(), 2);
        assert_eq!(get(&items[1], "hash").as_u64(), Some(22));
        assert_eq!(get(&items[1], "modality").as_str(), Some("image"));
        assert_eq!(
            get(&items[1], "offsets"),
            rmpv::Value::Array(vec![rmpv::Value::Array(vec![3.into(), 3.into()])])
        );
        assert_eq!(
            get(&items[0], "auxiliary_tensor_names"),
            rmpv::Value::Array(vec!["image_grid_thw".into()])
        );
        let grid = find(&buffers, "mm.aux.0.0").unwrap();
        assert_eq!(grid.shape, [1, 3]);
        assert!(matches!(&grid.store, BufferStore::Inline(BufferData::I64(v)) if v == &[1, 2, 1]));
        assert_eq!(get(&meta, "mrope_delta").as_i64(), Some(-1));
        assert!(get(&meta, "token_ids").is_nil());
    }

    #[test]
    fn audio_mask_reaches_the_scheduler_with_shape_dtype_and_identity() {
        let mut entry = qwen_entry();
        entry.items.truncate(1);
        let item = &mut entry.items[0];
        item.modality = MmModality::Audio;
        item.auxiliary_tensors.clear();
        let without_mask = item.hash_identity().unwrap();
        item.auxiliary_tensors.insert(
            "feature_attention_mask".into(),
            Tensor {
                shape: vec![1, 2],
                data: TensorData::I64(vec![1, 0]),
            },
        );
        assert_ne!(item.hash_identity().unwrap(), without_mask);
        let mask = item
            .auxiliary_tensors
            .get_mut("feature_attention_mask")
            .unwrap();
        mask.shape = vec![1, 3];
        assert!(entry.validate(3).is_err());
        entry.items[0]
            .auxiliary_tensors
            .get_mut("feature_attention_mask")
            .unwrap()
            .shape = vec![1, 2];
        entry.validate(3).unwrap();
        entry.resolve_identities().unwrap();

        let dropped = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let publisher = Publishing::new(|index| index == 0, &dropped);
        let buffers = make_buffers(entry, false, &publisher).unwrap();
        assert!(matches!(
            find(&buffers, "mm.feature.0").unwrap().store,
            BufferStore::External(_)
        ));
        let mask = find(&buffers, "mm.aux.0.0").unwrap();
        assert_eq!(mask.shape, [1, 2]);
        assert!(matches!(&mask.store, BufferStore::Inline(BufferData::I64(v)) if v == &[1, 0]));
        let meta = decoded_meta(&buffers);
        let item = &meta["items"][0];
        assert_eq!(item["modality"].as_str(), Some("audio"));
        assert_eq!(
            item["auxiliary_tensor_names"][0].as_str(),
            Some("feature_attention_mask")
        );
    }

    /// Shm: each item's tensor lands in its own segment holding exactly its
    /// bytes, shaped as the tensor; the segment lives as long as the buffer.
    #[test]
    fn shm_places_each_item_in_its_own_segment() {
        let names: Vec<String> = (0..2).map(|_| unique_name("test")).collect();
        let namer = names.clone();
        let features: Vec<Tensor> = qwen_entry().items.into_iter().map(|i| i.feature).collect();
        let expected: Vec<Vec<f32>> = features
            .iter()
            .map(|t| match &t.data {
                TensorData::F32(v) => v.clone(),
                _ => unreachable!(),
            })
            .collect();
        let buffers = place_features(features, true, move |i| namer[i].clone());
        for (i, name) in names.iter().enumerate() {
            assert!(matches!(buffers[i].store, BufferStore::Shm { .. }));
            assert_eq!(buffers[i].shape, [[2, 2], [1, 2]][i]);
            let bytes = std::fs::read(shm_path(name)).unwrap();
            assert_eq!(bytes, bytemuck::cast_slice::<f32, u8>(&expected[i]));
        }
        drop(buffers);
        assert!(names.iter().all(|n| !shm_path(n).exists()), "drop unlinks");
    }

    /// An empty tensor has no segment to make: it stays inline while its
    /// siblings still go to shm, with no request-wide fallback.
    #[test]
    fn shm_keeps_empty_items_inline() {
        let names: Vec<String> = (0..2).map(|_| unique_name("test")).collect();
        let namer = names.clone();
        let features = vec![
            Tensor {
                shape: vec![0, 2],
                data: TensorData::F32(vec![]),
            },
            Tensor {
                shape: vec![1, 2],
                data: TensorData::F32(vec![5.0, 6.0]),
            },
        ];
        let buffers = place_features(features, true, move |i| namer[i].clone());
        assert!(
            matches!(&buffers[0].store, BufferStore::Inline(BufferData::F32(v)) if v.is_empty())
        );
        assert_eq!(buffers[0].shape, [0, 2]);
        assert!(
            !shm_path(&names[0]).exists(),
            "no segment for the empty item"
        );
        assert!(matches!(buffers[1].store, BufferStore::Shm { .. }));
        assert!(
            shm_path(&names[1]).exists(),
            "the sibling still goes to shm"
        );
    }

    /// A full `/dev/shm` (page reservation refused with `ENOSPC`) reaches the
    /// same inline fallback as any other segment failure: the request keeps
    /// every feature value, and the segments made before the failure are gone.
    #[test]
    fn shm_exhaustion_falls_back_to_inline_with_values_intact() {
        use crate::utils::shm::{ShmSegment, shm_path};
        use std::os::fd::BorrowedFd;

        // Item 0's segment is created for real; item 1's reservation fails as
        // an exhausted tmpfs would. `place_features` sees one Err and must
        // fall the whole request back, dropping item 0's segment with it.
        fn no_space(_: BorrowedFd<'_>, _: u64) -> rustix::io::Result<()> {
            Err(rustix::io::Errno::NOSPC)
        }
        let names: Vec<String> = (0..2).map(|_| unique_name("test")).collect();
        let first = names[0].clone();
        let expected: Vec<Vec<f32>> = qwen_entry()
            .items
            .iter()
            .map(|i| match &i.feature.data {
                TensorData::F32(v) => v.clone(),
                _ => unreachable!(),
            })
            .collect();
        let bytes0 = bytemuck::cast_slice::<f32, u8>(&expected[0]).to_vec();
        let parked: Result<Vec<Buffer>, String> = (0..2)
            .map(|i| {
                let segment = if i == 0 {
                    ShmSegment::create(first.clone(), &bytes0)
                } else {
                    ShmSegment::create_with(names[1].clone(), &[1], no_space)
                }?;
                Ok(Buffer {
                    name: format!("mm.feature.{i}"),
                    shape: vec![1],
                    store: BufferStore::Shm {
                        segment,
                        dtype: crate::message::buffers::DType::F32,
                    },
                })
            })
            .collect();
        let err = parked.unwrap_err();
        assert!(err.contains("fallocate("), "{err}");
        assert!(err.contains("No space left"), "{err}");
        assert!(!shm_path(&first).exists(), "item 0's segment released");

        // And through `place_features` itself, with a namer whose second
        // segment cannot be reserved: values survive, inline.
        let features: Vec<Tensor> = qwen_entry().items.into_iter().map(|i| i.feature).collect();
        let buffers = place_features(features, true, |_| "bad\0name".into());
        for (i, buffer) in buffers.iter().enumerate() {
            let BufferStore::Inline(BufferData::F32(v)) = &buffer.store else {
                panic!("expected inline f32, got {:?}", buffer.store);
            };
            assert_eq!(v, &expected[i]);
        }
    }

    /// A segment that cannot be created degrades the whole request to inline
    /// rather than rejecting it (Python's `_wrap_shm_or_inline` parity).
    #[test]
    fn shm_failure_falls_back_to_inline() {
        let features = qwen_entry().items.into_iter().map(|i| i.feature).collect();
        let buffers = place_features(features, true, |_| "bad\0name".into());
        assert_eq!(buffers.len(), 2);
        assert!(
            buffers
                .iter()
                .all(|b| matches!(b.store, BufferStore::Inline(_)))
        );
    }

    const NO_REQUEST: MmRequestInfo<'static> = MmRequestInfo {
        rid: "r",
        runtime_rid: "r",
        bootstrap_room: None,
        context: None,
    };

    #[test]
    fn native_audio_expansion_and_positions_reach_worker_buffers() {
        use base64::Engine;
        let ctx = MmContext::new(MmSpec::qwen3_asr(2, 1, 3, 1 << 20, 480_000), None).unwrap();
        let samples = 16_001u32;
        let bytes = 2 * samples;
        let mut wav = b"RIFF".to_vec();
        wav.extend((36 + bytes).to_le_bytes());
        wav.extend(b"WAVEfmt ");
        wav.extend(16u32.to_le_bytes());
        wav.extend(1u16.to_le_bytes()); // PCM
        wav.extend(1u16.to_le_bytes()); // mono
        wav.extend(16_000u32.to_le_bytes());
        wav.extend(32_000u32.to_le_bytes());
        wav.extend(2u16.to_le_bytes()); // block alignment
        wav.extend(16u16.to_le_bytes());
        wav.extend(b"data");
        wav.extend(bytes.to_le_bytes());
        wav.resize(wav.len() + bytes as usize, 0);
        let wav = MmItem::Source(format!(
            "data:audio/wav;base64,{}",
            base64::engine::general_purpose::STANDARD.encode(wav),
        ));
        assert!(
            ctx.processor
                .check_media(&MmData {
                    audio_data: vec![wav.clone(), wav.clone()],
                    ..Default::default()
                })
                .is_err()
        );
        let (input_ids, buffers) = process_to_buffers(
            &ctx,
            vec![7, 1, 2, 3, 9],
            MmData {
                audio_data: vec![wav],
                ..Default::default()
            },
        )
        .unwrap();
        let expanded = [&[7, 1][..], &[2; 14], &[3, 9]].concat();
        assert_eq!(input_ids.as_slice(), expanded);
        assert_eq!(
            find(&buffers, "mm.mrope").unwrap().shape,
            [3, expanded.len()]
        );
        assert_eq!(
            find(&buffers, "mm.feature.0").unwrap().shape,
            [1, 128, 3000]
        );
        assert_eq!(find(&buffers, "mm.aux.0.0").unwrap().shape, [1, 3000]);
        let meta = decoded_meta(&buffers);
        assert_eq!(meta["items"][0]["modality"].as_str(), Some("audio"));
        assert!(meta["token_ids"].is_nil());
        assert_eq!(meta["mrope_delta"].as_i64(), Some(0));
    }

    #[test]
    fn native_audio_requires_decode_limits_at_startup() {
        let mut spec = MmSpec::qwen3_asr(2, 1, 3, 64, 480_000);
        spec.audio = None;
        assert_eq!(
            MmContext::new(spec, None).err().as_deref(),
            Some("an audio processor requires audio limits")
        );
    }

    #[test]
    fn native_audio_rejects_invalid_requests_before_decoding() {
        let ctx = MmContext::new(MmSpec::qwen3_asr(2, 1, 3, 64, 480_000), None).unwrap();
        let source = MmItem::Source("invalid base64!".into());
        for ids in [
            vec![],
            vec![1, 3],
            vec![1, 2, 2, 3],
            vec![1, 2, 3, 2],
            vec![1, 2, 3, 1, 2, 3],
        ] {
            let work = MmData {
                audio_data: vec![source.clone()],
                ..Default::default()
            };
            assert!(
                matches!(ctx.processor.process(ids, work), Err(MediaError::Client(error)) if error.contains("placeholder"))
            );
        }
        let hinted = MmItem::Ref {
            url: "sample.wav".into(),
            hints: MediaHints {
                fps: Some(1.0),
                ..Default::default()
            },
        };
        for work in [
            MmData {
                audio_data: vec![hinted],
                ..Default::default()
            },
            MmData {
                audio_data: vec![source.clone()],
                image_data: vec![source.clone()],
                ..Default::default()
            },
            MmData {
                audio_data: vec![source.clone()],
                video_data: vec![source],
                ..Default::default()
            },
        ] {
            assert!(ctx.processor.check_media(&work).is_err());
        }
    }

    #[test]
    fn builtin_audio_budget_rejects_inline_bytes_before_decode() {
        use base64::Engine as _;

        let ctx = MmContext::new(MmSpec::qwen3_asr(2, 1, 3, 64, 480_000), None).unwrap();
        assert_eq!(ctx.processor.media_byte_limit(), Some(64));
        let encoded = base64::engine::general_purpose::STANDARD.encode([0u8; 65]);
        let result = process_to_buffers(
            &ctx,
            vec![7, 1, 2, 3, 9],
            MmData {
                audio_data: vec![MmItem::Source(format!("data:audio/wav;base64,{encoded}"))],
                ..Default::default()
            },
        );
        let error = result.expect_err("oversized inline audio was accepted");
        assert!(
            error.to_string().contains("request media byte budget"),
            "{error}"
        );
    }

    /// One request's ids and buffers, as the worker gets them: [`process`],
    /// then [`Processed::into_buffers`].
    fn process_to_buffers(
        ctx: &MmContext,
        input_ids: TokenIds,
        mm: MmData,
    ) -> Result<(TokenIds, Vec<Buffer>), Error> {
        process(ctx, NO_REQUEST, input_ids, mm)?.into_buffers(ctx)
    }

    /// An external processor's result rides the same buffers: its tensor's
    /// dtype and shape are kept, the caller hash override applies, and the
    /// sidecar carries its scalar metadata.
    #[test]
    fn external_processor_result_becomes_buffers() {
        let ctx = MmContext::with_processor(
            Arc::new(ExternalProcessor {
                shape: vec![1],
                offsets: vec![(1, 1)],
            }),
            false,
        );
        let mm = MmData {
            mm_hashes: vec!["2a".to_owned()],
            ..Default::default()
        };
        let (input_ids, buffers) = process_to_buffers(&ctx, vec![1, 2], mm).unwrap();
        assert_eq!(input_ids, [1, 2]);
        assert_eq!(find(&buffers, "mm.feature.0").unwrap().shape, [1]);
        assert!(find(&buffers, "mm.mrope").is_none());
        let meta = decoded_meta(&buffers);
        let text = format!("{meta}");
        assert!(text.contains("42"), "caller hash 0x2a applied: {text}");
        assert!(text.contains("clip_index"), "{text}");
    }

    /// Finalization sees the caller's hashes and is validated; `processed`
    /// observes only a valid finalized result, with each item's identity
    /// already hashed over its final feature: the identity the scheduler
    /// receives in `mm.meta`.
    #[test]
    fn finalization_runs_after_caller_hashes_and_is_validated() {
        /// Each item's hash and identity, as `processed` saw them.
        type Observed = Vec<(u64, [u8; 32])>;

        struct FinalizingProcessor {
            final_end: u32,
            processed: std::sync::Mutex<Vec<Observed>>,
        }

        impl MmProcessor for FinalizingProcessor {
            fn process(&self, ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
                ExternalProcessor {
                    shape: vec![1],
                    offsets: vec![(0, 0)],
                }
                .process(ids, mm)
            }

            fn finalize(&self, entry: &mut MmEncodedEntry) -> Result<(), String> {
                let parent_hash = entry.items[0].hash;
                assert_eq!(parent_hash, 42);
                entry.items[0].hash = parent_hash + 1;
                entry.items.push(MmEncodedItem {
                    modality: MmModality::Image,
                    feature: Tensor {
                        shape: vec![1],
                        data: TensorData::F32(vec![2.0]),
                    },
                    hash: parent_hash + 2,
                    identity: None,
                    descriptor_identity: None,
                    offsets: vec![(1, self.final_end)],
                    model_specific_data: BTreeMap::new(),
                    auxiliary_tensors: BTreeMap::new(),
                });
                Ok(())
            }

            fn processed(&self, _request: MmRequestInfo<'_>, output: &MmProcessOutput) {
                let items = output.result.items.iter();
                let observed = items
                    .map(|item| {
                        let identity = item.identity.expect("resolved before `processed`");
                        assert_eq!(Ok(identity), item.hash_identity());
                        (item.hash, identity)
                    })
                    .collect();
                self.processed.lock().unwrap().push(observed);
            }
        }

        for final_end in [1, 2] {
            let processor = Arc::new(FinalizingProcessor {
                final_end,
                processed: Default::default(),
            });
            let ctx = MmContext::with_processor(processor.clone(), false);
            let result = process_to_buffers(
                &ctx,
                vec![1, 2],
                MmData {
                    mm_hashes: vec!["2a".to_owned()],
                    ..Default::default()
                },
            );
            let processed = processor.processed.lock().unwrap().clone();
            if final_end == 2 {
                assert!(result.is_err(), "finalized spans must be validated");
                assert!(processed.is_empty(), "an invalid result is not observed");
                continue;
            }
            let [observed] = processed.as_slice() else {
                panic!("observed once: {processed:?}");
            };
            let hashes: Vec<_> = observed.iter().map(|(hash, _)| *hash).collect();
            assert_eq!(hashes, [43, 44]);
            assert_ne!(observed[0].1, observed[1].1);
            let (ids, buffers) = result.expect("valid finalized items");
            assert_eq!(ids, [1, 2]);
            assert!(find(&buffers, "mm.feature.1").is_some());
            let meta: serde_json::Value = rmpv::ext::from_value(decoded_meta(&buffers)).unwrap();
            assert_eq!(meta["items"].as_array().unwrap().len(), 2);
            for (index, (hash, identity)) in observed.iter().enumerate() {
                assert_eq!(meta["items"][index]["hash"].as_u64(), Some(*hash));
                assert_eq!(
                    meta["items"][index]["identity"],
                    serde_json::json!(identity)
                );
            }
        }
    }

    /// Malformed results are rejected before any buffer exists, so nothing
    /// reaches the ring for them.
    #[test]
    fn malformed_processor_results_are_rejected() {
        for (shape, offsets) in [
            (vec![2], vec![(1, 1)]),
            (vec![usize::MAX, 2], vec![(1, 1)]),
            (vec![1], vec![(2, 1)]),
            (vec![1], vec![(1, 2)]),
        ] {
            let ctx =
                MmContext::with_processor(Arc::new(ExternalProcessor { shape, offsets }), false);
            assert!(process(&ctx, NO_REQUEST, vec![1, 2], MmData::default()).is_err());
        }
    }

    /// A request in `Encoding` for the worker loop, with the given ids.
    fn encoding_req(rid: &str, input_ids: Vec<i64>) -> Request {
        use crate::message::request::GenerateRequest;
        use crate::message::response::ResponseSink;
        use crate::utils::fsm::RequestState;
        let (tx, _rx) = tokio::sync::mpsc::channel(8);
        Request {
            rid: rid.to_string().into(),
            state: RequestState::Encoding,
            sink: ResponseSink::Local(tx),
            kind: RequestKind::Generate(Box::new(GenerateRequest {
                rid: rid.to_string().into(),
                input_ids: Some(input_ids),
                ..Default::default()
            })),
        }
    }

    /// The worker loop takes the whole request, like the tokenizer pool: on
    /// success it writes the expanded ids and buffers back and advances to
    /// `PreSendValidating`; on a refusal it marks the request `Failed(Encode)`,
    /// and on a processor failure or malformed result `Failed(Internal)`.
    /// Either way the request comes back as `Encoded`.
    #[test]
    fn worker_returns_request_with_fsm_advanced() {
        use crate::utils::fsm::RequestState;
        let (mm_tx, mm_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let ok_ctx = Arc::new(MmContext::with_processor(
            Arc::new(ExternalProcessor {
                shape: vec![1],
                offsets: vec![(1, 1)],
            }),
            false,
        ));
        let worker = std::thread::spawn({
            let mm_rx = mm_rx.clone();
            move || MmWorker::new(mm_rx, tm_tx, ok_ctx, Default::default()).run()
        });
        mm_tx.send(encoding_req("ok", vec![1, 2])).unwrap();
        drop(mm_tx); // closes the pool edge -> the loop exits after draining
        worker.join().unwrap();

        let TmEvent::Encoded(req) = tm_rx.try_recv().expect("returned") else {
            panic!("expected Encoded");
        };
        assert_eq!(req.rid.as_str(), "ok");
        assert!(
            matches!(req.state, RequestState::PreSendValidating),
            "{:?}",
            req.state
        );
        let RequestKind::Generate(g) = &req.kind else {
            panic!("generate")
        };
        assert_eq!(g.input_ids.as_deref(), Some(&[1, 2][..]));
        assert!(find(&g.mm_buffers, "mm.feature.0").is_some());
        assert!(find(&g.mm_buffers, "mm.meta").is_some());
        assert_eq!(g.mm_feature_spans, [(1, 1)]);

        // The processor's own failure and a malformed result (span past the
        // prompt) fail the request in place as the server's fault; a refusal,
        // in processing or once processed, as the client's. Intake logs the
        // failure, so the worker does not.
        let failing: Arc<dyn MmProcessor> = Arc::new(FailingProcessor(MediaError::Server(
            "audio decode: Cannot allocate memory".into(),
        )));
        let malformed: Arc<dyn MmProcessor> = Arc::new(ExternalProcessor {
            shape: vec![1],
            offsets: vec![(1, 2)],
        });
        let refusing: Arc<dyn MmProcessor> =
            Arc::new(FailingProcessor(MediaError::Client("bad image".into())));
        let refusing_processed: Arc<dyn MmProcessor> = Arc::new(RefusingProcessed);
        for (processor, server_fault) in [
            (failing, true),
            (malformed, true),
            (refusing, false),
            (refusing_processed, false),
        ] {
            let (mm_tx, mm_rx) = flume::unbounded::<Request>();
            let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
            let ctx = Arc::new(MmContext::with_processor(processor, false));
            mm_tx.send(encoding_req("bad", vec![1, 2])).unwrap();
            drop(mm_tx);
            let logs = crate::utils::logging::capture_logs();
            MmWorker::new(mm_rx, tm_tx, ctx, Default::default()).run();
            assert_eq!(logs.text(), "");
            let TmEvent::Encoded(req) = tm_rx.try_recv().expect("returned") else {
                panic!("expected Encoded");
            };
            let RequestState::Failed(error) = &req.state else {
                panic!("{:?}", req.state);
            };
            assert_eq!(error.is_server_fault(), server_fault, "{error:?}");
        }
    }

    /// With a publisher, the worker hands each processed request on and
    /// processes its next one while the last one's features are still being
    /// published; the publisher returns each request `Encoded`, its features
    /// published.
    #[test]
    fn a_worker_processes_its_next_request_while_a_publisher_publishes() {
        use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

        use crate::utils::fsm::RequestState;

        /// Publishes every feature, the first request's only once the next
        /// request was processed.
        struct Gated {
            processed: AtomicUsize,
            next_processed: (flume::Sender<()>, flume::Receiver<()>),
            waited: AtomicBool,
            dropped: Arc<AtomicUsize>,
        }
        impl MmProcessor for Gated {
            fn process(
                &self,
                input_ids: TokenIds,
                mm: MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                let output = ExternalProcessor {
                    shape: vec![1],
                    offsets: vec![(1, 1)],
                }
                .process(input_ids, mm)?;
                if self.processed.fetch_add(1, Ordering::SeqCst) == 1 {
                    self.next_processed.0.send(()).unwrap();
                }
                Ok(output)
            }
            fn publish_features(
                &self,
                items: &[MmEncodedItem],
            ) -> Result<Vec<Option<Box<dyn ExternalBuffer>>>, String> {
                if !self.waited.swap(true, Ordering::SeqCst) {
                    self.next_processed
                        .1
                        .recv_timeout(std::time::Duration::from_secs(10))
                        .map_err(|_| "the worker waited for the publisher".to_owned())?;
                }
                Ok(items
                    .iter()
                    .map(|_| Some(Box::new(Published(self.dropped.clone())) as _))
                    .collect())
            }
            fn feature_publishers(&self) -> usize {
                1
            }
        }

        let ctx = Arc::new(MmContext::with_processor(
            Arc::new(Gated {
                processed: AtomicUsize::new(0),
                next_processed: flume::unbounded(),
                waited: AtomicBool::new(false),
                dropped: Arc::new(AtomicUsize::new(0)),
            }),
            false,
        ));
        let (mm_tx, mm_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let (publish_tx, publish_rx) = flume::bounded(1);
        let publisher = std::thread::spawn({
            let (tm_tx, ctx) = (tm_tx.clone(), ctx.clone());
            move || MmPublisher::new(publish_rx, tm_tx, ctx, Default::default()).run()
        });
        let worker = std::thread::spawn(move || {
            MmWorker::new(mm_rx, tm_tx, ctx, Default::default())
                .publishing_to(publish_tx)
                .run()
        });
        for rid in ["first", "next"] {
            mm_tx.send(encoding_req(rid, vec![1, 2])).unwrap();
        }
        drop(mm_tx); // the worker exits after draining, then the publisher
        worker.join().unwrap();
        publisher.join().unwrap();

        let returned: Vec<Request> = tm_rx
            .try_iter()
            .map(|event| {
                let TmEvent::Encoded(req) = event else {
                    panic!("expected Encoded");
                };
                req
            })
            .collect();
        let rids: Vec<&str> = returned.iter().map(|req| req.rid.as_str()).collect();
        assert_eq!(rids, ["first", "next"]);
        for req in &returned {
            assert!(
                matches!(req.state, RequestState::PreSendValidating),
                "{:?}",
                req.state
            );
            let RequestKind::Generate(g) = &req.kind else {
                panic!("generate")
            };
            assert!(matches!(
                find(&g.mm_buffers, "mm.feature.0").unwrap().store,
                BufferStore::External(_)
            ));
        }
    }

    /// A processor that fails every request with the given error.
    struct FailingProcessor(MediaError);

    impl MmProcessor for FailingProcessor {
        fn process(
            &self,
            _input_ids: TokenIds,
            _mm: MmData,
        ) -> Result<MmProcessOutput, MediaError> {
            Err(self.0.clone())
        }
    }

    /// A processor that refuses each valid result once processed.
    struct RefusingProcessed;

    impl MmProcessor for RefusingProcessed {
        fn process(&self, input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
            ExternalProcessor {
                shape: vec![1],
                offsets: vec![(1, 1)],
            }
            .process(input_ids, mm)
        }

        fn try_processed(
            &self,
            _request: MmRequestInfo<'_>,
            _output: &MmProcessOutput,
        ) -> Result<(), MediaError> {
            Err(MediaError::Client("cannot hand the result on".into()))
        }
    }

    /// `processed` sees the result the scheduler gets -- the caller's hash
    /// applied -- under the client's rid, the uniquified rid and the request's
    /// bootstrap room, with what `process` handed it.
    #[test]
    fn processed_observes_the_final_result_with_request_identity() {
        use std::sync::Mutex;

        /// What `processed` saw, as `rid room ids hashes extension`, and the
        /// uniquified rid.
        #[derive(Default)]
        struct Observing(Mutex<Vec<(String, String)>>);
        impl MmProcessor for Observing {
            fn process(
                &self,
                input_ids: TokenIds,
                mm: MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                let output = ExternalProcessor {
                    shape: vec![1],
                    offsets: vec![(1, 1)],
                }
                .process(input_ids, mm)?;
                Ok(MmProcessOutput {
                    extension: Some(Box::new("handed on")),
                    ..output
                })
            }
            fn processed(&self, request: MmRequestInfo<'_>, output: &MmProcessOutput) {
                let hashes: Vec<u64> = output.result.items.iter().map(|item| item.hash).collect();
                let extension = output
                    .extension
                    .as_ref()
                    .and_then(|extension| extension.downcast_ref::<&str>());
                self.0.lock().unwrap().push((
                    format!(
                        "{} {:?} {:?} {hashes:?} {extension:?}",
                        request.rid, request.bootstrap_room, output.input_ids
                    ),
                    request.runtime_rid.to_owned(),
                ));
            }
        }

        let processor = Arc::new(Observing::default());
        let ctx = Arc::new(MmContext::with_processor(processor.clone(), false));
        let (mm_tx, mm_rx) = flume::unbounded::<Request>();
        let (tm_tx, _tm_rx) = flume::unbounded::<TmEvent>();
        let worker =
            std::thread::spawn(move || MmWorker::new(mm_rx, tm_tx, ctx, Default::default()).run());
        let mut req = encoding_req("unused", vec![1, 2]);
        req.rid = crate::message::ids::Rid::from_client("client");
        let runtime_rid = req.rid.as_str().to_owned();
        assert_ne!(runtime_rid, "client");
        let RequestKind::Generate(g) = &mut req.kind else {
            panic!("generate")
        };
        g.bootstrap_room = Some(9);
        g.mm = Some(Box::new(MmData {
            mm_hashes: vec!["2a".to_owned()],
            ..Default::default()
        }));
        mm_tx.send(req).unwrap();
        drop(mm_tx);
        worker.join().unwrap();
        assert_eq!(
            *processor.0.lock().unwrap(),
            [(
                r#"client Some(9) [1, 2] [42] Some("handed on")"#.to_owned(),
                runtime_rid
            )]
        );
    }

    /// A multimodal prompt over the input limit is rejected, not truncated, even under
    /// `allow_auto_truncate`.
    #[test]
    fn mm_prompt_over_the_limit_is_rejected_not_truncated() {
        use std::sync::Mutex;

        struct Observing(Mutex<Vec<TokenIds>>);
        impl MmProcessor for Observing {
            fn process(
                &self,
                input_ids: TokenIds,
                mm: MmData,
            ) -> Result<MmProcessOutput, MediaError> {
                ExternalProcessor {
                    shape: vec![1],
                    offsets: vec![(6, 9)],
                }
                .process(input_ids, mm)
            }
            fn processed(&self, _request: MmRequestInfo<'_>, output: &MmProcessOutput) {
                self.0.lock().unwrap().push(output.input_ids.clone());
            }
        }

        for (allow_auto_truncate, max_req_input_len) in [(true, 8), (true, 12)] {
            let processor = Arc::new(Observing(Mutex::new(Vec::new())));
            let ctx = MmContext::with_processor(processor.clone(), false).with_limits(Limits {
                skip_tokenizer_init: false,
                vocab_size: 1000,
                max_req_len: 18,
                max_req_input_len,
                num_reserved_tokens: 0,
                allow_auto_truncate,
                return_hidden_states_mode: HiddenStatesMode::Null,
            });
            let result = process_to_buffers(&ctx, (0..12).collect(), MmData::default());
            let seen = processor.0.lock().unwrap();
            if max_req_input_len < 12 {
                let err = result.expect_err("over the limit");
                assert!(matches!(err, Error::Validation(_)), "{err}");
                assert!(seen.is_empty());
            } else {
                let (input_ids, _) = result.unwrap();
                assert_eq!(input_ids, (0..12).collect::<TokenIds>());
                assert_eq!(*seen, [input_ids]);
            }
        }
    }

    /// A kind the pool cannot serve is returned `Failed`, never dropped:
    /// intake still holds its sink registration and pool-tracking entry.
    #[test]
    fn non_generate_request_is_returned_failed_not_dropped() {
        use crate::message::response::ResponseSink;
        use crate::utils::fsm::RequestState;
        let (mm_tx, mm_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let ctx = Arc::new(MmContext::with_processor(
            Arc::new(ExternalProcessor {
                shape: vec![1],
                offsets: vec![(1, 1)],
            }),
            false,
        ));
        let (sink_tx, _sink_rx) = tokio::sync::mpsc::channel(4);
        mm_tx
            .send(Request {
                rid: "detok".to_string().into(),
                state: RequestState::Encoding,
                sink: ResponseSink::Local(sink_tx),
                kind: RequestKind::Detokenize {
                    token_ids: vec![1, 2],
                    skip_special_tokens: true,
                },
            })
            .unwrap();
        drop(mm_tx);
        MmWorker::new(mm_rx, tm_tx, ctx, Default::default()).run();

        let TmEvent::Encoded(req) = tm_rx.try_recv().expect("returned, not dropped") else {
            panic!("expected Encoded");
        };
        assert_eq!(req.rid.as_str(), "detok");
        assert!(
            matches!(req.state, RequestState::Failed(Error::Internal(_))),
            "{:?}",
            req.state
        );
    }

    /// Offloads by the request's rid: `sync` processes in place; `refuse`
    /// fails in `offload`, before any future; `ok` resolves at once;
    /// `status` fails with its own status; `panic` panics in the future and
    /// `offload-panic` before returning one; `pending` waits for `gate`;
    /// `self-cancel` cancels its request, then resolves.
    struct Offloading {
        limit: usize,
        gate: Arc<Semaphore>,
        /// Each offload's rid, as it starts.
        started: flume::Sender<String>,
        /// The rids `process_offloaded` ran for.
        resumed: std::sync::Mutex<Vec<String>>,
        /// How many times `process` ran.
        processed: std::sync::atomic::AtomicUsize,
    }

    /// A [`MediaError::Status`] answered with `status`.
    fn status_error(status: u16, message: &str) -> MediaError {
        MediaError::Status(Arc::new(AbortReason {
            message: Some(message.into()),
            status_code: Some(status),
            err_type: None,
            error_frame: None,
            extra: Default::default(),
        }))
    }

    impl Offloading {
        fn new(limit: usize) -> (Arc<Self>, flume::Receiver<String>) {
            let (started, started_rx) = flume::unbounded();
            let processor = Arc::new(Self {
                limit,
                gate: Arc::new(Semaphore::new(0)),
                started,
                resumed: Default::default(),
                processed: Default::default(),
            });
            (processor, started_rx)
        }
    }

    impl Offloading {
        fn encode(input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
            ExternalProcessor {
                shape: vec![1],
                offsets: vec![(1, 1)],
            }
            .process(input_ids, mm)
        }
    }

    impl MmProcessor for Offloading {
        fn process(&self, input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
            self.processed
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            Self::encode(input_ids, mm)
        }

        fn offload_limit(&self) -> Option<usize> {
            Some(self.limit)
        }

        fn offload(
            &self,
            request: OffloadRequest<'_>,
        ) -> Result<Option<OffloadFuture>, MediaError> {
            let rid = request.request.rid.to_owned();
            match rid.as_str() {
                "offload-panic" => panic!("offload panicked"),
                "sync" => return Ok(None),
                "refuse" => return Err(status_error(409, "refused")),
                _ => {}
            }
            self.started.send(rid.clone()).unwrap();
            let gate = self.gate.clone();
            let cancellation = request.mm.cancellation.clone();
            Ok(Some(Box::pin(async move {
                match rid.as_str() {
                    "status" => Err(status_error(409, "taken")),
                    "panic" => panic!("offload future panicked"),
                    "pending" => {
                        gate.acquire().await.unwrap().forget();
                        Ok(Box::new(rid) as Box<dyn Any + Send>)
                    }
                    "self-cancel" => {
                        cancellation.cancel();
                        Ok(Box::new(rid) as _)
                    }
                    _ => Ok(Box::new(rid) as _),
                }
            })))
        }

        fn process_offloaded(
            &self,
            input_ids: TokenIds,
            mm: MmData,
            offloaded: Box<dyn Any + Send>,
        ) -> Result<MmProcessOutput, MediaError> {
            let rid = *offloaded.downcast::<String>().unwrap();
            self.resumed.lock().unwrap().push(rid);
            Self::encode(input_ids, mm)
        }
    }

    /// An offloading worker, on its own thread, over a one-thread runtime.
    fn offloading_worker(
        processor: Arc<Offloading>,
    ) -> (
        flume::Sender<Request>,
        flume::Receiver<TmEvent>,
        std::thread::JoinHandle<()>,
        tokio::runtime::Runtime,
    ) {
        let runtime = tokio::runtime::Builder::new_multi_thread()
            .worker_threads(1)
            .build()
            .unwrap();
        let lane = OffloadLane::new(runtime.handle().clone(), processor.limit);
        let ctx = Arc::new(MmContext::with_processor(processor, false));
        let (mm_tx, mm_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let worker = std::thread::spawn(move || {
            MmWorker::new(mm_rx, tm_tx, ctx, Default::default())
                .offloading(lane)
                .run()
        });
        (mm_tx, tm_rx, worker, runtime)
    }

    /// An `Encoding` request with media, and its cancellation.
    fn offload_req(rid: &str) -> (Request, crate::message::request::MmCancellation) {
        let mut req = encoding_req(rid, vec![1, 2]);
        let mm = MmData::default();
        let cancellation = mm.cancellation.clone();
        let RequestKind::Generate(g) = &mut req.kind else {
            unreachable!()
        };
        g.mm = Some(Box::new(mm));
        (req, cancellation)
    }

    fn returned(tm_rx: &flume::Receiver<TmEvent>) -> Request {
        let TmEvent::Encoded(req) = tm_rx.recv().unwrap() else {
            panic!("expected Encoded");
        };
        req
    }

    /// An offloaded request comes back through `process_offloaded`, finished
    /// like a processed one; a processor that offloads none processes in
    /// place. A failed future keeps its media failure; a panic in the future
    /// or in `offload` fails only its request. The worker exits once the mm
    /// channel closes and the offloads in flight are back.
    #[test]
    fn offloaded_requests_finish_on_the_worker() {
        use crate::utils::fsm::RequestState;

        let (processor, _started) = Offloading::new(8);
        let (mm_tx, tm_rx, worker, _runtime) = offloading_worker(processor.clone());
        let rids = ["sync", "ok", "status", "panic", "offload-panic"];
        for rid in rids {
            mm_tx.send(offload_req(rid).0).unwrap();
        }
        drop(mm_tx);
        worker.join().unwrap();
        let mut states: BTreeMap<String, RequestState> = tm_rx
            .try_iter()
            .map(|event| {
                let TmEvent::Encoded(req) = event else {
                    panic!("expected Encoded");
                };
                if matches!(req.state, RequestState::PreSendValidating) {
                    let RequestKind::Generate(g) = &req.kind else {
                        panic!("generate")
                    };
                    assert!(find(&g.mm_buffers, "mm.meta").is_some(), "{}", req.rid);
                }
                (req.rid.as_str().to_owned(), req.state)
            })
            .collect();
        assert_eq!(states.len(), rids.len());
        assert!(matches!(
            states.remove("sync"),
            Some(RequestState::PreSendValidating)
        ));
        assert!(matches!(
            states.remove("ok"),
            Some(RequestState::PreSendValidating)
        ));
        assert!(matches!(
            states.remove("status"),
            Some(RequestState::Failed(Error::Encode(MediaError::Status(abort))))
                if abort.status_code == Some(409)
        ));
        for rid in ["panic", "offload-panic"] {
            assert!(
                matches!(
                    states.remove(rid),
                    Some(RequestState::Failed(Error::Internal(_)))
                ),
                "{rid}"
            );
        }
        assert_eq!(*processor.resumed.lock().unwrap(), ["ok"]);
        assert_eq!(
            processor
                .processed
                .load(std::sync::atomic::Ordering::SeqCst),
            1,
            "only `sync` runs `process`"
        );
    }

    /// An `offload` that refuses its request fails it at once with its own
    /// error, even with every offload slot taken: it holds no permit and
    /// never reaches `process`.
    #[test]
    fn a_refused_offload_fails_at_once_without_a_permit() {
        use crate::utils::fsm::RequestState;

        let (processor, started) = Offloading::new(1);
        let (mm_tx, tm_rx, worker, _runtime) = offloading_worker(processor.clone());
        mm_tx.send(offload_req("pending").0).unwrap();
        assert_eq!(started.recv().unwrap(), "pending");
        mm_tx.send(offload_req("refuse").0).unwrap();
        let refused = returned(&tm_rx);
        assert_eq!(refused.rid.as_str(), "refuse");
        assert!(
            matches!(
                &refused.state,
                RequestState::Failed(Error::Encode(error)) if *error == status_error(409, "refused")
            ),
            "{:?}",
            refused.state
        );
        assert_eq!(
            processor
                .processed
                .load(std::sync::atomic::Ordering::SeqCst),
            0
        );

        processor.gate.add_permits(1);
        let pending = returned(&tm_rx);
        assert_eq!(pending.rid.as_str(), "pending");
        assert!(matches!(pending.state, RequestState::PreSendValidating));
        // The pending offload's permit is the only one, and it is back.
        mm_tx.send(offload_req("ok").0).unwrap();
        assert_eq!(started.recv().unwrap(), "ok");
        assert!(matches!(
            returned(&tm_rx).state,
            RequestState::PreSendValidating
        ));
        drop(mm_tx);
        worker.join().unwrap();
        assert_eq!(*processor.resumed.lock().unwrap(), ["pending", "ok"]);
    }

    /// Past the limit, a request fails as the mm queue being full; the
    /// permit is back once the worker finished the request holding it. A
    /// request cancelled while its future runs comes back at once, and one
    /// cancelled once its future resolved is not processed. An offload in
    /// flight when the mm channel closes still comes back.
    #[test]
    fn offloads_are_bounded_cancellable_and_drained() {
        use crate::utils::fsm::RequestState;

        let (processor, started) = Offloading::new(1);
        let (mm_tx, tm_rx, worker, _runtime) = offloading_worker(processor.clone());
        mm_tx.send(offload_req("pending").0).unwrap();
        assert_eq!(started.recv().unwrap(), "pending");
        mm_tx.send(offload_req("ok").0).unwrap();
        assert_eq!(started.recv().unwrap(), "ok");
        let full = returned(&tm_rx);
        assert_eq!(full.rid.as_str(), "ok");
        assert!(
            matches!(full.state, RequestState::Failed(Error::MmOffloadFull)),
            "{:?}",
            full.state
        );
        processor.gate.add_permits(1);
        let pending = returned(&tm_rx);
        assert!(matches!(pending.state, RequestState::PreSendValidating));

        mm_tx.send(offload_req("ok").0).unwrap();
        assert!(matches!(
            returned(&tm_rx).state,
            RequestState::PreSendValidating
        ));

        let (req, cancellation) = offload_req("pending");
        mm_tx.send(req).unwrap();
        assert_eq!(started.recv().unwrap(), "ok");
        assert_eq!(started.recv().unwrap(), "pending");
        cancellation.cancel();
        assert!(matches!(
            returned(&tm_rx).state,
            RequestState::Failed(Error::Disconnected)
        ));

        mm_tx.send(offload_req("self-cancel").0).unwrap();
        assert!(matches!(
            returned(&tm_rx).state,
            RequestState::Failed(Error::Disconnected)
        ));

        mm_tx.send(offload_req("pending").0).unwrap();
        assert_eq!(started.recv().unwrap(), "self-cancel");
        assert_eq!(started.recv().unwrap(), "pending");
        drop(mm_tx);
        processor.gate.add_permits(1);
        worker.join().unwrap();
        assert!(matches!(
            returned(&tm_rx).state,
            RequestState::PreSendValidating
        ));
        assert_eq!(
            *processor.resumed.lock().unwrap(),
            ["pending", "ok", "pending"]
        );
    }

    /// Caller hashes override computed ones; mismatched lengths and malformed
    /// entries fall back per item, never reject (Python parity).
    #[test]
    fn caller_hashes_override_with_fallback() {
        let mut hashes = vec![1, 2, 3];
        apply_caller_hashes(hashes.iter_mut(), &[]);
        assert_eq!(hashes, [1, 2, 3]);

        apply_caller_hashes(hashes.iter_mut(), &["ff".into()]); // length mismatch
        assert_eq!(hashes, [1, 2, 3]);

        apply_caller_hashes(
            hashes.iter_mut(),
            &["ff".into(), "not-hex".into(), "0x10".into()],
        );
        assert_eq!(hashes, [0xff, 2, 0x10]);
    }

    /// A full SHA-256 (what routers send) keeps its low 64 bits rather than
    /// falling back, so the pad value matches Python's wide `int`.
    #[test]
    fn caller_hashes_accept_arbitrary_width() {
        let sha256 = "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855";
        let mut hashes = vec![1];
        apply_caller_hashes(hashes.iter_mut(), &[sha256.into()]);
        assert_eq!(hashes, [0xa495991b7852b855]);
        assert_eq!(hashes[0] % (1 << 30), 944_945_237); // int(sha256, 16) % (1 << 30)

        // Width alone is never malformed; a non-hex digit still is.
        assert_eq!(parse_caller_hash(&"f".repeat(64)), Some(u64::MAX));
        assert_eq!(parse_caller_hash("0x"), None);
        assert_eq!(parse_caller_hash(""), None);
    }
}
