//! sglang-server: a multi-threaded Rust frontend (HTTP server → TokenizerManager
//! → Tokenizer/Detokenizer) embedded in the Python scheduler process.
//!
//! This file is the Python↔Rust boundary: it registers the pyo3 module
//! (`_server`) and the classes exposed to the scheduler — the boot config
//! ([`ServerArgs`] and its parts, constructed by keyword from Python; their
//! `#[pyclass]`es and constructors live in `message::config`), [`Server`]
//! (boot, `recv_requests`/`wait_request`, `push_*`, shutdown),
//! [`IngressRequest`] and [`ShmBuffer`]. Everything behind that boundary --
//! receiving requests, encoding multimodal inputs, tokenizing, detokenizing,
//! SSE streaming, and so on — is implemented purely in Rust and never touches
//! a `PyObject`, except `PythonMmProcessor`, the multimodal fallback here.

mod api_server;
mod message;
mod multi_modality;
mod tokenizer_manager;
mod utils;

pub use api_server::core::GenerateValidator;
pub use api_server::core::{AbortHook, ExtensionCounter, ExtensionHistogram};
pub use api_server::handlers::{AbortEnding, Aborted};
pub use api_server::http::generate_body_hook::{
    DeferredRefusal, GenerateBodyHook, MmRequestContext, RecordServedBody,
};
pub use api_server::http::generate_hook::{
    GenerateFrameHook, GenerateFrameInfo, GenerateFrameKeys, GenerateHook, GenerateMetaInfo,
    GenerateTerminal,
};
pub use api_server::http::native_api::RejectedAbort;
pub use api_server::http::pre_generate::abortable_before_generate;
/// What a model package's tests serve its extensions from.
#[cfg(feature = "test-support")]
pub mod test_support {
    pub use crate::api_server::http::pre_generate::test_support::*;
    pub use crate::utils::runtime::test_support::*;
}
pub use api_server::http::connections::{AcceptedOn, ListenerKind};
pub use api_server::http::multimodal_processing::{
    MultimodalProcessing, ProcessedMultimodal, ProcessingError,
};
pub use api_server::http::tls::{
    ClientIdentityExtractor, UriSanIdentities, client_config as tls_client_config,
};
pub use message::buffers::ExternalBuffer;
pub use message::config::{
    AuthLevel, DefaultSamplingParams, DisaggregationMode, Http2Config, MetricsConfig, MmFamily,
    MmResample, MmSpec, MmVideoSpec, ModelConfig, PlaintextListenerRoutes, RequestLogConfig,
    RuntimeLoggingConfig, RustServerServerArgs, ServerArgs, TlsClientAuth, TlsConfig,
};
pub use message::finish_reason::AbortReason;
pub use message::multimodal::{MediaHints, MmItem};
pub use message::request::{
    DispatchFinishTime, FlatTopLogprobs, GenerateRequest, MediaAdmission, MmCancellation, MmData,
    MmIngress, ProcessorFetch, ReceivedBody, RequestEndToken,
};
pub use message::sampling::SamplingParams;
pub use message::types::TokenIds;
pub use multi_modality::encoded::{
    DescriptorIdentity, FeatureDtype, MRope, MmEncodedEntry, MmEncodedItem, MmMetaValue,
    MmModality, MmTokenIds, feature_digest,
};
pub use multi_modality::payload::{
    ResolvedMediaWork, resolve_media_work, resolve_media_work_with_budget,
};
pub use multi_modality::worker::{
    MediaError, MmProcessOutput, MmProcessor, MmRequestInfo, OffloadFuture, OffloadRequest,
};
pub use sglang_mm::common::fetch::ByteBudget as MediaByteBudget;
pub use sglang_mm::pipeline::{Tensor, TensorData};
pub use tokenizer_manager::channel::{PushedCounters, SchedulerWaker};

use std::sync::Arc;

use pyo3::prelude::*;
use pyo3::pybacked::PyBackedBytes;
use pyo3::types::PyBytes;

use crate::message::config::RuntimeConfig;
use crate::utils::startup::{
    advertise_listener_ports, grpc_listen_addr, listen_addr, tls_listen_addr, value_error,
};
use crate::utils::{logging, runtime, shm::ShmSegment};

/// Data past which `push_decode_result_batch` builds its frame without the GIL.
const DETACHED_FRAME_BYTES: usize = 1 << 20;

/// One drained request handed to Python by [`Server::recv_requests`]: the
/// msgpack scalar header plus every non-scalar payload as a named buffer --
/// `input_ids`, `token_ids_logprob`, and for a multimodal request the
/// `mm.*` set (`mm.feature.{i}` per item, `mm.aux.{i}.{j}` per auxiliary tensor,
/// `mm.mrope`, and the `mm.meta` msgpack sidecar) that `RustMmProcessor.wrap_encoded` or an external
/// package's wrapper consumes. An inline buffer is a numpy array, shaped, that
/// **owns** the Rust vector (no copy); a shm buffer is a [`ShmBuffer`] naming
/// the segment to map; an external buffer is the object its processor's
/// [`ExternalBuffer`] built. `frozen`: immutable snapshot, so field access
/// never contends on a borrow.
#[pyclass(frozen, get_all)]
pub struct IngressRequest {
    header: Py<PyBytes>,
    /// `(name, numpy array | ShmBuffer | external buffer)` in producer order;
    /// empty for control requests.
    buffers: Vec<(String, Py<PyAny>)>,
}

/// A buffer parked in a POSIX shared-memory segment: `name` is what Python's
/// `SharedMemory(name=...)` opens, `dtype` the numpy dtype to view it with,
/// `shape` its logical shape.
///
/// The unlink duty stays on this side until Python has admitted the request.
/// `release()` hands it to `ShmPointerMMData` (whose `materialize()` unlinks
/// after the post-broadcast open) once every item of the request wrapped;
/// `discard()` unlinks at once when the request is rejected; and a `ShmBuffer`
/// dropped with neither call (a header that never decoded, so the buffers were
/// never looked at) unlinks on drop. So no rejection path can leak a segment.
#[pyclass]
pub struct ShmBuffer {
    /// `Some` while this side still owns the unlink.
    segment: Option<ShmSegment>,
    #[pyo3(get)]
    name: String,
    #[pyo3(get)]
    dtype: &'static str,
    #[pyo3(get)]
    shape: Vec<usize>,
}

impl ShmBuffer {
    fn new(segment: ShmSegment, dtype: &'static str, shape: Vec<usize>) -> Self {
        Self {
            name: segment.name().to_owned(),
            segment: Some(segment),
            dtype,
            shape,
        }
    }

    /// Whether this side still owns the unlink.
    #[cfg(test)]
    fn owns_segment(&self) -> bool {
        self.segment.is_some()
    }
}

#[pymethods]
impl ShmBuffer {
    /// Hand the unlink duty to Python: the request was admitted and its
    /// `ShmPointerMMData` stubs now own the segment. Idempotent.
    fn release(&mut self) {
        if let Some(segment) = self.segment.take() {
            let _ = segment.into_name();
        }
    }

    /// Unlink now: the request was rejected before Python took the segment.
    /// Idempotent, and a no-op after `release`.
    fn discard(&mut self) {
        self.segment.take();
    }
}

/// The requests of one request dump, which [`Server::wait_request_dump`] hands
/// over for Python to name the file and add the launch state.
#[pyclass(frozen)]
pub struct RequestDump {
    /// Taken by `write`.
    dump: std::sync::Mutex<Option<api_server::core::RequestDump>>,
    /// The `dump_requests_folder` it was collected for.
    #[pyo3(get)]
    folder: String,
    #[pyo3(get)]
    num_requests: usize,
}

impl RequestDump {
    fn new(dump: api_server::core::RequestDump) -> Self {
        Self {
            folder: dump.folder().to_owned(),
            num_requests: dump.len(),
            dump: std::sync::Mutex::new(Some(dump)),
        }
    }
}

#[pymethods]
impl RequestDump {
    /// Write the dump to `path`, without the GIL: `launch_state`, a protocol 3
    /// pickle of a dict, with the dict's `requests` added. Once only.
    fn write(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        launch_state: PyBackedBytes,
    ) -> PyResult<()> {
        let dump = self.dump.lock().unwrap().take();
        let dump =
            dump.ok_or_else(|| value_error("request dump", "already written".to_string()))?;
        Ok(py.detach(|| dump.write(&path, &launch_state))?)
    }
}

/// Hand one buffer across: the inline vector becomes a numpy array owning it,
/// viewed with the buffer's shape; the shm segment becomes its name; an
/// external buffer becomes the object its processor builds.
pub(crate) fn buffer_to_py(
    py: Python<'_>,
    buffer: message::buffers::Buffer,
) -> PyResult<(String, Py<PyAny>)> {
    use message::buffers::{BufferData, BufferStore};
    use numpy::{IntoPyArray, PyArrayMethods};

    fn shaped<T: numpy::Element>(
        py: Python<'_>,
        v: Vec<T>,
        shape: &[usize],
    ) -> PyResult<Py<PyAny>> {
        let array = v.into_pyarray(py);
        Ok(if shape.len() == 1 {
            array.into_any().unbind()
        } else {
            array.reshape(shape.to_vec())?.into_any().unbind()
        })
    }

    let shape = buffer.shape;
    let value = match buffer.store {
        BufferStore::Inline(data) => match data {
            BufferData::I64(v) => shaped(py, v, &shape)?,
            BufferData::F32(v) => shaped(py, v, &shape)?,
            BufferData::U32(v) => shaped(py, v, &shape)?,
            BufferData::U64(v) => shaped(py, v, &shape)?,
            BufferData::U16(v) => shaped(py, v, &shape)?,
            BufferData::U8(v) => shaped(py, v, &shape)?,
        },
        BufferStore::Shm { segment, dtype } => {
            Py::new(py, ShmBuffer::new(segment, dtype.numpy(), shape))?.into_any()
        }
        BufferStore::External(external) => external.into_py(py)?,
    };
    Ok((buffer.name, value))
}

/// Wraps the HTTP app before it serves: an embedding package's own middleware
/// or routes ([`Server::start_with_extensions`]). It wraps every route but the
/// PD bootstrap registry's, inside the access log and the request-body
/// decompression, so it reads decompressed bodies.
pub type HttpLayer = Arc<dyn Fn(axum::Router) -> axum::Router + Send + Sync>;

/// When a `/generate` request's timing starts, as a request extension: an
/// [`HttpLayer`] that does part of the request's work before `/generate` runs,
/// work Python's TokenizerManager does after its timer starts, inserts this
/// when it starts that work, so `e2e_latency` and the time to first token
/// cover it as Python's do. Without it the timing starts once `/generate` has
/// normalized the body.
#[derive(Clone, Copy, Debug)]
pub struct RequestStart(pub std::time::Instant);

/// Per-request data for the scheduler, as a request extension: a msgpack
/// map an [`HttpLayer`] or a [`GenerateBodyHook`] encodes and inserts (the
/// hook's replaces the layer's). `/generate` attaches it to the request it
/// decodes, and the request carries it to the scheduler as its `ext` buffer,
/// which an embedding package's `RustServer._admit_ext` reads. A client
/// cannot send one: only code in this process can set an extension.
/// `/generate` refuses a batch body that carries one; other routes ignore it.
#[derive(Clone, Debug)]
pub struct GenerateExt(pub Vec<u8>);

/// `process(input_ids, images, videos, audios) -> (input_ids, payload)`, called
/// with the GIL on each MM worker: the Python processor's expanded ids and its
/// MessagePack metadata and aligned tensor buffers. A `ValueError` is the client's (400).
/// The ring stores the payload as the zero-padded i64 feature of one opaque item.
/// The header gives the byte lengths, excluding padding.
struct PythonMmProcessor {
    process: Py<PyAny>,
}

impl MmProcessor for PythonMmProcessor {
    fn process(&self, input_ids: TokenIds, mm: MmData) -> Result<MmProcessOutput, MediaError> {
        let media = resolve_media_work(input_ids, mm)?;
        let (input_ids, payload): (TokenIds, PyBackedBytes) = Python::attach(|py| {
            let bytes = |items: &[bytes::Bytes]| -> Vec<Bound<'_, PyBytes>> {
                items.iter().map(|item| PyBytes::new(py, item)).collect()
            };
            let args = (
                media.input_ids,
                bytes(&media.images),
                bytes(&media.videos),
                bytes(&media.audios),
            );
            (self.process.call1(py, args).and_then(|out| out.extract(py))).map_err(|e| {
                if e.is_instance_of::<pyo3::exceptions::PyValueError>(py) {
                    MediaError::Client(e.to_string())
                } else {
                    MediaError::Server(e.to_string())
                }
            })
        })?;
        let mut words = vec![0i64; payload.len().div_ceil(8)];
        bytemuck::cast_slice_mut::<i64, u8>(&mut words)[..payload.len()].copy_from_slice(&payload);
        let item = MmEncodedItem {
            modality: MmModality::Image,
            feature: Tensor {
                shape: vec![words.len()],
                data: TensorData::I64(words),
            },
            hash: 0,
            identity: None,
            descriptor_identity: None,
            offsets: Vec::new(),
            model_specific_data: Default::default(),
            auxiliary_tensors: Default::default(),
        };
        Ok(MmProcessOutput {
            input_ids,
            result: MmEncodedEntry {
                items: vec![item],
                token_ids: None,
                mrope: None,
            },
            extension: None,
        })
    }
}

fn python_schema_validator(
    py: Python<'_>,
) -> PyResult<Arc<api_server::http::app::SchemaValidator>> {
    let json_loads = py.import("json")?.getattr("loads")?.unbind();
    let strip_ids = py
        .import("sglang.srt.function_call.utils")?
        .getattr("without_schema_identifiers")?
        .unbind();
    let check_schema = py
        .import("jsonschema")?
        .getattr("Draft202012Validator")?
        .getattr("check_schema")?
        .unbind();
    let schema_error = py
        .import("jsonschema.exceptions")?
        .getattr("SchemaError")?
        .unbind();
    Ok(Arc::new(api_server::http::app::SchemaValidator::new(
        move |raw: &str| {
            Python::attach(|py| {
                let parsed = json_loads.call1(py, (raw,)).map_err(|e| e.to_string())?;
                let stripped = strip_ids.call1(py, (parsed,)).map_err(|e| e.to_string())?;
                match check_schema.call1(py, (stripped,)) {
                    Ok(_) => Ok(true),
                    Err(e)
                        if e.is_instance(py, schema_error.bind(py))
                            || e.is_instance_of::<pyo3::exceptions::PyRecursionError>(py) =>
                    {
                        Ok(false)
                    }
                    Err(e) => Err(e.to_string()),
                }
            })
        },
    )))
}

/// Handle owned by the Python scheduler process. Construct once via
/// [`Server::start`], then poll it from the scheduler event loop.
#[pyclass]
pub struct Server {
    rt: runtime::Runtime,
}

#[pymethods]
impl Server {
    /// Boot the frontend (spawns all threads) and return immediately.
    /// `server_args` is the scheduler's [`ServerArgs`]; the rest are
    /// rust-server-only overrides.
    #[new]
    #[pyo3(signature = (
        server_args,
        port_offset = None,
        to_scheduler_cap = 8192,
        from_scheduler_cap = 8192,
        stage_channel_cap = 8192,
        cores = None,
    ))]
    // pyo3 `#[new]` constructor: the wide arg list is the Python-facing boot
    // surface (all optional overrides), not a call-site ergonomics problem.
    #[allow(clippy::too_many_arguments)]
    pub fn start(
        server_args: ServerArgs,
        port_offset: Option<u16>, // DP rank; listen on server_args.port + offset
        to_scheduler_cap: usize,
        from_scheduler_cap: usize,
        stage_channel_cap: usize,
        cores: Option<Vec<usize>>,
    ) -> PyResult<Self> {
        Self::start_with_extensions(
            server_args,
            port_offset,
            to_scheduler_cap,
            from_scheduler_cap,
            stage_channel_cap,
            cores,
            None,
            None,
            None,
            None,
            None,
            Vec::new(),
            std::collections::HashMap::new(),
            false,
            None,
        )
    }

    /// Non-blocking drain of the to_scheduler channel: one [`IngressRequest`]
    /// per request, its buffers moved out of Rust rather than copied (see the
    /// type docs for the layout).
    #[pyo3(signature = (max = 256))]
    pub fn recv_requests(&self, py: Python<'_>, max: usize) -> PyResult<Vec<IngressRequest>> {
        self.rt
            .to_scheduler_rx
            .drain(max)
            .into_iter()
            .map(|req| {
                Ok(IngressRequest {
                    header: PyBytes::new(py, &req.header).unbind(),
                    buffers: req
                        .buffers
                        .into_iter()
                        .map(|b| buffer_to_py(py, b))
                        .collect::<PyResult<_>>()?,
                })
            })
            .collect()
    }

    /// Park up to `timeout_ms` for an incoming request so the idle scheduler loop
    /// sleeps instead of spinning at 100% CPU.
    #[pyo3(signature = (timeout_ms = 1000))]
    pub fn wait_request(&self, py: Python<'_>, timeout_ms: u64) -> bool {
        py.detach(|| {
            self.rt
                .to_scheduler_rx
                .wait(std::time::Duration::from_millis(timeout_ms))
        })
    }

    /// Push a whole decode batch as ONE frame: a columnar msgpack `header` plus
    /// the raw `data_cols` (per-column `bytes`), concatenated here. Blocks for
    /// backpressure; `False` only on shutdown.
    pub fn push_decode_result_batch(
        &self,
        py: Python<'_>,
        header: &[u8],
        data_cols: Vec<PyBackedBytes>,
    ) -> bool {
        let cols: Vec<&[u8]> = data_cols.iter().map(|d| d.as_ref()).collect();
        let frame = || crate::message::response::frame_decode_batch_cols(header, &cols);
        // A frame of prompt logprobs can carry hundreds of MiB, whose copy
        // would hold the scheduler's GIL. A decode step's small frame is copied
        // in place: releasing the GIL would make the scheduler wait to take it
        // back on every step.
        let frame = if cols.iter().map(|c| c.len()).sum::<usize>() > DETACHED_FRAME_BYTES {
            py.detach(frame)
        } else {
            frame()
        };
        self.push_frame(py, frame)
    }

    /// Push a control-request result. Blocks for backpressure; `False` only on
    /// shutdown.
    pub fn push_control_result(&self, py: Python<'_>, rid: &str, payload: &[u8]) -> bool {
        self.push_frame(
            py,
            crate::message::response::frame_control_result(rid, payload),
        )
    }

    /// Route a terminal failure back to request `rid`. Blocks for backpressure;
    /// `False` only on shutdown.
    pub fn push_error(&self, py: Python<'_>, rid: &str, message: &str) -> bool {
        self.push_frame(py, crate::message::response::frame_error(rid, message))
    }

    /// Acknowledge health probes the scheduler skipped while busy, after the
    /// step that followed them. Blocks for backpressure; `False` only on shutdown.
    pub fn push_health_ack(&self, py: Python<'_>) -> bool {
        self.push_frame(py, crate::message::response::frame_health_ack())
    }

    /// Notify active gRPC streams that prefill first scheduled `rids`.
    /// Blocks for backpressure; `False` only on shutdown.
    pub fn push_prefill_started(&self, py: Python<'_>, rids: Vec<String>) -> bool {
        self.push_frame(py, crate::message::response::frame_prefill_started(&rids))
    }

    /// Spawn the MM worker pool for the pipeline in `spec` (built from the
    /// resolved processor config; see `RustMmProcessor.resolve_spec` and
    /// `RustServer._build_mm_spec`). Image-only requests are processed entirely
    /// in Rust; their buffers ride the ring with the request (the `mm.*` set of
    /// [`IngressRequest::buffers`]). Anything the pipeline cannot serve is
    /// rejected back to the client -- there is no per-request Python fallback.
    pub fn start_mm_workers(&self, spec: MmSpec, workers: usize) -> PyResult<()> {
        self.rt
            .start_mm_workers(spec, workers)
            .map_err(|e| value_error("mm spec", e))
    }

    /// Spawn the MM worker pool over SGLang's Python multimodal processor, for
    /// a model with no Rust pipeline (see `PythonMmProcessor`).
    pub fn start_python_mm_workers(&self, process: Py<PyAny>, workers: usize) {
        self.rt.start_mm_workers_with_processor(
            Arc::new(PythonMmProcessor { process }),
            workers,
            false,
        );
    }

    /// Block, without the GIL, until the server fails fatally (the error: a
    /// failed startup warmup, or the panic of a stage it cannot serve
    /// without) or shuts down (`None`).
    pub fn wait_fatal_failure(&self, py: Python<'_>) -> Option<String> {
        py.detach(|| self.rt.wait_fatal_failure())
    }

    /// The requests a crash dump writes, as JSON: the finished requests of the
    /// last five minutes and every unfinished one (see
    /// `RustServer.dump_requests_before_crash`). `None` without
    /// `--crash-dump-folder`.
    pub fn crash_dump_snapshot<'py>(&self, py: Python<'py>) -> Option<Bound<'py, PyBytes>> {
        let snapshot = py.detach(|| self.rt.crash_dump_snapshot())?;
        Some(PyBytes::new(py, &snapshot))
    }

    /// Block, without the GIL, until `dump_requests_threshold` requests
    /// finished for a `dump_requests_folder` (`/configure_logging`), and
    /// return them to be written; `None` once the server has shut down.
    pub fn wait_request_dump(&self, py: Python<'_>) -> Option<RequestDump> {
        py.detach(|| self.rt.wait_request_dump())
            .map(RequestDump::new)
    }

    /// Write out the request-log lines still buffered (a crash dump does,
    /// before the process goes down).
    pub fn flush_request_log(&self, py: Python<'_>) {
        py.detach(crate::api_server::core::flush_request_log);
    }

    /// Begin the graceful drain, the Rust side of Python's SIGTERM handling:
    /// health answers 503 at once, requests are still admitted, and the
    /// listeners close once none is left in flight (see [`Server::drain_complete`]).
    /// `force` (Python's `SGLANG_FORCE_SHUTDOWN`) closes them without waiting, as
    /// does a failed last health probe. Idempotent.
    #[pyo3(signature = (force = false))]
    pub fn begin_drain(&self, force: bool) {
        self.rt.begin_drain(force);
    }

    /// Python's `--warmups` finished: health may answer 200 once startup
    /// warmup has too. Only meaningful with `ServerArgs.custom_warmups_pending`.
    pub fn finish_custom_warmups(&self) {
        self.rt.finish_custom_warmups();
    }

    /// Whether a drain has begun and every listener has closed since, its
    /// end released if held (see [`Server::hold_drain_end`]): the scheduler
    /// may stop.
    pub fn drain_complete(&self) -> bool {
        self.rt.drain_complete()
    }

    /// The drain's progress as bits: 1 a drain has begun, 2 it was begun
    /// forced (`SGLANG_FORCE_SHUTDOWN`; a failed health probe does not set it),
    /// 4 this server's listeners have closed, whether or not the drain's end
    /// is held. Attention-DP ranks share it through the MLP-sync gather.
    pub fn drain_state(&self) -> u8 {
        self.rt.drain_state()
    }

    /// Hold the end of every later graceful drain until
    /// [`Server::release_drain_end`]: the listeners still close once their
    /// requests drained, but [`Server::drain_complete`] and the drain-ended
    /// datagram wait for the release. DP rank 0 holds it until every other
    /// DP rank's listener has closed, since its drain end stops every rank.
    /// A forced drain does not wait. Raises if a drain has already begun.
    pub fn hold_drain_end(&self) -> PyResult<()> {
        self.rt
            .hold_drain_end()
            .map_err(pyo3::exceptions::PyRuntimeError::new_err)
    }

    /// Release a held drain end; latched until the listeners close. Ignored,
    /// returning `False`, unless a drain has begun.
    pub fn release_drain_end(&self) -> bool {
        self.rt.release_drain_end()
    }

    /// Begin the drain from a runtime thread whenever signal `signum` is
    /// caught: returns a non-blocking fd for `signal.set_wakeup_fd`, which
    /// stays open for the life of the process. Unlike a Python signal handler,
    /// this does not wait for the scheduler thread. Once the drain's listeners
    /// have closed, a datagram goes to the abstract Unix socket `notify`.
    #[pyo3(signature = (signum, force = false, notify = None))]
    pub fn drain_signal_fd(
        &self,
        signum: u8,
        force: bool,
        notify: Option<String>,
    ) -> PyResult<i32> {
        use std::os::fd::IntoRawFd;

        self.rt
            .drain_signal_fd(signum, force, notify)
            .map(IntoRawFd::into_raw_fd)
            .map_err(|e| pyo3::exceptions::PyOSError::new_err(e.to_string()))
    }

    /// Signal all threads to stop (best effort). Joining them and writing out
    /// the request log can take a while, so other Python threads keep running.
    pub fn shutdown(&self, py: Python<'_>) {
        py.detach(|| self.rt.request_shutdown());
    }
}

impl Server {
    /// [`Server::start`] with a model package's extensions, the boot of the
    /// package's own server class: `http_layer` wraps the HTTP app (see
    /// [`HttpLayer`]), `generate_hook` adds the package's keys to native
    /// `/generate` frames (see [`GenerateHook`]), `generate_body_hook` checks
    /// or edits native `/generate` bodies before they are decoded (see
    /// [`GenerateBodyHook`]), `generate_validator` refuses generations from
    /// every ingress (see [`GenerateValidator`]), `abort_hook` is told of
    /// every abort that names live requests (see [`AbortHook`]), and
    /// `server_info_state_keys` names the package scheduler's own
    /// `internal_state` fields, which `/server_info` reports as the scheduler
    /// set them; a name it already reports, or one given twice, fails the
    /// start. `auth_levels` are the package's own declarations of a route's
    /// auth level, by the route's path: a declared level wins over the
    /// route's entry in `auth_levels.json`, as a level that the package
    /// writes to Python's `AUTH_LEVELS` at install does on the Python server.
    /// `keep_received_body` has native `/generate` keep the bodies the MM
    /// processor asks for (see [`MmProcessor::keeps_received_body`]); off, it
    /// costs nothing. `client_identity_extractor` reads the identities of the
    /// `--ssl-port` listener's clients (see [`ClientIdentityExtractor`]);
    /// `None` reads their URI SANs ([`UriSanIdentities`]).
    #[allow(clippy::too_many_arguments)]
    pub fn start_with_extensions(
        mut server_args: ServerArgs,
        port_offset: Option<u16>,
        to_scheduler_cap: usize,
        from_scheduler_cap: usize,
        stage_channel_cap: usize,
        cores: Option<Vec<usize>>,
        http_layer: Option<HttpLayer>,
        generate_hook: Option<Arc<dyn GenerateHook>>,
        generate_body_hook: Option<Arc<dyn GenerateBodyHook>>,
        generate_validator: Option<Arc<dyn GenerateValidator>>,
        abort_hook: Option<Arc<dyn AbortHook>>,
        server_info_state_keys: Vec<String>,
        auth_levels: std::collections::HashMap<String, AuthLevel>,
        keep_received_body: bool,
        client_identity_extractor: Option<Arc<dyn ClientIdentityExtractor>>,
    ) -> PyResult<Self> {
        server_args.api_keys.declared_levels = auth_levels;
        let schema_validator = Some(Python::attach(python_schema_validator)?);
        // `server_args` already arrived typed (pyo3 rejected any missing/extra/
        // mistyped field when Python constructed it); only value checks remain.
        server_args
            .validate()
            .map_err(|e| value_error("server_args", e))?;
        // The host and base port come from `server_args`; DP ranks only supply
        // their offset so this boundary has one source of truth for the address.
        let http_addr = listen_addr(&server_args, port_offset)
            .map_err(|e| value_error("bad listen address", e))?;
        let grpc_addr = grpc_listen_addr(&server_args, port_offset)
            .map_err(|e| value_error("bad gRPC listen address", e))?;
        let tls_addr = tls_listen_addr(&server_args, port_offset)
            .map_err(|e| value_error("bad TLS listen address", e))?;
        let server_args = advertise_listener_ports(server_args, http_addr, grpc_addr);

        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr,
                tls_addr,
                grpc_addr,
                http_api_worker_num: server_args.http_api_worker_num(),
                to_scheduler_cap,
                from_scheduler_cap,
                stage_channel_cap,
                cores,
                metrics_listener: crate::message::config::should_mount_metrics_listener(
                    port_offset,
                    server_args.metrics.as_ref(),
                ),
                ..Default::default()
            },
            server_args: std::sync::Arc::new(server_args),
            generate_hook,
            generate_body_hook,
            generate_validator,
            abort_hook,
            server_info_state_keys,
            keep_received_body,
            client_identity_extractor,
            schema_validator,
        };
        let rt =
            runtime::start(cfg, http_layer).map_err(|e| value_error("runtime start failed", e))?;
        Ok(Self { rt })
    }

    /// The generation requests this listener pushed to its scheduler and the
    /// ones it accepted and has not pushed yet (in media fetch,
    /// preprocessing or tokenization), which `/v1/loads` reports.
    pub fn pushed_counters(&self) -> Arc<PushedCounters> {
        self.rt.pushed.clone()
    }

    /// Ends the scheduler's parked wait for requests (`wait_request`), for an
    /// embedding package that queues its own work for the scheduler outside
    /// the request ring.
    pub fn scheduler_waker(&self) -> SchedulerWaker {
        self.rt.to_scheduler_rx.waker()
    }

    /// Start the shared worker pool with a processor supplied by an external
    /// model package. The default Python API retains the built-in Qwen path.
    /// `feature_shm` is the package's own `_use_feature_shm` answer: place
    /// feature tensors in POSIX shm for the TP broadcast.
    pub fn start_mm_workers_with_processor(
        &self,
        processor: Arc<dyn MmProcessor>,
        workers: usize,
        feature_shm: bool,
    ) {
        self.rt
            .start_mm_workers_with_processor(processor, workers, feature_shm);
    }

    /// Hand one already-framed message to the ring. Shared by every push path —
    /// they differ solely in how the frame is built. `false` only on shutdown.
    #[inline]
    fn push_frame(&self, py: Python<'_>, frame: bytes::Bytes) -> bool {
        match self.rt.from_scheduler_tx.try_push(frame) {
            Ok(()) => true,
            // Consumer gone (shutdown): the frame is unavoidably lost.
            Err(None) => false,
            // Full: the scheduler must block here so backpressure reaches it.
            Err(Some(frame)) => py.detach(|| self.rt.from_scheduler_tx.push(frame)),
        }
    }
}

/// Register all Python boundary types used by [`Server`]. External
/// model-package modules call this before exposing their wrapper server.
pub fn register_boundary_types(m: &Bound<'_, PyModule>) -> PyResult<()> {
    logging::init_tracing();
    m.add_class::<DisaggregationMode>()?;
    m.add_class::<DefaultSamplingParams>()?;
    m.add_class::<ModelConfig>()?;
    m.add_class::<MetricsConfig>()?;
    m.add_class::<Http2Config>()?;
    m.add_class::<TlsConfig>()?;
    m.add_class::<TlsClientAuth>()?;
    m.add_class::<PlaintextListenerRoutes>()?;
    m.add_class::<RequestLogConfig>()?;
    m.add_class::<RuntimeLoggingConfig>()?;
    m.add_class::<RequestDump>()?;
    m.add_class::<ServerArgs>()?;
    m.add_class::<MmFamily>()?;
    m.add_class::<MmResample>()?;
    m.add_class::<MmSpec>()?;
    m.add_class::<MmVideoSpec>()?;
    m.add_class::<IngressRequest>()?;
    m.add_class::<ShmBuffer>()?;
    Ok(())
}

#[pymodule]
fn _server(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<Server>()?;
    register_boundary_types(m)?;
    Ok(())
}

#[cfg(test)]
mod shm_buffer_tests {
    use super::ShmBuffer;
    use crate::utils::shm::{ShmSegment, shm_path, unique_name};

    fn buffer() -> (ShmBuffer, String) {
        let name = unique_name("test");
        let segment = ShmSegment::create(name.clone(), &[1, 2, 3, 4]).unwrap();
        (ShmBuffer::new(segment, "float32", vec![1]), name)
    }

    /// Neither `release` nor `discard` (the header never decoded): dropping
    /// the handle unlinks, so a rejected request cannot leak its segment.
    #[test]
    fn drop_without_admission_unlinks() {
        let (buffer, name) = buffer();
        assert_eq!(buffer.name, name);
        assert!(buffer.owns_segment());
        drop(buffer);
        assert!(!shm_path(&name).exists());
    }

    /// `release` moves the unlink duty to Python: the segment must outlive the
    /// handle so the TP receivers can still open it.
    #[test]
    fn release_keeps_the_segment_for_python() {
        let (mut buffer, name) = buffer();
        buffer.release();
        assert!(!buffer.owns_segment());
        buffer.discard(); // no-op after release
        drop(buffer);
        assert!(shm_path(&name).exists(), "released: Python unlinks later");
        let _ = rustix::shm::unlink(format!("/{name}"));
    }

    /// `discard` unlinks at once (a rejected request), and is idempotent.
    #[test]
    fn discard_unlinks_immediately() {
        let (mut buffer, name) = buffer();
        buffer.discard();
        assert!(!shm_path(&name).exists());
        buffer.discard();
        drop(buffer);
    }
}
