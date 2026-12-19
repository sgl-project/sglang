//! Native ingress for a selected E replica. The Python loop owns the existing
//! encoder runtime, GPU workers and transfer state; only request control crosses
//! this boundary. The HTTP receive-registration route stays on the same replica.

use std::{
    io,
    net::ToSocketAddrs,
    sync::{Arc, mpsc},
    thread,
};

use pyo3::{
    exceptions::{PyRuntimeError, PyValueError},
    prelude::*,
    types::PyList,
};
use sglang_api_types::api::v1::{
    EncodeRequest, EncodeResponse,
    encoder_service_server::{EncoderService, EncoderServiceServer},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};
use tonic::service::interceptor::InterceptedService;
use tonic::{Code, Request, Response, Status};

use crate::utils::sock::bind_tcp_listener;

const MIB: usize = 1024 * 1024;
const HANDOFF_BUDGET_EXHAUSTED: &str = "encoder handoff budget exhausted";
const MISSING_PART_INPUT: &str = "rid and nonempty media sources are required";

#[pyclass]
struct EncodePart {
    #[pyo3(get)]
    rid: String,
    #[pyo3(get)]
    modality: String,
    #[pyo3(get)]
    num_parts: u32,
    #[pyo3(get)]
    part_idx: u32,
    sources: Vec<String>,
    pending: Option<OwnedSemaphorePermit>,
}

#[pymethods]
impl EncodePart {
    fn take_sources<'py>(&mut self, py: Python<'py>) -> PyResult<Bound<'py, PyList>> {
        // Consume the Rust source buffers before releasing their budget.
        let sources = PyList::new(py, std::mem::take(&mut self.sources));
        drop(self.pending.take());
        sources
    }
}

#[pyclass]
struct Completion(Option<oneshot::Sender<Result<(), Status>>>);

#[pymethods]
impl Completion {
    fn finish(&mut self, status: u16, message: String) {
        let Some(tx) = self.0.take() else { return };
        let result = match status {
            200 => Ok(()),
            code => {
                let code = match code {
                    400 | 422 => Code::InvalidArgument,
                    408 | 504 => Code::DeadlineExceeded,
                    409 => Code::AlreadyExists,
                    413 | 429 => Code::ResourceExhausted,
                    502 | 503 => Code::Unavailable,
                    _ => Code::Internal,
                };
                Err(Status::new(code, message))
            }
        };
        let _ = tx.send(result);
    }
}

struct Encoder {
    submit: mpsc::Sender<(EncodePart, Completion)>,
    pending: Arc<Semaphore>,
    pending_mib: u32,
}

#[tonic::async_trait]
impl EncoderService for Encoder {
    async fn encode(
        &self,
        req: Request<EncodeRequest>,
    ) -> Result<Response<EncodeResponse>, Status> {
        let req = req.into_inner();
        let count = req.num_parts.unwrap_or(1);
        let media = req
            .media
            .ok_or_else(|| Status::invalid_argument("media is required"))?;
        if !matches!(media.modality.as_str(), "image" | "video" | "audio") {
            return Err(Status::invalid_argument(
                "media.modality must be image, video, or audio",
            ));
        }
        if req.part_idx >= count {
            return Err(Status::invalid_argument(
                "part_idx must be less than num_parts",
            ));
        }
        if req.rid.is_empty() || media.sources.is_empty() {
            return Err(Status::invalid_argument(MISSING_PART_INPUT));
        }
        // Bound decoded media waiting for Python. Charge at least one unit per
        // part to bound the queue even when sources are short URLs.
        let mut bytes = req.rid.capacity()
            + media.modality.capacity()
            + media.sources.capacity() * std::mem::size_of::<String>();
        for source in &media.sources {
            if source.is_empty() {
                return Err(Status::invalid_argument(MISSING_PART_INPUT));
            }
            bytes += source.capacity();
        }
        let units = bytes.div_ceil(MIB).max(1);
        if units > self.pending_mib as usize {
            return Err(Status::invalid_argument(format!(
                "encoder media part exceeds the {} MiB handoff budget",
                self.pending_mib
            )));
        }
        let pending = self
            .pending
            .clone()
            .try_acquire_many_owned(units as u32)
            .map_err(|_| Status::resource_exhausted(HANDOFF_BUDGET_EXHAUSTED))?;
        let part = EncodePart {
            rid: req.rid,
            modality: media.modality,
            num_parts: count,
            part_idx: req.part_idx,
            sources: media.sources,
            pending: Some(pending),
        };
        let (tx, rx) = oneshot::channel();
        self.submit
            .send((part, Completion(Some(tx))))
            .map_err(|_| Status::unavailable("encoder submission thread stopped"))?;
        rx.await
            .map_err(|_| Status::unavailable("encoder stopped"))??;
        Ok(Response::new(EncodeResponse {}))
    }
}

#[pyclass]
pub(crate) struct EncoderGrpcListener {
    shutdown: Option<oneshot::Sender<()>>,
    thread: Option<thread::JoinHandle<()>>,
    #[pyo3(get)]
    port: u16,
}

#[pymethods]
impl EncoderGrpcListener {
    #[new]
    fn new(
        address: &str,
        submit: Py<PyAny>,
        pending_mib: u32,
        max_concurrent_streams: u32,
    ) -> PyResult<Self> {
        if !(1..=Semaphore::MAX_PERMITS).contains(&(pending_mib as usize)) {
            return Err(PyValueError::new_err(
                "SGLANG_ENCODER_GRPC_HANDOFF_BUDGET_MB must be a positive encoder handoff budget",
            ));
        }
        if max_concurrent_streams == 0 {
            return Err(PyValueError::new_err(
                "SGLANG_ENCODER_GRPC_MAX_CONCURRENT_STREAMS must be positive",
            ));
        }
        let mut listener = Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            "no encoder bind address",
        ));
        for addr in address.to_socket_addrs()? {
            listener = bind_tcp_listener(addr);
            if listener.is_ok() {
                break;
            }
        }
        let listener = listener?;
        let port = listener.local_addr()?.port();
        let runtime = tokio::runtime::Builder::new_current_thread()
            .enable_all()
            .build()?;
        let listener = {
            let _entered = runtime.enter();
            tokio::net::TcpListener::from_std(listener)?
        };
        let (tx, mut rx) = oneshot::channel();
        let (submit_tx, submit_rx) = mpsc::channel();
        let submit_thread = thread::Builder::new()
            .name("encoder-grpc-submit".into())
            .spawn(move || {
                while let Ok(first) = submit_rx.recv() {
                    let mut batch = vec![first];
                    batch.extend(submit_rx.try_iter());
                    // One GIL acquisition and one wakeup of the Python loop
                    // for all parts waiting in the submission queue.
                    if let Err(error) = Python::attach(|py| submit.call1(py, (batch,)).map(|_| ()))
                    {
                        tracing::warn!(%error, "encoder gRPC submission failed");
                    }
                }
            })?;
        let thread = thread::Builder::new()
            .name("encoder-grpc".into())
            .spawn(move || {
                runtime.block_on(async move {
                    let limit = super::app::max_message_size();
                    let pending = Arc::new(Semaphore::new(pending_mib as usize));
                    let service = EncoderServiceServer::new(Encoder {
                        submit: submit_tx,
                        pending: pending.clone(),
                        pending_mib,
                    })
                    .max_decoding_message_size(limit)
                    .max_encoding_message_size(limit);
                    let service = InterceptedService::new(service, move |request: Request<()>| {
                        // The charge is unknown at this point. A free unit can
                        // still admit a small part even if a larger one failed.
                        if pending.available_permits() == 0 {
                            return Err(Status::resource_exhausted(HANDOFF_BUDGET_EXHAUSTED));
                        }
                        Ok(request)
                    });
                    let (closed_tx, closed_rx) = oneshot::channel();
                    let incoming = async_stream::stream! {
                        loop {
                            let accepted = tokio::select! {
                                biased;
                                _ = &mut rx => break,
                                accepted = listener.accept() => accepted,
                            };
                            yield accepted.map(|(socket, _)| socket);
                        }
                        // tonic keeps the incoming stream until all active RPCs
                        // drain. Release its socket before starting that drain.
                        drop(listener);
                        let _ = closed_tx.send(());
                    };
                    if let Err(error) = tonic::transport::Server::builder()
                        .max_concurrent_streams(Some(max_concurrent_streams))
                        .add_service(service)
                        .serve_with_incoming_shutdown(incoming, async {
                            let _ = closed_rx.await;
                        })
                        .await
                    {
                        tracing::error!(%error, "encoder gRPC service exited");
                    }
                });
                // A disconnected connection can leave request tasks queued in
                // this runtime. Drop their senders before joining the worker.
                drop(runtime);
                if submit_thread.join().is_err() {
                    tracing::error!("encoder gRPC submission thread panicked");
                }
            })?;
        Ok(Self {
            shutdown: Some(tx),
            thread: Some(thread),
            port,
        })
    }

    fn close(&mut self, py: Python<'_>) -> PyResult<()> {
        self.shutdown.take();
        if let Some(thread) = self.thread.take() {
            py.detach(move || thread.join())
                .map_err(|_| PyRuntimeError::new_err("encoder gRPC thread panicked"))?;
        }
        Ok(())
    }
}
