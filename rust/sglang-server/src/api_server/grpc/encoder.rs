//! Native ingress for a selected E replica. The Python loop owns the existing
//! encoder runtime, GPU workers and transfer state; only request control crosses
//! this boundary. The HTTP receive-registration route stays on the same replica.

use std::{io, net::ToSocketAddrs, sync::Arc, thread};

use pyo3::{exceptions::PyRuntimeError, prelude::*};
use sglang_api_types::api::v1::{
    EncodeRequest, EncodeResponse,
    encoder_service_server::{EncoderService, EncoderServiceServer},
};
use tokio::sync::{OwnedSemaphorePermit, Semaphore, oneshot};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Code, Request, Response, Status};

use crate::utils::sock::bind_tcp_listener;

const MAX_PENDING_HANDOFFS: usize = 32;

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
    fn take_sources(&mut self) -> Vec<String> {
        drop(self.pending.take());
        std::mem::take(&mut self.sources)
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
    submit: Arc<Py<PyAny>>,
    pending: Arc<Semaphore>,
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
        if req.rid.is_empty()
            || media.sources.is_empty()
            || media.sources.iter().any(String::is_empty)
        {
            return Err(Status::invalid_argument(
                "rid and nonempty media sources are required",
            ));
        }
        if req.part_idx >= count {
            return Err(Status::invalid_argument(
                "part_idx must be less than num_parts",
            ));
        }
        // Keep pending inputs bounded while the single submission thread waits
        // for Python. The reactor can keep serving other connections.
        let pending = self
            .pending
            .clone()
            .try_acquire_owned()
            .map_err(|_| Status::resource_exhausted("too many pending encoder requests"))?;
        let part = EncodePart {
            rid: req.rid,
            modality: media.modality,
            num_parts: count,
            part_idx: req.part_idx,
            sources: media.sources,
            pending: Some(pending),
        };
        let (tx, rx) = oneshot::channel();
        let submit = self.submit.clone();
        tokio::task::spawn_blocking(move || {
            Python::attach(|py| submit.call1(py, (part, Completion(Some(tx)))).map(|_| ()))
                .map_err(|e| Status::unavailable(format!("encoder loop unavailable: {e}")))
        })
        .await
        .map_err(|_| Status::internal("encoder submission task failed"))??;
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
    fn new(address: &str, submit: Py<PyAny>) -> PyResult<Self> {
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
            .max_blocking_threads(1)
            .enable_all()
            .build()?;
        let listener = {
            let _entered = runtime.enter();
            tokio::net::TcpListener::from_std(listener)?
        };
        let (tx, rx) = oneshot::channel();
        let thread = thread::Builder::new()
            .name("encoder-grpc".into())
            .spawn(move || {
                runtime.block_on(async move {
                    let limit = super::app::max_message_size();
                    let service = EncoderServiceServer::new(Encoder {
                        submit: Arc::new(submit),
                        pending: Arc::new(Semaphore::new(MAX_PENDING_HANDOFFS)),
                    })
                    .max_decoding_message_size(limit)
                    .max_encoding_message_size(limit);
                    if let Err(error) = tonic::transport::Server::builder()
                        .add_service(service)
                        .serve_with_incoming_shutdown(TcpListenerStream::new(listener), async {
                            let _ = rx.await;
                        })
                        .await
                    {
                        tracing::error!(%error, "encoder gRPC service exited");
                    }
                });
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
