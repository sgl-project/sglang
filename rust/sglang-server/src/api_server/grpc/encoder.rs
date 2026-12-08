//! Native ingress for a selected E replica. The Python loop owns the existing
//! encoder runtime, GPU workers and transfer state; only request control crosses
//! this boundary. The HTTP receive-registration route stays on the same replica.

use std::{net::TcpListener, thread};

use pyo3::{exceptions::PyRuntimeError, prelude::*};
use sglang_api_types::api::v1::{
    EncodeRequest, EncodeResponse,
    encoder_service_server::{EncoderService, EncoderServiceServer},
};
use tokio::sync::oneshot;
use tokio_stream::wrappers::TcpListenerStream;
use tonic::{Code, Request, Response, Status};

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

struct Encoder(Py<PyAny>);

#[tonic::async_trait]
impl EncoderService for Encoder {
    async fn encode(
        &self,
        req: Request<EncodeRequest>,
    ) -> Result<Response<EncodeResponse>, Status> {
        let req = req.into_inner();
        let count = req.num_parts.unwrap_or(1);
        let (modality, sources) = match req.media {
            None => ("image".to_owned(), req.image_data),
            Some(media) if req.image_data.is_empty() => {
                if !matches!(media.modality.as_str(), "image" | "video" | "audio") {
                    return Err(Status::invalid_argument(
                        "media.modality must be image, video, or audio",
                    ));
                }
                (media.modality, media.sources)
            }
            Some(_) => return Err(Status::invalid_argument("set either image_data or media")),
        };
        if req.rid.is_empty() || sources.is_empty() || sources.iter().any(String::is_empty) {
            return Err(Status::invalid_argument(
                "rid and nonempty media sources are required",
            ));
        }
        if req.part_idx >= count {
            return Err(Status::invalid_argument(
                "part_idx must be less than num_parts",
            ));
        }
        let (tx, rx) = oneshot::channel();
        Python::attach(|py| {
            self.0.call1(
                py,
                (
                    req.rid,
                    modality,
                    sources,
                    count,
                    req.part_idx,
                    Completion(Some(tx)),
                ),
            )
        })
        .map_err(|e| Status::unavailable(format!("encoder loop unavailable: {e}")))?;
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
        let listener = TcpListener::bind(address)?;
        listener.set_nonblocking(true)?;
        let port = listener.local_addr()?.port();
        let runtime = tokio::runtime::Builder::new_current_thread()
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
                    let service = EncoderServiceServer::new(Encoder(submit))
                        .max_decoding_message_size(limit)
                        .max_encoding_message_size(limit);
                    let server = tonic::transport::Server::builder()
                        .add_service(service)
                        .serve_with_incoming(TcpListenerStream::new(listener));
                    tokio::select! {
                        _ = rx => {},
                        result = server => if let Err(error) = result {
                            tracing::error!(%error, "encoder gRPC service exited");
                        }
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
