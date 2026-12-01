// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Native gRPC: each RPC is routed like its HTTP route and sent to the
//! engine's own RPC.

use crate::common::cache_aware_fixture;
use crate::common::mock_worker::MockWorker;
use axum::body::Body;
use axum::http::{Request as HttpRequest, Response as HttpResponse};
use futures::future::{ready, BoxFuture, Ready};
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{json, Value};
use sgl_router::config::PolicyKind;
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::policies_reorg::factory::build_resolver;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::state::kv_events::KvEventIndex;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{DecodeGate, EngineProfile, WireProtocol, WorkerRegistry};
use sglang_runtime_v1_types as proto;
use sglang_runtime_v1_types::sglang_service_client::SglangServiceClient;
use std::collections::HashMap;
use std::sync::{Arc, Mutex};
use std::task::{Context, Poll};
use std::time::{Duration, Instant};
use tokio_stream::wrappers::TcpListenerStream;
use tonic::body::Body as GrpcBody;
use tonic::server::{Grpc, NamedService, ServerStreamingService, UnaryService};
use tonic::transport::Channel;
use tonic::{Code, Status};
use tonic_prost::ProstCodec;
use tower::ServiceExt;

type Replies<T> = BoxStream<'static, Result<T, Status>>;
type Handler =
    Arc<dyn Fn(HttpRequest<GrpcBody>) -> BoxFuture<'static, HttpResponse<GrpcBody>> + Send + Sync>;

/// An engine serving the RPCs it is given, by method name.
#[derive(Clone, Default)]
struct MockEngine(HashMap<&'static str, Handler>);

/// Adapts a closure to a tonic service; records nothing itself.
struct Svc<F>(Arc<F>);

impl<Req, Rep, F> ServerStreamingService<Req> for Svc<F>
where
    F: Fn(Req) -> Replies<Rep> + Send + Sync + 'static,
    Rep: Send + 'static,
{
    type Response = Rep;
    type ResponseStream = Replies<Rep>;
    type Future = Ready<Result<tonic::Response<Replies<Rep>>, Status>>;

    fn call(&mut self, request: tonic::Request<Req>) -> Self::Future {
        ready(Ok(tonic::Response::new((self.0)(request.into_inner()))))
    }
}

struct Unary<F>(Arc<F>);

impl<Req, Rep, F> UnaryService<Req> for Unary<F>
where
    F: Fn(Req) -> Rep + Send + Sync + 'static,
{
    type Response = Rep;
    type Future = Ready<Result<tonic::Response<Rep>, Status>>;

    fn call(&mut self, request: tonic::Request<Req>) -> Self::Future {
        ready(Ok(tonic::Response::new((self.0)(request.into_inner()))))
    }
}

impl MockEngine {
    fn stream<Req, Rep>(
        mut self,
        method: &'static str,
        reply: impl Fn(Req) -> Replies<Rep> + Send + Sync + 'static,
    ) -> Self
    where
        Req: prost::Message + Default + Send + 'static,
        Rep: prost::Message + Send + 'static,
    {
        let reply = Arc::new(reply);
        let handler: Handler = Arc::new(move |request| {
            let svc = Svc(Arc::clone(&reply));
            Box::pin(async move {
                let codec = ProstCodec::<Rep, Req>::default();
                Grpc::new(codec).server_streaming(svc, request).await
            })
        });
        self.0.insert(method, handler);
        self
    }

    fn unary<Req, Rep>(
        mut self,
        method: &'static str,
        reply: impl Fn(Req) -> Rep + Send + Sync + 'static,
    ) -> Self
    where
        Req: prost::Message + Default + Send + 'static,
        Rep: prost::Message + Send + 'static,
    {
        let reply = Arc::new(reply);
        let handler: Handler = Arc::new(move |request| {
            let svc = Unary(Arc::clone(&reply));
            Box::pin(async move {
                let codec = ProstCodec::<Rep, Req>::default();
                Grpc::new(codec).unary(svc, request).await
            })
        });
        self.0.insert(method, handler);
        self
    }

    /// Serve on 127.0.0.1 and return the port.
    async fn start(self) -> u16 {
        let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
        let port = listener.local_addr().unwrap().port();
        let server = tonic::transport::Server::builder().add_service(self);
        tokio::spawn(server.serve_with_incoming(TcpListenerStream::new(listener)));
        port
    }
}

impl NamedService for MockEngine {
    const NAME: &'static str = "sglang.runtime.v1.SglangService";
}

impl tower::Service<HttpRequest<GrpcBody>> for MockEngine {
    type Response = HttpResponse<GrpcBody>;
    type Error = std::convert::Infallible;
    type Future = BoxFuture<'static, Result<Self::Response, Self::Error>>;

    fn poll_ready(&mut self, _: &mut Context<'_>) -> Poll<Result<(), Self::Error>> {
        Poll::Ready(Ok(()))
    }

    fn call(&mut self, request: HttpRequest<GrpcBody>) -> Self::Future {
        let method = request.uri().path().rsplit('/').next().unwrap_or_default();
        let handler = Arc::clone(&self.0[method]);
        Box::pin(async move { Ok(handler(request).await) })
    }
}

/// Requests an engine saw, polled because a PD prefill is sent in the background.
struct Seen<T>(Arc<Mutex<Vec<T>>>);

impl<T: Clone> Seen<T> {
    fn new() -> Self {
        Self(Default::default())
    }

    fn record(&self) -> impl Fn(T) + Send + Sync + 'static
    where
        T: Send + 'static,
    {
        let seen = Arc::clone(&self.0);
        move |request| seen.lock().unwrap().push(request)
    }

    async fn last(&self) -> T {
        for _ in 0..200 {
            if let Some(request) = self.0.lock().unwrap().last() {
                return request.clone();
            }
            tokio::time::sleep(Duration::from_millis(10)).await;
        }
        panic!("the engine saw no request");
    }
}

fn chunk(json: &str, finished: bool, status_code: Option<i32>) -> proto::OpenAiStreamChunk {
    proto::OpenAiStreamChunk {
        json_chunk: json.as_bytes().to_vec(),
        finished,
        status_code,
    }
}

/// An OpenAI streaming RPC that records each request and replays `chunks`.
fn openai_rpc(
    seen: &Seen<proto::OpenAiRequest>,
    chunks: Vec<proto::OpenAiStreamChunk>,
) -> impl Fn(proto::OpenAiRequest) -> Replies<proto::OpenAiStreamChunk> + Send + Sync + 'static {
    let record = seen.record();
    move |request| {
        record(request);
        stream::iter(chunks.clone().into_iter().map(Ok)).boxed()
    }
}

fn body_of(request: &proto::OpenAiRequest) -> Value {
    serde_json::from_slice(&request.json_body).unwrap()
}

fn chat(stream: bool) -> Vec<u8> {
    serde_json::to_vec(&json!({
        "model": "tiny",
        "messages": [{"role": "user", "content": "hi"}],
        "stream": stream,
    }))
    .unwrap()
}

fn openai(body: Vec<u8>) -> proto::OpenAiRequest {
    proto::OpenAiRequest {
        json_body: body,
        trace_headers: Default::default(),
    }
}

/// A round-robin router over `(mode, url, engine gRPC port)` workers.
fn router_ctx(workers: &[(WorkerMode, &str, Option<u16>)]) -> Arc<AppContext> {
    router_ctx_with(workers, false, Proxy::new(Duration::from_secs(5)).unwrap())
}

/// [`router_ctx`] on the bucket-first (reorg) selection path when `reorg`.
fn router_ctx_with(
    workers: &[(WorkerMode, &str, Option<u16>)],
    reorg: bool,
    proxy: Proxy,
) -> Arc<AppContext> {
    let mut cfg = cache_aware_fixture::config();
    cfg.model.id = "tiny".into();
    cfg.model.policy = PolicyKind::RoundRobin;
    cfg.model.cache_aware = None;
    let registry = WorkerRegistry::default();
    for &(mode, url, grpc_port) in workers {
        let spec = WorkerSpec {
            id: WorkerId(url.into()),
            url: url.into(),
            mode,
            model_ids: vec![ModelId("tiny".into())],
            bootstrap_port: (mode == WorkerMode::Prefill).then_some(8998),
            ..Default::default()
        };
        let profile = EngineProfile {
            openai: None,
            protocol: WireProtocol::default(),
            dp_ranks: 1,
            grpc_port,
            supports_inline_system: false,
            supernode_domain: None,
        };
        registry
            .add_with_cb(spec, Some(Default::default()), profile)
            .unwrap();
    }
    if reorg {
        cfg.model.policy = PolicyKind::PowerOfTwo;
    }
    let mut ctx = AppContext::new(
        cfg.clone(),
        Arc::new(TokenizerRegistry::load_from_config(&cfg).unwrap()),
        Arc::new(proxy),
        Arc::new(registry),
        Arc::new(build_registry_with_defaults(&cfg).unwrap()),
    );
    if reorg {
        let (resolver, _) = build_resolver(&cfg.model, &KvEventIndex::new(), None).unwrap();
        ctx.chat_routing = ChatRouting::Reorg([(ModelId("tiny".into()), resolver)].into());
    }
    Arc::new(ctx)
}

async fn serve_grpc(ctx: Arc<AppContext>) -> SglangServiceClient<Channel> {
    let listener = tokio::net::TcpListener::bind("127.0.0.1:0").await.unwrap();
    let addr = listener.local_addr().unwrap();
    let shutdown = std::future::pending();
    tokio::spawn(sgl_router::server::grpc::serve(listener, ctx, shutdown));
    SglangServiceClient::connect(format!("http://{addr}"))
        .await
        .unwrap()
}

async fn collect<T>(
    replies: Result<tonic::Response<tonic::Streaming<T>>, Status>,
) -> Result<Vec<T>, Status> {
    replies?
        .into_inner()
        .collect::<Vec<_>>()
        .await
        .into_iter()
        .collect()
}

fn without_rid(mut body: Value) -> Value {
    assert!(body["rid"].is_string(), "the router mints an engine rid");
    body.as_object_mut().unwrap().remove("rid");
    body
}

/// One chunk, then nothing until the call is dropped; `dropped` hears about it.
fn stalled_after_one_chunk(
    dropped: tokio::sync::mpsc::UnboundedSender<()>,
) -> Replies<proto::OpenAiStreamChunk> {
    struct Dropped(tokio::sync::mpsc::UnboundedSender<()>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let guard = Dropped(dropped);
    stream::iter([Ok(chunk("{}", false, None))])
        .chain(stream::pending())
        .map(move |item| {
            let _ = &guard;
            item
        })
        .boxed()
}

#[tokio::test]
async fn openai_rpcs_send_the_http_body_and_relay_chunks_unchanged() {
    let http = MockWorker::start(vec![]).await;
    let reply = vec![chunk(r#"{"object":"error"}"#, true, Some(400))];
    let (chats, completions) = (Seen::new(), Seen::new());
    let port = MockEngine::default()
        .stream("ChatComplete", openai_rpc(&chats, reply.clone()))
        .stream("Complete", openai_rpc(&completions, reply.clone()))
        .start()
        .await;
    let ctx = router_ctx(&[(WorkerMode::Plain, &http.url, Some(port))]);
    let request = HttpRequest::post("/v1/chat/completions")
        .header("content-type", "application/json")
        .body(Body::from(chat(false)))
        .unwrap();
    build_router(Arc::clone(&ctx))
        .oneshot(request)
        .await
        .unwrap();
    let mut client = serve_grpc(ctx).await;

    let chunks = collect(client.chat_complete(openai(chat(false))).await).await;
    assert_eq!(chunks.unwrap(), reply);
    assert_eq!(
        without_rid(body_of(&chats.last().await)),
        without_rid(http.captured_json().await)
    );

    let prompt = json!({"model": "tiny", "prompt": "hi", "max_tokens": 4});
    let chunks = collect(client.complete(openai(prompt.to_string().into())).await).await;
    assert_eq!(chunks.unwrap(), reply);
    let sent = without_rid(body_of(&completions.last().await));
    assert_eq!(sent, prompt, "the prompt is forwarded as sent");
}

#[tokio::test]
async fn retries_failures_before_a_response_on_another_worker() {
    for status_code in [None, Some(429), Some(503)] {
        let failed = MockEngine::default()
            .stream("ChatComplete", move |_: proto::OpenAiRequest| {
                let reply = match status_code {
                    Some(code) => Ok(chunk("{}", true, Some(code))),
                    None => Err(Status::unavailable("engine unavailable")),
                };
                stream::iter([reply]).boxed()
            })
            .unary("Abort", |_: proto::AbortRequest| {
                proto::AbortResponse::default()
            })
            .start()
            .await;
        let reply = vec![chunk("{\"ok\":true}", true, Some(200))];
        let healthy = MockEngine::default()
            .stream("ChatComplete", openai_rpc(&Seen::new(), reply.clone()))
            .start()
            .await;
        for max_attempts in [1, 2] {
            for streaming in [false, true] {
                let mut ctx = router_ctx(&[
                    (WorkerMode::Plain, "http://127.0.0.1:1", Some(failed)),
                    (WorkerMode::Plain, "http://127.0.0.1:2", Some(healthy)),
                ]);
                Arc::get_mut(&mut ctx).unwrap().config.proxy.max_attempts =
                    std::num::NonZeroU32::new(max_attempts).unwrap();
                let mut client = serve_grpc(Arc::clone(&ctx)).await;
                let mut successes = 0;
                for _ in 0..2 {
                    let result = collect(client.chat_complete(openai(chat(streaming))).await).await;
                    successes += usize::from(result.is_ok_and(|chunks| chunks == reply));
                }
                assert_eq!(successes, max_attempts as usize);
            }
        }
    }
}

#[tokio::test]
async fn pd_legs_share_one_bootstrap_room() {
    let done = vec![chunk("", true, None)];
    let generated = || {
        let reply = proto::GenerateResponse {
            output_ids: vec![7],
            finished: true,
            ..Default::default()
        };
        stream::iter([Ok(reply)]).boxed()
    };
    let engine = |chats: &Seen<_>, generates: &Seen<proto::GenerateRequest>| {
        let record = generates.record();
        MockEngine::default()
            .stream("ChatComplete", openai_rpc(chats, done.clone()))
            .stream("Generate", move |request| {
                record(request);
                generated()
            })
    };
    let (prefill_chats, prefill_generates) = (Seen::new(), Seen::new());
    let (decode_chats, decode_generates) = (Seen::new(), Seen::new());
    let prefill = engine(&prefill_chats, &prefill_generates).start().await;
    let decode = engine(&decode_chats, &decode_generates).start().await;
    // Legacy policies, then the reorg bucket path.
    for reorg in [false, true] {
        let workers = [
            (WorkerMode::Prefill, "http://127.0.0.1:1", Some(prefill)),
            (WorkerMode::Decode, "http://127.0.0.1:2", Some(decode)),
        ];
        let mut client = serve_grpc(router_ctx_with(
            &workers,
            reorg,
            Proxy::new(Duration::from_secs(5)).unwrap(),
        ))
        .await;

        collect(client.chat_complete(openai(chat(true))).await)
            .await
            .unwrap();
        let (p, d) = (
            body_of(&prefill_chats.last().await),
            body_of(&decode_chats.last().await),
        );
        assert!(p["bootstrap_room"].is_u64());
        assert_eq!(p["bootstrap_room"], d["bootstrap_room"]);

        let request = proto::GenerateRequest {
            input_ids: vec![1, 2, 3],
            stream: Some(true),
            ..Default::default()
        };
        let replies = collect(client.generate(request).await).await.unwrap();
        assert_eq!(
            replies[0].output_ids,
            [7],
            "decode's reply reaches the client"
        );
        let (p, d) = (
            prefill_generates.last().await,
            decode_generates.last().await,
        );
        let room = p.disaggregated_params.as_ref().unwrap();
        assert_eq!(
            (room.bootstrap_host.as_str(), room.bootstrap_port),
            ("127.0.0.1", 8998)
        );
        assert_eq!(p.disaggregated_params, d.disaggregated_params);
        assert!(
            p.rid.is_some() && p.rid == d.rid,
            "both legs carry the router's rid"
        );
    }
}

#[tokio::test]
async fn decode_dispatch_limit_gates_decode_as_over_http() {
    let prefill = MockEngine::default()
        .stream("ChatComplete", |_: proto::OpenAiRequest| {
            stream::once(async {
                tokio::time::sleep(Duration::from_millis(800)).await;
                Ok(chunk("{}", true, None))
            })
            .boxed()
        })
        .start()
        .await;
    let reply = vec![chunk("{}", true, None)];
    let decode = MockEngine::default()
        .stream("ChatComplete", openai_rpc(&Seen::new(), reply))
        .start()
        .await;
    for (streaming, waits) in [(false, true), (true, false)] {
        let mut ctx = router_ctx(&[
            (WorkerMode::Prefill, "http://127.0.0.1:1", Some(prefill)),
            (WorkerMode::Decode, "http://127.0.0.1:2", Some(decode)),
        ]);
        Arc::get_mut(&mut ctx).unwrap().decode_gate = DecodeGate::new(std::num::NonZeroU32::new(1));
        let client = serve_grpc(ctx).await;
        let call = |mut client: SglangServiceClient<Channel>| async move {
            collect(client.chat_complete(openai(chat(streaming))).await)
                .await
                .unwrap()
        };
        let start = Instant::now();
        futures::future::join(call(client.clone()), call(client)).await;
        let waited = start.elapsed() >= Duration::from_millis(700);
        assert_eq!(waited, waits, "streaming={streaming}");
    }
}

#[tokio::test]
async fn typed_unary_rpc_returns_the_engine_reply() {
    let embeds = Seen::new();
    let record = embeds.record();
    let port = MockEngine::default()
        .unary("Embed", move |request: proto::EmbedRequest| {
            record(request);
            proto::EmbedResponse {
                embedding: vec![0.5],
                meta_info: Default::default(),
            }
        })
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        Some(port),
    )]))
    .await;

    let request = proto::EmbedRequest {
        input_ids: vec![4, 5],
        ..Default::default()
    };
    let mut request = tonic::Request::new(request);
    let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
    request
        .metadata_mut()
        .insert("traceparent", traceparent.parse().unwrap());
    let reply = client.embed(request).await.unwrap().into_inner();
    assert_eq!(reply.embedding, [0.5]);
    let sent = embeds.last().await;
    assert_eq!(sent.input_ids, [4, 5]);
    assert!(sent.rid.is_some(), "the router mints an engine rid");
    assert_eq!(
        sent.trace_headers["traceparent"], traceparent,
        "trace context reaches the engine"
    );
}

#[tokio::test]
async fn text_rpcs_reach_the_engine_as_router_tokens() {
    let (generates, embeds) = (Seen::new(), Seen::new());
    let (record_generate, record_embed) = (generates.record(), embeds.record());
    let port = MockEngine::default()
        .stream("Generate", move |request: proto::GenerateRequest| {
            record_generate(request);
            let reply = proto::GenerateResponse {
                text: Some("Paris".into()),
                finished: true,
                ..Default::default()
            };
            stream::iter([Ok(reply)]).boxed()
        })
        .unary("Embed", move |request: proto::EmbedRequest| {
            record_embed(request);
            proto::EmbedResponse {
                embedding: vec![0.5],
                meta_info: Default::default(),
            }
        })
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        Some(port),
    )]))
    .await;

    let request = proto::TextGenerateRequest {
        text: "hello world".into(),
        ..Default::default()
    };
    let replies = collect(client.text_generate(request).await).await.unwrap();
    assert_eq!(replies[0].text, "Paris");
    let sent = generates.last().await;
    assert!(!sent.input_ids.is_empty() && sent.return_text == Some(true));

    let request = proto::TextEmbedRequest {
        text: "hello world".into(),
        ..Default::default()
    };
    let reply = client.text_embed(request).await.unwrap().into_inner();
    assert_eq!(reply.embedding, [0.5]);
    assert_eq!(
        embeds.last().await.input_ids,
        sent.input_ids,
        "both tokenize alike"
    );
}

#[tokio::test]
async fn client_cancel_aborts_the_engine_request() {
    let (dropped_tx, mut dropped) = tokio::sync::mpsc::unbounded_channel();
    let (chats, aborts) = (Seen::new(), Seen::new());
    let (record_chat, record_abort) = (chats.record(), aborts.record());
    let port = MockEngine::default()
        .stream("ChatComplete", move |request| {
            record_chat(request);
            stalled_after_one_chunk(dropped_tx.clone())
        })
        .unary("Abort", move |request: proto::AbortRequest| {
            record_abort(request);
            proto::AbortResponse::default()
        })
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        Some(port),
    )]))
    .await;

    let mut stream = client
        .chat_complete(openai(chat(true)))
        .await
        .unwrap()
        .into_inner();
    assert!(stream.message().await.unwrap().is_some());
    drop(stream);

    tokio::time::timeout(Duration::from_secs(5), dropped.recv())
        .await
        .expect("the engine call outlived the client");
    // The engine's own abort on a dropped call targets another id, so the rid is aborted too.
    let rid = body_of(&chats.last().await)["rid"].clone();
    assert_eq!(aborts.last().await.rid, rid.as_str().unwrap());
}

#[tokio::test]
async fn stream_outcomes_reach_the_breaker_by_status() {
    let calls = Arc::new(Mutex::new(0));
    let counted = Arc::clone(&calls);
    let port = MockEngine::default()
        .stream("ChatComplete", move |_: proto::OpenAiRequest| {
            let mut calls = counted.lock().unwrap();
            *calls += 1;
            match *calls {
                // Backpressure ends three streams; it must not open the breaker.
                1..=3 => stream::iter([
                    Ok(chunk("{}", false, None)),
                    Err(Status::resource_exhausted("queue full")),
                ])
                .boxed(),
                // A rejected request is one finished chunk with its status; faults
                // count (502 — a 500 is a per-request engine error, neutral).
                _ => stream::iter([Ok(chunk(r#"{"object":"error"}"#, true, Some(502)))]).boxed(),
            }
        })
        .start()
        .await;
    let ctx = router_ctx(&[(WorkerMode::Plain, "http://127.0.0.1:1", Some(port))]);
    let mut client = serve_grpc(Arc::clone(&ctx)).await;
    let breaker_state = || {
        ctx.registry
            .get(&WorkerId("http://127.0.0.1:1".into()))
            .unwrap()
            .breaker
            .snapshot()
            .state_code
    };

    for _ in 0..3 {
        let result = collect(client.chat_complete(openai(chat(true))).await).await;
        assert_eq!(result.unwrap_err().code(), Code::ResourceExhausted);
    }
    assert_eq!(breaker_state(), 0, "backpressure leaves the breaker closed");
    for _ in 0..3 {
        let chunks = collect(client.chat_complete(openai(chat(true))).await)
            .await
            .unwrap();
        assert_eq!(chunks[0].status_code, Some(502));
    }
    // Checked on the breaker: with a single worker, the next request would
    // fail open to it (`WorkerRegistry::healthy_workers_for`).
    assert_eq!(breaker_state(), 1, "three 502s open the breaker");
    assert_eq!(*calls.lock().unwrap(), 6);
}

#[tokio::test]
async fn router_stream_failures_keep_their_error_code() {
    let (dropped_tx, _dropped) = tokio::sync::mpsc::unbounded_channel();
    let port = MockEngine::default()
        .stream("ChatComplete", move |_: proto::OpenAiRequest| {
            stalled_after_one_chunk(dropped_tx.clone())
        })
        .start()
        .await;
    // Both the request timeout and the stream idle timeout.
    let proxy = Proxy::new(Duration::from_millis(100))
        .unwrap()
        .with_stream_idle_timeout(Duration::from_millis(100));
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(port))];
    let mut client = serve_grpc(router_ctx_with(&workers, false, proxy)).await;

    for stream in [true, false] {
        let result = collect(client.chat_complete(openai(chat(stream))).await).await;
        let status = result.unwrap_err();
        assert_eq!(status.code(), Code::DeadlineExceeded, "stream={stream}");
        let code = status.metadata().get("x-router-error-code");
        assert_eq!(code.unwrap(), "upstream_timeout", "stream={stream}");
    }
}

#[tokio::test]
async fn errors_arrive_as_grpc_status() {
    let port = MockEngine::default()
        .stream("ChatComplete", |_: proto::OpenAiRequest| {
            stream::iter([
                Ok(chunk("{}", false, None)),
                Err(Status::internal("engine failed")),
            ])
            .boxed()
        })
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[
        (WorkerMode::Plain, "http://127.0.0.1:1", Some(port)),
        (WorkerMode::Plain, "http://127.0.0.1:2", None),
    ]))
    .await;

    let no_model = json!({"messages": []}).to_string();
    let status = client
        .chat_complete(openai(no_model.into()))
        .await
        .unwrap_err();
    assert_eq!(status.code(), Code::InvalidArgument);
    assert_eq!(
        status.metadata().get("x-router-error-code").unwrap(),
        "bad_request"
    );

    // Round robin reaches both workers: the engine fails mid-stream, the other has no gRPC port.
    let mut codes = Vec::new();
    for _ in 0..2 {
        let result = collect(client.chat_complete(openai(chat(true))).await).await;
        codes.push(result.unwrap_err().code());
    }
    codes.sort_by_key(|code| *code as i32);
    assert_eq!(codes, [Code::Internal, Code::Unavailable]);
}
