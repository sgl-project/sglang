// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Native gRPC: each RPC is routed like its HTTP route and sent to the
//! engine's own RPC.

use crate::common::cache_aware_fixture::{self, openai_router, MODEL};
use crate::common::mock_worker::MockWorker;
use crate::common::streaming::{collect_body, parse_sse_data};
use axum::http::{Request as HttpRequest, Response as HttpResponse};
use futures::future::{ready, BoxFuture, Ready};
use futures::stream::{self, BoxStream, StreamExt};
use serde_json::{json, Value};
use sgl_router::config::{Cli, PolicyKind};
use sgl_router::discovery::{ModelId, WorkerId, WorkerMode, WorkerSpec};
use sgl_router::policies::factory::build_registry_with_defaults;
use sgl_router::policies_reorg::factory::build_resolver;
use sgl_router::proxy::Proxy;
use sgl_router::server::app::build_router;
use sgl_router::server::app_context::{AppContext, ChatRouting};
use sgl_router::server::routes::chat::Preprocessor;
use sgl_router::state::kv_events::KvEventIndex;
use sgl_router::tokenizer::TokenizerRegistry;
use sgl_router::workers::{DecodeGate, EngineProfile, WireProtocol, WorkerRegistry};
use sglang_api_types::api::v1::sglang_service_client::SglangServiceClient;
use sglang_api_types::api::v1::{
    self as proto, generate_stream_item, sampling_params_or_list, string_or_list, token_ids_or_list,
};
use sglang_processor::openai::OpenAiSettings;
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
use tonic_types::{ErrorDetails, StatusExt};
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
    F: Fn(tonic::Request<Req>) -> Replies<Rep> + Send + Sync + 'static,
    Rep: Send + 'static,
{
    type Response = Rep;
    type ResponseStream = Replies<Rep>;
    type Future = Ready<Result<tonic::Response<Replies<Rep>>, Status>>;

    fn call(&mut self, request: tonic::Request<Req>) -> Self::Future {
        ready(Ok(tonic::Response::new((self.0)(request))))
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
        reply: impl Fn(tonic::Request<Req>) -> Replies<Rep> + Send + Sync + 'static,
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
    const NAME: &'static str = "sglang.api.v1.SglangService";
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
        let Some(handler) = self.0.get(method).cloned() else {
            return Box::pin(async {
                Ok(Status::unimplemented("mock RPC is not served").into_http())
            });
        };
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

fn frame(text: &str, finished: bool) -> proto::GenerateStreamItem {
    proto::GenerateStreamItem {
        item: Some(generate_stream_item::Item::Frame(proto::GenerateResponse {
            text: text.into(),
            meta_info: Some(proto::GenerateMetaInfo {
                finish_reason: finished.then(|| proto::FinishReason::stop(None)),
                ..Default::default()
            }),
            ..Default::default()
        })),
    }
}

fn error(code: u32) -> proto::GenerateStreamItem {
    proto::GenerateStreamItem {
        item: Some(generate_stream_item::Item::Error(
            proto::GenerateStreamError {
                error: Some(proto::ErrorBody {
                    message: "engine failed".into(),
                    code,
                    ..Default::default()
                }),
                index: None,
            },
        )),
    }
}

fn generate(stream: bool) -> proto::GenerateRequest {
    proto::GenerateRequest {
        input_ids: Some(proto::TokenIdsOrList {
            value: Some(token_ids_or_list::Value::One(proto::TokenIds {
                ids: vec![1, 2, 3],
            })),
        }),
        stream: Some(stream),
        ..Default::default()
    }
}

fn generate_rpc(
    seen: &Seen<proto::GenerateRequest>,
    items: Vec<proto::GenerateStreamItem>,
) -> impl Fn(tonic::Request<proto::GenerateRequest>) -> Replies<proto::GenerateStreamItem>
       + Send
       + Sync
       + 'static {
    let record = seen.record();
    move |request| {
        record(request.into_inner());
        stream::iter(items.clone().into_iter().map(Ok)).boxed()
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
    router_ctx_for(workers, reorg, proxy, None)
}

/// [`router_ctx_with`] over engines that reported `openai` settings: the
/// router lowers OpenAI requests for them and sends those over gRPC.
fn router_ctx_for(
    workers: &[(WorkerMode, &str, Option<u16>)],
    reorg: bool,
    proxy: Proxy,
    openai: Option<OpenAiSettings>,
) -> Arc<AppContext> {
    let mut cfg = cache_aware_fixture::config();
    cfg.server.lower_openai_over_grpc = openai.is_some();
    // The fixture's model renders chat in the router, which lowering chat needs.
    let model = if openai.is_some() { MODEL } else { "tiny" };
    cfg.model.id = model.into();
    cfg.model.policy = PolicyKind::RoundRobin;
    cfg.model.cache_aware = None;
    let registry = WorkerRegistry::default();
    for &(mode, url, grpc_port) in workers {
        let spec = WorkerSpec {
            id: WorkerId(url.into()),
            url: url.into(),
            mode,
            model_ids: vec![ModelId(model.into())],
            bootstrap_port: (mode == WorkerMode::Prefill).then_some(8998),
            ..Default::default()
        };
        let profile = EngineProfile {
            openai: openai.clone().map(Arc::new),
            protocol: WireProtocol::default(),
            dp_ranks: 2,
            grpc_port,
            supports_inline_system: false,
            prefill_answers_alone: false,
            media_url_policy: None,
            server_info_missing: false,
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

/// One chunk, then nothing until the call is dropped; `dropped` hears about it.
fn stalled_after_one_chunk(
    dropped: tokio::sync::mpsc::UnboundedSender<()>,
) -> Replies<proto::GenerateStreamItem> {
    struct Dropped(tokio::sync::mpsc::UnboundedSender<()>);
    impl Drop for Dropped {
        fn drop(&mut self) {
            let _ = self.0.send(());
        }
    }
    let guard = Dropped(dropped);
    stream::iter([Ok(frame("hi", false))])
        .chain(stream::pending())
        .map(move |item| {
            let _ = &guard;
            item
        })
        .boxed()
}

#[tokio::test]
async fn generate_preserves_fields_metadata_and_typed_replies() {
    let seen = Seen::new();
    let record = seen.record();
    let replies = vec![frame("Paris", true)];
    let replay = replies.clone();
    let port = MockEngine::default()
        .stream(
            "Generate",
            move |request: tonic::Request<proto::GenerateRequest>| {
                let (metadata, _, body) = request.into_parts();
                record((metadata, body));
                stream::iter(replay.clone().into_iter().map(Ok)).boxed()
            },
        )
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        Some(port),
    )]))
    .await;
    for streaming in [false, true] {
        let mut body = generate(streaming);
        body.sampling_params = Some(proto::SamplingParamsOrList {
            value: Some(sampling_params_or_list::Value::One(proto::SamplingParams {
                temperature: Some(0.70000000001),
                max_new_tokens: Some(10),
                ..Default::default()
            })),
        });
        let mut request = tonic::Request::new(body.clone());
        let traceparent = "00-0af7651916cd43dd8448eb211c80319c-b7ad6b7169203331-01";
        request
            .metadata_mut()
            .insert("traceparent", traceparent.parse().unwrap());
        request
            .metadata_mut()
            .insert("authorization", "Bearer secret".parse().unwrap());
        assert_eq!(
            collect(client.generate(request).await).await.unwrap(),
            replies
        );
        let (metadata, sent) = seen.last().await;
        assert_eq!(metadata.get("traceparent").unwrap(), traceparent);
        assert!(metadata.get("authorization").is_none());
        assert!(
            matches!(sent.rid.as_ref().and_then(|r| r.value.as_ref()), Some(string_or_list::Value::One(rid)) if !rid.is_empty())
        );
        body.rid = sent.rid.clone();
        assert_eq!(
            sent, body,
            "only the router's rid is added; absent fields stay absent"
        );
    }
    assert_eq!(
        client
            .health_check(proto::HealthCheckRequest {})
            .await
            .unwrap_err()
            .code(),
        Code::Unimplemented
    );
}

#[tokio::test]
async fn retries_failures_before_a_response_on_another_worker() {
    for status_code in [None, Some(429), Some(503)] {
        let failed = MockEngine::default()
            .stream(
                "Generate",
                move |_: tonic::Request<proto::GenerateRequest>| {
                    let reply = match status_code {
                        Some(code) => Ok(error(code)),
                        None => Err(Status::unavailable("engine unavailable")),
                    };
                    stream::iter([reply]).boxed()
                },
            )
            .unary("Abort", |_: proto::AbortRequest| {
                proto::AbortResponse::default()
            })
            .start()
            .await;
        let reply = vec![frame("ok", true)];
        let healthy = MockEngine::default()
            .stream("Generate", generate_rpc(&Seen::new(), reply.clone()))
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
                let mut client = serve_grpc(ctx).await;
                let mut successes = 0;
                for _ in 0..2 {
                    let result = collect(client.generate(generate(streaming)).await).await;
                    successes += usize::from(result.is_ok_and(|chunks| chunks == reply));
                }
                assert_eq!(successes, max_attempts as usize);
            }
        }
    }
}

#[tokio::test]
async fn pd_legs_share_bootstrap_and_dp_placement() {
    let (prefills, decodes) = (Seen::new(), Seen::new());
    let reply = vec![frame("ok", true)];
    let prefill = MockEngine::default()
        .stream("Generate", generate_rpc(&prefills, reply.clone()))
        .start()
        .await;
    let decode = MockEngine::default()
        .stream("Generate", generate_rpc(&decodes, reply.clone()))
        .start()
        .await;
    for reorg in [false, true] {
        let workers = [
            (WorkerMode::Prefill, "http://127.0.0.1:1", Some(prefill)),
            (WorkerMode::Decode, "http://127.0.0.1:2", Some(decode)),
        ];
        let mut ctx = router_ctx_with(&workers, reorg, Proxy::new(Duration::from_secs(5)).unwrap());
        Arc::get_mut(&mut ctx).unwrap().config.model.dp_aware = true;
        let mut client = serve_grpc(ctx).await;
        let mut request = generate(true);
        request.routed_dp_rank = Some(99);
        assert_eq!(
            collect(client.generate(request).await).await.unwrap(),
            reply
        );
        let (p, d) = (prefills.last().await, decodes.last().await);
        assert!(p.rid.is_some() && p.rid == d.rid);
        assert_eq!(p.bootstrap_host, d.bootstrap_host);
        assert_eq!(p.bootstrap_port, d.bootstrap_port);
        assert_eq!(p.bootstrap_room, d.bootstrap_room);
        let p = serde_json::to_value(p).unwrap();
        let d = serde_json::to_value(d).unwrap();
        assert_eq!(p["bootstrap_host"], "127.0.0.1");
        assert_eq!(p["bootstrap_port"], 8998);
        assert!(p["bootstrap_room"]
            .as_u64()
            .is_some_and(|room| room <= i64::MAX as u64));
        let rank = p["routed_dp_rank"].as_u64().unwrap();
        assert!(rank < 2);
        assert_eq!(p["bootstrap_room"].as_u64().unwrap() % 2, rank);
        assert!(d["routed_dp_rank"].as_u64().is_some_and(|rank| rank < 2));
        assert_eq!(d["disagg_prefill_dp_rank"], rank);
    }
}

#[tokio::test]
async fn decode_dispatch_limit_gates_decode_as_over_http() {
    let prefill = MockEngine::default()
        .stream("Generate", |_: tonic::Request<proto::GenerateRequest>| {
            stream::once(async {
                tokio::time::sleep(Duration::from_millis(800)).await;
                Ok(frame("ok", true))
            })
            .boxed()
        })
        .start()
        .await;
    let decode = MockEngine::default()
        .stream(
            "Generate",
            generate_rpc(&Seen::new(), vec![frame("ok", true)]),
        )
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
            collect(client.generate(generate(streaming)).await)
                .await
                .unwrap()
        };
        let start = Instant::now();
        futures::future::join(call(client.clone()), call(client)).await;
        assert_eq!(
            start.elapsed() >= Duration::from_millis(700),
            waits,
            "streaming={streaming}"
        );
    }
}

#[tokio::test]
async fn text_generation_keeps_forwarding_guards() {
    let seen = Seen::new();
    let reply = vec![frame("Paris", true)];
    let port = MockEngine::default()
        .stream("Generate", generate_rpc(&seen, reply.clone()))
        .start()
        .await;
    for (disable_ids, text_logprobs, media) in [
        (false, false, false),
        (true, false, false),
        (false, true, false),
        (false, false, true),
    ] {
        let mut ctx = router_ctx(&[(WorkerMode::Plain, "http://127.0.0.1:1", Some(port))]);
        Arc::get_mut(&mut ctx)
            .unwrap()
            .config
            .model
            .disable_input_ids_forwarding = disable_ids;
        let expected_ids = ctx
            .preprocessor
            .tokenizers()
            .encode_prompt("tiny", "hello world")
            .unwrap();
        let mut client = serve_grpc(ctx).await;
        let mut body = json!({"text": "hello world", "return_text_in_logprobs": text_logprobs});
        if media {
            body["image_data"] = json!("https://example.com/image.png");
        }
        let request: proto::GenerateRequest = serde_json::from_value(body).unwrap();
        assert_eq!(
            collect(client.generate(request.clone()).await)
                .await
                .unwrap(),
            reply
        );
        let sent = seen.last().await;
        if disable_ids || text_logprobs || media {
            assert_eq!(sent.text, request.text);
            assert_eq!(sent.image_data, request.image_data);
            assert!(sent.input_ids.is_none());
        } else {
            assert!(sent.text.is_none());
            assert_eq!(
                sent.input_ids,
                Some(proto::TokenIdsOrList {
                    value: Some(token_ids_or_list::Value::One(proto::TokenIds {
                        ids: expected_ids.into_iter().map(i64::from).collect(),
                    })),
                })
            );
        }
    }
}

#[tokio::test]
async fn unsupported_batches_and_unrepresentable_token_ids_are_rejected() {
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        None,
    )]))
    .await;
    for body in [
        json!({"text": ["hi"]}),
        json!({"input_ids": [[1]]}),
        json!({"input_ids": [1], "rid": ["id"]}),
        json!({"input_ids": [1], "sampling_params": [{}]}),
        json!({"input_ids": [-1]}),
        json!({"input_ids": [4294967296i64]}),
        json!({"input_ids": [1], "text": "hi"}),
    ] {
        let request: proto::GenerateRequest = serde_json::from_value(body.clone()).unwrap();
        let status = client.generate(request).await.unwrap_err();
        assert_eq!(status.code(), Code::InvalidArgument, "{body}");
        assert!(status.metadata().get("x-router-error-code").is_some());
    }
}

#[tokio::test]
async fn client_cancel_aborts_the_engine_request() {
    let (dropped_tx, mut dropped) = tokio::sync::mpsc::unbounded_channel();
    let (generates, aborts) = (Seen::new(), Seen::new());
    let (record_generate, record_abort) = (generates.record(), aborts.record());
    let port = MockEngine::default()
        .stream(
            "Generate",
            move |request: tonic::Request<proto::GenerateRequest>| {
                record_generate(request.into_inner());
                stalled_after_one_chunk(dropped_tx.clone())
            },
        )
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
    let mut stream = client.generate(generate(true)).await.unwrap().into_inner();
    assert!(stream.message().await.unwrap().is_some());
    drop(stream);
    tokio::time::timeout(Duration::from_secs(5), dropped.recv())
        .await
        .expect("the engine call outlived the client");
    let rid = generates.last().await.rid.unwrap().value.unwrap();
    assert_eq!(rid, string_or_list::Value::One(aborts.last().await.rid));
}

#[tokio::test]
async fn stream_outcomes_reach_the_breaker_by_status() {
    for late in [false, true] {
        let calls = Arc::new(Mutex::new(0));
        let counted = Arc::clone(&calls);
        let port = MockEngine::default()
            .stream(
                "Generate",
                move |_: tonic::Request<proto::GenerateRequest>| {
                    let mut calls = counted.lock().unwrap();
                    *calls += 1;
                    match *calls {
                        1..=3 => stream::iter([
                            Ok(frame("hi", false)),
                            Err(Status::resource_exhausted("queue full")),
                        ])
                        .boxed(),
                        _ => stream::iter(
                            late.then(|| Ok(frame("hi", false)))
                                .into_iter()
                                .chain([Ok(error(502))]),
                        )
                        .boxed(),
                    }
                },
            )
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
            assert_eq!(
                collect(client.generate(generate(true)).await)
                    .await
                    .unwrap_err()
                    .code(),
                Code::ResourceExhausted
            );
        }
        assert_eq!(breaker_state(), 0, "backpressure leaves the breaker closed");
        for _ in 0..3 {
            let items = collect(client.generate(generate(true)).await)
                .await
                .unwrap();
            assert_eq!(items.last(), Some(&error(502)));
        }
        // A single worker may fail open, so inspect the breaker directly.
        assert_eq!(breaker_state(), 1, "three 502s open the breaker");
        assert_eq!(*calls.lock().unwrap(), 6);
    }
}

#[tokio::test]
async fn router_stream_failures_keep_their_error_code() {
    let (dropped_tx, _dropped) = tokio::sync::mpsc::unbounded_channel();
    let port = MockEngine::default()
        .stream(
            "Generate",
            move |_: tonic::Request<proto::GenerateRequest>| {
                stalled_after_one_chunk(dropped_tx.clone())
            },
        )
        .unary("Abort", |_: proto::AbortRequest| {
            proto::AbortResponse::default()
        })
        .start()
        .await;
    let proxy = Proxy::new(Duration::from_millis(100))
        .unwrap()
        .with_stream_idle_timeout(Duration::from_millis(100));
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(port))];
    let mut client = serve_grpc(router_ctx_with(&workers, false, proxy)).await;
    for streaming in [true, false] {
        let result = collect(client.generate(generate(streaming)).await).await;
        let status = result.unwrap_err();
        assert_eq!(status.code(), Code::DeadlineExceeded, "stream={streaming}");
        assert_eq!(
            status.metadata().get("x-router-error-code").unwrap(),
            "upstream_timeout"
        );
    }
}

#[tokio::test]
async fn errors_arrive_as_grpc_status() {
    let port = MockEngine::default()
        .stream("Generate", |_: tonic::Request<proto::GenerateRequest>| {
            stream::iter([
                Ok(frame("hi", false)),
                Err(Status::internal("engine failed")),
            ])
            .boxed()
        })
        .start()
        .await;
    let mut ctx = router_ctx(&[
        (WorkerMode::Plain, "http://127.0.0.1:1", Some(port)),
        (WorkerMode::Plain, "http://127.0.0.1:2", None),
    ]);
    // Each worker's own status must reach the client, so no retry.
    Arc::get_mut(&mut ctx).unwrap().config.proxy.max_attempts = std::num::NonZeroU32::MIN;
    let mut client = serve_grpc(ctx).await;
    let mut codes = Vec::new();
    for _ in 0..2 {
        codes.push(
            collect(client.generate(generate(true)).await)
                .await
                .unwrap_err()
                .code(),
        );
    }
    codes.sort_by_key(|code| *code as i32);
    assert_eq!(codes, [Code::Internal, Code::Unavailable]);
}

#[tokio::test]
async fn render_fingerprint_mismatch_preserves_grpc_details() {
    let mut expected = Status::with_error_details(
        Code::FailedPrecondition,
        "Caller and worker render fingerprints differ",
        ErrorDetails::with_error_info(
            "RENDER_FINGERPRINT_MISMATCH",
            "sglang.api.v1",
            HashMap::new(),
        ),
    );
    expected
        .metadata_mut()
        .insert("x-request-id", "fingerprint-test".parse().unwrap());
    let worker_status = expected.clone();
    let port = MockEngine::default()
        .stream(
            "Generate",
            move |_: tonic::Request<proto::GenerateRequest>| {
                stream::iter([Err::<proto::GenerateStreamItem, _>(worker_status.clone())]).boxed()
            },
        )
        .start()
        .await;
    let mut client = serve_grpc(router_ctx(&[(
        WorkerMode::Plain,
        "http://127.0.0.1:1",
        Some(port),
    )]))
    .await;
    for streaming in [false, true] {
        let status = collect(client.generate(generate(streaming)).await)
            .await
            .unwrap_err();
        assert_eq!(status.code(), expected.code());
        assert_eq!(status.message(), expected.message());
        assert_eq!(status.details(), expected.details());
        assert_eq!(
            status.metadata().get("x-request-id"),
            expected.metadata().get("x-request-id")
        );
    }
}

#[tokio::test]
async fn pd_decode_failure_aborts_grpc_prefill() {
    let (generates, aborts) = (Seen::new(), Seen::new());
    let (record_generate, record_abort) = (generates.record(), aborts.record());
    let release_decode = Arc::new(tokio::sync::Notify::new());
    let prefill = MockEngine::default()
        .stream(
            "Generate",
            move |request: tonic::Request<proto::GenerateRequest>| {
                record_generate(request.into_inner());
                stream::pending::<Result<proto::GenerateStreamItem, Status>>().boxed()
            },
        )
        .unary("Abort", move |request: proto::AbortRequest| {
            record_abort(request);
            proto::AbortResponse::default()
        })
        .start()
        .await;
    let release = Arc::clone(&release_decode);
    let decode = MockEngine::default()
        .stream(
            "Generate",
            move |_: tonic::Request<proto::GenerateRequest>| {
                let release = Arc::clone(&release);
                stream::once(async move {
                    release.notified().await;
                    Err::<proto::GenerateStreamItem, _>(Status::resource_exhausted("queue full"))
                })
                .boxed()
            },
        )
        .start()
        .await;
    let ctx = router_ctx(&[
        (WorkerMode::Prefill, "http://127.0.0.1:1", Some(prefill)),
        (WorkerMode::Decode, "http://127.0.0.1:2", Some(decode)),
    ]);
    let mut client = serve_grpc(ctx.clone()).await;
    let call = tokio::spawn(async move { collect(client.generate(generate(false)).await).await });
    let prefill_req = generates.last().await;
    release_decode.notify_one();
    let status = tokio::time::timeout(Duration::from_secs(2), call)
        .await
        .unwrap()
        .unwrap()
        .unwrap_err();
    assert_eq!(status.code(), Code::ResourceExhausted);
    let rid = prefill_req.rid.unwrap().value.unwrap();
    assert_eq!(rid, string_or_list::Value::One(aborts.last().await.rid));
    let workers = ctx.registry.workers_for(&ModelId("tiny".into()));
    tokio::time::timeout(Duration::from_secs(2), async {
        while workers.iter().any(|w| w.router_inflight_load() != 0) {
            tokio::task::yield_now().await;
        }
    })
    .await
    .unwrap();
}

/// An OpenAI completion, or a chat when `body` has `messages`, sent to a
/// router that lowers it for `workers`.
async fn complete(
    workers: &[(WorkerMode, &str, Option<u16>)],
    settings: OpenAiSettings,
    body: Value,
) -> (axum::http::StatusCode, Vec<u8>) {
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let app = build_router(router_ctx_for(workers, false, proxy, Some(settings)));
    let chat = body.get("messages").is_some();
    let uri = ["/v1/completions", "/v1/chat/completions"][usize::from(chat)];
    let request = HttpRequest::post(uri)
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body.to_string()))
        .unwrap();
    let response = app.oneshot(request).await.unwrap();
    let status = response.status();
    (status, collect_body(response.into_body()).await.to_vec())
}

/// [`complete`] with one engine, which answers `Generate` with `items`.
async fn lowered_completion(
    settings: OpenAiSettings,
    items: Vec<proto::GenerateStreamItem>,
    body: Value,
) -> (axum::http::StatusCode, Vec<u8>, proto::GenerateRequest) {
    let seen = Seen::new();
    let engine = MockEngine::default()
        .stream("Generate", generate_rpc(&seen, items))
        .start()
        .await;
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(engine))];
    let (status, body) = complete(&workers, settings, body).await;
    (status, body, seen.last().await)
}

/// A lowered completion goes to the engine's `Generate` with the client's
/// `stream`, and its reply is answered in OpenAI's shape.
#[tokio::test]
async fn a_lowered_completion_is_answered_over_grpc() {
    let request = json!({"model": MODEL, "prompt": "hi", "max_tokens": 4});

    let (status, body, sent) =
        lowered_completion(Default::default(), vec![frame("ok", true)], request).await;

    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["object"], "text_completion");
    assert_eq!(response["choices"][0]["text"], "ok");
    assert_eq!(response["choices"][0]["finish_reason"], "stop");
    assert_ne!(sent.stream, Some(true));
    // The router mints the engine's rid, as over HTTP.
    let rid = sent.rid.unwrap().value.unwrap();
    assert!(matches!(rid, string_or_list::Value::One(rid) if !rid.is_empty()));
}

#[tokio::test]
async fn a_lowered_completion_stream_becomes_openai_chunks() {
    let request = json!({"model": MODEL, "prompt": "hi", "stream": true});
    let frames = vec![frame("o", false), frame("ok", true)];

    let (status, body, sent) = lowered_completion(Default::default(), frames, request).await;

    assert_eq!(status, 200);
    let events = parse_sse_data(&body);
    let chunk = |i: usize| serde_json::from_str::<Value>(&events[i]).unwrap();
    assert_eq!(chunk(0)["choices"][0]["text"], "o");
    assert_eq!(chunk(1)["choices"][0]["text"], "k");
    assert_eq!(chunk(1)["choices"][0]["finish_reason"], "stop");
    assert_eq!(events.last().unwrap(), "[DONE]");
    assert_eq!(sent.stream, Some(true));
}

#[tokio::test]
async fn a_lowered_chat_is_answered_over_grpc() {
    let messages = json!([{"role": "user", "content": "hi"}]);
    for stream in [false, true] {
        let request = json!({"model": MODEL, "messages": messages, "stream": stream});
        let mut frames = vec![frame("ok", true)];
        if stream {
            frames.insert(0, frame("o", false));
        }

        let (status, body, sent) = lowered_completion(Default::default(), frames, request).await;

        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
        let content: String = if stream {
            let events = parse_sse_data(&body);
            assert_eq!(events.last().unwrap(), "[DONE]");
            let chunks = events.iter().filter_map(|e| serde_json::from_str(e).ok());
            chunks
                .filter_map(|chunk: Value| {
                    Some(chunk["choices"][0]["delta"]["content"].as_str()?.to_owned())
                })
                .collect()
        } else {
            let response: Value = serde_json::from_slice(&body).unwrap();
            assert_eq!(response["object"], "chat.completion");
            response["choices"][0]["message"]["content"]
                .as_str()
                .unwrap()
                .into()
        };
        assert_eq!(content, "ok");
        assert_eq!(sent.stream.unwrap_or(false), stream);
        // The router rendered the chat; the engine gets its token ids.
        assert!(sent.input_ids.is_some());
    }
}

/// An engine that rejects the request answers with its status and message,
/// in OpenAI's error shape, for both kinds of client.
#[tokio::test]
async fn an_engine_rejection_of_a_lowered_completion_keeps_its_status() {
    for stream in [false, true] {
        let request = json!({"model": MODEL, "prompt": "hi", "stream": stream});

        let (status, body, _) =
            lowered_completion(Default::default(), vec![error(503)], request).await;

        assert_eq!(status, 503);
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["message"], "engine failed");
    }
}

/// The typed request sent over gRPC is the body sent over HTTP, apart from
/// the rid the router adds to each call.
#[tokio::test]
async fn a_lowered_request_is_the_same_over_grpc_and_http() {
    fn comparable(mut request: Value) -> Value {
        fn drop_nulls(value: &mut Value) {
            match value {
                Value::Object(fields) => {
                    fields.retain(|_, value| !value.is_null());
                    fields.values_mut().for_each(drop_nulls);
                }
                Value::Array(items) => items.iter_mut().for_each(drop_nulls),
                _ => {}
            }
        }
        drop_nulls(&mut request);
        let fields = request.as_object_mut().unwrap();
        fields.remove("rid");
        request
    }
    let tool =
        json!({"type": "function", "function": {"name": "f", "parameters": {"type": "object"}}});
    for body in [
        json!({"model": MODEL, "prompt": "hi", "max_tokens": 7, "temperature": 0.3, "stop": ["a", "b"],
               "seed": 42, "n": 2, "logit_bias": {"5": 1.5}, "regex": "a+", "stream": true}),
        json!({"model": MODEL, "prompt": "hi", "stop": "x"}),
        json!({"model": MODEL, "prompt": [1, 2, 3], "max_tokens": 1}),
        json!({"model": MODEL, "messages": [{"role": "user", "content": "hi"}], "tools": [tool]}),
    ] {
        let chat = body.get("messages").is_some();
        let uri = ["/v1/completions", "/v1/chat/completions"][usize::from(chat)];
        let http = MockWorker::start(vec![]).await;
        let request = HttpRequest::post(uri)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();
        let app = openai_router(&[(&http, WorkerMode::Plain)]);
        assert_eq!(app.oneshot(request).await.unwrap().status(), 200);

        let (status, _, typed) =
            lowered_completion(Default::default(), vec![frame("ok", true)], body.clone()).await;

        assert_eq!(status, 200, "{body}");
        let typed = serde_json::to_value(typed).unwrap();
        assert_eq!(
            comparable(typed),
            comparable(http.captured_json().await),
            "{body}"
        );
    }
}

/// A stream that fails before the engine sent any output answers with the
/// failure's status, not a 200 whose body breaks: as the engine's first
/// reply, or after replies that carry no output.
#[tokio::test]
async fn a_lowered_stream_failing_before_any_output_is_an_error_response() {
    for empty_replies in [0, 1] {
        let engine = MockEngine::default()
            .stream(
                "Generate",
                move |_: tonic::Request<proto::GenerateRequest>| {
                    let empty = proto::GenerateStreamItem { item: None };
                    let failure = Err(Status::unavailable("engine gone"));
                    stream::iter(vec![Ok(empty); empty_replies].into_iter().chain([failure]))
                        .boxed()
                },
            )
            .start()
            .await;
        let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(engine))];
        let request = json!({"model": MODEL, "prompt": "hi", "stream": true});

        let (status, body) = complete(&workers, Default::default(), request).await;

        assert_eq!(status, 502);
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["error"]["message"], "engine gone");
    }
}

/// A rejection is retried on another worker, whose stream the same response
/// builder then answers from.
#[tokio::test]
async fn a_rejected_lowered_completion_is_retried_on_another_worker() {
    // Whichever worker a request reaches first rejects it.
    let calls = Arc::new(Mutex::new(0));
    let engine = |seen: &Seen<proto::GenerateRequest>| {
        let (record, calls) = (seen.record(), Arc::clone(&calls));
        MockEngine::default()
            .stream(
                "Generate",
                move |request: tonic::Request<proto::GenerateRequest>| {
                    record(request.into_inner());
                    let mut calls = calls.lock().unwrap();
                    *calls += 1;
                    let reply = [error(503), frame("ok", true)][(*calls + 1) % 2].clone();
                    stream::iter([Ok(reply)]).boxed()
                },
            )
            .start()
    };
    let seen = [Seen::new(), Seen::new()];
    let workers = [
        (
            WorkerMode::Plain,
            "http://127.0.0.1:1",
            Some(engine(&seen[0]).await),
        ),
        (
            WorkerMode::Plain,
            "http://127.0.0.1:2",
            Some(engine(&seen[1]).await),
        ),
    ];
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let settings = Some(OpenAiSettings::default());
    let app = build_router(router_ctx_for(&workers, false, proxy, settings));
    for (stream, requests) in [(false, 1), (true, 2)] {
        let body = json!({"model": MODEL, "prompt": "hi", "stream": stream}).to_string();
        let request = HttpRequest::post("/v1/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();

        let response = app.clone().oneshot(request).await.unwrap();

        assert_eq!(response.status(), 200);
        let body = collect_body(response.into_body()).await;
        assert!(String::from_utf8_lossy(&body).contains(r#""text":"ok""#));
        // One attempt on each worker.
        for seen in &seen {
            assert_eq!(seen.0.lock().unwrap().len(), requests);
        }
    }
}

/// The engine replies as each choice finishes; a buffered response lists
/// them by index, as the engine's HTTP list does.
#[tokio::test]
async fn a_lowered_completion_orders_its_choices_by_index() {
    let choice = |index, text: &str| {
        let mut item = frame(text, true);
        let Some(generate_stream_item::Item::Frame(frame)) = &mut item.item else {
            unreachable!()
        };
        frame.index = Some(index);
        item
    };
    let request = json!({"model": MODEL, "prompt": "hi", "n": 2});
    let replies = vec![choice(1, "second"), choice(0, "first")];

    let (status, body, _) = lowered_completion(Default::default(), replies, request).await;

    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["choices"][0]["text"], "first");
    assert_eq!(response["choices"][1]["text"], "second");
}

/// The sampling contract's configured values reach the engine once: they are
/// applied to the OpenAI request before it is lowered, not to the typed one.
#[tokio::test]
async fn configured_sampling_values_reach_a_lowered_completion_over_grpc() {
    let seen = Seen::new();
    let engine = MockEngine::default()
        .stream("Generate", generate_rpc(&seen, vec![frame("ok", true)]))
        .start()
        .await;
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(engine))];
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let mut ctx = router_ctx_for(&workers, false, proxy, Some(Default::default()));
    let ctx_mut = Arc::get_mut(&mut ctx).unwrap();
    let overrides = r#"{"temperature": 1, "top_p": 0.95, "top_k": 1000}"#;
    let flags = [
        "sgl-router",
        "--model-id",
        MODEL,
        "--worker-urls",
        "http://placeholder:0",
    ];
    let flags = flags
        .into_iter()
        .chain(["--override-sampling-params", overrides]);
    let parsed = <Cli as clap::Parser>::parse_from(flags)
        .into_config()
        .unwrap();
    ctx_mut.config.model.sampling_overrides = parsed.model.sampling_overrides;
    ctx_mut.preprocessor = Preprocessor::new(
        &ctx_mut.config.model,
        Arc::new(TokenizerRegistry::load_from_config(&ctx_mut.config).unwrap()),
        Arc::clone(&ctx_mut.metrics),
    );
    let body = json!({"model": MODEL, "prompt": "hi"}).to_string();
    let request = HttpRequest::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body))
        .unwrap();

    let response = build_router(ctx).oneshot(request).await.unwrap();

    assert_eq!(response.status(), 200);
    let sent = seen.last().await.sampling_params.unwrap().value.unwrap();
    let sampling_params_or_list::Value::One(sent) = sent else {
        panic!("one prompt's sampling params");
    };
    assert_eq!(sent.temperature, Some(1.0));
    assert_eq!(sent.top_p, Some(0.95));
    assert_eq!(sent.top_k, Some(1000));
}

/// The typed request takes one prompt. A batch of one is that prompt; a
/// larger batch is a request the router does not lower.
#[tokio::test]
async fn a_lowered_completion_takes_one_prompt() {
    for prompt in [json!(["hi"]), json!([[1, 2, 3]])] {
        let request = json!({"model": MODEL, "prompt": prompt});

        let (status, body, _) =
            lowered_completion(Default::default(), vec![frame("ok", true)], request).await;

        assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response["choices"][0]["text"], "ok");
    }
    for prompt in [json!(["first", "second"]), json!([[1, 2], [3]])] {
        let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(1))];
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let mut ctx = router_ctx_for(&workers, false, proxy, Some(Default::default()));
        let config = &mut Arc::get_mut(&mut ctx).unwrap().config;
        config.server.strict_openai_lowering = true;
        let body = json!({"model": MODEL, "prompt": prompt}).to_string();
        let request = HttpRequest::post("/v1/completions")
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body))
            .unwrap();

        let response = build_router(ctx).oneshot(request).await.unwrap();

        assert_eq!(response.status(), 400);
        let body = collect_body(response.into_body()).await;
        let body = String::from_utf8_lossy(&body);
        assert!(body.contains("openai_lowering_failed"), "{body}");
    }
}

/// An engine that answers a buffered request with nothing is a router error.
#[tokio::test]
async fn an_empty_reply_to_a_lowered_completion_is_an_upstream_error() {
    let request = json!({"model": MODEL, "prompt": "hi"});

    let (status, body, _) = lowered_completion(Default::default(), vec![], request).await;

    assert_eq!(status, 502);
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["error"]["code"], "upstream_body_incomplete");
}

/// A client that leaves a lowered stream aborts the engine request, by the
/// rid the router minted.
#[tokio::test]
async fn a_client_leaving_a_lowered_stream_aborts_the_engine_request() {
    let (dropped_tx, mut dropped) = tokio::sync::mpsc::unbounded_channel();
    let (generates, aborts) = (Seen::new(), Seen::new());
    let (record_generate, record_abort) = (generates.record(), aborts.record());
    let engine = MockEngine::default()
        .stream(
            "Generate",
            move |request: tonic::Request<proto::GenerateRequest>| {
                record_generate(request.into_inner());
                stalled_after_one_chunk(dropped_tx.clone())
            },
        )
        .unary("Abort", move |request: proto::AbortRequest| {
            record_abort(request);
            proto::AbortResponse::default()
        })
        .start()
        .await;
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(engine))];
    let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
    let app = build_router(router_ctx_for(
        &workers,
        false,
        proxy,
        Some(Default::default()),
    ));
    let body = json!({"model": MODEL, "prompt": "hi", "stream": true}).to_string();
    let request = HttpRequest::post("/v1/completions")
        .header("content-type", "application/json")
        .body(axum::body::Body::from(body))
        .unwrap();

    let response = app.oneshot(request).await.unwrap();
    let mut chunks = response.into_body().into_data_stream();
    assert!(chunks.next().await.unwrap().is_ok());
    drop(chunks);

    tokio::time::timeout(Duration::from_secs(5), dropped.recv())
        .await
        .expect("the engine call outlived the client");
    let rid = generates.last().await.rid.unwrap().value.unwrap();
    assert_eq!(rid, string_or_list::Value::One(aborts.last().await.rid));
}

/// The legs of a prefill and decode pair get the same lowered request, with
/// the rendezvous the router adds to each call.
#[tokio::test]
async fn a_lowered_completion_reaches_both_pd_legs() {
    let (prefills, decodes) = (Seen::new(), Seen::new());
    let reply = vec![frame("ok", true)];
    let prefill = MockEngine::default()
        .stream("Generate", generate_rpc(&prefills, reply.clone()))
        .start()
        .await;
    let decode = MockEngine::default()
        .stream("Generate", generate_rpc(&decodes, reply))
        .start()
        .await;
    let workers = [
        (WorkerMode::Prefill, "http://127.0.0.1:1", Some(prefill)),
        (WorkerMode::Decode, "http://127.0.0.1:2", Some(decode)),
    ];
    let request = json!({"model": MODEL, "prompt": "hi"});

    let (status, body) = complete(&workers, Default::default(), request).await;

    assert_eq!(status, 200, "{}", String::from_utf8_lossy(&body));
    let response: Value = serde_json::from_slice(&body).unwrap();
    assert_eq!(response["choices"][0]["text"], "ok");
    let (p, d) = (prefills.last().await, decodes.last().await);
    assert_eq!(p.stream, d.stream);
    assert_eq!((&p.input_ids, &p.text), (&d.input_ids, &d.text));
    assert!(p.rid.is_some() && p.rid == d.rid);
    assert!(p.bootstrap_room.is_some() && p.bootstrap_room == d.bootstrap_room);
}

/// A worker without a gRPC port cannot take the call; the request fails
/// rather than fall back to HTTP.
#[tokio::test]
async fn a_lowered_completion_needs_the_workers_grpc_port() {
    let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", None)];
    let request = json!({"model": MODEL, "prompt": "hi"});

    let (status, _) = complete(&workers, Default::default(), request).await;

    assert!(status.is_server_error(), "{status}");
}

/// `/v1/messages` and `/v1/responses` convert to chat, so they go over gRPC too.
#[tokio::test]
async fn messages_and_responses_go_over_grpc_as_lowered_chats() {
    let messages = json!([{"role": "user", "content": "hi"}]);
    for (uri, body, answer) in [
        (
            "/v1/messages",
            json!({"model": MODEL, "max_tokens": 8, "messages": messages}),
            "/content/0/text",
        ),
        (
            "/v1/responses",
            json!({"model": MODEL, "input": "hi"}),
            "/output/0/content/0/text",
        ),
    ] {
        let seen = Seen::new();
        let engine = MockEngine::default()
            .stream("Generate", generate_rpc(&seen, vec![frame("ok", true)]))
            .start()
            .await;
        let workers = [(WorkerMode::Plain, "http://127.0.0.1:1", Some(engine))];
        // `/v1/messages` checks `max_tokens` against the context length.
        let settings = OpenAiSettings {
            context_length: Some(1 << 18),
            ..Default::default()
        };
        let proxy = Proxy::new(Duration::from_secs(5)).unwrap();
        let app = build_router(router_ctx_for(&workers, false, proxy, Some(settings)));
        let request = HttpRequest::post(uri)
            .header("content-type", "application/json")
            .body(axum::body::Body::from(body.to_string()))
            .unwrap();

        let response = app.oneshot(request).await.unwrap();

        assert_eq!(response.status(), 200, "{uri}");
        let body = collect_body(response.into_body()).await;
        let response: Value = serde_json::from_slice(&body).unwrap();
        assert_eq!(response.pointer(answer), Some(&json!("ok")), "{response}");
        assert!(seen.last().await.input_ids.is_some());
    }
}
