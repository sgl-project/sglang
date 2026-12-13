//! A whole frontend with no scheduler behind it, for tests of a model
//! package's extensions: the test reads what reaches the scheduler and
//! answers for it.

use std::net::SocketAddr;
use std::sync::Arc;
use std::time::{Duration, Instant};

use super::{Runtime, start};
use crate::message::config::{
    ApiKeys, AuthLevel, DeploymentInfo, ModelConfig, RuntimeConfig, RustServerEndpoint,
    RustServerServerArgs, ServerArgs, TlsConfig,
};
use crate::message::response::{BatchHeader, frame_decode_batch_cols};
use crate::{
    AbortHook, ClientIdentityExtractor, GenerateBodyHook, GenerateHook, HttpLayer, MmProcessor,
};

/// A frontend serving HTTP on one address, whose scheduler is the test.
pub struct SchedulerlessServer(Runtime);

/// The package extensions a [`SchedulerlessServer`] serves with.
#[derive(Default)]
pub struct Extensions {
    pub generate_hook: Option<Arc<dyn GenerateHook>>,
    pub generate_body_hook: Option<Arc<dyn GenerateBodyHook>>,
    pub abort_hook: Option<Arc<dyn AbortHook>>,
    /// The package's declared route auth levels (see
    /// `Server::start_with_extensions`).
    pub auth_levels: std::collections::HashMap<String, AuthLevel>,
    /// The package's own middleware or routes (see
    /// `Server::start_with_extensions`).
    pub http_layer: Option<HttpLayer>,
    /// A multimodal model's processor, run by one MM worker (a model without
    /// one when `None`).
    pub mm_processor: Option<Arc<dyn MmProcessor>>,
    /// The `--ssl-port` listener: its address and settings (none when
    /// `None`), and the package's reader of its client identities (see
    /// `Server::start_with_extensions`).
    pub tls: Option<(SocketAddr, TlsConfig)>,
    pub client_identity_extractor: Option<Arc<dyn ClientIdentityExtractor>>,
}

/// One message that reached the scheduler: its type (`AbortReq`,
/// `TokenizedGenerateReqInput`, ...) and the rid it carries.
#[derive(Debug)]
pub struct SchedulerMessage {
    pub kind: String,
    pub rid: String,
}

impl SchedulerlessServer {
    /// Serve on `listeners[dp_rank]` as that DP rank's listener: with more
    /// than one listener, as one of an attention-DP deployment's, which
    /// relays aborts and control requests to the others.
    pub fn start(
        listeners: &[SocketAddr],
        dp_rank: usize,
        extensions: Extensions,
    ) -> Result<Self, String> {
        let deployment_info = if listeners.len() > 1 {
            DeploymentInfo {
                dp_size: listeners.len() as u32,
                dp_rank: Some(dp_rank as u32),
                enable_dp_attention: true,
                rust_server_endpoints: listeners
                    .iter()
                    .enumerate()
                    .map(|(rank, addr)| RustServerEndpoint {
                        dp_rank: rank as u32,
                        endpoint: format!("http://{addr}"),
                        tls_endpoint: None,
                        // Every listener of the test deployment derives the
                        // same table, so the tokens must not be random.
                        peer_token: Some(format!("test-peer-token-{rank}")),
                    })
                    .collect(),
                ..Default::default()
            }
        } else {
            DeploymentInfo::default()
        };
        let cfg = RuntimeConfig {
            rust_server_args: RustServerServerArgs {
                http_addr: listeners[dp_rank],
                tls_addr: extensions.tls.as_ref().map(|(addr, _)| *addr),
                http_api_worker_num: 1,
                ..Default::default()
            },
            server_args: Arc::new(ServerArgs {
                skip_tokenizer_init: true,
                skip_server_warmup: true,
                model_config: ModelConfig {
                    is_multimodal: extensions.mm_processor.is_some(),
                    ..Default::default()
                },
                deployment_info,
                api_keys: ApiKeys {
                    declared_levels: extensions.auth_levels,
                    ..Default::default()
                },
                tls: extensions.tls.map(|(_, tls)| tls),
                ..Default::default()
            }),
            generate_hook: extensions.generate_hook,
            generate_body_hook: extensions.generate_body_hook,
            generate_validator: None,
            abort_hook: extensions.abort_hook,
            server_info_state_keys: Vec::new(),
            keep_received_body: false,
            client_identity_extractor: extensions.client_identity_extractor,
            schema_validator: None,
        };
        let runtime = start(cfg, extensions.http_layer)?;
        if let Some(processor) = extensions.mm_processor {
            runtime.start_mm_workers_with_processor(processor, 1, false);
        }
        Ok(Self(runtime))
    }

    /// Start the drain a SIGTERM starts (see [`Runtime::begin_drain`]).
    pub fn begin_drain(&self) {
        self.0.begin_drain(false);
    }

    /// Whether the drain finished: nothing in flight is left.
    pub fn drain_complete(&self) -> bool {
        self.0.drain_complete()
    }

    /// The generation requests the frontend accepted and has not pushed to
    /// the scheduler yet (see [`crate::PushedCounters`]).
    pub fn unpushed_requests(&self) -> u64 {
        self.0.pushed.unpushed_requests()
    }

    /// The scheduler's waker ([`crate::Server::scheduler_waker`]).
    pub fn scheduler_waker(&self) -> crate::SchedulerWaker {
        self.0.to_scheduler_rx.waker()
    }

    /// Park as the idle scheduler does (`wait_request`), up to `timeout`;
    /// whether a message or a wake ended it.
    pub fn wait(&self, timeout: Duration) -> bool {
        self.0.to_scheduler_rx.wait(timeout)
    }

    /// The next message on the scheduler ring, waiting up to `timeout`. A
    /// wake with no message (see [`Self::scheduler_waker`]) keeps waiting for
    /// the rest of `timeout`.
    pub fn next_message(&self, timeout: Duration) -> Option<SchedulerMessage> {
        let deadline = Instant::now() + timeout;
        let request = loop {
            let left = deadline.saturating_duration_since(Instant::now());
            if !self.0.to_scheduler_rx.wait(left) {
                return None;
            }
            if let Some(request) = self.0.to_scheduler_rx.drain(1).pop() {
                break request;
            }
            if left.is_zero() {
                return None;
            }
        };
        let header = rmpv::decode::read_value(&mut &request.header[..]).ok()?;
        let field = |i: usize| header.as_array()?.get(i)?.as_str().map(str::to_owned);
        Some(SchedulerMessage {
            kind: field(0)?,
            rid: field(1)?,
        })
    }

    /// Answer for the scheduler with one output for `rid` (the rid it
    /// received): `output_ids` more tokens, and the request's end when
    /// `finish_reason` is given (Python's `FINISH_*.to_json()`).
    pub fn push_output(
        &self,
        rid: &str,
        output_ids: &[i64],
        finish_reason: Option<serde_json::Value>,
    ) -> Result<(), String> {
        let finish_reason = finish_reason
            .map(serde_json::from_value)
            .transpose()
            .map_err(|error| error.to_string())?;
        let header = BatchHeader {
            rids: vec![rid.to_owned()],
            finish_reasons: vec![finish_reason],
            prompt_tokens: vec![1],
            tok_lens: vec![output_ids.len() as u32],
            cached_tokens: vec![0],
            reasoning_tokens: vec![0],
            ..Default::default()
        };
        let header = rmp_serde::to_vec(&header).map_err(|error| error.to_string())?;
        let data: Vec<u8> = output_ids
            .iter()
            .flat_map(|token| token.to_le_bytes())
            .collect();
        if self
            .0
            .from_scheduler_tx
            .push(frame_decode_batch_cols(&header, &[&data]))
        {
            Ok(())
        } else {
            Err("the frontend shut down".into())
        }
    }
}
