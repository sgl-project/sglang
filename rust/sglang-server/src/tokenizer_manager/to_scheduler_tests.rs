//! Tests for scheduler intake.

use super::*;
use crate::message::buffers::{Buffer, BufferData, find};
use crate::message::config::{HiddenStatesMode, ServerArgs};
use crate::message::request::{GenerateRequest, GenerationPolicy, TokenizeInput, into_requests};
use crate::message::response::ResponseSink;
use crate::message::sampling::SamplingParams;
use crate::multi_modality::worker::MediaError;
use crate::tokenizer_manager::channel::{ToSchedulerRx, to_scheduler};
use crate::utils::fsm::{AfterTokenize, RequestState};
use crate::utils::shm::{shm_path, unique_name};
use tokio::sync::mpsc;

/// An `Intake` plus its detok-shard receiver, to_scheduler channel consumer (keep alive —
/// dropping it closes the channel → false QueueFull), tm inbox sender, and the
/// mm-pool receiver (keep alive — dropping it makes mm submits fail).
fn make_intake() -> (
    Intake,
    flume::Receiver<DetokMsg>,
    ToSchedulerRx,
    flume::Sender<TmEvent>,
    flume::Receiver<Request>,
) {
    make_intake_with(test_limits())
}

fn make_intake_with_abort(
    abort_rx: flume::Receiver<AbortSource>,
) -> (
    Intake,
    flume::Receiver<DetokMsg>,
    ToSchedulerRx,
    flume::Sender<TmEvent>,
    flume::Receiver<Request>,
) {
    make_intake_inner(test_limits(), abort_rx, None)
}

fn make_intake_with(
    limits: Limits,
) -> (
    Intake,
    flume::Receiver<DetokMsg>,
    ToSchedulerRx,
    flume::Sender<TmEvent>,
    flume::Receiver<Request>,
) {
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    std::mem::forget(abort_tx); // keep the lane open; tests end by dropping tm_tx
    make_intake_inner(limits, abort_rx, None)
}

/// [`make_intake`] with an mm queue that has room for `capacity` requests
/// and no worker draining it.
fn make_intake_with_mm_capacity(
    capacity: usize,
) -> (
    Intake,
    flume::Receiver<DetokMsg>,
    ToSchedulerRx,
    flume::Sender<TmEvent>,
    flume::Receiver<Request>,
) {
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    std::mem::forget(abort_tx);
    make_intake_inner(test_limits(), abort_rx, Some(capacity))
}

fn make_intake_inner(
    limits: Limits,
    abort_rx: flume::Receiver<AbortSource>,
    mm_capacity: Option<usize>,
) -> (
    Intake,
    flume::Receiver<DetokMsg>,
    ToSchedulerRx,
    flume::Sender<TmEvent>,
    flume::Receiver<Request>,
) {
    let (tok_tx, _tok_rx) = flume::unbounded();
    let (detok_tx, detok_rx) = flume::unbounded();
    let senders = Senders {
        tok_manager_tx: flume::unbounded().0,
        abort_tx: flume::unbounded().0,
        tokenizer_tx: tok_tx,
        detokenizer_tx: vec![detok_tx],
    };
    let (to_scheduler_tx, consumer) = to_scheduler(16);
    let (tm_tx, tm_rx) = flume::unbounded();
    let (mm_tx, mm_rx) = mm_capacity.map_or_else(flume::unbounded, flume::bounded);
    // Keep the shutdown sender alive (leak) so its branch never fires — tests
    // end `run` by dropping `tm_tx`, not by shutdown.
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let intake = Intake::new(
        tm_rx,
        abort_rx,
        senders,
        to_scheduler_tx,
        limits,
        test_mm(mm_tx, true),
        sd_rx,
    );
    (intake, detok_rx, consumer, tm_tx, mm_rx)
}

/// An [`MmDispatch`] over `tx`.
fn test_mm(tx: flume::Sender<Request>, enabled: bool) -> MmDispatch {
    MmDispatch { enabled, tx }
}

/// Token count of a pushed request's `input_ids` buffer.
fn ids_len(req: &SchedulerRequest) -> usize {
    find(&req.buffers, "input_ids")
        .expect("input_ids buffer")
        .shape[0]
}

/// Both abort sources do the same two things: drop the detok entry so no
/// further chunk can be delivered, and tell the scheduler to stop generating.
///
/// Neither releases anything, and nothing needs them to. Release ordering used
/// to be the delicate part here — `CoreCall::drop` releasing a rid right
/// after enqueuing the abort ordered the SEND, not the EFFECT, so a retry of
/// the same rid could `Register` ahead of the stale abort and be torn down by
/// it. `Rid::from_client` removes the premise: a retry carries a different
/// `Rid`, so no abort in flight can name it.
///
/// A dropped tokenize or detokenize call (`Local`) never reached the
/// scheduler, so it only deregisters: thousands of cancelled items must not
/// queue scheduler aborts ahead of generation requests.
#[test]
fn every_abort_source_deregisters_and_stops_the_scheduler() {
    for (source, scheduler_aborts) in [
        (AbortSource::Guard("x".into()), 1),
        (AbortSource::Detok("x".into()), 1),
        (AbortSource::Local("x".into()), 0),
    ] {
        let (detok_tx, detok_rx) = flume::unbounded::<DetokMsg>();
        let (to_scheduler_tx, consumer) = to_scheduler(16);
        let (sd_tx, sd_rx) = flume::unbounded::<()>();
        std::mem::forget(sd_tx);
        let mut intake = Intake::new(
            flume::unbounded().1,
            flume::unbounded().1,
            Senders {
                tok_manager_tx: flume::unbounded().0,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![detok_tx],
            },
            to_scheduler_tx,
            test_limits(),
            test_mm(flume::unbounded().0, true),
            sd_rx,
        );

        intake.on_abort(source.clone());

        assert!(
            matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "x"),
            "{source:?} must drop the detok entry",
        );
        assert_eq!(
            consumer.drain(8).len(),
            scheduler_aborts,
            "{source:?}: AbortReqs pushed to the scheduler",
        );
    }
}

#[test]
fn disconnect_aborts_queued_generation() {
    for cap in [2, 1] {
        let (mut intake, detok_rx, _, _, _) = make_intake();
        let (tx, scheduler) = to_scheduler(cap);
        intake.to_scheduler_tx = tx;
        intake.drive(generate_req(42, SamplingParams::default()));
        intake.on_abort(AbortSource::Guard("42".into()));

        assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
        assert!(matches!(
            detok_rx.try_recv(),
            Ok(DetokMsg::Deregister { .. })
        ));
        let mut tags = Vec::new();
        for msg in scheduler.drain(3) {
            let header = rmpv::decode::read_value(&mut &msg.header[..]).expect("scheduler header");
            assert_eq!(header[1].as_str(), Some("42"));
            tags.push(header[0].as_str().expect("request tag").to_owned());
        }
        assert_eq!(tags, ["TokenizedGenerateReqInput", "AbortReq"], "cap {cap}");
    }
}

#[test]
fn disconnect_after_ring_refusal_leaves_the_next_request_alone() {
    let (mut intake, _detok_rx, _, _, _) = make_intake();
    let (tx, scheduler) = to_scheduler(1);
    intake.to_scheduler_tx = tx;
    let generate = |id| generate_req(id, SamplingParams::default());
    intake.drive(generate(1));
    assert_eq!(
        queue_refusal(&mut intake, generate(2)),
        Some(QueueStage::Scheduler)
    );
    assert_eq!(scheduler.drain(1).len(), 1);

    intake.on_abort(AbortSource::Guard("2".into()));
    assert_eq!(queue_refusal(&mut intake, generate(3)), None);
    let received = scheduler.drain(3);
    assert_eq!(received.len(), 2);
    let abort = rmpv::decode::read_value(&mut &received[0].header[..]).expect("abort header");
    assert_eq!(abort[0].as_str(), Some("AbortReq"));
    assert_eq!(abort[1].as_str(), Some("2"));
    let request = rmpv::decode::read_value(&mut &received[1].header[..]).expect("request header");
    assert_eq!(request[0].as_str(), Some("TokenizedGenerateReqInput"));
    assert_eq!(request[1].as_str(), Some("3"));
}

/// An `/abort_request` for a request the scheduler has keeps its detok entry,
/// so the scheduler's terminal output still reaches the client, and queues
/// behind the request even when the ring is full.
#[test]
fn request_abort_keeps_the_sink_and_queues_behind_the_request() {
    for cap in [2, 1] {
        let (detok_tx, detok_rx) = flume::unbounded::<DetokMsg>();
        let (to_scheduler_tx, consumer) = to_scheduler(cap);
        let request_ring = to_scheduler_tx.clone();
        let (sd_tx, sd_rx) = flume::unbounded::<()>();
        std::mem::forget(sd_tx);
        let mut intake = Intake::new(
            flume::unbounded().1,
            flume::unbounded().1,
            Senders {
                tok_manager_tx: flume::unbounded().0,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: flume::unbounded().0,
                detokenizer_tx: vec![detok_tx],
            },
            to_scheduler_tx,
            test_limits(),
            test_mm(flume::unbounded().0, true),
            sd_rx,
        );
        assert!(request_ring.try_push(SchedulerRequest {
            header: b"request".to_vec().into(),
            buffers: Vec::new(),
        }));

        intake.on_abort(AbortSource::Request("x".into()));

        let headers: Vec<_> = consumer.drain(8).into_iter().map(|m| m.header).collect();
        assert_eq!(headers.len(), 2, "cap {cap}");
        assert_eq!(headers[0], b"request"[..], "cap {cap}");
        assert!(detok_rx.try_recv().is_err(), "cap {cap}");
    }
}

#[test]
fn api_abort_stays_ordered_when_a_disconnect_fills_the_ring() {
    for max in [1, 3] {
        let (mut intake, detok_rx, _, _, _) = make_intake();
        let (tx, scheduler) = to_scheduler(2);
        intake.to_scheduler_tx = tx;
        intake.drive(generate_req(2, SamplingParams::default()));
        assert_eq!(scheduler.drain(1).len(), 1);
        intake.drive(generate_req(1, SamplingParams::default()));
        intake.on_abort(AbortSource::Guard("2".into()));
        intake.on_abort(AbortSource::Request("1".into()));

        let headers: Vec<_> = (0..3)
            .flat_map(|_| scheduler.drain(max))
            .map(|msg| rmpv::decode::read_value(&mut &msg.header[..]).expect("scheduler header"))
            .collect();
        let order: Vec<_> = headers
            .iter()
            .map(|h| (h[0].as_str().expect("tag"), h[1].as_str().expect("rid")))
            .collect();
        assert_eq!(
            order,
            [
                ("TokenizedGenerateReqInput", "1"),
                ("AbortReq", "2"),
                ("AbortReq", "1")
            ],
            "drain({max})"
        );
        let deregistered: Vec<_> = detok_rx
            .try_iter()
            .filter_map(|msg| match msg {
                DetokMsg::Deregister { rid } => Some(rid),
                _ => None,
            })
            .collect();
        assert_eq!(deregistered, [Rid::from("2")], "drain({max})");
    }
}

/// A context ceiling high enough that only a test which sets one on purpose
/// can reach it. The length limits are mandatory, so "no ceiling" has to be a
/// large number rather than `None`; kept well below `u64::MAX` so the
/// `as i64` in the auto-truncate clamp cannot go negative if a future test
/// does reach this path.
const NO_CONTEXT_CEILING: u64 = 1 << 40;

/// The default test limits: a real tokenizer, vocab 1000, no context ceiling.
/// Spelled out rather than `..Default::default()` — `Limits` deliberately has
/// no `Default`, because a zero `vocab_size`/`max_req_len` would reject every
/// request instead of behaving like "unset".
fn test_limits() -> Limits {
    Limits {
        is_disaggregation: false,
        skip_tokenizer_init: false,
        vocab_size: 1000,
        max_req_len: NO_CONTEXT_CEILING,
        max_req_input_len: NO_CONTEXT_CEILING,
        num_reserved_tokens: 0,
        allow_auto_truncate: false,
        return_hidden_states_mode: HiddenStatesMode::Null,
    }
}

fn generate_req(id: u64, sampling_params: SamplingParams) -> Request {
    let (tx, _rx) = mpsc::channel(8);
    Request {
        rid: id.to_string().into(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Generate(Box::new(GenerateRequest {
            rid: id.to_string().into(),
            input_ids: Some(vec![1, 2, 3]),
            sampling_params,
            ..Default::default()
        })),
    }
}

/// `input + max_new_tokens` past the context window is an actionable 400, not a
/// silently truncated 200 (Python `TokenizerManager._validate_one_request`).
/// The message names both halves so the client can fix the right one.
#[test]
fn total_tokens_over_context_is_rejected() {
    let limits = Limits {
        max_req_len: 10,
        ..test_limits()
    };
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2, 3]),
        sampling_params: SamplingParams {
            max_new_tokens: Some(100),
            ..Default::default()
        },
        ..Default::default()
    };
    let err = check_total_tokens(&mut g, &limits).unwrap_err();
    let msg = err.to_string();
    assert!(matches!(err, Error::Validation(_)));
    assert!(msg.contains("total of 103 tokens"), "{msg}");
    assert!(msg.contains("3 tokens from the input"), "{msg}");
    assert!(msg.contains("100 tokens for the completion"), "{msg}");
    // Exactly filling the window is allowed (Python compares with `>`).
    g.sampling_params.max_new_tokens = Some(7);
    assert!(check_total_tokens(&mut g, &limits).is_ok());
    assert_eq!(g.sampling_params.max_new_tokens, Some(7), "left alone");
}

/// A launcher whose default for an omitted `max_new_tokens` is `None` (no
/// limit) under `--context-length` lets a prompt near the window through
/// untouched; the scheduler clamps the output to the room the window leaves.
/// A client-sent 128 or context-length value is a 400; the same values marked
/// defaulted are left to the scheduler's clamp.
#[test]
fn omitted_max_new_tokens_under_a_context_length_passes_a_near_limit_prompt() {
    let limits = Limits {
        max_req_len: 1000,
        ..test_limits()
    };
    let request = |max_new_tokens| GenerateRequest {
        input_ids: Some(vec![1; 990]),
        sampling_params: SamplingParams {
            max_new_tokens,
            ..Default::default()
        },
        ..Default::default()
    };
    let mut g = request(None);
    assert!(check_total_tokens(&mut g, &limits).is_ok());
    assert_eq!(
        g.sampling_params.max_new_tokens, None,
        "left to the scheduler"
    );
    for max_new_tokens in [Some(128), Some(1000)] {
        let err = check_total_tokens(&mut request(max_new_tokens), &limits).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{max_new_tokens:?}");
        let mut g = GenerateRequest {
            max_new_tokens_defaulted: true,
            ..request(max_new_tokens)
        };
        assert!(check_total_tokens(&mut g, &limits).is_ok());
        assert_eq!(g.sampling_params.max_new_tokens, max_new_tokens);
    }
}

/// The reserved slots (eagle draft tokens) count as input, so a request can be
/// rejected for them even when the prompt alone would fit.
#[test]
fn reserved_tokens_count_toward_the_limit() {
    let limits = Limits {
        max_req_len: 10,
        num_reserved_tokens: 5,
        ..test_limits()
    };
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2, 3]),
        sampling_params: SamplingParams {
            max_new_tokens: Some(3), // 3 + 3 fits, but 3 + 5 + 3 does not
            ..Default::default()
        },
        ..Default::default()
    };
    let msg = check_total_tokens(&mut g, &limits).unwrap_err().to_string();
    assert!(msg.contains("8 tokens from the input"), "{msg}");
}

/// `--allow-auto-truncate` opts into clamping instead of rejecting; with no
/// context length, or no `max_new_tokens` cap, there is nothing to check.
#[test]
fn auto_truncate_clamps_and_unknowns_skip() {
    let sp = |max_new_tokens| SamplingParams {
        max_new_tokens,
        ..Default::default()
    };
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2, 3]),
        sampling_params: sp(Some(100)),
        ..Default::default()
    };
    let truncating = Limits {
        max_req_len: 10,
        allow_auto_truncate: true,
        ..test_limits()
    };
    assert!(check_total_tokens(&mut g, &truncating).is_ok());
    assert_eq!(g.sampling_params.max_new_tokens, Some(7), "clamped to fit");

    // Unknown context length → no ceiling to enforce.
    g.sampling_params = sp(Some(100));
    assert!(check_total_tokens(&mut g, &test_limits()).is_ok());
    assert_eq!(g.sampling_params.max_new_tokens, Some(100), "untouched");

    // No cap requested → nothing to add to the input length, but the input
    // itself is still checked (see `input_length_is_checked_unconditionally`).
    g.sampling_params = sp(None);
    let roomy = Limits {
        max_req_len: 100,
        ..test_limits()
    };
    assert!(check_total_tokens(&mut g, &roomy).is_ok());
}

/// A `max_new_tokens` the client did not send (a preferred value or the schema
/// default) is neither rejected nor clamped here, whatever its size: it reaches
/// the scheduler as is, which clamps it. The input alone is still checked.
#[test]
fn defaulted_max_new_tokens_is_left_to_the_scheduler() {
    for allow_auto_truncate in [false, true] {
        let limits = Limits {
            max_req_len: 10,
            allow_auto_truncate,
            ..test_limits()
        };
        let mut g = GenerateRequest {
            input_ids: Some(vec![1, 2, 3]),
            sampling_params: SamplingParams {
                max_new_tokens: Some(10), // the whole window
                ..Default::default()
            },
            max_new_tokens_defaulted: true,
            ..Default::default()
        };
        assert!(check_total_tokens(&mut g, &limits).is_ok());
        assert_eq!(g.sampling_params.max_new_tokens, Some(10), "untouched");
    }

    let mut g = GenerateRequest {
        input_ids: Some(vec![1; 10]),
        max_new_tokens_defaulted: true,
        ..Default::default()
    };
    let limits = Limits {
        max_req_input_len: 9,
        ..test_limits()
    };
    let err = check_total_tokens(&mut g, &limits).unwrap_err();
    assert!(
        err.to_string()
            .contains("exceeds the maximum allowed length")
    );
}

/// `max_new_tokens: null` means "no cap", NOT "skip the checks" — the input
/// alone must still fit. Gating the whole function on `max_new_tokens` let an
/// over-long prompt through to the scheduler with no error at all.
/// The limit is inclusive: a prompt of exactly `max_req_input_len` tokens fits.
#[test]
fn input_length_is_checked_unconditionally() {
    let limits = Limits {
        max_req_input_len: 2,
        ..test_limits()
    };
    let req = |max_new_tokens| GenerateRequest {
        input_ids: Some(vec![1, 2, 3]), // one past a 2-token limit
        sampling_params: SamplingParams {
            max_new_tokens,
            ..Default::default()
        },
        ..Default::default()
    };
    for max_new_tokens in [None, Some(1)] {
        let err = check_total_tokens(&mut req(max_new_tokens), &limits)
            .expect_err("input > max_req_input_len must be rejected");
        assert!(matches!(err, Error::Validation(_)));
        // Python's `get_input_length_error` text, byte for byte.
        assert_eq!(
            err.to_string(),
            "Input length (3 tokens) exceeds the maximum allowed length (2 tokens). \
             This model's maximum context length is 2 tokens on this server. \
             Use a shorter input or enable --allow-auto-truncate."
        );
    }
    // One token shorter fits, with or without a cap.
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2]),
        ..Default::default()
    };
    g.sampling_params.max_new_tokens = None;
    assert!(check_total_tokens(&mut g, &limits).is_ok());

    // Under auto-truncate the input is cut to fit instead of rejected.
    let truncating = Limits {
        allow_auto_truncate: true,
        ..limits.clone()
    };
    let mut g = req(None);
    assert!(check_total_tokens(&mut g, &truncating).is_ok());
    assert_eq!(
        g.input_ids.as_deref(),
        Some(&[1, 2][..]),
        "cut to the limit"
    );
    let reserving = Limits {
        num_reserved_tokens: 1,
        ..truncating
    };
    // Reserved slots are already out of `max_req_input_len`.
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2]),
        ..Default::default()
    };
    assert!(check_total_tokens(&mut g, &reserving).is_ok());
    assert_eq!(g.input_ids.as_deref(), Some(&[1, 2][..]), "not cut");
}

/// The clamp runs AFTER `verify` (which happens in `Normalizing`), so lowering
/// `max_new_tokens` can leave `min_new_tokens > max_new_tokens`. Nothing
/// downstream re-checks — `is_normalized: true` makes the scheduler's own
/// verify early-return — so the clamp has to re-assert it here.
#[test]
fn auto_truncate_cannot_invert_min_and_max_new_tokens() {
    let limits = Limits {
        max_req_len: 10,
        allow_auto_truncate: true,
        ..test_limits()
    };
    let mut g = GenerateRequest {
        input_ids: Some(vec![1, 2, 3]), // clamps max_new_tokens to 7
        sampling_params: SamplingParams {
            max_new_tokens: Some(100),
            min_new_tokens: 50, // …which is below min_new_tokens
            ..Default::default()
        },
        ..Default::default()
    };
    let err = check_total_tokens(&mut g, &limits)
        .expect_err("a clamp that inverts min/max must 400, not ride the wire");
    assert!(matches!(err, Error::Validation(_)));
    assert!(err.to_string().contains("min_new_tokens"), "{err}");

    // A clamp that keeps the invariant still clamps.
    g.sampling_params.min_new_tokens = 2;
    g.sampling_params.max_new_tokens = Some(100);
    assert!(check_total_tokens(&mut g, &limits).is_ok());
    assert_eq!(g.sampling_params.max_new_tokens, Some(7));
}

/// A request above the server's hidden-states mode is a 400
/// (Python `TokenizerManager._validate_one_request`).
#[test]
fn hidden_states_gated_on_server_support() {
    let req = |want| {
        let mut r = generate_req(31, SamplingParams::default());
        if let RequestKind::Generate(g) = &mut r.kind {
            g.return_hidden_states = want;
        }
        r
    };
    let disabled = test_limits();
    let err = validate(&mut req(true), &disabled).unwrap_err();
    assert!(matches!(err, Error::Validation(_)));
    assert!(
        err.to_string().contains(
            "not configured to return hidden states. Please set `--return-hidden-states-mode last`"
        ),
        "message must name the flags: {err}"
    );
    // Not asking for them (the client sent `false`, or sent nothing and
    // `into_requests` resolved the default), or asking on a server that
    // supports them, is fine.
    assert!(validate(&mut req(false), &disabled).is_ok());
    let enabled = Limits {
        return_hidden_states_mode: HiddenStatesMode::Full,
        ..test_limits()
    };
    assert!(validate(&mut req(true), &enabled).is_ok());
    // `true` asks for `full`, above a server launched with `last`.
    let last = Limits {
        return_hidden_states_mode: HiddenStatesMode::Last,
        ..test_limits()
    };
    let err = validate(&mut req(true), &last).unwrap_err();
    assert!(matches!(err, Error::Validation(_)));
    assert!(
        err.to_string()
            .contains("exceeds the server maximum `last`. Please launch with `--return-hidden-states-mode full`"),
        "message must name the mode and the flag: {err}"
    );
    assert!(validate(&mut req(false), &last).is_ok());
}

/// The server's hidden-state mode survives the handoff from Python's resolved `server_args`
/// (Python `get_server_return_hidden_states_mode`).
#[test]
fn limits_resolve_the_hidden_states_mode() {
    let mode = |mode: Option<&str>, enable| {
        Limits::from(&ServerArgs {
            return_hidden_states_mode: mode.map(str::to_owned),
            enable_return_hidden_states: enable,
            ..Default::default()
        })
        .return_hidden_states_mode
    };
    assert_eq!(mode(None, false), HiddenStatesMode::Null);
    assert_eq!(mode(Some("last"), true), HiddenStatesMode::Last);
    assert_eq!(mode(Some("full"), true), HiddenStatesMode::Full);
    // The legacy `--enable-return-hidden-states` alone means `full`.
    assert_eq!(mode(None, true), HiddenStatesMode::Full);
    // `--enable-return-aux-hidden-states` alone resolves to `full` and leaves the bool unset.
    assert_eq!(mode(Some("full"), false), HiddenStatesMode::Full);
}

/// End-to-end through `drive`: an over-context request is rejected on the way
/// to the channel, after registration -- so it must be deregistered, not leaked.
/// The same `max_new_tokens` as a default reaches the scheduler unchanged.
#[test]
fn over_context_request_deregisters_unless_its_cap_is_defaulted() {
    let (mut intake, detok_rx, consumer, _tm_tx, _mm_rx) = make_intake_with(Limits {
        max_req_len: 4,
        ..test_limits()
    });
    let sampling_params = SamplingParams {
        max_new_tokens: Some(64),
        ..Default::default()
    };
    intake.drive(generate_req(33, sampling_params.clone()));
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "33"),
        "registered before the check",
    );
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "33"),
        "must deregister on reject",
    );
    assert!(
        consumer.drain(16).is_empty(),
        "must not reach the scheduler"
    );

    let mut req = generate_req(34, sampling_params);
    let RequestKind::Generate(g) = &mut req.kind else {
        unreachable!()
    };
    g.max_new_tokens_defaulted = true;
    intake.drive(req);
    let pushed = consumer.drain(16);
    assert_eq!(pushed.len(), 1, "must reach the scheduler");
    let header = rmpv::decode::read_value(&mut &pushed[0].header[..]).unwrap();
    let sampling_params = header.as_array().unwrap()[8].as_array().unwrap();
    assert_eq!(sampling_params[0].as_i64(), Some(64), "max_new_tokens");
}

/// A `Detokenize` request terminates at the detok stage, and the shard must
/// see its `Register` BEFORE its `Decode` — the shard delivers the result
/// through the sink registered under that rid, so a `Decode` that arrives
/// unregistered is silently dropped and the caller waits forever. Both
/// messages ride one channel from this one thread, which is the FIFO this
/// pins. Nothing may reach the scheduler channel.
#[test]
fn detokenize_flows_register_then_decode_and_skips_the_channel() {
    let (mut intake, detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    let (tx, mut rx) = mpsc::channel(8);
    intake.drive(Request {
        rid: "41".into(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Detokenize {
            token_ids: vec![7, 8, 9],
            skip_special_tokens: false,
        },
    });
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "41"),
        "the sink must be registered before the decode job",
    );
    assert!(
        matches!(
            detok_rx.try_recv(),
            Ok(DetokMsg::Decode { rid, token_ids, skip_special_tokens: false })
                if rid.as_str() == "41" && token_ids == [7, 8, 9]
        ),
        "the decode job follows, ids and flag intact",
    );
    assert!(
        consumer.drain(16).is_empty(),
        "must never reach the scheduler"
    );
    assert!(
        rx.try_recv().is_err(),
        "no response until the shard answers"
    );
}

/// Negative ids cannot decode (the shard's domain is `&[u32]`): rejected by
/// `validate` at `Received` — an `Error` to the sink, and the shard sees
/// NOTHING (validation runs before registration, so there is no entry to
/// leak and no decode job to drop).
#[test]
fn detokenize_negative_ids_reject_before_registration() {
    let (mut intake, detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    let (tx, mut rx) = mpsc::channel(8);
    intake.drive(Request {
        rid: "43".into(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Detokenize {
            token_ids: vec![1, -1],
            skip_special_tokens: true,
        },
    });
    let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
        panic!("sink must receive the validation error");
    };
    assert!(matches!(err, Error::Validation(_)));
    assert!(err.to_string().contains("out of range"), "{err}");
    assert!(detok_rx.try_recv().is_err(), "shard never hears of it");
    assert!(consumer.drain(16).is_empty());
}

/// A `Tokenize` request goes to the tokenizer pool, which answers it through
/// its own sink: no detok shard hears of it and nothing reaches the
/// scheduler channel. Without a tokenizer (`skip_tokenizer_init`) it is a
/// validation error instead.
#[test]
fn tokenize_goes_to_the_pool_without_detok_registration() {
    for skip_tokenizer_init in [false, true] {
        let (tok_tx, tok_rx) = flume::unbounded();
        let (detok_tx, detok_rx) = flume::unbounded();
        let (to_scheduler_tx, consumer) = to_scheduler(16);
        let (sd_tx, sd_rx) = flume::unbounded::<()>();
        std::mem::forget(sd_tx);
        let mut intake = Intake::new(
            flume::unbounded().1,
            flume::unbounded().1,
            Senders {
                tok_manager_tx: flume::unbounded().0,
                abort_tx: flume::unbounded().0,
                tokenizer_tx: tok_tx,
                detokenizer_tx: vec![detok_tx],
            },
            to_scheduler_tx,
            Limits {
                skip_tokenizer_init,
                ..test_limits()
            },
            test_mm(flume::unbounded().0, true /* enabled */),
            sd_rx,
        );
        let (tx, mut rx) = mpsc::channel(8);
        intake.drive(Request {
            rid: "45".into(),
            state: RequestState::Received,
            sink: ResponseSink::Local(tx),
            kind: RequestKind::Tokenize(TokenizeInput::Text {
                text: "hi".into(),
                add_special_tokens: false,
            }),
        });
        if skip_tokenizer_init {
            let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
                panic!("sink must receive the validation error");
            };
            assert!(matches!(err, Error::Validation(_)));
            assert!(tok_rx.try_recv().is_err(), "the pool never sees it");
        } else {
            let pooled = tok_rx.try_recv().expect("handed to the tokenizer pool");
            assert_eq!(pooled.rid.as_str(), "45");
            assert!(matches!(
                pooled.kind,
                RequestKind::Tokenize(TokenizeInput::Text {
                    add_special_tokens: false,
                    ..
                })
            ));
            assert!(rx.try_recv().is_err(), "no response until the pool answers");
        }
        assert!(detok_rx.try_recv().is_err(), "no detok registration");
        assert!(
            consumer.drain(16).is_empty(),
            "must never reach the scheduler"
        );
    }
}

/// A dropped channel push is survivable, and this pins WHY. The channel is bounded,
/// so under load the scheduler never learns to stop and keeps generating; its
/// chunks then arrive for a rid the detok table no longer holds and are
/// dropped. That wastes GPU work but cannot MISDELIVER, because
/// `Rid::from_client` guarantees no later request ever answers to that rid.
/// The detok entry is dropped either way — that is the half that must not
/// depend on the channel.
///
/// Request-ring capacity does not limit the reserved abort lane.
#[test]
fn abort_deregisters_and_bypasses_request_ring_capacity() {
    let (tok_tx, _tok_rx) = flume::unbounded();
    let (detok_tx, detok_rx) = flume::unbounded();
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    let senders = Senders {
        tok_manager_tx: flume::unbounded().0,
        abort_tx,
        tokenizer_tx: tok_tx,
        detokenizer_tx: vec![detok_tx],
    };
    let (producer, consumer) = to_scheduler(1);
    let (_tm_tx, tm_rx) = flume::unbounded();
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let mut intake = Intake::new(
        tm_rx,
        abort_rx,
        senders,
        producer,
        test_limits(),
        test_mm(flume::unbounded().0, true),
        sd_rx,
    );

    intake.on_abort(AbortSource::Guard("pushed".into()));
    intake.on_abort(AbortSource::Guard("dropped".into()));

    // Both deregisters land regardless of whether the channel accepted the push.
    for expected in ["pushed", "dropped"] {
        assert!(
            matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == expected),
            "{expected}: the detok entry must be dropped even when the to_scheduler channel is full",
        );
    }
    assert_eq!(consumer.drain(8).len(), 2, "both aborts must be delivered");
}

/// A one-way control message is never retried, so a full request ring must
/// not drop it: it takes the reserved lane and its sender learns it is queued.
#[test]
fn one_way_control_bypasses_request_ring_capacity() {
    let (producer, consumer) = to_scheduler(1);
    assert!(producer.try_push(SchedulerRequest {
        header: bytes::Bytes::from_static(b"filler"),
        buffers: Vec::new(),
    }));
    let (tm_tx, tm_rx) = flume::unbounded();
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    std::mem::forget(abort_tx);
    let intake = Intake::new(
        tm_rx,
        abort_rx,
        Senders {
            tok_manager_tx: flume::unbounded().0,
            abort_tx: flume::unbounded().0,
            tokenizer_tx: flume::unbounded().0,
            detokenizer_tx: vec![flume::unbounded().0],
        },
        producer,
        test_limits(),
        test_mm(flume::unbounded().0, true),
        sd_rx,
    );
    let (queued, queued_rx) = tokio::sync::oneshot::channel();
    tm_tx
        .send(TmEvent::OneWay {
            control: ControlRequest::FreezeGCReq(crate::message::io_struct::FreezeGCReq::new(
                "freeze".into(),
                None,
            )),
            queued,
        })
        .unwrap();
    drop(tm_tx);
    intake.run();

    assert!(matches!(queued_rx.blocking_recv(), Ok(Ok(()))));
    let pushed = consumer.drain(8);
    assert_eq!(pushed.len(), 2, "the full ring must not drop the message");
    let header = rmpv::decode::read_value(&mut &pushed[0].header[..]).unwrap();
    assert_eq!(header[0].as_str(), Some("FreezeGCReq"));
}

/// The rid keys the detok table and rides on every chunk of every decode step,
/// so an unbounded client-supplied one is a recurring cost, not a one-off.
#[test]
fn oversized_rid_is_rejected() {
    let mut req = generate_req(51, SamplingParams::default());
    req.rid = Rid::from_client(&"x".repeat(MAX_RID_LEN + 1));
    let err = validate(&mut req, &test_limits()).expect_err("must be rejected");
    assert!(matches!(err, Error::Validation(_)));
    assert!(err.to_string().contains("over the"), "{err}");

    // A uuid-sized rid — what Python mints — is nowhere near the cap.
    let mut req = generate_req(52, SamplingParams::default());
    req.rid = "0123456789abcdef0123456789abcdef".into();
    assert!(validate(&mut req, &test_limits()).is_ok());
}

#[test]
fn namespaced_rids_are_accepted_without_rewriting() {
    for byte_len in [32, 128, 129, 200, 257, 279, MAX_RID_LEN] {
        let public_id = format!("caller_namespace_{}", "x".repeat(byte_len - 17));
        assert_eq!(public_id.len(), byte_len);
        let mut req = generate_req(53, SamplingParams::default());
        req.rid = Rid::from_client(&public_id);
        assert!(validate(&mut req, &test_limits()).is_ok(), "{byte_len}");
        assert_eq!(req.rid.client_facing(), public_id);
    }
}

#[test]
fn rid_limit_counts_client_utf8_bytes_not_private_suffix() {
    let public_id = "é".repeat(MAX_RID_LEN / 2);
    let mut req = generate_req(54, SamplingParams::default());
    req.rid = Rid::from_client(&public_id);
    assert!(req.rid.len() > MAX_RID_LEN);
    assert!(validate(&mut req, &test_limits()).is_ok());
    assert_eq!(req.rid.client_facing(), public_id);

    let oversized = format!("{public_id}x");
    req.rid = Rid::from_client(&oversized);
    let error = validate(&mut req, &test_limits()).expect_err("one extra byte exceeds the cap");
    assert!(
        error
            .to_string()
            .contains(&format!("rid is {} bytes", MAX_RID_LEN + 1))
    );
}

#[test]
fn oversized_client_rid_never_registers_or_reaches_scheduler() {
    let (mut intake, detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(55, SamplingParams::default());
    req.rid = Rid::from_client(&"x".repeat(MAX_RID_LEN + 1));
    intake.drive(req);
    assert!(detok_rx.try_recv().is_err());
    assert!(consumer.drain(8).is_empty());
}

/// A request rejected BEFORE `register_detok` must not send `Deregister`: the
/// handler is a bare `table.remove(&rid)`, so it would evict whatever entry
/// holds that key — a concurrent request's sink — leaving that client hung with
/// no terminal frame. Python validates before it inserts, so it cannot hit this.
#[test]
fn pre_registration_failure_does_not_deregister() {
    // Rejected inside `validate` (out-of-vocab id), which runs before registration.
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(41, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![2_000_000_000]);
    }
    intake.drive(req);
    assert!(
        detok_rx.try_recv().is_err(),
        "a pre-registration reject must send NOTHING to the shard — a Deregister \
             here removes a live request's sink"
    );

    // A post-registration reject still deregisters (the leak fix stays fixed).
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    intake.drive(generate_req(
        42,
        SamplingParams {
            top_p: 2.0, // rejected by `normalize`, after registration
            ..Default::default()
        },
    ));
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
    assert!(matches!(
        detok_rx.try_recv(),
        Ok(DetokMsg::Deregister { .. })
    ));
}

/// A request rejected at normalization (post-register) must not leak: the shard
/// sees `Register` then `Deregister`. Regression for RSS growth on bad input.
#[test]
fn rejected_request_deregisters_from_shard() {
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    // top_p = 2.0 is outside (0, 1], so `SamplingParams::normalize` rejects it.
    let bad = SamplingParams {
        top_p: 2.0,
        ..Default::default()
    };
    intake.drive(generate_req(7, bad));

    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "7"),
        "expected Register for rid 7",
    );
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "7"),
        "expected Deregister for rid 7 (leak fix)",
    );
    assert!(
        detok_rx.try_recv().is_err(),
        "no further shard messages — registration fully cleaned up",
    );
}

/// Regression: an out-of-vocabulary client token id must be rejected at
/// with a 400 — passed through, it reaches the embedding lookup
/// and kills the scheduler process (`make_intake` bounds vocab at 1000).
#[test]
fn out_of_vocab_input_ids_rejected() {
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(21, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![1, 2_000_000_000]);
    }
    intake.drive(req);
    // Rejected before registration: the only shard message is nothing at
    // all, or a Deregister if registration happened first — never a push.
    match detok_rx.try_recv() {
        Err(_) => {}
        Ok(DetokMsg::Deregister { .. }) => {}
        Ok(_) => panic!("out-of-vocab request must not be admitted"),
    }
}

/// A request refused as the client's fault logs why once, with its rid, as
/// Python's `[http_server] Error:` line does, and the client reads the bare
/// message, as Python's `ValueError` text: an intake check, and media the MM
/// pool refused (which hands the request back failed, unlogged).
#[test]
fn client_rejection_logs_its_reason_and_answers_unprefixed() {
    let (mut intake, _detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut out_of_vocab = generate_req(23, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut out_of_vocab.kind {
        g.input_ids = Some(vec![2_000_000_000]);
    }
    let mut refused_media = generate_req(24, SamplingParams::default());
    refused_media.state =
        RequestState::Failed(Error::Encode(MediaError::Client("bad media".into())));
    for (mut req, rid, reason) in [
        (
            out_of_vocab,
            "rid=23",
            "input_ids contains out-of-vocabulary",
        ),
        (refused_media, "rid=24", "bad media"),
    ] {
        let (tx, mut rx) = mpsc::channel(8);
        req.sink = ResponseSink::Local(tx);
        let logs = crate::utils::logging::capture_logs();
        intake.drive(req);
        let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
            panic!("the client must get the rejection");
        };
        let message = err.client_fault_reason().expect("the client's fault");
        assert!(message.starts_with(reason), "{message}");
        let rejections = logs.rejections();
        assert!(
            matches!(
                rejections.as_slice(),
                [line] if line.contains("WARN") && line.contains(rid)
                    && line.ends_with(&format!("error={message}"))
            ),
            "{rejections:?}"
        );
    }
}

/// Same guard for negative ids and for `token_ids_logprob` entries.
#[test]
fn negative_and_logprob_token_ids_rejected() {
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(22, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![-1]);
    }
    intake.drive(req);
    match detok_rx.try_recv() {
        Err(_) | Ok(DetokMsg::Deregister { .. }) => {}
        Ok(_) => panic!("negative token id must not be admitted"),
    }

    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(23, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.token_ids_logprob = Some(vec![999_999]);
    }
    intake.drive(req);
    match detok_rx.try_recv() {
        Err(_) | Ok(DetokMsg::Deregister { .. }) => {}
        Ok(_) => panic!("out-of-vocab token_ids_logprob must not be admitted"),
    }
}

fn into_intake(g: GenerateRequest) -> Request {
    let (tx, _rx) = mpsc::channel(8);
    Request {
        rid: g.rid.clone(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Generate(Box::new(g)),
    }
}

fn logprob_req(id: u64, return_logprob: bool, top_logprobs_num: i64) -> Request {
    let mut req = generate_req(id, SamplingParams::default());
    let RequestKind::Generate(g) = &mut req.kind else {
        unreachable!()
    };
    g.return_logprob = return_logprob;
    g.top_logprobs_num = top_logprobs_num;
    req
}

fn top_logprobs_num(req: &Request) -> i64 {
    let RequestKind::Generate(g) = &req.kind else {
        unreachable!()
    };
    g.top_logprobs_num
}

/// A logprob request's `top_logprobs_num` must lie in `[0, vocab_size]`: a
/// negative count corrupts the scheduler's logprob batch, and one past the
/// vocab fails `torch.topk` (Python `_validate_top_logprobs_num`).
#[test]
fn top_logprobs_num_outside_vocab_is_rejected() {
    let limits = test_limits();
    let vocab = limits.vocab_size as i64;
    for k in [-1, i64::MIN, vocab + 1, i64::MAX] {
        let err = validate(&mut logprob_req(41, true, k), &limits).unwrap_err();
        assert!(matches!(err, Error::Validation(_)), "{k}: {err}");
        assert!(
            err.to_string().contains(&format!(
                "top_logprobs must be an integer in [0, {vocab}], got {k}."
            )),
            "{err}"
        );
    }
    for k in [0, vocab] {
        let mut req = logprob_req(42, true, k);
        assert!(validate(&mut req, &limits).is_ok(), "{k}");
        assert_eq!(top_logprobs_num(&req), k, "an accepted count is sent as is");
    }
}

/// Without `return_logprob` the count is not checked, and the scheduler gets 0:
/// its logprob batch gathers every request's count, disabled ones included.
#[test]
fn disabled_logprobs_send_zero_top_logprobs_num() {
    let (mut intake, _detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    intake.drive(logprob_req(43, false, -1));
    intake.drive(logprob_req(44, false, 1001));
    let pushed = consumer.drain(16);
    assert_eq!(pushed.len(), 2, "must reach the scheduler");
    for req in &pushed {
        let header = rmpv::decode::read_value(&mut &req.header[..]).unwrap();
        let header = header.as_array().unwrap();
        assert_eq!(header[9].as_bool(), Some(false), "return_logprob");
        assert_eq!(header[11].as_i64(), Some(0), "top_logprobs_num");
    }
}

/// A batch is checked item by item, after a list splits or a scalar
/// broadcasts: only the items that request logprobs are bounded.
#[test]
fn batch_top_logprobs_num_is_checked_per_item() {
    let items = |body: &str| -> Vec<Request> {
        let body = serde_json::from_str(body).unwrap();
        let (requests, is_batch) = into_requests(body, &GenerationPolicy::default()).unwrap();
        assert!(is_batch);
        requests.into_iter().map(into_intake).collect()
    };
    let limits = test_limits();

    let mut split = items(
        r#"{"text": ["a", "b", "c"], "return_logprob": [true, false, true],
            "top_logprobs_num": [1000, 1001, 1001]}"#,
    );
    assert!(validate(&mut split[0], &limits).is_ok());
    assert_eq!(top_logprobs_num(&split[0]), 1000);
    assert!(validate(&mut split[1], &limits).is_ok());
    assert_eq!(top_logprobs_num(&split[1]), 0);
    assert!(validate(&mut split[2], &limits).is_err());

    let mut broadcast =
        items(r#"{"text": ["a", "b"], "return_logprob": [false, true], "top_logprobs_num": -1}"#);
    assert!(validate(&mut broadcast[0], &limits).is_ok());
    assert_eq!(top_logprobs_num(&broadcast[0]), 0);
    assert!(validate(&mut broadcast[1], &limits).is_err());
}

#[test]
fn multimodal_sentinel_is_validated_after_expansion() {
    let mut req = generate_req(24, SamplingParams::default());
    let RequestKind::Generate(g) = &mut req.kind else {
        unreachable!()
    };
    g.input_ids = Some(vec![1, -103, 2]);
    g.mm = Some(Box::new(crate::message::request::MmData {
        audio_data: vec![crate::message::multimodal::MmItem::Source(
            "data:audio/wav;base64,xxxx".into(),
        )],
        ..Default::default()
    }));

    assert!(validate(&mut req, &test_limits()).is_ok());
    let RequestKind::Generate(g) = &mut req.kind else {
        unreachable!()
    };
    assert!(validate_input_ids(g, test_limits().vocab_size).is_err());
    g.input_ids = Some(vec![1, 103, 2]);
    assert!(validate_input_ids(g, test_limits().vocab_size).is_ok());
}

/// A valid request is registered and handed onward — never deregistered.
#[test]
fn admitted_request_keeps_registration() {
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    // Empty map → all sampling defaults, passes normalization.
    intake.drive(generate_req(9, SamplingParams::default()));

    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "9"),
        "expected Register for rid 9",
    );
    assert!(
        detok_rx.try_recv().is_err(),
        "admitted request must not be deregistered",
    );
}

/// A request's dispatch finish time is stamped once the scheduler channel
/// takes it, and never for one a full channel refuses.
#[test]
fn dispatch_finish_time_is_stamped_when_the_channel_takes_the_request() {
    let (mut intake, _detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    let dispatch_finish_time = |req: &Request| match &req.kind {
        RequestKind::Generate(g) => g.dispatch_finish_time.clone(),
        other => panic!("not a generate request: {other:?}"),
    };
    let before = std::time::SystemTime::now();
    // The test channel holds 16; the 17th request is refused.
    let stamps: Vec<_> = (0..17)
        .map(|id| {
            let req = generate_req(id, SamplingParams::default());
            let stamp = dispatch_finish_time(&req);
            assert_eq!(stamp.get(), None, "unstamped before dispatch");
            intake.drive(req);
            stamp
        })
        .collect();
    assert_eq!(consumer.drain(32).len(), 16);
    for stamp in &stamps[..16] {
        let stamped = stamp.get().expect("dispatched");
        assert!(before <= stamped && stamped <= std::time::SystemTime::now());
    }
    assert_eq!(
        stamps[16].get(),
        None,
        "a refused request was never dispatched"
    );
}

/// A pool return in `Failed` state (failed encode) is rejected via the same
/// path and deregistered, not leaked.
#[test]
fn tokenize_failure_deregisters_via_intake() {
    let (intake, detok_rx, _consumer, tm_tx, _mm_rx) = make_intake();
    // The pool marks a failed encode as `Failed(err)` before returning it.
    let mut req = generate_req(11, SamplingParams::default());
    let _ = req
        .state
        .apply(Event::Error(Error::Tokenize("boom".into())));
    tm_tx.send(TmEvent::Tokenized(req)).unwrap();
    // Close the inbox so the run loop returns after draining the one event.
    drop(tm_tx);
    intake.run();

    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "11"),
        "tokenize failure must deregister rid 11",
    );
    assert!(detok_rx.try_recv().is_err(), "no further shard messages");
}

/// An abort deregisters (by the id hashed from the rid string), so a request
/// aborted before any terminal chunk can't leak.
#[test]
fn abort_deregisters_from_shard() {
    // Aborts arrive on their own unbounded lane now, not the request inbox.
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    let (intake, detok_rx, _consumer, tm_tx, _mm_rx) = make_intake_with_abort(abort_rx);
    abort_tx.send(AbortSource::Guard("rid-13".into())).unwrap();
    drop(abort_tx);
    drop(tm_tx);
    intake.run();

    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "rid-13"),
        "abort must deregister by rid",
    );
    assert!(detok_rx.try_recv().is_err(), "no further shard messages");
}

/// A successful pool return (Queued, ids filled) is pushed to the channel, not
/// rejected; its registration is untouched.
#[test]
fn tokenized_return_pushes_without_deregister() {
    let (intake, detok_rx, _consumer, tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(15, SamplingParams::default());
    // Simulate a successful pool return: ids filled, PreSendValidating.
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![1, 2, 3]);
    }
    req.state = RequestState::PreSendValidating;
    tm_tx.send(TmEvent::Tokenized(req)).unwrap();
    drop(tm_tx);
    intake.run();

    // Pushed to the channel; the shard sees nothing.
    assert!(
        detok_rx.try_recv().is_err(),
        "a queued pool-return must be pushed, not touch the shard",
    );
}

/// If the pool is gone, a request needing tokenization is rejected +
/// deregistered, not silently dropped.
#[test]
fn tokenize_pool_gone_deregisters() {
    let (mut intake, detok_rx, _consumer, _tm_tx, _mm_rx) = make_intake();
    let mut req = generate_req(21, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = None;
    }
    intake.drive(req);

    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "21"),
        "expected Register for rid 21",
    );
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "21"),
        "pool-gone hand-off must deregister rid 21",
    );
    assert!(detok_rx.try_recv().is_err(), "no further shard messages");
}

/// A full tokenizer pool queue rejects instead of parking intake, as a full
/// mm pool does: a text generate request (registered, so deregistered) and a
/// `Tokenize` request (never registered) both fail with `QueueFull`.
#[test]
fn full_tokenizer_pool_rejects_without_blocking_intake() {
    let (tok_tx, tok_rx) = flume::bounded(1);
    tok_tx
        .send(generate_req(1, SamplingParams::default()))
        .unwrap();
    let (detok_tx, detok_rx) = flume::unbounded();
    let (to_scheduler_tx, consumer) = to_scheduler(16);
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let mut intake = Intake::new(
        flume::unbounded().1,
        flume::unbounded().1,
        Senders {
            tok_manager_tx: flume::unbounded().0,
            abort_tx: flume::unbounded().0,
            tokenizer_tx: tok_tx,
            detokenizer_tx: vec![detok_tx],
        },
        to_scheduler_tx,
        test_limits(),
        test_mm(flume::unbounded().0, true),
        sd_rx,
    );
    let (generate_tx, mut generate_rx) = mpsc::channel(8);
    let mut generate = generate_req(2, SamplingParams::default());
    generate.sink = ResponseSink::Local(generate_tx);
    if let RequestKind::Generate(g) = &mut generate.kind {
        g.input_ids = None;
        g.text = Some("hi".into());
    }
    let (tokenize_tx, mut tokenize_rx) = mpsc::channel(8);
    let tokenize = Request {
        rid: "3".into(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tokenize_tx),
        kind: RequestKind::Tokenize(TokenizeInput::Text {
            text: "hi".into(),
            add_special_tokens: false,
        }),
    };
    // On its own thread, so a blocking hand-off fails the test, not hangs it.
    let (done_tx, done_rx) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        intake.drive(generate);
        intake.drive(tokenize);
        let _ = done_tx.send(());
    });
    done_rx
        .recv_timeout(std::time::Duration::from_secs(10))
        .expect("intake must not wait on a full tokenizer pool");

    for rx in [&mut generate_rx, &mut tokenize_rx] {
        let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
            panic!("expected a terminal error frame");
        };
        assert!(
            matches!(err, Error::QueueFull(QueueStage::Tokenizer)),
            "{err}"
        );
    }
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { rid, .. }) if rid.as_str() == "2")
    );
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "2"));
    assert!(
        detok_rx.try_recv().is_err(),
        "the tokenize request was never registered"
    );
    assert_eq!(tok_rx.len(), 1, "only the filler reached the pool");
    assert!(consumer.drain(16).is_empty(), "nothing queued");
}

/// The mm pool gone (receiver dropped) hands the request back: rejected with
/// a 500 and deregistered, like the tokenizer pool's edge.
#[test]
fn mm_pool_gone_deregisters() {
    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    drop(mm_rx);
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = mm_pretokenized_req("mm-nopool");
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);

    let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
        panic!("expected a terminal error frame");
    };
    assert!(matches!(err, Error::Internal(_)), "{err}");
    assert!(err.to_string().contains("mm worker pool gone"), "{err}");
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
    assert!(matches!(
        detok_rx.try_recv(),
        Ok(DetokMsg::Deregister { .. })
    ));
    assert!(consumer.drain(16).is_empty(), "nothing queued");
}

/// A full mm pool queue and a full request ring each refuse with `QueueFull`
/// naming their stage, as the tokenizer pool's does.
#[test]
fn full_mm_pool_and_request_ring_name_their_stage() {
    let (detok_tx, _detok_rx) = flume::unbounded();
    let (to_scheduler_tx, consumer) = to_scheduler(1);
    // A rendezvous channel with no worker waiting: every hand-off finds it full.
    let (mm_tx, _mm_rx) = flume::bounded(0);
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let mut intake = Intake::new(
        flume::unbounded().1,
        flume::unbounded().1,
        Senders {
            tok_manager_tx: flume::unbounded().0,
            abort_tx: flume::unbounded().0,
            tokenizer_tx: flume::unbounded().0,
            detokenizer_tx: vec![detok_tx],
        },
        to_scheduler_tx,
        test_limits(),
        test_mm(mm_tx, true),
        sd_rx,
    );
    let generate = |id| generate_req(id, SamplingParams::default());
    assert_eq!(
        queue_refusal(&mut intake, mm_pretokenized_req("mm")),
        Some(QueueStage::Mm)
    );
    assert_eq!(queue_refusal(&mut intake, generate(1)), None);
    assert_eq!(
        queue_refusal(&mut intake, generate(2)),
        Some(QueueStage::Scheduler)
    );
    assert_eq!(consumer.drain(4).len(), 1, "only the first fit the ring");
}

/// A pre-tokenized request for the image at `source`; intake hands it
/// straight to the mm pool.
fn mm_image_req(rid: &str, source: &str) -> Request {
    let mut req = mm_pretokenized_req(rid);
    if let RequestKind::Generate(g) = &mut req.kind {
        g.mm.as_mut().expect("mm").image_data =
            vec![crate::message::multimodal::MmItem::Source(source.into())];
    }
    req
}

/// The stage whose full queue refused `req` (`MmFamily`: family admission
/// turned it away above the mm queue's high-water mark), or `None` when
/// intake took it.
fn queue_refusal(intake: &mut Intake, mut req: Request) -> Option<QueueStage> {
    let (tx, mut rx) = mpsc::channel(8);
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);
    match rx.try_recv() {
        Ok(ResponseItem::Error(Error::QueueFull(stage))) => Some(stage),
        Ok(ResponseItem::Error(Error::MmFamilyShed)) => Some(QueueStage::MmFamily),
        _ => None,
    }
}

/// Family admission keeps the top of the mm queue for media already in
/// progress: below the high-water mark the queue takes any request; from the
/// mark up it takes only siblings of admitted media and turns new media away
/// with its own error (a 429); a full queue refuses as before (`QueueFull`).
/// A multimodal processing's media count as a generation's: remembered when
/// admitted, and a sibling above the mark.
#[test]
fn family_admission_keeps_the_top_of_the_mm_queue_for_siblings() {
    let (intake, _detok_rx, _consumer, _tm_tx, mm_rx) = make_intake_with_mm_capacity(4);
    let mut intake = intake.with_family_admission(0.5); // the mark: 2 of 4
    let (a, b, c) = (
        "https://cdn/a.jpg",
        "https://cdn/b.jpg",
        "https://cdn/c.jpg",
    );
    let mut refusal = |req: Request| queue_refusal(&mut intake, req);
    let processing = |rid: &str, source: &str| as_processing(mm_image_req(rid, source));
    assert_eq!(refusal(mm_image_req("a1", a)), None); // below the mark
    assert_eq!(refusal(processing("b1", b)), None); // below the mark
    // New media at the mark.
    assert_eq!(refusal(mm_image_req("c1", c)), Some(QueueStage::MmFamily));
    assert_eq!(refusal(processing("a2", a)), None); // a sibling
    assert_eq!(refusal(mm_image_req("b2", b)), None); // a sibling, in the last slot
    // Full: the queue's refusal.
    assert_eq!(refusal(mm_image_req("a3", a)), Some(QueueStage::Mm));
    assert_eq!(refusal(mm_image_req("c2", c)), Some(QueueStage::Mm));
    let queued: Vec<String> = mm_rx
        .drain()
        .map(|req| req.rid.client_facing().to_string())
        .collect();
    assert_eq!(queued, ["a1", "b1", "a2", "b2"]);
    // Drained, the queue takes new media again: c was never admitted.
    assert_eq!(refusal(mm_image_req("c3", c)), None);
    assert_eq!(mm_rx.len(), 1);
}

/// Off by default, and with a zero mark: the queue takes new media until it
/// is full.
#[test]
fn family_admission_is_off_by_default() {
    for family in [None, Some(0.0)] {
        let (mut intake, _detok_rx, _consumer, _tm_tx, mm_rx) = make_intake_with_mm_capacity(2);
        if let Some(high_water) = family {
            intake = intake.with_family_admission(high_water);
        }
        assert!(intake.family.is_none(), "{family:?}");
        for (rid, refused) in [("a", None), ("b", None), ("c", Some(QueueStage::Mm))] {
            let source = format!("https://cdn/{rid}.jpg");
            assert_eq!(
                queue_refusal(&mut intake, mm_image_req(rid, &source)),
                refused,
                "{family:?} {rid}"
            );
        }
        assert_eq!(mm_rx.len(), 2);
    }
}

/// Build a generate request carrying an image and a text prompt.
fn mm_generate_req(rid: &str) -> Request {
    let (tx, _rx) = mpsc::channel(8);
    Request {
        rid: rid.to_string().into(),
        state: RequestState::Received,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Generate(Box::new(GenerateRequest {
            rid: rid.to_string().into(),
            text: Some("<image> hi".into()),
            mm: Some(Box::new(crate::message::request::MmData {
                image_data: vec![crate::message::multimodal::MmItem::Source(
                    "data:image/jpeg;base64,xxxx".into(),
                )],
                ..Default::default()
            })),
            ..Default::default()
        })),
    }
}

/// The same request with client-supplied ids: passes `Tokenizing` without a
/// pool hop (intake applies `TokenizeDone` itself) and goes to the mm pool.
fn mm_pretokenized_req(rid: &str) -> Request {
    let mut req = mm_generate_req(rid);
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![7, 1, 8]);
    }
    req
}

/// An intake whose tokenizer receiver is returned rather than dropped, for
/// the tests that watch a request enter the pool. The detok receiver is
/// returned too: dropped, registration fails and nothing reaches the pool.
fn make_intake_with_tokenizer(
    mm_enabled: bool,
) -> (
    Intake,
    flume::Receiver<Request>,
    flume::Receiver<Request>,
    ToSchedulerRx,
    flume::Receiver<DetokMsg>,
) {
    let (tok_tx, tok_rx) = flume::unbounded();
    let (detok_tx, detok_rx) = flume::unbounded();
    let senders = Senders {
        tok_manager_tx: flume::unbounded().0,
        abort_tx: flume::unbounded().0,
        tokenizer_tx: tok_tx,
        detokenizer_tx: vec![detok_tx],
    };
    let (to_scheduler_tx, consumer) = to_scheduler(16);
    let (_tm_tx, tm_rx) = flume::unbounded();
    let (mm_tx, mm_rx) = flume::unbounded();
    let (abort_tx, abort_rx) = flume::unbounded::<AbortSource>();
    std::mem::forget(abort_tx);
    let (sd_tx, sd_rx) = flume::unbounded::<()>();
    std::mem::forget(sd_tx);
    let intake = Intake::new(
        tm_rx,
        abort_rx,
        senders,
        to_scheduler_tx,
        test_limits(),
        test_mm(mm_tx, mm_enabled),
        sd_rx,
    );
    (intake, tok_rx, mm_rx, consumer, detok_rx)
}

/// Stand in for the MM pool: write the worker's result onto the request and
/// advance `Encoding -> PreSendValidating`, exactly as `MmWorker::run` does.
fn encode_like_worker(req: &mut Request, input_ids: Vec<i64>, buffers: Vec<Buffer>) {
    assert!(
        matches!(req.state, RequestState::Encoding),
        "{:?}",
        req.state
    );
    if let Some(g) = req.kind.generate_mut() {
        g.mm = None;
        g.input_ids = Some(input_ids);
        g.mm_buffers = buffers;
    }
    req.state.apply(Event::EncodeDone).unwrap();
}

/// `req`'s generate request as a multimodal processing.
fn as_processing(req: Request) -> Request {
    let RequestKind::Generate(request) = req.kind else {
        panic!("a generate request");
    };
    Request {
        kind: RequestKind::ProcessMultimodal { request },
        ..req
    }
}

/// A multimodal processing walks a generate request's states through the mm
/// pool without registering with a detok shard, and intake answers its own
/// sink with the expanded ids and buffers instead of pushing it to the
/// scheduler; the buffers are the caller's to release. One without ids, or
/// without media, is refused at intake.
#[test]
fn multimodal_processing_answers_its_sink_not_the_scheduler() {
    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = as_processing(mm_pretokenized_req("mm-process"));
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);
    let mut req = mm_rx.try_recv().expect("sent to the mm pool");
    assert!(detok_rx.try_recv().is_err(), "never registered");
    let segment = unique_name("test");
    let buffers = vec![
        Buffer::shm(
            "mm.feature.0",
            segment.clone(),
            vec![1],
            &BufferData::F32(vec![1.0]),
        )
        .unwrap(),
    ];
    encode_like_worker(&mut req, vec![5, 6, 7], buffers);
    intake.drive(req);
    assert!(consumer.drain(16).is_empty(), "never reaches the scheduler");
    let Ok(ResponseItem::Processed {
        input_ids, buffers, ..
    }) = rx.try_recv()
    else {
        panic!("answered with the processed result");
    };
    assert_eq!(input_ids, vec![5, 6, 7]);
    assert_eq!(buffers.len(), 1);
    assert!(shm_path(&segment).exists(), "kept for the caller");
    drop(buffers);
    assert!(!shm_path(&segment).exists(), "released with the result");
    assert!(detok_rx.try_recv().is_err());

    for (req, refusal) in [
        (
            as_processing(mm_generate_req("mm-text")),
            "multimodal processing takes input_ids, not text",
        ),
        (
            as_processing(generate_req(9, SamplingParams::default())),
            "no multimodal data to process for this request",
        ),
    ] {
        let (tx, mut rx) = mpsc::channel(8);
        intake.drive(Request {
            sink: ResponseSink::Local(tx),
            ..req
        });
        assert!(
            matches!(rx.try_recv(), Ok(ResponseItem::Error(Error::Validation(m))) if m == refusal)
        );
        assert!(mm_rx.try_recv().is_err() && consumer.drain(16).is_empty());
        assert!(detok_rx.try_recv().is_err(), "nothing to deregister");
    }
}

/// An abort while the request is out in the mm pool cancels it: the sink is
/// deregistered at once, no AbortReq is sent (the scheduler never saw the
/// rid), the request's `MmCancellation` runs its callbacks for the processor,
/// and the returning request is dropped instead of pushed -- releasing the shm
/// its buffers carry -- so no GPU time or KV memory goes to a client that left.
#[test]
fn abort_while_in_mm_pool_drops_on_return() {
    use std::sync::Arc;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = mm_pretokenized_req("mm-gone");
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);
    let mut req = mm_rx.try_recv().expect("sent to the mm pool");
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
    let RequestKind::Generate(g) = &req.kind else {
        panic!("a generate request");
    };
    let cancellation = g.mm.as_ref().unwrap().cancellation.clone();
    let cancels = Arc::new(AtomicUsize::new(0));
    let count = |cancels: &Arc<AtomicUsize>| {
        let cancels = cancels.clone();
        move || {
            cancels.fetch_add(1, Ordering::SeqCst);
        }
    };
    cancellation.on_cancel(count(&cancels));
    assert!(!cancellation.is_cancelled());

    intake.on_abort(AbortSource::Guard("mm-gone".to_string().into()));
    assert!(cancellation.is_cancelled());
    assert_eq!(cancels.load(Ordering::SeqCst), 1);
    // A processor that registers after the abort is told at once.
    cancellation.on_cancel(count(&cancels));
    assert_eq!(cancels.load(Ordering::SeqCst), 2);
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid }) if rid.as_str() == "mm-gone")
    );
    assert!(
        consumer.drain(16).is_empty(),
        "no AbortReq: the scheduler never saw this request"
    );

    // The worker's result carries a shm segment, as it would under TP.
    let segment = unique_name("test");
    let buffers = vec![
        Buffer::shm(
            "mm.feature.0",
            segment.clone(),
            vec![1],
            &BufferData::F32(vec![1.0]),
        )
        .unwrap(),
    ];
    encode_like_worker(&mut req, vec![5, 6], buffers);
    intake.drive(req);
    assert!(consumer.drain(16).is_empty(), "cancelled: never submitted");
    assert!(
        !shm_path(&segment).exists(),
        "dropped result released its shm"
    );
    assert!(rx.try_recv().is_err(), "no frame for a client that left");
    assert!(detok_rx.try_recv().is_err(), "deregistered exactly once");
}

/// A request whose client left while it was in the mm pool, and whose media
/// then failed as the server's fault, is dropped on return without a log line:
/// the client's abort is not a server failure (the worker logs nothing either).
#[test]
fn abort_while_in_mm_pool_then_server_fault_is_not_logged() {
    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = mm_pretokenized_req("mm-left");
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);
    let mut req = mm_rx.try_recv().expect("sent to the mm pool");
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
    intake.on_abort(AbortSource::Guard("mm-left".to_string().into()));
    assert!(matches!(
        detok_rx.try_recv(),
        Ok(DetokMsg::Deregister { .. })
    ));

    req.state
        .apply(Event::Error(Error::Encode(MediaError::Server(
            "video decode: out of memory".into(),
        ))))
        .unwrap();
    let logs = crate::utils::logging::capture_logs();
    intake.drive(req);
    assert_eq!(logs.text(), "");
    assert!(rx.try_recv().is_err(), "no frame for a client that left");
    assert!(detok_rx.try_recv().is_err(), "deregistered exactly once");
    assert!(consumer.drain(16).is_empty());
}

/// The same for the tokenizer stage: an abort while the request is in the
/// tokenizer pool drops it on return, before any scheduler submission, and
/// `/v1/loads`, which counted it from its acceptance, counts it no more.
#[test]
fn abort_while_in_tokenizer_pool_drops_on_return() {
    let (mut intake, tok_rx, _mm_rx, consumer, detok_rx) = make_intake_with_tokenizer(true);
    let pushed = intake.to_scheduler_tx.pushed();
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = generate_req(77, SamplingParams::default());
    req.sink = ResponseSink::Local(tx);
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = None;
        g.text = Some("hi".into());
        // A text request has no ids to count before it is tokenized.
        g.unpushed = Some(pushed.accept(0));
    }
    intake.drive(req);
    let mut req = tok_rx.try_recv().expect("sent to the tokenizer pool");
    assert!(matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })));
    assert_eq!(pushed.get(), (1, 0), "accepted: a request, no tokens yet");

    intake.on_abort(AbortSource::Guard("77".to_string().into()));
    assert!(matches!(
        detok_rx.try_recv(),
        Ok(DetokMsg::Deregister { .. })
    ));
    assert!(
        consumer.drain(16).is_empty(),
        "no AbortReq for an unsubmitted rid"
    );

    // The pool fills the ids and advances the FSM, as `TokenizerWorker` does.
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![7, 1, 8]);
    }
    req.state.apply(Event::TokenizeDone).unwrap();
    intake.drive(req);
    assert!(consumer.drain(16).is_empty(), "cancelled: never submitted");
    assert!(rx.try_recv().is_err(), "no frame for a client that left");
    assert_eq!(pushed.get(), (0, 0), "cancelled: no longer counted");

    // The entry left with the return: a later request is unaffected.
    let mut req = generate_req(78, SamplingParams::default());
    if let RequestKind::Generate(g) = &mut req.kind {
        g.unpushed = Some(pushed.accept(3));
    }
    intake.drive(req);
    assert_eq!(
        consumer.drain(16).len(),
        1,
        "an uncancelled request still queues"
    );
    assert_eq!(
        pushed.get(),
        (1, 3),
        "counted once, with its three input ids"
    );
}

/// A pre-tokenized multimodal request goes to the mm worker pool in `Encoding`
/// (not the tokenizer pool, not the channel) and is pushed when it returns
/// `Encoded`. `/v1/loads` counts it with the client's ids while it is in the
/// pool, and with exactly the expanded ids the scheduler receives once
/// pushed.
#[test]
fn mm_request_goes_to_pool_then_encoded_pushes_to_channel() {
    let (mut intake, _detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    let pushed = intake.to_scheduler_tx.pushed();
    let queued_after = std::time::Instant::now();
    let mut req = mm_pretokenized_req("mm-1");
    if let RequestKind::Generate(g) = &mut req.kind {
        g.unpushed = Some(pushed.accept(3));
    }
    intake.drive(req);

    // The whole request is in the pool, in `Encoding`; nothing on the channel yet.
    let mut req = mm_rx.try_recv().expect("mm pool must receive the request");
    assert_eq!(req.rid.as_str(), "mm-1");
    assert!(
        matches!(req.state, RequestState::Encoding),
        "{:?}",
        req.state
    );
    let RequestKind::Generate(g) = &mut req.kind else {
        panic!("generate")
    };
    assert_eq!(
        g.input_ids.as_deref(),
        Some(&[7, 1, 8][..]),
        "the client's ids, unexpanded"
    );
    let mm = g.mm.as_deref().expect("media travels with the request");
    assert_eq!(
        mm.image_data.first().and_then(|item| item.source()),
        Some("data:image/jpeg;base64,xxxx")
    );
    // The processor learns when the request queued for a worker.
    assert!(mm.admission.queued_at.is_some_and(|at| at >= queued_after));
    assert!(consumer.drain(16).is_empty(), "in the pool, not queued");
    assert_eq!(pushed.get(), (1, 3), "held: the client's ids");

    // The worker returns the final expanded ids -> pushed to the channel.
    encode_like_worker(&mut req, vec![5, 6, 7, 8], Vec::new());
    intake.drive(req);
    let batch = consumer.drain(16);
    assert_eq!(batch.len(), 1);
    assert_eq!(
        ids_len(&batch[0]),
        4,
        "expanded ids ride the input_ids buffer"
    );
    assert_eq!(
        pushed.get(),
        (1, 4),
        "pushed: the ids the scheduler receives"
    );
}

/// A request that asks for its prompt ids finds the final (expanded) ids in
/// its slot once pushed to the scheduler, or once back from the mm pool after
/// an abort, which then reports them; none are left before, or for a request
/// that did not ask.
#[test]
fn requested_prompt_ids_are_left_once_final() {
    for (requested, aborted) in [(false, false), (true, false), (true, true)] {
        let case = format!("requested={requested} aborted={aborted}");
        let (mut intake, _detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
        let mut req = mm_pretokenized_req("mm-ids");
        let slot = requested.then(crate::message::request::PromptTokenIdsSlot::default);
        if let RequestKind::Generate(g) = &mut req.kind {
            g.prompt_token_ids = slot.clone();
        }
        intake.drive(req);
        let mut req = mm_rx.try_recv().expect("mm pool must receive the request");
        assert!(
            slot.as_ref().is_none_or(|slot| slot.get().is_none()),
            "{case}"
        );
        if aborted {
            intake.on_abort(AbortSource::Guard("mm-ids".to_string().into()));
        }
        encode_like_worker(&mut req, vec![5, 6, 7, 8], Vec::new());
        intake.drive(req);

        assert_eq!(consumer.drain(16).len(), usize::from(!aborted), "{case}");
        if let Some(slot) = slot {
            assert_eq!(
                slot.get().map(|ids| &ids[..]),
                Some(&[5, 6, 7, 8][..]),
                "{case}"
            );
        }
    }
}

/// A text prompt's ids from the tokenizer pool are final once intake has
/// fitted them to the context: they are left as it pushes the request, or as
/// it drops one aborted while in the pool, truncated under auto-truncation.
#[test]
fn tokenizer_pool_return_leaves_fitted_prompt_ids() {
    for (aborted, truncating) in [(false, false), (true, false), (false, true), (true, true)] {
        let case = format!("aborted={aborted} truncating={truncating}");
        let (mut intake, tok_rx, _mm_rx, consumer, _detok_rx) = make_intake_with_tokenizer(false);
        if truncating {
            intake.limits.max_req_input_len = 2;
            intake.limits.allow_auto_truncate = true;
        }
        let (tx, _rx) = mpsc::channel(8);
        let slot = crate::message::request::PromptTokenIdsSlot::default();
        intake.drive(Request {
            rid: "text-ids".to_string().into(),
            state: RequestState::Received,
            sink: ResponseSink::Local(tx),
            kind: RequestKind::Generate(Box::new(GenerateRequest {
                rid: "text-ids".to_string().into(),
                text: Some("hi".into()),
                prompt_token_ids: Some(slot.clone()),
                ..Default::default()
            })),
        });
        let mut req = tok_rx.try_recv().expect("text goes to the tokenizer pool");
        if aborted {
            intake.on_abort(AbortSource::Guard("text-ids".to_string().into()));
        }
        // The pool fills the ids and advances the FSM, as `TokenizerWorker` does.
        if let RequestKind::Generate(g) = &mut req.kind {
            g.input_ids = Some(vec![7, 1, 8]);
        }
        req.state.apply(Event::TokenizeDone).unwrap();
        intake.drive(req);

        assert_eq!(consumer.drain(16).len(), usize::from(!aborted), "{case}");
        let expected: &[i64] = if truncating { &[7, 1] } else { &[7, 1, 8] };
        assert_eq!(slot.get().map(|ids| &ids[..]), Some(expected), "{case}");
    }
}

/// A multimodal *text* prompt visits the tokenizer pool first
/// (`Tokenizing { then: Encode }`), then the mm pool in `Encoding` carrying the
/// tokenizer's ids -- the MM worker never sees text. `Encoded` then -> channel.
#[test]
fn mm_text_prompt_tokenizes_then_encodes() {
    let (mut intake, tok_rx, mm_rx, consumer, _detok_rx) = make_intake_with_tokenizer(true);
    intake.drive(mm_generate_req("mm-t"));

    // In the pool, not the mm channel, not the scheduler channel.
    let mut req = tok_rx
        .try_recv()
        .expect("text prompt must go to the tokenizer pool");
    assert!(
        matches!(
            req.state,
            RequestState::Tokenizing {
                then: AfterTokenize::Encode
            }
        ),
        "{:?}",
        req.state
    );
    assert!(
        mm_rx.try_recv().is_err(),
        "nothing submitted to the mm pool yet"
    );
    assert!(consumer.drain(16).is_empty(), "nothing queued");

    // The pool fills the ids and advances the FSM, as `TokenizerWorker` does.
    if let RequestKind::Generate(g) = &mut req.kind {
        g.input_ids = Some(vec![7, 1, 8]);
    }
    req.state.apply(Event::TokenizeDone).unwrap();
    assert!(matches!(req.state, RequestState::Encoding));
    intake.drive(req);

    let mut req = mm_rx
        .try_recv()
        .expect("mm pool must receive the tokenized request");
    assert_eq!(req.rid.as_str(), "mm-t");
    assert!(
        matches!(req.state, RequestState::Encoding),
        "{:?}",
        req.state
    );
    let RequestKind::Generate(g) = &mut req.kind else {
        panic!("generate")
    };
    assert_eq!(
        g.input_ids.as_deref(),
        Some(&[7, 1, 8][..]),
        "the tokenizer's ids, unexpanded"
    );
    assert!(consumer.drain(16).is_empty(), "in the pool, not queued");

    encode_like_worker(&mut req, vec![7, 1, 1, 1, 1, 8], Vec::new());
    intake.drive(req);
    let batch = consumer.drain(16);
    assert_eq!(batch.len(), 1);
    assert_eq!(
        ids_len(&batch[0]),
        6,
        "expanded ids ride the input_ids buffer"
    );
}

/// A worker failure comes back as `Failed`; intake rejects it (deregister,
/// not push to channel).
#[test]
fn mm_failure_rejects_returned_request() {
    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake();
    intake.drive(mm_pretokenized_req("mm-2"));
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Register { .. })),
        "registered before the pool hop",
    );

    let mut req = mm_rx.try_recv().expect("sent to the mm pool");
    req.state
        .apply(Event::Error(Error::Encode(MediaError::Client(
            "bad image".into(),
        ))))
        .unwrap();
    intake.drive(req);
    assert!(
        matches!(detok_rx.try_recv(), Ok(DetokMsg::Deregister { rid })
                if rid.as_str() == "mm-2"),
        "mm failure must deregister",
    );
    assert!(consumer.drain(16).is_empty(), "nothing queued");
}

/// On a non-multimodal model (`MmDispatch::enabled == false`), image_data is silently
/// ignored and the request tokenizes as plain text — the Python
/// TokenizerManager behavior when `mm_processor is None`.
#[test]
fn mm_fields_ignored_when_disabled() {
    let (mut intake, tok_rx, mm_rx, _consumer, _detok_rx) = make_intake_with_tokenizer(false);

    intake.drive(mm_generate_req("mm-3"));
    assert!(
        mm_rx.try_recv().is_err(),
        "mm disabled: nothing submitted to the mm channel",
    );
    let req = tok_rx
        .try_recv()
        .expect("request must fall through to plain tokenization");
    assert!(
        matches!(
            req.state,
            RequestState::Tokenizing {
                then: AfterTokenize::PreSend
            }
        ),
        "plain text: the pool return goes straight to the pre-send checks"
    );
}

/// Under `skip_tokenizer_init` a text + image prompt will return 400.
#[test]
fn mm_text_prompt_under_skip_tokenizer_init_is_a_400() {
    let limits = Limits {
        skip_tokenizer_init: true,
        ..test_limits()
    };
    let (mut intake, detok_rx, consumer, _tm_tx, mm_rx) = make_intake_with(limits);
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = mm_generate_req("mm-skip");
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);

    let Ok(ResponseItem::Error(err)) = rx.try_recv() else {
        panic!("expected a terminal error frame");
    };
    assert!(matches!(err, Error::Validation(_)), "{err}");
    assert!(err.to_string().contains("must provide input_ids"), "{err}");
    assert!(detok_rx.try_recv().is_err(), "rejected before registration");
    assert!(mm_rx.try_recv().is_err(), "never reaches the mm pool");
    assert!(consumer.drain(16).is_empty(), "never reaches the channel");

    // With ids the same request is admitted: Tokenizing is a no-op hop and it
    // parks in Encoding.
    let (tx, mut rx) = mpsc::channel(8);
    let mut req = mm_pretokenized_req("mm-skip-ids");
    req.sink = ResponseSink::Local(tx);
    intake.drive(req);
    assert!(rx.try_recv().is_err(), "no error frame");
    assert!(mm_rx.try_recv().is_ok(), "submitted to the mm pool");
}

fn retirement_control(target: &Rid) -> (Request, mpsc::Receiver<ResponseItem>) {
    let (tx, rx) = mpsc::channel(8);
    let control = Request {
        rid: Rid::from("corr"),
        state: RequestState::Queued,
        sink: ResponseSink::Local(tx),
        kind: RequestKind::Control(Box::new(ControlRequest::CancellationRetirementReq(
            crate::message::io_struct::CancellationRetirementReq::new(
                "corr".into(),
                "rust-op".into(),
                target.as_str().into(),
                Some(target.as_str().into()),
            ),
        ))),
    };
    (control, rx)
}

/// A generation still in Intake preprocessing is fenced locally: the delayed
/// return cannot reach the scheduler, and the retirement control gets a
/// positive local receipt without a ring push.
#[test]
fn retirement_control_fences_delayed_intake_request_locally() {
    let (mut intake, detok_rx, consumer, _tm_tx, _mm_rx) = make_intake();
    let target = Rid::from("internal-target");
    intake.request_states.insert(
        target.clone(),
        RequestState::Tokenizing {
            then: AfterTokenize::PreSend,
        },
    );
    let (control, mut rx) = retirement_control(&target);
    intake.push_control_to_channel(control);

    let Ok(ResponseItem::Control(payload)) = rx.try_recv() else {
        panic!("expected local retirement control reply");
    };
    let decoded =
        crate::message::io_struct::CancellationRetirementOutput::decode(&payload).unwrap();
    assert_eq!(
        decoded.status,
        crate::message::io_struct::CancellationRetirementStatus::Retired
    );
    assert_eq!(decoded.cancellation_id, "rust-op");
    assert_eq!(decoded.rid, "corr");
    assert!(consumer.drain(8).is_empty(), "must not reach the scheduler");
    assert!(matches!(
        intake.request_states.get(&target),
        Some(RequestState::Aborted)
    ));

    // Delayed return of the fenced generation is dropped, not forwarded.
    let (tx, mut rx) = mpsc::channel(8);
    let mut delayed = generate_req(7, SamplingParams::default());
    delayed.rid = target.clone();
    delayed.state = RequestState::PreSendValidating;
    delayed.sink = ResponseSink::Local(tx);
    if let RequestKind::Generate(g) = &mut delayed.kind {
        g.rid = target.clone();
    }
    intake.drive(delayed);
    assert!(rx.try_recv().is_err(), "dropped fenced generation");
    assert!(
        consumer.drain(8).is_empty(),
        "still never reaches scheduler"
    );

    // Local cleanup after positive proof: detok deregister only, never AbortReq.
    intake.on_abort(AbortSource::Local(target.clone()));
    assert!(consumer.drain(8).is_empty(), "Local must not emit AbortReq");
    let _ = detok_rx;
}

#[test]
fn retirement_control_requires_scheduler_proof_on_decode() {
    let (mut intake, _detok_rx, consumer, _tm_tx, _mm_rx) = make_intake_with(Limits {
        is_disaggregation: true,
        ..test_limits()
    });
    let target = Rid::from("internal-decode-target");
    intake.request_states.insert(
        target.clone(),
        RequestState::Tokenizing {
            then: AfterTokenize::PreSend,
        },
    );
    let (control, mut rx) = retirement_control(&target);
    intake.push_control_to_channel(control);

    assert!(rx.try_recv().is_err(), "no local receipt on Decode");
    assert_eq!(consumer.drain(8).len(), 1, "control goes to the scheduler");
    assert!(matches!(
        intake.request_states.get(&target),
        Some(RequestState::Tokenizing { .. })
    ));
}

/// The detok shard learns about stop strings at `Register`, which runs before
/// `normalize`: both the API aliases and the normalized fields count, and empty
/// strings do not.
#[test]
fn has_stop_strings_reads_aliases_and_normalized_fields() {
    let parse = |json: &str| serde_json::from_str::<SamplingParams>(json).expect("parses");
    assert!(!has_stop_strings(&parse("{}")));
    assert!(!has_stop_strings(&parse(r#"{"stop": [""]}"#)));
    assert!(has_stop_strings(&parse(r#"{"stop": "STéOP"}"#)));
    assert!(has_stop_strings(&parse(r#"{"stop": ["", "x"]}"#)));
    assert!(has_stop_strings(&parse(r#"{"stop_regex": "\\d{3}"}"#)));
    let mut normalized = parse(r#"{"stop": "x"}"#);
    normalized.normalize(false, 1000).expect("normalizes");
    assert!(normalized.stop.is_none());
    assert!(has_stop_strings(&normalized));
}
