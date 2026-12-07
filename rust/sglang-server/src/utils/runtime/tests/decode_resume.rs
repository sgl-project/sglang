use super::*;
use crate::api_server::SnapshotFile;
use crate::api_server::grpc::retained_generate::Limits;
use crate::message::config::DisaggregationMode;
use proto::generate_stream_item::Item;
use std::net::SocketAddr;
use std::time::Duration;
use tonic::{Code, Streaming};

type Client = SglangServiceClient<tonic::transport::Channel>;
type Stream = Streaming<proto::GenerateStreamItem>;

fn decode(limits: Limits) -> (Runtime, SocketAddr) {
    start_decode(Some(limits), test_server_args())
}

fn start_decode(limits: Option<Limits>, args: ServerArgs) -> (Runtime, SocketAddr) {
    let (http, grpc) = free_loopback_addrs();
    let mut cfg = test_config(http, Some(grpc));
    cfg.server_args = Arc::new(ServerArgs {
        disaggregation_mode: DisaggregationMode::Decode,
        ..args
    });
    let rt = start_with_resume(cfg, None, limits).expect("start Decode listener");
    take_startup_freeze_gc(&rt);
    (rt, grpc)
}

fn reporting_decode(
    limits: Option<Limits>,
    rank: u32,
    file: &SnapshotFile,
) -> (Runtime, SocketAddr) {
    let mut args = test_server_args();
    args.deployment_info.dp_size = 2;
    args.deployment_info.dp_rank = Some(rank);
    args.load_snapshot_path = Some(file.0.display().to_string());
    args.load_snapshot_dp_rank = rank as usize;
    args.load_snapshot_dp_size = 2;
    start_decode(limits, args)
}

async fn read_capacity(client: &mut Client) -> Option<proto::DecodeReplayCapacity> {
    client
        .get_load(proto::GetLoadRequest {
            include_decode_replay_capacity: true,
            ..Default::default()
        })
        .await
        .unwrap()
        .into_inner()
        .decode_replay_capacity
}

fn run(test: impl std::future::Future<Output = ()>) {
    tokio::runtime::Builder::new_current_thread()
        .enable_all()
        .build()
        .unwrap()
        .block_on(async {
            tokio::time::timeout(Duration::from_secs(20), test)
                .await
                .unwrap()
        });
}

fn request(rid: &str) -> proto::GenerateRequest {
    let opt_i64 = |value| proto::OptionalInt64OrList {
        value: Some(proto::optional_int64_or_list::Value::One(
            proto::OptionalInt64 { value: Some(value) },
        )),
    };
    proto::GenerateRequest {
        bootstrap_host: Some(proto::OptionalStringOrList {
            value: Some(proto::optional_string_or_list::Value::One(
                proto::OptionalString {
                    value: Some("127.0.0.1".into()),
                },
            )),
        }),
        bootstrap_port: Some(opt_i64(8998)),
        bootstrap_room: Some(opt_i64(1234)),
        enable_resume: Some(true),
        ..grpc_ids_request(&[1, 2, 3], rid)
    }
}

async fn attached(stream: &mut Stream, cursor: u64) -> proto::GenerationLease {
    let first = stream.message().await.unwrap().unwrap();
    assert_eq!(first.sequence, 0);
    let Some(Item::Attached(attachment)) = first.item else {
        panic!("expected attachment, got {first:?}");
    };
    assert_eq!(attachment.acknowledged_through, cursor);
    attachment.lease.unwrap()
}

fn resume(lease: &proto::GenerationLease, after_seq: u64) -> proto::ResumeGenerateRequest {
    proto::ResumeGenerateRequest {
        handle: lease.handle.clone(),
        after_seq,
    }
}

fn ack(lease: &proto::GenerationLease, through_seq: u64) -> proto::AckGenerationRequest {
    proto::AckGenerationRequest {
        lease: Some(lease.clone()),
        through_seq,
    }
}

async fn confirm(client: &mut Client, lease: &proto::GenerationLease, through: u64) {
    let reply = client.ack_generation(ack(lease, through)).await.unwrap();
    assert_eq!(reply.into_inner().acknowledged_through, through);
}

fn next_scheduler_message(rt: &Runtime) -> (String, String) {
    assert!(
        rt.to_scheduler_rx.wait(Duration::from_secs(3)),
        "no scheduler input"
    );
    let mut messages = rt.to_scheduler_rx.drain(1);
    let first = messages.pop().unwrap();
    let header = rmpv::decode::read_value(&mut &first.header[..]).unwrap();
    (
        header[0].as_str().unwrap().to_owned(),
        scheduler_rid(&first.header),
    )
}

fn only_generate(rt: &Runtime) -> String {
    let (kind, rid) = next_scheduler_message(rt);
    assert_eq!(kind, "TokenizedGenerateReqInput");
    rid
}

fn no_scheduler_messages(rt: &Runtime) {
    assert!(
        !rt.to_scheduler_rx.wait(Duration::from_millis(60)),
        "unexpected extra scheduler input"
    );
}

fn emit(rt: &Runtime, rid: &str, ids: &[i64], terminal: bool) {
    assert!(
        rt.from_scheduler_tx
            .push(token_frame(rid.into(), ids, terminal))
    );
}

async fn wait_detached_at(rt: &Runtime, lease: &proto::GenerationLease, seq: u64) {
    let registry = rt.resume_registry.as_ref().unwrap();
    let handle = lease.handle.as_ref().unwrap();
    tokio::time::timeout(Duration::from_secs(2), async {
        while registry.detached_at(handle) != Some(seq) {
            tokio::time::sleep(Duration::from_millis(2)).await;
        }
    })
    .await
    .expect("server did not observe the disconnected subscription and detached progress");
}

async fn next_frame(stream: &mut Stream, sequence: u64) -> (Vec<i64>, bool) {
    let item = stream.message().await.unwrap().unwrap();
    assert_eq!(item.sequence, sequence);
    let Some(Item::Frame(frame)) = item.item else {
        panic!("expected generation frame, got {item:?}");
    };
    (
        frame.output_ids.unwrap_or_default().ids,
        frame.meta_info.unwrap().finish_reason.is_some(),
    )
}

async fn expect_terminal_error(stream: &mut Stream, sequence: u64, kind: &str) {
    let item = stream.message().await.unwrap().unwrap();
    assert_eq!(item.sequence, sequence);
    let Some(Item::Error(error)) = item.item else {
        panic!("expected generation error, got {item:?}");
    };
    assert_eq!(error.error.unwrap().r#type.as_deref(), Some(kind));
    assert!(stream.message().await.unwrap().is_none());
}

#[test]
fn grpc_resume_recovers_1300_tokens_from_one_scheduler_execution() {
    run(async {
        let (rt, address) = decode(Limits::default());
        let mut client = connect_grpc(address).await;
        let request = request("resume-1300");
        let mut stream = client.generate(request).await.unwrap().into_inner();
        let original = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        let mut committed = Vec::new();
        let mut terminals = 0;
        // Every test frame carries 10 tokens. The ACK cursor counts frames.
        for seq in 1..=80 {
            let ids: Vec<_> = (seq * 10 - 9..=seq * 10).collect();
            emit(&rt, &rid, &ids, false);
            let (tokens, terminal) = next_frame(&mut stream, seq as u64).await;
            assert_eq!(tokens, ids);
            assert!(!terminal);
            committed.extend(tokens);
            confirm(&mut client, &original, seq as u64).await;
        }
        assert_eq!(committed.len(), 800);
        drop(stream);
        drop(client);
        wait_detached_at(&rt, &original, 80).await;
        no_scheduler_messages(&rt);
        for seq in 81..=100 {
            emit(
                &rt,
                &rid,
                &(seq * 10 - 9..=seq * 10).collect::<Vec<_>>(),
                false,
            );
        }
        wait_detached_at(&rt, &original, 100).await;
        no_scheduler_messages(&rt);

        let mut client = connect_grpc(address).await;
        let mut stream = client
            .resume_generate(resume(&original, 80))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 80).await;
        assert_eq!(original.handle, lease.handle);
        assert_eq!(lease.fence, original.fence + 1);
        for seq in 81..=130 {
            if seq > 100 {
                emit(
                    &rt,
                    &rid,
                    &(seq * 10 - 9..=seq * 10).collect::<Vec<_>>(),
                    seq == 130,
                );
            }
            let (tokens, terminal) = next_frame(&mut stream, seq as u64).await;
            assert_eq!(terminal, seq == 130);
            terminals += usize::from(terminal);
            committed.extend(tokens);
            confirm(&mut client, &lease, seq as u64).await;
        }
        assert!(stream.message().await.unwrap().is_none());
        no_scheduler_messages(&rt);
        assert_eq!(committed, (1..=1300).collect::<Vec<_>>());
        assert_eq!(committed.len() - 800, 500);
        assert_eq!(terminals, 1);
        println!(
            "DECODE_RESUME_PASS tokens=1300 acked_before_disconnect=800 generated_detached=200 replay_suffix=500 ingress_generate=1 ingress_abort=0 successful_terminals=1 cursor=80-130 fence={}-{}",
            original.fence, lease.fence
        );
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_ack_loss_and_takeover_fence() {
    run(async {
        let (rt, address) = decode(Limits::default());
        let mut first = connect_grpc(address).await;
        let mut old = first
            .generate(request("same-rid"))
            .await
            .unwrap()
            .into_inner();
        let original = attached(&mut old, 0).await;
        let rid = only_generate(&rt);
        emit(&rt, &rid, &[21, 22], false);
        assert_eq!(next_frame(&mut old, 1).await, (vec![21, 22], false));
        assert_eq!(
            first
                .ack_generation(ack(&original, 2))
                .await
                .unwrap_err()
                .code(),
            Code::OutOfRange
        );

        // Client committed frame 1 but lost the request before the server saw it.
        let mut next = connect_grpc(address).await;
        let cursor = next
            .resume_generate(resume(&original, 1))
            .await
            .unwrap_err();
        assert_eq!(cursor.code(), Code::FailedPrecondition);
        assert_eq!(
            cursor
                .metadata()
                .get("sglang-acknowledged-through")
                .unwrap(),
            "0"
        );
        let mut wrong_rank = resume(&original, 0);
        wrong_rank.handle.as_mut().unwrap().dp_rank += 1;
        assert_eq!(
            next.resume_generate(wrong_rank).await.unwrap_err().code(),
            Code::FailedPrecondition
        );
        let mut stream = next
            .resume_generate(resume(&original, 0))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        assert_eq!(lease.fence, original.fence + 1);
        assert_eq!(old.message().await.unwrap_err().code(), Code::Aborted);
        assert_eq!(
            first
                .ack_generation(ack(&original, 1))
                .await
                .unwrap_err()
                .code(),
            Code::Aborted
        );
        assert_eq!(
            first
                .abort(proto::AbortRequest {
                    lease: Some(original.clone()),
                    ..Default::default()
                })
                .await
                .unwrap_err()
                .code(),
            Code::Aborted
        );
        drop(old);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![21, 22], false));

        // Same public RID can still identify another, ordinary execution. Bare
        // Abort reaches that execution, and the protected caller keeps running.
        let mut ordinary = request("same-rid");
        ordinary.enable_resume = None;
        let ordinary_stream = first.generate(ordinary).await.unwrap().into_inner();
        let other = only_generate(&rt);
        assert_ne!(other, rid);
        let nack = first
            .abort(proto::AbortRequest {
                rid: "same-rid".into(),
                ..Default::default()
            })
            .await
            .unwrap();
        assert!(nack.into_inner().success);
        assert_eq!(next_scheduler_message(&rt), ("AbortReq".into(), other));
        drop(ordinary_stream);
        assert!(
            !first
                .abort(proto::AbortRequest {
                    abort_all: true,
                    ..Default::default()
                })
                .await
                .unwrap()
                .into_inner()
                .success
        );

        // Server processed the ACK, but the client discarded the response.
        drop(next.ack_generation(ack(&lease, 1)).await.unwrap());
        let cursor = first.resume_generate(resume(&lease, 0)).await.unwrap_err();
        assert_eq!(cursor.code(), Code::FailedPrecondition);
        assert_eq!(
            cursor
                .metadata()
                .get("sglang-acknowledged-through")
                .unwrap(),
            "1"
        );
        let mut resumed = first
            .resume_generate(resume(&lease, 1))
            .await
            .unwrap()
            .into_inner();
        let winner = attached(&mut resumed, 1).await;
        assert_eq!(winner.fence, lease.fence + 1);
        assert_eq!(
            first
                .ack_generation(ack(&winner, 0))
                .await
                .unwrap()
                .into_inner()
                .acknowledged_through,
            1
        );
        assert_eq!(stream.message().await.unwrap_err().code(), Code::Aborted);
        emit(&rt, &rid, &[23], true);
        assert_eq!(next_frame(&mut resumed, 2).await, (vec![23], true));
        assert!(resumed.message().await.unwrap().is_none());
        confirm(&mut first, &winner, 2).await;
        confirm(&mut first, &winner, 2).await;
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_expiry_restart_and_admission_capacity() {
    run(async {
        let limits = Limits {
            executions: 1,
            disconnect_lease: Duration::from_millis(600),
            ..Limits::default()
        };
        let (rt, address) = decode(limits);
        let mut client = connect_grpc(address).await;
        let mut stream = client
            .generate(request("lease-expiry"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        assert_eq!(
            client.generate(request("full")).await.unwrap_err().code(),
            Code::ResourceExhausted
        );
        no_scheduler_messages(&rt);
        let mut ordinary = request("ordinary-while-full");
        ordinary.enable_resume = None;
        let mut ordinary = client.generate(ordinary).await.unwrap().into_inner();
        emit(&rt, &only_generate(&rt), &[7], true);
        assert_eq!(next_frame(&mut ordinary, 0).await, (vec![7], true));
        assert!(ordinary.message().await.unwrap().is_none());
        drop(ordinary);
        drop(stream);
        drop(client);
        wait_detached_at(&rt, &lease, 0).await;
        no_scheduler_messages(&rt);
        // Observe the autonomous expiry abort before sending another RPC.
        assert_eq!(next_scheduler_message(&rt), ("AbortReq".into(), rid));
        let mut client = connect_grpc(address).await;
        assert_eq!(
            client
                .resume_generate(resume(&lease, 0))
                .await
                .unwrap_err()
                .code(),
            Code::NotFound
        );
        let mut stream = client
            .generate(request("slot-reused"))
            .await
            .unwrap()
            .into_inner();
        let before_boot = attached(&mut stream, 0).await;
        emit(&rt, &only_generate(&rt), &[9], true);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![9], true));
        confirm(&mut client, &before_boot, 1).await;
        assert!(stream.message().await.unwrap().is_none());
        no_scheduler_messages(&rt);
        rt.request_shutdown();
        drop(rt);
        drop(client);

        let (rt, address) = decode(limits);
        let mut client = connect_grpc(address).await;
        assert_eq!(
            client
                .resume_generate(resume(&before_boot, 1))
                .await
                .unwrap_err()
                .code(),
            Code::NotFound
        );
        let mut stream = client
            .generate(request("new-boot"))
            .await
            .unwrap()
            .into_inner();
        let after_boot = attached(&mut stream, 0).await;
        assert_ne!(
            before_boot.handle.unwrap().instance_id,
            after_boot.handle.unwrap().instance_id
        );
        emit(&rt, &only_generate(&rt), &[10], true);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![10], true));
        assert!(stream.message().await.unwrap().is_none());
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_unacknowledged_terminals_hold_admission_slots() {
    // Consume the entire response without acknowledging its terminal frame.
    async fn finish(
        rt: &Runtime,
        client: &mut Client,
        rid: &str,
        token: i64,
    ) -> proto::GenerationLease {
        let mut stream = client.generate(request(rid)).await.unwrap().into_inner();
        let lease = attached(&mut stream, 0).await;
        let scheduler_rid = only_generate(rt);
        emit(rt, &scheduler_rid, &[token], true);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![token], true));
        assert!(stream.message().await.unwrap().is_none());
        lease
    }

    run(async {
        let snapshot = SnapshotFile::new(2);
        let (rt, addr) = reporting_decode(
            Some(Limits {
                executions: 2,
                ..Limits::default()
            }),
            0,
            &snapshot,
        );
        let mut client = connect_grpc(addr).await;
        assert!(
            client
                .get_load(proto::GetLoadRequest::default())
                .await
                .unwrap()
                .into_inner()
                .decode_replay_capacity
                .is_none()
        );
        let initial = read_capacity(&mut client).await.unwrap();
        assert_eq!(initial.available_slots, 2);
        let first = finish(&rt, &mut client, "first", 11).await;
        assert_eq!(read_capacity(&mut client).await.unwrap().available_slots, 1);
        let second = finish(&rt, &mut client, "second", 22).await;
        assert_eq!(read_capacity(&mut client).await.unwrap().available_slots, 0);

        let rejected = client.generate(request("third")).await.unwrap_err();
        assert_eq!(rejected.code(), Code::ResourceExhausted);
        no_scheduler_messages(&rt);

        confirm(&mut client, &first, 1).await;
        assert_eq!(read_capacity(&mut client).await.unwrap().available_slots, 1);
        let third = finish(&rt, &mut client, "third", 33).await;
        let mut reader = connect_grpc(addr).await;
        let full = read_capacity(&mut reader).await.unwrap();
        assert_eq!(full.pool_id, initial.pool_id);
        assert_eq!(full.available_slots, 0);
        let mut stream = reader
            .resume_generate(resume(&second, 0))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        assert_eq!(lease.handle, second.handle);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![22], true));
        assert!(stream.message().await.unwrap().is_none());
        confirm(&mut reader, &lease, 1).await;
        confirm(&mut client, &third, 1).await;
        no_scheduler_messages(&rt);

        // Prompt ACKs allow more completed requests than the slot limit.
        for token in 1..=3 {
            let lease = finish(&rt, &mut client, &format!("prompt-ack-{token}"), token).await;
            confirm(&mut client, &lease, 1).await;
            assert_eq!(read_capacity(&mut client).await.unwrap(), initial);
        }
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_capacity_is_scoped_to_the_decode_pool() {
    run(async {
        let snapshot = SnapshotFile::from_payloads(&[0, 1].map(|rank| {
            rmp_serde::to_vec_named(&serde_json::json!({"dp_rank": rank, "timestamp": 1.25}))
                .unwrap()
        }));
        let limits = Some(Limits {
            executions: 1,
            ..Limits::default()
        });
        let (first_rt, first_addr) = reporting_decode(limits, 0, &snapshot);
        let (second_rt, second_addr) = reporting_decode(limits, 1, &snapshot);
        let mut first = connect_grpc(first_addr).await;
        let mut second = connect_grpc(second_addr).await;
        let mut held = first.generate(request("held")).await.unwrap().into_inner();
        let first_lease = attached(&mut held, 0).await;
        emit(&first_rt, &only_generate(&first_rt), &[5], true);
        assert_eq!(next_frame(&mut held, 1).await, (vec![5], true));
        let full = read_capacity(&mut first).await.unwrap();
        let free = read_capacity(&mut second).await.unwrap();
        assert_ne!(full.pool_id, free.pool_id);
        assert_eq!((full.available_slots, free.available_slots), (0, 1));

        // Select directly from the two gRPC reports before dispatch.
        let mut candidates = [(first, full, 0), (second, free, 1)];
        let (target, _, rank) = candidates
            .iter_mut()
            .find(|(_, cap, _)| cap.available_slots > 0)
            .unwrap();
        let mut req = request("new");
        req.routed_dp_rank = Some(*rank);
        let mut stream = target.generate(req).await.unwrap().into_inner();
        let lease = attached(&mut stream, 0).await;
        assert_eq!(lease.handle.as_ref().unwrap().dp_rank, 1);
        emit(&second_rt, &only_generate(&second_rt), &[7], true);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![7], true));
        confirm(target, &lease, 1).await;
        no_scheduler_messages(&first_rt);
        confirm(&mut candidates[0].0, &first_lease, 1).await;
        no_scheduler_messages(&second_rt);
        first_rt.request_shutdown();
        second_rt.request_shutdown();

        let (disabled, addr) = reporting_decode(None, 0, &snapshot);
        assert!(read_capacity(&mut connect_grpc(addr).await).await.is_none());
        disabled.request_shutdown();
    });
}

#[test]
fn grpc_resume_replay_limit_records_error_and_reclaims_slot() {
    run(async {
        let (rt, address) = decode(Limits {
            executions: 1,
            frames_per_execution: 2,
            ..Limits::default()
        });
        let mut client = connect_grpc(address).await;
        let mut stream = client
            .generate(request("over-limit"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        emit(&rt, &rid, &[8], false);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![8], false));
        emit(&rt, &rid, &[9], false);
        expect_terminal_error(&mut stream, 2, "REPLAY_LIMIT").await;
        assert_eq!(next_scheduler_message(&rt), ("AbortReq".into(), rid));
        // Leave the error terminal unacknowledged and read it on a new stream.
        let mut next = connect_grpc(address).await;
        let mut replay = next
            .resume_generate(resume(&lease, 0))
            .await
            .unwrap()
            .into_inner();
        let new_lease = attached(&mut replay, 0).await;
        assert_eq!(next_frame(&mut replay, 1).await, (vec![8], false));
        expect_terminal_error(&mut replay, 2, "REPLAY_LIMIT").await;
        confirm(&mut next, &new_lease, 2).await;
        let mut stream = next
            .generate(request("slot-after-error-ack"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        emit(&rt, &only_generate(&rt), &[10], true);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![10], true));
        confirm(&mut next, &lease, 1).await;
        assert!(stream.message().await.unwrap().is_none());
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_terminal_replays_after_disconnect_and_ack_is_idempotent() {
    run(async {
        let (rt, address) = decode(Limits {
            executions: 1,
            ..Limits::default()
        });
        let mut client = connect_grpc(address).await;
        let mut stream = client
            .generate(request("terminal-replay"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        emit(&rt, &rid, &[], false);
        assert_eq!(next_frame(&mut stream, 1).await, (vec![], false));
        confirm(&mut client, &lease, 1).await;
        emit(&rt, &rid, &[11, 12], true);
        assert_eq!(next_frame(&mut stream, 2).await, (vec![11, 12], true));
        drop(stream);
        drop(client);
        let mut next = connect_grpc(address).await;
        let mut stream = next
            .resume_generate(resume(&lease, 1))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 1).await;
        assert_eq!(next_frame(&mut stream, 2).await, (vec![11, 12], true));
        drop(next.ack_generation(ack(&lease, 2)).await.unwrap());
        assert!(stream.message().await.unwrap().is_none());
        assert_eq!(
            rt.resume_registry
                .as_ref()
                .unwrap()
                .replay_capacity(lease.handle.as_ref().unwrap()),
            0,
        );
        let mut empty = next
            .resume_generate(resume(&lease, 2))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut empty, 2).await;
        assert!(empty.message().await.unwrap().is_none());
        confirm(&mut next, &lease, 2).await;
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}

#[test]
fn grpc_resume_timeout_and_current_lease_abort_are_terminal() {
    run(async {
        let (rt, address) = decode(Limits {
            execution_timeout: Duration::from_millis(700),
            ..Limits::default()
        });
        let mut client = connect_grpc(address).await;
        let mut stream = client
            .generate(request("abort-with-lease"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        assert!(
            client
                .abort(proto::AbortRequest {
                    lease: Some(lease.clone()),
                    ..Default::default()
                })
                .await
                .unwrap()
                .into_inner()
                .success
        );
        expect_terminal_error(&mut stream, 1, "CANCELLED").await;
        assert_eq!(next_scheduler_message(&rt), ("AbortReq".into(), rid));
        confirm(&mut client, &lease, 1).await;

        let mut stream = client
            .generate(request("producer-timeout"))
            .await
            .unwrap()
            .into_inner();
        let lease = attached(&mut stream, 0).await;
        let rid = only_generate(&rt);
        expect_terminal_error(&mut stream, 1, "DEADLINE_EXCEEDED").await;
        assert_eq!(next_scheduler_message(&rt), ("AbortReq".into(), rid));
        confirm(&mut client, &lease, 1).await;
        no_scheduler_messages(&rt);
        rt.request_shutdown();
    });
}
