//! Ownership fencing over gRPC: only the current owner's grant submits or
//! cancels work, and only the admin key moves the grant.

use tonic::Status;

use super::*;

const GRANT: &str = "sglang-ownership-grant";
const EPOCH: &str = "sglang-ownership-epoch";

fn fenced() -> Harness {
    Harness::build(
        4,
        false,
        Duration::from_secs(1),
        true,
        None,
        ServerArgs {
            ownership_fencing: true,
            ..test_server_args()
        },
    )
}

fn with_grant<T>(body: T, grant: &str) -> Request<T> {
    let mut request = Request::new(body);
    request.metadata_mut().insert(GRANT, grant.parse().unwrap());
    request
}

fn code<T>(result: Result<T, Status>) -> Code {
    match result {
        Ok(_) => panic!("expected an error status"),
        Err(status) => status.code(),
    }
}

fn transfer_request(h: &Harness, expected_epoch: u64) -> api::TransferOwnershipRequest {
    api::TransferOwnershipRequest {
        expected_instance_id: h.service.core.owning_instance_id().into(),
        dp_rank: Some(0),
        expected_epoch,
    }
}

async fn transfer(h: &Harness, expected_epoch: u64) -> String {
    let reply = h
        .service
        .transfer_ownership(admin_request(transfer_request(h, expected_epoch)))
        .await
        .unwrap()
        .into_inner();
    assert_eq!(reply.epoch, expected_epoch + 1);
    assert_eq!(reply.instance_id, h.service.core.owning_instance_id());
    reply.grant
}

fn abort(rid: &str) -> api::AbortRequest {
    api::AbortRequest {
        rid: rid.into(),
        abort_all: rid.is_empty(),
    }
}

#[tokio::test]
async fn without_the_opt_in_grants_are_ignored_and_transfer_is_unimplemented() {
    let h = Harness::new(2, false, Duration::from_secs(1));
    let transfer = h
        .service
        .transfer_ownership(admin_request(transfer_request(&h, 0)))
        .await;
    assert_eq!(code(transfer), Code::Unimplemented);
    let _stream = h
        .service
        .generate(with_grant(ids_request(&[1], Some("r")), "junk"))
        .await
        .unwrap();
    assert!(h.next_generation().await.admission.try_accept());
}

/// Only the admin key moves ownership, only on this engine and rank, and only
/// from the epoch the supervisor observed; a refusal changes nothing.
#[tokio::test]
async fn transfer_requires_the_admin_key_this_listener_and_the_current_epoch() {
    let h = fenced();
    let unauthenticated = [
        Request::new(transfer_request(&h, 0)),
        bearer_request(transfer_request(&h, 0), &["Bearer wrong"]),
    ];
    for request in unauthenticated {
        assert_eq!(
            code(h.service.transfer_ownership(request).await),
            Code::Unauthenticated
        );
    }
    let refused = [
        (
            api::TransferOwnershipRequest {
                expected_instance_id: String::new(),
                ..transfer_request(&h, 0)
            },
            Code::InvalidArgument,
        ),
        (
            api::TransferOwnershipRequest {
                dp_rank: None,
                ..transfer_request(&h, 0)
            },
            Code::InvalidArgument,
        ),
        (
            api::TransferOwnershipRequest {
                expected_instance_id: "another-engine".into(),
                ..transfer_request(&h, 0)
            },
            Code::FailedPrecondition,
        ),
        (
            api::TransferOwnershipRequest {
                dp_rank: Some(1),
                ..transfer_request(&h, 0)
            },
            Code::FailedPrecondition,
        ),
    ];
    for (body, expected) in refused {
        assert_eq!(
            code(h.service.transfer_ownership(admin_request(body)).await),
            expected
        );
    }
    let stale = h
        .service
        .transfer_ownership(admin_request(transfer_request(&h, 3)))
        .await
        .unwrap_err();
    assert_eq!(stale.code(), Code::FailedPrecondition);
    assert_eq!(stale.metadata().get(EPOCH).unwrap(), "0");

    let first = transfer(&h, 0).await;
    // A second transfer from the same observed epoch loses.
    let lost = h
        .service
        .transfer_ownership(admin_request(transfer_request(&h, 0)))
        .await
        .unwrap_err();
    assert_eq!(lost.code(), Code::FailedPrecondition);
    assert_eq!(lost.metadata().get(EPOCH).unwrap(), "1");
    assert_ne!(transfer(&h, 1).await, first);
}

/// A's delayed writes after a handover to B neither submit nor cancel, even
/// when B reuses A's rid; A's admitted request keeps running until B aborts it.
#[tokio::test]
async fn a_replaced_owner_cannot_submit_or_cancel_and_its_admitted_work_survives() {
    let h = fenced();
    let a = transfer(&h, 0).await;
    let mut a_stream = h
        .service
        .generate(with_grant(ids_request(&[1], Some("r")), &a))
        .await
        .unwrap()
        .into_inner();
    let a_intake = h.next_generation().await;
    assert!(a_intake.admission.try_accept());
    let b = transfer(&h, 1).await;

    let stale = Code::FailedPrecondition;
    let generate = h
        .service
        .generate(with_grant(ids_request(&[1], Some("late")), &a))
        .await;
    assert_eq!(code(generate), stale);
    let ungranted = h
        .service
        .generate(Request::new(ids_request(&[1], None)))
        .await;
    assert_eq!(code(ungranted), Code::Unauthenticated);
    assert_eq!(
        code(
            h.service
                .ollama_chat(with_grant(Default::default(), &a))
                .await
        ),
        stale
    );
    assert_eq!(
        code(
            h.service
                .ollama_generate(with_grant(Default::default(), &a))
                .await
        ),
        stale
    );
    assert_eq!(
        code(
            h.service
                .anthropic_messages(with_grant(Default::default(), &a))
                .await
        ),
        stale
    );
    let anthropic_stream = h
        .service
        .anthropic_stream_messages(with_grant(Default::default(), &a))
        .await;
    assert_eq!(code(anthropic_stream), stale);
    assert_eq!(
        code(
            h.service
                .open_ai_score(with_grant(Default::default(), &a))
                .await
        ),
        stale
    );
    assert_eq!(
        code(
            h.service
                .open_ai_responses(with_grant(Default::default(), &a))
                .await
        ),
        stale
    );
    for rid in ["r", ""] {
        assert_eq!(
            code(h.service.abort(with_grant(abort(rid), &a)).await),
            stale
        );
    }
    // The supervisor's key does not stand in for the controller's grant.
    assert_eq!(
        code(h.service.abort(admin_request(abort("r"))).await),
        Code::Unauthenticated
    );
    // Even the current grant is refused when sent twice.
    let mut doubled = with_grant(ids_request(&[1], None), &b);
    doubled.metadata_mut().append(GRANT, b.parse().unwrap());
    assert_eq!(
        code(h.service.generate(doubled).await),
        Code::Unauthenticated
    );
    assert!(h.intake_rx.is_empty());
    assert!(h.abort_rx.is_empty());

    let _b_stream = h
        .service
        .generate(with_grant(ids_request(&[1], Some("r")), &b))
        .await
        .unwrap();
    let b_intake = h.next_generation().await;
    assert!(b_intake.admission.try_accept());
    let reply = h
        .service
        .abort(with_grant(abort("r"), &b))
        .await
        .unwrap()
        .into_inner();
    assert!(reply.success);
    let aborted = [
        h.abort_rx.try_recv().unwrap().rid().clone(),
        h.abort_rx.try_recv().unwrap().rid().clone(),
    ];
    assert!(aborted.contains(&a_intake.rid) && aborted.contains(&b_intake.rid));
    let error = stream_error(a_stream.next().await.unwrap().unwrap());
    assert_eq!(error.error.unwrap().code, 499);
}

/// A generation the old owner registered before the handover, but that Intake
/// has not accepted, never starts.
#[tokio::test]
async fn a_transfer_cancels_the_old_owners_unstarted_generations() {
    let h = fenced();
    let a = transfer(&h, 0).await;
    let mut stream = h
        .service
        .generate(with_grant(ids_request(&[1], Some("queued")), &a))
        .await
        .unwrap()
        .into_inner();
    let queued = h.next_generation().await;
    transfer(&h, 1).await;
    assert!(!queued.admission.try_accept());
    let error = stream_error(stream.next().await.unwrap().unwrap());
    assert_eq!(error.error.unwrap().code, 499);
    assert!(h.abort_rx.is_empty());
}

#[tokio::test]
async fn grants_do_not_carry_over_to_a_restarted_engine() {
    let old = fenced();
    let grant = transfer(&old, 0).await;
    // The restarted engine reaches the same epoch, so only the grant's
    // randomness tells the two apart.
    let restarted = fenced();
    transfer(&restarted, 0).await;
    let generate = restarted
        .service
        .generate(with_grant(ids_request(&[1], None), &grant))
        .await;
    assert_eq!(code(generate), Code::FailedPrecondition);
    assert!(restarted.intake_rx.is_empty());
}
