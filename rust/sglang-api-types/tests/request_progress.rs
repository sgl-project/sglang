//! Wire compatibility with the listener-only request status API.
use prost::Message;
use sglang_api_types::api::v1::{
    ActiveRequestStatus, GetRequestStatusRequest, RequestSchedulerProgress,
};

#[derive(Clone, PartialEq, Message)]
struct PreviousActive {
    #[prost(string, tag = "1")]
    rid: String,
    #[prost(uint64, tag = "2")]
    execution_id: u64,
}

#[test]
fn progress_is_opt_in_and_does_not_change_legacy_status_lookups() {
    // A request for RID "a" on rank zero from a client without field 5.
    let previous = [0x0a, 0x01, b'a', 0x10, 0x00];
    let mut lookup = GetRequestStatusRequest::decode(previous.as_slice()).unwrap();
    assert_eq!(lookup.include_progress, None);
    assert_eq!(lookup.encode_to_vec(), previous);
    lookup.include_progress = Some(true);
    assert_eq!(
        lookup.encode_to_vec(),
        [previous.as_slice(), &[0x28, 1]].concat()
    );

    let active = PreviousActive {
        rid: "a".into(),
        execution_id: 7,
    };
    let row = ActiveRequestStatus::decode(active.encode_to_vec().as_slice()).unwrap();
    assert_eq!(row.progress, None);
    assert_eq!(row.encode_to_vec(), active.encode_to_vec());
}

#[test]
fn progress_distinguishes_measured_zero_from_unknown_on_a_reused_rid() {
    let first = ActiveRequestStatus {
        rid: "same".into(),
        execution_id: 1,
        progress: Some(RequestSchedulerProgress {
            stage: "prefill".into(),
            cached_prefix_tokens: Some(0),
            prefill_completed_tokens: Some(32),
            prefill_remaining_tokens: Some(64),
            last_progress_step: Some(45),
            sampled_at_unix_seconds: 100.25,
        }),
    };
    let second = ActiveRequestStatus {
        rid: first.rid.clone(),
        execution_id: 2,
        progress: Some(RequestSchedulerProgress {
            stage: "queued".into(),
            sampled_at_unix_seconds: 101.0,
            ..Default::default()
        }),
    };
    for row in [first, second] {
        let bytes = row.encode_to_vec();
        assert_eq!(ActiveRequestStatus::decode(bytes.as_slice()).unwrap(), row);
        let old = PreviousActive::decode(bytes.as_slice()).unwrap();
        assert_eq!((old.rid, old.execution_id), (row.rid, row.execution_id));
    }
}
