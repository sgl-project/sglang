use std::collections::{HashMap, HashSet};
use std::time::Duration;

use sglang_api_types::api::v1 as api;

use super::handle::CoreHandle;
use super::request_journal::{MAX_PAGE_SIZE, MAX_RID_BYTES, Outcome, ReadError};

use crate::message::ids::Rid;
use crate::message::io_struct::{ControlRequest, GetRequestProgressReq};

#[derive(serde::Deserialize)]
struct ProgressReply {
    samples: HashMap<String, api::RequestSchedulerProgress>,
}

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RequestStatusError {
    Disabled,
    Invalid(&'static str),
    InstanceChanged,
    Expired,
    TooManyActive,
}

impl CoreHandle {
    pub(crate) async fn request_status(
        &self,
        request: api::GetRequestStatusRequest,
    ) -> Result<api::GetRequestStatusResponse, RequestStatusError> {
        let initial = self.status_snapshot(&request)?;
        if !request.include_progress.unwrap_or(false) || initial.active.is_empty() {
            return Ok(initial);
        }

        let targets = self.inner.generations.progress_targets(&request.rids);
        if targets.is_empty() {
            return Ok(initial);
        }
        let control = ControlRequest::GetRequestProgressReq(GetRequestProgressReq::new(
            Rid::new().to_string(),
            targets.keys().cloned().collect(),
        ));
        // A busy scheduler must not stall terminal replay. Never serve
        // cached observations or send a rank-local query to DP peers.
        let reply =
            tokio::time::timeout(Duration::from_millis(250), self.submit_control_req(control))
                .await;
        // Completion or RID reuse may have raced the round trip.
        let mut status = self.status_snapshot(&request)?;
        if let Ok(Ok(bytes)) = reply
            && let Ok(reply) = rmp_serde::from_slice::<ProgressReply>(&bytes)
        {
            let mut by_execution: HashMap<_, _> = reply
                .samples
                .into_iter()
                .filter_map(|(rid, sample)| Some((*targets.get(&rid)?, sample)))
                .collect();
            for active in &mut status.active {
                active.progress = by_execution.remove(&active.execution_id);
            }
        }
        Ok(status)
    }

    fn status_snapshot(
        &self,
        request: &api::GetRequestStatusRequest,
    ) -> Result<api::GetRequestStatusResponse, RequestStatusError> {
        let dp_rank = self.inner.dp_rank;
        if request.dp_rank.is_some_and(|rank| rank != dp_rank) {
            return Err(RequestStatusError::Invalid(
                "DP rank is not served by this listener",
            ));
        }
        if let Some(cursor) = &request.after {
            if cursor.instance_id != self.instance_id() {
                return Err(RequestStatusError::InstanceChanged);
            }
            if cursor.dp_rank != dp_rank {
                return Err(RequestStatusError::Invalid(
                    "cursor belongs to another DP rank",
                ));
            }
        }
        let limit = request.limit.unwrap_or(64) as usize;
        if !(1..=MAX_PAGE_SIZE).contains(&limit) {
            return Err(RequestStatusError::Invalid(
                "limit must be between 1 and 256",
            ));
        }
        let mut seen = HashSet::new();
        if request.rids.len() > 128
            || request
                .rids
                .iter()
                .any(|rid| rid.is_empty() || rid.len() > MAX_RID_BYTES || !seen.insert(rid))
        {
            return Err(RequestStatusError::Invalid(
                "expected at most 128 distinct valid RIDs",
            ));
        }
        let after = request.after.as_ref().map(|cursor| cursor.sequence);
        let snapshot = self
            .inner
            .generations
            .snapshot(&request.rids, after, limit)
            .map_err(|error| match error {
                ReadError::Disabled => RequestStatusError::Disabled,
                ReadError::Expired => RequestStatusError::Expired,
                ReadError::Future => RequestStatusError::Invalid("cursor is ahead of the journal"),
                ReadError::TooManyActive => RequestStatusError::TooManyActive,
            })?;
        Ok(api::GetRequestStatusResponse {
            instance_id: self.instance_id().to_owned(),
            dp_rank,
            snapshot_unix_seconds: snapshot.unix_seconds,
            active: snapshot
                .active
                .into_iter()
                .map(|active| api::ActiveRequestStatus {
                    rid: active.rid,
                    execution_id: active.execution_id,
                    // The listener journal alone cannot establish scheduler progress.
                    progress: None,
                })
                .collect(),
            terminal: snapshot
                .terminal
                .into_iter()
                .map(|terminal| api::TerminalRequestStatus {
                    rid: terminal.request.rid,
                    execution_id: terminal.request.execution_id,
                    sequence: terminal.sequence,
                    outcome: match terminal.outcome {
                        Outcome::Completed => "completed",
                        Outcome::Cancelled => "cancelled",
                        Outcome::Failed => "failed",
                    }
                    .to_owned(),
                })
                .collect(),
            next_cursor: Some(api::RequestStatusCursor {
                instance_id: self.instance_id().to_owned(),
                dp_rank,
                sequence: snapshot.next,
            }),
            has_more: snapshot.has_more,
        })
    }
}
