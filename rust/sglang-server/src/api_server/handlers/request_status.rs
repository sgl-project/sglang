use std::collections::HashSet;

use sglang_api_types::api::v1 as api;

use super::handle::CoreHandle;
use super::request_journal::{MAX_PAGE_SIZE, MAX_RID_BYTES, Outcome, ReadError};

#[derive(Debug, PartialEq, Eq)]
pub(crate) enum RequestStatusError {
    Disabled,
    Invalid(&'static str),
    InstanceChanged,
    Expired,
    TooManyActive,
}

impl CoreHandle {
    pub(crate) fn request_status(
        &self,
        request: api::GetRequestStatusRequest,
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
