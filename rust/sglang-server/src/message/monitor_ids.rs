//! Generation IDs for activation-monitor score lookups.

use super::{ids::Rid, request::GenerationPolicy};
use uuid::Uuid;

const OWNER_TAG: &str = "am1_";
const RESERVED_PREFIXES: [&str; 3] = [OWNER_TAG, "chatcmpl-am1_", "cmpl-am1_"];

/// Reject caller rids that would prefix-match or impersonate owner-tagged rids
/// (`sglang.srt.activation_monitors.request_id.reject_reserved_caller_rids`).
pub(crate) fn reject_reserved_caller_rid(owner: Option<&str>, rid: &str) -> Result<(), String> {
    if owner.is_none() {
        return Ok(());
    }
    // Aborts match rids by prefix, so a prefix of the tag would abort every
    // server-generated request on this replica.
    if RESERVED_PREFIXES.iter().any(|p| rid.starts_with(p)) || OWNER_TAG.starts_with(rid) {
        return Err(format!(
            "rid {rid:?} is reserved for server-generated request IDs"
        ));
    }
    Ok(())
}

impl GenerationPolicy {
    /// The launcher provides the local scorer's owner ID when replica routing is enabled.
    pub(crate) fn new_generation_id(&self, prefix: &str) -> String {
        let nonce = Uuid::new_v4().simple();
        match self.activation_monitor_score_owner.as_deref() {
            Some(owner) => format!("{prefix}{OWNER_TAG}{owner}_{nonce}"),
            _ => format!("{prefix}{nonce}"),
        }
    }

    pub(crate) fn reject_reserved_caller_rid(&self, rid: &str) -> Result<(), String> {
        reject_reserved_caller_rid(self.activation_monitor_score_owner.as_deref(), rid)
    }
}

impl Rid {
    pub(crate) fn for_openai_choice(response_id: &str, index: usize, count: usize) -> Rid {
        // One scored choice has the exact public response ID. Multiple choices
        // keep their individual, indexed score histories.
        if count == 1
            && response_id
                .split_once('-')
                .is_some_and(|(_, id)| id.starts_with(OWNER_TAG))
        {
            Rid::from_client(response_id)
        } else {
            Rid::from_client(&format!("{response_id}-{index}"))
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn routed_openai_choices_match_the_published_score_id() {
        let id = "chatcmpl-am1_ticket_nonce";
        assert_eq!(Rid::for_openai_choice(id, 0, 1).client_facing(), id);
        assert_eq!(
            Rid::for_openai_choice(id, 1, 2).client_facing(),
            format!("{id}-1")
        );
        assert_eq!(
            Rid::for_openai_choice("chatcmpl-legacy", 0, 1).client_facing(),
            "chatcmpl-legacy-0"
        );
    }

    #[test]
    fn reserved_caller_rids_are_rejected_only_when_owner_is_set() {
        let owner = Some("acbd1234acbd1234acbd1234acbd1234");
        for reserved in [
            "",
            "a",
            "am",
            "am1",
            "am1_",
            "am1_x",
            "chatcmpl-am1_x",
            "cmpl-am1_x",
        ] {
            let err = reject_reserved_caller_rid(owner, reserved)
                .expect_err(&format!("expected {reserved:?} to be rejected"));
            assert!(err.contains("reserved"), "{err}");
            assert!(
                reject_reserved_caller_rid(None, reserved).is_ok(),
                "{reserved:?} should be allowed without an owner"
            );
        }
        for allowed in ["caller-id", "b", "chatcmpl-legacy", "cmpl-legacy"] {
            assert!(
                reject_reserved_caller_rid(owner, allowed).is_ok(),
                "{allowed:?} should be allowed"
            );
        }
    }
}
