use super::{ids::Rid, request::GenerationPolicy};
use uuid::Uuid;

const OWNER_TAG: &str = "am1_";
const RESERVED_PREFIXES: [&str; 3] = [OWNER_TAG, "chatcmpl-am1_", "cmpl-am1_"];

pub(crate) fn reject_reserved_caller_rid(owner: Option<&str>, rid: &str) -> Result<(), String> {
    if owner.is_none() {
        return Ok(());
    }
    // Aborts match rids by prefix, so a prefix of any reserved tag would abort
    // server-generated requests on this replica.
    if RESERVED_PREFIXES
        .iter()
        .any(|p| rid.starts_with(p) || p.starts_with(rid))
    {
        return Err(format!(
            "rid {rid:?} is reserved for server-generated request IDs"
        ));
    }
    Ok(())
}

impl GenerationPolicy {
    pub(crate) fn has_activation_monitor_score_owner(&self) -> bool {
        self.activation_monitor_score_owner.is_some()
    }

    pub(crate) fn new_generation_id(&self, prefix: &str) -> String {
        let nonce = Uuid::new_v4().simple();
        match self.activation_monitor_score_owner.as_deref() {
            Some(owner) => format!("{prefix}{OWNER_TAG}{owner}_{nonce}"),
            _ => format!("{prefix}{nonce}"),
        }
    }

    pub(crate) fn openai_choice_rid(&self, response_id: &str, index: usize, count: usize) -> Rid {
        if count == 1 && self.activation_monitor_score_owner.is_some() {
            Rid::from_client(response_id)
        } else {
            Rid::from_client(&format!("{response_id}-{index}"))
        }
    }

    pub(crate) fn reject_reserved_caller_rid(&self, rid: &str) -> Result<(), String> {
        reject_reserved_caller_rid(self.activation_monitor_score_owner.as_deref(), rid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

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
