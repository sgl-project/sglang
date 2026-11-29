//! Generation IDs for activation-monitor score lookups.

use super::{ids::Rid, request::GenerationPolicy};
use uuid::Uuid;

impl GenerationPolicy {
    /// The launcher provides the local scorer's owner ID when replica routing is enabled.
    pub(crate) fn new_generation_id(&self, prefix: &str) -> String {
        let nonce = Uuid::new_v4().simple();
        match self.activation_monitor_score_owner.as_deref() {
            Some(owner) => format!("{prefix}am1_{owner}_{nonce}"),
            _ => format!("{prefix}{nonce}"),
        }
    }
}

impl Rid {
    pub(crate) fn for_openai_choice(response_id: &str, index: usize, count: usize) -> Rid {
        // One scored choice has the exact public response ID. Multiple choices
        // keep their individual, indexed score histories.
        if count == 1
            && response_id
                .split_once('-')
                .is_some_and(|(_, id)| id.starts_with("am1_"))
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
}
