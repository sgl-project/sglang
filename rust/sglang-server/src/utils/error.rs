//! Error type shared by all stages. Kept `Clone` so a single failure can be
//! reported to the client stream and logged without moving ownership around.

use thiserror::Error;

use crate::multi_modality::worker::MediaError;

// Some variants are emitted only once their stage matures (real validation,
// the deferred Encoder, HF detok). They are part of the stable error surface.
#[allow(dead_code)]
#[derive(Debug, Clone, Error)]
pub enum Error {
    /// A request the client got wrong. The message is the client-facing text,
    /// worded as Python's `ValueError` for the same check, so it is shown as is.
    #[error("{0}")]
    Validation(String),

    #[error("tokenize failed: {0}")]
    Tokenize(String),

    /// The multimodal processor failed the request, keeping Python's status
    /// class: refused media (an undecodable image, a placeholder that matches
    /// no item, ...) is the client's, anything else the server's.
    #[error("encode failed: {0}")]
    Encode(MediaError),

    #[error("detokenize failed: {0}")]
    Detokenize(String),

    /// A stage queue was full. Surfaced as backpressure.
    #[error("to_scheduler channel full")]
    QueueFull(QueueStage),

    /// A worker could not start a multimodal offload. Preserve the legacy
    /// display text and MM counter; the opt-in response names the resource.
    #[error("to_scheduler channel full")]
    MmOffloadFull,

    /// MM family admission turned the request away: its media is new and the
    /// MM queue is at or above its high-water mark (`FamilyAdmission`).
    /// Always surfaced as 429 so a router does not count it toward ejection.
    #[error("mm queue above its high-water mark: new media refused")]
    MmFamilyShed,

    /// Client went away mid-stream. Drives `Aborted`, not `Failed`.
    #[error("client disconnected")]
    Disconnected,

    #[error("serialization error: {0}")]
    Codec(String),

    #[error("internal error: {0}")]
    Internal(String),
}

impl Error {
    /// Whether this failure represents a server defect rather than an expected
    /// request, capacity, or cancellation outcome.
    pub fn is_server_fault(&self) -> bool {
        matches!(
            self,
            Error::Tokenize(_)
                | Error::Encode(MediaError::Server(_))
                | Error::Detokenize(_)
                | Error::Codec(_)
                | Error::Internal(_)
        ) || matches!(self, Error::Encode(MediaError::Status(abort)) if abort.http_status().is_server_error())
    }

    /// Why the client's request is at fault, as the client reads it, or `None`
    /// when it is not: the server answers 400 and, like Python's
    /// `[http_server] Error:` line, logs this reason.
    pub fn client_fault_reason(&self) -> Option<&str> {
        match self {
            Error::Validation(message) | Error::Encode(MediaError::Client(message)) => {
                Some(message)
            }
            Error::Encode(MediaError::Status(abort)) if abort.http_status().is_client_error() => {
                Some(abort.client_message())
            }
            _ => None,
        }
    }
}

/// The stage queue a request found full: the `stage` label of
/// `sglang:frontend_queue_full_total`. Intake has none: a request waits for
/// room in its inbox rather than being refused. `MmFamily` is the MM queue
/// turning new media away above its high-water mark (`Error::MmFamilyShed`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueStage {
    Tokenizer,
    Mm,
    Scheduler,
    MmFamily,
}

impl QueueStage {
    pub const ALL: [QueueStage; 4] = [Self::Tokenizer, Self::Mm, Self::Scheduler, Self::MmFamily];

    /// The `stage` label, as `sglang:frontend_queue_depth` names the queue
    /// (`mm_family` has no depth of its own: it is the `mm` queue's).
    pub fn label(self) -> &'static str {
        match self {
            Self::Tokenizer => "tokenizer",
            Self::Mm => "mm",
            Self::Scheduler => "scheduler",
            Self::MmFamily => "mm_family",
        }
    }
}

#[allow(dead_code)]
pub type Result<T> = std::result::Result<T, Error>;
