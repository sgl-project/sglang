//! Finds what a silent live stream cannot show, by asking the engine for its cursor.
//!
//! Lost batches show up only when a later one skips a sequence number.
//! A rank without live batches therefore compares its position with the engine's.

use std::time::Duration;

use tokio::time::Instant;

use super::engine_snapshot::{request_cursor, Coverage, StreamHead};
use super::tree::KvWorkerId;

/// Silence before each cursor request; arbitrary.
const CURSOR_INTERVAL: Duration = Duration::from_secs(5);

/// Time for a batch published just before the answer to arrive; arbitrary.
const ARRIVAL_GRACE: Duration = Duration::from_secs(1);

pub(super) enum Finding {
    /// The rank has every batch up to the cursor.
    Current,
    /// Batches after `last` were lost, and the engine has published nothing since.
    TailLost { last: i64 },
    /// The engine keeps publishing, but the live connection delivers nothing.
    Stalled,
    /// The rank's state describes a publisher that is gone.
    Restarted,
}

/// A rank's cursor requests since its last live batch.
pub(super) struct CursorCheck {
    next: Instant,
    /// The cursor of the previous answer, if the rank was behind it.
    ahead: Option<i64>,
    /// An answer whose cursor had moved past `ahead`.
    moved: Option<StreamHead>,
}

impl CursorCheck {
    /// Also called at each live batch, which makes earlier answers void.
    pub fn new() -> Self {
        Self {
            next: Instant::now() + CURSOR_INTERVAL,
            ahead: None,
            moved: None,
        }
    }

    pub fn due(&self) -> Instant {
        self.next
    }

    /// Takes the next step once [`Self::due`] has passed.
    pub async fn step(
        &mut self,
        id: &KvWorkerId,
        endpoint: &str,
        last_seq: Option<i64>,
        coverage: Option<&Coverage>,
    ) -> Option<(Finding, StreamHead)> {
        let found = match self.moved.take() {
            Some(head) => Some((Finding::Stalled, head)),
            None => self.ask(id, endpoint, last_seq, coverage).await,
        };
        let wait = self
            .moved
            .as_ref()
            .map_or(CURSOR_INTERVAL, |_| ARRIVAL_GRACE);
        self.next = Instant::now() + wait;
        found
    }

    async fn ask(
        &mut self,
        id: &KvWorkerId,
        endpoint: &str,
        last_seq: Option<i64>,
        coverage: Option<&Coverage>,
    ) -> Option<(Finding, StreamHead)> {
        let head = request_cursor(id, endpoint).await?;
        let earlier = self.ahead.take();
        let cursor = head.published.cursor;
        // One publisher's cursor is never below a batch it has already sent.
        if last_seq.is_some_and(|last| last > cursor) || !head.published.continues(coverage) {
            return Some((Finding::Restarted, head));
        }
        let last = last_seq?;
        if last == cursor {
            return Some((Finding::Current, head));
        }
        match earlier {
            None => self.ahead = Some(cursor),
            Some(at) if at == cursor => return Some((Finding::TailLost { last }, head)),
            Some(_) => self.moved = Some(head),
        }
        None
    }
}
