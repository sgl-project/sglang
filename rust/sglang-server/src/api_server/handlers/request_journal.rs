//! Bounded terminal history for a single native frontend, ordered under the
//! same lock as the active view. Sequences identify terminal events. An
//! execution ID additionally distinguishes overlapping or reused public IDs.

use std::collections::{BTreeSet, HashMap, VecDeque};
use std::time::{SystemTime, UNIX_EPOCH};

pub(super) const MAX_RID_BYTES: usize = 256;
pub(super) const MAX_PAGE_SIZE: usize = 256;
const TERMINAL_CAPACITY: usize = 4096;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) enum Outcome {
    Completed,
    Cancelled,
    Failed,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Active {
    pub(super) rid: String,
    pub(super) execution_id: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub(super) struct Terminal {
    pub(super) request: Active,
    pub(super) sequence: u64,
    pub(super) outcome: Outcome,
}

#[derive(Debug, PartialEq, Eq)]
pub(super) enum ReadError {
    Disabled,
    Expired,
    Future,
    TooManyActive,
}

#[derive(Debug)]
pub(super) struct Snapshot {
    pub(super) active: Vec<Active>,
    pub(super) terminal: Vec<Terminal>,
    pub(super) next: u64,
    pub(super) has_more: bool,
    pub(super) unix_seconds: f64,
}

#[derive(Default)]
pub(super) struct Journal {
    active: HashMap<String, BTreeSet<u64>>,
    terminal: VecDeque<Terminal>,
    last_execution: u64,
    high_water: u64,
}

impl Journal {
    pub(super) fn register(&mut self, rid: &str) -> Option<u64> {
        // Intake already rejects oversized IDs. Do not retain them in history
        // for failed requests that never reach Intake.
        if rid.is_empty() || rid.len() > MAX_RID_BYTES {
            return None;
        }
        self.last_execution += 1;
        self.active
            .entry(rid.to_owned())
            .or_default()
            .insert(self.last_execution);
        Some(self.last_execution)
    }

    pub(super) fn finish(&mut self, rid: &str, execution_id: u64, outcome: Outcome) {
        let Some(executions) = self.active.get_mut(rid) else {
            return;
        };
        if !executions.remove(&execution_id) {
            return;
        }
        if executions.is_empty() {
            self.active.remove(rid);
        }
        self.high_water += 1;
        if self.terminal.len() == TERMINAL_CAPACITY {
            self.terminal.pop_front();
        }
        self.terminal.push_back(Terminal {
            request: Active {
                rid: rid.to_owned(),
                execution_id,
            },
            sequence: self.high_water,
            outcome,
        });
    }

    pub(super) fn snapshot(
        &self,
        rids: &[String],
        after: Option<u64>,
        limit: usize,
    ) -> Result<Snapshot, ReadError> {
        let terminal = if let Some(after) = after {
            let floor = self.high_water - self.terminal.len() as u64;
            if after < floor {
                return Err(ReadError::Expired);
            }
            if after > self.high_water {
                return Err(ReadError::Future);
            }
            self.terminal
                .iter()
                .skip((after - floor) as usize)
                .take(limit)
                .cloned()
                .collect::<Vec<_>>()
        } else {
            Vec::new()
        };
        let mut active = Vec::new();
        for rid in rids {
            let Some(executions) = self.active.get(rid) else {
                continue;
            };
            if active.len() + executions.len() > MAX_PAGE_SIZE {
                return Err(ReadError::TooManyActive);
            }
            active.extend(executions.iter().map(|&execution_id| Active {
                rid: rid.clone(),
                execution_id,
            }));
        }
        let next = terminal
            .last()
            .map_or(self.high_water, |last| last.sequence);
        Ok(Snapshot {
            active,
            terminal,
            next,
            has_more: next < self.high_water,
            unix_seconds: SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .unwrap_or_default()
                .as_secs_f64(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn completion_between_polls_is_replayable_and_page_boundaries_are_gapless() {
        let mut journal = Journal::default();
        let before = journal.snapshot(&[], None, 2).unwrap();
        for (rid, outcome) in [
            ("a", Outcome::Completed),
            ("b", Outcome::Cancelled),
            ("c", Outcome::Failed),
        ] {
            let execution = journal.register(rid).unwrap();
            journal.finish(rid, execution, outcome);
        }
        let page = journal.snapshot(&[], Some(before.next), 2).unwrap();
        assert!(page.has_more);
        assert_eq!(page.terminal[0].outcome, Outcome::Completed);
        assert_eq!(page.terminal[1].outcome, Outcome::Cancelled);
        assert_eq!(
            journal
                .snapshot(&[], Some(before.next), 2)
                .unwrap()
                .terminal,
            page.terminal,
        );
        let tail = journal.snapshot(&[], Some(page.next), 2).unwrap();
        assert!(!tail.has_more);
        assert_eq!(tail.terminal[0].sequence, 3);
        assert_eq!(tail.terminal[0].outcome, Outcome::Failed);
    }

    #[test]
    fn reused_id_keeps_the_new_execution_active() {
        let mut journal = Journal::default();
        let first = journal.register("same").unwrap();
        let second = journal.register("same").unwrap();
        journal.finish("same", first, Outcome::Completed);
        journal.finish("same", first, Outcome::Cancelled);
        let snapshot = journal.snapshot(&["same".into()], Some(0), 2).unwrap();
        assert_eq!(snapshot.active[0].execution_id, second);
        assert_eq!(snapshot.terminal.len(), 1);
        assert_eq!(snapshot.terminal[0].request.execution_id, first);
    }

    #[test]
    fn retained_history_rejects_expired_and_future_cursors() {
        let mut journal = Journal::default();
        for _ in 0..=TERMINAL_CAPACITY {
            let execution = journal.register("same").unwrap();
            journal.finish("same", execution, Outcome::Completed);
        }
        assert_eq!(
            journal.snapshot(&[], Some(0), 2).unwrap_err(),
            ReadError::Expired
        );
        assert_eq!(
            journal
                .snapshot(&[], Some(TERMINAL_CAPACITY as u64 + 2), 2)
                .unwrap_err(),
            ReadError::Future,
        );
        assert_eq!(
            journal.snapshot(&[], Some(1), 2).unwrap().terminal[0].sequence,
            2
        );
    }
}
