//! Family-consistent admission to the MM pool's queue (opt-in,
//! `SGLANG_MM_FAMILY_ADMISSION_HIGH_WATER`).
//!
//! A full queue refuses each request on its own. Callers that send several
//! requests for one media item at about the same time (a video's sibling
//! prompts) then lose most siblings under overload: every admitted request
//! pays for its media's preprocessing and encode alone, while the siblings
//! that would have reused that work (a processor's media cache, the encoder's
//! cached outputs) are refused.
//!
//! With a high-water mark H in (0, 1), the queue takes every request while it
//! holds fewer than ⌊H × capacity⌋ (at least 1). From there up to its capacity
//! it takes only requests whose media it admitted in the last minute, so its
//! top slots go to the siblings of media already in progress. A full queue
//! refuses every request, as without this feature. Nothing is held or
//! reserved: below the mark the queue behaves as it does without the feature,
//! and every request turned away finds at least ⌊H × capacity⌋ queued
//! (`sglang:frontend_queue_depth{stage="mm"}`). A request turned away above the
//! mark gets its own error, a 429 (a router need not count a 429 toward
//! ejecting an engine), counted as
//! `sglang:frontend_queue_full_total{stage="mm_family"}`; a full queue's
//! refusal stays `QueueFull(Mm)` (503 unless `SGLANG_MM_QUEUE_FULL_SHED` is on).
//! Family admission only changes which requests are refused.
//!
//! Media identity is a 64-bit SipHash of the request's media sources under a
//! random per-process key: each source whole up to 8 KiB, a longer one
//! (inline data) as its length plus its first and last 4 KiB. Digests live in
//! intake's memory only and are never logged or exported. A collision admits
//! one request above the mark that shares nothing, which is harmless.

use std::collections::{HashMap, VecDeque};
use std::hash::{BuildHasher, Hasher, RandomState};
use std::time::{Duration, Instant};

use crate::message::request::MmData;

/// A source longer than twice this is hashed as its length plus this many
/// bytes from each end (a cost bound on intake's thread).
const EDGE_BYTES: usize = 4096;
/// Sources hashed per request; any beyond are left out (a cost bound).
const MAX_ITEMS: usize = 32;
/// How long an admission keeps its media seen: a request for that media
/// within this long is a sibling, which the queue takes above the mark.
const SEEN: Duration = Duration::from_secs(60);
/// Media remembered at once; the oldest is forgotten beyond it.
const MAX_ENTRIES: usize = 65536;

/// High-water admission to the MM queue. Owned by intake, which is
/// single-threaded, so it takes no lock.
pub(crate) struct FamilyAdmission {
    /// The mark as a fraction of the queue's capacity, in (0, 1).
    high_water: f64,
    max_entries: usize,
    key: RandomState,
    /// Media digest -> when its last admission stops counting it as seen.
    seen: HashMap<u64, Instant>,
    /// `(digest, until)` in admission order, which is expiry order. An entry
    /// whose media was admitted again since is stale and skipped when it
    /// comes up.
    seen_order: VecDeque<(u64, Instant)>,
}

impl FamilyAdmission {
    /// Admission with its mark at `high_water` × the queue's capacity.
    /// Panics outside (0, 1), which `ServerArgs::validate` refuses at startup.
    pub(crate) fn new(high_water: f64) -> Self {
        Self::with_max_entries(high_water, MAX_ENTRIES)
    }

    fn with_max_entries(high_water: f64, max_entries: usize) -> Self {
        assert!(
            high_water > 0.0 && high_water < 1.0,
            "MM family admission high-water mark {high_water} is outside (0, 1); \
             ServerArgs::validate refuses it"
        );
        Self {
            high_water,
            max_entries: max_entries.max(1),
            key: RandomState::new(),
            seen: HashMap::new(),
            seen_order: VecDeque::new(),
        }
    }

    /// Whether to turn away one request carrying `mm` from a queue that holds
    /// `queued` requests and has room for `capacity`: true for media not
    /// admitted in the last minute while the queue is at or above its mark.
    /// A full queue is left to the queue, which refuses every request itself.
    pub(crate) fn sheds(
        &mut self,
        mm: Option<&MmData>,
        queued: usize,
        capacity: usize,
        now: Instant,
    ) -> bool {
        if queued >= capacity {
            return false;
        }
        let digest = mm.and_then(|mm| self.digest(mm));
        self.sheds_digest(digest, queued, capacity, now)
    }

    /// Keyed digest of a request's media sources; `None` without media.
    fn digest(&self, mm: &MmData) -> Option<u64> {
        let mut hasher = self.key.build_hasher();
        let mut found = false;
        let mut budget = MAX_ITEMS;
        for (field, items) in [
            (b'i', &mm.image_data),
            (b'v', &mm.video_data),
            (b'a', &mm.audio_data),
        ] {
            if items.is_empty() {
                continue;
            }
            found = true;
            hasher.write_u8(field);
            hasher.write_usize(items.len());
            for item in items.iter().take(budget) {
                // A bare source and a `{"url": ...}` reference to it are the
                // same media; the hints are not part of its identity.
                let bytes = item.source()?.as_bytes();
                hasher.write_usize(bytes.len());
                if bytes.len() <= 2 * EDGE_BYTES {
                    hasher.write(bytes);
                } else {
                    hasher.write(&bytes[..EDGE_BYTES]);
                    hasher.write(&bytes[bytes.len() - EDGE_BYTES..]);
                }
            }
            budget = budget.saturating_sub(items.len());
        }
        found.then(|| hasher.finish())
    }

    /// [`Self::sheds`] for a queue with room, for a request whose media
    /// hashes to `digest` (`None`: media it cannot identify, which counts as
    /// new). A request the queue takes marks its media seen.
    fn sheds_digest(
        &mut self,
        digest: Option<u64>,
        queued: usize,
        capacity: usize,
        now: Instant,
    ) -> bool {
        self.expire(now);
        let seen = digest.is_some_and(|digest| self.seen.contains_key(&digest));
        if queued >= self.high_water_slots(capacity) && !seen {
            return true;
        }
        if let Some(digest) = digest {
            self.remember(digest, now);
        }
        false
    }

    /// The queue depth from which only seen media gets in: ⌊H × capacity⌋,
    /// at least 1 so that an empty queue takes any request.
    fn high_water_slots(&self, capacity: usize) -> usize {
        ((capacity as f64 * self.high_water) as usize).clamp(1, capacity.max(1))
    }

    /// Forget the media whose seen time ended by `now`.
    fn expire(&mut self, now: Instant) {
        while let Some(&(digest, until)) = self.seen_order.front() {
            if until > now {
                break;
            }
            self.seen_order.pop_front();
            if self.seen.get(&digest) == Some(&until) {
                self.seen.remove(&digest);
            }
        }
    }

    /// Mark `digest` as seen from now on.
    fn remember(&mut self, digest: u64, now: Instant) {
        let until = now + SEEN;
        if self.seen.insert(digest, until) == Some(until) {
            return; // Already ordered at this instant.
        }
        self.seen_order.push_back((digest, until));
        if self.seen.len() > self.max_entries {
            while let Some((digest, until)) = self.seen_order.pop_front() {
                if self.seen.get(&digest) == Some(&until) {
                    self.seen.remove(&digest);
                    break;
                }
            }
        }
        // Stale entries (media re-admitted since) are bounded too.
        if self.seen_order.len() > 2 * self.max_entries {
            let seen = &self.seen;
            self.seen_order
                .retain(|(digest, until)| seen.get(digest) == Some(until));
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::multimodal::{MediaHints, MmItem};

    /// A queue of 8, on which [`family`]'s mark is 6.
    const CAPACITY: usize = 8;

    fn family() -> FamilyAdmission {
        FamilyAdmission::new(0.75)
    }

    fn images(sources: &[&str]) -> MmData {
        MmData {
            image_data: sources
                .iter()
                .map(|s| MmItem::Source(s.to_string()))
                .collect(),
            ..Default::default()
        }
    }

    fn videos(sources: &[&str]) -> MmData {
        MmData {
            video_data: sources
                .iter()
                .map(|s| MmItem::Source(s.to_string()))
                .collect(),
            ..Default::default()
        }
    }

    #[test]
    fn same_media_same_digest() {
        let adm = family();
        let a = adm.digest(&videos(&["https://cdn/x.mp4"]));
        assert!(a.is_some());
        assert_eq!(a, adm.digest(&videos(&["https://cdn/x.mp4"])));
        // A reference to the same source, whatever its hints, is the same media.
        let reference = MmData {
            video_data: vec![MmItem::Ref {
                url: "https://cdn/x.mp4".into(),
                hints: MediaHints {
                    fps: Some(2.0),
                    ..Default::default()
                },
            }],
            ..Default::default()
        };
        assert_eq!(a, adm.digest(&reference));
    }

    #[test]
    fn different_media_field_or_key_differs() {
        let adm = family();
        let a = adm.digest(&videos(&["https://cdn/x.mp4"]));
        assert_ne!(a, adm.digest(&videos(&["https://cdn/y.mp4"])));
        assert_ne!(a, adm.digest(&images(&["https://cdn/x.mp4"])));
        assert_ne!(
            a,
            adm.digest(&videos(&["https://cdn/x.mp4", "https://cdn/x.mp4"]))
        );
        assert_ne!(a, family().digest(&videos(&["https://cdn/x.mp4"])));
    }

    #[test]
    fn no_media_has_no_digest() {
        assert_eq!(family().digest(&MmData::default()), None);
    }

    #[test]
    fn long_sources_hash_length_and_edges() {
        let adm = family();
        let big: String = (0..20_000)
            .map(|i| char::from(b'A' + (i % 26) as u8))
            .collect();
        let with = |at: usize| {
            let mut s = big.clone().into_bytes();
            s[at] = b'#';
            String::from_utf8(s).unwrap()
        };
        let d = adm.digest(&videos(&[&big]));
        // The middle is not hashed (a cost bound): a collision admits one extra
        // request, the documented trade-off.
        assert_eq!(d, adm.digest(&videos(&[&with(big.len() / 2)])));
        assert_ne!(d, adm.digest(&videos(&[&with(0)])));
        assert_ne!(d, adm.digest(&videos(&[&with(big.len() - 1)])));
        assert_ne!(d, adm.digest(&videos(&[&format!("{big}x")])));
    }

    #[test]
    #[should_panic(expected = "outside (0, 1)")]
    fn a_mark_outside_the_unit_interval_panics() {
        let _ = FamilyAdmission::new(1.0);
    }

    #[test]
    fn below_the_mark_takes_every_request() {
        let mut adm = family();
        let now = Instant::now();
        for queued in 0..6 {
            assert!(!adm.sheds_digest(Some(queued as u64), queued, CAPACITY, now));
        }
        assert!(!adm.sheds_digest(None, 5, CAPACITY, now));
    }

    #[test]
    fn from_the_mark_up_only_seen_media_gets_in() {
        let mut adm = family();
        let now = Instant::now();
        assert!(!adm.sheds_digest(Some(1), 0, CAPACITY, now));
        // New media, and media it cannot identify, are turned away at the mark.
        assert!(adm.sheds_digest(Some(2), 6, CAPACITY, now));
        assert!(adm.sheds_digest(None, 6, CAPACITY, now));
        // A sibling gets in, up to the last slot.
        assert!(!adm.sheds_digest(Some(1), 6, CAPACITY, now));
        assert!(!adm.sheds_digest(Some(1), 7, CAPACITY, now));
        // A full queue is left to the queue's own refusal.
        let new = images(&["https://cdn/new.jpg"]);
        assert!(!adm.sheds(Some(&new), CAPACITY, CAPACITY, now));
    }

    #[test]
    fn a_turned_away_request_does_not_mark_its_media_seen() {
        let mut adm = family();
        let now = Instant::now();
        assert!(adm.sheds_digest(Some(1), 6, CAPACITY, now));
        // Its siblings count as new media too, until one gets in below the mark.
        assert!(adm.sheds_digest(Some(1), 7, CAPACITY, now));
        assert!(!adm.sheds_digest(Some(1), 5, CAPACITY, now));
        assert!(!adm.sheds_digest(Some(1), 7, CAPACITY, now));
        // Nor does a request the full queue refuses: it never reaches the check.
        let mut full = family();
        let mm = images(&["https://cdn/a.jpg"]);
        assert!(!full.sheds(Some(&mm), CAPACITY, CAPACITY, now));
        assert!(full.sheds(Some(&mm), 6, CAPACITY, now));
    }

    #[test]
    fn seen_media_expires_after_a_minute() {
        let mut adm = family();
        let t0 = Instant::now();
        assert!(!adm.sheds_digest(Some(1), 0, CAPACITY, t0));
        let just_before = t0 + SEEN - Duration::from_millis(1);
        assert!(!adm.sheds_digest(Some(1), 6, CAPACITY, just_before));
        // That admission renewed it: it lapses a minute after it, not after t0.
        let lapsed = just_before + SEEN;
        assert!(adm.sheds_digest(Some(1), 6, CAPACITY, lapsed));
        assert!(adm.seen.is_empty());
    }

    #[test]
    fn the_mark_is_at_least_one_slot() {
        let low = FamilyAdmission::new(0.01);
        // An empty queue takes any request, whatever the mark.
        assert_eq!(low.high_water_slots(8), 1);
        assert_eq!(low.high_water_slots(1), 1);
        let high = FamilyAdmission::new(0.999);
        assert_eq!(high.high_water_slots(8), 7);
        assert_eq!(high.high_water_slots(8192), 8183);
        assert_eq!(family().high_water_slots(8192), 6144);
        let mut single = FamilyAdmission::new(0.01);
        assert!(!single.sheds_digest(Some(1), 0, 1, Instant::now()));
    }

    #[test]
    fn seen_memory_stays_bounded() {
        let mut adm = FamilyAdmission::with_max_entries(0.75, 4);
        let mut now = Instant::now();
        for n in 0..1000u64 {
            now += Duration::from_millis(1);
            assert!(!adm.sheds_digest(Some(n), 0, CAPACITY, now));
        }
        // The newest are kept; the oldest went first.
        assert_eq!(adm.seen.len(), 4);
        assert!(adm.seen.contains_key(&999) && !adm.seen.contains_key(&995));
        // Media re-admitted while still seen leaves stale order entries behind.
        for n in 0..1000u64 {
            now += Duration::from_millis(1);
            assert!(!adm.sheds_digest(Some(2000 + n % 2), 0, CAPACITY, now));
        }
        assert!(
            adm.seen_order.len() <= 2 * 4 + 1,
            "{}",
            adm.seen_order.len()
        );
        assert!(adm.seen.len() <= 4);
    }

    /// Every request turned away finds the queue at or above the mark with its
    /// media unseen, and every request taken at or above the mark is a
    /// sibling, under a random mix of one-off media, families and completions.
    #[test]
    fn turns_away_only_new_media_at_or_above_the_mark() {
        // xorshift64*: deterministic, no dependency.
        let mut state = 0x9E37_79B9_7F4A_7C15_u64;
        let mut next = move || {
            state ^= state >> 12;
            state ^= state << 25;
            state ^= state >> 27;
            state.wrapping_mul(0x2545_F491_4F6C_DD1D)
        };
        let mut adm = FamilyAdmission::new(0.85);
        let capacity = 40;
        let mark = adm.high_water_slots(capacity);
        assert_eq!(mark, 34);
        let mut now = Instant::now();
        let mut live: Vec<Instant> = Vec::new(); // when each queued request leaves
        let mut admitted: HashMap<u64, Instant> = HashMap::new(); // media -> last admission
        let (mut shed, mut siblings_above_mark) = (0, 0);
        for _ in 0..20_000 {
            now += Duration::from_millis(next() % 100);
            live.retain(|&t| t > now);
            // Half one-off media (top bit set), half families of three.
            let one_off = next() % 2 == 0;
            let media = if one_off {
                (1 << 63) | next()
            } else {
                next() % 400
            };
            for _ in 0..if one_off { 1 } else { 3 } {
                let queued = live.len();
                if queued >= capacity {
                    continue; // the queue's own refusal
                }
                let seen = admitted.get(&media).is_some_and(|&at| now < at + SEEN);
                if adm.sheds_digest(Some(media), queued, capacity, now) {
                    assert!(queued >= mark && !seen, "{queued} queued, seen: {seen}");
                    shed += 1;
                } else {
                    assert!(queued < mark || seen, "new media taken at {queued} queued");
                    siblings_above_mark += usize::from(queued >= mark);
                    admitted.insert(media, now);
                    live.push(now + Duration::from_millis(1000 + next() % 5000));
                }
            }
        }
        assert!(
            shed > 0 && siblings_above_mark > 0,
            "{shed} turned away, {siblings_above_mark} siblings taken above the mark"
        );
    }
}
