//! Sampled device residency of logical FULL pages. All timestamps are seconds
//! from a monotonic origin. No tensor contents or allocator IDs are needed.
use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};
use std::time::Instant;

use crate::{ChildKeyType, NodeId, UnifiedTreeCore};

type Observations = (Vec<f64>, Vec<f64>, Vec<f64>);

struct Sample {
    offset: usize,
    adopted: f64,
    last_reuse: Option<f64>,
}

pub(crate) struct PageMetrics {
    rate: f64,
    random: RandomState,
    counter: u64,
    origin: Instant,
    // Optional deterministic inputs, supplied before locking the tree.
    draws: Option<std::vec::IntoIter<f64>>,
    timestamp: Option<f64>,
    // Only sampled nodes have entries. Samples are sorted by node-local page
    // offset. The public node ID stays unique across arena slot recycling.
    resident: HashMap<NodeId, Vec<Sample>>,
    observations: Observations,
}

impl PageMetrics {
    fn now(&self) -> f64 {
        self.timestamp
            .unwrap_or_else(|| self.origin.elapsed().as_secs_f64())
    }

    fn sample(&mut self) -> bool {
        if self.rate == 1.0 {
            return true;
        }
        let draw = match &mut self.draws {
            Some(draws) => draws.next().expect("exhausted page sampling draws"),
            None => {
                // Hash a counter with a per-core random key, independently of
                // the model's RNG, and use 53 bits for a uniform [0, 1) draw.
                self.counter = self.counter.wrapping_add(1);
                (self.random.hash_one(self.counter) >> 11) as f64 / (1u64 << 53) as f64
            }
        };
        draw < self.rate
    }

    pub(crate) fn adopt(&mut self, id: NodeId, pages: usize) {
        let adopted = self.now();
        let mut samples = Vec::new();
        for offset in 0..pages {
            if self.sample() {
                samples.push(Sample {
                    offset,
                    adopted,
                    last_reuse: None,
                });
            }
        }
        if !samples.is_empty() {
            self.resident.insert(id, samples);
        }
    }

    pub(crate) fn split(&mut self, child: NodeId, parent: NodeId, pages: usize) {
        let Some(mut samples) = self.resident.remove(&child) else {
            return;
        };
        let cut = samples.partition_point(|s| s.offset < pages);
        let mut suffix = samples.split_off(cut);
        if !samples.is_empty() {
            samples.shrink_to_fit();
            self.resident.insert(parent, samples);
        }
        if !suffix.is_empty() {
            for sample in &mut suffix {
                sample.offset -= pages;
            }
            self.resident.insert(child, suffix);
        }
    }

    pub(crate) fn evict(&mut self, id: NodeId) {
        if let Some(samples) = self.resident.remove(&id) {
            let now = self.now();
            let (lifetimes, idle, _) = &mut self.observations;
            for sample in samples {
                lifetimes.push(now - sample.adopted);
                idle.push(now - sample.last_reuse.unwrap_or(sample.adopted));
            }
        }
    }

    pub(crate) fn reset(&mut self) {
        self.resident.clear();
        self.observations = Default::default();
    }
}

impl<K: ChildKeyType> UnifiedTreeCore<K> {
    /// Configure on an empty tree. Zero leaves no sampling or timing state.
    pub fn configure_page_metrics(&mut self, rate: f64) {
        assert!((0.0..=1.0).contains(&rate));
        self.page_metrics = (rate > 0.0).then(|| {
            Box::new(PageMetrics {
                rate,
                random: RandomState::new(),
                counter: 0,
                origin: Instant::now(),
                draws: None,
                timestamp: None,
                resident: HashMap::new(),
                observations: Default::default(),
            })
        });
    }

    #[cfg(feature = "python-extension")]
    pub(crate) fn set_page_metrics_draws(&mut self, draws: Option<Vec<f64>>) {
        if let Some(metrics) = &mut self.page_metrics {
            metrics.draws = draws.map(Vec::into_iter);
        }
    }

    #[cfg(feature = "python-extension")]
    pub(crate) fn set_page_metrics_time(&mut self, now: f64) {
        if let Some(metrics) = &mut self.page_metrics {
            metrics.timestamp = Some(now);
        }
    }

    /// Record the complete pages consumed by one committed admission.
    pub fn record_page_reuse(&mut self, node_id: NodeId, prefix_len: usize) {
        let Some(metrics) = &mut self.page_metrics else {
            return;
        };
        if prefix_len < self.page_size || metrics.resident.is_empty() {
            return;
        }
        let Ok(leaf) = self.arena.resolve(node_id) else {
            return;
        };
        // Absolute prefix lengths can end inside the supplied node or an
        // ancestor. Measure this path first to avoid storing depths on nodes.
        let mut end = 0;
        let mut node = self.arena.node(leaf);
        while let Some(parent) = node.try_parent() {
            end += node.key.atom_len();
            node = self.arena.node(parent);
        }
        let now = metrics.now();
        node = self.arena.node(leaf);
        while let Some(parent) = node.try_parent() {
            end -= node.key.atom_len();
            let consumed = prefix_len.saturating_sub(end) / self.page_size;
            if consumed > 0
                && let Some(samples) = metrics.resident.get_mut(&node.id)
            {
                for sample in samples.iter_mut().take_while(|s| s.offset < consumed) {
                    if let Some(previous) = sample.last_reuse.replace(now) {
                        metrics.observations.2.push(now - previous);
                    }
                }
            }
            node = self.arena.node(parent);
        }
    }

    /// Drain lifetime, idle-before-eviction and reuse-gap observations.
    pub fn take_page_metrics(&mut self) -> Observations {
        self.page_metrics
            .as_mut()
            .map(|m| std::mem::take(&mut m.observations))
            .unwrap_or_default()
    }
}
