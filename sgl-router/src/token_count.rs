// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Request token-length accounting with explicit uncertainty bounds, shared by
//! both legacy (`policies::buckets`) and reorg (`buckets_reorg`) bucket
//! selection without coupling the two paths to each other.

use sglang_processor::TokenComputation;

/// Request token length with explicit uncertainty bounds.
///
/// - `estimated`: best estimate used for load accounting and preferred bucket selection.
/// - `lower_bound`: verified minimum token count (e.g. exact tokenized text
///   tokens plus any `TokenEstimate::Exact` media tokens); `0` when the base
///   count comes only from an unverified byte-length heuristic.
/// - `upper_bound`: verified maximum token count (`Some(n)` when every
///   component is exact, `None` when heuristic media estimates or untokenized
///   body bytes are involved).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TokenCount {
    pub estimated: u64,
    pub lower_bound: u64,
    pub upper_bound: Option<u64>,
}

/// Compatibility of a bucket with a [`TokenCount`] that may carry uncertainty.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum BucketMatch {
    /// Fits the estimated token count (try first).
    Preferred,
    /// Does not fit the estimate, but cannot be proven incompatible given the
    /// verified `[lower_bound, upper_bound]` range (try if `Preferred` buckets
    /// yield no available worker).
    Possible,
    /// Proven incompatible with the verified bounds (never select).
    Incompatible,
}

impl From<TokenComputation> for TokenCount {
    fn from(computation: TokenComputation) -> Self {
        match computation {
            TokenComputation::Exact(n) => Self::exact(n as u64),
            TokenComputation::Bounded { lower, upper } => Self {
                estimated: upper as u64,
                lower_bound: lower as u64,
                upper_bound: Some(upper as u64),
            },
            TokenComputation::Heuristic { estimated, .. } => Self::heuristic(estimated as u64, 0),
        }
    }
}

impl TokenCount {
    pub const ZERO: Self = Self::exact(0);

    pub const fn exact(tokens: u64) -> Self {
        Self {
            estimated: tokens,
            lower_bound: tokens,
            upper_bound: Some(tokens),
        }
    }

    pub const fn heuristic(estimated: u64, lower_bound: u64) -> Self {
        Self {
            estimated,
            lower_bound,
            upper_bound: None,
        }
    }

    pub const fn is_exact(self) -> bool {
        matches!(self.upper_bound, Some(upper) if upper == self.lower_bound)
    }

    /// Combine two independent [`TokenCount`] contributions (e.g. text + media).
    pub const fn saturating_add(self, rhs: Self) -> Self {
        Self {
            estimated: self.estimated.saturating_add(rhs.estimated),
            lower_bound: self.lower_bound.saturating_add(rhs.lower_bound),
            upper_bound: match (self.upper_bound, rhs.upper_bound) {
                (Some(a), Some(b)) => Some(a.saturating_add(b)),
                _ => None,
            },
        }
    }

    /// Add an exact token count (e.g. a known `max_tokens` output budget).
    pub const fn saturating_add_exact(self, exact: u64) -> Self {
        self.saturating_add(Self::exact(exact))
    }

    /// Classify compatibility against an optional `[min, max]` range.
    pub fn match_range(self, min: Option<u64>, max: Option<u64>) -> BucketMatch {
        if max.is_some_and(|max| self.lower_bound > max) {
            return BucketMatch::Incompatible;
        }
        if min.is_some_and(|min| self.upper_bound.is_some_and(|ub| ub < min)) {
            return BucketMatch::Incompatible;
        }
        let fits_est = min.is_none_or(|min| self.estimated >= min)
            && max.is_none_or(|max| self.estimated <= max);
        if fits_est {
            BucketMatch::Preferred
        } else {
            BucketMatch::Possible
        }
    }

    /// Combine two independent compatibility checks on the same bucket.
    pub fn combine_match(a: BucketMatch, b: BucketMatch) -> BucketMatch {
        match (a, b) {
            (BucketMatch::Incompatible, _) | (_, BucketMatch::Incompatible) => {
                BucketMatch::Incompatible
            }
            (BucketMatch::Preferred, BucketMatch::Preferred) => BucketMatch::Preferred,
            _ => BucketMatch::Possible,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn bounded_token_count_is_not_exact() {
        let bounded = TokenCount::from(TokenComputation::Bounded {
            lower: 202,
            upper: 802,
        });
        assert!(!bounded.is_exact());
        assert_eq!(bounded.lower_bound, 202);
        assert_eq!(bounded.upper_bound, Some(802));
        assert!(TokenCount::from(TokenComputation::Exact(202)).is_exact());
    }
}
