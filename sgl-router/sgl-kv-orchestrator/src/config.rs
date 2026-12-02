use crate::session_index::SessionLimits;
use serde::Deserialize;

#[derive(Clone, Debug, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct PolicyConfig {
    pub fallback_host_capacity_tokens: Option<u64>,
    pub reserve_tokens: u64,
    pub max_hard_pin_tokens: u64,
    pub storage_read_concurrency: usize,
    pub lead_margin_ms: u64,
    pub prefetch_overhead_ms: u64,
    pub demote_overhead_ms: u64,
    pub use_hold_floor_ms: u64,
    pub l2_loadback_tokens_per_sec: u64,
    pub initial_prefetch_tokens_per_sec: u64,
    pub default_wait_ms: u64,
    pub wait_quantile: f64,
}
impl Default for PolicyConfig {
    fn default() -> Self {
        Self {
            fallback_host_capacity_tokens: None,
            reserve_tokens: 0,
            max_hard_pin_tokens: 65_536,
            storage_read_concurrency: 1,
            lead_margin_ms: 100,
            prefetch_overhead_ms: 20,
            demote_overhead_ms: 40,
            use_hold_floor_ms: 20,
            l2_loadback_tokens_per_sec: 524_288,
            initial_prefetch_tokens_per_sec: 32_768,
            default_wait_ms: 5_000,
            wait_quantile: 0.5,
        }
    }
}
impl PolicyConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            self.fallback_host_capacity_tokens.is_none_or(|n| n > 0)
                && (1..=64).contains(&self.storage_read_concurrency)
                && self.l2_loadback_tokens_per_sec > 0
                && self.initial_prefetch_tokens_per_sec > 0
                && self.default_wait_ms > 0
                && self.default_wait_ms <= 86_400_000
                && self.wait_quantile > 0.0
                && self.wait_quantile < 1.0,
            "invalid orchestration policy configuration"
        );
        Ok(())
    }
}

#[derive(Clone, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct OrchestrationConfig {
    /// Trusted single-tenant caller, never accepted from a request body.
    pub caller_id: String,
    /// Required on lifecycle and control routes. Supply through a protected config file.
    pub control_bearer: String,
    pub queue_capacity: usize,
    pub max_operations: usize,
    pub max_workers: usize,
    pub max_engine_bytes: usize,
    pub rpc_timeout_ms: u64,
    pub poll_ms: u64,
    pub operation_ttl_ms: u64,
    pub limits: SessionLimits,
    #[serde(default)]
    pub policy: Option<PolicyConfig>,
}
impl std::fmt::Debug for OrchestrationConfig {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("OrchestrationConfig")
            .field("caller_id", &self.caller_id)
            .field("queue_capacity", &self.queue_capacity)
            .field("max_operations", &self.max_operations)
            .finish_non_exhaustive()
    }
}
impl OrchestrationConfig {
    pub fn validate(&self) -> anyhow::Result<()> {
        anyhow::ensure!(
            !self.caller_id.is_empty()
                && self.caller_id.len() <= 128
                && !self.control_bearer.is_empty(),
            "orchestration caller/bearer required"
        );
        anyhow::ensure!(
            self.queue_capacity > 0
                && self.max_operations > 0
                && self.max_workers > 0
                && self.max_engine_bytes > 0
                && self.rpc_timeout_ms > 0
                && self.poll_ms > 0
                && self.operation_ttl_ms > 0
                && self.operation_ttl_ms <= 86_400_000
                && self.rpc_timeout_ms <= 86_400_000
                && self.poll_ms <= self.operation_ttl_ms,
            "orchestration budgets must be positive"
        );
        anyhow::ensure!(
            self.limits.max_identifier_bytes >= 128 && self.limits.max_identifier_bytes <= 256,
            "orchestration identifiers require 128..256 bytes"
        );
        if let Some(policy) = &self.policy {
            policy.validate()?;
        }
        Ok(())
    }
}
