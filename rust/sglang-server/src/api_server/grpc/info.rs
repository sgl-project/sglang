//! Frontend metadata to the `api.v1` info responses.
//!
//! Both protos carry the JSON-typed members (`preferred_sampling_params`, the
//! allowlisted `internal_states`) as JSON text, so the gRPC reply holds the
//! same documents the HTTP reply embeds.

use sglang_api_types::api::v1 as api;

use crate::message::info::{ModelInfo, ServerInfo};

/// Optional `GenerateRequest` fields a client must detect before sending, since
/// an older peer drops unknown fields silently.
const SUPPORTED_GENERATE_FIELDS: &[&str] = &["mm_routing_labels"];

pub(super) fn model_info(info: ModelInfo) -> Result<api::GetModelInfoResponse, String> {
    let ModelInfo {
        model_path,
        served_model_name,
        tokenizer_path,
        is_generation,
        preferred_sampling_params,
        weight_version,
        load_format,
        reasoning_parser,
        tool_call_parser,
        disaggregation_mode: _,
        model_type,
        architectures,
        launch_fields: _,
    } = info;
    let preferred_sampling_params = preferred_sampling_params
        .map(|params| serde_json::to_string(&params.0))
        .transpose()
        .map_err(|error| format!("preferred_sampling_params is not JSON: {error}"))?;
    Ok(api::GetModelInfoResponse {
        model_path,
        served_model_name,
        tokenizer_path,
        is_generation,
        preferred_sampling_params,
        weight_version,
        load_format,
        reasoning_parser,
        tool_call_parser,
        model_type,
        architectures: architectures.unwrap_or_default(),
    })
}

pub(super) fn server_info(info: ServerInfo) -> Result<api::GetServerInfoResponse, String> {
    let ServerInfo {
        launch_fields: _,
        model_path,
        served_model_name,
        tokenizer_path,
        max_context_length,
        max_total_num_tokens,
        num_reserved_tokens,
        version,
        instance_id,
        frontend: _,
        startup_time: _,
        internal_states,
        host,
        port,
        incremental_streaming_output,
        disaggregation_mode,
        allow_auto_truncate,
        skip_tokenizer_init,
        deployment_info,
        dp_listeners: _,
    } = info;
    let max_context_length = u32::try_from(max_context_length)
        .map_err(|_| format!("max_context_length {max_context_length} exceeds uint32"))?;
    let internal_states = internal_states
        .iter()
        .map(serde_json::to_string)
        .collect::<Result<Vec<_>, _>>()
        .map_err(|error| format!("internal_states are not JSON: {error}"))?;
    Ok(api::GetServerInfoResponse {
        model_path,
        served_model_name,
        tokenizer_path,
        max_context_length,
        max_total_num_tokens: Some(max_total_num_tokens),
        num_reserved_tokens,
        version,
        proto_version: sglang_api_types::VERSION.to_string(),
        instance_id,
        internal_states,
        supported_generate_fields: SUPPORTED_GENERATE_FIELDS
            .iter()
            .map(|&name| name.to_owned())
            .collect(),
        host,
        port: u32::from(port),
        incremental_streaming_output,
        allow_auto_truncate,
        skip_tokenizer_init,
        disaggregation_mode: serde_json::to_value(disaggregation_mode)
            .map_err(|error| error.to_string())?
            .as_str()
            .unwrap_or("null")
            .to_owned(),
        deployment_info: Some(api::DeploymentInfo {
            disaggregation_bootstrap_port: deployment_info
                .disaggregation_bootstrap_port
                .map(u32::from),
            node_rank: deployment_info.node_rank,
            nnodes: deployment_info.nnodes,
            dp_size: deployment_info.dp_size,
            dp_rank: deployment_info.dp_rank,
            dist_init_addr: deployment_info.dist_init_addr,
            base_gpu_id: deployment_info.base_gpu_id,
            page_size: deployment_info.page_size,
            dcp_size: deployment_info.dcp_size,
            max_running_requests: deployment_info.max_running_requests,
            max_prefill_tokens: deployment_info.max_prefill_tokens,
            enable_dp_attention: deployment_info.enable_dp_attention,
            speculative_algorithm: deployment_info.speculative_algorithm,
            enable_hierarchical_cache: deployment_info.enable_hierarchical_cache,
            hicache_ratio: deployment_info.hicache_ratio,
            hicache_size: deployment_info.hicache_size,
            hicache_write_policy: deployment_info.hicache_write_policy,
            hicache_host_total_tokens: deployment_info.hicache_host_total_tokens,
            kv_event_sources: deployment_info
                .kv_event_sources
                .into_iter()
                .map(|source| api::KvEventSource {
                    dp_rank: source.dp_rank,
                    endpoint: source.endpoint,
                    topic: source.topic,
                    block_size: source.block_size,
                    format: source.format,
                })
                .collect(),
            grpc_kv_events_block_size: deployment_info
                .kv_event_relay
                .as_ref()
                .map(|relay| relay.block_size),
            node_listeners: deployment_info
                .node_listeners
                .into_iter()
                .map(|listener| api::NodeRustListener {
                    port_offset: u32::from(listener.port_offset),
                    dp_rank: listener.dp_rank,
                    http_port: u32::from(listener.http_port),
                    grpc_port: listener.grpc_port.map(u32::from),
                })
                .collect(),
            disaggregation_decode_allocation_policy: deployment_info
                .disaggregation_decode_allocation_policy,
        }),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::config::{DeploymentInfo, DisaggregationMode};

    fn server_info_with(deployment_info: DeploymentInfo) -> api::DeploymentInfo {
        let info = ServerInfo {
            launch_fields: Default::default(),
            model_path: String::new(),
            served_model_name: String::new(),
            tokenizer_path: String::new(),
            max_context_length: 0,
            max_total_num_tokens: 0,
            num_reserved_tokens: 0,
            version: String::new(),
            instance_id: String::new(),
            frontend: "rust",
            startup_time: None,
            internal_states: Vec::new(),
            host: String::new(),
            port: 0,
            incremental_streaming_output: false,
            disaggregation_mode: DisaggregationMode::Null,
            allow_auto_truncate: false,
            skip_tokenizer_init: false,
            deployment_info,
            dp_listeners: Vec::new(),
        };
        server_info(info).unwrap().deployment_info.unwrap()
    }

    /// The relay's block size comes from Python next to its private endpoint,
    /// which the listener never reports.
    #[test]
    fn the_relayed_stream_reports_the_block_size_python_sent() {
        let relayed: DeploymentInfo = serde_json::from_value(serde_json::json!({
            "dp_rank": 2,
            "page_size": 1,
            "kv_event_relay": {"endpoint": "ipc:///tmp/relay", "block_size": 32},
        }))
        .unwrap();
        assert!(
            serde_json::to_value(&relayed)
                .unwrap()
                .get("kv_event_relay")
                .is_none()
        );
        let reported = server_info_with(relayed);
        assert_eq!(reported.grpc_kv_events_block_size, Some(32));
        assert_eq!(reported.dp_rank, Some(2));

        let reported = server_info_with(DeploymentInfo::default());
        assert_eq!(reported.grpc_kv_events_block_size, None);
    }

    /// A listed name must be a `GenerateRequest` field, or clients would
    /// detect a capability no request can use.
    #[test]
    fn supported_generate_fields_are_generate_request_fields() {
        for name in SUPPORTED_GENERATE_FIELDS {
            // The decoder rejects a known key sent twice and skips unknown ones.
            let json = format!(r#"{{"{name}": null, "{name}": null}}"#);
            let error = serde_json::from_str::<api::GenerateRequest>(&json).unwrap_err();
            assert!(
                error
                    .to_string()
                    .contains(&format!("duplicate field `{name}`")),
                "{name}: {error}"
            );
        }
        let error = serde_json::from_str::<api::GenerateRequest>(r#"{"nope": 1, "nope": 1}"#);
        assert!(error.is_ok(), "an unknown key is skipped, even twice");
    }
}
