use std::sync::Arc;

use axum::{
    extract::{Request, State},
    http::header::AUTHORIZATION,
    middleware::Next,
    response::Response,
};
use tonic::Status;

use crate::api_server::handlers::ADMIN_KEY_MISSING;
use crate::api_server::http::auth::{Decision, authorize, exact_level};
use crate::message::config::{ApiKeys, AuthLevel};

pub(super) async fn check(
    State(keys): State<Arc<ApiKeys>>,
    request: Request,
    next: Next,
) -> Response {
    let path = request.uri().path();
    let level = match path {
        "/sglang.api.v1.SglangService/HealthCheck" => return next.run(request).await,
        "/sglang.api.v1.KvEvents/SubscribeKvEvents" => AuthLevel::Normal,
        _ => {
            let Some(level) = http_route(path).and_then(|route| exact_level(route, &keys)) else {
                return Status::unimplemented("unknown RPC").into_http();
            };
            level
        }
    };
    let authorization = request
        .headers()
        .get(AUTHORIZATION)
        .and_then(|value| value.to_str().ok());
    match authorize(level, authorization, &keys) {
        Decision::Allowed => next.run(request).await,
        Decision::Unauthorized => Status::unauthenticated("Unauthorized").into_http(),
        Decision::AdminKeyMissing => Status::permission_denied(ADMIN_KEY_MISSING).into_http(),
    }
}

// Unmapped RPCs must not inherit normal access when a new control is added.
fn http_route(path: &str) -> Option<&'static str> {
    Some(match path.strip_prefix("/sglang.api.v1.SglangService/")? {
        "Generate" => "/generate",
        "GetModelInfo" => "/model_info",
        "GetServerInfo" => "/server_info",
        "GetHiCacheStorage" | "AttachHiCacheStorage" | "DetachHiCacheStorage" => {
            "/hicache/storage-backend"
        }
        "ClearHiCacheStorage" => "/hicache/storage-backend/clear",
        "ListModels" | "OpenAiListModels" => "/v1/models",
        "Detokenize" => "/detokenize",
        "Abort" => "/abort_request",
        "SetInternalState" => "/set_internal_state",
        "StartProfile" => "/start_profile",
        "StopProfile" => "/stop_profile",
        "StartExpertDistributionRecord" => "/start_expert_distribution_record",
        "StopExpertDistributionRecord" => "/stop_expert_distribution_record",
        "DumpExpertDistributionRecord" => "/dump_expert_distribution_record",
        "SlowDown" => "/slow_down",
        "ReleaseMemoryOccupation" => "/release_memory_occupation",
        "ResumeMemoryOccupation" => "/resume_memory_occupation",
        "GetWeightsByName" => "/get_weights_by_name",
        "InitWeightsUpdateGroup" => "/init_weights_update_group",
        "DestroyWeightsUpdateGroup" => "/destroy_weights_update_group",
        "InitWeightsSendGroupForRemoteInstance" => "/init_weights_send_group_for_remote_instance",
        "SendWeightsToRemoteInstance" => "/send_weights_to_remote_instance",
        "UpdateWeightsFromDisk" => "/update_weights_from_disk",
        "UpdateWeightsFromDistributed" => "/update_weights_from_distributed",
        "UpdateWeightsFromTensor" => "/update_weights_from_tensor",
        "UpdateWeightsFromIpc" => "/update_weights_from_ipc",
        "BeginWeightUpdate" => "/begin_weight_update",
        "EndWeightUpdate" => "/end_weight_update",
        "PluginWeightUpdate" => "/plugin_weight_update",
        "LoadLoraAdapter" => "/load_lora_adapter",
        "LoadLoraAdapterFromTensors" => "/load_lora_adapter_from_tensors",
        "UnloadLoraAdapter" => "/unload_lora_adapter",
        "GetRemoteInstanceTransferEngineInfo" => "/remote_instance_transfer_engine_info",
        "ParseFunctionCall" => "/parse_function_call",
        "SeparateReasoning" => "/separate_reasoning",
        "AddExternalCorpus" => "/add_external_corpus",
        "RemoveExternalCorpus" => "/remove_external_corpus",
        "ListExternalCorpora" => "/list_external_corpora",
        "FreezeGc" => "/freeze_gc",
        "PauseGeneration" => "/pause_generation",
        "ContinueGeneration" => "/continue_generation",
        "PdRoleSwitch" => "/pd_role_switch",
        "UpdateWeightVersion" => "/update_weight_version",
        "OpenSession" => "/open_session",
        "CloseSession" => "/close_session",
        "GetHiCacheL3CacheLayout" => "/get_hicache_l3_cache_layout",
        "ConfigureLogging" => "/configure_logging",
        "DumperControl" => "/dumper/{method}",
        "ScaleElasticEp" => "/scale_elastic_ep",
        "GetElasticEpState" => "/is_scaling_elastic_ep",
        "OllamaChat" => "/api/chat",
        "OllamaGenerate" => "/api/generate",
        "OllamaTags" => "/api/tags",
        "OllamaShow" => "/api/show",
        "AnthropicMessages" | "AnthropicStreamMessages" => "/v1/messages",
        "AnthropicCountTokens" => "/v1/messages/count_tokens",
        "OpenAiCompletions" | "OpenAiStreamCompletions" => "/v1/completions",
        "OpenAiChatCompletions" | "OpenAiStreamChatCompletions" => "/v1/chat/completions",
        "OpenAiEmbeddings" => "/v1/embeddings",
        "OpenAiClassify" => "/v1/classify",
        "OpenAiScore" => "/v1/score",
        "OpenAiRerank" => "/v1/rerank",
        "OpenAiTokenize" => "/v1/tokenize",
        "OpenAiDetokenize" => "/v1/detokenize",
        "OpenAiResponses" => "/v1/responses",
        "OpenAiRetrieveModel" => "/v1/models/{model:path}",
        _ => return None,
    })
}
