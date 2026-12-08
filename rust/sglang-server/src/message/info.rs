//! Public model and server metadata: the typed results of `/get_model_info`
//! and `/server_info` on every transport.

use std::collections::BTreeMap;
use std::sync::Arc;

use serde::{Deserialize, Serialize};

use super::config::{DeploymentInfo, DisaggregationMode, PreferredSamplingParams};

/// Static model metadata shared by every public transport.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ModelInfo {
    pub(crate) model_path: String,
    pub(crate) served_model_name: String,
    pub(crate) tokenizer_path: String,
    pub(crate) is_generation: bool,
    pub(crate) preferred_sampling_params: Option<PreferredSamplingParams>,
    pub(crate) weight_version: Option<String>,
    pub(crate) load_format: Option<String>,
    pub(crate) reasoning_parser: Option<String>,
    pub(crate) tool_call_parser: Option<String>,
    pub(crate) disaggregation_mode: DisaggregationMode,
    // `api.v1` only; the HTTP body gets these keys from `launch_fields`.
    #[serde(skip)]
    pub(crate) model_type: Option<String>,
    #[serde(skip)]
    pub(crate) architectures: Option<Vec<String>>,
    /// Python's launch-time `/model_info` fields, which the HTTP response
    /// carries after the fields above.
    #[serde(skip)]
    pub(crate) launch_fields: Arc<serde_json::Map<String, serde_json::Value>>,
}

impl ModelInfo {
    /// The HTTP body: every field of this struct, then the launch-time fields.
    pub(crate) fn to_json(&self) -> serde_json::Result<serde_json::Value> {
        let mut body = serde_json::to_value(self)?;
        if let serde_json::Value::Object(fields) = &mut body {
            fields.extend((*self.launch_fields).clone());
        }
        Ok(body)
    }
}

/// Public server metadata plus scheduler-owned runtime metrics.
#[derive(Clone, Debug, Serialize)]
pub(crate) struct ServerInfo {
    /// Python's launch-time `/server_info` fields, which the HTTP response
    /// carries beneath the fields below.
    #[serde(skip)]
    pub(crate) launch_fields: Arc<serde_json::Map<String, serde_json::Value>>,
    pub(crate) model_path: String,
    pub(crate) served_model_name: String,
    pub(crate) tokenizer_path: String,
    pub(crate) max_context_length: u64,
    pub(crate) max_total_num_tokens: u64,
    pub(crate) num_reserved_tokens: u64,
    pub(crate) version: String,
    /// Opaque owning-runtime boot identity. Overrides any stale
    /// `launch_fields.instance_id` when serialized for HTTP.
    pub(crate) instance_id: String,
    pub(crate) frontend: &'static str,
    /// The server's startup phase durations in seconds, Python's
    /// `TokenizerManager.startup_time` shape.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) startup_time: Option<serde_json::Value>,
    pub(crate) internal_states: Vec<InternalState>,
    pub(crate) host: String,
    pub(crate) port: u16,
    pub(crate) incremental_streaming_output: bool,
    pub(crate) disaggregation_mode: DisaggregationMode,
    pub(crate) allow_auto_truncate: bool,
    pub(crate) skip_tokenizer_init: bool,
    pub(crate) deployment_info: DeploymentInfo,
    /// Under DP, every rank's listener by rank, published by the listener of
    /// DP rank 0 so a client can address each rank's listener directly;
    /// empty, and left out of the JSON, on the other listeners.
    #[serde(skip_serializing_if = "Vec::is_empty")]
    pub(crate) dp_listeners: Vec<DpListener>,
}

/// One DP rank's listener, as `/server_info`'s `dp_listeners` lists it.
#[derive(Clone, Debug, PartialEq, Serialize)]
pub(crate) struct DpListener {
    pub(crate) dp_rank: u32,
    pub(crate) url: String,
}

impl ServerInfo {
    /// The HTTP body: the launch-time fields, with every field of this struct
    /// over them.
    pub(crate) fn to_json(&self) -> serde_json::Result<serde_json::Value> {
        let mut body = (*self.launch_fields).clone();
        if let Some(layout) = self
            .internal_states
            .iter()
            .find_map(|s| s.hicache_object_layout.as_ref())
        {
            body.insert("hicache_object_layout".into(), layout.clone());
        }
        if let serde_json::Value::Object(fields) = serde_json::to_value(self)? {
            body.extend(fields);
        }
        Ok(serde_json::Value::Object(body))
    }
}

/// Scheduler-owned runtime metrics used by the public server-info operation.
///
/// Deserializing into this allowlisted shape is intentional: the scheduler's
/// raw state also contains its full launch arguments, including credentials.
/// Unknown fields are discarded before any transport receives the result,
/// except the ones an embedding package registered by name.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub(crate) struct InternalState {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) last_gen_throughput: Option<f64>,
    #[serde(skip_serializing)]
    pub(crate) hicache_object_layout: Option<serde_json::Value>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) memory_usage: Option<MemoryUsage>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) effective_max_running_requests_per_dp: Option<u64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) avg_spec_accept_length: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) step_time_dict: Option<BTreeMap<u64, Vec<f64>>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) rust_mm_transport: Option<BTreeMap<String, u64>>,
    /// The embedded server's own startup timings, which `/server_info`
    /// reports at the top level as `startup_time`.
    #[serde(skip_serializing)]
    pub(crate) rust_server_startup_time: Option<serde_json::Value>,
    /// The fields an embedding package registered for `/server_info`, after
    /// the typed ones (see [`InternalState::from_scheduler`]).
    #[serde(flatten, skip_deserializing)]
    pub(crate) registered: RegisteredState,
}

impl InternalState {
    /// One rank's public state from the scheduler's raw `state`: the typed
    /// fields above, then each of `registered_keys` the scheduler set, in
    /// that order. Every other field, the launch arguments included, is
    /// dropped.
    pub(crate) fn from_scheduler(
        state: rmpv::Value,
        registered_keys: &[String],
    ) -> Result<Self, rmpv::ext::Error> {
        let registered = match &state {
            rmpv::Value::Map(fields) => registered_keys
                .iter()
                .filter_map(|key| {
                    let (_, value) = fields
                        .iter()
                        .find(|(name, _)| name.as_str() == Some(key.as_str()))?;
                    Some((key.clone(), value.clone()))
                })
                .collect(),
            _ => Vec::new(),
        };
        Ok(Self {
            registered: RegisteredState(registered),
            ..rmpv::ext::from_value(state)?
        })
    }
}

impl InternalState {
    /// Check an embedding package's registered fields: each must be one
    /// `/server_info` does not already report for a rank, and named once.
    pub(crate) fn check_registered_keys(keys: &[String]) -> Result<(), String> {
        let typed = typed_field_names();
        for (index, key) in keys.iter().enumerate() {
            if typed.contains(&key.as_str()) {
                return Err(format!(
                    "server_info state key {key:?} names a field /server_info already reports"
                ));
            }
            if keys[..index].contains(key) {
                return Err(format!("server_info state key {key:?} is registered twice"));
            }
        }
        Ok(())
    }
}

/// The scheduler fields [`InternalState`] decodes, as its `Deserialize`
/// names them: a deserializer that records the field list it is asked for.
fn typed_field_names() -> &'static [&'static str] {
    use serde::de::{Error, Visitor, value};

    struct FieldNames(Option<&'static [&'static str]>);

    impl<'de> serde::Deserializer<'de> for &mut FieldNames {
        type Error = value::Error;

        fn deserialize_any<V: Visitor<'de>>(self, _: V) -> Result<V::Value, Self::Error> {
            Err(Error::custom("only a struct's field names are recorded"))
        }

        fn deserialize_struct<V: Visitor<'de>>(
            self,
            _: &'static str,
            fields: &'static [&'static str],
            _: V,
        ) -> Result<V::Value, Self::Error> {
            self.0 = Some(fields);
            Err(Error::custom("field names recorded"))
        }

        serde::forward_to_deserialize_any! {
            bool i8 i16 i32 i64 i128 u8 u16 u32 u64 u128 f32 f64 char str string
            bytes byte_buf option unit unit_struct newtype_struct seq tuple
            tuple_struct map enum identifier ignored_any
        }
    }

    let mut names = FieldNames(None);
    let _ = InternalState::deserialize(&mut names);
    names.0.expect("InternalState deserializes as a struct")
}

/// Registered scheduler fields, reported as the scheduler built them. They
/// stay MessagePack values rather than JSON: their maps may have integer keys,
/// which JSON reports as strings, as Python's frontend does.
#[derive(Clone, Debug, Default, PartialEq)]
pub(crate) struct RegisteredState(Vec<(String, rmpv::Value)>);

impl Serialize for RegisteredState {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        serializer.collect_map(self.0.iter().map(|(key, value)| (key, value)))
    }
}

/// Public subset of scheduler memory metrics.
///
/// This nested allowlist is intentional: adding a scheduler field does not
/// silently add different public data to HTTP before the gRPC contract can add
/// the same field. New metrics should be promoted here deliberately.
#[derive(Clone, Debug, Default, Deserialize, PartialEq, Serialize)]
#[serde(default)]
pub(crate) struct MemoryUsage {
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) weight: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) kvcache: Option<MemoryMeasurement>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) startup_available: Option<f64>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) token_capacity: Option<u64>,
    /// The target's own window's token capacity, as before windows were named.
    pub(crate) token_capacity_swa: Option<u64>,
    /// Each sliding-window pool's token capacity, by the window's name.
    pub(crate) token_capacity_window: Option<BTreeMap<String, u64>>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub(crate) graph: Option<BTreeMap<String, f64>>,
}

/// The scheduler's KV-cache measurement can be a native float or a NumPy
/// scalar stringified by the MessagePack bridge. Preserve that representation
/// so extracting the typed contract does not change public responses.
#[derive(Clone, Debug, Deserialize, PartialEq, Serialize)]
#[serde(untagged)]
pub(crate) enum MemoryMeasurement {
    Number(f64),
    String(String),
}
