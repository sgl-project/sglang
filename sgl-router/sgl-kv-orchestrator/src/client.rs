//! Bounded Engine KV control HTTP adapter.
use crate::{
    models::{Compatibility, PrefixTarget},
    protocol::{validate_compatibility, ACTION_VERSION},
};
use bytes::BytesMut;
use futures::StreamExt;
use reqwest::{header::HeaderValue, Client};
use serde_json::{json, Value};
use std::time::Duration;

#[derive(Clone, Debug, Default, PartialEq)]
pub struct CapacitySnapshot {
    pub host_capacity_tokens: Option<u64>,
    pub host_available_tokens: Option<u64>,
    pub active_read_jobs: u64,
    pub queued_read_jobs: u64,
    pub inflight_read_tokens: u64,
    pub admission_held_tokens: u64,
    pub cumulative_loaded_tokens: Option<u64>,
    pub cumulative_restore_seconds: Option<f64>,
    pub cumulative_queue_seconds: Option<f64>,
    pub cumulative_jobs_started: Option<u64>,
    pub protected_tokens: u64,
}

impl CapacitySnapshot {
    pub fn parse(value: &Value) -> Self {
        let reads = &value["storage_reads"];
        let host_pool = &value["host_pool"];
        let protection = &value["protection"];
        Self {
            host_capacity_tokens: reads["native_host_capacity_tokens"]
                .as_u64()
                .or_else(|| host_pool["capacity_tokens"].as_u64()),
            host_available_tokens: reads["native_host_available_tokens"]
                .as_u64()
                .or_else(|| host_pool["available_tokens"].as_u64()),
            active_read_jobs: reads["native_active_jobs"].as_u64().unwrap_or(0),
            queued_read_jobs: reads["native_queued_jobs"].as_u64().unwrap_or(0),
            inflight_read_tokens: reads["native_inflight_tokens"].as_u64().unwrap_or(0),
            admission_held_tokens: reads["native_admission_held_tokens"].as_u64().unwrap_or(0),
            cumulative_loaded_tokens: reads["native_loaded_tokens"].as_u64(),
            cumulative_restore_seconds: reads["native_restore_seconds"].as_f64(),
            cumulative_queue_seconds: reads["native_queue_seconds"].as_f64(),
            cumulative_jobs_started: reads["native_jobs_started"].as_u64(),
            protected_tokens: protection["protected_tokens"].as_u64().unwrap_or(0),
        }
    }
}

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub engine_id: String,
    pub epoch: String,
    pub compatibility: Compatibility,
    pub public: std::sync::Arc<Value>,
    pub generation: Option<u64>,
    pub host_capacity_tokens: Option<u64>,
}
impl Capabilities {
    pub fn parse(value: Value) -> Result<Self, String> {
        let public = value["public_protocol"].clone();
        let p = &public["prefix"];
        let compatibility = Compatibility {
            namespace: value["namespace"]
                .as_str()
                .ok_or("namespace absent")?
                .into(),
            cache_salt: None,
            layout_id: p["layout_id"].as_str().ok_or("layout absent")?.into(),
            page_size: p["page_size"]
                .as_u64()
                .filter(|n| (1..=256).contains(n))
                .ok_or("page size absent")?,
            components: serde_json::from_value(p["components"].clone())
                .map_err(|_| "components absent")?,
            hash_scheme: p["hash_scheme"]
                .as_str()
                .ok_or("hash scheme absent")?
                .into(),
        };
        validate_compatibility(&compatibility).map_err(|_| "invalid compatibility")?;
        Ok(Self {
            engine_id: value["engine_id"]
                .as_str()
                .ok_or("engine id absent")?
                .into(),
            epoch: value["engine_epoch"]
                .as_str()
                .or_else(|| value["epoch"].as_str())
                .ok_or("epoch absent")?
                .into(),
            generation: value["executor"]["cache_generation"].as_u64(),
            host_capacity_tokens: public["host_capacity_tokens"]
                .as_u64()
                .or_else(|| value["executor"]["host_capacity_tokens"].as_u64()),
            compatibility,
            public: public.into(),
        })
    }
    pub fn context(&self, caller: &str) -> Value {
        json!({"engine_id":self.engine_id,"engine_epoch":self.epoch,"namespace":self.compatibility.namespace,"caller_id":caller})
    }
    pub fn cancel(&self, context: &Value, reference: &Value) -> Value {
        let mut command = json!({"kind":"cancel", "ref":reference});
        // The Engine build advertising "paths" scopes Cancel through ref.context.
        if self.public.get("paths").is_none() || self.public.get("transfer_paths").is_some() {
            command["context"] = context.clone();
        }
        command
    }

    pub fn compatible(&self, prefix: &PrefixTarget) -> bool {
        let mut expected = self.compatibility.clone();
        expected.cache_salt = prefix.compatibility.cache_salt.clone();
        let mut actual = prefix.compatibility.clone();
        actual.components.sort();
        expected.components.sort();
        actual == expected
    }
    pub fn bind_location(&self, mut location: Value) -> Value {
        if location["tier"] == "storage" {
            location["backend"] = self.public["storage_backend"].clone();
            location["backend_namespace"] = self.public["backend_namespace"].clone();
        } else if location.is_object() {
            location["engine_id"] = json!(self.engine_id);
        }
        location
    }
    pub fn path(&self, action: &str, source: &str, destination: &str) -> bool {
        self.public["actions"][action]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == ACTION_VERSION))
            && self
                .public
                .get("transfer_paths")
                .unwrap_or(&self.public["paths"])[action]
                .as_array()
                .is_some_and(|paths| paths.iter().any(|v| v == &json!([source, destination])))
    }
}
#[derive(Clone)]
pub struct EngineClient {
    client: Client,
    max_bytes: usize,
    auth: Option<HeaderValue>,
}
impl EngineClient {
    pub fn new(timeout_ms: u64, max_bytes: usize, auth: Option<HeaderValue>) -> Self {
        Self {
            client: Client::builder()
                .timeout(Duration::from_millis(timeout_ms))
                .redirect(reqwest::redirect::Policy::none())
                .build()
                .expect("rustls client"),
            max_bytes,
            auth,
        }
    }
    async fn request(&self, url: &str, body: Option<&Value>) -> Result<Value, String> {
        let mut req = if let Some(body) = body {
            self.client.post(format!("{url}/v1/kv/control")).json(body)
        } else {
            self.client.get(format!("{url}/v1/kv/capabilities"))
        };
        if let Some(auth) = &self.auth {
            req = req.header("authorization", auth);
        }
        let response = req.send().await.map_err(|e| e.to_string())?;
        let status = response.status();
        if response
            .content_length()
            .is_some_and(|n| n > self.max_bytes as u64)
        {
            return Err("engine response capacity".into());
        }
        let mut stream = response.bytes_stream();
        let mut bytes = BytesMut::new();
        while let Some(chunk) = stream.next().await {
            let chunk = chunk.map_err(|e| e.to_string())?;
            if chunk.len() > self.max_bytes.saturating_sub(bytes.len()) {
                return Err("engine response capacity".into());
            }
            bytes.extend_from_slice(&chunk);
        }
        let mut value: Value = serde_json::from_slice(&bytes).map_err(|e| e.to_string())?;
        let claim_lookup = body.is_some_and(|command| command["kind"] == "claim");
        if claim_lookup
            && status == reqwest::StatusCode::NOT_FOUND
            && value["success"] == false
            && value["error"]["code"] == "missing"
        {
            // The owner confirmed the claim is absent in the requested epoch.
            return Ok(Value::Null);
        }
        if !status.is_success() || value["success"] != true {
            return Err(format!("engine {status}: {}", value["error"]));
        }
        if claim_lookup && !value["data"].is_object() {
            return Err("engine returned an invalid claim".into());
        }
        Ok(value["data"].take())
    }
    pub async fn capabilities(&self, url: &str) -> Result<Capabilities, String> {
        Capabilities::parse(self.request(url, None).await?)
    }
    pub async fn capacity(&self, url: &str, context: &Value) -> Result<CapacitySnapshot, String> {
        let reply = self
            .request(url, Some(&json!({"kind": "capacity", "context": context})))
            .await?;
        Ok(CapacitySnapshot::parse(&reply))
    }
    pub async fn command(&self, url: &str, body: &Value) -> Result<Value, String> {
        self.request(url, Some(body)).await
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_engine_owns_salt_transformation() {
        let value = json!({"engine_id":"worker-a","engine_epoch":"epoch","namespace":"weights",
            "cache_salt_encoding":r#"sha256 of compact UTF-8 JSON ["sglang.kv.weight.v1", namespace, original_salt_or_null]"#,
            "public_protocol":{"prefix":{"layout_id":"full:p64","page_size":64,"components":["full"],"hash_scheme":"sglang.sha256.u32le.i64.v1"}}});
        let caps = Capabilities::parse(value).unwrap();
        let mut c = caps.compatibility.clone();
        c.cache_salt = Some("raw-trial-salt".into());
        let prefix = PrefixTarget {
            kind: "prefix".into(),
            compatibility: c,
            start_token: 0,
            end_token: 64,
            token_ids: Some(vec![1; 64]),
        };
        assert!(caps.compatible(&prefix));
        assert_eq!(
            prefix.compatibility.cache_salt.as_deref(),
            Some("raw-trial-salt")
        );
    }
}
