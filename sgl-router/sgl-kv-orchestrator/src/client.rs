// SPDX-FileCopyrightText: Copyright (c) 2026 The SGLang Authors
// SPDX-License-Identifier: Apache-2.0

//! Bounded Engine KV control HTTP adapter.

use crate::{
    models::{Compatibility, PrefixTarget},
    protocol::{is_storage_tier, valid_tier, validate_compatibility, ACTION_VERSION},
};
use bytes::BytesMut;
use futures::StreamExt;
use reqwest::{header::HeaderValue, Client};
use serde_json::{json, Value};
use std::time::Duration;

const SALT_ENCODING: &str =
    r#"sha256 of compact UTF-8 JSON ["sglang.kv.weight.v1", namespace, original_salt_or_null]"#;

pub(crate) fn encode_salt(namespace: &str, salt: Option<&str>) -> String {
    use sha2::{Digest, Sha256};
    let bytes = serde_json::to_vec(&(
        "sglang.kv.weight.v1",
        namespace,
        salt.filter(|s| !s.is_empty()),
    ))
    .unwrap();
    format!("{:x}", Sha256::digest(bytes))
}

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub key_namespace: Option<String>,
    pub engine_id: String,
    pub epoch: String,
    pub compatibility: Compatibility,
    pub public: std::sync::Arc<Value>,
    pub generation: Option<u64>,
}

impl Capabilities {
    pub fn parse(value: Value) -> Result<Self, String> {
        let public = value["public_protocol"].clone();
        let prefix = &public["prefix"];
        let compatibility = Compatibility {
            namespace: value["namespace"]
                .as_str()
                .ok_or("namespace absent")?
                .into(),
            cache_salt: None,
            layout_id: prefix["layout_id"].as_str().ok_or("layout absent")?.into(),
            page_size: prefix["page_size"]
                .as_u64()
                .filter(|n| (1..=256).contains(n))
                .ok_or("page size absent")?,
            components: serde_json::from_value(prefix["components"].clone())
                .map_err(|_| "components absent")?,
            hash_scheme: prefix["hash_scheme"]
                .as_str()
                .ok_or("hash scheme absent")?
                .into(),
        };
        validate_compatibility(&compatibility).map_err(|_| "invalid compatibility")?;
        let key_namespace = value["cache_salt_namespace"].as_str().map(str::to_owned);
        if key_namespace.is_some() && value["cache_salt_encoding"] != SALT_ENCODING {
            return Err("unsupported cache salt encoding".into());
        }
        Ok(Self {
            key_namespace,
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
            compatibility,
            public: public.into(),
        })
    }

    pub fn context(&self, caller: &str) -> Value {
        json!({
            "engine_id": self.engine_id,
            "engine_epoch": self.epoch,
            "namespace": self.compatibility.namespace,
            "caller_id": caller,
        })
    }

    pub fn cancel(&self, context: &Value, reference: &Value) -> Value {
        let mut command = json!({"kind": "cancel", "ref": reference});
        // The Engine build advertising "paths" scopes Cancel through ref.context.
        if self.public.get("paths").is_none() || self.public.get("transfer_paths").is_some() {
            command["context"] = context.clone();
        }
        command
    }

    pub fn hash_namespace(&self) -> Option<&str> {
        (self.public["hash_only_execution"] == true
            && self.public["page_hash_scheme"] == crate::protocol::PAGE_HASH_SCHEME)
            .then_some(self.key_namespace.as_deref())
            .flatten()
    }

    pub fn compatible(&self, prefix: &PrefixTarget) -> bool {
        let mut expected = self.compatibility.clone();
        if prefix.page_hashes.is_some() {
            if self.hash_namespace().is_none()
                || self.hash_namespace() != prefix.key_namespace.as_deref()
            {
                return false;
            }
            expected.hash_scheme = crate::protocol::PAGE_HASH_SCHEME.into();
        }
        expected.cache_salt = prefix.compatibility.cache_salt.clone();
        let mut actual = prefix.compatibility.clone();
        actual.components.sort();
        expected.components.sort();
        actual == expected
    }

    pub fn bind_location(&self, mut location: Value) -> Option<Value> {
        let original = location.clone();
        if location["tier"].as_str().is_some_and(is_storage_tier) {
            location["backend"] = self.public["storage_backend"].clone();
            location["backend_namespace"] = self.public["backend_namespace"].clone();
        } else if location.is_object() {
            location["engine_id"] = json!(self.engine_id);
        }
        for key in ["engine_id", "backend", "backend_namespace"] {
            if !original[key].is_null() && original[key] != location[key] {
                return None;
            }
        }
        Some(location)
    }

    fn supports(&self, action: &str) -> bool {
        self.public["actions"][action]
            .as_array()
            .is_some_and(|versions| versions.iter().any(|version| version == ACTION_VERSION))
    }

    pub fn prefetch_path(
        &self,
        source: Option<&str>,
        destination: Option<&str>,
    ) -> Option<(&str, &str)> {
        if !self.supports("sglang.prefetch") {
            return None;
        }
        self.public
            .get("transfer_paths")
            .unwrap_or(&self.public["paths"])["sglang.prefetch"]
            .as_array()?
            .iter()
            .find_map(|path| {
                let [src, dst] = path.as_array()?.as_slice() else {
                    return None;
                };
                let (src, dst) = (src.as_str()?, dst.as_str()?);
                (valid_tier(src)
                    && valid_tier(dst)
                    && source.is_none_or(|tier| tier == src)
                    && destination.is_none_or(|tier| tier == dst))
                .then_some((src, dst))
            })
    }

    pub fn pin_tier(&self, requested: Option<&str>, conditions: &[Option<&str>]) -> Option<&str> {
        if !self.supports("sglang.pin") {
            return None;
        }
        let protections = self.public["pin_protections"].as_array()?;
        protections.iter().find_map(|protection| {
            let tier = protection["tier"].as_str()?;
            (valid_tier(tier)
                && protection["condition"].is_string()
                && requested.is_none_or(|requested| requested == tier)
                && conditions.iter().flatten().all(|condition| {
                    protections.iter().any(|candidate| {
                        candidate["tier"] == tier && candidate["condition"] == *condition
                    })
                }))
            .then_some(tier)
        })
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
        if (claim_lookup || body.is_some_and(|command| command["kind"] == "query"))
            && status == reqwest::StatusCode::NOT_FOUND
            && value["success"] == false
            && value["error"]["code"] == "missing"
        {
            // The owner confirmed the requested record is absent in the requested epoch.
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

    pub async fn command(&self, url: &str, body: &Value) -> Result<Value, String> {
        self.request(url, Some(body)).await
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn caps(mut public: Value) -> Capabilities {
        public["prefix"] = json!({
            "layout_id": "full",
            "page_size": 1,
            "components": ["full"],
            "hash_scheme": crate::protocol::HASH_SCHEME,
        });
        let data = json!({
            "engine_id": "a",
            "engine_epoch": "1",
            "namespace": "weights",
            "public_protocol": public,
        });
        Capabilities::parse(data).unwrap()
    }

    #[test]
    fn match_advertised_path_version_and_pin_conditions() {
        let prefetch = "sglang.prefetch";
        for field in ["paths", "transfer_paths"] {
            let mut public = json!({
                "actions": {prefetch: ["1.0"], "sglang.pin": ["1.0"]},
                "pin_protections": [
                    {"tier": "gpu", "condition": "eviction_exclusion"},
                    {"tier": "host", "condition": "eviction_priority"},
                ],
            });
            public[field] = json!({prefetch: [["storage_ssd", "storage_dram"], ["host", "gpu"]]});
            let mut unsupported = public.clone();
            unsupported["actions"][prefetch] = json!(["2.0"]);
            assert_eq!(caps(unsupported).prefetch_path(None, None), None);
            let caps = caps(public);
            let context = caps.context("router");
            let cancel = caps.cancel(&context, &json!({"context": context}));
            assert_eq!(cancel["ref"]["context"], context);
            assert_eq!(cancel.get("context").is_some(), field == "transfer_paths");
            let path = |source, destination| caps.prefetch_path(source, destination);
            assert_eq!(path(None, None), Some(("storage_ssd", "storage_dram")));
            assert_eq!(path(None, Some("gpu")), Some(("host", "gpu")));
            assert_eq!(path(Some("storage_ssd"), Some("gpu")), None);
            let priority = Some("eviction_priority");
            assert_eq!(caps.pin_tier(None, &[priority]), Some("host"));
            assert_eq!(caps.pin_tier(Some("gpu"), &[priority]), None);
            assert_eq!(
                caps.pin_tier(None, &[priority, Some("eviction_exclusion")]),
                None
            );
        }
    }
}
