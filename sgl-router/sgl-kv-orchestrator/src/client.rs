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

#[derive(Clone, Debug)]
pub struct Capabilities {
    pub engine_id: String,
    pub epoch: String,
    pub compatibility: Compatibility,
    pub public: std::sync::Arc<Value>,
    pub generation: Option<u64>,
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
        if location["tier"].as_str().is_some_and(is_storage_tier) {
            location["backend"] = self.public["storage_backend"].clone();
            location["backend_namespace"] = self.public["backend_namespace"].clone();
        } else if location.is_object() {
            location["engine_id"] = json!(self.engine_id);
        }
        location
    }
    fn supports(&self, action: &str) -> bool {
        self.public["actions"][action]
            .as_array()
            .is_some_and(|a| a.iter().any(|v| v == ACTION_VERSION))
    }

    pub fn transfer_path(
        &self,
        action: &str,
        source: Option<&str>,
        destination: Option<&str>,
    ) -> Option<(&str, &str)> {
        if !self.supports(action) {
            return None;
        }
        self.public
            .get("transfer_paths")
            .unwrap_or(&self.public["paths"])[action]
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
        protections.iter().find_map(|p| {
            let tier = p["tier"].as_str()?;
            (valid_tier(tier)
                && p["condition"].is_string()
                && requested.is_none_or(|requested| requested == tier)
                && conditions.iter().flatten().all(|condition| {
                    protections
                        .iter()
                        .any(|p| p["tier"] == tier && p["condition"] == *condition)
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
    pub async fn command(&self, url: &str, body: &Value) -> Result<Value, String> {
        self.request(url, Some(body)).await
    }
}
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_first_advertised_matching_transfer_path() {
        for field in ["paths", "transfer_paths"] {
            let mut public = json!({"actions":{"sglang.prefetch":["1.0"],"sglang.demote":["2.0"]}});
            public[field] = json!({
                "sglang.prefetch":[["storage_ssd","storage_dram"],["storage_dram","gpu"]],
                "sglang.demote":[["gpu","storage"]]
            });
            let caps = test_capabilities(public);
            assert_eq!(
                caps.transfer_path("sglang.prefetch", None, None),
                Some(("storage_ssd", "storage_dram"))
            );
            assert_eq!(
                caps.transfer_path("sglang.prefetch", None, Some("gpu")),
                Some(("storage_dram", "gpu"))
            );
            assert_eq!(
                caps.transfer_path("sglang.prefetch", Some("storage_ssd"), Some("gpu")),
                None
            );
            assert_eq!(caps.transfer_path("sglang.demote", None, None), None);
        }
    }

    #[test]
    fn pin_conditions_must_all_match_the_same_advertised_tier() {
        let caps = test_capabilities(json!({
            "actions":{"sglang.pin":["1.0"]},
            "pin_protections":[
                {"tier":"gpu","condition":"eviction_exclusion"},
                {"tier":"host","condition":"eviction_priority"}
            ]
        }));
        let ttl = Some("eviction_exclusion");
        let priority = Some("eviction_priority");
        assert_eq!(caps.pin_tier(None, &[ttl]), Some("gpu"));
        assert_eq!(caps.pin_tier(None, &[priority]), Some("host"));
        assert_eq!(caps.pin_tier(Some("gpu"), &[priority]), None);
        assert_eq!(caps.pin_tier(None, &[ttl, priority]), None);
        assert_eq!(caps.pin_tier(Some("host"), &[]), Some("host"));
    }

    fn test_capabilities(mut public: Value) -> Capabilities {
        public["prefix"] = json!({"layout_id":"full:p1","page_size":1,
            "components":["full"],"hash_scheme":crate::protocol::HASH_SCHEME});
        Capabilities::parse(json!({"engine_id":"worker-a","engine_epoch":"epoch",
            "namespace":"weights","public_protocol":public}))
        .unwrap()
    }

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
