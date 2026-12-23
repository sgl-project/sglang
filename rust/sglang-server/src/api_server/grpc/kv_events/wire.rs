//! The scheduler's KV event batches as `ZmqEventPublisher` encodes them with
//! msgspec (`python/sglang/srt/disaggregation/kv_events.py`), decoded into
//! `sglang.api.v1` messages.

use std::fmt;

use serde::Deserialize;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, SeqAccess, Visitor};
use sglang_api_types::api::v1 as pb;

/// Decode the payload of the batch numbered `sequence_number`.
pub(super) fn decode_batch(
    sequence_number: u64,
    payload: &[u8],
) -> Result<pb::KvEventBatch, rmp_serde::decode::Error> {
    let EventBatch {
        ts,
        events,
        attn_dp_rank,
    } = rmp_serde::from_slice(payload)?;
    Ok(pb::KvEventBatch {
        sequence_number,
        ts,
        attn_dp_rank,
        events: events.into_iter().map(Event::into_proto).collect(),
    })
}

/// `EventBatch`, the positional array `[ts, events, attn_dp_rank]`. The
/// publisher extends it by appending elements, so any after these are ignored.
struct EventBatch {
    ts: f64,
    events: Vec<Event>,
    attn_dp_rank: Option<u32>,
}

impl<'de> Deserialize<'de> for EventBatch {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EventBatchVisitor;

        impl<'de> Visitor<'de> for EventBatchVisitor {
            type Value = EventBatch;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a KV event batch array")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<EventBatch, A::Error> {
                let ts = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(0, &self))?;
                let events = seq
                    .next_element()?
                    .ok_or_else(|| de::Error::invalid_length(1, &self))?;
                let attn_dp_rank = seq.next_element::<Option<u32>>()?.flatten();
                while seq.next_element::<IgnoredAny>()?.is_some() {}
                Ok(EventBatch {
                    ts,
                    events,
                    attn_dp_rank,
                })
            }
        }

        deserializer.deserialize_seq(EventBatchVisitor)
    }
}

/// `KVCacheEvent`, a map tagged with its Python class name.
enum Event {
    BlockStored(BlockStored),
    BlockRemoved(BlockRemoved),
    AllBlocksCleared,
}

/// msgspec writes the `type` tag as the map's first key, so the rest of the map
/// decodes straight into its variant; `#[serde(tag)]` would buffer the whole
/// event, token ids included, to look for the tag.
impl<'de> Deserialize<'de> for Event {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct EventVisitor;

        impl<'de> Visitor<'de> for EventVisitor {
            type Value = Event;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a KV cache event map whose first key is `type`")
            }

            fn visit_map<A: MapAccess<'de>>(self, mut map: A) -> Result<Event, A::Error> {
                const VARIANTS: &[&str] = &["BlockStored", "BlockRemoved", "AllBlocksCleared"];
                if map.next_key::<&str>()? != Some("type") {
                    return Err(de::Error::custom("the event's first key is not `type`"));
                }
                let tag: &str = map.next_value()?;
                let rest = de::value::MapAccessDeserializer::new(map);
                match tag {
                    "BlockStored" => BlockStored::deserialize(rest).map(Event::BlockStored),
                    "BlockRemoved" => BlockRemoved::deserialize(rest).map(Event::BlockRemoved),
                    "AllBlocksCleared" => {
                        IgnoredAny::deserialize(rest)?;
                        Ok(Event::AllBlocksCleared)
                    }
                    other => Err(de::Error::unknown_variant(other, VARIANTS)),
                }
            }
        }

        deserializer.deserialize_map(EventVisitor)
    }
}

/// Fields left at a `None` default are omitted from the map; the deprecated
/// `lora_id`, which no producer sets, is ignored.
#[derive(Deserialize)]
struct BlockStored {
    block_hashes: Vec<i64>,
    parent_block_hash: Option<i64>,
    token_ids: TokenIds,
    block_size: u32,
    medium: Option<String>,
    cache_salt: Option<String>,
    session_id: Option<String>,
    lora_name: Option<String>,
    mm_routing_spans: Option<Vec<Option<BlockSpans>>>,
    /// Outer `None`: the key is omitted; `Some(None)`: explicit nil, unsalted.
    #[serde(default, deserialize_with = "present")]
    request_cache_salt: Option<Option<String>>,
    ownership: Option<String>,
    component_types: Option<Vec<String>>,
}

/// Wraps a present value, nil included, so `#[serde(default)]` alone means
/// the key was omitted.
fn present<'de, D: Deserializer<'de>>(deserializer: D) -> Result<Option<Option<String>>, D::Error> {
    Option::deserialize(deserializer).map(Some)
}

/// One block's `[start, length, label]` runs of labeled multimodal tokens.
type BlockSpans = Vec<(u64, u64, String)>;

#[derive(Deserialize)]
struct BlockRemoved {
    block_hashes: Vec<i64>,
    medium: Option<String>,
    ownership: Option<String>,
}

/// Token IDs, or `[token, next token]` pairs on EAGLE pages, flattened as
/// `TokenIdPairList` sends them.
enum TokenIds {
    Single(Vec<u64>),
    Pairs(Vec<u64>),
}

/// The first element picks the form, in one pass; `#[serde(untagged)]` would
/// buffer the whole list and decode it again for each form it tries.
impl<'de> Deserialize<'de> for TokenIds {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokenIdsVisitor;

        impl<'de> Visitor<'de> for TokenIdsVisitor {
            type Value = TokenIds;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a list of token ids or of token id pairs")
            }

            fn visit_seq<A: SeqAccess<'de>>(self, mut seq: A) -> Result<TokenIds, A::Error> {
                // Arbitrary bound on the preallocation a length prefix can ask for.
                let capacity = seq.size_hint().unwrap_or(0).min(1 << 20);
                match seq.next_element::<TokenId>()? {
                    None => Ok(TokenIds::Single(Vec::new())),
                    Some(TokenId::Single(first)) => {
                        let mut ids = Vec::with_capacity(capacity);
                        ids.push(first);
                        while let Some(id) = seq.next_element()? {
                            ids.push(id);
                        }
                        Ok(TokenIds::Single(ids))
                    }
                    Some(TokenId::Pair((token, next))) => {
                        let mut pairs = Vec::with_capacity(2 * capacity);
                        pairs.extend([token, next]);
                        while let Some((token, next)) = seq.next_element::<(u64, u64)>()? {
                            pairs.extend([token, next]);
                        }
                        Ok(TokenIds::Pairs(pairs))
                    }
                }
            }
        }

        deserializer.deserialize_seq(TokenIdsVisitor)
    }
}

/// The first element of `token_ids`: an id, or an `[id, id]` pair.
enum TokenId {
    Single(u64),
    Pair((u64, u64)),
}

impl<'de> Deserialize<'de> for TokenId {
    fn deserialize<D: Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct TokenIdVisitor;

        impl<'de> Visitor<'de> for TokenIdVisitor {
            type Value = TokenId;

            fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
                f.write_str("a token id or a pair of token ids")
            }

            fn visit_u64<E: de::Error>(self, id: u64) -> Result<TokenId, E> {
                Ok(TokenId::Single(id))
            }

            fn visit_seq<A: SeqAccess<'de>>(self, seq: A) -> Result<TokenId, A::Error> {
                let pair = Deserialize::deserialize(de::value::SeqAccessDeserializer::new(seq))?;
                Ok(TokenId::Pair(pair))
            }
        }

        deserializer.deserialize_any(TokenIdVisitor)
    }
}

impl Event {
    fn into_proto(self) -> pb::KvCacheEvent {
        use pb::kv_cache_event::Event as Proto;
        let event = match self {
            Event::BlockStored(stored) => Proto::BlockStored(stored.into_proto()),
            Event::BlockRemoved(removed) => Proto::BlockRemoved(pb::BlockRemoved {
                block_hashes: removed.block_hashes,
                medium: removed.medium,
                ownership: removed.ownership,
            }),
            Event::AllBlocksCleared => Proto::AllBlocksCleared(pb::AllBlocksCleared {}),
        };
        pb::KvCacheEvent { event: Some(event) }
    }
}

impl BlockStored {
    fn into_proto(self) -> pb::BlockStored {
        let token_ids = match self.token_ids {
            TokenIds::Single(token_ids) => {
                pb::block_stored::TokenIds::Single(pb::TokenIdList { token_ids })
            }
            TokenIds::Pairs(token_ids) => {
                pb::block_stored::TokenIds::Pairs(pb::TokenIdPairList { token_ids })
            }
        };
        let mm_routing_spans = self.mm_routing_spans.unwrap_or_default().into_iter();
        let (request_cache_salt, request_unsalted) = match self.request_cache_salt {
            None => (None, false),
            Some(None) => (None, true),
            Some(Some(salt)) => (Some(salt), false),
        };
        pb::BlockStored {
            block_hashes: self.block_hashes,
            parent_block_hash: self.parent_block_hash,
            token_ids: Some(token_ids),
            block_size: self.block_size,
            medium: self.medium,
            cache_salt: self.cache_salt,
            session_id: self.session_id,
            lora_name: self.lora_name,
            request_cache_salt,
            request_unsalted,
            ownership: self.ownership,
            component_types: self.component_types.unwrap_or_default(),
            mm_routing_spans: mm_routing_spans
                .map(|spans| pb::BlockMmRoutingSpans {
                    spans: spans
                        .unwrap_or_default()
                        .into_iter()
                        .map(|(start, length, label)| pb::MmRoutingSpan {
                            start,
                            length,
                            label,
                        })
                        .collect(),
                })
                .collect(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The decoder relies on msgspec writing `type` first: an event in another
    /// key order is rejected, not read as some other event.
    #[test]
    fn an_event_whose_first_key_is_not_type_is_rejected() {
        let event = serde_json::json!({"block_hashes": [1], "type": "BlockRemoved"});
        let payload = rmp_serde::to_vec(&(1.5, [event], 0)).unwrap();
        assert!(decode_batch(0, &payload).is_err());
    }

    /// Elements the publisher appends to a batch, such as a 16-byte id, are
    /// skipped; they must not make the relay drop every batch.
    #[test]
    fn elements_appended_to_a_batch_are_ignored() {
        let event = || serde_json::json!({"type": "BlockRemoved", "block_hashes": [1]});
        let id = || rmpv::Value::Binary(vec![1; 16]);
        for payload in [
            rmp_serde::to_vec(&(1.5, [event()], 2, id())).unwrap(),
            rmp_serde::to_vec(&(1.5, [event()], 2, id(), "next")).unwrap(),
        ] {
            let batch = decode_batch(7, &payload).unwrap();
            assert_eq!((batch.attn_dp_rank, batch.events.len()), (Some(2), 1));
        }
    }

    /// An omitted `request_cache_salt` falls back to `cache_salt`; an explicit
    /// nil means unsalted.
    #[test]
    fn an_omitted_request_cache_salt_is_not_unsalted() {
        let stored = |event: serde_json::Value| {
            let payload = rmp_serde::to_vec(&(1.5, [event], 0)).unwrap();
            let batch = decode_batch(0, &payload).unwrap();
            match batch.events.into_iter().next().unwrap().event {
                Some(pb::kv_cache_event::Event::BlockStored(stored)) => stored,
                other => panic!("{other:?}"),
            }
        };
        let event = |salt: Option<serde_json::Value>| {
            let mut event = serde_json::json!({
                "type": "BlockStored",
                "block_hashes": [1],
                "parent_block_hash": null,
                "token_ids": [1],
                "block_size": 1,
                "cache_salt": "engine",
            });
            if let Some(salt) = salt {
                event["request_cache_salt"] = salt;
            }
            event
        };

        let omitted = stored(event(None));
        assert_eq!(
            (omitted.request_cache_salt, omitted.request_unsalted),
            (None, false)
        );
        let unsalted = stored(event(Some(serde_json::Value::Null)));
        assert_eq!(
            (unsalted.request_cache_salt, unsalted.request_unsalted),
            (None, true)
        );
    }
}
