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

/// `EventBatch`, the positional array `[ts, events, attn_dp_rank]`.
#[derive(Deserialize)]
struct EventBatch {
    ts: f64,
    events: Vec<Event>,
    #[serde(default)]
    attn_dp_rank: Option<u32>,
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

/// Fields left at a `None` default are omitted from the map.
#[derive(Deserialize)]
struct BlockStored {
    block_hashes: Vec<i64>,
    parent_block_hash: Option<i64>,
    token_ids: TokenIds,
    block_size: u32,
    lora_id: Option<i64>,
    medium: Option<String>,
    cache_salt: Option<String>,
    session_id: Option<String>,
    lora_name: Option<String>,
    mm_routing_spans: Option<Vec<Option<BlockSpans>>>,
}

/// One block's `[start, length, label]` runs of labeled multimodal tokens.
type BlockSpans = Vec<(u64, u64, String)>;

#[derive(Deserialize)]
struct BlockRemoved {
    block_hashes: Vec<i64>,
    medium: Option<String>,
}

/// Token IDs, or `[token, next token]` pairs on EAGLE pages.
enum TokenIds {
    Single(Vec<u64>),
    Pairs(Vec<(u64, u64)>),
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
                    Some(TokenId::Pair(first)) => {
                        let mut pairs = Vec::with_capacity(capacity);
                        pairs.push(first);
                        while let Some(pair) = seq.next_element()? {
                            pairs.push(pair);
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
            TokenIds::Pairs(pairs) => pb::block_stored::TokenIds::Pairs(pb::TokenIdPairList {
                pairs: pairs
                    .into_iter()
                    .map(|(first, second)| pb::TokenIdPair { first, second })
                    .collect(),
            }),
        };
        let mm_routing_spans = self.mm_routing_spans.unwrap_or_default().into_iter();
        pb::BlockStored {
            block_hashes: self.block_hashes,
            parent_block_hash: self.parent_block_hash,
            token_ids: Some(token_ids),
            block_size: self.block_size,
            lora_id: self.lora_id,
            medium: self.medium,
            cache_salt: self.cache_salt,
            session_id: self.session_id,
            lora_name: self.lora_name,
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
}
