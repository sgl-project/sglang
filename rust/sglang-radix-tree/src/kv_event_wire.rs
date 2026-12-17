//! KV cache events encoded as msgpack, byte for byte as msgspec encodes the
//! `BlockStored` / `BlockRemoved` / `AllBlocksCleared` structs of
//! `python/sglang/srt/disaggregation/kv_events.py`; the field order, the
//! omitted defaults and the Python-side namespacing are those of
//! `_kv_event_from_tagged` in `mem_cache/rust_tree_core/adapter.py`.

use crate::node::MediaToken;
use crate::unified_tree_core::{KvCacheEvent, kv_event_namespace_seed_of, namespaced_block_hash};

/// What the encoder asks of the Python side: the LoRA names and the
/// multimodal routing labels live in Python tables.
pub(crate) trait EventLookups {
    /// `KvEventLoraNames.resolve` when `resolve`, else `KvEventLoraNames.get`.
    fn lora_name(&mut self, extra_key: Option<&str>, resolve: bool) -> Option<String>;
    /// Whether `MM_ROUTING_LABELS` holds any label.
    fn has_mm_labels(&mut self) -> bool;
    /// `MM_ROUTING_LABELS.get(token)`.
    fn mm_label(&mut self, token: i64) -> Option<String>;
    /// `MM_PAD_SHIFT_VALUE`: no text token is at or above it.
    fn mm_pad_shift(&self) -> i64;
}

/// One element of `token_ids` on the wire.
pub(crate) trait WireAtom {
    fn write(&self, out: &mut Vec<u8>);
    /// The token a routing label is looked up by; None for bigram atoms,
    /// which are never labeled.
    fn label_token(&self) -> Option<i64>;
}

impl WireAtom for i64 {
    fn write(&self, out: &mut Vec<u8>) {
        write_int(out, *self);
    }
    fn label_token(&self) -> Option<i64> {
        Some(*self)
    }
}

impl WireAtom for (i64, i64) {
    fn write(&self, out: &mut Vec<u8>) {
        write_array_len(out, 2);
        write_int(out, self.0);
        write_int(out, self.1);
    }
    fn label_token(&self) -> Option<i64> {
        None
    }
}

impl WireAtom for MediaToken {
    fn write(&self, out: &mut Vec<u8>) {
        write_int(out, self.token());
    }
    fn label_token(&self) -> Option<i64> {
        Some(self.token())
    }
}

impl WireAtom for (MediaToken, MediaToken) {
    fn write(&self, out: &mut Vec<u8>) {
        write_array_len(out, 2);
        write_int(out, self.0.token());
        write_int(out, self.1.token());
    }
    fn label_token(&self) -> Option<i64> {
        None
    }
}

/// Append each event, as one element of `KVEventBatch.events`, to `out`.
pub(crate) fn encode_events<A: WireAtom>(
    events: &[KvCacheEvent<A>],
    dynamo_format: bool,
    lookups: &mut impl EventLookups,
    out: &mut Vec<u8>,
) {
    for event in events {
        encode_event(event, dynamo_format, lookups, out);
    }
}

fn encode_event<A: WireAtom>(
    event: &KvCacheEvent<A>,
    dynamo_format: bool,
    lookups: &mut impl EventLookups,
    out: &mut Vec<u8>,
) {
    match event {
        KvCacheEvent::BlockStored {
            block_hashes,
            parent_block_hash,
            token_ids,
            block_size,
            medium,
            namespace,
            has_request_cache_salt,
            session_id,
        } => {
            let extra_key = namespace.extra_key();
            let lora_name = lookups.lora_name(extra_key, dynamo_format);
            let seed = python_namespace_seed(extra_key, lora_name.is_some(), dynamo_format);
            let spans = if dynamo_format {
                mm_routing_spans(token_ids, *block_size, block_hashes.len(), lookups)
            } else {
                None
            };
            let request_cache_salt = (dynamo_format && *has_request_cache_salt)
                .then(|| namespace.as_ref().request_cache_salt());
            let cache_salt = namespace.cache_salt();
            // "type", the five fields without defaults, medium (never None
            // here), then the defaulted fields that are set.
            let fields = 7
                + usize::from(cache_salt.is_some())
                + usize::from(session_id.is_some())
                + usize::from(lora_name.is_some())
                + usize::from(spans.is_some())
                + usize::from(request_cache_salt.is_some());
            write_map_len(out, fields);
            write_str(out, "type");
            write_str(out, "BlockStored");
            write_str(out, "block_hashes");
            write_hashes(out, block_hashes, seed.as_ref());
            write_str(out, "parent_block_hash");
            match parent_block_hash {
                Some(parent) => write_int(out, namespaced_block_hash(seed.as_ref(), *parent)),
                None => write_nil(out),
            }
            write_str(out, "token_ids");
            write_array_len(out, token_ids.len());
            for token in token_ids {
                token.write(out);
            }
            write_str(out, "block_size");
            write_int(out, *block_size as i64);
            write_str(out, "lora_id");
            write_nil(out);
            write_str(out, "medium");
            write_str(out, medium.as_str());
            if let Some(cache_salt) = cache_salt {
                write_str(out, "cache_salt");
                write_str(out, cache_salt);
            }
            if let Some(session_id) = session_id {
                write_str(out, "session_id");
                write_str(out, session_id);
            }
            if let Some(lora_name) = &lora_name {
                write_str(out, "lora_name");
                write_str(out, lora_name);
            }
            if let Some(spans) = &spans {
                write_str(out, "mm_routing_spans");
                write_spans(out, spans);
            }
            if let Some(request_cache_salt) = request_cache_salt {
                write_str(out, "request_cache_salt");
                match request_cache_salt {
                    Some(salt) => write_str(out, salt),
                    None => write_nil(out),
                }
            }
        }
        KvCacheEvent::BlockRemoved {
            block_hashes,
            medium,
            extra_key,
        } => {
            let extra_key = extra_key.as_deref();
            let has_lora = !dynamo_format && lookups.lora_name(extra_key, false).is_some();
            let seed = python_namespace_seed(extra_key, has_lora, dynamo_format);
            write_map_len(out, 3);
            write_str(out, "type");
            write_str(out, "BlockRemoved");
            write_str(out, "block_hashes");
            write_hashes(out, block_hashes, seed.as_ref());
            write_str(out, "medium");
            write_str(out, medium.as_str());
        }
        KvCacheEvent::AllBlocksCleared => {
            write_map_len(out, 1);
            write_str(out, "type");
            write_str(out, "AllBlocksCleared");
        }
    }
}

/// The default format namespaces a LoRA or bidirectional extra key's hashes
/// here; the dynamo format's hashes come out of the core already namespaced.
fn python_namespace_seed(
    extra_key: Option<&str>,
    has_lora_name: bool,
    dynamo_format: bool,
) -> Option<crate::node::HashDigest> {
    let bidir = extra_key.is_some_and(|key| key.starts_with(crate::node::BIDIR_EXTRA_KEY_PREFIX));
    if dynamo_format || !(has_lora_name || bidir) {
        return None;
    }
    kv_event_namespace_seed_of(extra_key, None)
}

type Span = (usize, usize, String);

/// `mm_routing_spans` of `mem_cache/events.py`: per block, the runs of
/// labeled multimodal tokens, or None when no block has one.
fn mm_routing_spans<A: WireAtom>(
    token_ids: &[A],
    block_size: usize,
    num_blocks: usize,
    lookups: &mut impl EventLookups,
) -> Option<Vec<Vec<Span>>> {
    if block_size == 0 || token_ids.is_empty() || !lookups.has_mm_labels() {
        return None;
    }
    let shift = lookups.mm_pad_shift();
    let tokens: Vec<i64> = token_ids
        .iter()
        .map(WireAtom::label_token)
        .collect::<Option<_>>()?;
    if tokens.iter().all(|token| *token < shift) {
        return None;
    }
    let mut per_block = Vec::with_capacity(num_blocks);
    let mut any_span = false;
    for block_index in 0..num_blocks {
        let start = (block_index * block_size).min(tokens.len());
        let end = ((block_index + 1) * block_size).min(tokens.len());
        let block = &tokens[start..end];
        let mut spans = Vec::new();
        if block.iter().any(|token| *token >= shift) {
            let mut run: Option<(usize, String)> = None;
            for (position, token) in block.iter().enumerate() {
                let label = if *token >= shift {
                    lookups.mm_label(*token)
                } else {
                    None
                };
                if label.as_deref() != run.as_ref().map(|(_, label)| label.as_str()) {
                    if let Some((run_start, run_label)) = run.take() {
                        spans.push((run_start, position - run_start, run_label));
                    }
                    run = label.map(|label| (position, label));
                }
            }
            if let Some((run_start, run_label)) = run {
                spans.push((run_start, block.len() - run_start, run_label));
            }
        }
        any_span |= !spans.is_empty();
        per_block.push(spans);
    }
    any_span.then_some(per_block)
}

fn write_hashes(out: &mut Vec<u8>, hashes: &[i64], seed: Option<&crate::node::HashDigest>) {
    write_array_len(out, hashes.len());
    for hash in hashes {
        write_int(out, namespaced_block_hash(seed, *hash));
    }
}

fn write_spans(out: &mut Vec<u8>, per_block: &[Vec<Span>]) {
    write_array_len(out, per_block.len());
    for spans in per_block {
        write_array_len(out, spans.len());
        for (start, length, label) in spans {
            write_array_len(out, 3);
            write_int(out, *start as i64);
            write_int(out, *length as i64);
            write_str(out, label);
        }
    }
}

// msgpack, in the smallest form for each value, as msgspec writes it.

fn write_nil(out: &mut Vec<u8>) {
    out.push(0xc0);
}

pub(crate) fn write_int(out: &mut Vec<u8>, value: i64) {
    if value >= 0 {
        let value = value as u64;
        if value < 0x80 {
            out.push(value as u8);
        } else if value <= u64::from(u8::MAX) {
            out.extend_from_slice(&[0xcc, value as u8]);
        } else if value <= u64::from(u16::MAX) {
            out.push(0xcd);
            out.extend_from_slice(&(value as u16).to_be_bytes());
        } else if value <= u64::from(u32::MAX) {
            out.push(0xce);
            out.extend_from_slice(&(value as u32).to_be_bytes());
        } else {
            out.push(0xcf);
            out.extend_from_slice(&value.to_be_bytes());
        }
    } else if value >= -32 {
        out.push(value as i8 as u8);
    } else if value >= i64::from(i8::MIN) {
        out.extend_from_slice(&[0xd0, value as i8 as u8]);
    } else if value >= i64::from(i16::MIN) {
        out.push(0xd1);
        out.extend_from_slice(&(value as i16).to_be_bytes());
    } else if value >= i64::from(i32::MIN) {
        out.push(0xd2);
        out.extend_from_slice(&(value as i32).to_be_bytes());
    } else {
        out.push(0xd3);
        out.extend_from_slice(&value.to_be_bytes());
    }
}

fn write_str(out: &mut Vec<u8>, value: &str) {
    let len = value.len();
    if len < 32 {
        out.push(0xa0 | len as u8);
    } else if len <= usize::from(u8::MAX) {
        out.extend_from_slice(&[0xd9, len as u8]);
    } else if len <= usize::from(u16::MAX) {
        out.push(0xda);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(0xdb);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
    out.extend_from_slice(value.as_bytes());
}

fn write_array_len(out: &mut Vec<u8>, len: usize) {
    write_container_len(out, len, 0x90, 0xdc, 0xdd);
}

fn write_map_len(out: &mut Vec<u8>, len: usize) {
    write_container_len(out, len, 0x80, 0xde, 0xdf);
}

fn write_container_len(out: &mut Vec<u8>, len: usize, fix: u8, len16: u8, len32: u8) {
    if len < 16 {
        out.push(fix | len as u8);
    } else if len <= usize::from(u16::MAX) {
        out.push(len16);
        out.extend_from_slice(&(len as u16).to_be_bytes());
    } else {
        out.push(len32);
        out.extend_from_slice(&(len as u32).to_be_bytes());
    }
}
