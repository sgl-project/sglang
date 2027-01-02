//! Per-id byte tables for byte-level BPE tokenizers.
//!
//! A Hugging Face tokenizer whose decoder is `ByteLevel` decodes ids by joining
//! each id's bytes and decoding the result as UTF-8 with replacement
//! (`String::from_utf8_lossy`). With every id's bytes in a table, a stream
//! decodes only each new chunk's ids, and [`Utf8Tail`] carries the bytes of an
//! incomplete trailing character to the next chunk. dynamo's `DecodeStream`
//! instead re-decodes every id since its last complete text on each token: a
//! stream whose text never completes (skipped special tokens decode to nothing,
//! stray bytes end in U+FFFD) costs O(output length) per token.
//!
//! [`build`] makes the tables once at startup and checks them against the
//! tokenizer's own decode: every id, ids past the vocabulary, and 512 random
//! sequences, with special tokens kept and skipped. A tokenizer it does not
//! cover, or any difference, yields no tables.

use std::collections::HashMap;

use dynamo_tokenizers::Tokenizer;
use serde::Deserialize;

/// Random id sequences checked at startup, on top of every single id.
const CHECK_SEQUENCES: usize = 512;

/// Ids past the tokenizer's token count that the dense tables may cover. A
/// sparser id space gets no tables, so they never allocate far beyond the
/// vocabulary.
const MAX_ID_GAP: usize = 65_536;

/// Length of the inverse GPT-2 byte-to-unicode table: 188 printable bytes map
/// to themselves and the remaining 68 bytes map to code points `256..324`.
const BYTE_LEVEL_TABLE_LEN: usize = 324;

/// Every id's bytes stored once in CSR form (`data[offsets[id]..offsets[id + 1]]`),
/// plus a 1-bit-per-id mask for tokens omitted when `skip_special_tokens` is set.
pub(super) struct ByteTables {
    data: Vec<u8>,
    /// Length `vocab_len + 1`, with `offsets[0] == 0`.
    offsets: Vec<u32>,
    /// Bit `id` is set iff `decode(&[id], true)` is empty while `decode(&[id], false)` is not.
    special_bits: Vec<u64>,
}

impl ByteTables {
    #[inline]
    fn is_special(&self, id: usize) -> bool {
        (self.special_bits[id >> 6] & (1u64 << (id & 63))) != 0
    }

    /// The bytes `id` decodes to; ids past the table have no bytes.
    #[inline]
    pub(super) fn bytes(&self, skip_special_tokens: bool, id: u32) -> &[u8] {
        let id = id as usize;
        let vocab_len = self.offsets.len().saturating_sub(1);
        if id >= vocab_len || (skip_special_tokens && self.is_special(id)) {
            return &[];
        }
        let start = self.offsets[id] as usize;
        let end = self.offsets[id + 1] as usize;
        &self.data[start..end]
    }
}

/// Byte tables for the tokenizer file `tokenizer_path` resolves to, checked
/// against `tokenizer`, which was loaded from it. `Ok` carries a summary for
/// the startup log, `Err` the reason there are no tables.
pub(super) fn build(
    tokenizer_path: &str,
    revision: Option<&str>,
    tokenizer: &Tokenizer,
) -> Result<(ByteTables, String), String> {
    let file = crate::resolve_tokenizer_file(tokenizer_path, revision)
        .ok_or_else(|| format!("no tokenizer file found for {tokenizer_path:?}"))?;
    if !file.ends_with(".json") {
        return Err(format!("{file} is not a Hugging Face tokenizer.json"));
    }
    let text = std::fs::read_to_string(&file).map_err(|e| format!("reading {file}: {e}"))?;
    let tokens = ByteLevelTokens::parse_str(&text).map_err(|e| match e {
        ParseError::Json(err) => format!("parsing {file}: {err}"),
        ParseError::Unsupported(reason) => reason,
    })?;
    drop(text);
    let vocab_size = tokenizer
        .vocab_size()
        .ok_or_else(|| "the tokenizer reports no vocab size".to_string())?;
    checked_tables(&tokens, vocab_size, |ids, skip_special_tokens| {
        tokenizer
            .decode(ids, skip_special_tokens)
            .map(String::from)
            .map_err(|e| e.to_string())
    })
}

#[derive(Debug)]
enum ParseError {
    Json(serde_json::Error),
    Unsupported(String),
}

/// Deserializes only the fields needed for byte tables, skipping `merges` and
/// other large sections without building a `serde_json::Value` DOM.
#[derive(Deserialize)]
struct TokenizerJson {
    #[serde(default)]
    decoder: Option<DecoderJson>,
    #[serde(default)]
    model: Option<ModelJson>,
    #[serde(default)]
    added_tokens: Option<Vec<AddedTokenJson>>,
}

#[derive(Deserialize)]
struct DecoderJson {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    decoders: Option<Vec<DecoderJson>>,
}

#[derive(Deserialize)]
struct ModelJson {
    #[serde(rename = "type", default)]
    kind: Option<String>,
    #[serde(default)]
    vocab: VocabById,
}

#[derive(Deserialize)]
struct AddedTokenJson {
    #[serde(default)]
    id: Option<u32>,
    #[serde(default)]
    content: Option<String>,
}

/// Parses a `model.vocab` JSON object directly into `id -> token`, while
/// ignoring non-object shapes (such as Unigram's `[token, score]` array).
#[derive(Default)]
struct VocabById(Option<HashMap<u32, String>>);

impl<'de> Deserialize<'de> for VocabById {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        struct V;
        impl<'de> serde::de::Visitor<'de> for V {
            type Value = VocabById;
            fn expecting(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
                f.write_str("a model vocab JSON value")
            }
            fn visit_map<A: serde::de::MapAccess<'de>>(
                self,
                mut map: A,
            ) -> Result<Self::Value, A::Error> {
                let mut by_id = HashMap::with_capacity(map.size_hint().unwrap_or(0));
                while let Some((token, id)) = map.next_entry::<String, u32>()? {
                    by_id.insert(id, token);
                }
                Ok(VocabById(Some(by_id)))
            }
            fn visit_seq<A: serde::de::SeqAccess<'de>>(
                self,
                mut seq: A,
            ) -> Result<Self::Value, A::Error> {
                while seq.next_element::<serde::de::IgnoredAny>()?.is_some() {}
                Ok(VocabById(None))
            }
            fn visit_unit<E>(self) -> Result<Self::Value, E> {
                Ok(VocabById(None))
            }
        }
        deserializer.deserialize_any(V)
    }
}

fn is_byte_level_decoder(mut decoder: &DecoderJson) -> bool {
    while decoder.kind.as_deref() == Some("Sequence") {
        match decoder.decoders.as_deref() {
            Some([step]) => decoder = step,
            _ => return false,
        }
    }
    decoder.kind.as_deref() == Some("ByteLevel")
}

/// A byte-level BPE `tokenizer.json`'s token strings by id, and the ids of its
/// added tokens.
struct ByteLevelTokens {
    by_id: HashMap<u32, String>,
    added: Vec<u32>,
}

impl ByteLevelTokens {
    fn parse_str(text: &str) -> Result<Self, ParseError> {
        let json: TokenizerJson = serde_json::from_str(text).map_err(ParseError::Json)?;
        if !json.decoder.as_ref().is_some_and(is_byte_level_decoder) {
            return Err(ParseError::Unsupported(
                "the tokenizer decoder is not ByteLevel".into(),
            ));
        }
        let mut by_id = match json.model {
            Some(ModelJson {
                kind: Some(kind),
                vocab: VocabById(Some(by_id)),
            }) if kind == "BPE" => by_id,
            _ => {
                return Err(ParseError::Unsupported(
                    "the tokenizer model is not BPE".into(),
                ));
            }
        };
        let mut added = Vec::new();
        // An added token wins over the model's token with its id, as in the
        // tokenizer's own id-to-token lookup.
        for token in json.added_tokens.into_iter().flatten() {
            if let (Some(id), Some(content)) = (token.id, token.content) {
                by_id.insert(id, content);
                added.push(id);
            }
        }
        Ok(Self { by_id, added })
    }
}

fn checked_tables(
    tokens: &ByteLevelTokens,
    vocab_size: usize,
    decode: impl Fn(&[u32], bool) -> Result<String, String>,
) -> Result<(ByteTables, String), String> {
    let count = tokens.by_id.len().max(vocab_size);
    let size = tokens
        .by_id
        .keys()
        .map(|&id| id as usize + 1)
        .max()
        .unwrap_or(0)
        .max(vocab_size);
    if size == 0 {
        return Err("the tokenizer has no ids".into());
    }
    if size > count.saturating_add(MAX_ID_GAP) {
        return Err(format!(
            "the token ids are sparse: they reach {} for {count} tokens",
            size - 1
        ));
    }
    let end = u32::try_from(size).map_err(|_| format!("{size} ids do not fit u32"))?;
    let char_bytes = byte_level_char_bytes();

    // Build the single CSR table + special bitset in one pass, verifying every
    // id against `decode` for both `skip_special_tokens` modes without keeping
    // per-id `Vec<Vec<u8>>` copies in memory.
    let estimated_bytes: usize = tokens.by_id.values().map(String::len).sum();
    let mut data = Vec::with_capacity(estimated_bytes);
    let mut offsets = Vec::with_capacity(size + 1);
    offsets.push(0);
    let mut special_bits = vec![0u64; size.div_ceil(64)];
    let mut unfiled = Vec::new();
    let mut partial = Vec::new();
    let mut scratch = Vec::new();

    for id in 0..end {
        // An id with no token string in the file (a special token that only
        // tokenizer_config.json declares) has only its decoded text to go by.
        // That text is its bytes unless it holds U+FFFD, which may stand for
        // bytes the lossy decode replaced: then the bytes are unknown.
        match tokens.by_id.get(&id) {
            Some(token) => {
                token_bytes_into(token, &char_bytes, &mut scratch);
                let text = decode(&[id], false)?;
                if String::from_utf8_lossy(&scratch) != text {
                    return Err(format!(
                        "id {id} decodes to {text:?} (skip_special_tokens=false)"
                    ));
                }
            }
            None => {
                let text = decode(&[id], false)?;
                if text.contains(char::REPLACEMENT_CHARACTER) {
                    return Err(format!(
                        "id {id}, not in the tokenizer file, decodes to {text:?}, so its bytes are unknown"
                    ));
                }
                if !text.is_empty() {
                    unfiled.push(id);
                }
                scratch.clear();
                scratch.extend_from_slice(text.as_bytes());
            }
        }

        let skip_text = decode(&[id], true)?;
        if skip_text.is_empty() {
            if !scratch.is_empty() {
                let idx = id as usize;
                special_bits[idx >> 6] |= 1u64 << (idx & 63);
            }
        } else if String::from_utf8_lossy(&scratch) != skip_text {
            return Err(format!(
                "id {id} decodes to {skip_text:?} (skip_special_tokens=true)"
            ));
        }

        if std::str::from_utf8(&scratch).is_err() {
            partial.push(id);
        }
        data.extend_from_slice(&scratch);
        let end_offset = u32::try_from(data.len())
            .map_err(|_| format!("byte tables exceed u32 offsets ({} bytes)", data.len()))?;
        offsets.push(end_offset);
    }

    data.shrink_to_fit();
    let tables = ByteTables {
        data,
        offsets,
        special_bits,
    };

    for id in [end, end.saturating_add(1), u32::MAX] {
        for skip in [false, true] {
            let text = decode(&[id], skip)?;
            if !text.is_empty() {
                return Err(format!("id {id}, past the vocabulary, decodes to {text:?}"));
            }
        }
    }

    // Sequences weighted to the ids most likely to interact: added tokens (from
    // the file or not), and ids whose bytes are not whole characters.
    let added: Vec<u32> = tokens
        .added
        .iter()
        .copied()
        .chain(unfiled)
        .filter(|&id| id < end)
        .collect();
    let pools: Vec<&[u32]> = [added.as_slice(), partial.as_slice()]
        .into_iter()
        .filter(|pool| !pool.is_empty())
        .collect();
    let mut rng = SplitMix64(0);
    let mut ids = Vec::with_capacity(24);
    let mut seq_bytes = Vec::new();
    for _ in 0..CHECK_SEQUENCES {
        let len = 2 + rng.below(23);
        ids.clear();
        for _ in 0..len {
            let id = if !pools.is_empty() && rng.below(2) == 0 {
                let pool = pools[rng.below(pools.len())];
                pool[rng.below(pool.len())]
            } else {
                rng.below_u32(end)
            };
            ids.push(id);
        }
        for skip in [false, true] {
            seq_bytes.clear();
            for &id in &ids {
                seq_bytes.extend_from_slice(tables.bytes(skip, id));
            }
            let text = decode(&ids, skip)?;
            if String::from_utf8_lossy(&seq_bytes) != text {
                return Err(format!(
                    "ids {ids:?} decode to {text:?} (skip_special_tokens={skip})"
                ));
            }
        }
    }

    Ok((
        tables,
        format!("checked {size} ids and {CHECK_SEQUENCES} sequences"),
    ))
}

/// The byte each character of a byte-level token stands for: the inverse of
/// GPT-2's byte-to-unicode map, which the `ByteLevel` decoder applies.
fn byte_level_char_bytes() -> [Option<u8>; BYTE_LEVEL_TABLE_LEN] {
    let mut table = [None; BYTE_LEVEL_TABLE_LEN];
    let mut next = 256usize;
    for b in 0..=u8::MAX {
        if matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF) {
            table[usize::from(b)] = Some(b);
        } else {
            table[next] = Some(b);
            next += 1;
        }
    }
    debug_assert_eq!(next, BYTE_LEVEL_TABLE_LEN);
    table
}

/// A token's bytes as the `ByteLevel` decoder maps them: each character to its
/// byte or, when a character is outside the map (as in an added token's
/// content), the token's own UTF-8.
fn token_bytes_into(
    token: &str,
    char_bytes: &[Option<u8>; BYTE_LEVEL_TABLE_LEN],
    out: &mut Vec<u8>,
) {
    out.clear();
    for c in token.chars() {
        match char_bytes.get(c as usize).copied().flatten() {
            Some(byte) => out.push(byte),
            None => {
                out.clear();
                out.extend_from_slice(token.as_bytes());
                return;
            }
        }
    }
}

/// Deterministic, so that a failing startup check reproduces.
pub(super) struct SplitMix64(pub(super) u64);

impl SplitMix64 {
    fn next(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }

    pub(super) fn below(&mut self, n: usize) -> usize {
        (self.next() % n as u64) as usize
    }

    fn below_u32(&mut self, n: u32) -> u32 {
        (self.next() % u64::from(n)) as u32
    }
}

#[inline]
fn is_incomplete_utf8(invalid: &[u8]) -> bool {
    matches!(std::str::from_utf8(invalid), Err(e) if e.error_len().is_none())
}

/// Incremental `String::from_utf8_lossy`: bytes pushed piece by piece decode to
/// the text of the whole, while only the bytes of an incomplete trailing
/// character (at most 3) wait inline for the next piece with zero heap allocs.
#[derive(Default)]
pub(super) struct Utf8Tail {
    buf: [u8; 3],
    len: u8,
}

impl Utf8Tail {
    /// Append the text of `bytes`, after any pending bytes, to `out`.
    pub(super) fn push(&mut self, mut bytes: &[u8], out: &mut String) {
        if bytes.is_empty() {
            return;
        }
        if self.len > 0 {
            let prefix_len = usize::from(self.len);
            let take = bytes.len().min(4);
            let mut scratch = [0u8; 7];
            scratch[..prefix_len].copy_from_slice(&self.buf[..prefix_len]);
            scratch[prefix_len..prefix_len + take].copy_from_slice(&bytes[..take]);
            self.len = 0;

            let mut next_offset = take;
            let mut chunks = scratch[..prefix_len + take].utf8_chunks().peekable();
            while let Some(chunk) = chunks.next() {
                out.push_str(chunk.valid());
                let invalid = chunk.invalid();
                if invalid.is_empty() {
                    continue;
                }
                if chunks.peek().is_none() && is_incomplete_utf8(invalid) {
                    if take < bytes.len() {
                        // `take == 4` and an incomplete UTF-8 prefix is at most
                        // 3 bytes, so `invalid` lies strictly inside `bytes[..take]`.
                        next_offset = take - invalid.len();
                    } else {
                        self.store_pending(invalid);
                        return;
                    }
                } else {
                    out.push(char::REPLACEMENT_CHARACTER);
                }
            }
            bytes = &bytes[next_offset..];
            if bytes.is_empty() {
                return;
            }
        }

        let mut chunks = bytes.utf8_chunks().peekable();
        while let Some(chunk) = chunks.next() {
            out.push_str(chunk.valid());
            let invalid = chunk.invalid();
            if invalid.is_empty() {
                continue;
            }
            if chunks.peek().is_none() && is_incomplete_utf8(invalid) {
                self.store_pending(invalid);
            } else {
                out.push(char::REPLACEMENT_CHARACTER);
            }
        }
    }

    #[inline]
    fn store_pending(&mut self, invalid: &[u8]) {
        debug_assert!(invalid.len() <= self.buf.len());
        self.buf[..invalid.len()].copy_from_slice(invalid);
        self.len = invalid.len() as u8;
    }

    /// Whether the bytes pushed so far end inside a character.
    #[inline]
    pub(super) fn is_inside_char(&self) -> bool {
        self.len > 0
    }

    /// End the stream: an incomplete trailing character becomes U+FFFD.
    #[inline]
    pub(super) fn finish(&mut self, out: &mut String) {
        if self.len > 0 {
            self.len = 0;
            out.push(char::REPLACEMENT_CHARACTER);
        }
    }
}

#[cfg(test)]
pub(super) mod test_support {
    use super::*;

    /// Single-byte tokens (ids 0-255), then multi-byte ones, then added tokens.
    pub(in crate::detokenize) const MULTI_BYTE_TOKENS: &[&[u8]] = &[
        "\u{00E9}".as_bytes(),
        // The end of one U+00E9 and the start of the next: every boundary of a
        // run of these falls inside a character.
        &[0xA9, 0xC3],
        // The two halves of U+1F600.
        &[0xF0, 0x9F],
        &[0x98, 0x80],
        " hi".as_bytes(),
        "\u{4E2D}".as_bytes(),
        "ST".as_bytes(),
        "OP".as_bytes(),
    ];
    /// (content, special) of the added tokens, after the multi-byte tokens.
    pub(in crate::detokenize) const ADDED_TOKENS: &[(&str, bool)] =
        &[("<eot>", true), ("<|reserved_0|>", true), ("<tool>", false)];

    /// Id of a single byte's token.
    pub(in crate::detokenize) fn byte_id(byte: u8) -> u32 {
        u32::from(byte)
    }

    /// Id of `MULTI_BYTE_TOKENS[i]`.
    pub(in crate::detokenize) fn multi_byte_id(i: usize) -> u32 {
        256 + i as u32
    }

    /// Id of `ADDED_TOKENS[i]`.
    pub(in crate::detokenize) fn added_id(i: usize) -> u32 {
        (256 + MULTI_BYTE_TOKENS.len() + i) as u32
    }

    pub(in crate::detokenize) fn vocab_size() -> u32 {
        added_id(ADDED_TOKENS.len())
    }

    /// Write a byte-level BPE `tokenizer.json` into a fresh directory named
    /// after `name` and load it; returns the file path and the tokenizer.
    pub(in crate::detokenize) fn byte_level_tokenizer(name: &str) -> (String, Tokenizer) {
        let mut to_char = ['\0'; 256];
        for (cp, byte) in byte_level_char_bytes().into_iter().enumerate() {
            if let Some(b) = byte {
                to_char[usize::from(b)] = char::from_u32(cp as u32).expect("valid scalar");
            }
        }
        let token = |bytes: &[u8]| {
            bytes
                .iter()
                .map(|&b| to_char[usize::from(b)])
                .collect::<String>()
        };
        let mut vocab = serde_json::Map::new();
        for byte in 0..=u8::MAX {
            vocab.insert(token(&[byte]), byte_id(byte).into());
        }
        for (i, bytes) in MULTI_BYTE_TOKENS.iter().enumerate() {
            vocab.insert(token(bytes), multi_byte_id(i).into());
        }
        let added: Vec<serde_json::Value> = ADDED_TOKENS
            .iter()
            .enumerate()
            .map(|(i, (content, special))| {
                serde_json::json!({
                    "id": added_id(i), "content": content, "single_word": false,
                    "lstrip": false, "rstrip": false, "normalized": false, "special": special,
                })
            })
            .collect();
        let byte_level = serde_json::json!({
            "type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true,
        });
        let file = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": added,
            "normalizer": null,
            "pre_tokenizer": byte_level,
            "post_processor": null,
            "decoder": byte_level,
            "model": {
                "type": "BPE", "dropout": null, "unk_token": null,
                "continuing_subword_prefix": null, "end_of_word_suffix": null,
                "fuse_unk": false, "byte_fallback": false, "ignore_merges": false,
                "vocab": vocab, "merges": [],
            },
        });
        let dir = std::env::temp_dir().join(format!("byte-tables-{name}-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("test dir");
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, file.to_string()).expect("test tokenizer.json");
        let path = path.to_string_lossy().into_owned();
        let tokenizer = Tokenizer::from_file(&path).expect("test tokenizer loads");
        (path, tokenizer)
    }
}

#[cfg(test)]
mod tests {
    use super::test_support::*;
    use super::*;

    #[test]
    fn the_startup_check_accepts_a_byte_level_bpe_tokenizer() {
        let (path, tokenizer) = byte_level_tokenizer("accept");
        let (tables, summary) = build(&path, None, &tokenizer).expect("tables");
        assert_eq!(
            summary,
            format!(
                "checked {} ids and {CHECK_SEQUENCES} sequences",
                vocab_size()
            )
        );
        let eot = added_id(0);
        assert_eq!(tables.bytes(false, eot), b"<eot>");
        assert_eq!(tables.bytes(true, eot), b"");
        let tool = added_id(2);
        assert_eq!(tables.bytes(true, tool), b"<tool>", "not special");
        assert_eq!(tables.bytes(false, multi_byte_id(1)), [0xA9, 0xC3]);
        assert_eq!(tables.bytes(false, vocab_size()), b"");
        assert_eq!(tables.bytes(false, u32::MAX), b"");
    }

    #[test]
    fn a_tokenizer_without_a_byte_level_decoder_gets_no_tables() {
        let fuse = serde_json::json!({
            "version": "1.0",
            "truncation": null,
            "padding": null,
            "added_tokens": [
                {"id": 3, "content": "<eot>", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
                {"id": 4, "content": "[UNK]", "single_word": false, "lstrip": false, "rstrip": false, "normalized": false, "special": true},
            ],
            "normalizer": null,
            "pre_tokenizer": {"type": "Whitespace"},
            "post_processor": null,
            "decoder": {"type": "Fuse"},
            "model": {"type": "WordLevel", "vocab": {"a": 0, "b": 1, "c": 2, "<eot>": 3, "[UNK]": 4}, "unk_token": "[UNK]"},
        });
        let dir = std::env::temp_dir().join(format!("byte-tables-fuse-{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("test dir");
        let path = dir.join("tokenizer.json");
        std::fs::write(&path, fuse.to_string()).expect("test tokenizer.json");
        let path = path.to_string_lossy().into_owned();
        let tokenizer = Tokenizer::from_file(&path).expect("tokenizer");
        let Err(reason) = build(&path, None, &tokenizer) else {
            panic!("a Fuse decoder must not get byte tables");
        };
        assert_eq!(reason, "the tokenizer decoder is not ByteLevel");
    }

    /// A single-element `Sequence([ByteLevel])` wrapper (as in LFM2) is
    /// accepted after full verification, while a multi-step sequence is not.
    #[test]
    fn sequence_wrapped_byte_level_decoder_follows_single_step_rule() {
        let (path, tokenizer) = edited_tokenizer(
            "seq-byte-level",
            |json| {
                let inner = json["decoder"].clone();
                json["decoder"] = serde_json::json!({
                    "type": "Sequence",
                    "decoders": [inner],
                });
            },
            None,
        );
        let (tables, _) = build(&path, None, &tokenizer).expect("single-step Sequence");
        assert_eq!(tables.bytes(false, added_id(0)), b"<eot>");
        assert_eq!(tables.bytes(true, added_id(0)), b"");

        let (multi_path, multi_tok) = edited_tokenizer(
            "seq-multi-step",
            |json| {
                let inner = json["decoder"].clone();
                json["decoder"] = serde_json::json!({
                    "type": "Sequence",
                    "decoders": [{"type": "Fuse"}, inner],
                });
            },
            None,
        );
        assert_eq!(
            build(&multi_path, None, &multi_tok).err().as_deref(),
            Some("the tokenizer decoder is not ByteLevel")
        );
    }

    /// A decode the tables disagree with, for one id (under either `keep` or
    /// `skip` where `skip` is non-empty and differs from `keep`), rejects them.
    #[test]
    fn a_difference_from_the_tokenizer_decode_rejects_the_tables() {
        let (path, tokenizer) = byte_level_tokenizer("reject");
        let text = std::fs::read_to_string(path).expect("file");
        let tokens = ByteLevelTokens::parse_str(&text).expect("tokens");
        let differ = byte_id(b'x');
        for target_skip in [false, true] {
            let result = checked_tables(&tokens, vocab_size() as usize, |ids, skip| {
                let text = String::from(tokenizer.decode(ids, skip).map_err(|e| e.to_string())?);
                Ok(if ids == [differ] && skip == target_skip {
                    format!("{text} ")
                } else {
                    text
                })
            });
            let Err(reason) = result else {
                panic!("a differing decode must reject the tables (skip={target_skip})");
            };
            assert_eq!(
                reason,
                format!("id 120 decodes to \"x \" (skip_special_tokens={target_skip})")
            );
        }
    }

    /// `byte_level_tokenizer(name)` with `edit` applied to its `tokenizer.json`,
    /// and `config` (when given) written as the `tokenizer_config.json` beside it.
    fn edited_tokenizer(
        name: &str,
        edit: impl FnOnce(&mut serde_json::Value),
        config: Option<serde_json::Value>,
    ) -> (String, Tokenizer) {
        let (path, _) = byte_level_tokenizer(name);
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("file")).expect("json");
        edit(&mut json);
        std::fs::write(&path, json.to_string()).expect("tokenizer.json");
        if let Some(config) = config {
            let dir = std::path::Path::new(&path).parent().expect("dir");
            std::fs::write(dir.join("tokenizer_config.json"), config.to_string())
                .expect("tokenizer_config.json");
        }
        let tokenizer = Tokenizer::from_file(&path).expect("tokenizer loads");
        (path, tokenizer)
    }

    /// A dense 8,192-id vocabulary plus a special token that only
    /// `tokenizer_config.json` declares, at id 8192.
    fn config_only_token(name: &str, content: &str) -> (String, Tokenizer) {
        let filler = |json: &mut serde_json::Value| {
            let added = json["added_tokens"].as_array().expect("added").clone();
            let vocab = json["model"]["vocab"].as_object_mut().expect("vocab");
            for token in added {
                vocab.insert(
                    token["content"].as_str().expect("content").into(),
                    token["id"].clone(),
                );
            }
            for id in vocab_size()..8192 {
                vocab.insert(format!("filler_{id:04}"), id.into());
            }
        };
        let config = serde_json::json!({
            "added_tokens_decoder": {
                "8192": {"content": content, "special": true, "normalized": false},
            },
        });
        let (path, tokenizer) = edited_tokenizer(name, filler, Some(config));
        assert_eq!(tokenizer.token_to_id(content).expect("lookup"), Some(8192));
        (path, tokenizer)
    }

    /// The bytes of a token that only `tokenizer_config.json` declares are
    /// unknown when its lone decode holds U+FFFD: bytes 0x58 0xC3 followed by 0xA9
    /// decode to "X" + U+00E9, but the lone decode only exposes 0x58 0xEF 0xBF 0xBD.
    #[test]
    fn a_config_only_token_with_a_lossy_decode_gets_no_tables() {
        let (path, tokenizer) = config_only_token("config-only-lossy", "X\u{fffd}");
        let Err(reason) = build(&path, None, &tokenizer) else {
            panic!("unknown bytes must not get tables");
        };
        assert_eq!(
            reason,
            "id 8192, not in the tokenizer file, decodes to \"X\u{fffd}\", so its bytes are unknown"
        );
    }

    /// A config-only token whose lone decode is whole text is that text, and the
    /// startup sequences include it.
    #[test]
    fn a_config_only_token_with_whole_text_keeps_the_tables() {
        let (path, tokenizer) = config_only_token("config-only-whole", "<cfg>");
        let (tables, summary) = build(&path, None, &tokenizer).expect("tables");
        assert_eq!(
            summary,
            format!("checked 8193 ids and {CHECK_SEQUENCES} sequences")
        );
        assert_eq!(tables.bytes(false, 8192), b"<cfg>");
        assert_eq!(tables.bytes(true, 8192), b"");
    }

    #[test]
    fn an_empty_vocabulary_gets_no_tables() {
        let (path, tokenizer) = edited_tokenizer(
            "empty",
            |json| {
                json["model"]["vocab"] = serde_json::json!({});
                json["added_tokens"] = serde_json::json!([]);
            },
            None,
        );
        assert_eq!(
            build(&path, None, &tokenizer).err().as_deref(),
            Some("the tokenizer has no ids")
        );
    }

    /// A sparse id space is refused before any table is allocated: one token past
    /// `MAX_ID_GAP` would otherwise allocate far beyond the vocabulary size.
    #[test]
    fn a_sparse_vocabulary_gets_no_tables() {
        let (path, tokenizer) = edited_tokenizer(
            "sparse",
            |json| {
                json["model"]["vocab"] = serde_json::json!({ "a": 100_000u32 });
                json["added_tokens"] = serde_json::json!([]);
            },
            None,
        );
        assert_eq!(
            build(&path, None, &tokenizer).err().as_deref(),
            Some("the token ids are sparse: they reach 100000 for 1 tokens")
        );
    }

    /// Pushing a byte stream in pieces gives the text of decoding it whole, for
    /// every split (including scratch-window rewind on >4-byte follow-up chunks,
    /// invalid/truncated sequences, and empty pushes).
    #[test]
    fn utf8_tail_matches_a_whole_lossy_decode() {
        let streams: &[&[u8]] = &[
            "a\u{00E9}\u{4E2D}\u{1F600}".as_bytes(),
            "\u{1F600}\u{1F600}".as_bytes(),
            &[0xC3, 0x41, 0xF0, 0x9F, 0x98, 0x80],
            &[0xC3, 0x41, 0x42, 0xE4, 0xB8, 0xAD],
            &[0xF0, 0x9F, 0x98, 0x41, 0x42, 0x43, 0xC3, 0xA9],
            &[0xE4, 0xB8, 0x41, 0xE4, 0xB8, 0xAD, 0x42],
            &[0xC0, 0x41, 0x80, 0xFF, 0xC3],
            &[0xA9, 0xC3, 0xA9, 0xC3, 0xA9],
            &[0xF0, 0x9F, 0x98, 0x41, 0xE4, 0xB8],
            &[0xED, 0xA0, 0x80, 0xF4, 0x90, 0x80, 0x80],
        ];
        for stream in streams {
            let expected = String::from_utf8_lossy(stream);
            for split in 0..=stream.len() {
                for second in split..=stream.len() {
                    let mut tail = Utf8Tail::default();
                    let mut out = String::new();
                    tail.push(&stream[..split], &mut out);
                    tail.push(&[], &mut out);
                    tail.push(&stream[split..second], &mut out);
                    tail.push(&stream[second..], &mut out);
                    tail.finish(&mut out);
                    assert_eq!(out, expected, "{stream:x?} at {split}, {second}");
                }
            }
            // Byte-by-byte streaming exercises every 1/2/3-byte pending state.
            let mut tail = Utf8Tail::default();
            let mut out = String::new();
            for byte in *stream {
                tail.push(std::slice::from_ref(byte), &mut out);
            }
            tail.finish(&mut out);
            assert_eq!(out, expected, "{stream:x?} byte-by-byte");
        }
    }
}
