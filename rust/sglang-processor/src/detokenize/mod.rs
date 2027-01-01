//! Wire-agnostic incremental detokenization over Dynamo tokenizers.
//!
//! Streaming detokenization uses either Dynamo's `DecodeStream` or verified
//! per-id byte tables for byte-level BPE tokenizers (selected at startup by
//! [`DetokenizerBackend::for_tokenizer`]). [`trim_stop_str`] mirrors
//! `detokenizer_manager.py`'s matched stop-string trimming on the final
//! decoded chunk.

mod byte_tables;

use std::sync::Arc;

use dynamo_tokenizers::{DecodeStream, Tokenizer};

use crate::ProcessorError;
use byte_tables::{ByteTables, Utf8Tail};

/// Per-request incremental decoder. `step` feeds the new token ids for one chunk
/// and returns the newly decoded text delta (empty if the ids only produced a
/// partial/incomplete multi-byte sequence that needs more tokens). `finish` marks
/// the request's last chunk, which also flushes any text held back.
pub trait StreamDecoder: Send {
    fn step(&mut self, token_ids: &[i64], finish: bool) -> Result<String, ProcessorError>;
}

/// Incremental decoder wrapping a `dynamo-tokenizers` `DecodeStream`.
struct DynamoDecoder {
    stream: DecodeStream,
}

impl StreamDecoder for DynamoDecoder {
    fn step(&mut self, token_ids: &[i64], finish: bool) -> Result<String, ProcessorError> {
        let mut out = String::new();
        for &id in token_ids {
            if let Some(chunk) = self
                .stream
                .step(id as u32)
                .map_err(|e| ProcessorError::Detokenize(e.to_string()))?
            {
                out.push_str(&chunk);
            }
        }
        if finish
            && let Some(chunk) = self
                .stream
                .finish()
                .map_err(|e| ProcessorError::Detokenize(e.to_string()))?
        {
            out.push_str(&chunk);
        }
        Ok(out)
    }
}

/// Decoder over `ByteTables`: each chunk decodes its own ids' bytes only, so
/// it costs O(its ids) however long the output has run without complete text.
/// The text equals the tokenizer's decode of all ids. A chunk's complete
/// characters go out with it; only the bytes of a character it cuts (at most 3)
/// wait for the next chunk, unless `hold_cut_chars` holds the chunk's text.
struct ByteDecoder {
    tables: Arc<ByteTables>,
    skip_special_tokens: bool,
    /// Whether the request has stop strings: then a chunk that ends inside a
    /// character sends nothing (see [`StreamDecoder::step`]).
    hold_cut_chars: bool,
    utf8: Utf8Tail,
    /// Decoded text not sent yet: held while the latest chunk ends inside a
    /// character, with `hold_cut_chars`.
    unsent: String,
    /// One chunk's bytes, reused across chunks.
    bytes: Vec<u8>,
}

impl ByteDecoder {
    fn new(tables: Arc<ByteTables>, skip_special_tokens: bool, hold_cut_chars: bool) -> Self {
        Self {
            tables,
            skip_special_tokens,
            hold_cut_chars,
            utf8: Utf8Tail::default(),
            unsent: String::new(),
            bytes: Vec::new(),
        }
    }
}

impl StreamDecoder for ByteDecoder {
    fn step(&mut self, token_ids: &[i64], finish: bool) -> Result<String, ProcessorError> {
        self.bytes.clear();
        for &id in token_ids {
            self.bytes
                .extend_from_slice(self.tables.bytes(self.skip_special_tokens, id));
        }
        self.utf8.push(&self.bytes, &mut self.unsent);
        if finish {
            self.utf8.finish(&mut self.unsent);
        } else if self.hold_cut_chars && self.utf8.is_inside_char() {
            // With stop strings, send nothing while the chunk ends inside a
            // character: the scheduler's stop-string check saw U+FFFD there, so
            // the chunk may begin a stop string (stop "ST" + U+00E9 + "OP",
            // chunk "ST" + 0xC3), and only the final chunk's text is trimmed.
            // The text goes out with the next chunk that ends on a whole
            // character, or is trimmed with the stop string at the finish.
            return Ok(String::new());
        }
        Ok(std::mem::take(&mut self.unsent))
    }
}

#[derive(Clone)]
enum Backend {
    Dynamo(Tokenizer),
    /// `Dynamo`, except that streams decode with `ByteDecoder`.
    ByteLevel(Tokenizer, Arc<ByteTables>),
    /// No decoding at all: callers pass raw output token ids through untouched
    /// (used for `skip_tokenizer_init` or when no tokenizer is configured).
    Skip,
}

/// Shared detokenizer backend. Cloned per worker/shard; mints a fresh
/// per-request [`StreamDecoder`].
#[derive(Clone)]
pub struct DetokenizerBackend(Backend);

impl DetokenizerBackend {
    /// The backend for `tokenizer`, loaded from `tokenizer_path`: uses verified
    /// byte tables when `byte_tables_on` and the startup check passes, else
    /// Dynamo's `DecodeStream`. Logs which; a failed or panicking check falls
    /// back to `DecodeStream`.
    pub fn for_tokenizer(
        tokenizer: Tokenizer,
        tokenizer_path: &str,
        revision: Option<&str>,
        byte_tables_on: bool,
    ) -> Self {
        if !byte_tables_on {
            tracing::info!(
                "Detokenizer: rows re-decode windows ({} is off)",
                byte_tables::ENV
            );
            return Self(Backend::Dynamo(tokenizer));
        }
        let start = std::time::Instant::now();
        let checked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            byte_tables::build(tokenizer_path, revision, &tokenizer)
        }))
        .unwrap_or_else(|_| Err("the byte-table startup check panicked".into()));
        match checked {
            Ok((tables, summary)) => {
                tracing::info!(
                    elapsed_ms = start.elapsed().as_millis(),
                    "Detokenizer: rows decode their own ids ({summary})"
                );
                Self(Backend::ByteLevel(tokenizer, Arc::new(tables)))
            }
            Err(reason) => {
                tracing::info!("Detokenizer: rows re-decode windows ({reason})");
                Self(Backend::Dynamo(tokenizer))
            }
        }
    }

    /// No-op backend: callers pass raw output token ids through untouched (used
    /// for `skip_tokenizer_init` or when no tokenizer is configured).
    pub fn skip() -> Self {
        Self(Backend::Skip)
    }

    fn tokenizer(&self) -> Option<&Tokenizer> {
        match &self.0 {
            Backend::Dynamo(tokenizer) | Backend::ByteLevel(tokenizer, _) => Some(tokenizer),
            Backend::Skip => None,
        }
    }

    /// Mint a per-request decoder, or `None` in skip mode. `has_stop_strs`:
    /// the request has stop strings or regexes (when true, byte-table decoding
    /// holds chunks that end mid-character until a whole character completes so
    /// a split stop string can still be trimmed on the final chunk).
    pub fn new_decoder(
        &self,
        skip_special_tokens: bool,
        has_stop_strs: bool,
    ) -> Option<Box<dyn StreamDecoder>> {
        match &self.0 {
            Backend::Dynamo(t) => Some(Box::new(DynamoDecoder {
                stream: t.decode_stream(&[], skip_special_tokens),
            })),
            Backend::ByteLevel(_, tables) => Some(Box::new(ByteDecoder::new(
                tables.clone(),
                skip_special_tokens,
                has_stop_strs,
            ))),
            Backend::Skip => None,
        }
    }

    /// Decode one complete sequence without creating request-scoped streaming
    /// state.
    pub fn decode_once(
        &self,
        token_ids: &[u32],
        skip_special_tokens: bool,
    ) -> Result<String, ProcessorError> {
        match self.tokenizer() {
            Some(tokenizer) => tokenizer
                .decode(token_ids, skip_special_tokens)
                .map(String::from)
                .map_err(|error| ProcessorError::Detokenize(error.to_string())),
            None => Err(ProcessorError::InvalidRequest(
                "detokenization is unavailable when skip_tokenizer_init=True".into(),
            )),
        }
    }

    /// Decode each logprob token id to its own text (one id at a time, matching
    /// Python's `batch_decode([[id] for id in ids])` with
    /// `skip_special_tokens=False`). Skip mode yields an empty vector.
    pub fn decode_logprob_texts(&self, idxs: impl IntoIterator<Item = i32>) -> Vec<String> {
        match self.tokenizer() {
            Some(t) => idxs
                .into_iter()
                .map(|id| {
                    t.decode(&[id as u32], false)
                        .map(String::from)
                        .unwrap_or_default()
                })
                .collect(),
            None => Vec::new(),
        }
    }
}

/// Byte offset `suffix_chars` Unicode scalar values before the end of `text`,
/// matching Python's `len(decoded) - m.end()` character count.
fn byte_offset_chars_from_end(text: &str, suffix_chars: usize) -> Option<usize> {
    if suffix_chars == 0 {
        return Some(text.len());
    }
    text.char_indices()
        .rev()
        .nth(suffix_chars - 1)
        .map(|(idx, _)| idx)
}

/// Remove the matched stop string from the decoded final chunk (Python
/// `trim_matched_stop`, string branch); `no_stop_trim` keeps it. When the
/// scheduler provides `suffix_chars`, anchor from the tail so a quoted stop
/// inside reasoning is preserved; otherwise fall back to the first occurrence.
pub fn trim_stop_str(
    text: &mut String,
    stop: &str,
    no_stop_trim: bool,
    suffix_chars: Option<usize>,
) {
    if let Some(suffix_chars) = suffix_chars {
        if let Some(end) = byte_offset_chars_from_end(text, suffix_chars)
            && let Some(pos) = end.checked_sub(stop.len())
            && text.is_char_boundary(pos)
            && &text[pos..end] == stop
        {
            text.truncate(if no_stop_trim { end } else { pos });
            return;
        }
        if stop.is_empty() {
            return;
        }
        if let Some(pos) = text.rfind(stop) {
            text.truncate(if no_stop_trim { pos + stop.len() } else { pos });
        }
        return;
    }
    if stop.is_empty() {
        return;
    }
    if let Some(pos) = text.find(stop) {
        text.truncate(if no_stop_trim { pos + stop.len() } else { pos });
    }
}

#[cfg(test)]
mod tests {
    use super::byte_tables::SplitMix64;
    use super::byte_tables::test_support::{
        added_id, byte_id, byte_level_tokenizer, multi_byte_id, vocab_size,
    };
    use super::*;

    struct ByteTablesFixture {
        tokenizer: Tokenizer,
        tables: Arc<ByteTables>,
    }

    fn byte_level_backend(name: &str) -> (DetokenizerBackend, ByteTablesFixture) {
        let (path, tokenizer) = byte_level_tokenizer(name);
        let (tables, _) = byte_tables::build(&path, None, &tokenizer).expect("byte tables");
        let tables = Arc::new(tables);
        (
            DetokenizerBackend(Backend::ByteLevel(tokenizer.clone(), tables.clone())),
            ByteTablesFixture { tokenizer, tables },
        )
    }

    /// `trim_stop_str` reproduces the base's stop-string semantics: `stop: "3"` on
    /// output " 1, 2, 3" yields " 1, 2, " by default and " 1, 2, 3" with
    /// `no_stop_trim`.
    #[test]
    fn trim_stop_str_matches_base() {
        let mut t = " 1, 2, 3".to_string();
        trim_stop_str(&mut t, "3", false, None);
        assert_eq!(t, " 1, 2, ");

        let mut t = " 1, 2, 3".to_string();
        trim_stop_str(&mut t, "3", true, None);
        assert_eq!(t, " 1, 2, 3");

        // Empty / absent stop is a no-op.
        let mut t = "abc".to_string();
        trim_stop_str(&mut t, "", false, None);
        assert_eq!(t, "abc");

        // Unanchored: truncates at the first occurrence.
        let mut t = "a STOP b STOP".to_string();
        trim_stop_str(&mut t, "STOP", false, None);
        assert_eq!(t, "a ");

        let mut t = "a STOP b STOP".to_string();
        trim_stop_str(&mut t, "STOP", true, None);
        assert_eq!(t, "a STOP");

        // Anchored from tail: preserves a quoted stop in reasoning and trims the
        // answer occurrence, even when a single chunk spans `</think>`.
        let mut t = "quote STOP</think>abcSTOP".to_string();
        trim_stop_str(&mut t, "STOP", false, Some(0));
        assert_eq!(t, "quote STOP</think>abc");

        let mut t = "quote STOP</think>abcSTOP".to_string();
        trim_stop_str(&mut t, "STOP", true, Some(0));
        assert_eq!(t, "quote STOP</think>abcSTOP");

        // Anchored with multi-byte trailing chars inside the final token.
        let mut t = "quote STOP</think>abcSTOP\u{00E9}x".to_string();
        trim_stop_str(&mut t, "STOP", false, Some(2));
        assert_eq!(t, "quote STOP</think>abc");

        // Zero-width regex match (e.g. `a?` before `b` -> stop="", suffix_chars=1).
        let mut t = "b".to_string();
        trim_stop_str(&mut t, "", false, Some(1));
        assert_eq!(t, "");

        let mut t = "b".to_string();
        trim_stop_str(&mut t, "", true, Some(1));
        assert_eq!(t, "");

        let mut t = "\u{00E9}\u{4E2D}".to_string();
        trim_stop_str(&mut t, "", false, Some(1));
        assert_eq!(t, "\u{00E9}");

        // Zero-width match at end of text (suffix_chars=0) keeps full text.
        let mut t = "abc".to_string();
        trim_stop_str(&mut t, "", false, Some(0));
        assert_eq!(t, "abc");

        // Underflow on empty stop stays a no-op.
        let mut t = "b".to_string();
        trim_stop_str(&mut t, "", false, Some(5));
        assert_eq!(t, "b");
    }

    #[test]
    fn decode_once_rejects_skip_mode() {
        let error = DetokenizerBackend::skip()
            .decode_once(&[1], true /* skip_special_tokens */)
            .unwrap_err();
        assert!(matches!(error, ProcessorError::InvalidRequest(_)));
        assert!(error.to_string().contains("skip_tokenizer_init=True"));
    }

    /// Byte-level streams decode to the tokenizer's decode of all their ids,
    /// with special tokens kept or skipped and chunks of one id, one then 16,
    /// or 1 to 40: the ids are weighted to lone, lead and continuation bytes,
    /// tokens that split characters, and added tokens.
    #[test]
    fn byte_level_streams_equal_a_one_shot_decode() {
        let (_, fixture) = byte_level_backend("streams");
        let hard: Vec<i64> = [
            byte_id(0xC0),
            byte_id(0xFF),
            byte_id(0xC3),
            byte_id(0xA9),
            byte_id(0xE4),
            multi_byte_id(1),
            multi_byte_id(2),
            multi_byte_id(3),
            added_id(0),
            added_id(1),
            added_id(2),
        ]
        .map(i64::from)
        .to_vec();
        let mut rng = SplitMix64(7);
        for stream in 0..200 {
            let len = 1 + rng.below(300);
            let ids: Vec<i64> = (0..len)
                .map(|_| {
                    if rng.below(2) == 0 {
                        hard[rng.below(hard.len())]
                    } else {
                        rng.below(vocab_size() as usize) as i64
                    }
                })
                .collect();
            let all: Vec<u32> = ids.iter().map(|&id| id as u32).collect();
            for skip_special_tokens in [false, true] {
                let expected =
                    String::from(fixture.tokenizer.decode(&all, skip_special_tokens).unwrap());
                for (chunking, hold) in (0..3).flat_map(|c| [(c, false), (c, true)]) {
                    let mut decoder =
                        ByteDecoder::new(fixture.tables.clone(), skip_special_tokens, hold);
                    let mut text = String::new();
                    let mut rest = ids.as_slice();
                    let mut first = true;
                    while !rest.is_empty() {
                        let n = match chunking {
                            0 => 1,
                            1 if first => 1,
                            1 => 16,
                            _ => 1 + rng.below(40),
                        };
                        first = false;
                        let (chunk, tail) = rest.split_at(n.min(rest.len()));
                        rest = tail;
                        text += &decoder.step(chunk, rest.is_empty()).unwrap();
                    }
                    assert_eq!(
                        text, expected,
                        "stream {stream}, chunking {chunking}, hold {hold}, skip {skip_special_tokens}"
                    );
                }
            }
        }
    }

    /// With stop strings, a chunk that ends inside a character sends nothing
    /// until a chunk ends on a whole character, so a stop string it begins is
    /// still trimmed at the finish. Without them, the chunk's complete text goes
    /// out with it and only the cut character waits. An empty final chunk
    /// flushes an incomplete character as U+FFFD.
    #[test]
    fn byte_level_chunks_ending_inside_a_character_wait_only_with_stop_strings() {
        let (backend, _) = byte_level_backend("stop");
        let st = i64::from(multi_byte_id(6));
        let op = i64::from(multi_byte_id(7));
        let chunks = [
            vec![i64::from(byte_id(b'a'))],
            vec![st, i64::from(byte_id(0xC3))],
            vec![i64::from(byte_id(0xA9)), op],
        ];
        for (has_stop_strs, stop, expected) in [
            (true, Some("ST\u{00E9}OP"), ["a", "", ""]),
            (true, None, ["a", "", "ST\u{00E9}OP"]),
            (false, None, ["a", "ST", "\u{00E9}OP"]),
        ] {
            let mut decoder = backend.new_decoder(false, has_stop_strs).unwrap();
            let deltas: Vec<String> = chunks
                .iter()
                .enumerate()
                .map(|(i, ids)| {
                    let is_last = i == chunks.len() - 1;
                    let mut delta = decoder.step(ids, is_last).unwrap();
                    if is_last && let Some(stop) = stop {
                        trim_stop_str(&mut delta, stop, false, None);
                    }
                    delta
                })
                .collect();
            assert_eq!(
                deltas, expected,
                "stop {stop:?}, stop strings {has_stop_strs}"
            );
        }

        let mut decoder = backend.new_decoder(false, false).unwrap();
        assert_eq!(
            decoder.step(&[i64::from(byte_id(0xE4))], false).unwrap(),
            ""
        );
        assert_eq!(decoder.step(&[], true).unwrap(), "\u{FFFD}");
    }

    /// Text that never completes goes out with each chunk: a lone invalid byte
    /// is U+FFFD at once, and a skipped special token is nothing at all.
    #[test]
    fn byte_level_text_that_never_completes_streams_per_chunk() {
        let (backend, _) = byte_level_backend("never-complete");
        let lone = i64::from(byte_id(0xC0));
        let mut decoder = backend.new_decoder(true, true).unwrap();
        for _ in 0..1000 {
            assert_eq!(
                decoder.step(&[lone; 16], false).unwrap(),
                "\u{FFFD}".repeat(16)
            );
        }
        let eot = i64::from(added_id(0));
        for _ in 0..1000 {
            assert_eq!(decoder.step(&[eot; 16], false).unwrap(), "");
        }
        assert_eq!(decoder.step(&[], true).unwrap(), "");
    }

    /// Without stop strings, a chunk's complete text goes out with it, as
    /// `DecodeStream` sends a complete token's text: chunk [b'A', 0xC3] sends "A".
    #[test]
    fn byte_level_sends_complete_text_before_a_cut_character_without_stop_strings() {
        let (backend, fixture) = byte_level_backend("no-stop-prefix");
        let ids = [i64::from(byte_id(b'A')), i64::from(byte_id(0xC3))];
        let mut dynamo = DynamoDecoder {
            stream: fixture.tokenizer.decode_stream(&[], false),
        };
        assert_eq!(dynamo.step(&ids, false).unwrap(), "A");
        let mut decoder = backend.new_decoder(false, false).unwrap();
        assert_eq!(decoder.step(&ids, false).unwrap(), "A");
        assert_eq!(
            decoder.step(&[i64::from(byte_id(0xA9))], false).unwrap(),
            "\u{00E9}"
        );
    }

    /// The switch and the startup check pick the backend; a tokenizer the
    /// check refuses (here an empty vocabulary) gets `Dynamo`, not a panic.
    #[test]
    fn the_backend_follows_the_switch_and_the_startup_check() {
        let (path, tokenizer) = byte_level_tokenizer("select");
        assert!(matches!(
            DetokenizerBackend::for_tokenizer(tokenizer.clone(), &path, None, true).0,
            Backend::ByteLevel(..)
        ));
        assert!(matches!(
            DetokenizerBackend::for_tokenizer(tokenizer, &path, None, false).0,
            Backend::Dynamo(_)
        ));
        let mut json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).unwrap()).unwrap();
        json["model"]["vocab"] = serde_json::json!({});
        json["added_tokens"] = serde_json::json!([]);
        std::fs::write(&path, json.to_string()).unwrap();
        let empty = Tokenizer::from_file(&path).unwrap();
        assert!(matches!(
            DetokenizerBackend::for_tokenizer(empty, &path, None, true).0,
            Backend::Dynamo(_)
        ));
    }
}
