//! Tokenizer pool — CPU-bound, runs on pinned OS threads (off the async
//! executor). Each worker pulls a `Request` from the shared `flume` receiver,
//! fills `input_ids`, and moves the request back to the TokenizerManager inbox.
//!
//! The text→ids step is `sglang_processor`'s [`TextTokenizer`], implemented by
//! [`DynamoTokenizer`] (dynamo-tokenizers: HuggingFace / tiktoken / fastokens).
//! A non-skip server requires a real tokenizer (enforced at startup); under
//! `skip_tokenizer_init` the pool isn't spawned at all.
//!
//! Mirrors the Python `_tokenize_one_request` text path: when the request
//! already carries `input_ids` it skips tokenization (handled upstream in the
//! TokenizerManager `classify`); otherwise the prompt text is encoded here.

use std::panic::{AssertUnwindSafe, catch_unwind};
use std::sync::Arc;

use sglang_processor::{DynamoTokenizer, ProcessorError, TextTokenizer};

use crate::message::request::{Request, RequestKind, TokenizeInput};
use crate::message::response::ResponseItem;
use crate::message::types::TokenIds;
use crate::runtime::Runnable;
use crate::tokenizer_manager::wiring::TmEvent;
use crate::utils::threads::ThreadPanics;
use crate::utils::{error::Error, fsm::Event};

/// Load the tokenizer shared (Arc-backed) by the encode pool and detok shards.
/// `None` under `skip_tokenizer_init`, else required (missing/failed load → `Err`).
/// `tokenizer_path` is a tokenizer file, a model dir, or an HF Hub repo id
/// (resolved from the local cache — no network).
pub fn load_tokenizer(
    tokenizer_path: Option<&str>,
    revision: Option<&str>,
    backend: &str,
    skip_tokenizer_init: bool,
) -> Result<Option<DynamoTokenizer>, String> {
    if skip_tokenizer_init {
        tracing::info!("skip_tokenizer_init: token ids in and out; no tokenizer/detokenizer");
        return Ok(None);
    }
    let path = tokenizer_path.ok_or_else(|| {
        "no tokenizer configured: set tokenizer_path or enable skip_tokenizer_init".to_string()
    })?;
    DynamoTokenizer::load_with_backend(path, revision, backend.parse()?).map(Some)
}

/// Widened once here, in the parallel pool: the scheduler's `array("q")` is
/// int64, and the ids move into their ring buffer untouched from here.
fn widen(encoded: Result<Vec<i32>, ProcessorError>) -> Result<TokenIds, Error> {
    match encoded {
        Ok(ids) => Ok(ids.into_iter().map(i64::from).collect()),
        Err(ProcessorError::Tokenize(message)) => Err(Error::Tokenize(message)),
        Err(error) => Err(Error::Tokenize(error.to_string())),
    }
}

/// The tokenizer pool's name, its threads' prefix and its panics' label.
pub(crate) const TOKENIZER_POOL: &str = "tokenizer";

/// One tokenizer worker: pulls a `Request` off the shared inbox, fills
/// `input_ids`, returns it to the TokenizerManager. Pinned; backend shared.
pub struct TokenizerWorker {
    rx: flume::Receiver<Request>,
    tm: flume::Sender<TmEvent>,
    tokenizer: Arc<dyn TextTokenizer>,
    panics: Arc<ThreadPanics>,
}

impl TokenizerWorker {
    pub(crate) fn new(
        rx: flume::Receiver<Request>,
        tm: flume::Sender<TmEvent>,
        tokenizer: Arc<dyn TextTokenizer>,
        panics: Arc<ThreadPanics>,
    ) -> Self {
        Self {
            rx,
            tm,
            tokenizer,
            panics,
        }
    }

    /// Run `encode`; a panic in it fails the request as an internal error
    /// and is counted in [`ThreadPanics`]. Health is not affected, and the
    /// worker goes on, so the requests queued behind it are still answered.
    fn guarded(&self, encode: impl FnOnce() -> Result<TokenIds, Error>) -> Result<TokenIds, Error> {
        // The worker serves on after a panic here, so state shared across
        // requests (the tokenizer's caches) must tolerate poisoning, and a
        // lazy init a request can reach must be infallible.
        catch_unwind(AssertUnwindSafe(encode)).unwrap_or_else(|payload| {
            self.panics.record_request_panic(TOKENIZER_POOL, &*payload);
            Err(Error::Internal("tokenization panicked".into()))
        })
    }
}

impl Runnable for TokenizerWorker {
    fn run(self) {
        while let Ok(mut req) = self.rx.recv() {
            // A tokenize request is answered here, through its own sink: it is
            // not registered with a detok shard and does not return to intake.
            if let RequestKind::Tokenize(input) = &req.kind {
                let encoded = self.guarded(|| match input {
                    TokenizeInput::Text {
                        text,
                        add_special_tokens,
                    } => widen(self.tokenizer.encode(text, *add_special_tokens)),
                    TokenizeInput::Chat(chat) => widen(chat.encode(&*self.tokenizer)),
                });
                let item = match encoded {
                    Ok(ids) => ResponseItem::TokenIds(ids),
                    Err(err) => ResponseItem::Error(err),
                };
                let _ = req.sink.try_send(item); // client may be gone
                continue;
            }
            // Every other request is a generate request. Encode,
            // then advance the FSM: `TokenizeDone` on success (-> PreSendValidating,
            // or -> Encoding for a multimodal prompt; the state's `then` says which).
            // A request is never dropped here: a kind this pool cannot serve
            // goes back as `Failed`, so intake rejects it and releases its
            // tracking entry instead of leaving the client hung.
            let event = if let RequestKind::Generate(g) = &mut req.kind {
                let encoded = self.guarded(|| {
                    // Size the scheduler's stop-match window in TOKENS, as Python's
                    // `normalize(tokenizer)` does.
                    let stop_tokens = g
                        .sampling_params
                        .stop_strs
                        .iter()
                        // A stop that won't encode falls back to its byte length rather
                        // than failing the request: still an over-estimate, never an
                        // under-estimate, so the scheduler cannot miss that stop.
                        .map(|s| {
                            self.tokenizer
                                .encode(s, false)
                                .map_or(s.len(), |ids| ids.len())
                        })
                        .max();
                    if let Some(n) = stop_tokens {
                        g.sampling_params.stop_str_max_len = n;
                    }
                    match g.chat_prompt.take() {
                        Some(chat) => {
                            let ids = widen(chat.encode(&*self.tokenizer))?;
                            if let Some(slot) = &g.chat_prompt_ids {
                                let _ = slot.set(ids.as_slice().into());
                            }
                            Ok(ids)
                        }
                        // As Python, an empty prompt is a 400, not a tokenize error's 500.
                        None => match g.text.as_deref().unwrap_or("") {
                            "" => Err(Error::Validation("prompt cannot be empty".into())),
                            text => {
                                let ids = self.tokenizer.encode(text, true);
                                // As Python's `_prompt_starts_with_added_bos`: a media prompt
                                // that already has its BOS gets no second one.
                                let bos = self.tokenizer.bos_token_id().filter(|_| g.mm.is_some());
                                match (bos, &ids) {
                                    (Some(bos), Ok(ids)) if ids.starts_with(&[bos, bos]) => {
                                        widen(self.tokenizer.encode(text, false))
                                    }
                                    _ => widen(ids),
                                }
                            }
                        },
                    }
                });
                match encoded {
                    Ok(ids) => {
                        g.input_ids = Some(ids);
                        Event::TokenizeDone
                    }
                    Err(err) => Event::Error(err),
                }
            } else {
                tracing::error!(rid = %req.rid, "tokenizer pool received a non-generate request");
                Event::Error(Error::Internal(
                    "non-generate request in the tokenizer pool".into(),
                ))
            };
            let _ = req.state.apply(event);
            if self.tm.send(TmEvent::Tokenized(req)).is_err() {
                tracing::error!("tm inbox closed; dropping request");
                break;
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::message::request::{GenerateRequest, MmData, RenderedChat, RequestKind};
    use crate::message::response::ResponseSink;
    use crate::message::sampling::SamplingParams;
    use crate::utils::fsm::{AfterTokenize, RequestState};
    use sglang_processor::dynamo_renderer::RenderedPrompt;
    use tokio::sync::mpsc;

    /// One token per whitespace-separated word, so a stop's token count differs
    /// from its byte count and the two units cannot be confused.
    struct WordTokenizer;
    impl TextTokenizer for WordTokenizer {
        fn encode(&self, text: &str, _: bool) -> Result<Vec<i32>, ProcessorError> {
            Ok(text.split_whitespace().map(|_| 1).collect())
        }
    }

    /// The scheduler's stop-match window must reach the wire as a TOKEN count, as
    /// Python's `normalize(tokenizer)` produces.
    ///
    /// `Normalizing` leaves a UTF-8 BYTE count there — a safe over-estimate, but it
    /// makes the scheduler decode a longer tail on EVERY decode step of EVERY
    /// request (14 tokens vs 6 for a typical stop set). This stage owns the
    /// tokenizer, so it is where the exact count is resolved.
    #[test]
    fn tokenizing_replaces_the_byte_window_with_a_token_count() {
        let (req_tx, req_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();

        // 8 bytes vs 3 "tokens" under WordTokenizer — units are distinguishable.
        let sp = SamplingParams {
            stop_strs: vec!["a bb ccc".to_string(), "dd".to_string()],
            stop_str_max_len: 8, // what `normalize_stops` left: max BYTE length
            ..Default::default()
        };
        let (sink_tx, _sink_rx) = mpsc::channel(4);
        req_tx
            .send(Request {
                rid: "1".into(),
                state: RequestState::Tokenizing {
                    then: AfterTokenize::PreSend,
                },
                sink: ResponseSink::Local(sink_tx),
                kind: RequestKind::Generate(Box::new(GenerateRequest {
                    rid: "1".into(),
                    text: Some("hello world".into()),
                    sampling_params: sp,
                    ..Default::default()
                })),
            })
            .expect("send");
        drop(req_tx); // closes the loop after one request

        TokenizerWorker::new(req_rx, tm_tx, Arc::new(WordTokenizer), Default::default()).run();

        let TmEvent::Tokenized(req) = tm_rx.try_recv().expect("returned") else {
            panic!("expected Tokenized");
        };
        let RequestKind::Generate(g) = &req.kind else {
            panic!("expected generate");
        };
        assert_eq!(
            g.sampling_params.stop_str_max_len, 3,
            "must be the max TOKEN count (3), not the byte count (8)"
        );
    }

    /// A kind the pool cannot serve is returned `Failed`, never dropped:
    /// intake still holds its sink registration and pool-tracking entry.
    #[test]
    fn non_generate_request_is_returned_failed_not_dropped() {
        let (req_tx, req_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let (sink_tx, _sink_rx) = mpsc::channel(4);
        req_tx
            .send(Request {
                rid: "2".into(),
                state: RequestState::Tokenizing {
                    then: AfterTokenize::PreSend,
                },
                sink: ResponseSink::Local(sink_tx),
                kind: RequestKind::Detokenize {
                    token_ids: vec![1, 2],
                    skip_special_tokens: true,
                },
            })
            .expect("send");
        drop(req_tx);

        TokenizerWorker::new(req_rx, tm_tx, Arc::new(WordTokenizer), Default::default()).run();

        let TmEvent::Tokenized(req) = tm_rx.try_recv().expect("returned, not dropped") else {
            panic!("expected Tokenized");
        };
        assert_eq!(req.rid.as_str(), "2");
        assert!(
            matches!(req.state, RequestState::Failed(Error::Internal(_))),
            "{:?}",
            req.state
        );
    }

    /// A tokenizer panic fails only its request, as an internal error (a
    /// generate request back to intake `Failed`, a tokenize request through
    /// its sink), and counts in the tokenizer's `request` series; health is
    /// not affected. The worker goes on: the requests after the panics, on
    /// the same worker, are tokenized as usual.
    #[test]
    fn tokenizer_panic_fails_the_request_and_the_worker_goes_on() {
        /// Panics on "boom"; one token per word otherwise.
        struct PanicsOnBoom;
        impl TextTokenizer for PanicsOnBoom {
            fn encode(
                &self,
                text: &str,
                add_special_tokens: bool,
            ) -> Result<Vec<i32>, ProcessorError> {
                if text == "boom" {
                    panic!("injected tokenizer panic");
                }
                WordTokenizer.encode(text, add_special_tokens)
            }
        }
        let counter = crate::api_server::core::ExtensionCounter::register(
            "sglang:frontend_thread_panics_total",
            "",
        );
        let series = |kind| [("thread_pool", TOKENIZER_POOL), ("kind", kind)];
        let before = counter.value(&series("request")).unwrap_or(0);
        let deaths_before = counter.value(&series("thread_death"));

        let (req_tx, req_rx) = flume::unbounded::<Request>();
        let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
        let tokenize = |text: &str| {
            let (sink_tx, sink_rx) = mpsc::channel(4);
            let request = Request {
                rid: format!("t-{text}").as_str().into(),
                state: RequestState::Queued,
                sink: ResponseSink::Local(sink_tx),
                kind: RequestKind::Tokenize(TokenizeInput::Text {
                    text: text.into(),
                    add_special_tokens: true,
                }),
            };
            (request, sink_rx)
        };
        let generate = |rid: &str, text: &str| Request {
            rid: rid.into(),
            state: RequestState::Tokenizing {
                then: AfterTokenize::PreSend,
            },
            sink: ResponseSink::Local(mpsc::channel(4).0),
            kind: RequestKind::Generate(Box::new(GenerateRequest {
                rid: rid.into(),
                text: Some(text.into()),
                ..Default::default()
            })),
        };
        let (bad_tokenize, mut bad_sink) = tokenize("boom");
        let (good_tokenize, mut good_sink) = tokenize("hi there");
        for request in [
            bad_tokenize,
            generate("g-bad", "boom"),
            generate("g-good", "hello big world"),
            good_tokenize,
        ] {
            req_tx.send(request).expect("send");
        }
        drop(req_tx);

        let panics = Arc::new(ThreadPanics::default());
        TokenizerWorker::new(req_rx, tm_tx, Arc::new(PanicsOnBoom), panics.clone()).run();

        assert!(
            matches!(
                bad_sink.try_recv(),
                Ok(ResponseItem::Error(Error::Internal(_)))
            ),
            "the panicking tokenize request is answered"
        );
        let TmEvent::Tokenized(bad) = tm_rx.try_recv().expect("returned, not dropped") else {
            panic!("expected Tokenized");
        };
        assert_eq!(bad.rid.as_str(), "g-bad");
        assert!(
            matches!(bad.state, RequestState::Failed(Error::Internal(_))),
            "{:?}",
            bad.state
        );
        let TmEvent::Tokenized(good) = tm_rx.try_recv().expect("returned") else {
            panic!("expected Tokenized");
        };
        assert_eq!(good.rid.as_str(), "g-good");
        assert!(
            !matches!(good.state, RequestState::Failed(_)),
            "{:?}",
            good.state
        );
        let RequestKind::Generate(g) = &good.kind else {
            panic!("expected generate");
        };
        assert_eq!(g.input_ids.as_deref(), Some(&[1, 1, 1][..]));
        match good_sink.try_recv() {
            Ok(ResponseItem::TokenIds(ids)) => assert_eq!(ids, vec![1, 1]),
            other => panic!("expected token ids, got {other:?}"),
        }
        assert!(!panics.thread_died(), "health is not affected");
        assert_eq!(counter.value(&series("request")), Some(before + 2));
        assert_eq!(counter.value(&series("thread_death")), deaths_before);
    }

    /// One id per text (its length), after a BOS (id 0) when specials are
    /// added — like an HF tokenizer whose post-processor prepends one — and
    /// another for a leading `<s>`.
    struct MarkedTokenizer;
    impl TextTokenizer for MarkedTokenizer {
        fn encode(&self, text: &str, add_special_tokens: bool) -> Result<Vec<i32>, ProcessorError> {
            let bos = add_special_tokens.then_some(0);
            let (written, text) = match text.strip_prefix("<s>") {
                Some(rest) => (Some(0), rest),
                None => (None, text),
            };
            let text = (!text.is_empty()).then_some(text.len() as i32);
            Ok(bos.into_iter().chain(written).chain(text).collect())
        }
        fn bos_token_id(&self) -> Option<i32> {
            Some(0)
        }
    }

    /// Plain text keeps the tokenizer's specials, except a second BOS on a media prompt; a
    /// rendered chat encodes without them (Python's `add_special_tokens=False`), and its
    /// continuation loses its BOS.
    #[test]
    fn rendered_prompts_encode_without_specials() {
        let run = |text: &str, mm: Option<Box<MmData>>, chat_prompt: Option<Box<RenderedChat>>| {
            let kept = crate::message::request::PromptTokenIdsSlot::default();
            let (req_tx, req_rx) = flume::unbounded::<Request>();
            let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
            req_tx
                .send(Request {
                    rid: "1".into(),
                    state: RequestState::Tokenizing {
                        then: AfterTokenize::PreSend,
                    },
                    sink: ResponseSink::Local(tokio::sync::mpsc::channel(4).0),
                    kind: RequestKind::Generate(Box::new(GenerateRequest {
                        rid: "1".into(),
                        text: Some(text.into()),
                        mm,
                        chat_prompt,
                        chat_prompt_ids: Some(kept.clone()),
                        ..Default::default()
                    })),
                })
                .expect("send");
            drop(req_tx);
            TokenizerWorker::new(req_rx, tm_tx, Arc::new(MarkedTokenizer), Default::default())
                .run();
            let TmEvent::Tokenized(req) = tm_rx.try_recv().expect("returned") else {
                panic!("expected Tokenized");
            };
            let RequestKind::Generate(g) = &req.kind else {
                panic!("expected generate");
            };
            (g.input_ids.clone().expect("tokenized"), kept.get().cloned())
        };
        assert_eq!(
            run("hi", None, None),
            (vec![0, 2], None),
            "plain text prompts keep specials"
        );
        assert_eq!(run("<s>hi", None, None).0, vec![0, 0, 2]);
        assert_eq!(run("<s>hi", Some(Default::default()), None).0, vec![0, 2]);
        assert_eq!(run("hi", Some(Default::default()), None).0, vec![0, 2]);
        let chat = RenderedChat::new(RenderedPrompt::text("hi".into()), "abc".into());
        assert_eq!(
            run("hi", None, Some(Box::new(chat))),
            (vec![2, 3], Some([2, 3].into())),
            "chat and continuation lose it too, and a dump is told the ids"
        );
    }

    /// A tokenize request is answered through its own sink and never returns
    /// to intake. `add_special_tokens` keeps or strips the auto specials, and
    /// an empty text encodes to just those specials, as Python's
    /// `encode("")` does.
    #[test]
    fn tokenize_answers_through_the_sink_without_returning_to_intake() {
        let run = |text: &str, add_special_tokens: bool| {
            let (req_tx, req_rx) = flume::unbounded::<Request>();
            let (tm_tx, tm_rx) = flume::unbounded::<TmEvent>();
            let (sink_tx, mut sink_rx) = tokio::sync::mpsc::channel(4);
            req_tx
                .send(Request {
                    rid: "t".into(),
                    state: RequestState::Queued,
                    sink: ResponseSink::Local(sink_tx),
                    kind: RequestKind::Tokenize(TokenizeInput::Text {
                        text: text.into(),
                        add_special_tokens,
                    }),
                })
                .expect("send");
            drop(req_tx);
            TokenizerWorker::new(req_rx, tm_tx, Arc::new(MarkedTokenizer), Default::default())
                .run();
            assert!(tm_rx.try_recv().is_err(), "answered here, not by intake");
            match sink_rx.try_recv() {
                Ok(ResponseItem::TokenIds(ids)) => ids,
                other => panic!("expected token ids, got {other:?}"),
            }
        };
        assert_eq!(run("hi", true /* add_special_tokens */), vec![0, 2]);
        assert_eq!(run("hi", false /* add_special_tokens */), vec![2]);
        assert_eq!(run("", true /* add_special_tokens */), vec![0]);
        assert_eq!(run("", false /* add_special_tokens */), Vec::<i64>::new());
    }
}
