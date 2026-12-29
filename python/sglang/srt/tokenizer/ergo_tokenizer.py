from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

import msgspec
import sentencepiece as spm
from transformers.utils import cached_file

_CTRL_K = "open_id close_id reasoning_open_id reasoning_close_id function_open_id function_close_id"
_CTRL_V = "<ctrl0> <ctrl100> <ctrl1> <ctrl2> <ctrl3> <ctrl4>"


class ErgoControlProtocol(msgspec.Struct, frozen=True, kw_only=True):
    open_id: int
    close_id: int
    reasoning_open_id: int
    reasoning_close_id: int
    function_open_id: int
    function_close_id: int

    @classmethod
    def from_sentencepiece(cls, sp) -> ErgoControlProtocol | None:
        cp = dict(zip(_CTRL_K.split(), _CTRL_V.split()))
        itp, ic = sp.id_to_piece, sp.is_control
        ids = {f: sp.piece_to_id(p) for f, p in cp.items()}
        bad = [p for f, p in cp.items() if itp(ids[f]) != p or not ic(ids[f])]
        if len(bad) == len(cp):
            return None
        if bad:
            raise ValueError("Ergo tokenizer CONTROL pieces missing: " + ", ".join(bad))
        return cls(**ids)


class _ErgoReasoningPrefix(msgspec.Struct):
    protocol: ErgoControlProtocol
    cursor: tuple[int, bool] | None = None

    def stop_start(
        self,
        *,
        output_ids: Sequence[int],
        start: int,
        new_accept_len: int,
        accept_tokens: Sequence[int] | None,
        stop_ids: frozenset[int],
    ) -> int | None:
        """Skip adjacent leading reasoning blocks. None excludes the whole window."""
        pos, thinking = self.cursor or (start, False)
        committed = len(output_ids)
        suffix = accept_tokens or ()

        def token_at(index):
            return output_ids[index] if index < committed else suffix[index - committed]

        if token_at(start - 1) != self.protocol.reasoning_close_id:
            return start
        while pos < committed + len(suffix):
            token = token_at(pos)
            if thinking:
                thinking = token != self.protocol.reasoning_close_id
            elif token == self.protocol.reasoning_open_id:
                thinking = True
            else:
                break
            pos += 1
        # A speculative preview can include tokens that will later be rejected.
        if accept_tokens is None:
            self.cursor = pos, thinking
        if thinking:
            return None
        if pos > start and stop_ids:
            # A mandatory token stop precedes a later string in the same step.
            begin = committed + len(suffix) - new_accept_len
            if any(token_at(i) in stop_ids for i in range(max(0, begin), pos)):
                return None
        return pos


class ErgoTokenizer:
    is_fast, chat_template = False, None

    def __init__(self, tokenizer_path: str, model_vocab_size: int | None = None):
        self.name_or_path, self.model_vocab_size = tokenizer_path, model_vocab_size
        sp = self.sp_model = spm.SentencePieceProcessor(model_file=tokenizer_path)
        p = self.control_protocol = ErgoControlProtocol.from_sentencepiece(sp)
        v = self.vocab_size = sp.vocab_size()
        ids = (sp.bos_id(), sp.eos_id(), sp.pad_id(), sp.unk_id())
        self.bos_token_id, self.eos_token_id, self.pad_token_id, self.unk_token_id = ids
        pcs = tuple(map(sp.id_to_piece, ids))
        self.bos_token, self.eos_token, self.pad_token, self.unk_token = pcs
        self.additional_stop_token_ids = {p.close_id} if p else None
        ctrl = {t for t in range(v) if sp.is_control(t)}
        self.control_token_ids = frozenset(ctrl)
        ctrl |= {self.unk_token_id} if 0 <= self.unk_token_id < v else set()
        self.all_special_ids = sorted(ctrl)
        self.all_special_tokens = [sp.id_to_piece(t) for t in self.all_special_ids]
        self._all_special_ids_set = frozenset(self.all_special_ids)

    @classmethod
    def from_pretrained(cls, tokenizer_name: str, **hub_kwargs):
        no_err = {"_raise_exceptions_for_missing_entries": False}
        cfg = cached_file(tokenizer_name, "config.json", **no_err, **hub_kwargs)
        vocab = json.loads(Path(cfg).read_text()).get("vocab_size") if cfg else None
        return cls(cached_file(tokenizer_name, "tokenizer.model", **hub_kwargs), vocab)

    __len__ = lambda self: self.vocab_size
    num_special_tokens_to_add = lambda self, *a, **kw: 0
    get_added_vocab = lambda self: {}
    get_vocab = lambda s: {s.sp_model.id_to_piece(i): i for i in range(s.vocab_size)}

    def __call__(self, text: str | Sequence[str], **kw) -> dict[str, list]:
        e = self.encode
        enc = e(text, **kw) if isinstance(text, str) else [e(t, **kw) for t in text]
        return {"input_ids": enc}

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list[int]:
        ids = self.sp_model.encode(text, out_type=int)
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(self, token_ids, skip_special_tokens: bool = False, **_) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        skip = self._all_special_ids_set if skip_special_tokens else ()
        v = self.vocab_size
        return self.sp_model.decode([t for t in ids if 0 <= t < v and t not in skip])

    def batch_decode(self, batch, skip_special_tokens: bool = False, **_) -> list[str]:
        items = [[t] for t in batch] if batch and isinstance(batch[0], int) else batch
        return [self.decode(t, skip_special_tokens=skip_special_tokens) for t in items]

    def new_reasoning_prefix(self) -> _ErgoReasoningPrefix | None:
        if self.control_protocol is None:
            return None
        return _ErgoReasoningPrefix(self.control_protocol)

    def init_xgrammar(self):
        if self.control_protocol is None:
            return None, None
        from xgrammar import TokenizerInfo, VocabType

        stops = [self.eos_token_id, self.control_protocol.close_id]
        vocab = [self._xgrammar_spelling(i, stops) for i in range(self.vocab_size)]
        vsize = self.model_vocab_size or self.vocab_size
        ti = TokenizerInfo(vocab, VocabType.RAW, vocab_size=vsize, stop_token_ids=stops)
        return ti, None

    def _xgrammar_spelling(self, tid: int, stops: list[int]) -> bytes:
        piece = self.sp_model.id_to_piece(tid)
        if self.sp_model.is_byte(tid):
            return bytes([int(piece[1:-1], 16)])
        if tid in stops or tid not in self._all_special_ids_set:
            return piece.replace("\u2581", " ").encode()
        # 0xFF never starts UTF-8, so text rules cannot match CONTROL ids.
        return b"\xff" + str(tid).encode()

    def _sp_map(self, fn, x):
        return fn(x) if isinstance(x, (int, str)) else [fn(i) for i in x]

    convert_ids_to_tokens = lambda s, ids: s._sp_map(s.sp_model.id_to_piece, ids)
    convert_tokens_to_ids = lambda s, toks: s._sp_map(s.sp_model.piece_to_id, toks)
