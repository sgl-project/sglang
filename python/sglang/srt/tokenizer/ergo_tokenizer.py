from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import sentencepiece as spm

if TYPE_CHECKING:
    from xgrammar import TokenizerInfo

_CONTROL_PIECES = {
    "open_id": "<ctrl0>",
    "close_id": "<ctrl100>",
    "reasoning_open_id": "<ctrl1>",
    "reasoning_close_id": "<ctrl2>",
    "function_open_id": "<ctrl3>",
    "function_close_id": "<ctrl4>",
}


class ErgoControlProtocol(msgspec.Struct, frozen=True, kw_only=True):
    open_id: int
    close_id: int
    reasoning_open_id: int
    reasoning_close_id: int
    function_open_id: int
    function_close_id: int

    @classmethod
    def from_sentencepiece(
        cls, sp: spm.SentencePieceProcessor
    ) -> Optional[ErgoControlProtocol]:
        ids = {f: sp.piece_to_id(p) for f, p in _CONTROL_PIECES.items()}
        missing = [
            p
            for f, p in _CONTROL_PIECES.items()
            if sp.id_to_piece(ids[f]) != p or not sp.is_control(ids[f])
        ]
        if len(missing) == len(_CONTROL_PIECES):
            return None
        if missing:
            raise ValueError(
                "Ergo tokenizer CONTROL pieces missing: " + ", ".join(missing)
            )
        return cls(**ids)


class ErgoTokenizer:
    is_fast = False
    chat_template = None

    def __init__(self, tokenizer_path: str, model_vocab_size: Optional[int] = None):
        self.name_or_path, self.model_vocab_size = tokenizer_path, model_vocab_size
        sp = self.sp_model = spm.SentencePieceProcessor(model_file=tokenizer_path)
        p = self.control_protocol = ErgoControlProtocol.from_sentencepiece(sp)
        self.vocab_size = sp.vocab_size()
        ids = (sp.bos_id(), sp.eos_id(), sp.pad_id(), sp.unk_id())
        self.bos_token_id, self.eos_token_id, self.pad_token_id, self.unk_token_id = ids
        self.bos_token, self.eos_token, self.pad_token, self.unk_token = map(
            sp.id_to_piece, ids
        )
        self.additional_stop_token_ids = {p.close_id} if p else None
        ctrl = {t for t in range(self.vocab_size) if sp.is_control(t)}
        self.control_token_ids = frozenset(ctrl)
        if 0 <= self.unk_token_id < self.vocab_size:
            ctrl.add(self.unk_token_id)
        self.all_special_ids = sorted(ctrl)
        self.all_special_tokens = [sp.id_to_piece(t) for t in self.all_special_ids]
        self._all_special_ids_set = frozenset(self.all_special_ids)

    @classmethod
    def declared_by(cls, tokenizer_config: dict[str, Any]) -> bool:
        return tokenizer_config.get("tokenizer_class") == cls.__name__

    @classmethod
    def from_pretrained(
        cls, tokenizer_name: str, revision: Optional[str] = None, **hub_kwargs
    ) -> ErgoTokenizer:
        import json

        from transformers.utils import cached_file

        kw = {"revision": revision, **hub_kwargs}
        no_err = {"_raise_exceptions_for_missing_entries": False}
        cfg = cached_file(tokenizer_name, "config.json", **no_err, **kw)
        vocab = None
        if cfg is not None:
            with open(cfg) as f:
                vocab = json.load(f).get("vocab_size")
        return cls(cached_file(tokenizer_name, "tokenizer.model", **kw), vocab)

    def __len__(self) -> int:
        return self.vocab_size

    def __call__(self, text: str | Sequence[str], **kw) -> dict[str, list]:
        e = self.encode
        enc = e(text, **kw) if isinstance(text, str) else [e(t, **kw) for t in text]
        return {"input_ids": enc}

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list[int]:
        ids = self.sp_model.encode(text, out_type=int)
        return [self.bos_token_id, *ids] if add_special_tokens else ids

    def decode(
        self, token_ids: int | Iterable[int], skip_special_tokens: bool = False, **_
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else token_ids
        skip = self._all_special_ids_set if skip_special_tokens else ()
        v = self.vocab_size
        return self.sp_model.decode([t for t in ids if 0 <= t < v and t not in skip])

    def batch_decode(self, batch, skip_special_tokens: bool = False, **_) -> list[str]:
        items = [[t] for t in batch] if batch and isinstance(batch[0], int) else batch
        return [self.decode(t, skip_special_tokens=skip_special_tokens) for t in items]

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return 0

    def init_xgrammar(self) -> tuple[Optional[TokenizerInfo], None]:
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

    def get_vocab(self) -> dict[str, int]:
        return {self.sp_model.id_to_piece(i): i for i in range(self.vocab_size)}

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def convert_ids_to_tokens(self, ids: int | Iterable[int]) -> str | list[str]:
        fn = self.sp_model.id_to_piece
        return fn(ids) if isinstance(ids, int) else [fn(i) for i in ids]

    def convert_tokens_to_ids(self, tokens: str | Iterable[str]) -> int | list[int]:
        fn = self.sp_model.piece_to_id
        return fn(tokens) if isinstance(tokens, str) else [fn(t) for t in tokens]
