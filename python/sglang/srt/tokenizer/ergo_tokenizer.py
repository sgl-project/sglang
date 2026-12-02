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
        cls, sp_model: spm.SentencePieceProcessor
    ) -> Optional[ErgoControlProtocol]:
        ids = {f: sp_model.piece_to_id(p) for f, p in _CONTROL_PIECES.items()}
        missing = [
            _CONTROL_PIECES[f]
            for f, tid in ids.items()
            # Non-CONTROL pieces can be produced by literal text and forge boundaries.
            if sp_model.id_to_piece(tid) != _CONTROL_PIECES[f]
            or not sp_model.is_control(tid)
        ]
        if len(missing) == len(_CONTROL_PIECES):
            return None
        if missing:
            raise ValueError(
                "Ergo tokenizer defines only part of the CONTROL protocol; these "
                "are not SentencePiece CONTROL pieces: " + ", ".join(missing)
            )
        return cls(**ids)


class ErgoTokenizer:
    is_fast = False
    chat_template = None

    def __init__(self, tokenizer_path: str, model_vocab_size: Optional[int] = None):
        self.name_or_path = tokenizer_path
        self.model_vocab_size = model_vocab_size
        sp = self.sp_model = spm.SentencePieceProcessor(model_file=tokenizer_path)
        self.control_protocol = ErgoControlProtocol.from_sentencepiece(sp)

        self.vocab_size = sp.vocab_size()
        self.bos_token_id, self.eos_token_id = sp.bos_id(), sp.eos_id()
        self.pad_token_id, self.unk_token_id = sp.pad_id(), sp.unk_id()
        self.bos_token = sp.id_to_piece(self.bos_token_id)
        self.eos_token = sp.id_to_piece(self.eos_token_id)
        self.pad_token = sp.id_to_piece(self.pad_token_id)
        self.unk_token = sp.id_to_piece(self.unk_token_id)
        self.additional_stop_token_ids = (
            {self.control_protocol.close_id} if self.control_protocol else None
        )
        self.all_special_ids = [
            tid
            for tid in range(self.vocab_size)
            if sp.is_control(tid) or tid == self.unk_token_id
        ]
        self.all_special_tokens = [sp.id_to_piece(tid) for tid in self.all_special_ids]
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

        config_file = cached_file(
            tokenizer_name,
            "config.json",
            revision=revision,
            _raise_exceptions_for_missing_entries=False,
            **hub_kwargs,
        )
        model_vocab_size = None
        if config_file is not None:
            with open(config_file) as f:
                model_vocab_size = json.load(f).get("vocab_size")
        model_file = cached_file(
            tokenizer_name, "tokenizer.model", revision=revision, **hub_kwargs
        )
        return cls(model_file, model_vocab_size=model_vocab_size)

    def __len__(self) -> int:
        return self.vocab_size

    def __call__(self, text: str | Sequence[str], **kwargs) -> dict[str, list]:
        if isinstance(text, str):
            return {"input_ids": self.encode(text, **kwargs)}
        return {"input_ids": [self.encode(item, **kwargs) for item in text]}

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list[int]:
        token_ids = self.sp_model.encode(text, out_type=int)
        if add_special_tokens:
            token_ids.insert(0, self.bos_token_id)
        return token_ids

    def decode(
        self, token_ids: int | Iterable[int], skip_special_tokens: bool = False, **_
    ) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if skip_special_tokens:
            ids = [tid for tid in ids if tid not in self._all_special_ids_set]
        return self.sp_model.decode(ids)

    def batch_decode(
        self,
        batch: Sequence[Sequence[int]] | Sequence[int],
        skip_special_tokens: bool = False,
        **_,
    ) -> list[str]:
        if len(batch) > 0 and isinstance(batch[0], int):
            batch = [[tid] for tid in batch]
        return [
            self.decode(tids, skip_special_tokens=skip_special_tokens) for tids in batch
        ]

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return 0

    def init_xgrammar(self) -> tuple[Optional[TokenizerInfo], None]:
        if self.control_protocol is None:
            return None, None
        from xgrammar import TokenizerInfo, VocabType

        stop_ids = [self.eos_token_id, self.control_protocol.close_id]
        vocab = [self._xgrammar_spelling(i, stop_ids) for i in range(self.vocab_size)]
        return (
            TokenizerInfo(
                vocab,
                VocabType.RAW,
                vocab_size=self.model_vocab_size or self.vocab_size,
                stop_token_ids=stop_ids,
            ),
            None,
        )

    def _xgrammar_spelling(self, token_id: int, stop_token_ids: list[int]) -> bytes:
        piece = self.sp_model.id_to_piece(token_id)
        if self.sp_model.is_byte(token_id):
            return bytes([int(piece[1:-1], 16)])
        if token_id in stop_token_ids or token_id not in self._all_special_ids_set:
            return piece.replace("\u2581", " ").encode()
        # 0xFF never starts UTF-8, so text rules cannot match CONTROL ids.
        return b"\xff" + str(token_id).encode()

    def get_vocab(self) -> dict[str, int]:
        return {self.sp_model.id_to_piece(i): i for i in range(self.vocab_size)}

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def convert_ids_to_tokens(self, ids: int | Iterable[int]) -> str | list[str]:
        if isinstance(ids, int):
            return self.sp_model.id_to_piece(ids)
        return [self.sp_model.id_to_piece(i) for i in ids]

    def convert_tokens_to_ids(self, tokens: str | Iterable[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self.sp_model.piece_to_id(tokens)
        return [self.sp_model.piece_to_id(t) for t in tokens]
