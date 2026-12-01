"""Hugging Face-style wrapper for Ergo SentencePiece tokenizers."""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from typing import TYPE_CHECKING, Any, Optional

import msgspec
import sentencepiece as spm

if TYPE_CHECKING:
    from xgrammar import TokenizerInfo


class ErgoControlProtocol(msgspec.Struct, frozen=True, kw_only=True):
    """Token IDs of the SentencePiece CONTROL pieces that frame an Ergo chat."""

    # <ctrl0> / <ctrl100>: open and close one speaker's interaction.
    open_id: int
    close_id: int
    # <ctrl1> / <ctrl2>
    reasoning_open_id: int
    reasoning_close_id: int
    # <ctrl3> / <ctrl4>: one JSON tool call.
    function_open_id: int
    function_close_id: int

    @classmethod
    def from_sentencepiece(
        cls, sp_model: spm.SentencePieceProcessor
    ) -> Optional[ErgoControlProtocol]:
        """None for a tokenizer that predates the protocol and has none of it."""
        piece_of_field = {
            "open_id": "<ctrl0>",
            "close_id": "<ctrl100>",
            "reasoning_open_id": "<ctrl1>",
            "reasoning_close_id": "<ctrl2>",
            "function_open_id": "<ctrl3>",
            "function_close_id": "<ctrl4>",
        }
        ids = {
            field: sp_model.piece_to_id(piece)
            for field, piece in piece_of_field.items()
        }
        missing = [
            piece_of_field[field]
            for field, token_id in ids.items()
            # A piece that is not CONTROL would also be produced by encoding its
            # literal text, letting message content forge protocol boundaries.
            if sp_model.id_to_piece(token_id) != piece_of_field[field]
            or not sp_model.is_control(token_id)
        ]
        if len(missing) == len(piece_of_field):
            return None
        if missing:
            raise ValueError(
                "Ergo tokenizer defines only part of the CONTROL protocol; these "
                "are not SentencePiece CONTROL pieces: " + ", ".join(missing)
            )
        return cls(**ids)


class ErgoTokenizer:
    """The subset of the Hugging Face tokenizer interface SGLang serving uses.

    ``encode`` never produces a CONTROL id and ``decode`` renders CONTROL ids as
    empty text, so chat framing and output parsing work on token ids.
    """

    is_fast = False
    chat_template = None

    def __init__(self, tokenizer_path: str, model_vocab_size: Optional[int] = None):
        self.name_or_path = tokenizer_path
        self.model_vocab_size = model_vocab_size
        self.sp_model = spm.SentencePieceProcessor(model_file=tokenizer_path)
        self.control_protocol = ErgoControlProtocol.from_sentencepiece(self.sp_model)

        self.vocab_size = self.sp_model.vocab_size()
        self.bos_token_id = self.sp_model.bos_id()
        self.eos_token_id = self.sp_model.eos_id()
        self.pad_token_id = self.sp_model.pad_id()
        self.unk_token_id = self.sp_model.unk_id()
        self.bos_token = self.sp_model.id_to_piece(self.bos_token_id)
        self.eos_token = self.sp_model.id_to_piece(self.eos_token_id)
        self.pad_token = self.sp_model.id_to_piece(self.pad_token_id)
        self.unk_token = self.sp_model.id_to_piece(self.unk_token_id)
        # <ctrl100> ends the assistant interaction; EOS stays a stop as well.
        self.additional_stop_token_ids = (
            {self.control_protocol.close_id} if self.control_protocol else None
        )

        self.all_special_ids = [
            token_id
            for token_id in range(self.vocab_size)
            if self.sp_model.is_control(token_id) or token_id == self.unk_token_id
        ]
        self.all_special_tokens = [
            self.sp_model.id_to_piece(token_id) for token_id in self.all_special_ids
        ]
        self._all_special_ids_set = frozenset(self.all_special_ids)

    @classmethod
    def declared_by(cls, tokenizer_config: dict[str, Any]) -> bool:
        return tokenizer_config.get("tokenizer_class") == cls.__name__

    @classmethod
    def from_pretrained(
        cls, tokenizer_name: str, revision: Optional[str] = None, **hub_kwargs
    ) -> ErgoTokenizer:
        """Load from a checkpoint directory or Hub repo that ships
        ``tokenizer.model``; ``config.json`` gives the model's vocabulary size."""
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
        return cls(
            cached_file(
                tokenizer_name, "tokenizer.model", revision=revision, **hub_kwargs
            ),
            model_vocab_size=model_vocab_size,
        )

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
            ids = [
                token_id
                for token_id in ids
                if token_id not in self._all_special_ids_set
            ]
        return self.sp_model.decode(ids)

    def batch_decode(
        self,
        batch: Sequence[Sequence[int]] | Sequence[int],
        skip_special_tokens: bool = False,
        **_,
    ) -> list[str]:
        if len(batch) > 0 and isinstance(batch[0], int):
            batch = [[token_id] for token_id in batch]
        return [
            self.decode(token_ids, skip_special_tokens=skip_special_tokens)
            for token_ids in batch
        ]

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return 0

    def init_xgrammar(self) -> tuple[Optional[TokenizerInfo], None]:
        """A TokenizerInfo whose CONTROL pieces take part in grammars as token
        ids only.

        XGrammar matches a token either by its text or, through token-level
        structural tags, by its id. A CONTROL piece given its spelling could be
        consumed as the text "<ctrl4>" inside a tool call's JSON, so each one is
        spelled as a byte string no text rule can match: 0xFF never starts a
        UTF-8 sequence (as ``XGrammarGrammarBackend.reserve_framing_tokens``
        does for framing tokens). Message text can never produce these ids
        either, so the grammar and the id-based parser agree on every boundary.
        """
        if self.control_protocol is None:
            return None, None  # No chat protocol to constrain.
        from xgrammar import TokenizerInfo, VocabType

        stop_token_ids = [self.eos_token_id, self.control_protocol.close_id]
        return (
            TokenizerInfo(
                [
                    self._xgrammar_spelling(token_id, stop_token_ids)
                    for token_id in range(self.vocab_size)
                ],
                VocabType.RAW,
                vocab_size=self.model_vocab_size or self.vocab_size,
                stop_token_ids=stop_token_ids,
            ),
            None,
        )

    def _xgrammar_spelling(self, token_id: int, stop_token_ids: list[int]) -> bytes:
        piece = self.sp_model.id_to_piece(token_id)
        if self.sp_model.is_byte(token_id):
            return bytes([int(piece[1:-1], 16)])
        if token_id in stop_token_ids or token_id not in self._all_special_ids_set:
            return piece.replace("\u2581", " ").encode()
        return b"\xff" + str(token_id).encode()

    def get_vocab(self) -> dict[str, int]:
        return {
            self.sp_model.id_to_piece(token_id): token_id
            for token_id in range(self.vocab_size)
        }

    def get_added_vocab(self) -> dict[str, int]:
        return {}

    def convert_ids_to_tokens(self, ids: int | Iterable[int]) -> str | list[str]:
        if isinstance(ids, int):
            return self.sp_model.id_to_piece(ids)
        return [self.sp_model.id_to_piece(token_id) for token_id in ids]

    def convert_tokens_to_ids(self, tokens: str | Iterable[str]) -> int | list[int]:
        if isinstance(tokens, str):
            return self.sp_model.piece_to_id(tokens)
        return [self.sp_model.piece_to_id(token) for token in tokens]
