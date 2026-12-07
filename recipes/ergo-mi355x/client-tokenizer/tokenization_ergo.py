"""Ergo SentencePiece tokenizer for AutoTokenizer (trust_remote_code=True).

The same encode/decode as SGLang's ErgoTokenizer (sglang/srt/tokenizer/ergo_tokenizer.py, the Ergo PR): plain
SentencePiece encoding, so text never produces a CONTROL id (literal "<ctrl0>" stays text), and decode renders
CONTROL ids (<bos>, <ctrlN>) as empty text. Only sentencepiece is needed besides transformers.
"""

from __future__ import annotations

import os
from typing import Iterable, Optional, Sequence

import sentencepiece as spm

_HUB_KEYS = ("cache_dir", "force_download", "local_files_only", "proxies", "revision", "subfolder", "token",
             "user_agent")


class ErgoTokenizer:
    is_fast = False
    chat_template = None
    padding_side = "right"
    truncation_side = "right"

    def __init__(self, vocab_file: str, name_or_path: str = ""):
        self.vocab_file = vocab_file
        self.name_or_path = name_or_path or os.path.dirname(vocab_file)
        self.sp_model = spm.SentencePieceProcessor(model_file=vocab_file)
        self.vocab_size = self.sp_model.vocab_size()
        self.bos_token_id = self.sp_model.bos_id()
        self.eos_token_id = self.sp_model.eos_id()
        self.pad_token_id = self.sp_model.pad_id()
        self.unk_token_id = self.sp_model.unk_id()
        self.bos_token = self.sp_model.id_to_piece(self.bos_token_id)
        self.eos_token = self.sp_model.id_to_piece(self.eos_token_id)
        self.pad_token = self.sp_model.id_to_piece(self.pad_token_id)
        self.unk_token = self.sp_model.id_to_piece(self.unk_token_id)
        self.all_special_ids = [i for i in range(self.vocab_size)
                                if self.sp_model.is_control(i) or i == self.unk_token_id]
        self.all_special_tokens = [self.sp_model.id_to_piece(i) for i in self.all_special_ids]
        self._special = frozenset(self.all_special_ids)
        self.model_max_length = 1048576

    @classmethod
    def register_for_auto_class(cls, auto_class="AutoTokenizer"):
        """AutoTokenizer calls this on a trust_remote_code class; nothing to register for loading."""

    @classmethod
    def from_pretrained(cls, pretrained_model_name_or_path, *inputs, **kwargs) -> "ErgoTokenizer":
        path = str(pretrained_model_name_or_path)
        local = os.path.join(path, kwargs.get("subfolder") or "", "tokenizer.model")
        if os.path.isfile(local):
            return cls(local, path)
        from transformers.utils import cached_file
        return cls(cached_file(path, "tokenizer.model", **{k: kwargs[k] for k in _HUB_KEYS if k in kwargs}), path)

    def __len__(self) -> int:
        return self.vocab_size

    def __call__(self, text, add_special_tokens: bool = False, **_):
        if isinstance(text, str):
            return {"input_ids": self.encode(text, add_special_tokens=add_special_tokens)}
        return {"input_ids": [self.encode(t, add_special_tokens=add_special_tokens) for t in text]}

    def encode(self, text: str, add_special_tokens: bool = False, **_) -> list:
        ids = self.sp_model.encode(text, out_type=int)
        if add_special_tokens:
            ids.insert(0, self.bos_token_id)
        return ids

    def decode(self, token_ids, skip_special_tokens: bool = False, **_) -> str:
        ids = [token_ids] if isinstance(token_ids, int) else list(token_ids)
        if skip_special_tokens:
            ids = [i for i in ids if i not in self._special]
        return self.sp_model.decode(ids)

    def batch_decode(self, batch: Sequence, skip_special_tokens: bool = False, **_) -> list:
        if len(batch) > 0 and isinstance(batch[0], int):
            batch = [[i] for i in batch]
        return [self.decode(ids, skip_special_tokens=skip_special_tokens) for ids in batch]

    def tokenize(self, text: str, **_) -> list:
        return self.sp_model.encode(text, out_type=str)

    def num_special_tokens_to_add(self, *args, **kwargs) -> int:
        return 0

    def get_vocab(self) -> dict:
        return {self.sp_model.id_to_piece(i): i for i in range(self.vocab_size)}

    def get_added_vocab(self) -> dict:
        return {}

    def convert_ids_to_tokens(self, ids):
        if isinstance(ids, int):
            return self.sp_model.id_to_piece(ids)
        return [self.sp_model.id_to_piece(i) for i in ids]

    def convert_tokens_to_ids(self, tokens):
        if isinstance(tokens, str):
            return self.sp_model.piece_to_id(tokens)
        return [self.sp_model.piece_to_id(t) for t in tokens]

    def __repr__(self) -> str:
        return f"ErgoTokenizer(name_or_path={self.name_or_path!r}, vocab_size={self.vocab_size})"
