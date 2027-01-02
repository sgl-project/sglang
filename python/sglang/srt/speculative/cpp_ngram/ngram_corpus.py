# -*- coding: utf-8 -*-

from collections.abc import Iterable, Sequence
from typing import Dict, List, Tuple

import numpy as np

from sglang.kernels.ops.speculative.ngram_corpus import get_ngram_corpus_cls
from sglang.srt.mem_cache.utils import storage_namespace_seed


def ngram_namespace_mask(
    extra_key: str | None = None,
    cache_salt: str | None = None,
) -> int:
    """XOR mask for one request's ngram tokens. 0 when the request is unnamespaced."""
    seed = storage_namespace_seed(extra_key, cache_salt)
    if seed is None:
        return 0
    mask = int(seed[:8], 16)
    return mask if mask else 1


def ngram_namespace_mask_from_req(req) -> int:
    return ngram_namespace_mask(
        getattr(req, "extra_key", None),
        getattr(req, "cache_salt", None),
    )


def _xor_int32(token: int, mask: int) -> int:
    return int(np.int32(np.uint32(token) ^ np.uint32(mask)))


def _xor_token_batch(
    batch_tokens: list[list[int]], masks: Sequence[int] | None
) -> list[list[int]]:
    if not masks:
        return batch_tokens
    if len(masks) != len(batch_tokens):
        raise ValueError(
            f"namespace mask count ({len(masks)}) must match batch size "
            f"({len(batch_tokens)})"
        )
    if all(mask == 0 for mask in masks):
        return batch_tokens
    encoded: list[list[int]] = []
    for tokens, mask in zip(batch_tokens, masks):
        if not mask:
            encoded.append(tokens)
        else:
            encoded.append([_xor_int32(token, mask) for token in tokens])
    return encoded


def _xor_draft_tokens(
    drafts: np.ndarray, masks: Sequence[int] | None, draft_token_num: int
) -> np.ndarray:
    if not masks or all(mask == 0 for mask in masks):
        return drafts
    if len(masks) * draft_token_num != drafts.shape[0]:
        raise ValueError(
            f"namespace mask count ({len(masks)}) is not compatible with "
            f"{drafts.shape[0]} draft tokens and draft_token_num={draft_token_num}"
        )
    decoded = drafts.copy()
    for i, mask in enumerate(masks):
        if not mask:
            continue
        sl = slice(i * draft_token_num, (i + 1) * draft_token_num)
        bits = np.array(decoded[sl], dtype=np.int32, copy=True)
        values = (
            (bits.view(np.uint32) ^ np.uint32(mask)).view(np.int32).astype(np.int64)
        )
        # fillResult pads unused slots with zero.
        values[1:][bits[1:] == 0] = 0
        decoded[sl] = values
    return decoded


class NgramCorpus:
    def __init__(
        self,
        max_trie_depth=18,
        min_bfs_breadth=1,
        max_bfs_breadth=8,
        draft_token_num=8,
        match_type="BFS",
        capacity=1000000,
        external_sam_budget=0,
        external_corpus_max_tokens=10000000,
        vocab_size: int | None = None,
    ) -> None:
        cls = get_ngram_corpus_cls()
        self._obj = cls(
            capacity=capacity,
            max_trie_depth=max_trie_depth,
            min_bfs_breadth=min_bfs_breadth,
            max_bfs_breadth=max_bfs_breadth,
            draft_token_num=draft_token_num,
            match_type=match_type,
            external_sam_budget=external_sam_budget,
            external_corpus_max_tokens=external_corpus_max_tokens,
        )
        self.draft_token_num = draft_token_num
        if vocab_size is not None and vocab_size <= 0:
            raise ValueError("vocab_size must be positive")
        self.vocab_size = vocab_size
        self._namespace_offsets: Dict[int, int] = {}
        self.external_corpus_max_tokens = external_corpus_max_tokens
        self._req_id_to_state_id: Dict[str, int] = {}
        self._next_state_id: int = 0
        self._corpus_token_counts: Dict[str, int] = {}
        self._total_loaded_tokens: int = 0

    def _get_state_id(self, req_id: str) -> int:
        sid = self._req_id_to_state_id.get(req_id)
        if sid is None:
            sid = self._next_state_id
            self._next_state_id += 1
            self._req_id_to_state_id[req_id] = sid
        return sid

    def _disjoint_offset(self, namespace: int) -> int | None:
        """Return the start of a namespace's private range, or None if none remain."""
        if namespace == 0:
            return 0
        if namespace in self._namespace_offsets:
            return self._namespace_offsets[namespace]
        # Each range has one additional slot for non-vocabulary input tokens.
        block = self.vocab_size + 1
        index = len(self._namespace_offsets) + 1
        positive = 2**31 // block - 1
        negative = (2**31 - 1) // block
        if index <= positive:
            offset = index * block
        elif index <= positive + negative:
            offset = -(index - positive) * block
        else:
            return None
        self._namespace_offsets[namespace] = offset
        return offset

    def _encode_disjoint(
        self, batch_tokens: List[List[int]], namespaces: Sequence[int]
    ) -> Tuple[List[List[int]], List[int | None]]:
        if len(namespaces) != len(batch_tokens):
            raise ValueError(
                f"namespace mask count ({len(namespaces)}) must match batch size "
                f"{len(batch_tokens)}"
            )
        vocab = self.vocab_size
        if not any(namespaces):
            return batch_tokens, [0] * len(batch_tokens)
        encoded: List[List[int]] = []
        offsets: List[int | None] = []
        for tokens, namespace in zip(batch_tokens, namespaces):
            offset = self._disjoint_offset(namespace)
            offsets.append(offset)
            if offset is None:
                encoded.append([0])
                continue
            row = []
            for token in tokens:
                token = int(token)
                row.append(offset + (token if 0 <= token < vocab else vocab))
            encoded.append(row)
        return encoded, offsets

    def _decode_disjoint(
        self,
        drafts: np.ndarray,
        tree_mask: np.ndarray,
        batch_tokens: List[List[int]],
        offsets: List[int | None],
    ) -> Tuple[np.ndarray, np.ndarray]:
        n = self.draft_token_num
        vocab = self.vocab_size
        decoded = drafts.copy()
        if any(offset is None for offset in offsets):
            tree_mask = tree_mask.copy()
        source = drafts.reshape(len(offsets), n)
        rows = decoded.reshape(len(offsets), n)
        for i, offset in enumerate(offsets):
            row = rows[i]
            if offset is None:
                row[:] = 0
                if tree_mask is not None:
                    mask_rows = tree_mask.reshape(len(offsets), n, n)
                    mask_rows[i] = 0
                    mask_rows[i][0][0] = 1
            else:
                values = source[i] - offset
                row[:] = np.where((values >= 0) & (values < vocab), values, 0)
                if offset != 0:
                    row[source[i] == 0] = 0
            if batch_tokens[i]:
                last = int(batch_tokens[i][-1])
                row[0] = last if 0 <= last < vocab else 0
        return decoded, tree_mask

    def batch_put(
        self,
        batch_tokens: List[List[int]],
        namespace_masks: Sequence[int] | None = None,
    ):
        if self.vocab_size is not None and namespace_masks:
            encoded, offsets = self._encode_disjoint(batch_tokens, namespace_masks)
            if any(offset is None for offset in offsets):
                encoded = [
                    row for row, offset in zip(encoded, offsets) if offset is not None
                ]
            self._obj.insert(encoded)
            return
        self._obj.insert(_xor_token_batch(batch_tokens, namespace_masks))

    def synchronize(self):
        self._obj.synchronize()  # type: ignore

    @property
    def remaining_token_budget(self) -> int:
        return self.external_corpus_max_tokens - self._total_loaded_tokens

    def load_external_corpus_named(
        self, corpus_id: str, chunks: Iterable[Sequence[int]]
    ) -> int:
        if corpus_id in self._corpus_token_counts:
            raise ValueError(
                f"External corpus '{corpus_id}' already exists. Remove it before "
                f"adding a new corpus with the same id."
            )
        # Note(kpham-sgl): remaining_token_budget is stale (e.g if there are removes
        # during the load), which makes the budget more conservative than it should be.
        # This is acceptable because otherwise load_external_corpus_named would need to check the budget after each chunk,
        # which would be inefficient.
        _, loaded_token_count = self._obj.load_external_corpus_named(
            corpus_id, chunks, self.remaining_token_budget
        )
        return loaded_token_count

    # Commit corpus bookkeeping after successful load. Call only at background thread join.
    # (or after synchronous load_external_corpus_named returns)
    def commit_external_corpus_load(
        self, corpus_id: str, loaded_token_count: int
    ) -> None:
        self._corpus_token_counts[corpus_id] = loaded_token_count
        self._total_loaded_tokens += loaded_token_count

    def remove_external_corpus(self, corpus_id: str) -> None:
        self._obj.remove_corpus(corpus_id)
        old_count = self._corpus_token_counts.pop(corpus_id, 0)
        self._total_loaded_tokens -= old_count

    def list_external_corpora(self) -> Dict[str, int]:
        return self._obj.list_corpora()

    def reset(self):
        self._obj.reset()  # type: ignore
        self._namespace_offsets.clear()
        self._req_id_to_state_id.clear()
        self._next_state_id = 0

    def batch_get(
        self,
        req_ids: List[str],
        batch_tokens: List[List[int]],
        total_lens: List[int],
        namespace_masks: Sequence[int] | None = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        state_ids = [self._get_state_id(rid) for rid in req_ids]
        if self.vocab_size is not None:
            namespaces = (
                namespace_masks if namespace_masks else [0] * len(batch_tokens)
            )
            encoded, offsets = self._encode_disjoint(batch_tokens, namespaces)
            drafts, mask = self._obj.match_stateful(state_ids, encoded, total_lens)
            return self._decode_disjoint(drafts, mask, batch_tokens, offsets)
        drafts, mask = self._obj.match_stateful(
            state_ids,
            _xor_token_batch(batch_tokens, namespace_masks),
            total_lens,
        )
        return _xor_draft_tokens(drafts, namespace_masks, self.draft_token_num), mask

    def erase_match_state(self, req_ids: List[str]):
        state_ids = []
        for rid in req_ids:
            sid = self._req_id_to_state_id.pop(rid, None)
            if sid is not None:
                state_ids.append(sid)
        if state_ids:
            self._obj.erase_states(state_ids)

    def leaf_paths_from_mask(
        self, tokens: List[int], tree_mask: List[List[int]]
    ) -> List[List[int]]:
        """
        Find all leaf paths according to the binary tree_mask (i.e., paths that are not prefixes of any other path).

        Args:
            mask   : List[List[int]]   # nxn binary matrix
            tokens : List[int]         # token list corresponding to columns

        Returns:
            List[List[int]]            # token lists of only the leaf paths, preserving their order of appearance
        """

        row_sets = [
            (i, {idx for idx, v in enumerate(row) if v == 1})
            for i, row in enumerate(tree_mask)
        ]
        leaf_sets = []
        leaf_rows = []

        for i, cur_set in reversed(row_sets):
            if any(cur_set <= kept for kept in leaf_sets):
                continue
            leaf_sets.append(cur_set)
            leaf_rows.append(i)

        leaf_rows.reverse()
        result = []
        for r in leaf_rows:
            path = [tokens[col] for col in range(len(tokens)) if tree_mask[r][col] == 1]
            result.append(path)

        return result
