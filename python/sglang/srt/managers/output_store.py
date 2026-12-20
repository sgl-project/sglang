"""SGLang side of the output store; the stored format and the lifecycle contract live in
``radix_transfer_plugins`` (see its ``store`` module).

A request that sets ``return_outputs_via_store`` keeps its routed experts, indexer
top-k, and sampling mask out of the response: the tokenizer collects them, stores them
when the request finishes, and returns ``meta_info["output_store_ref"]`` instead.
The sampled tokens' logprobs, one per token, stay in ``meta_info``; support-mode
logprobs are stored with the mask. The request's ``replay_layer_splits`` cut the
routed experts and indexer top-k into layer blocks, one stored field each, so that a
trainer pipeline stage reads only its own layers.
SGLang-specific assumptions:

- Requests of one prompt with n=1, no streaming or beam search.
- The tokenizer process is a pure client and stores off its event loop.
"""

from __future__ import annotations

import concurrent.futures
import json
import logging
from typing import TYPE_CHECKING, Dict, Iterable, List, Optional

import msgspec
import numpy as np
import torch

from sglang.srt.sampling.sampling_mask import SamplingMaskChunk
from sglang.srt.state_capturer.indexer_topk_codec import unpack_indexer_rows

# radix_transfer_plugins is imported where it is used: a server without
# --output-store-backend must not need the package installed.
if TYPE_CHECKING:
    from radix_transfer_plugins import OutputStore, StoreRef
    from radix_transfer_plugins.stashes.token_output import (
        LayerBlocks,
        TokenOutputStash,
    )

logger = logging.getLogger(__name__)

OUTPUT_STORE_REF_KEY = "output_store_ref"

# Arbitrary until measured; bounds concurrent puts and deletes per tokenizer process.
_MAX_STORE_WORKERS = 4


class TokenOutputCollector(msgspec.Struct):
    """Per-token outputs of one request, collected until it finishes."""

    routed_experts: Optional[torch.Tensor] = None
    indexer_topk: Optional[torch.Tensor] = None
    # None until the first chunk arrives, so a requested mask with zero rows still
    # produces (empty) fields.
    sampling_mask_chunks: Optional[List[SamplingMaskChunk]] = None
    # Selected-mode chunk logprobs are one per token and stay in meta_info.
    sampling_support_logprobs: bool = False

    def add_sampling_mask(self, chunk: SamplingMaskChunk) -> None:
        if self.sampling_mask_chunks is None:
            self.sampling_mask_chunks = []
        self.sampling_mask_chunks.append(chunk)

    def is_empty(self) -> bool:
        return (
            self.routed_experts is None
            and self.indexer_topk is None
            and self.sampling_mask_chunks is None
        )

    def inline_meta_info(self) -> Dict[str, int]:
        """Scalars that stay in meta_info next to output_store_ref."""
        if self.sampling_mask_chunks is None:
            return {}
        return {
            "output_token_sampling_mask_length": sum(
                len(chunk.lengths) for chunk in self.sampling_mask_chunks
            )
        }

    def to_stash(
        self, *, routed_experts_splits: List[int], indexer_topk_splits: List[int]
    ) -> TokenOutputStash:
        """Runs on a writer thread; the tensors are on the CPU, so .numpy() copies nothing.
        Splits are layer ids for routed experts and capturer slots for the indexer."""
        from radix_transfer_plugins.stashes.token_output import TokenOutputStash

        chunks = self.sampling_mask_chunks
        mask = {}
        if chunks is not None:
            mask = dict(
                output_token_sampling_mask_lengths=np.concatenate(
                    [chunk.lengths for chunk in chunks]
                ),
                output_token_sampling_mask_token_ids=np.concatenate(
                    [chunk.token_ids for chunk in chunks]
                ),
            )
            if self.sampling_support_logprobs:
                mask["output_token_sampling_logprobs"] = np.concatenate(
                    [chunk.logprobs for chunk in chunks]
                )
        indexer_topk = self.indexer_topk
        if indexer_topk is not None:
            # Elias-Fano rows arrive packed and are unpacked here, off the event loop.
            indexer_topk = torch.from_numpy(unpack_indexer_rows(indexer_topk.numpy()))
        return TokenOutputStash(
            routed_experts=_layer_blocks(self.routed_experts, routed_experts_splits),
            indexer_topk=_layer_blocks(indexer_topk, indexer_topk_splits),
            **mask,
        )


class OutputStoreWriter:
    """Stores collectors off the event loop, and deletes objects whose ref is not sent."""

    def __init__(self, store: OutputStore) -> None:
        self._store = store
        self._executor = concurrent.futures.ThreadPoolExecutor(
            max_workers=_MAX_STORE_WORKERS, thread_name_prefix="output-store"
        )
        self._closed = False

    def submit_put(
        self,
        collector: TokenOutputCollector,
        *,
        routed_experts_splits: List[int],
        indexer_topk_splits: List[int],
    ) -> concurrent.futures.Future[StoreRef]:
        return self._executor.submit(
            self._put,
            collector,
            routed_experts_splits=routed_experts_splits,
            indexer_topk_splits=indexer_topk_splits,
        )

    def cleanup_after(self, future: concurrent.futures.Future[StoreRef]) -> None:
        """Delete the object once a put whose ref will never be sent succeeds."""
        self._executor.submit(self._delete_put_result, future)

    def cleanup_refs(self, refs: Iterable[Dict]) -> None:
        """Delete the objects behind refs that were built but will never be sent."""
        from radix_transfer_plugins import StoreRef

        for ref in refs:
            self._executor.submit(self._delete, StoreRef.from_builtins(ref))

    def shutdown(self) -> None:
        """Finish the queued puts and deletes, then disconnect from the backend."""
        if self._closed:
            return
        self._closed = True
        self._executor.shutdown(wait=True)
        self._store.close()

    def _put(
        self,
        collector: TokenOutputCollector,
        *,
        routed_experts_splits: List[int],
        indexer_topk_splits: List[int],
    ) -> StoreRef:
        stash = collector.to_stash(
            routed_experts_splits=routed_experts_splits,
            indexer_topk_splits=indexer_topk_splits,
        )
        (ref,) = self._store.put_many([stash])
        return ref

    def _delete_put_result(self, future: concurrent.futures.Future[StoreRef]) -> None:
        # Waits only on a put running on another writer thread: cancelling the
        # awaiting task already cancelled a put that had not started.
        if future.cancelled() or future.exception() is not None:
            return
        self._delete(future.result())

    def _delete(self, ref: StoreRef) -> None:
        try:
            self._store.delete_many([ref])
        except Exception:
            # Not retried here; the logged ref is the only record of the object.
            logger.error(
                "Failed to delete an output store object; ref=%s",
                json.dumps(ref.to_builtins()),
                exc_info=True,
            )


def maybe_create_output_store(
    *, backend: str, extra_config: Optional[str], disaggregation_mode: str
) -> Optional[OutputStoreWriter]:
    if backend == "none":
        return None
    if disaggregation_mode != "null":
        raise ValueError(
            "--output-store-backend is not supported with PD disaggregation yet"
        )
    from radix_transfer_plugins import OutputStore, create_backend

    return OutputStoreWriter(OutputStore(backend=create_backend(backend, extra_config)))


def _layer_blocks(
    tensor: Optional[torch.Tensor], splits: List[int]
) -> Optional[LayerBlocks]:
    """Views of [num_tokens, width, k] cut along the width at the splits."""
    if tensor is None:
        return None
    array = tensor.numpy()
    edges = [0, *splits, array.shape[1]]
    # Equal slots (DeepSeek-V4 layers with no indexer between them) make no empty block.
    return {
        (start, end): array[:, start:end]
        for start, end in zip(edges, edges[1:])
        if start < end
    }
