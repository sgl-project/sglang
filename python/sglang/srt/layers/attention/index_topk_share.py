from __future__ import annotations

import logging
import os
from contextlib import contextmanager
from typing import TYPE_CHECKING, Iterator, Optional

from sglang.srt.layers.cp.utils import cp_gather_after_forward, is_cp_active

if TYPE_CHECKING:
    import torch

    from sglang.srt.model_executor.forward_batch_info import ForwardBatch


_PAD_SEED = os.environ.get("SGLANG_OPT_DSA_PAD_MTP_SEED") == "1"
_logged_pad_seed = False


def _pad_mtp_seed(seed, batch, dsa):
    """Prepare the current round's GLM-5.3-Flash draft seed once, before Q/KV.

    The seed is a borrowed buffer. Attach the no-RoPE table only to a view
    scoped to this call of mtp_iteration. The captured pad operation reads
    the live seed on every replay. Replacing the seed drops this association.
    """
    import torch

    if not (
        dsa._DSA_NOPE_PT_FUSED
        and batch.forward_mode.is_decode()
        and seed.is_cuda
        and seed.dtype == torch.int32
        and seed.ndim == 2
        and seed.size(1) == 2051  # 2048 pooled tokens and up to 3 tail slots
        and 1 <= seed.size(0) <= 8
        and seed.stride(1) == 1
        and getattr(seed, "_h26_pt", None) is None
    ):
        return seed

    view = seed.view_as(seed)
    view._h26_pt = dsa.pad_trtllm_nope_sparse_page_table(
        view, dsa._padded_sparse_top_k(view.size(1))
    )
    global _logged_pad_seed
    if not _logged_pad_seed:
        logging.getLogger(__name__).info(
            "Prepared one padded DSA seed table per MTP round, rows=%d", view.size(0)
        )
        _logged_pad_seed = True
    return view


class IndexTopKShareState:
    def __init__(
        self,
        forward_batch: ForwardBatch,
        topk_indices: Optional[torch.Tensor],
    ):
        self._forward_batch = forward_batch
        self._topk_indices = topk_indices

    @classmethod
    def from_mtp_carry(cls, forward_batch: ForwardBatch) -> IndexTopKShareState:
        topk_indices = (
            forward_batch.spec_info.dsa_topk_indices
            if forward_batch.reuse_dsa_topk_indices
            else None
        )
        return cls(forward_batch, topk_indices)

    @property
    def enabled(self) -> bool:
        return bool(self._forward_batch.reuse_dsa_topk_indices)

    @property
    def _seed_buf(self) -> Optional[torch.Tensor]:
        spec_info = self._forward_batch.spec_info
        if spec_info is not None and self._forward_batch.forward_mode.is_extend(
            include_draft_extend_v2=True
        ):
            return spec_info.dsa_seed_topk_capture
        return None

    @property
    def should_publish(self) -> bool:
        return self.enabled or self._seed_buf is not None

    @property
    def topk_indices(self) -> Optional[torch.Tensor]:
        return self._topk_indices

    def update(self, topk_indices: Optional[torch.Tensor]) -> None:
        if (
            topk_indices is not None
            and self.should_publish
            and is_cp_active(self._forward_batch)
        ):
            topk_indices = cp_gather_after_forward(topk_indices, self._forward_batch)
        self._topk_indices = topk_indices

    def publish(self) -> None:
        if self._topk_indices is None or not self.should_publish:
            return
        if self.enabled:
            self._forward_batch.spec_info.dsa_topk_indices = self._topk_indices
        seed_buf = self._seed_buf
        if seed_buf is not None:
            write_mtp_seed(self._forward_batch, seed_buf, self._topk_indices)

    @classmethod
    @contextmanager
    def mtp_iteration(
        cls,
        forward_batch: ForwardBatch,
        enabled: bool = True,
        keep_carry_seed: bool = False,
    ) -> Iterator[Optional[IndexTopKShareState]]:
        if not enabled:
            yield None
            return
        spec_info = forward_batch.spec_info
        forward_batch.reuse_dsa_topk_indices = True
        # Keep the draft-extend seed so step 0 reuses it; else recompute it.
        if not (keep_carry_seed and spec_info.dsa_topk_indices is not None):
            spec_info.dsa_topk_indices = None
        from sglang.srt.layers.attention import dsa_backend as _dsa

        # H124: the round scope of the padded top-k table reuse (no-op unless SGLANG_OPT_DSA_DRAFT_PAD_PAGE_TABLE_REUSE=1).
        _dsa.h124_pad_round(object() if _dsa._H124_PAD_REUSE else None)
        try:
            if _PAD_SEED and spec_info.dsa_topk_indices is not None:
                spec_info.dsa_topk_indices = _pad_mtp_seed(
                    spec_info.dsa_topk_indices, forward_batch, _dsa
                )
            yield cls.from_mtp_carry(forward_batch)
        finally:
            _dsa.h124_pad_round(None)
            spec_info.dsa_topk_indices = None
            forward_batch.reuse_dsa_topk_indices = False


def write_mtp_seed(
    forward_batch: ForwardBatch, seed_buf: torch.Tensor, topk_indices: torch.Tensor
) -> None:
    """Copy the selected top-k rows into the MTP seed buffer.

    Both the MHA and sparse-MLA prefill paths export seeds here so the backend
    can convert prefill-only index representations (e.g. fused RAGGED logical
    offsets) into what the next draft decode consumes.
    """
    from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mha import (
        resolve_attn_backend,
    )

    select = forward_batch.spec_info.dsa_seed_topk_select
    src = topk_indices[: seed_buf.shape[0]] if select is None else topk_indices[select]
    prepare_seed = getattr(
        resolve_attn_backend(forward_batch), "prepare_mtp_seed_indices", None
    )
    if prepare_seed is not None:
        src = prepare_seed(src, forward_batch.forward_mode)
    seed_buf[: src.shape[0]].copy_(src)
