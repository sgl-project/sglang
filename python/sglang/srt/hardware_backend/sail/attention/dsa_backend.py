from __future__ import annotations

from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.sail.attention.flash_mla import (
    flash_mla_sparse_fwd,
    flash_mla_with_kvcache,
    get_mla_metadata,
)
from sglang.srt.layers.attention.dsa.dsa_backend_mtp_precompute import (
    PrecomputedMetadata,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import DSAIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
    DSAFlashMLAMetadata,
)

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner


class SailDSAFlashMLAMetadata(DSAFlashMLAMetadata):
    """FlashMLA metadata produced by the SAIL FlashMLA build.

    ``flashmla_metadata`` is a scheduler metadata object that the kernel fills
    in lazily on its first call, so there is nothing to slice or copy into the
    CUDA graph buffers.
    """

    def slice(self, sli):
        return SailDSAFlashMLAMetadata(
            flashmla_metadata=self.flashmla_metadata,
            num_splits=self.num_splits,
        )

    def copy_(self, other: DSAFlashMLAMetadata):
        return


class SailDSAIndexerMetadata(DSAIndexerMetadata):
    @staticmethod
    def _fp32_logits(logits):
        width = logits.shape[1]
        if width % 4 == 0:
            return logits.float()
        aligned = (width + 3) // 4 * 4
        result = torch.empty(
            (logits.shape[0], aligned), dtype=torch.float32, device=logits.device
        )[:, :width]
        return result.copy_(logits)

    def _topk_bf16(self, logits, topk, kwargs):
        from sglang.kernels.ops.attention.dsa.sail.topk import topk_prefill_bf16

        rows = logits.shape[0]
        owners = kwargs.get("batch_idx_list")
        if isinstance(owners, torch.Tensor):
            row_to_batch = owners.long()
        else:
            q_lens = kwargs.get("cu_seqlens_q")
            if q_lens is None:
                cu_q = self.attn_metadata.cu_seqlens_q
            else:
                cu_q = torch.cat((q_lens.new_zeros(1), q_lens.cumsum(0)))
            row_to_batch = torch.searchsorted(
                cu_q[1:].contiguous(),
                torch.arange(rows, device=logits.device),
                right=True,
            )
            if owners is not None:
                row_to_batch = torch.as_tensor(
                    owners, device=logits.device, dtype=torch.long
                )[row_to_batch]
        lengths = kwargs.get("ke_offset")
        if lengths is None:
            lengths = self.get_seqlens_expanded()
        lengths = lengths.to(torch.int32)
        starts = kwargs.get("ks")
        starts = torch.zeros_like(lengths) if starts is None else starts.to(torch.int32)
        result = torch.empty((rows, topk), dtype=torch.int32, device=logits.device)
        topk_prefill_bf16(
            logits,
            starts,
            starts + lengths,
            self.attn_metadata.real_page_table.index_select(0, row_to_batch),
            result,
            self.attn_metadata.page_size,
        )
        return result

    def _topk_transform(self, **kwargs):
        logits = kwargs["logits"]
        offsets = kwargs["topk_indices_offset"]
        if (
            logits.dtype == torch.bfloat16
            and self.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not self.force_unfused_topk
            and self.topk_transform_method == TopkTransformMethod.RAGGED
            and kwargs["batch_idx_list"] is None
            and offsets is not None
            and 0 < kwargs["topk"] <= 2048
            and kwargs["lengths"].shape[0] == logits.shape[0] == offsets.shape[0]
        ):
            from sglang.kernels.ops.attention.dsa.sail.topk import (
                topk_transform_ragged_bf16,
            )

            seq_lens_cpu = self.attn_metadata.indexer_seq_lens_cpu
            max_seq_len = None
            row_starts = kwargs["row_starts"]
            if seq_lens_cpu is not None and seq_lens_cpu.numel() > 0:
                max_seq_len = int(seq_lens_cpu.max())
                if seq_lens_cpu.numel() == 1:
                    row_starts = None
            return topk_transform_ragged_bf16(
                logits,
                kwargs["lengths"],
                kwargs["topk"],
                offsets,
                row_starts,
                max_seq_len=max_seq_len,
            )
        # Other ragged/unfused/FlashInfer/v2 entry points retain the original FP32 ABI.
        if logits.dtype == torch.bfloat16 and (
            self.topk_transform_method != TopkTransformMethod.PAGED
            or self.force_unfused_topk
            or not envs.SGLANG_DSA_FUSE_TOPK.get()
            or envs.SGLANG_OPT_USE_TOPK_V2.get()
            or not self.topk_backend.is_sgl_kernel()
            or kwargs["topk"] != 2048
        ):
            kwargs["logits"] = self._fp32_logits(logits)
        return super()._topk_transform(**kwargs)

    def topk_transform(self, logits, topk, **kwargs):
        if (
            logits.dtype == torch.bfloat16
            and envs.SGLANG_DSA_USE_DSV4_BF16_TOPK.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not self.force_unfused_topk
            and self.topk_backend.is_sgl_kernel()
            and self.topk_transform_method == TopkTransformMethod.PAGED
            and 0 < topk <= 2048
        ):
            return self._topk_bf16(logits, topk, kwargs)
        owners = kwargs.get("batch_idx_list")
        if (
            envs.SGLANG_OPT_USE_TOPK_V2.get()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not self.force_unfused_topk
            and self.topk_backend.is_sgl_kernel()
            and self.topk_transform_method == TopkTransformMethod.PAGED
            and kwargs.get("ks") is None
            and isinstance(owners, torch.Tensor)
            and 0 < topk <= 2048
        ):
            if logits.dtype == torch.bfloat16:
                logits = self._fp32_logits(logits)
            from sglang.kernels.ops.attention.dsv4.topk import (
                plan_topk_v2,
                topk_transform_paged_v2,
            )

            lengths = kwargs.get("ke_offset")
            if lengths is None:
                lengths = self.get_seqlens_expanded()
            result = torch.empty(
                (logits.shape[0], topk), dtype=torch.int32, device=logits.device
            )
            topk_transform_paged_v2(
                logits,
                lengths,
                self.attn_metadata.real_page_table.index_select(0, owners.long()),
                result,
                self.attn_metadata.page_size,
                plan_topk_v2(lengths),
            )
            return result
        if self.topk_transform_method == TopkTransformMethod.PAGED and isinstance(
            owners, torch.Tensor
        ):
            kwargs["topk_indices_offset_override"] = None
            kwargs["cu_seqlens_q"] = torch.ones(
                logits.shape[0], dtype=torch.int32, device=logits.device
            )
        return super().topk_transform(logits, topk, **kwargs)


class SailDeepseekSparseAttnBackend(DeepseekSparseAttnBackend):
    """DSA backend running on the SAIL FlashMLA build."""

    def get_indexer_metadata(self, layer_id, forward_batch):
        metadata = super().get_indexer_metadata(layer_id, forward_batch)
        return None if metadata is None else SailDSAIndexerMetadata(**vars(metadata))

    def _call_flash_mla_sparse_fwd(self, **kwargs):
        return flash_mla_sparse_fwd(**kwargs)

    def _call_flash_mla_with_kvcache(self, **kwargs):
        return flash_mla_with_kvcache(**kwargs)

    def _call_get_mla_metadata(self, **kwargs):
        return get_mla_metadata(**kwargs)

    def _compute_flashmla_metadata(
        self,
        cache_seqlens: torch.Tensor,
        seq_len_q: int,
        num_heads_q: Optional[int] = None,
    ):
        metadata = super()._compute_flashmla_metadata(
            cache_seqlens, seq_len_q, num_heads_q
        )
        return SailDSAFlashMLAMetadata(
            flashmla_metadata=metadata.flashmla_metadata,
            num_splits=metadata.num_splits,
        )

    def _precompute_replay_metadata(
        self,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_cpu: torch.Tensor,
        forward_mode: ForwardMode,
    ) -> PrecomputedMetadata:
        precomputed = super()._precompute_replay_metadata(
            bs, req_pool_indices, seq_lens, seq_lens_cpu, forward_mode
        )
        # The scheduler metadata is regenerated inside the graph on replay;
        # there are no tensors to share across the multi-step backends.
        precomputed.flashmla_metadata = None
        return precomputed

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch):
        # Reset the scheduler metadata before capture so that its lazy
        # initialization in the first kernel call is recorded into the graph.
        if self.dsa_decode_impl == "flashmla_kv":
            flashmla_metadata = self.forward_metadata.flashmla_metadata
            assert flashmla_metadata is not None
            assert flashmla_metadata.flashmla_metadata is not None
            flashmla_metadata.flashmla_metadata.have_initialized = False


class SailDeepseekSparseAttnMultiStepBackend(DeepseekSparseAttnMultiStepBackend):
    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
        seed_dsa_topk_from_draft_extend: bool = False,
    ):
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self._sink_pad_cache: dict[tuple[int, int], torch.Tensor] = {}
        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                SailDeepseekSparseAttnBackend(
                    model_runner,
                    speculative_step_id=i,
                    topk=self.topk,
                    speculative_num_steps=self.speculative_num_steps,
                    seed_dsa_topk_from_draft_extend=seed_dsa_topk_from_draft_extend,
                )
            )
