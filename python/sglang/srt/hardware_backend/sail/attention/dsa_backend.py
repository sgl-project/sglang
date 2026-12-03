from __future__ import annotations

from dataclasses import replace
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

    @property
    def _flashmla_decode_compute_fp8(self):
        return (
            self.dsa_kv_cache_store_fp8
            or envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.get()
        )

    def _check_kpool_tail_backend(self, topk_indices, dsa_impl, phase):
        if dsa_impl in ("flashmla_sparse", "flashmla_kv"):
            return
        return super()._check_kpool_tail_backend(topk_indices, dsa_impl, phase)

    def _resolve_kpool_tail_backend(self, topk_indices, dsa_impl):
        # SAIL FlashMLA handles tails natively; CUDA SM must not redirect decode to FA3.
        if dsa_impl == "flashmla_sparse":
            return dsa_impl
        return super()._resolve_kpool_tail_backend(topk_indices, dsa_impl)

    def _build_kpool_paged_mqa_schedule_metadata(self):
        # SAIL uses weighted DeepGEMM with padded heads, bypassing the CUDA TileLang path.
        return True

    def _paged_mqa_schedule_metadata(self, context_lens):
        # The indexer owns dtype and real request owners; SAIL schedules are built at the weighted logits entry.
        return None

    def _refresh_paged_mqa_schedule_metadata(self, metadata, seqlens_32_2d):
        from sglang.kernels.ops.attention.dsa.sail.mqa_logits import (
            PagedMQAMetadata,
            paged_mqa_metadata,
        )

        schedule = metadata.paged_mqa_schedule_metadata
        if not isinstance(schedule, PagedMQAMetadata):
            return
        _, page, heads, dim, dtype, _ = schedule.config
        owners = metadata.token_to_batch_idx if schedule.indices is not None else None
        contexts = seqlens_32_2d.reshape(-1, 1)
        if contexts.shape[0] < schedule.config[0]:
            contexts = torch.nn.functional.pad(
                contexts, (0, 0, 0, schedule.config[0] - contexts.shape[0])
            )
        from sglang.srt.layers.deep_gemm_wrapper import configure_deep_gemm_num_sms

        sms = schedule.config[-1]
        with configure_deep_gemm_num_sms(sms):
            schedule.copy_(
                paged_mqa_metadata(contexts, page, heads, dim, dtype, owners)
            )

    def get_indexer_metadata(self, layer_id, forward_batch):
        metadata = super().get_indexer_metadata(layer_id, forward_batch)
        return None if metadata is None else SailDSAIndexerMetadata(**vars(metadata))

    def init_forward_metadata_replay_cuda_graph_from_precomputed(
        self, bs, precomputed, forward_mode
    ):
        return super().init_forward_metadata_replay_cuda_graph_from_precomputed(
            bs,
            replace(precomputed, flashmla_metadata=None),
            forward_mode,
        )

    @staticmethod
    def _sibling_replay_metadata_compatible(dst, src):
        from sglang.kernels.ops.attention.dsa.sail.mqa_logits import PagedMQAMetadata

        if not DeepseekSparseAttnBackend._sibling_replay_metadata_compatible(dst, src):
            return False
        schedules = [
            (dst.paged_mqa_schedule_metadata, src.paged_mqa_schedule_metadata),
            (
                dst.pooled_paged_mqa_schedule_metadata,
                src.pooled_paged_mqa_schedule_metadata,
            ),
        ]
        if dst.kpool_write_plan is not None:
            dst_plan, src_plan = dst.kpool_write_plan, src.kpool_write_plan
            # Buffer shapes fix the plan's batch size; do not restore the retired plan_bs field.
            if (
                dst_plan.req.shape != src_plan.req.shape
                or dst_plan.write_loc.shape != src_plan.write_loc.shape
                or dst_plan.num_draft_tokens != src_plan.num_draft_tokens
            ):
                return False
            schedules.append(
                (dst_plan.pool_schedule_metadata, src_plan.pool_schedule_metadata)
            )
        # Reject layout mismatches before writing base buffers so each backend can rebuild completely.
        return all(
            left is None
            or (isinstance(left, PagedMQAMetadata) and left.can_copy_from(right))
            for left, right in schedules
        )

    def _copy_replay_metadata_from_sibling(
        self, src_backend, bs, precomputed, forward_mode
    ):
        if self.dsa_decode_impl == "flashmla_kv" and forward_mode.is_decode_or_idle():
            precomputed = replace(precomputed, flashmla_metadata=None)
        return super()._copy_replay_metadata_from_sibling(
            src_backend, bs, precomputed, forward_mode
        )

    def dcp_gather_kv_cache(self, kv_cache, forward_batch, metadata):
        from sglang.srt.layers.attention.dsa.dsa_dcp_sharded import (
            dcp_gather_request_rows,
        )

        rows = kv_cache.view(-1, self.kv_cache_dim).view(torch.uint8)
        gathered = dcp_gather_request_rows(
            rows[metadata.dcp_local_kv_rows], forward_batch.seq_lens_cpu
        )
        padding = (-gathered.shape[0]) % self.physical_page_size
        if padding:
            gathered = torch.cat(
                (gathered, gathered.new_zeros(padding, gathered.shape[1]))
            )
        return gathered.view(kv_cache.dtype)

    def _gather_sparse_prefix_kv(self, kv_cache, page_table):
        if self.dsa_shards_index_k:
            # DCP gather already concatenates by request/token; allocator physical slots no longer apply.
            page_table = torch.arange(
                page_table.numel(), dtype=page_table.dtype, device=page_table.device
            )
        if not self.dsa_kv_cache_store_fp8:
            return kv_cache.view(-1, 1, self.kv_cache_dim).index_select(
                0, page_table.long()
            )
        return super()._gather_sparse_prefix_kv(kv_cache, page_table)

    def _forward_flashmla_sparse(
        self,
        q_all,
        kv_cache,
        v_head_dim,
        page_table_1,
        sm_scale,
        topk_length=None,
        attn_sink=None,
        allow_small_heads=False,
    ):
        heads = q_all.shape[1]
        padded_heads = (heads + 63) // 64 * 64
        if padded_heads != heads:
            # Ordinary DSA also has 48/96 heads; the vendor only requires padding to a multiple of 64.
            q_all = torch.nn.functional.pad(q_all, (0, 0, 0, padded_heads - heads))
            if attn_sink is not None:
                attn_sink = torch.nn.functional.pad(
                    attn_sink, (0, padded_heads - heads)
                )
        output = super()._forward_flashmla_sparse(
            q_all,
            kv_cache,
            v_head_dim,
            page_table_1,
            sm_scale,
            topk_length=topk_length,
            attn_sink=attn_sink,
            allow_small_heads=False,
        )
        return output[:, :heads]

    def _call_flash_mla_sparse_fwd(self, **kwargs):
        # KPool tails can break the vendor sparse kernel's 128-column alignment requirement.
        indices = kwargs["indices"]
        padding = (-indices.shape[-1]) % 128
        if padding:
            kwargs["indices"] = torch.nn.functional.pad(indices, (0, padding), value=-1)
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
        if num_heads_q is None:
            num_heads_q = self.flashmla_kv_num_q_heads
        scheduler, splits = get_mla_metadata(
            cache_seqlens=cache_seqlens,
            num_q_tokens_per_head_k=seq_len_q * num_heads_q,
            num_heads_k=1,
            num_heads_q=num_heads_q,
            is_fp8_kvcache=self._flashmla_decode_compute_fp8,
            topk=self.dsa_index_topk,
            topk_length=cache_seqlens if self.dsa_index_kpool > 1 else None,
        )
        return SailDSAFlashMLAMetadata(flashmla_metadata=scheduler, num_splits=splits)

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
            scheduler = flashmla_metadata.flashmla_metadata
            scheduler.have_initialized = False
            scheduler.tile_scheduler_metadata = None
            scheduler.num_splits = None

    def _forward_flashmla_kv(
        self,
        q_all,
        kv_cache,
        v_head_dim,
        sm_scale,
        layer,
        metadata,
        page_table_1,
        forward_batch,
        dcp_partial=False,
    ):
        from sglang.kernels.ops.quantization.dsa_quant_k_cache import quantize_k_cache
        from sglang.srt.layers.attention.dsa_backend import (
            _apply_q_row_plan,
            _flashmla_kv_padded_heads,
            _plan_live_rows,
            _restore_live_rows,
        )

        cache_seqlens = metadata.dsa_cache_seqlens_int32
        assert metadata.flashmla_metadata is not None
        heads = layer.tp_q_head_num
        target = _flashmla_kv_padded_heads(heads)
        prepadded = q_all.dim() == 3 and q_all.shape[1] == target
        q = q_all.view(-1, 1, target if prepadded else heads, layer.head_dim)
        if not prepadded and target != heads:
            padded = q.new_zeros(q.shape[0], 1, target, q.shape[-1])
            padded[:, :, :heads] = q
            q = padded
        cache = kv_cache.view(-1, self.physical_page_size, 1, self.kv_cache_dim)
        assert self.physical_page_size == 64
        if (
            envs.SGLANG_DSA_FLASHMLA_BACKEND_DECODE_COMPUTE_FP8.get()
            and not self.dsa_kv_cache_store_fp8
        ):
            cache = quantize_k_cache(
                cache, dv=v_head_dim, scale_ue8m0=self.kv_scale_ue8m0
            )
        topk_length = None
        if self.dsa_index_kpool > 1:
            assert (
                page_table_1.shape[-1] == self.dsa_index_topk + self.dsa_index_kpool - 1
            )
            topk_length = cache_seqlens[: page_table_1.shape[0]]
            padding = (-page_table_1.shape[-1]) % 64
            if padding:
                page_table_1 = torch.nn.functional.pad(
                    page_table_1, (0, padding), value=-1
                )
        else:
            assert page_table_1.shape[-1] == self.dsa_index_topk
        scheduler = metadata.flashmla_metadata.flashmla_metadata
        splits = metadata.flashmla_metadata.num_splits
        if dcp_partial:
            topk_length = metadata.dcp_topk_length
            if topk_length.shape[0] < page_table_1.shape[0]:
                topk_length = torch.nn.functional.pad(
                    topk_length, (0, page_table_1.shape[0] - topk_length.shape[0])
                )
            splits = None
        indices = page_table_1.unsqueeze(1)
        plan = None
        if not dcp_partial:
            plan = _plan_live_rows(q.shape[0], cache_seqlens.shape[0], forward_batch)
            q, indices = _apply_q_row_plan(plan, q, indices)
            if topk_length is not None:
                topk_length = topk_length[: plan.live_rows]
                if plan.meta_pad_rows:
                    topk_length = torch.nn.functional.pad(
                        topk_length, (0, plan.meta_pad_rows)
                    )
        output, lse = flash_mla_with_kvcache(
            q=q,
            k_cache=cache,
            cache_seqlens=cache_seqlens,
            head_dim_v=v_head_dim,
            tile_scheduler_metadata=scheduler,
            num_splits=splits,
            topk_length=topk_length,
            softmax_scale=sm_scale,
            indices=indices,
            block_table=torch.empty(
                (q.shape[0], 0), dtype=torch.int32, device=q.device
            ),
            is_fp8_kvcache=self._flashmla_decode_compute_fp8,
            kv_format=self.flashmla_kv_format,
        )
        if target != heads:
            output = output[:, :, :heads]
        if not dcp_partial:
            return _restore_live_rows(output, plan)
        return output.reshape(-1, heads, v_head_dim), lse.reshape(-1, lse.shape[1])[
            :, :heads
        ]


class SailDeepseekSparseAttnMultiStepBackend(DeepseekSparseAttnMultiStepBackend):
    def _init_forward_metadata_replay(self, forward_batch: ForwardBatch) -> None:
        from sglang.srt.model_executor.forward_mode import ForwardMode

        # Generic multi-backend copies update only base tensors, not SAIL weighted schedules.
        first = self.attn_backends[0]
        bs = forward_batch.batch_size
        mode = ForwardMode.DECODE
        if first.draft_decode_len:
            for backend in self.attn_backends:
                precomputed = backend._precompute_replay_metadata(
                    bs=bs,
                    req_pool_indices=forward_batch.req_pool_indices,
                    seq_lens=forward_batch.seq_lens,
                    seq_lens_cpu=forward_batch.seq_lens_cpu,
                    forward_mode=mode,
                )
                backend.init_forward_metadata_replay_cuda_graph_from_precomputed(
                    bs, precomputed, mode
                )
            return
        precomputed = first._precompute_replay_metadata(
            bs=bs,
            req_pool_indices=forward_batch.req_pool_indices,
            seq_lens=forward_batch.seq_lens,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
            forward_mode=mode,
        )
        first.init_forward_metadata_replay_cuda_graph_from_precomputed(
            bs, precomputed, mode
        )
        for backend in self.attn_backends[1:]:
            backend._copy_replay_metadata_from_sibling(first, bs, precomputed, mode)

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
