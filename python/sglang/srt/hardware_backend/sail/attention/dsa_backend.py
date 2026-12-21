from __future__ import annotations

import logging
from dataclasses import replace
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.configs.model_config import get_dsa_index_n_heads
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
from sglang.srt.layers.attention.dsa.kpool_plan import PoolSchedule
from sglang.srt.layers.attention.dsa.utils import (
    resolve_num_sms,
    resolve_paged_mqa_logits_metadata_fn,
)
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnBackend,
    DeepseekSparseAttnMultiStepBackend,
    DSAFlashMLAMetadata,
)
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.runtime_context import get_buffer, get_exec, get_schedule

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner


def _resolve_flashmla_kv_q_fn(forward_batch: ForwardBatch):
    if get_exec().kernel.dsa_decode_backend != "flashmla_kv":
        return None
    backend = get_attn_backend()
    if hasattr(backend, "full_attn_backend"):
        backend = backend.full_attn_backend
    if hasattr(backend, "_select_backend"):
        backend = backend._select_backend(forward_batch.forward_mode)
    if (
        not getattr(backend, "_flashmla_kv_pad_q_in_place", False)
        or getattr(backend, "_flashmla_kv_q_pad_graph", None) is None
    ):
        return None
    return getattr(backend, "_flashmla_kv_q", None)


def prepare_mla_q_on_alt_stream(
    module, forward_batch, q_nope, q_pe, w_kc, q_replicate_active
):
    if not q_replicate_active or module.rotary_emb is not None:
        return None
    flashmla_kv_q = _resolve_flashmla_kv_q_fn(forward_batch)
    if flashmla_kv_q is None:
        return None
    q_nope_out_alt = torch.bmm(q_nope.transpose(0, 1), w_kc).transpose(0, 1)
    q_all = flashmla_kv_q(q_nope_out_alt, q_pe)
    num_heads = q_nope_out_alt.shape[1]
    q_nope_out_alt = q_all[:, :num_heads, : module.kv_lora_rank]
    q_pe = q_all[:, :num_heads, module.kv_lora_rank :]
    return q_nope_out_alt, q_pe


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

    @staticmethod
    def _log_deepselect_result(result, logits, topk):
        logged = get_buffer("sail_dsa_deepselect_logged", set)
        marker = "hit" if result is not None else "unsupported wheel or layout"
        if marker in logged:
            return
        logged.add(marker)
        logger = logging.getLogger(__name__)
        if result is None:
            logger.warning("SGLANG_DSA_DEEPSELECT_DECODE skipped: %s", marker)
        else:
            logger.info(
                "DSA PAGED decode top-k served by SAIL deep_select (rows=%d cols=%d topk=%d)",
                logits.shape[0],
                logits.shape[1],
                topk,
            )

    def topk_transform(self, logits, topk, **kwargs):
        owners = kwargs.get("batch_idx_list")
        if (
            envs.SGLANG_DSA_DEEPSELECT_DECODE.get()
            and logits.dtype == torch.bfloat16
            and self.topk_transform_method == TopkTransformMethod.PAGED
            and self.topk_backend.is_sgl_kernel()
            and not self.topk_backend.should_use_topk_v2()
            and envs.SGLANG_DSA_FUSE_TOPK.get()
            and not self.force_unfused_topk
            and kwargs.get("ks") is None
            and isinstance(owners, torch.Tensor)
            and 0 < logits.shape[0] < 512
            and 0 < topk <= 4096
        ):
            from sglang.kernels.ops.attention.dsa.sail.topk import (
                topk_transform_paged_slots,
            )

            lengths = kwargs.get("ke_offset")
            if lengths is None:
                lengths = self.get_seqlens_expanded()
            result = topk_transform_paged_slots(
                logits,
                lengths.to(torch.int32),
                topk,
                self.get_page_table_1(),
                owners.to(torch.int32),
            )
            self._log_deepselect_result(result, logits, topk)
            if result is not None:
                return result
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

    _supports_paged_q8 = True
    _sail_q8_q_graph_buf: Optional[torch.Tensor] = None

    def __init__(self, model_runner: ModelRunner, *args, **kwargs):
        super().__init__(model_runner, *args, **kwargs)
        if self.dsa_index_kpool > 1:
            config = model_runner.model_config
            self.indexer_head_dim = config.index_head_dim
            self.num_indexer_heads = get_dsa_index_n_heads(config.hf_config)

    def _call_flash_attn_varlen_func(self, **kwargs):
        from sglang.srt.hardware_backend.sail.attention.flash_attention import (
            flash_attn_varlen_func,
        )

        return flash_attn_varlen_func(**kwargs)

    def _call_flash_attn_with_kvcache(self, **kwargs):
        from sglang.srt.hardware_backend.sail.attention.flash_attention import (
            flash_attn_with_kvcache,
        )

        return flash_attn_with_kvcache(**kwargs)

    def _validate_sparse_q8_backend(self):
        if "flashmla_sparse_q8" not in (self.dsa_prefill_impl, self.dsa_decode_impl):
            return super()._validate_sparse_q8_backend()
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            validate_sail_flashmla_sparse_q8,
        )

        validate_sail_flashmla_sparse_q8(
            prefill_impl=self.dsa_prefill_impl,
            decode_impl=self.dsa_decode_impl,
            kv_cache_dtype=self.kv_cache_dtype,
            kv_cache_store_fp8=self.dsa_kv_cache_store_fp8,
            kv_lora_rank=self.kv_lora_rank,
            qk_rope_head_dim=self.qk_rope_head_dim,
            device_capability=self.device_capability,
            dsa_index_topk=self.dsa_index_topk,
            dsa_index_kpool=self.dsa_index_kpool,
            replicated_dcp=self.attn_dcp_size > 1 and not self.dsa_shards_index_k,
            hisparse_enabled=self.hisparse_coordinator is not None,
            mixed_chunk_enabled=get_schedule().enable_mixed_chunk,
        )

    def init_cuda_graph_state(self, max_bs, max_num_tokens):
        super().init_cuda_graph_state(max_bs, max_num_tokens)
        if self.dsa_decode_impl == "flashmla_sparse_q8":
            self._sail_q8_q_graph_buf = torch.empty(
                (max_num_tokens, self.num_q_heads, self.kv_cache_dim),
                dtype=torch.float8_e4m3fn,
                device=self.device,
            )

    def set_dsa_prefill_impl(self, forward_batch: Optional[ForwardBatch] = None):
        super().set_dsa_prefill_impl(forward_batch)
        if (
            not self.use_mha
            and self.enable_auto_select_prefill_impl
            and self.dsa_kv_cache_store_fp8
        ):
            self.dsa_prefill_impl = "flashmla_sparse"

    def get_topk_transform_method(self, forward_mode=None):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        if (
            self.dsa_prefill_impl == "flashmla_sparse_q8"
            and self.kv_cache_dtype == torch.float8_e4m3fn
            and not self.dsa_kv_cache_store_fp8
            and not self.dsa_shards_index_k
            and forward_mode in (ForwardMode.EXTEND, ForwardMode.MIXED)
        ):
            return TopkTransformMethod.PAGED
        return super().get_topk_transform_method(forward_mode)

    def _forward_flashmla_sparse_q8kv8(
        self,
        q_nope: torch.Tensor,
        q_rope: torch.Tensor,
        kv_bf16: Optional[torch.Tensor],
        v_head_dim: int,
        page_table_1: torch.Tensor,
        sm_scale: float,
        paged_kv_cache: Optional[torch.Tensor] = None,
        page_table_1_flattened: Optional[torch.Tensor] = None,
        layer_id: Optional[int] = None,
        kv_k: Optional[torch.Tensor] = None,
        kv_k_rope: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if self.dsa_shards_index_k and paged_kv_cache is not None:
            assert page_table_1_flattened is not None
            page_table_1_flattened = torch.arange(
                page_table_1_flattened.numel(),
                dtype=page_table_1_flattened.dtype,
                device=page_table_1_flattened.device,
            )
        return super()._forward_flashmla_sparse_q8kv8(
            q_nope=q_nope,
            q_rope=q_rope,
            kv_bf16=kv_bf16,
            v_head_dim=v_head_dim,
            page_table_1=page_table_1,
            sm_scale=sm_scale,
            paged_kv_cache=paged_kv_cache,
            page_table_1_flattened=page_table_1_flattened,
            layer_id=layer_id,
            kv_k=kv_k,
            kv_k_rope=kv_k_rope,
        )

    def _call_flashmla_sparse_q8kv8_fwd(self, **kwargs):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            flash_mla_sparse_quantized_fwd,
        )

        for name in ("q_scale", "kv_scale", "max_logits", "lse"):
            kwargs.pop(name, None)
        return flash_mla_sparse_quantized_fwd(**kwargs, compute_aux=False)

    def _forward_flashmla_sparse_q8_paged(
        self,
        q_all,
        kv_cache,
        page_table_1,
        sm_scale,
        v_head_dim,
        metadata,
        phase,
        dcp_partial=False,
    ):
        from sglang.srt.hardware_backend.sail.attention.flash_mla import (
            forward_sail_flashmla_sparse_q8_decode,
            forward_sail_flashmla_sparse_q8_prefill,
        )

        if dcp_partial:
            topk_length = metadata.dcp_topk_length
            assert topk_length is not None
            padding = page_table_1.shape[0] - topk_length.shape[0]
            if padding > 0:
                topk_length = torch.nn.functional.pad(topk_length, (0, padding))
        else:
            rows = q_all.shape[0]
            seqlens = metadata.dsa_cache_seqlens_int32
            topk_length = (
                seqlens[:rows]
                if seqlens is not None and seqlens.shape[0] >= rows
                else None
            )
        kwargs = dict(
            q_all=q_all,
            kv_cache=kv_cache,
            page_table_1=page_table_1,
            kv_dim=self.kv_lora_rank + self.qk_rope_head_dim,
            sm_scale=sm_scale,
            v_head_dim=v_head_dim,
            topk_length=topk_length,
        )
        if phase == "decode":
            return forward_sail_flashmla_sparse_q8_decode(
                **kwargs,
                q_graph_buf=self._sail_q8_q_graph_buf,
                dcp_partial=dcp_partial,
            )
        return forward_sail_flashmla_sparse_q8_prefill(**kwargs)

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

    def _pool_schedule_builder(
        self, lengths: torch.Tensor, previous: Optional[PoolSchedule]
    ) -> PoolSchedule:
        if previous is not None:
            from sglang.srt.hardware_backend.sail.attention import (
                refresh_pooled_mqa_schedule,
            )

            refreshed = refresh_pooled_mqa_schedule(lengths, previous)
            if refreshed is not None:
                return refreshed
        return self._build_paged_mqa_schedule_metadata(
            lengths.contiguous().view(-1, 1).clamp(min=1)
        )

    def _paged_mqa_schedule_metadata_extra(self) -> tuple[int, int, int, torch.dtype]:
        # Use the format resolved by SailIndexKeyCache, including through a
        # hybrid wrapper. Pooled keys ignore the single-pool BF16 preference.
        pool = getattr(self.token_to_kv_pool, "full_kv_pool", self.token_to_kv_pool)
        q_dtype = getattr(pool, "index_k_dtype", None)
        if q_dtype is None:
            if self.dsa_index_kpool == 1 and envs.SGLANG_SAIL_BF16_INDEXER.get():
                q_dtype = torch.bfloat16
            elif (
                self.device_capability < (8, 9) or self.token_to_kv_pool.use_fp4_indexer
            ):
                q_dtype = torch.int8
            else:
                q_dtype = torch.float8_e4m3fn
        return (1, self.num_indexer_heads, self.indexer_head_dim, q_dtype)

    def _build_paged_mqa_schedule_metadata(
        self,
        seqlens_32_2d: torch.Tensor,
    ) -> PoolSchedule:
        extra = {}
        if not envs.SGLANG_FP8_PAGED_MQA_LOGITS_TORCH.get():
            # Weighted SAIL logits use one query per row; next_n > 1 is AVG-only.
            seqlens_32_2d = seqlens_32_2d.contiguous().view(-1, 1)
            extra["metadata_extra"] = self._paged_mqa_schedule_metadata_extra()
            if self.token_to_kv_pool.use_fp4_indexer:
                # Distinct request labels disable reuse safely for expanded rows.
                extra["indices"] = torch.arange(
                    seqlens_32_2d.shape[0],
                    device=seqlens_32_2d.device,
                    dtype=torch.int32,
                )
        return resolve_paged_mqa_logits_metadata_fn()(
            seqlens_32_2d, 64, resolve_num_sms(), **extra
        )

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
            # The shared check compares plan_bs. Also verify physical buffer shapes.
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
        from sglang.kernels.ops.kvcache.sail.dsa import (
            dequantize_k_cache_paged_dsa_dispatch,
        )

        return dequantize_k_cache_paged_dsa_dispatch(kv_cache, page_table)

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
