from __future__ import annotations

from sglang.srt.runtime_context import (
    get_buffer,
    get_disagg,
    get_exec,
    get_parallel,
    get_platform,
    get_schedule,
)

"""
Support attention backend for flashinfer MLA.
The flashinfer_mla_disable_ragged flag controls whether to use ragged prefill wrapper and defaults to be false.
When it's set to false, the backend uses BatchRagged and BatchMLAPaged wrapper for prefilling,
and uses BatchMLAPaged wrapper for decoding.
When it's set to true, all wrappers are BatchMLAPaged wrapper.
More details can be found in https://docs.flashinfer.ai/api/mla.html
"""

from dataclasses import dataclass
from functools import partial
from typing import TYPE_CHECKING, Callable, Optional, Union

import torch

from sglang.kernels.ops.attention.utils import assert_buffer_fits
from sglang.kernels.ops.speculative.cache_locs import generate_draft_decode_kv_indices
from sglang.srt.environ import envs
from sglang.srt.layers.attention.base_attn_backend import (
    AttentionBackend,
)
from sglang.srt.layers.dcp import (
    DecodeContextParallelMetadata,
    update_local_kv_lens_for_dcp,
)
from sglang.srt.layers.dcp.planner import plan_dcp_decode_metadata
from sglang.srt.layers.dp_attention import get_cuda_graph_max_batch_size
from sglang.srt.layers.radix_attention import AttentionType, RadixAttention
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.speculative.ragged_verify import RaggedVerifyLayout
from sglang.srt.speculative.spec_info import SpecInput, SpecInputType
from sglang.srt.speculative.spec_utils import (
    draft_kv_indices_buffer_width,
    draft_kv_indices_used_len,
)
from sglang.srt.utils import is_flashinfer_available, next_power_of_2

if TYPE_CHECKING:
    from sglang.srt.mem_cache.kv.alloc.iteration_ids import IterationIds
    from sglang.srt.model_executor.model_runner import ModelRunner

if envs.SGLANG_ENABLE_TORCH_COMPILE.get():
    import logging

    torch._logging.set_logs(dynamo=logging.ERROR)
    torch._dynamo.config.suppress_errors = True

if is_flashinfer_available():
    from flashinfer import (
        BatchMLAPagedAttentionWrapper,
        BatchPrefillWithRaggedKVCacheWrapper,
    )


@dataclass
class DecodeMetadata:
    decode_wrapper: BatchMLAPagedAttentionWrapper
    # Bounded FP8 KV read (see _Fp8KvRowReader). When set, the wrapper was
    # planned over compact row ids [0, len(kv_rows)) and forward_decode reads
    # pool rows ``kv_rows`` converted to the query dtype.
    kv_rows: Optional[torch.Tensor] = None


@dataclass
class PrefillMetadata:
    prefill_wrapper: BatchMLAPagedAttentionWrapper
    use_ragged: bool
    kv_rows: Optional[torch.Tensor] = None


# Reuse this workspace buffer across all flashinfer wrappers


class FlashInferMhaChunkKVRunner:
    def __init__(
        self, model_runner: ModelRunner, attn_backend: FlashInferMLAAttnBackend
    ):
        # Parse Constants
        self.num_local_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        self.v_head_dim = model_runner.model_config.v_head_dim
        self.data_type = model_runner.dtype
        self.q_data_type = model_runner.dtype

        # Buffers and wrappers
        self.qo_indptr = attn_backend.qo_indptr
        self.kv_indptr = attn_backend.kv_indptr
        self.workspace_buffer = attn_backend.workspace_buffer
        self.fmha_backend = attn_backend.fmha_backend
        self.causal = attn_backend.causal

        self.chunk_ragged_wrappers = []
        self.ragged_wrapper = attn_backend.prefill_wrapper_ragged

    def update_prefix_chunks(self, num_prefix_chunks: int):
        while num_prefix_chunks > len(self.chunk_ragged_wrappers):
            ragged_wrapper = BatchPrefillWithRaggedKVCacheWrapper(
                self.workspace_buffer, "NHD", backend=self.fmha_backend
            )
            self.chunk_ragged_wrappers.append(ragged_wrapper)

    def update_wrapper(
        self,
        forward_batch: ForwardBatch,
        disable_flashinfer_ragged: bool = False,
    ):
        assert forward_batch.num_prefix_chunks is not None
        num_prefix_chunks = forward_batch.num_prefix_chunks
        self.update_prefix_chunks(num_prefix_chunks)

        prefix_lens = forward_batch.extend_prefix_lens
        seq_lens = forward_batch.seq_lens

        bs = len(seq_lens)
        qo_indptr = self.qo_indptr
        qo_indptr[1 : bs + 1] = torch.cumsum(seq_lens - prefix_lens, dim=0)
        qo_indptr = qo_indptr[: bs + 1]

        for chunk_idx in range(forward_batch.num_prefix_chunks):
            # MHA for chunked prefix kv cache when running model with MLA
            assert forward_batch.prefix_chunk_idx is not None
            assert forward_batch.prefix_chunk_cu_seq_lens is not None
            assert forward_batch.prefix_chunk_max_seq_lens is not None

            kv_indptr = forward_batch.prefix_chunk_cu_seq_lens[chunk_idx]
            wrapper = self.chunk_ragged_wrappers[chunk_idx]
            wrapper.begin_forward(
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                num_qo_heads=self.num_local_heads,
                num_kv_heads=self.num_local_heads,
                head_dim_qk=self.qk_nope_head_dim + self.qk_rope_head_dim,
                head_dim_vo=self.v_head_dim,
                q_data_type=self.q_data_type,
                causal=False,
            )
        # ragged prefill
        if not disable_flashinfer_ragged:
            kv_indptr = (
                qo_indptr
                if not forward_batch.mha_one_shot
                else self.kv_indptr[: bs + 1]
            )
            self.ragged_wrapper.begin_forward(
                qo_indptr=qo_indptr,
                kv_indptr=kv_indptr,
                num_qo_heads=self.num_local_heads,
                num_kv_heads=self.num_local_heads,
                head_dim_qk=self.qk_nope_head_dim + self.qk_rope_head_dim,
                head_dim_vo=self.v_head_dim,
                q_data_type=self.q_data_type,
                causal=self.causal,
            )

    def forward(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
    ):
        logits_soft_cap = layer.logit_cap
        if forward_batch.attn_attend_prefix_cache:
            chunk_idx = forward_batch.prefix_chunk_idx
            assert chunk_idx >= 0
            wrapper = self.chunk_ragged_wrappers[chunk_idx]
            o = wrapper.forward_return_lse(
                q.view(-1, layer.tp_q_head_num, layer.head_dim),
                k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                v.view(-1, layer.tp_v_head_num, layer.v_head_dim).to(q.dtype),
                causal=False,
                sm_scale=layer.scaling,
                logits_soft_cap=logits_soft_cap,
            )
        else:
            forward = (
                self.ragged_wrapper.forward_return_lse
                if forward_batch.mha_return_lse
                else self.ragged_wrapper.forward
            )
            o = forward(
                q.view(-1, layer.tp_q_head_num, layer.head_dim),
                k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                v.view(-1, layer.tp_v_head_num, layer.v_head_dim).to(q.dtype),
                causal=layer.attn_type != AttentionType.ENCODER_ONLY,
                sm_scale=layer.scaling,
                logits_soft_cap=logits_soft_cap,
            )
        return o


def _planned_causal(model: torch.nn.Module) -> bool:
    causal = {
        module.attn_type != AttentionType.ENCODER_ONLY
        for module in model.modules()
        if isinstance(module, RadixAttention)
    }
    if len(causal) > 1:
        raise ValueError(
            "FlashInfer MLA plans one mask per batch, but the model mixes "
            "ENCODER_ONLY and causal attention layers."
        )
    return causal != {False}


class _Fp8KvRowReader:
    """Read only the referenced rows of an FP8 MLA KV pool as the query dtype.

    When the selected kernel requires matching query and KV dtypes, the
    previous fallback upcast the *whole* per-layer pool on every layer
    (``get_key_buffer(...).to(q.dtype)``), an O(pool) allocation that can OOM
    on large pools (sglang#35291). Instead:

    * eager paged extend / decode: plan over compact ids ``arange(n)`` and
      gather + convert only ``kv_indices`` (``n`` rows) per layer;
    * captured decode graphs: keep a persistent pool-indexed shadow and
      refresh only the referenced rows in place, with a fixed grid whose live
      count is read from ``kv_indptr`` on the device. Physical ids are
      retained, so captured plans stay valid on replay. (Breakable /
      piecewise prefill graphs run attention eagerly between captured
      segments and re-plan every step, so they take the compact path.)

    The conversion preserves the existing FP8 values and scaling.
    """

    def __init__(self, token_to_kv_pool):
        self.pool = token_to_kv_pool
        # Rows in one per-layer pool buffer (incl. the padded slot page).
        self.pool_rows = getattr(token_to_kv_pool, "size", 0) + getattr(
            token_to_kv_pool, "page_size", 0
        )
        self._shadow: Optional[torch.Tensor] = None
        self._arange: Optional[torch.Tensor] = None

    def use_compact(self, num_kv_ids: int) -> bool:
        """Compact only when the number of copied rows cannot exceed the pool.

        Shared radix prefixes can repeat a physical row across requests, so a
        compact copy is only guaranteed to be no larger than the pool when
        ``num_kv_ids <= pool_rows``; otherwise keep the previous behaviour.
        """
        return num_kv_ids <= self.pool_rows

    @staticmethod
    def enabled(token_to_kv_pool, q_dtype: torch.dtype) -> bool:
        dtype = getattr(token_to_kv_pool, "dtype", None)
        return (
            dtype is not None
            and dtype != q_dtype
            and dtype in (torch.float8_e4m3fn, torch.float8_e5m2)
        )

    def compact_ids(self, n: int, device) -> torch.Tensor:
        """``arange(n)`` view of a grow-only cached buffer (plan-time only)."""
        if self._arange is None or self._arange.numel() < n:
            self._arange = torch.arange(max(n, 1024), dtype=torch.int32, device=device)
        return self._arange[:n]

    def gather(
        self, layer_id: int, kv_rows: torch.Tensor, dtype: torch.dtype
    ) -> torch.Tensor:
        """Compact ``[len(kv_rows), 1, dim]`` copy of the referenced rows."""
        from sglang.kernels.ops.kvcache.mla_kv_gather import gather_mla_kv_rows

        return gather_mla_kv_rows(self.pool.get_key_buffer(layer_id), kv_rows, dtype)

    def refresh(
        self,
        layer_id: int,
        kv_indices: torch.Tensor,
        n_live: torch.Tensor,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        """Pool-indexed shadow with rows ``kv_indices[:n_live]`` refreshed.

        Captured decode plans retain pool indexing and stable buffer addresses.
        One shadow is shared by every layer. Each layer refreshes the rows it
        reads right before its own attention, so its footprint equals the
        single transient the old in-graph cast held;
        the per-step work drops from O(pool) to O(referenced rows).
        """
        from sglang.kernels.ops.kvcache.mla_kv_gather import refresh_mla_kv_shadow

        kv = self.pool.get_key_buffer(layer_id)
        if (
            self._shadow is None
            or self._shadow.shape != kv.shape
            or self._shadow.dtype != dtype
        ):
            self._shadow = torch.empty(kv.shape, dtype=dtype, device=kv.device)
        refresh_mla_kv_shadow(kv, self._shadow, kv_indices, n_live)
        return self._shadow


class FlashInferMLAAttnBackend(AttentionBackend):
    """Flashinfer attention kernels."""

    # kv_indptr/qo_indptr are preallocated at (padded max bs + 1), where the
    # padding only covers MLP-sync alignment; an extend batch can never carry
    # more seqs than the req pool.
    extend_dummy_seqs_capped_by_req_pool: bool = True

    # Verify metadata is ragged-layout aware via generate_attn_arg_prefill;
    # graphs key their wrappers by token tier (_verify_graph_key).
    supports_ragged_verify_graph: bool = True

    # Set by the trtllm/flashmla/cutedsl multi-step drafts; this class's own one
    # leaves it None, since it passes each step lengths that hold its drafts.
    speculative_step_id: Optional[int] = None

    def __init__(
        self,
        model_runner: ModelRunner,
        skip_prefill: bool = False,
        kv_indptr_buf: Optional[torch.Tensor] = None,
        q_indptr_decode_buf: Optional[torch.Tensor] = None,
        speculative_step_id: Optional[int] = None,
    ):
        super().__init__()

        # Parse constants
        self.device = model_runner.device
        self.skip_prefill = skip_prefill
        # The paged MLA wrappers fix the mask when they plan a batch.
        self.causal = _planned_causal(model_runner.model)
        self.speculative_step_id = speculative_step_id
        # Pool refs — captured at construction so they survive deletion of the
        # corresponding ForwardBatch fields.
        self.req_to_token_pool = model_runner.req_to_token_pool
        self.max_kv_len = self.req_to_token_pool.row_width
        self.token_to_kv_pool = model_runner.token_to_kv_pool
        self.runner_ids = model_runner.runner_ids
        self.enable_chunk_kv = (
            not skip_prefill
            and get_disagg().disaggregation_mode != "decode"
            and not get_schedule().disable_chunked_prefix_cache
            and not get_exec().kernel.flashinfer_mla_disable_ragged
        )
        self.page_size = model_runner.page_size
        # Bounded FP8 KV reads instead of a full-pool upcast (sglang#35291).
        self.fp8_kv_reader = (
            _Fp8KvRowReader(self.token_to_kv_pool)
            if _Fp8KvRowReader.enabled(self.token_to_kv_pool, model_runner.dtype)
            else None
        )

        # Allocate buffers
        # different from flashinfer zero_init_global_workspace_buffer
        self.workspace_buffer = get_buffer(
            "flashinfer_mla_workspace",
            lambda: torch.empty(
                envs.SGLANG_FLASHINFER_WORKSPACE_SIZE.get(),
                dtype=torch.uint8,
                device=model_runner.device,
            ),
        )

        # The eager / cuda-graph runners pad the request count to the
        # attn-tp (and cp) alignment under MLP sync (DP attention, DeepEP,
        # MegaMoE), so the dummy batch can exceed req_to_token_pool.size.
        max_bs = get_cuda_graph_max_batch_size(model_runner.req_to_token_pool.size)
        if kv_indptr_buf is None:
            self.kv_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )
        else:
            self.kv_indptr = kv_indptr_buf

        if not self.skip_prefill:
            self.qo_indptr = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device=model_runner.device
            )

        if q_indptr_decode_buf is None:
            self.q_indptr_decode = torch.arange(
                0, max_bs + 1, dtype=torch.int32, device=model_runner.device
            )
        else:
            self.q_indptr_decode = q_indptr_decode_buf

        if get_platform().is_sm100:
            self.fmha_backend = "cutlass"
        else:
            self.fmha_backend = "auto"

        self.prefill_wrapper_ragged = BatchPrefillWithRaggedKVCacheWrapper(
            self.workspace_buffer, "NHD", backend=self.fmha_backend
        )

        if not self.skip_prefill:
            self.prefill_wrapper_paged = BatchMLAPagedAttentionWrapper(
                self.workspace_buffer,
                backend="auto",
            )

            # FlashinferMLA backend uses mla wrapper for target verify
            self.prefill_wrapper_verify = BatchMLAPagedAttentionWrapper(
                self.workspace_buffer,
                backend="auto",
            )

        self.decode_wrapper = BatchMLAPagedAttentionWrapper(
            self.workspace_buffer, backend="auto"
        )

        # Create indices updater
        if not skip_prefill:
            self.indices_updater_prefill = FlashInferMLAIndicesUpdaterPrefill(
                model_runner, self
            )
            if self.enable_chunk_kv:
                self.mha_chunk_kv_cache = FlashInferMhaChunkKVRunner(model_runner, self)

        self.indices_updater_decode = FlashInferMLAIndicesUpdaterDecode(
            model_runner, self
        )

        # Other metadata
        self.forward_metadata: Union[PrefillMetadata, DecodeMetadata] = None
        self.decode_cuda_graph_metadata = {}
        self.prefill_cuda_graph_metadata = {}  # For verify

        # Pinned host buffers for the fast prefill path plan
        if not skip_prefill:
            self.fast_plan_qo_indptr_cpu = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self.fast_plan_kv_indptr_cpu = torch.zeros(
                (max_bs + 1,), dtype=torch.int32, device="cpu", pin_memory=True
            )
            self.fast_plan_kv_len_arr_cpu = torch.zeros(
                (max_bs,), dtype=torch.int32, device="cpu", pin_memory=True
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        bs = forward_batch.batch_size
        req_pool_indices = forward_batch.req_pool_indices
        seq_lens = forward_batch.seq_lens
        forward_mode = forward_batch.forward_mode
        # Idle ranks participate in collectives without prepared speculative CSR.
        spec_info = None if forward_mode.is_idle() else forward_batch.spec_info
        ragged_layout = forward_batch.ragged_verify_layout

        if in_capture:
            num_tokens = forward_batch.positions.numel()
            seq_lens_sum = seq_lens.sum().item()
            seq_lens_cpu = seq_lens.cpu()

            if forward_mode.is_decode_or_idle():
                # Graph variants of one batch size share the wrapper: replay
                # re-plans only this one, and every variant's kernels read it.
                decode_wrapper = self.decode_cuda_graph_metadata.get(bs)
                if decode_wrapper is None:
                    decode_wrapper = BatchMLAPagedAttentionWrapper(
                        self.workspace_buffer,
                        use_cuda_graph=True,
                        qo_indptr=self.cuda_graph_qo_indptr[: num_tokens + 1],
                        kv_indptr=self.cuda_graph_kv_indptr[: num_tokens + 1],
                        kv_indices=self.cuda_graph_kv_indices,
                        kv_len_arr=self.cuda_graph_kv_lens[:num_tokens],
                        backend="auto",
                    )
                    # Bootstrap the real plan once; later captures use the
                    # host-fed fast plan in _apply_cuda_graph_metadata below.
                    self.indices_updater_decode.update(
                        seq_lens,
                        seq_lens_sum,
                        decode_wrapper=decode_wrapper,
                        init_metadata_replay=False,
                        spec_info=spec_info,
                        req_pool_indices=req_pool_indices[:bs],
                        plan=forward_batch.iteration_ids,
                    )
                    self.decode_cuda_graph_metadata[bs] = decode_wrapper
                    decode_wrapper.plan = partial(fast_mla_decode_plan, decode_wrapper)
                self.forward_metadata = DecodeMetadata(decode_wrapper)
            elif forward_mode.is_target_verify():
                key = self._verify_graph_key(bs, ragged_layout)
                prefill_wrapper = self.prefill_cuda_graph_metadata.get(key)
                if prefill_wrapper is None:
                    prefill_wrapper = BatchMLAPagedAttentionWrapper(
                        self.workspace_buffer,
                        use_cuda_graph=True,
                        qo_indptr=self.cuda_graph_qo_indptr[: bs + 1],
                        kv_indptr=self.cuda_graph_kv_indptr[: bs + 1],
                        kv_indices=self.cuda_graph_kv_indices,
                        kv_len_arr=self.cuda_graph_kv_lens[:bs],
                        backend="auto",
                    )
                    self.prefill_cuda_graph_metadata[key] = prefill_wrapper
                self.forward_metadata = PrefillMetadata(prefill_wrapper, False)
            else:
                raise ValueError(f"Invalid mode: {forward_mode=}")

            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_sum=seq_lens_sum,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=seq_lens_cpu,
                in_capture=True,
                ragged_verify_layout=ragged_layout,
            )
            if forward_mode.is_target_verify() and (
                spec_info is None
                or spec_info.spec_input_type != SpecInputType.DFLASH_VERIFY
            ):
                # use sync-free fast_mla_prefill_plan for replay
                prefill_wrapper.plan = partial(fast_mla_prefill_plan, prefill_wrapper)
        else:
            self._apply_cuda_graph_metadata(
                plan=forward_batch.iteration_ids,
                bs=bs,
                req_pool_indices=req_pool_indices,
                seq_lens=seq_lens,
                seq_lens_sum=forward_batch.seq_lens_sum,
                forward_mode=forward_mode,
                spec_info=spec_info,
                seq_lens_cpu=forward_batch.seq_lens_cpu,
                ragged_verify_layout=ragged_layout,
            )

    def _draft_step_tokens(self, forward_mode: ForwardMode) -> int:
        """Tokens a draft step's decode reads past the committed prefix: the
        earlier steps' drafts and its own, which `draft_forward` writes but
        keeps out of `seq_lens`."""
        if self.speculative_step_id is None or not forward_mode.is_decode_or_idle():
            return 0
        return self.speculative_step_id + 1

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        if forward_batch.forward_mode.is_decode_or_idle():
            kv_rows = self.indices_updater_decode.update(
                forward_batch.seq_lens,
                forward_batch.seq_lens_sum,
                decode_wrapper=self.decode_wrapper,
                init_metadata_replay=False,
                spec_info=(
                    None
                    if forward_batch.forward_mode.is_idle()
                    else forward_batch.spec_info
                ),
                req_pool_indices=forward_batch.req_pool_indices,
                plan=forward_batch.iteration_ids,
                compact_fp8_kv=(
                    forward_batch.spec_info is None and not self.skip_prefill
                ),
            )
            self.forward_metadata = DecodeMetadata(self.decode_wrapper, kv_rows)
        elif forward_batch.forward_mode.is_target_verify():
            self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_sum,
                prefix_lens=None,
                prefill_wrapper_paged=self.prefill_wrapper_verify,
                use_ragged=False,
                spec_info=forward_batch.spec_info,
                plan=forward_batch.iteration_ids,
            )
            self.forward_metadata = PrefillMetadata(self.prefill_wrapper_verify, False)
        else:
            prefix_lens = forward_batch.extend_prefix_lens
            extend_no_prefix = not any(forward_batch.extend_prefix_lens_cpu)
            use_ragged = (
                not get_exec().kernel.flashinfer_mla_disable_ragged
                and extend_no_prefix
                # Captured prefill (tc_piecewise or breakable) must use paged
                # prefill: it stays compatible with prefix cache, and the ragged
                # wrapper rejects the absorbed-MLA head dims (qk=576, vo=512).
                and not is_in_tc_piecewise_cuda_graph()
                and not is_in_breakable_cuda_graph()
            )

            # build host indptr/len arrays for eager DRAFT_EXTEND_V2 fast plan path
            qo_indptr_cpu = kv_indptr_cpu = kv_len_arr_cpu = None
            spec_info = forward_batch.spec_info
            if (
                not use_ragged
                and forward_batch.forward_mode.is_draft_extend_v2()
                and forward_batch.seq_lens_cpu is not None
                and spec_info is not None
            ):
                ndt = spec_info.num_tokens_per_req
                bs = forward_batch.batch_size
                self.fast_plan_qo_indptr_cpu[: bs + 1] = torch.arange(
                    0, (bs + 1) * ndt, ndt, dtype=torch.int32
                )
                self.fast_plan_kv_len_arr_cpu[:bs] = forward_batch.seq_lens_cpu[:bs]
                self.fast_plan_kv_indptr_cpu[1 : bs + 1] = torch.cumsum(
                    self.fast_plan_kv_len_arr_cpu[:bs], dim=0
                )
                qo_indptr_cpu = self.fast_plan_qo_indptr_cpu[: bs + 1]
                kv_indptr_cpu = self.fast_plan_kv_indptr_cpu[: bs + 1]
                kv_len_arr_cpu = self.fast_plan_kv_len_arr_cpu[:bs]

            kv_rows = self.indices_updater_prefill.update(
                forward_batch.req_pool_indices,
                forward_batch.seq_lens,
                forward_batch.seq_lens_sum,
                prefix_lens,
                prefill_wrapper_paged=self.prefill_wrapper_paged,
                use_ragged=use_ragged,
                attn_dcp_metadata=forward_batch.attn_dcp_metadata,
                qo_indptr_cpu=qo_indptr_cpu,
                kv_indptr_cpu=kv_indptr_cpu,
                kv_len_arr_cpu=kv_len_arr_cpu,
                plan=forward_batch.iteration_ids,
                compact_fp8_kv=(
                    spec_info is None
                    and not forward_batch.forward_mode.is_draft_extend_v2()
                ),
            )
            self.forward_metadata = PrefillMetadata(
                self.prefill_wrapper_paged, use_ragged, kv_rows
            )

    def init_cuda_graph_state(
        self,
        max_bs: int,
        max_num_tokens: int,
        kv_indices_buf: Optional[torch.Tensor] = None,
    ):
        # Recapture replaces buffers; wrappers must bind to the new ones.
        self.decode_cuda_graph_metadata = {}
        self.prefill_cuda_graph_metadata = {}

        if kv_indices_buf is None:
            cuda_graph_kv_indices = torch.zeros(
                (max_bs * self.max_kv_len,),
                dtype=torch.int32,
                device="cuda",
            )
        else:
            cuda_graph_kv_indices = kv_indices_buf

        self.cuda_graph_kv_indices = cuda_graph_kv_indices
        self.cuda_graph_qo_indptr = self.q_indptr_decode.clone()
        self.cuda_graph_kv_indptr = self.kv_indptr.clone()
        self.cuda_graph_kv_lens = torch.ones(
            (max_bs,), dtype=torch.int32, device=self.device
        )

        # For fast decode plan in graph replaying
        self.cuda_graph_qo_indptr_cpu = self.cuda_graph_qo_indptr.to("cpu")
        self.cuda_graph_kv_indptr_cpu = self.cuda_graph_kv_indptr.to("cpu")
        self.fast_decode_kwargs = {
            "qo_indptr_cpu": self.cuda_graph_qo_indptr_cpu,
            "kv_indptr_cpu": self.cuda_graph_kv_indptr_cpu,
            "kv_indices": self.cuda_graph_kv_indices,
        }

    @staticmethod
    def _verify_graph_key(bs: int, ragged_layout: Optional[RaggedVerifyLayout]):
        """bs for uniform graphs; token tier for ragged (tiers share slot
        counts but each graph must replay its own recorded plan buffers)."""
        if ragged_layout is None:
            return bs
        return ("ragged", ragged_layout.graph_num_tokens)

    def _apply_cuda_graph_metadata(
        self,
        plan: IterationIds,
        bs: int,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        forward_mode: ForwardMode,
        spec_info: Optional[SpecInput],
        seq_lens_cpu: Optional[torch.Tensor],
        in_capture: bool = False,
        ragged_verify_layout: Optional[RaggedVerifyLayout] = None,
    ):
        """Shared capture+replay body for the cuda-graph init path.

        Public entry: :py:meth:`init_forward_metadata_out_graph`.
        """
        if forward_mode.is_decode_or_idle():
            assert seq_lens_cpu is not None
            kv_len_arr_cpu = seq_lens_cpu[:bs].to(torch.int32)
            update_local_kv_lens_for_dcp(kv_len_arr_cpu)
            self.cuda_graph_kv_indptr_cpu[1 : bs + 1] = torch.cumsum(
                kv_len_arr_cpu, dim=0
            )
            self.fast_decode_kwargs.update(
                {
                    "qo_indptr_cpu": self.cuda_graph_qo_indptr_cpu[: bs + 1],
                    "kv_indptr_cpu": self.cuda_graph_kv_indptr_cpu[: bs + 1],
                    "kv_len_arr_cpu": kv_len_arr_cpu,
                }
            )

            self.indices_updater_decode.update(
                seq_lens[:bs],
                seq_lens_sum,
                decode_wrapper=self.decode_cuda_graph_metadata[bs],
                init_metadata_replay=True,
                spec_info=spec_info,
                req_pool_indices=req_pool_indices[:bs],
                plan=plan,
                **self.fast_decode_kwargs,
            )
        elif forward_mode.is_target_verify():
            # build host indptr/len arrays for target-verify fast plan path
            assert seq_lens_cpu is not None and spec_info is not None, (
                "target-verify cuda-graph replay requires host-resident seq_lens_cpu"
            )
            ndt = spec_info.draft_token_num
            self.fast_plan_qo_indptr_cpu[: bs + 1] = torch.arange(
                0, (bs + 1) * ndt, ndt, dtype=torch.int32
            )
            self.fast_plan_kv_len_arr_cpu[:bs] = seq_lens_cpu[:bs] + ndt
            self.fast_plan_kv_indptr_cpu[1 : bs + 1] = torch.cumsum(
                self.fast_plan_kv_len_arr_cpu[:bs], dim=0
            )
            fast_verify_plan_kwargs = self._build_fast_verify_plan_kwargs(
                bs=bs,
                spec_info=spec_info,
                ragged_verify_layout=ragged_verify_layout,
                seq_lens_cpu=seq_lens_cpu,
                in_capture=in_capture,
            )
            use_generic_fast_plan = (
                spec_info.spec_input_type != SpecInputType.DFLASH_VERIFY
            )
            self.indices_updater_prefill.update(
                req_pool_indices[:bs],
                seq_lens[:bs],
                seq_lens_sum,
                prefix_lens=None,
                prefill_wrapper_paged=self.prefill_cuda_graph_metadata[
                    self._verify_graph_key(bs, ragged_verify_layout)
                ],
                use_ragged=False,
                spec_info=spec_info,
                fast_verify_plan_kwargs=fast_verify_plan_kwargs,
                qo_indptr_cpu=(
                    self.fast_plan_qo_indptr_cpu[: bs + 1]
                    if use_generic_fast_plan
                    else None
                ),
                kv_indptr_cpu=(
                    self.fast_plan_kv_indptr_cpu[: bs + 1]
                    if use_generic_fast_plan
                    else None
                ),
                kv_len_arr_cpu=(
                    self.fast_plan_kv_len_arr_cpu[:bs]
                    if use_generic_fast_plan
                    else None
                ),
                plan=plan,
            )
        else:
            raise ValueError(f"Invalid forward mode: {forward_mode=}")

    def _build_fast_verify_plan_kwargs(
        self,
        *,
        bs: int,
        spec_info: Optional[SpecInput],
        ragged_verify_layout: Optional[RaggedVerifyLayout],
        seq_lens_cpu: Optional[torch.Tensor],
        in_capture: bool,
    ) -> Optional[dict]:
        """Host-known plan inputs for the sync-free TARGET_VERIFY fast plan.

        Upstream ``BatchMLAPagedAttentionWrapper.plan`` issues three blocking
        ``.to("cpu")`` copies per call (qo_indptr / kv_indptr / kv_len_arr); on
        the graph-replay hot path each of those drains the whole GPU queue and
        stalls the scheduler CPU behind the in-flight draft graph. All three
        arrays are host-derivable, so we feed ``fast_mla_decode_plan`` directly.

        Returns None when the slow (device-fed) plan must run instead: at
        capture (the real plan() populates ``_cached_module`` and the wrapper's
        cuda-graph buffers), for non-DFLASH spec inputs, for ragged/compact
        verify layouts or custom masks, under DCP, or when seq_lens_cpu is
        unavailable.

        DFLASH invariant this relies on: the verify ForwardBatch carries
        seq_lens_cpu = prefix + draft_token_num (dspark_verify.run_non_compact
        and dflash_worker_v2 both add the verify window host-side before
        prepare_for_verify), which equals the device kv length that
        generate_attn_arg_prefill produces (seq_lens + draft_token_num). The
        reserved_seq_lens_cpu fallback (an upper bound, not the exact value) is
        only reachable when seq_lens_cpu is resolved as None, and this fast
        path requires flashinfer's needs_cpu_seq_lens=True resolve, so the
        exact value is always the one seen here.
        """
        if in_capture or seq_lens_cpu is None or spec_info is None:
            return None
        if spec_info.spec_input_type != SpecInputType.DFLASH_VERIFY:
            return None
        if ragged_verify_layout is not None or spec_info.custom_mask is not None:
            return None
        if get_parallel().dcp_enabled:
            return None
        draft_token_num = int(spec_info.draft_token_num)
        kv_len_arr_cpu = seq_lens_cpu[:bs].to(torch.int32)
        kv_indptr_cpu = torch.zeros(bs + 1, dtype=torch.int32)
        torch.cumsum(kv_len_arr_cpu, dim=0, out=kv_indptr_cpu[1:])
        qo_indptr_cpu = torch.arange(
            0, (bs + 1) * draft_token_num, draft_token_num, dtype=torch.int32
        )
        return {
            "qo_indptr_cpu": qo_indptr_cpu,
            "kv_indptr_cpu": kv_indptr_cpu,
            "kv_len_arr_cpu": kv_len_arr_cpu,
            "kv_indices_buf": self.cuda_graph_kv_indices,
        }

    def get_cuda_graph_seq_len_fill_value(self):
        return 1

    def _mla_kv_buffer(
        self,
        layer: RadixAttention,
        kv_rows: Optional[torch.Tensor],
        dtype: torch.dtype,
        graph_decode_bs: Optional[int] = None,
    ) -> torch.Tensor:
        """KV rows in ``dtype`` read by the current MLA plan for ``layer``.

        * Non-FP8 pool: the previous dtype conversion.
        * FP8 pool, compact plan (eager paged extend / eager decode, including
          paged extend replayed by breakable / piecewise prefill graphs):
          gather and convert only ``kv_rows``; the plan addresses them 0..n-1.
        * FP8 pool, captured decode graph (``graph_decode_bs`` set): refresh
          only the referenced rows of a persistent pool-indexed shadow. Row
          ids are read from ``cuda_graph_kv_indices`` and the live count from
          ``kv_indptr[bs]``; sglang rewrites both in place before every
          replay, so the captured refresh reads the current batch.
        * Anything else (target verify, draft decode/extend, DCP): unchanged.
        """
        reader = self.fp8_kv_reader
        if reader is None or dtype == reader.pool.dtype:
            return self.token_to_kv_pool.get_key_buffer(layer.layer_id).to(dtype)
        if kv_rows is not None:
            return reader.gather(layer.layer_id, kv_rows, dtype)
        if graph_decode_bs is not None:
            return reader.refresh(
                layer.layer_id,
                self.cuda_graph_kv_indices,
                self.kv_indptr[graph_decode_bs : graph_decode_bs + 1],
                dtype,
            )
        return self.token_to_kv_pool.get_key_buffer(layer.layer_id).to(dtype)

    def init_mha_chunk_metadata(
        self, forward_batch: ForwardBatch, disable_flashinfer_ragged: bool = False
    ):
        """Init the metadata for a forward pass."""
        self.mha_chunk_kv_cache.update_wrapper(forward_batch, disable_flashinfer_ragged)

    def forward_extend(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
    ):
        if forward_batch.attn_attend_prefix_cache is not None and any(
            forward_batch.extend_prefix_lens_cpu
        ):  # MHA Chunk
            assert self.enable_chunk_kv
            assert q_rope is None
            assert k_rope is None
            return self.mha_chunk_kv_cache.forward(q, k, v, layer, forward_batch)
        logits_soft_cap = layer.logit_cap
        prefill_wrapper_paged = self.forward_metadata.prefill_wrapper

        # Save kv cache
        if save_kv_cache and k is not None:
            assert v is not None
            if save_kv_cache:
                if k_rope is not None:
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer, KVWriteLoc.for_batch(forward_batch), k, k_rope
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer, KVWriteLoc.for_batch(forward_batch), k, v
                    )
        if q_rope is not None:
            q = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope = q_rope.view(
                -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
            )

        if self.forward_metadata.use_ragged:
            # ragged prefill
            if q_rope is not None:
                q = torch.cat([q, q_rope], dim=-1)
            qall = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            if k_rope is not None:
                k = torch.cat([k, k_rope], dim=-1)
            o = self.prefill_wrapper_ragged.forward(
                qall,
                k.view(-1, layer.tp_k_head_num, layer.head_dim).to(q.dtype),
                v.view(-1, layer.tp_k_head_num, layer.v_head_dim).to(q.dtype),
                causal=layer.attn_type != AttentionType.ENCODER_ONLY,
                sm_scale=layer.scaling,
                logits_soft_cap=logits_soft_cap,
            )
        else:
            # mla paged prefill
            if (
                forward_batch.attn_dcp_metadata is not None
                and forward_batch.attn_dcp_metadata.dcp_kv_buffer is not None
            ):
                k_buf = forward_batch.attn_dcp_metadata.dcp_kv_buffer.to(q.dtype)
            else:
                k_buf = self._mla_kv_buffer(
                    layer, getattr(self.forward_metadata, "kv_rows", None), q.dtype
                )
            if q_rope is None:
                qall = q.view(-1, layer.tp_q_head_num, layer.head_dim)
                q, q_rope = (
                    qall[:, :, : layer.v_head_dim],
                    qall[:, :, layer.v_head_dim :],
                )
            o = q.new_empty(q.shape)
            o = prefill_wrapper_paged.run(
                q,
                q_rope,
                k_buf[:, :, : layer.v_head_dim],
                k_buf[:, :, layer.v_head_dim :],
                out=o,
            )

        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)

    def forward_decode(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        v: torch.Tensor,
        layer: RadixAttention,
        forward_batch: ForwardBatch,
        save_kv_cache: bool = True,
        # For multi-head latent attention
        q_rope: Optional[torch.Tensor] = None,
        k_rope: Optional[torch.Tensor] = None,
    ):
        decode_wrapper = self.forward_metadata.decode_wrapper

        if k is not None:
            assert v is not None
            if save_kv_cache:
                if k_rope is not None:
                    self.kv_layers.layer(layer.layer_id).store_mla(
                        layer,
                        KVWriteLoc.for_batch(forward_batch),
                        k,
                        k_rope,
                    )
                else:
                    self.kv_layers.layer(layer.layer_id).store(
                        layer,
                        KVWriteLoc.for_batch(forward_batch),
                        k,
                        v,
                    )

        # Reshape inputs
        if q_rope is not None:
            q_nope = q.view(-1, layer.tp_q_head_num, layer.v_head_dim)
            q_rope = q_rope.view(
                -1, layer.tp_q_head_num, layer.head_dim - layer.v_head_dim
            )
        else:
            reshaped_q = q.view(-1, layer.tp_q_head_num, layer.head_dim)
            q_nope = reshaped_q[:, :, : layer.v_head_dim]
            q_rope = reshaped_q[:, :, layer.v_head_dim :]

        kv_rows = getattr(self.forward_metadata, "kv_rows", None)
        # Plain captured decode graph: wrappers live in decode_cuda_graph_metadata
        # and read sglang's capture-stable cuda_graph_kv_indices / kv_indptr.
        is_graph_decode = (
            kv_rows is None
            and self.fp8_kv_reader is not None
            and not self.skip_prefill
            and forward_batch.spec_info is None
            and not get_parallel().dcp_enabled
            and decode_wrapper
            is self.decode_cuda_graph_metadata.get(forward_batch.batch_size)
            and getattr(self, "cuda_graph_kv_indices", None) is not None
        )
        k_buffer = self._mla_kv_buffer(
            layer,
            kv_rows,
            q.dtype,
            graph_decode_bs=forward_batch.batch_size if is_graph_decode else None,
        )

        o = q_nope.new_empty(q_nope.shape)
        # for decode and dcp_world_size > 1, lse should be returned to compute final attn_out
        # Direct call to run without the wrapper
        o = decode_wrapper.run(
            q_nope,
            q_rope,
            k_buffer[:, :, : layer.v_head_dim],
            k_buffer[:, :, layer.v_head_dim :],
            out=o,
            # for decode forward_batch, each dcp rank computes total q and partial kv, thus, we need to return_lse for online softmax to get final attn_output
            return_lse=(
                forward_batch.forward_mode.is_decode() and get_parallel().dcp_enabled
            ),
        )
        if isinstance(o, tuple):
            out, lse = o
            out = out.view(-1, layer.tp_q_head_num * layer.v_head_dim)
            return (out, lse)
        return o.view(-1, layer.tp_q_head_num * layer.v_head_dim)


class FlashInferMLAIndicesUpdaterDecode:
    def __init__(self, model_runner: ModelRunner, attn_backend: AttentionBackend):
        # Parse Constants
        self.num_local_heads = (
            model_runner.model_config.num_attention_heads
            // get_parallel().attn_tp_size
            * get_parallel().attn_dcp_size
        )
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        self.scaling = model_runner.model_config.scaling
        self.data_type = model_runner.dtype
        self.attn_backend = attn_backend

        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.q_indptr = attn_backend.q_indptr_decode

    def update(
        self,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        decode_wrapper: BatchMLAPagedAttentionWrapper,
        init_metadata_replay: bool = False,
        spec_info: Optional[SpecInput] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
        compact_fp8_kv: bool = False,
        **fast_decode_kwargs,
    ) -> Optional[torch.Tensor]:
        return self.call_begin_forward(
            decode_wrapper,
            seq_lens,
            seq_lens_sum,
            self.q_indptr,
            self.kv_indptr,
            init_metadata_replay,
            spec_info,
            plan=plan,
            req_pool_indices=req_pool_indices,
            compact_fp8_kv=compact_fp8_kv,
            **fast_decode_kwargs,
        )

    def call_begin_forward(
        self,
        wrapper: BatchMLAPagedAttentionWrapper,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        q_indptr: torch.Tensor,
        kv_indptr: torch.Tensor,
        init_metadata_replay: bool = False,
        spec_info: Optional[SpecInput] = None,
        *,
        plan: IterationIds,
        req_pool_indices: torch.Tensor,
        compact_fp8_kv: bool = False,
        **fast_decode_kwargs,
    ) -> Optional[torch.Tensor]:
        """Plan ``wrapper``; return the physical KV rows when planned compactly.

        With ``compact_fp8_kv`` (eager decode on an FP8 pool) the wrapper is
        planned over ``arange(n)`` and the physical rows are returned so that
        forward_decode converts only those rows. Otherwise returns None.
        """
        bs = len(paged_kernel_lens)
        q_indptr = q_indptr[: bs + 1]
        kv_lens = paged_kernel_lens.to(torch.int32)
        sm_scale = self.scaling
        # Only active draft inputs supply prepared CSR.
        if spec_info is None or not spec_info.is_draft_input():
            kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]
            # On replay `kv_indices` IS the capture-stable buffer the captured
            # wrapper reads -- never rebind it. The builder fills only the
            # [:paged_kernel_lens_sum] prefix; the stale tail is unread.
            kv_indices = (
                torch.empty(paged_kernel_lens_sum, dtype=torch.int32, device="cuda")
                if not init_metadata_replay
                else fast_decode_kwargs["kv_indices"]
            )
            runner_ids = self.attn_backend.runner_ids
            is_translated = runner_ids.pack_read_stream(
                plan,
                req_pool_indices=req_pool_indices,
                seq_lens=paged_kernel_lens,
                indptr=kv_indptr,
                out=kv_indices,
            )

            # The stream above is deliberately VIRTUAL under DCP.
            n_kernel_ids = paged_kernel_lens_sum
            if get_parallel().dcp_enabled:
                n_kernel_ids = plan_dcp_decode_metadata(
                    kv_lens,
                    kv_indptr,
                    kv_indices,
                    init_metadata_replay,
                    fast_decode_kwargs,
                    bs,
                )
            # Written back IN PLACE: on cuda-graph replay `kv_indices` IS the
            # capture-stable buffer the captured wrapper reads, so rebinding the
            # local name would leave the graph on virtual ids. Only the prefix
            # just filled is translated; the stale tail never indexes v2p.
            if (
                not is_translated
                and n_kernel_ids > 0
                and runner_ids.needs_read_translate
            ):
                valid = kv_indices[:n_kernel_ids]
                valid.copy_(runner_ids.translate_dcp_read_ids(valid))
        else:
            kv_indptr, kv_indices = spec_info.kv_indptr, spec_info.kv_indices
            if not init_metadata_replay:
                # FlashInfer >= 0.7.0 rejects a plan whose kv_len_arr disagrees with
                # kv_indptr, and a draft branch spans its prefix plus one per step.
                # Replay plans through fast_mla_decode_plan, which skips that check.
                kv_lens = (kv_indptr[1:] - kv_indptr[:-1]).to(torch.int32)

        kv_rows = None
        reader = self.attn_backend.fp8_kv_reader
        if (
            compact_fp8_kv
            and reader is not None
            and spec_info is None
            and not init_metadata_replay
            and not get_parallel().dcp_enabled
            and reader.use_compact(kv_indices.numel())
        ):
            kv_rows = kv_indices
            kv_indices = reader.compact_ids(kv_rows.numel(), kv_rows.device)

        if not init_metadata_replay:
            wrapper.plan(
                q_indptr,
                kv_indptr,
                kv_indices,
                kv_lens,
                self.num_local_heads,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                1,
                False,
                sm_scale,
                self.data_type,
                self.data_type,
            )
        else:
            wrapper.plan(
                fast_decode_kwargs["qo_indptr_cpu"],
                fast_decode_kwargs["kv_indptr_cpu"],
                kv_indices,
                fast_decode_kwargs["kv_len_arr_cpu"],
                self.num_local_heads,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                1,
                False,
                sm_scale,
                self.data_type,
                self.data_type,
            )
        return kv_rows


class FlashInferMLAIndicesUpdaterPrefill:
    def __init__(self, model_runner: ModelRunner, attn_backend: AttentionBackend):
        # Parse Constants
        self.num_local_heads = (
            model_runner.model_config.num_attention_heads // get_parallel().attn_tp_size
        )
        self.kv_lora_rank = model_runner.model_config.kv_lora_rank
        self.qk_nope_head_dim = model_runner.model_config.qk_nope_head_dim
        self.qk_rope_head_dim = model_runner.model_config.qk_rope_head_dim
        self.v_head_dim = model_runner.model_config.v_head_dim
        self.scaling = model_runner.model_config.scaling
        self.data_type = model_runner.dtype
        self.q_data_type = model_runner.dtype
        self.attn_backend = attn_backend
        self.causal = attn_backend.causal

        # Buffers and wrappers
        self.kv_indptr = attn_backend.kv_indptr
        self.qo_indptr = attn_backend.qo_indptr
        self.prefill_wrapper_ragged = attn_backend.prefill_wrapper_ragged

    def update(
        self,
        req_pool_indices: torch.Tensor,
        seq_lens: torch.Tensor,
        seq_lens_sum: int,
        prefix_lens: torch.Tensor,
        prefill_wrapper_paged: BatchMLAPagedAttentionWrapper,
        use_ragged: bool,
        spec_info: Optional[SpecInput] = None,
        attn_dcp_metadata: Optional[DecodeContextParallelMetadata] = None,
        fast_verify_plan_kwargs: Optional[dict] = None,
        *,
        plan: IterationIds,
        qo_indptr_cpu: Optional[torch.Tensor] = None,
        kv_indptr_cpu: Optional[torch.Tensor] = None,
        kv_len_arr_cpu: Optional[torch.Tensor] = None,
        compact_fp8_kv: bool = False,
    ) -> Optional[torch.Tensor]:
        if use_ragged:
            paged_kernel_lens = prefix_lens
            paged_kernel_lens_sum = paged_kernel_lens.sum().item()
        else:
            paged_kernel_lens = seq_lens
            paged_kernel_lens_sum = seq_lens_sum

        return self.call_begin_forward(
            self.prefill_wrapper_ragged,
            prefill_wrapper_paged,
            req_pool_indices,
            paged_kernel_lens,
            paged_kernel_lens_sum,
            seq_lens,
            prefix_lens,
            self.kv_indptr,
            self.qo_indptr,
            use_ragged,
            spec_info,
            attn_dcp_metadata=attn_dcp_metadata,
            fast_verify_plan_kwargs=fast_verify_plan_kwargs,
            plan=plan,
            qo_indptr_cpu=qo_indptr_cpu,
            kv_indptr_cpu=kv_indptr_cpu,
            kv_len_arr_cpu=kv_len_arr_cpu,
            compact_fp8_kv=compact_fp8_kv,
        )

    def call_begin_forward(
        self,
        wrapper_ragged: BatchPrefillWithRaggedKVCacheWrapper,
        wrapper_paged: BatchMLAPagedAttentionWrapper,
        req_pool_indices: torch.Tensor,
        paged_kernel_lens: torch.Tensor,
        paged_kernel_lens_sum: int,
        seq_lens: torch.Tensor,
        prefix_lens: torch.Tensor,
        kv_indptr: torch.Tensor,
        qo_indptr: torch.Tensor,
        use_ragged: bool,
        spec_info: Optional[SpecInput] = None,
        attn_dcp_metadata: Optional[DecodeContextParallelMetadata] = None,
        fast_verify_plan_kwargs: Optional[dict] = None,
        *,
        plan: IterationIds,
        qo_indptr_cpu: Optional[torch.Tensor] = None,
        kv_indptr_cpu: Optional[torch.Tensor] = None,
        kv_len_arr_cpu: Optional[torch.Tensor] = None,
        compact_fp8_kv: bool = False,
    ) -> Optional[torch.Tensor]:
        """Plan the prefill wrappers; return physical KV rows when compact.

        ``compact_fp8_kv`` applies only to the paged (non-ragged, non-spec,
        non-DCP) prefill on an FP8 pool: the wrapper is planned over
        ``arange(n)`` and forward_extend converts only the returned rows.
        """
        bs = len(seq_lens)
        sm_scale = self.scaling
        kv_rows = None

        if spec_info is None:
            assert len(seq_lens) == len(req_pool_indices)
            kv_indptr[1 : bs + 1] = torch.cumsum(paged_kernel_lens, dim=0)
            kv_indptr = kv_indptr[: bs + 1]
            kv_indices = torch.empty(
                paged_kernel_lens_sum,
                dtype=torch.int32,
                device=req_pool_indices.device,
            )
            self.attn_backend.runner_ids.pack_read_stream(
                plan,
                req_pool_indices=req_pool_indices,
                seq_lens=paged_kernel_lens,
                indptr=kv_indptr,
                out=kv_indices,
            )
            qo_indptr[1 : bs + 1] = torch.cumsum(seq_lens - prefix_lens, dim=0)
            qo_indptr = qo_indptr[: bs + 1]
            custom_mask = None
        elif fast_verify_plan_kwargs is not None:
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices=req_pool_indices,
                    paged_kernel_lens=paged_kernel_lens,
                    paged_kernel_lens_sum=paged_kernel_lens_sum,
                    runner_ids=self.attn_backend.runner_ids,
                    plan=plan,
                    kv_indices_buf=fast_verify_plan_kwargs["kv_indices_buf"],
                )
            )
        else:
            assert isinstance(spec_info, SpecInput)
            # TODO: Support topk > 1 with custom mask
            kv_indices, kv_indptr, qo_indptr, custom_mask = (
                spec_info.generate_attn_arg_prefill(
                    req_pool_indices=req_pool_indices,
                    paged_kernel_lens=paged_kernel_lens,
                    paged_kernel_lens_sum=paged_kernel_lens_sum,
                    runner_ids=self.attn_backend.runner_ids,
                    plan=plan,
                )
            )

        if use_ragged:
            # ragged prefill
            wrapper_ragged.begin_forward(
                qo_indptr=qo_indptr,
                kv_indptr=qo_indptr,
                num_qo_heads=self.num_local_heads,
                num_kv_heads=self.num_local_heads,
                head_dim_qk=self.qk_nope_head_dim + self.qk_rope_head_dim,
                head_dim_vo=self.v_head_dim,
                q_data_type=self.q_data_type,
                causal=self.causal,
            )
        elif fast_verify_plan_kwargs is not None:
            fast_mla_decode_plan(
                wrapper_paged,
                fast_verify_plan_kwargs["qo_indptr_cpu"],
                fast_verify_plan_kwargs["kv_indptr_cpu"],
                kv_indices,
                fast_verify_plan_kwargs["kv_len_arr_cpu"],
                self.num_local_heads,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                1,
                self.causal,
                sm_scale,
                self.q_data_type,
                self.data_type,
            )
        else:
            # mla paged prefill
            if attn_dcp_metadata is not None:
                if attn_dcp_metadata.dcp_kv_indptr is not None:
                    kv_indptr = attn_dcp_metadata.dcp_kv_indptr
                if attn_dcp_metadata.dcp_kv_indices is not None:
                    kv_indices = attn_dcp_metadata.dcp_kv_indices
                # DCP splits kv across CP ranks; the host-side fast-plan arrays are
                # built from full seq_lens and don't match, so fall back to GPU.
                qo_indptr_cpu = kv_indptr_cpu = kv_len_arr_cpu = None

            plan_qo_indptr = qo_indptr if qo_indptr_cpu is None else qo_indptr_cpu
            plan_kv_indptr = kv_indptr if kv_indptr_cpu is None else kv_indptr_cpu
            plan_kv_len_arr = (
                kv_indptr[1:] - kv_indptr[:-1]
                if kv_len_arr_cpu is None
                else kv_len_arr_cpu
            )

            reader = self.attn_backend.fp8_kv_reader
            if (
                compact_fp8_kv
                and reader is not None
                and spec_info is None
                and attn_dcp_metadata is None
                and not get_parallel().dcp_enabled
                and reader.use_compact(kv_indices.numel())
            ):
                kv_rows = kv_indices
                kv_indices = reader.compact_ids(kv_rows.numel(), kv_rows.device)

            wrapper_paged.plan(
                plan_qo_indptr,
                plan_kv_indptr,
                kv_indices,
                plan_kv_len_arr,
                self.num_local_heads,
                self.kv_lora_rank,
                self.qk_rope_head_dim,
                1,
                self.causal,
                sm_scale,
                self.q_data_type,
                self.data_type,
            )
        return kv_rows


class FlashInferMLAMultiStepDraftBackend:
    """
    Wrap multiple flashinfer mla attention backends as one for multiple consecutive
    draft decoding steps.
    """

    def __init__(
        self,
        model_runner: ModelRunner,
        topk: int,
        speculative_num_steps: int,
    ):
        if topk > 1:
            raise ValueError(
                "Currently Flashinfer MLA only supports topk=1 for speculative decoding"
            )
        self.topk = topk
        self.speculative_num_steps = speculative_num_steps
        self.generate_draft_decode_kv_indices = generate_draft_decode_kv_indices

        max_bs = (
            get_cuda_graph_max_batch_size(model_runner.req_to_token_pool.size)
            * self.topk
        )
        self.kv_indptr = torch.zeros(
            (
                self.speculative_num_steps,
                max_bs + 1,
            ),
            dtype=torch.int32,
            device=model_runner.device,
        )
        self.q_indptr_decode = torch.arange(
            0, max_bs + 1, dtype=torch.int32, device=model_runner.device
        )

        self.attn_backends = []
        for i in range(self.speculative_num_steps - 1):
            self.attn_backends.append(
                FlashInferMLAAttnBackend(
                    model_runner,
                    skip_prefill=True,
                    kv_indptr_buf=self.kv_indptr[i],
                    q_indptr_decode_buf=self.q_indptr_decode,
                )
            )

        self.attn_backend_list = self.attn_backends
        self.forward_metadata = None

        # Cached variables for generate_draft_decode_kv_indices
        self.max_kv_len = self.attn_backends[0].max_kv_len
        self.page_size = get_schedule().page_size
        self.runner_ids = model_runner.runner_ids

    def common_template(
        self,
        forward_batch: ForwardBatch,
        kv_indices_buffer: torch.Tensor,
        call_fn: Callable,
        *,
        seq_lens_cpu: Optional[torch.Tensor] = None,
    ):
        num_seqs = forward_batch.batch_size
        bs = self.topk * num_seqs
        seq_lens_sum = forward_batch.seq_lens_sum

        required_kv_indices_len = draft_kv_indices_used_len(
            seq_lens_sum, self.topk, bs, self.speculative_num_steps
        )
        assert_buffer_fits(
            required_kv_indices_len,
            kv_indices_buffer.shape[1],
            "EAGLE draft kv_indices row (size max_bs * topk * req_to_token_row_width)",
            bs=bs,
            seq_lens_sum=seq_lens_sum,
        )

        src = self.runner_ids.read_source(
            forward_batch.iteration_ids,
            req_pool_indices=forward_batch.req_pool_indices,
            bs=num_seqs,
        )
        self.generate_draft_decode_kv_indices[
            (self.speculative_num_steps, num_seqs, self.topk)
        ](
            src.row_ids,
            src.ids,
            forward_batch.seq_lens,
            kv_indices_buffer,
            self.kv_indptr,
            forward_batch.positions,
            src.row_stride,
            kv_indices_buffer.shape[1],
            self.kv_indptr.shape[1],
            next_power_of_2(num_seqs),
            next_power_of_2(self.speculative_num_steps),
            next_power_of_2(bs),
            self.page_size,
            ENTRY_PAGE_SIZE=src.entry_page_size,
            v2p=src.v2p,
            TRANSLATE=src.v2p is not None,
        )

        assert forward_batch.spec_info is not None
        assert forward_batch.spec_info.is_draft_input()

        for i in range(self.speculative_num_steps - 1):
            indptr = self.kv_indptr[i, : bs + 1]
            indices = kv_indices_buffer[i][
                : draft_kv_indices_used_len(seq_lens_sum, self.topk, bs, i + 1)
            ]
            if get_parallel().dcp_enabled and not src.is_translated:
                # The speculative consumer expects kernel-ready CSR metadata,
                # just like ordinary decode after selecting this rank's tokens.
                lengths = (indptr[1:] - indptr[:-1]).to(torch.int32)
                fast_decode_kwargs = {}
                if seq_lens_cpu is not None:
                    # The index generator adds i + 1 tokens to each branch.
                    # Replay must size this rank's shard without device scalars.
                    local_lens_cpu = (
                        seq_lens_cpu[:num_seqs] + i + 1
                    ).repeat_interleave(self.topk)
                    update_local_kv_lens_for_dcp(local_lens_cpu)
                    local_lens_cpu.clamp_(min=0)
                    fast_decode_kwargs["kv_len_arr_cpu"] = local_lens_cpu
                local_count = plan_dcp_decode_metadata(
                    lengths,
                    indptr,
                    indices,
                    seq_lens_cpu is not None,
                    fast_decode_kwargs,
                    bs,
                )
                indices = indices[:local_count]
                indices.copy_(self.runner_ids.translate_dcp_read_ids(indices))
            forward_batch.spec_info.kv_indptr = indptr
            forward_batch.spec_info.kv_indices = indices
            call_fn(i, forward_batch)

    def init_forward_metadata(self, forward_batch: ForwardBatch):
        kv_indices_width = draft_kv_indices_buffer_width(
            forward_batch.batch_size, self.topk, self.max_kv_len
        )
        kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device="cuda",
        )

        def call_fn(i, forward_batch):
            forward_batch.spec_info.kv_indptr = (
                forward_batch.spec_info.kv_indptr.clone()
            )
            forward_batch.spec_info.kv_indices = (
                forward_batch.spec_info.kv_indices.clone()
            )
            self.attn_backends[i].init_forward_metadata(forward_batch)

        self.common_template(forward_batch, kv_indices, call_fn)

    def init_cuda_graph_state(self, max_bs: int, max_num_tokens: int):
        # Row holds topk per-branch sequences (generate_draft_decode_kv_indices), so
        # it needs the topk factor, matching the eager init_forward_metadata.
        kv_indices_width = draft_kv_indices_buffer_width(
            max_bs, self.topk, self.max_kv_len
        )
        self.cuda_graph_kv_indices = torch.zeros(
            (self.speculative_num_steps, kv_indices_width),
            dtype=torch.int32,
            device="cuda",
        )

        for i in range(self.speculative_num_steps - 1):
            self.attn_backends[i].init_cuda_graph_state(
                max_bs, max_num_tokens, kv_indices_buf=self.cuda_graph_kv_indices[i]
            )

    def init_forward_metadata_out_graph(
        self,
        forward_batch: ForwardBatch,
        in_capture: bool = False,
    ):
        from sglang.srt.model_executor.forward_batch_info import build_inner_fb_view

        inner_fb = build_inner_fb_view(
            forward_batch,
            bs=forward_batch.batch_size,
            forward_mode=ForwardMode.DECODE,
        )

        def call_fn(i, _forward_batch):
            # Each draft step reads the prefix plus its own proposed tokens.
            # Keep the replay planner's host lengths in the same token domain.
            # A step backend given its id adds them itself.
            step_tokens = (
                0 if self.attn_backends[i].speculative_step_id is not None else i + 1
            )
            inner_fb.seq_lens = forward_batch.seq_lens + step_tokens
            inner_fb.seq_lens_sum = (
                forward_batch.seq_lens_sum + forward_batch.batch_size * step_tokens
            )
            inner_fb.seq_lens_cpu = forward_batch.seq_lens_cpu + step_tokens
            self.attn_backends[i].init_forward_metadata_out_graph(
                inner_fb, in_capture=in_capture
            )

        self.common_template(
            forward_batch,
            self.cuda_graph_kv_indices,
            call_fn,
            seq_lens_cpu=forward_batch.seq_lens_cpu,
        )

    def init_forward_metadata_in_graph(self, forward_batch: ForwardBatch) -> None:
        for attn_backend in self.attn_backends:
            attn_backend.init_forward_metadata_in_graph(forward_batch)


def fast_mla_decode_plan(
    self,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_len_arr_cpu: torch.Tensor,
    num_heads: int,
    head_dim_ckv: int,
    head_dim_kpe: int,
    page_size: int,
    causal: bool,
    sm_scale: float,
    q_data_type: torch.dtype,
    kv_data_type: torch.dtype,
) -> None:
    """A faster version of BatchMLAPagedAttentionWrapper::plan,
    for skipping the stream synchronization in original plan function during
    cuda graph replaying.
    """
    self._causal = causal
    self._page_size = page_size
    self._sm_scale = sm_scale

    try:
        # Standard version with just the required arguments (no use_profiler)
        self._cached_module.plan(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._pin_memory_int_workspace_buffer,
            qo_indptr_cpu,
            kv_indptr_cpu,
            kv_len_arr_cpu,
            num_heads,
            head_dim_ckv,
            causal,
        )
    except Exception as e:
        raise RuntimeError(f"Error in alternate MLA plan: {e}")


def fast_mla_prefill_plan(
    self,
    qo_indptr_cpu: torch.Tensor,
    kv_indptr_cpu: torch.Tensor,
    kv_indices: torch.Tensor,
    kv_len_arr_cpu: torch.Tensor,
    num_heads: int,
    head_dim_ckv: int,
    head_dim_kpe: int,
    page_size: int,
    causal: bool,
    sm_scale: float,
    q_data_type: torch.dtype,
    kv_data_type: torch.dtype,
) -> None:
    """Sync-free BatchMLAPagedAttentionWrapper.plan for the target-verify CUDA
    graph replay. Like fast_mla_decode_plan it hands host-known qo/kv indptr +
    lengths straight to _cached_module.plan (no per-replay device-to-host copy).
    Decode's indices updater writes the cuda-graph buffers in place so its fast
    plan can skip them; verify metadata is freshly built each step, so refresh
    the bound buffers here exactly as stock plan()'s use_cuda_graph branch does
    (host->device / device->device, non-blocking).
    """
    self._causal = causal
    self._page_size = page_size
    self._sm_scale = sm_scale
    self._qo_indptr_buf.copy_(qo_indptr_cpu, non_blocking=True)
    self._kv_indptr_buf.copy_(kv_indptr_cpu, non_blocking=True)
    self._kv_indices_buf[: len(kv_indices)].copy_(kv_indices, non_blocking=True)
    self._kv_len_arr_buf.copy_(kv_len_arr_cpu, non_blocking=True)

    try:
        self._cached_module.plan(
            self._float_workspace_buffer,
            self._int_workspace_buffer,
            self._pin_memory_int_workspace_buffer,
            qo_indptr_cpu,
            kv_indptr_cpu,
            kv_len_arr_cpu,
            num_heads,
            head_dim_ckv,
            causal,
        )
    except Exception as e:
        raise RuntimeError(f"Error in alternate MLA prefill plan: {e}")
