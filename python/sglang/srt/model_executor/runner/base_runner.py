# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Base class shared by EagerRunner and BaseCudaGraphRunner."""

from __future__ import annotations

import inspect
import logging
import math
import time
from abc import ABC, abstractmethod
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, Optional, Tuple

import torch

from sglang.srt.arg_groups.cuda_graph_hook import (
    generate_prefill_cuda_graph_batch_sizes,
)
from sglang.srt.batch_overlap.two_batch_overlap import TboCudaGraphRunnerPlugin
from sglang.srt.compilation.torch_compile_decoration import set_torch_compile_config
from sglang.srt.configs.hybrid_arch import hybrid_gdn_config
from sglang.srt.environ import envs
from sglang.srt.kernel_plugins.nvidia.binding import prepare_megakernel
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.cp.padding import get_cp_padding_align_size
from sglang.srt.layers.dp_attention import (
    DpPaddingMode,
    dp_capacity_for,
    require_attn_tp_gather,
    require_gathered_buffer,
    require_mlp_sync,
    require_mlp_tp_gather,
    set_dp_buffer_len,
    set_is_extend_in_batch,
)
from sglang.srt.live_update.lifecycle import Stage, mark_stage
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import (
    ForwardBatch,
    NgramEmbeddingInfo,
    PPProxyTensors,
    enable_num_token_non_padded,
    get_server_return_hidden_states_mode,
)
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.model_runner_components.capture_state import (
    prepare_capture_state,
)
from sglang.srt.model_executor.runner.flashinfer_autotune import (
    attach_flashinfer_managed_autotune_cache,
    autotune_dummy_run_ctx,
    is_solo_elastic_ep_joiner_warmup,
    maybe_flashinfer_autotune_extend,
    maybe_load_flashinfer_autotune_cache,
    run_flashinfer_autotune_forward,
    should_run_flashinfer_tuning_pass,
)
from sglang.srt.multimodal.vision_warmup import warmup_vision_encoder
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_flags,
    get_forward,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)
from sglang.srt.speculative.spec_info import create_dummy_verify_input
from sglang.srt.utils import ceil_align, empty_context, log_info_on_rank0

if TYPE_CHECKING:
    from sglang.srt.model_executor.graph_memory_usage import GraphCaptureUsage
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def _allocate_decode_buffers(
    *,
    device: torch.device,
    max_bs: int,
    max_num_token: int,
    hidden_size: int,
    vocab_size: int,
    dtype: torch.dtype,
    is_encoder_decoder: bool,
    require_mlp_tp_gather: bool,
    seq_len_fill_value: int,
    encoder_len_fill_value: int,
    num_tokens_per_req: int,
    cache_loc_dtype: torch.dtype,
    enable_mamba_track: bool,
    ne_token_table: Optional[torch.Tensor] = None,
    hc_hidden_size: Optional[int] = None,
    pp_proxy_topk_size: Optional[int] = None,
    pp_proxy_residual_num_blocks: Optional[int] = None,
    allocate_logits_buffer: bool = True,
    allocate_custom_mask: bool = True,
    allocate_input_embeds: bool = True,
    allocate_pp_proxy_tensors: bool = True,
) -> SimpleNamespace:
    """Allocate the FB-shared decode buffers."""
    parallel = get_parallel()
    with torch.device(device):
        input_ids = torch.zeros((max_num_token,), dtype=torch.int64)
        input_embeds = (
            torch.zeros((max_num_token, hidden_size), dtype=dtype)
            if allocate_input_embeds
            else None
        )
        req_pool_indices = torch.zeros((max_bs,), dtype=torch.int64)
        seq_lens = torch.full((max_bs,), seq_len_fill_value, dtype=torch.int64)
        out_cache_loc = torch.zeros((max_num_token,), dtype=cache_loc_dtype)
        positions = torch.zeros((max_num_token,), dtype=torch.int64)
        mrope_positions = torch.zeros((3, max_num_token), dtype=torch.int64)
        # Refreshed at replay only under expert parallelism.
        num_token_non_padded = (
            torch.zeros((1,), dtype=torch.int32)
            if enable_num_token_non_padded()
            else None
        )
        custom_mask = (
            torch.ones(
                (max_bs * seq_len_fill_value + max_num_token) * num_tokens_per_req,
                dtype=torch.bool,
            )
            if allocate_custom_mask
            else None
        )
        # (max_num_token, vocab) fp32 is large (>10GB at 16k tokens); callers
        # whose dummy runs never touch logits (run_lm_head=False autotune) opt out.
        next_token_logits_buffer = (
            torch.zeros(
                (max_num_token, vocab_size),
                dtype=torch.float,
            )
            if allocate_logits_buffer
            else None
        )
        mamba_track_indices = (
            torch.zeros((max_bs,), dtype=torch.int64) if enable_mamba_track else None
        )
        mamba_track_mask = (
            torch.zeros((max_bs,), dtype=torch.bool) if enable_mamba_track else None
        )

        if parallel.pp_size > 1 and allocate_pp_proxy_tensors:
            # mHC (e.g. DSV4) flattens residual into hidden_states (size = hc_hidden_size).
            is_mhc = hc_hidden_size is not None
            hs = hc_hidden_size if is_mhc else hidden_size
            # Sized in tokens, not requests: under speculative decoding the
            # verify forward carries num_tokens_per_req tokens per request and
            # _dummy_run slices these buffers to num_tokens (same as
            # topk_indices below). Identical for plain decode where
            # num_tokens_per_req == 1.
            pp_proxy_tensors = {
                "hidden_states": torch.zeros((max_num_token, hs), dtype=dtype),
            }
            if pp_proxy_residual_num_blocks is not None:
                # Only Kimi K3 supplies num_blocks: its attention-residual bank
                # is token-major [T, blocks, H] and takes the residual's place.
                pp_proxy_tensors["attn_res_bank"] = torch.zeros(
                    (max_num_token, pp_proxy_residual_num_blocks, hidden_size),
                    dtype=dtype,
                )
            elif not is_mhc:
                pp_proxy_tensors["residual"] = torch.zeros(
                    (max_num_token, hidden_size), dtype=dtype
                )
            if pp_proxy_topk_size is not None:
                pp_proxy_tensors["topk_indices"] = torch.zeros(
                    (max_num_token, pp_proxy_topk_size), dtype=torch.int32
                )
        else:
            pp_proxy_tensors = None

        if is_encoder_decoder:
            encoder_lens = torch.full(
                (max_bs,), encoder_len_fill_value, dtype=torch.int32
            )
        else:
            encoder_lens = None

        if require_mlp_tp_gather:
            global_num_tokens_gpu = torch.zeros(
                (dp_capacity_for(parallel.num_dp_ranks),), dtype=torch.int32
            )
            global_num_tokens_for_logprob_gpu = torch.zeros(
                (dp_capacity_for(parallel.num_dp_ranks),), dtype=torch.int32
            )
        else:
            global_num_tokens_gpu = torch.zeros((1,), dtype=torch.int32)
            global_num_tokens_for_logprob_gpu = torch.zeros((1,), dtype=torch.int32)

        ngram_embedding_info = (
            NgramEmbeddingInfo(
                token_table=ne_token_table,
                column_starts=torch.zeros([max_bs], dtype=torch.int32),
                req_lens=torch.ones([max_bs], dtype=torch.int32),
                out_column_starts=torch.zeros([max_bs], dtype=torch.int32),
                out_req_lens=torch.ones([max_bs], dtype=torch.int32),
                skip_token_table_update=torch.zeros([max_bs], dtype=torch.bool),
            )
            if ne_token_table is not None
            else None
        )

        if envs.SGLANG_KV_CANARY_ENABLE_TOKEN_ORACLE.get():
            rids_int = torch.zeros((max_bs,), dtype=torch.int64)
            bootstrap_room_ids_int = torch.full((max_bs,), -1, dtype=torch.int64)
        else:
            rids_int = None
            bootstrap_room_ids_int = None

    seq_lens_cpu = torch.full(
        (max_bs,),
        seq_len_fill_value,
        dtype=torch.int64,
        device="cpu",
    )

    return SimpleNamespace(
        input_ids=input_ids,
        input_embeds=input_embeds,
        ragged_verify_layout=None,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        seq_lens_cpu=seq_lens_cpu,
        out_cache_loc=out_cache_loc,
        positions=positions,
        mrope_positions=mrope_positions,
        num_token_non_padded=num_token_non_padded,
        custom_mask=custom_mask,
        next_token_logits_buffer=next_token_logits_buffer,
        mamba_track_indices=mamba_track_indices,
        mamba_track_mask=mamba_track_mask,
        encoder_lens=encoder_lens,
        global_num_tokens_gpu=global_num_tokens_gpu,
        global_num_tokens_for_logprob_gpu=global_num_tokens_for_logprob_gpu,
        pp_proxy_tensors=pp_proxy_tensors,
        ngram_embedding_info=ngram_embedding_info,
        rids_int=rids_int,
        bootstrap_room_ids_int=bootstrap_room_ids_int,
    )


class BaseRunner(ABC):
    capture_usage: Optional[GraphCaptureUsage] = None

    def __init__(self, model_runner: ModelRunner) -> None:
        self.model_runner = model_runner
        self.device = model_runner.device
        self.device_module = torch.get_device_module(self.device)
        # elastic-EP scale-up widens num_dp_ranks on the published config
        self.num_dp_ranks = get_parallel().num_dp_ranks
        self.pp_size = get_parallel().pp_size
        self.return_hidden_states_mode = (
            CaptureHiddenMode.NULL
            if model_runner.is_draft_worker
            else get_server_return_hidden_states_mode()
        )
        self.attn_tp_size = get_parallel().attn_tp_size
        self.tbo_plugin = TboCudaGraphRunnerPlugin()

    def model_context(self):
        """Select the per-model values of the model this runner executes."""
        return self.model_runner.model_context()

    def warmup(self) -> None:
        with self.model_context():
            self._warmup()

    @mark_stage(Stage.WORKER_STATE)
    def _warmup(self) -> None:
        """Run kernel warmup + autotune once, gated by mr._kernel_warmed_up."""
        mr = self.model_runner
        if getattr(mr, "_kernel_warmed_up", False):
            return
        mr._kernel_warmed_up = True

        if mr.device != "cuda":
            return

        # First, so that everything below tunes into the store serving reads.
        attach_flashinfer_managed_autotune_cache(mr)

        self._pre_initialize_flashinfer_allreduce_workspace()
        self._pre_initialize_fi_a2a_workspace()
        self._pre_initialize_dcp_push_combine()
        self._pre_initialize_pcie_ipc_workspace()
        self._prepare_capture_state()

        # Model-owned communication resources may depend on the resolved
        # request pool and must be compiled/allocated before graph capture.
        prepare_model_resources = getattr(
            mr.model, "prepare_before_cuda_graph_capture", None
        )
        if prepare_model_resources is not None:
            prepare_model_resources(mr)
        prepare_megakernel(mr)
        self._finalize_symm_workspaces()

        if hybrid_gdn_config(mr.model_config) is not None:
            from sglang.srt.layers.attention.linear.gdn_backend import (
                prewarm_gdn_prefill_kernels,
            )

            prewarm_gdn_prefill_kernels(attn_backend=mr.attn_backend, model=mr.model)

        if should_run_flashinfer_tuning_pass(self.model_runner):
            buffers, batch_size = self._autotune_buffers()
            assert buffers is not None, (
                "_autotune_buffers() must return a reusable buffer set for autotune"
            )
            self._flashinfer_autotune(buffers=buffers, batch_size=batch_size)
            del buffers
            maybe_flashinfer_autotune_extend(
                self, decode_num_tokens=self._decode_autotune_num_tokens(batch_size)
            )
        elif is_solo_elastic_ep_joiner_warmup(self.model_runner):
            maybe_load_flashinfer_autotune_cache(self.model_runner)

        if self.pp_size > 1:
            self._warmup_pp_kernels()
        self._warmup_vision_encoder()
        self._warmup_mongrelkv_and_prefix_prefill()

    def _warmup_pp_kernels(self) -> None:
        from sglang.srt.layers.logits_processor import autotune_dummy_run_mode

        mr = self.model_runner
        disagg = get_disagg().disaggregation_mode
        align = get_cp_padding_align_size()
        if require_mlp_sync():
            align = math.lcm(align, self.attn_tp_size)

        runs = []
        warmup_deep_gemm = (
            envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.get()
            and deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
            and not mr.spec_algorithm.is_speculative()
        )
        if warmup_deep_gemm:
            # Cover DeepGEMM split counts down to one split at 64 rows per SM.
            sms = torch.cuda.get_device_properties(self.device).multi_processor_count
            sizes = (1, 128, max(sms // 8, 2) * 64, max(sms // 4, 4) * 64, sms * 64)
            for bs in sorted({ceil_align(n, align) for n in sizes}):
                if mr.is_generation and disagg != "prefill":
                    runs.append((ForwardMode.DECODE, bs, None))
                if disagg != "decode":
                    runs.append((ForwardMode.EXTEND, bs, None))

        # Dummies have no CP metadata, sharded KV allocation or active canary.
        if (
            disagg != "decode"
            and mr.is_generation
            and not mr.is_draft_worker
            and get_exec().graph.cuda_graph_config.prefill.backend == Backend.DISABLED
            and get_parallel().attn_cp_size == 1
            and not get_parallel().enable_kv_cache_sharding
            and mr.canary_manager is None
        ):
            schedule = get_schedule()
            limit = min(
                2048,
                mr.model_config.context_len,
                schedule.max_total_tokens or 2048,
                max_prefill_buffer_tokens() or schedule.max_prefill_tokens,
            )
            # dual_gemm compiles per token count up to 16. Larger GEMMs change kernel at
            # counts between the capture sizes, such as 33. Qwen4 has other kernels
            # above 1024 tokens, which one long run compiles.
            sizes = [
                *range(1, 65),
                *generate_prefill_cuda_graph_batch_sizes(min(limit, 512)),
                limit,
            ]
            for n in sorted({ceil_align(n, align) for n in sizes}):
                if n <= limit:
                    runs.append((ForwardMode.EXTEND, 1, n))

        if not runs:
            return
        counts = {n or bs for _, bs, n in runs}
        largest = max(counts)
        start = time.perf_counter()
        mr.forward_stream.wait_stream(torch.cuda.current_stream())
        with torch.inference_mode(), torch.cuda.stream(mr.forward_stream):
            if warmup_deep_gemm:
                buffers = self._alloc_dummy_decode_buffers(largest)
            else:
                buffers = self._alloc_dummy_decode_buffers(
                    1, num_tokens_per_req=largest, allocate_logits_buffer=False
                )
            for mode, bs, n in runs:
                # The DP logits gather expects N rows but one request emits only one.
                skip_head = autotune_dummy_run_mode(run_lm_head=False) if n else None
                with skip_head or empty_context():
                    self._dummy_run(
                        batch_size=bs,
                        forward_mode_override=mode,
                        extend_num_tokens_per_req=n,
                        buffers=buffers,
                        run_ctx=get_forward().scoped(is_extend_in_batch=n is not None),
                    )
            torch.cuda.synchronize()
        del buffers
        torch.cuda.empty_cache()
        logger.info(
            "PP kernel warmup: %d sizes up to %d tokens in %.2f s",
            len(counts),
            largest,
            time.perf_counter() - start,
        )

    def _warmup_vision_encoder(self) -> None:
        mr = self.model_runner
        # A decode node never runs the vision tower.
        if mr.is_draft_worker or get_disagg().disaggregation_mode == "decode":
            return
        warmup_vision_encoder(mr.model)

    def _warmup_mongrelkv_and_prefix_prefill(self) -> None:
        """Pre-compile MongrelKV Triton kernels (Issue 8) and ROCm AITER /
        Triton prefix-prefill attention shapes (`cached > 0, extend > 1`) with
        TP/PP consensus (Issue 11) so Req 0/1 incur zero cold-start JIT stall."""
        mr = self.model_runner
        if mr.is_draft_worker:
            return
        from sglang.srt.layers.logits_processor import autotune_dummy_run_mode
        from sglang.srt.mem_cache.mongrelkv_kernels import (
            warmup_mongrelkv_kernels,
            warmup_prefix_prefill_attention,
        )

        if getattr(mr, "mongrel_kv_policy", None) is not None:
            try:
                warmup_mongrelkv_kernels(
                    mr.token_to_kv_pool,
                    include_swa_prep=True,
                )
            except Exception as exc:
                logger.warning("MongrelKV Triton kernel warmup skipped: %s", exc)

        if (
            get_disagg().disaggregation_mode == "decode"
            or not mr.is_generation
            or mr.model_config.is_encoder_decoder
            or get_parallel().attn_cp_size > 1
            or get_parallel().enable_kv_cache_sharding
            or mr.canary_manager is not None
        ):
            return

        buffers_holder: list[Any] = [None]
        max_bs_cap = 2
        max_q_cap = 1

        def _run_dummy_extend(
            total_tokens: int, cached_len: int, num_reqs: int
        ) -> None:
            nonlocal max_bs_cap, max_q_cap
            q_per_req = total_tokens // max(1, num_reqs)
            if q_per_req <= 0:
                return
            if (
                buffers_holder[0] is None
                or num_reqs > max_bs_cap
                or q_per_req > max_q_cap
            ):
                max_bs_cap = max(max_bs_cap, num_reqs)
                max_q_cap = max(max_q_cap, q_per_req)
                buffers_holder[0] = self._alloc_dummy_decode_buffers(
                    max_bs_cap,
                    num_tokens_per_req=max_q_cap,
                    allocate_logits_buffer=False,
                )
            mr.forward_stream.wait_stream(torch.cuda.current_stream())
            with (
                torch.inference_mode(),
                torch.cuda.stream(mr.forward_stream),
                autotune_dummy_run_mode(run_lm_head=False),
            ):
                self._dummy_run(
                    batch_size=num_reqs,
                    forward_mode_override=ForwardMode.EXTEND,
                    extend_num_tokens_per_req=q_per_req,
                    extend_prefix_len_per_req=cached_len,
                    buffers=buffers_holder[0],
                    run_ctx=get_forward().scoped(is_extend_in_batch=True),
                )

        try:
            executed = warmup_prefix_prefill_attention(
                mr,
                run_dummy_extend=_run_dummy_extend,
            )
            if executed > 0:
                torch.cuda.synchronize()
        except Exception as exc:
            logger.warning("Prefix-prefill attention warmup skipped: %s", exc)
        finally:
            if buffers_holder[0] is not None:
                buffers_holder[0] = None
                torch.cuda.empty_cache()

    def _pre_initialize_flashinfer_allreduce_workspace(self):
        """Allocate flashinfer allreduce workspaces; must run before CG capture
        to keep broadcasts/barriers outside the capture context (else deadlock
        with custom_all_reduce.register_graph_buffers).
        """
        mr = self.model_runner
        from sglang.srt.layers.flashinfer_comm_fusion import (
            pre_initialize_workspaces,
            resolve_flashinfer_allreduce_fusion_backend,
            uses_cutedsl_ar_fusion,
        )
        from sglang.srt.layers.layer_boundary import FUSE_ALLREDUCE_MAX_BATCH_SIZE

        if get_exec().comm.flashinfer_allreduce_fusion_backend is None:
            return

        if uses_cutedsl_ar_fusion():
            # Nothing else resolves the configured backend, so check the platform.
            resolve_flashinfer_allreduce_fusion_backend()
            if not mr.is_draft_worker:
                # A draft installs no CuTe DSL fusion.
                from sglang.srt.layers.layer_boundary.fusions.cutedsl import (
                    prepare_cutedsl_fusion,
                )

                prepare_cutedsl_fusion(
                    mr.model, max_running_requests=mr.max_running_requests
                )
            return

        pre_initialize_workspaces(
            max_token_num=FUSE_ALLREDUCE_MAX_BATCH_SIZE,
            hidden_dim=mr.model_config.hidden_size,
            dtype=mr.dtype,
        )

    def _pre_initialize_fi_a2a_workspace(self):
        """Allocate the FlashInfer MNNVL all-to-all workspace for the fi_a2a DCP
        comm backend; must run before CG capture (it syncs the stream + barriers
        cross-rank, uncapturable) and raises early on non-MNNVL platforms.
        """
        if (
            not get_parallel().dcp_enabled
            or get_parallel().dcp_comm_backend != "fi_a2a"
        ):
            return

        from sglang.srt.layers.dcp import init_fi_a2a_workspace

        init_fi_a2a_workspace(get_parallel().dcp_group)

    def _pre_initialize_dcp_push_combine(self):
        """Declare and bind the DCP push-combine reduce's workspace; must run
        before CG capture (the symmetric allocation is a DCP-group collective)."""
        parallel = get_parallel()
        if (
            not parallel.dcp_enabled
            or parallel.dcp_comm_backend not in ("a2a", "fi_a2a")
            or not parallel.dcp_replicate_q_proj
        ):
            return

        from sglang.srt.layers.dcp import init_dcp_push_combine

        init_dcp_push_combine(
            parallel.dcp_group, self.model_runner.model_config.num_attention_heads
        )

    def _finalize_symm_workspaces(self):
        """Allocate the symmetric workspaces every consumer has requested by now;
        must run before CG capture, which forbids the multicast mapping."""
        from sglang.srt.distributed.device_communicators.symm_workspace import (
            finalize_symm_workspaces,
        )

        finalize_symm_workspaces()

    def _pre_initialize_pcie_ipc_workspace(self):
        """Build the PCIe-IPC all-reduce workspace before graph capture.

        Runs for every model, not only the ones that autotune: left to the first
        reduction, the build lands inside another autotune context and tuning
        declines there.
        """
        pcie_ipc_comm = get_parallel().tp_group.pcie_ipc_comm
        if pcie_ipc_comm is None:
            return

        mr = self.model_runner
        pcie_ipc_comm.prepare(
            hidden=mr.model_config.hidden_size,
            max_rows=self._widest_decode_rows(),
        )

    def _prepare_capture_state(self):
        """With CUDA graph persistence, build the lazy comm state before CG capture."""
        mr = self.model_runner
        prepare_capture_state(
            model=mr.model,
            dtype=mr.dtype,
            is_draft_worker=mr.is_draft_worker,
            is_ep_scale_joiner=get_exec().moe.is_ep_scale_joiner,
        )

    def _widest_decode_rows(self) -> Optional[int]:
        """Rows in the widest decode reduction, or None when no graph is captured.

        Same derivation the decode runner uses for its buffers, so the workspace
        covers exactly the batches that will be issued: get_batch_sizes_to_capture
        already applies the attention-tp alignment and the req_to_token_pool clamp,
        which a second derivation from cuda_graph_config would miss.
        """
        if get_exec().graph.cuda_graph_config is None:
            return None
        from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
            get_batch_sizes_to_capture,
        )

        mr = self.model_runner
        tokens_per_req = mr.decode_num_tokens_per_req()
        capture_bs, _ = get_batch_sizes_to_capture(
            mr,
            tokens_per_req,
            gathered_buffer_required=any(mr.decode_graph_gather_requirements()),
        )
        if not capture_bs:
            return None
        return max(capture_bs) * tokens_per_req

    def _decode_autotune_num_tokens(self, batch_size: int) -> int:
        mr = self.model_runner
        is_pd_prefill_target = (
            get_disagg().disaggregation_mode == "prefill" and not mr.is_draft_worker
        )
        if mr.spec_algorithm.is_speculative() and not is_pd_prefill_target:
            return batch_size * mr.decode_num_tokens_per_req(
                num_draft_tokens=max_speculative_num_draft_tokens()
            )
        return batch_size

    def _flashinfer_autotune(self, *, buffers, batch_size):
        """Run flashinfer autotune.

        buffers / batch_size: a prepared static decode-buffer set and its bs,
        reused for the dummy forward instead of allocating a throwaway set.
        Supplied by warmup() (the decode runner's captured buffers when a graph
        runner exists; a freshly-allocated dummy set in the eager path).
        """
        mr = self.model_runner

        def forward_fn():
            self._dummy_run(
                batch_size=batch_size,
                buffers=buffers,
                run_ctx=autotune_dummy_run_ctx(mr, buffers),
            )

        run_flashinfer_autotune_forward(
            self.model_runner, forward_fn, run_lm_head=False
        )

    def _alloc_dummy_decode_buffers(
        self,
        max_bs: int,
        *,
        num_tokens_per_req: int = 1,
        allocate_logits_buffer: bool = True,
        allocate_custom_mask: bool = True,
        allocate_input_embeds: bool = True,
        allocate_pp_proxy_tensors: bool = True,
    ):
        """Allocate one static decode-buffer set for a dummy forward, sized to
        (max_bs, max_bs * num_tokens_per_req).

        The PP-parallel DeepGEMM warmup sweeps batch sizes far larger than any
        runner's max_bs (up to ~n_sms*block_m), so no pre-allocated runner buffer
        set fits; it builds one here and hands it to _dummy_run (reused across the
        sweep; _dummy_run slices it per shape). Eager FlashInfer autotune also
        allocates decode-shaped scratch buffers here. Decode cuda-graph autotune
        reuses the captured runner buffers instead.
        """
        mr = self.model_runner
        return _allocate_decode_buffers(
            device=mr.device,
            max_bs=max_bs,
            max_num_token=max_bs * num_tokens_per_req,
            hidden_size=mr.model_config.hidden_size,
            vocab_size=mr.model_config.vocab_size,
            dtype=mr.model_config.dtype,
            is_encoder_decoder=mr.model_config.is_encoder_decoder,
            require_mlp_tp_gather=require_mlp_tp_gather(),
            seq_len_fill_value=mr.attn_backend.get_cuda_graph_seq_len_fill_value(),
            encoder_len_fill_value=(
                getattr(mr.model_config.hf_config, "max_source_positions", 0)
                if mr.model_config.is_encoder_decoder
                else 0
            ),
            num_tokens_per_req=num_tokens_per_req,
            cache_loc_dtype=torch.int64,
            enable_mamba_track=False,
            ne_token_table=(
                mr.ngram_embedding_manager.table
                if mr.ngram_embedding_manager.enabled
                else None
            ),
            hc_hidden_size=getattr(mr.model_config, "hc_hidden_size", None),
            pp_proxy_topk_size=mr.get_pp_proxy_topk_size(),
            pp_proxy_residual_num_blocks=mr.get_pp_proxy_residual_num_blocks(),
            allocate_logits_buffer=allocate_logits_buffer,
            allocate_custom_mask=allocate_custom_mask,
            allocate_input_embeds=allocate_input_embeds,
            allocate_pp_proxy_tensors=allocate_pp_proxy_tensors,
        )

    @mark_stage(Stage.GRAPHS)
    def _dummy_run(
        self,
        batch_size: int,
        run_ctx=None,
        forward_mode_override: Optional[ForwardMode] = None,
        *,
        buffers,
        extend_num_tokens_per_req: Optional[int] = None,
        extend_prefix_len_per_req: int = 0,
        clone_pp_proxy_tensors: bool = True,
    ):
        """Run a dummy forward pass for warmup/profiling.

        forward_mode_override forces EXTEND/DECODE regardless of
        is_generation (used by the PP-parallel DeepGEMM warmup).

        buffers: a prepared static buffer set (or lightweight adapter exposing
        the same fields), sized >= this dummy shape, which _dummy_run slices to
        (batch_size, num_tokens). The caller owns the shape and the allocation --
        the flashinfer autotune reuses an existing runner's buffers via
        _autotune_buffers (the eager input registry, or the decode cuda-graph
        runner's captured buffers); the PP-DeepGEMM warmup builds one via
        _alloc_dummy_decode_buffers. _dummy_run never allocates and never re-pads
        (autotune must run at the reused shape; the PP warmup pre-pads and sizes
        its buffer to match). next_token_logits_buffer is optional -- a live
        autotune forward returns logits fresh, so the eager-reuse path passes
        None (only the PP warmup set still carries one).
        """
        mr = self.model_runner
        if forward_mode_override is not None:
            capture_forward_mode = forward_mode_override
        elif mr.is_generation:
            capture_forward_mode = ForwardMode.DECODE
        else:
            capture_forward_mode = ForwardMode.EXTEND
        capture_hidden_mode = (
            CaptureHiddenMode.NULL
            if mr.is_draft_worker
            else get_server_return_hidden_states_mode()
        )
        num_tokens_per_req = 1
        # A PD prefill target worker's pool has no SpeculativeState, so a
        # TARGET_VERIFY dummy forward would trip the linear-attn backend's
        # pool-type assert. Warm up in plain DECODE instead.
        _is_pd_prefill_target = (
            get_disagg().disaggregation_mode == "prefill" and not mr.is_draft_worker
        )
        # A speculative target prefills with plain EXTEND forwards, so an EXTEND
        # dummy keeps its mode; its other dummies take the verify shape.
        _is_target_extend = (
            forward_mode_override == ForwardMode.EXTEND and not mr.is_draft_worker
        )
        if (
            mr.spec_algorithm.is_speculative()
            and not _is_pd_prefill_target
            and not _is_target_extend
        ):
            if mr.is_draft_worker:
                assert mr.spec_algorithm.supports_target_verify_for_draft(), (
                    "This should not happen"
                )
            capture_forward_mode = ForwardMode.TARGET_VERIFY
            num_tokens_per_req = mr.decode_num_tokens_per_req()
        if extend_num_tokens_per_req is not None:
            assert capture_forward_mode == ForwardMode.EXTEND, (
                "extend_num_tokens_per_req requires an EXTEND dummy"
            )
            num_tokens_per_req = extend_num_tokens_per_req

        num_tokens = batch_size * num_tokens_per_req

        # Caller owns the shape: passes a static buffer >= the dummy shape; no
        # allocation, no re-padding (would overflow the reused buffers).
        assert (
            buffers is not None
            and num_tokens <= buffers.input_ids.shape[0]
            and batch_size <= buffers.seq_lens.shape[0]
        ), (
            f"_dummy_run needs a static buffer >= (num_tokens={num_tokens}, "
            f"batch_size={batch_size}); got "
            + (
                "None"
                if buffers is None
                else f"(input_ids={buffers.input_ids.shape[0]}, "
                f"seq_lens={buffers.seq_lens.shape[0]})"
            )
        )

        if get_flags().capture.enable_torch_compile:
            set_torch_compile_config()
            should_disable_torch_compile = not getattr(
                mr.model, "_can_torch_compile", True
            )
            if should_disable_torch_compile:
                log_info_on_rank0(
                    logger,
                    "Transformers backend model reports it is not torch.compile "
                    "compatible (e.g. dynamic rope scaling). Disabling torch.compile.",
                )
                get_flags().capture.enable_torch_compile = False

        # NOTE: aux hidden state capture (eagle3/dflash) is already configured
        # by configure_aux_hidden_state_capture() in init_attention_backends().

        # Token-axis buffer views and counters.
        input_ids = buffers.input_ids[:num_tokens]
        positions = buffers.positions[:num_tokens]
        out_cache_loc = buffers.out_cache_loc[:num_tokens]
        mrope_positions = buffers.mrope_positions[:, :num_tokens]
        if buffers.num_token_non_padded is not None:
            buffers.num_token_non_padded[...] = num_tokens

        # Batch-axis buffer views.
        req_pool_indices = buffers.req_pool_indices[:batch_size]
        seq_lens = buffers.seq_lens[:batch_size]
        seq_lens_cpu = buffers.seq_lens_cpu[:batch_size]

        # Optional buffer views.
        # Eager-reuse drops the logits buffer; only buffer sets that carry one slice it.
        next_token_logits_buffer = (
            buffers.next_token_logits_buffer[:num_tokens]
            if buffers.next_token_logits_buffer is not None
            else None
        )
        encoder_lens = (
            buffers.encoder_lens[:batch_size]
            if buffers.encoder_lens is not None
            else None
        )

        # For extend mode
        if capture_forward_mode == ForwardMode.EXTEND:
            if extend_num_tokens_per_req is None:
                per_req_extend_len = mr.attn_backend.get_cuda_graph_seq_len_fill_value()
            else:
                per_req_extend_len = extend_num_tokens_per_req
                seq_lens.fill_(per_req_extend_len + extend_prefix_len_per_req)
                seq_lens_cpu.fill_(per_req_extend_len + extend_prefix_len_per_req)
            if extend_prefix_len_per_req > 0:
                pos_parts = [
                    torch.arange(
                        extend_prefix_len_per_req,
                        extend_prefix_len_per_req + per_req_extend_len,
                        dtype=positions.dtype,
                        device=positions.device,
                    )
                    for _ in range(batch_size)
                ]
                positions.copy_(torch.cat(pos_parts, dim=0))
            extend_prefix_lens_cpu = [extend_prefix_len_per_req] * batch_size
            extend_seq_lens_cpu = [per_req_extend_len] * batch_size
            extend_num_tokens = num_tokens
            extend_seq_lens = torch.full(
                (batch_size,), per_req_extend_len, dtype=torch.int32, device=mr.device
            )
            extend_prefix_lens = torch.full(
                (batch_size,),
                extend_prefix_len_per_req,
                dtype=torch.int32,
                device=mr.device,
            )
            extend_start_loc = torch.arange(
                0, num_tokens, num_tokens_per_req, dtype=torch.int32, device=mr.device
            )
        else:
            extend_prefix_lens_cpu = None
            extend_seq_lens_cpu = None
            extend_num_tokens = None
            extend_seq_lens = None
            extend_prefix_lens = None
            extend_start_loc = None

        pp_proxy_tensors = None
        if get_parallel().pp_size > 1 and buffers.pp_proxy_tensors is not None:
            # PP0 already cp-split hidden_states before send.
            pp_hidden_tokens = num_tokens
            if (
                capture_forward_mode == ForwardMode.EXTEND
                and get_parallel().pp_rank != 0
                and get_parallel().attn_cp_size > 1
            ):
                pp_hidden_tokens = num_tokens // get_parallel().attn_cp_size
            pp_proxy_tensors = PPProxyTensors(
                {k: v[:pp_hidden_tokens] for k, v in buffers.pp_proxy_tensors.items()}
            )

        # TP-gather requirements for global token metadata.
        require_mlp_tp_gather_ = require_mlp_tp_gather()
        require_attn_tp_gather_ = require_attn_tp_gather()
        if require_gathered_buffer():
            assert require_mlp_tp_gather_ or require_attn_tp_gather_

        if require_mlp_tp_gather_:
            # Capture at the ceiling; slots with no live rank replay as zero.
            global_num_tokens_cpu = [num_tokens] * dp_capacity_for(
                get_parallel().num_dp_ranks
            )
        elif require_attn_tp_gather_:
            global_num_tokens_cpu = [num_tokens]
        else:
            global_num_tokens_cpu = None

        if global_num_tokens_cpu is not None:
            global_dp_buffer_len = sum(global_num_tokens_cpu)
            num_tokens_tensor = torch.tensor(
                global_num_tokens_cpu, dtype=torch.int32, device=mr.device
            )
            buffers.global_num_tokens_gpu.copy_(num_tokens_tensor)
            buffers.global_num_tokens_for_logprob_gpu.copy_(num_tokens_tensor)
        else:
            global_dp_buffer_len = None
            global_num_tokens_cpu = None

        # Speculative metadata and hidden-state capture mode.
        spec_info = create_dummy_verify_input(
            mr.spec_algorithm,
            buffers.custom_mask,
            num_tokens_per_req,
            mr.is_draft_worker,
        )
        if spec_info is not None and (
            mr.spec_algorithm.is_eagle() or mr.spec_algorithm.is_standalone()
        ):
            # MTP models (e.g. deepseek_nextn) read spec_info.hidden_states
            # during forward; provide a dummy so warmup doesn't crash.
            spec_info.hidden_states = torch.zeros(
                (num_tokens, mr.model_config.hidden_size),
                dtype=mr.dtype,
                device=mr.device,
            )
        if capture_hidden_mode != CaptureHiddenMode.FULL:
            capture_hidden_mode = (
                spec_info.capture_hidden_mode if spec_info else CaptureHiddenMode.NULL
            )

        # Optional LoRA metadata.
        if mr.lora_manager is not None:
            lora_ids = [None] * batch_size
        else:
            lora_ids = None

        # kv-canary token-oracle request ids; the buffers hold them only when
        # the oracle is enabled.
        rids_int = (
            buffers.rids_int[:batch_size] if buffers.rids_int is not None else None
        )
        bootstrap_room_ids_int = (
            buffers.bootstrap_room_ids_int[:batch_size]
            if buffers.bootstrap_room_ids_int is not None
            else None
        )

        forward_batch = ForwardBatch(
            forward_mode=capture_forward_mode,
            batch_size=batch_size,
            input_ids=input_ids,
            req_pool_indices=req_pool_indices,
            seq_lens=seq_lens,
            seq_lens_cpu=seq_lens_cpu,
            next_token_logits_buffer=next_token_logits_buffer,
            orig_seq_lens=seq_lens,
            out_cache_loc=out_cache_loc,
            seq_lens_sum=seq_lens.sum().item(),
            encoder_lens=encoder_lens,
            return_logprob=False,
            positions=positions,
            extend_num_tokens=extend_num_tokens,
            # Dummy EXTEND runs bypass ForwardBatch.init_new and have no token padding.
            global_num_token_non_padded_cpu=extend_num_tokens,
            extend_seq_lens=extend_seq_lens,
            extend_prefix_lens=extend_prefix_lens,
            extend_start_loc=extend_start_loc,
            extend_prefix_lens_cpu=extend_prefix_lens_cpu,
            extend_seq_lens_cpu=extend_seq_lens_cpu,
            global_num_tokens_gpu=buffers.global_num_tokens_gpu,
            global_num_tokens_cpu=global_num_tokens_cpu,
            global_num_tokens_for_logprob_gpu=buffers.global_num_tokens_for_logprob_gpu,
            dp_padding_mode=DpPaddingMode.get_default_mode_in_cuda_graph(),
            global_dp_buffer_len=global_dp_buffer_len,
            mrope_positions=mrope_positions,
            spec_algorithm=mr.spec_algorithm,
            spec_info=spec_info,
            capture_hidden_mode=capture_hidden_mode,
            # Maintained only under expert parallelism; None elsewhere so routing
            # does not mask every row against a never-filled zero count.
            num_token_non_padded=(
                buffers.num_token_non_padded if enable_num_token_non_padded() else None
            ),
            global_forward_mode=capture_forward_mode,
            lora_ids=lora_ids,
            rids_int=rids_int,
            bootstrap_room_ids_int=bootstrap_room_ids_int,
        )
        mr.runner_ids.bind_runner_slots(forward_batch)

        if buffers.ngram_embedding_info is not None:
            forward_batch.ngram_embedding_info = buffers.ngram_embedding_info.slice(
                batch_size
            )
        if lora_ids is not None:
            mr.lora_manager.prepare_lora_batch(forward_batch)

        forward_batch = mr.prepare_dummy_forward_batch(forward_batch)
        mr.attn_backend.init_forward_metadata(forward_batch)
        if get_exec().features.enable_encoder_swa_bounded_replay:
            mr.token_to_kv_pool.request_window.initialize_dummy_history()

        def run_once():
            # Reused dummy batches may carry DP-local lazy caches from a prior
            # forward. Clear them, then refresh the process-wide DP buffer and
            # MoE mode metadata read by model code during this standalone run.
            forward_batch.dp_local_start_pos = forward_batch.dp_local_num_tokens = None
            set_dp_buffer_len(
                global_dp_buffer_len,
                num_tokens,
                forward_batch.dp_padding_mode.is_max_len(),
                global_num_tokens_cpu,
            )

            kwargs = {}
            if (
                get_parallel().pp_size > 1
                and "pp_proxy_tensors" in inspect.signature(mr.model.forward).parameters
            ):
                if pp_proxy_tensors is None:
                    kwargs["pp_proxy_tensors"] = None
                elif clone_pp_proxy_tensors:
                    kwargs["pp_proxy_tensors"] = PPProxyTensors(
                        {k: v.clone() for k, v in pp_proxy_tensors.tensors.items()}
                    )
                else:
                    kwargs["pp_proxy_tensors"] = pp_proxy_tensors
            if not mr.is_generation:
                kwargs["get_embedding"] = True

            logits_output_or_pp_proxy_tensors = mr.model.forward(
                input_ids,
                forward_batch.positions,
                forward_batch,
                **kwargs,
            )
            return logits_output_or_pp_proxy_tensors

        torch.get_device_module(mr.device).synchronize()
        get_parallel().tp_group.barrier()
        set_is_extend_in_batch(False)
        with forward_context(
            ForwardContext(attn_backend=mr.attn_backend), forward_batch=forward_batch
        ):
            with run_ctx or empty_context():
                run_once()

    def _autotune_buffers(self) -> Tuple[Optional[Any], Optional[int]]:
        """Return (buffers, bs) for the autotune dummy forward to reuse; the
        EagerRunner and DecodeCudaGraphRunner override this."""
        return None, None

    @abstractmethod
    def can_run_graph(self, forward_batch: ForwardBatch) -> bool: ...

    @abstractmethod
    def load_batch(
        self,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any: ...

    @abstractmethod
    def execute(
        self,
        forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any: ...
