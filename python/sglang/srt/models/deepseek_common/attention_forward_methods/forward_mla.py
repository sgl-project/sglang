from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

import torch

from sglang.srt.layers.attention.dsa import h67_smla as _h67_smla
from sglang.srt.layers.attention.dsa import h89_iq as _h89_iq
from sglang.kernels.ops.attention.mla_qk_prep import absorbed_bmm_concat_cast_q_fp8
from sglang.kernels.ops.quantization.fp8_kernel import (
    per_tensor_quant_mla_fp8,
    per_token_group_quant_mla_deep_gemm_masked_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.presets.glm53_flash import C1, log_dispatch_once
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.attention.dsa.utils import is_graph_dsa_split_op_surface
from sglang.srt.layers.attention.dsa_backend import (
    prepare_kv_for_attention,
    uses_raw_fp8_dsa_kv_layout,
)
from sglang.srt.layers.attention.graph_utils import padded_extend_real_tokens
from sglang.srt.layers.cp.interleave import (
    DSAInterleaveCPIndexerOverlap,
    is_interleave_extend,
)
from sglang.srt.layers.dcp import (
    all_gather_kv_cache_for_mla_extend,
    all_gather_q_for_mla_decode,
    cp_lse_ag_out_rs_mla,
    dcp_a2a_lse_reduce,
    dcp_push_combine_fits,
    dcp_push_combine_reduce,
    is_dsa_dcp_gathered_prefill,
)
from sglang.srt.layers.dcp.layout import (
    dsa_shards_index_k,
    is_mla_dcp_lse_base_on_e,
)
from sglang.srt.layers.layer_boundary import get_attn_tp_context
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.lora.utils import kv_b_lora_correction
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    eager_on_graph,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.models.deepseek_common.utils import (
    FORWARD_ABSORB_CORE_ATTENTION_BACKENDS,
    _is_cpu,
    _is_cublas_ge_129,
    _is_cuda,
    _is_gfx95_supported,
    _is_hip,
    _is_musa,
    _is_sail,
)
from sglang.srt.runtime_context import get_exec, get_parallel
from sglang.srt.state_capturer.indexer_topk import (
    maybe_capture_indexer_topk,
)
from sglang.srt.utils import BumpAllocator

logger = logging.getLogger(__name__)
_SGLANG_EXPERIMENTAL_LORA_OPTI = envs.SGLANG_EXPERIMENTAL_LORA_OPTI.get()
_ENABLE_DSA_Q8KV8_BORN_FP8_Q = envs.SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q.get()
_ENABLE_DSA_Q8KV8_QPREP_OVERLAP = envs.SGLANG_ENABLE_DSA_Q8KV8_QPREP_OVERLAP.get()
# SGLANG_OPT_DSA_QFP8_ON_ALT=1: on the absorb-under-indexer path of a no-RoPE raw-FP8 DSA layer
# (trtllm route, FP8 KV), also cast the absorbed q to FP8 on alt_stream, so the backend's
# post-top-k mla_quantize_for_fp8_no_rope (q convert + copy + k convert) leaves the critical path.
# Same element-wise BF16 -> E4M3 cast as Tensor.to(): bit-exact.
_DSA_QFP8_ON_ALT = os.environ.get("SGLANG_OPT_DSA_QFP8_ON_ALT", "0").strip() not in (
    "",
    "0",
)

# SGLANG_OPT_DSA_DECODE_ABSORB_SPLIT_STREAMS=1 (H26): in the draft's decode steps (absorb-under-indexer path, no indexer run),
# the q chain (q_b, w_kc bmm, FP8 cast) and the no-RoPE KV write run on two streams forked from the q/kv norms
# instead of one after the other on alt_stream. Same kernels, same inputs: bit-exact.
_H26_ABSORB_STREAM = os.environ.get("SGLANG_OPT_DSA_DECODE_ABSORB_SPLIT_STREAMS", "0").strip() not in (
    "",
    "0",
)
_H26_STREAMS = None
# SGLANG_OPT_DSA_DRAFT_DECODE_Q_CHAIN_INLINE=1 (H143): on the H26 ABSORB_STREAM decode path, when this layer runs no indexer (the
# draft's decode steps reuse the extend's top-k), capture the q chain (q_b, w_kc bmm, FP8 cast) on the current
# stream instead of forking it onto abs_s and joining back: there is nothing to overlap it with, and the fork/join
# costs a non-PDL launch hop at q_b and a join hop at the attention. The KV write stays on kv_s. Same kernels,
# same inputs, same order on each tensor: bitwise.
_H143_DQSTREAM = os.environ.get("SGLANG_OPT_DSA_DRAFT_DECODE_Q_CHAIN_INLINE", "0").strip() not in ("", "0")
# SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH=1 (H146): target-verify absorb chain (q_b, w_kc bmm, E4M3 q, E4M3 KV write) in one launch
_H146_ABS6 = os.environ.get("SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH", "0").strip() not in ("", "0")
_H26_PRELAUNCH = os.environ.get("SGLANG_OPT_DSA_INDEXER_PRELAUNCH", "0").strip() not in ("", "0") and os.environ.get(
    "SGLANG_OPT_DSA_INDEXER_STREAM_SCHED", "0"
).strip() not in ("", "0")


def _h89_kvn_defer() -> bool:
    return os.environ.get("SGLANG_OPT_DSA_DEFER_KV_NORM_JOIN", "0").strip() not in ("", "0")


def _h26_streams():
    global _H26_STREAMS
    if _H26_STREAMS is None:
        _H26_STREAMS = (torch.cuda.Stream(), torch.cuda.Stream())
    return _H26_STREAMS

from sglang.srt.model_executor.runner_utils.forward_batch import get_forward_batch
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
    is_in_prefill_graph_scope,
)

if TYPE_CHECKING:
    from sglang.srt.models.deepseek_v2 import DeepseekV2AttentionMLA


def is_kv_b_lora_active(attn_module: DeepseekV2AttentionMLA) -> bool:
    return getattr(getattr(attn_module, "kv_b_proj", None), "set_lora", False)


@dataclass(frozen=True)
class MlaBmmFusionPlan:
    q_nope_t: torch.Tensor
    q_nope_out_buf: torch.Tensor
    q_nope_out_view: torch.Tensor
    attn_output_buf: torch.Tensor


def _select_local_dcp_heads_for_autotune(
    attn_output: torch.Tensor, num_local_heads: int
) -> torch.Tensor:
    """Select this rank's head shard without communicating dummy outputs."""
    rank = get_parallel().attn_dcp_rank
    return attn_output.narrow(1, rank * num_local_heads, num_local_heads)


@eager_on_graph(True)
def bcg_dcp_extend_kv_gather(
    token_to_kv_pool,
    attn_mqa,
    forward_batch: ForwardBatch,
    kv_lora_rank: int,
    k_nope: torch.Tensor,
    k_pe: torch.Tensor,
) -> None:
    """Assemble the DCP extend KV buffer; an eager break under breakable graphs.
    Under a prefill graph, read the live batch: replay re-supplies the capture-time arg."""
    if is_in_prefill_graph_scope():
        forward_batch = get_forward_batch()
    metadata = forward_batch.attn_dcp_metadata
    if metadata.dcp_extend_prefix_lens_sum == 0:
        # No prefix KV on any DCP rank: skip the collective. The buffer holds the
        # real tokens; a replayed k_nope/k_pe is padded to the bucket.
        num_tokens = metadata.dcp_kv_buffer.shape[0]
        metadata.dcp_kv_buffer[..., :kv_lora_rank] = k_nope[:num_tokens]
        metadata.dcp_kv_buffer[..., kv_lora_rank:] = k_pe[:num_tokens]
        return
    all_gather_kv_cache_for_mla_extend(
        token_to_kv_pool,
        attn_mqa,
        forward_batch.extend_prefix_lens_cpu,
        metadata.dcp_local_prefix_kv_indices,
        metadata.dcp_extend_prefix_lens_sum,
        metadata.dcp_kv_buffer,
        kv_lora_rank,
        k_nope,
        k_pe,
    )


if _is_cuda:
    from sglang.kernels.ops.gemm import bmm_fp8


def _apply_attention_output_gate(module, attn_output, gate):
    apply_gate = getattr(module, "apply_attention_output_gate", None)
    if apply_gate is not None:
        return apply_gate(attn_output, gate)
    if hasattr(module, "_apply_gated"):
        return module._apply_gated(attn_output, gate)
    raise RuntimeError(
        "Prepared MLA attention gates are unsigmoided and require a "
        "model-specific application hook"
    )


def _finish_absorb_output(module, attn_bmm_output, attention_output_gate, topk_indices):
    if attention_output_gate is not None:
        attn_bmm_output = _apply_attention_output_gate(
            module, attn_bmm_output, attention_output_gate
        )
    output, _ = module.o_proj(attn_bmm_output)
    if module.next_skip_topk is None:
        return output
    return output, topk_indices if module.next_skip_topk else None


class DeepseekMLAForwardMixin:
    # Set by subclasses whose prepare_mla_qkv needs the absorbed query
    # materialized: disables deferred BMM fusion and born-FP8 query packing.
    # Applies only to this mixin's absorbed path, not MLA_ROCM.
    needs_unfused_mla_qkv = False
    # DSA decode capture: run q_b_proj, the absorbed q and the KV write on
    # alt_stream under the indexer instead of only q_b_proj before it.
    dsa_decode_absorb_under_indexer = False
    # Also in captured draft-extend graphs (SGLANG_OPT_DSA_ABSORB_DRAFT, GLM-5.3 NextN layer).
    dsa_absorb_under_indexer_draft_extend = False
    _kv_cache_saved_early = False
    # Apply W_UV to the DCP decode partials before the reduce (DSA layers only)
    dcp_v_preproject = False
    _dcp_v_weights: Optional[torch.Tensor] = None

    def _prepare_dcp_v_weights(self, group):
        weights = group.all_gather(self.w_vc.contiguous(), dim=0)
        cached = self._dcp_v_weights
        if cached is None:
            self._dcp_v_weights = weights
        else:
            # Captured graphs keep the gathered buffer's address on weight reload.
            cached.copy_(weights)
        return self._dcp_v_weights

    def is_dcp_mla_decode_phase(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if self.dcp_size == 1:
            return False
        mode = forward_batch.forward_mode
        return (
            mode.is_decode()
            or mode.is_target_verify()
            or mode.is_draft_extend_v2()
            # K3.1's sharded DSA prefill attends over the gathered KV instead; draft
            # extend covers ROCm's DSA draft, which shards KV like the target.
            # A gathered prefix attends this rank's heads, not merged partials.
            or (
                self.use_dsa
                and mode.is_extend()
                and not dsa_shards_index_k()
                and not is_dsa_dcp_gathered_prefill(forward_batch.attn_dcp_metadata)
            )
        )

    def is_dcp_q_replicate_phase(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if not get_parallel().dcp_replicate_q_proj or self.dcp_size == 1:
            return False
        mode = forward_batch.forward_mode
        if mode.is_decode() or mode.is_target_verify():
            return True
        # DSA extend on HIP merges owned partials like decode, so replicating
        # q_b_proj replaces the per-layer [T, H, 576] Q all-gather there too.
        # A gathered prefix attends this rank's heads, so it needs the local Q.
        # On gfx950, Kimi-K3.1's sharded index-K prefill attends the gathered KV
        # with this rank's heads instead.
        return (
            self.use_dsa
            and _is_hip
            and mode.is_extend(include_draft_extend_v2=True)
            and not is_dsa_dcp_gathered_prefill(forward_batch.attn_dcp_metadata)
            and not (_is_gfx95_supported and dsa_shards_index_k())
        )

    def init_mla_forward(self: DeepseekV2AttentionMLA):
        self.flashinfer_mla_disable_ragged = (
            get_exec().kernel.flashinfer_mla_disable_ragged
        )

    def should_run_indexer(
        self: DeepseekV2AttentionMLA,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ) -> bool:
        """Whether this layer runs its own indexer vs reusing carried topk.

        skip_topk (shared) layers carry no indexer weights in the checkpoint,
        so they must reuse the carried topk and never run the indexer. Do NOT
        widen this to `or prev_topk_indices is None` (the upstream gate): that
        recomputes with an uninitialized indexer whenever cross-layer
        propagation is unavailable (e.g. the TBO op path drops topk_indices),
        reintroducing the >index_topk garbling. The is_nextn clause is the
        sole intentional fallback (the NextN layer has its own weights).

        Eager-MHA prefill calls this with no argument: it needs no topk for
        the current forward, but producer layers must still fill their indexer
        K cache for later MLA/decode; shared layers' cache is never read, so
        filling it is dead work.
        """
        return not self.skip_topk or (self.is_nextn and prev_topk_indices is None)

    def _can_fuse_bmm_into_attention(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        if self.needs_unfused_mla_qkv:
            return False
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            return False
        if self.dcp_size > 1:
            return False
        # Like the DSA indexer eager region, this fusion is enabled for
        # non-speculative CUDA BCG prefill.
        if not is_in_prefill_graph_scope() or not is_graph_dsa_split_op_surface(
            forward_batch
        ):
            return False
        if not self.use_dsa:
            return False
        if self.use_deep_gemm_bmm:
            return False
        if is_kv_b_lora_active(self):
            return False
        if getattr(self, "learnable_sink_param", None) is not None:
            return False
        # The isolated 1-kernel graph is the bf16 fallback BMM. The fp8 and
        # DeepGEMM branches already use different fused paths.
        if self.w_kc.dtype == torch.float8_e4m3fn:
            return False
        if self.current_attention_backend not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            return False
        return True

    def _decode_absorb_on_alt_stream(self: DeepseekV2AttentionMLA) -> bool:
        # Only the default bf16 absorb, which nothing downstream replaces: the
        # plain torch.bmm branch of forward_absorb_prepare's absorb chain.
        if _ENABLE_DSA_Q8KV8_BORN_FP8_Q or _SGLANG_EXPERIMENTAL_LORA_OPTI:
            return False
        if is_kv_b_lora_active(self):
            return False
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            return False
        if self.use_deep_gemm_bmm:
            return False
        if self.w_kc.dtype != torch.bfloat16:
            return False
        return True

    def _split_q_nope_pe(
        self: DeepseekV2AttentionMLA,
        q: torch.Tensor,
        latent_cache: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        q_nope, q_pe = q.split([self.qk_nope_head_dim, self.qk_rope_head_dim], dim=-1)
        k_pe = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)
        return q_nope, q_pe, k_pe

    def _make_mla_bmm_fusion_plan(
        self: DeepseekV2AttentionMLA,
        q: torch.Tensor,
        q_nope: torch.Tensor,
    ) -> MlaBmmFusionPlan:
        q_nope_out_buf = q.new_empty(
            (
                self.num_local_heads,
                q.shape[0],
                self.kv_lora_rank,
            )
        )
        q_nope_out_view = q_nope_out_buf.transpose(0, 1)
        attn_output_buf = q.new_empty(
            (
                q.shape[0],
                self.num_local_heads * self.kv_lora_rank,
            )
        )
        return MlaBmmFusionPlan(
            q_nope_t=q_nope.transpose(0, 1),
            q_nope_out_buf=q_nope_out_buf,
            q_nope_out_view=q_nope_out_view,
            attn_output_buf=attn_output_buf,
        )

    def _q8kv8_born_fp8_q_backend(
        self: DeepseekV2AttentionMLA,
        forward_batch: ForwardBatch,
        llama_4_scaling: Optional[torch.Tensor],
    ):
        """Return the DSA backend iff the born-fp8 q fast path can run.

        Gated by SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q (checked by the caller).
        When this returns a backend, the bf16 absorbed bmm + the standalone
        concat_and_cast_q_fp8_pad are replaced by one fused kernel that writes
        the fp8 q directly into the backend's q8kv8 buffer; q_nope_out becomes
        a NaN sentinel.  Every condition here must therefore guarantee that
        forward_extend consumes q via _forward_flashmla_sparse_q8kv8 and that
        nothing else reads q_nope_out's payload.
        """
        from sglang.srt.model_executor.runner import get_is_capture_mode

        if self.needs_unfused_mla_qkv:
            return None
        if llama_4_scaling is not None:
            return None
        if _is_hip or _is_cpu:
            return None
        if self.current_attention_backend not in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            return None
        if self.use_deep_gemm_bmm:
            return None
        w_kc = self.w_kc
        if w_kc is None or w_kc.dtype != torch.bfloat16:
            return None
        if is_kv_b_lora_active(self) or _SGLANG_EXPERIMENTAL_LORA_OPTI:
            return None
        # The fused kernel consumes the post-rope q_pe, so the eager rope
        # apply below must run (mirror of its condition).
        if self.rotary_emb is None:
            return None
        if self._fuse_rope_for_trtllm_mla(forward_batch):
            return None
        # Graph/compile surfaces run their own dispatch; the python-side
        # stash handshake is eager-only.
        if is_in_breakable_cuda_graph() or is_in_full_prefill_graph():
            return None
        if get_is_capture_mode():
            return None
        if self.dcp_size > 1:
            return None
        # Kernel shape constraints (tl.arange / tl.dot / block tiling).  K
        # (qk_nope_head_dim) needs only K % 16 == 0 and K <= 256: power-of-2
        # K (DeepSeek 128) takes the kernel's preload-once path, other K
        # (GLM-5 192) its split-K loop.
        k_dim = self.qk_nope_head_dim
        rope_dim = self.qk_rope_head_dim
        if k_dim < 16 or k_dim > 256 or k_dim % 16 != 0:
            return None
        if rope_dim <= 0 or (rope_dim & (rope_dim - 1)) != 0:
            return None
        if self.kv_lora_rank % 128 != 0:
            return None
        if tuple(w_kc.shape) != (self.num_local_heads, k_dim, self.kv_lora_rank):
            return None
        backend = get_attn_backend()
        eligible = getattr(backend, "q8kv8_born_fp8_q_eligible", None)
        if eligible is None or not eligible(forward_batch, self.num_local_heads):
            return None
        return backend

    def run_mla_indexer(
        self: DeepseekV2AttentionMLA,
        hidden_states: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        """Run the shared MLA / dense MHA indexer; MLA_ROCM bypasses this hook."""
        return self.indexer(
            x=hidden_states,
            q_lora=q_lora,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=self.layer_id,
            return_indices=return_indices,
        )

    def prepare_mla_qkv(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        q: Optional[torch.Tensor],
        q_pe: torch.Tensor,
        k: torch.Tensor,
        k_pe: torch.Tensor,
        forward_batch: ForwardBatch,
    ) -> tuple[Optional[torch.Tensor], torch.Tensor, torch.Tensor, torch.Tensor]:
        """Prepare absorbed Q and normalized KV on the unfused rotary path.

        Overrides that transform ``q`` must set ``needs_unfused_mla_qkv``.
        MLA_ROCM and fused rotary paths bypass this hook.
        """
        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
        return q, q_pe, k, k_pe

    def forward_absorb_prepare(
        self: DeepseekV2AttentionMLA,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        zero_allocator: BumpAllocator,
        llama_4_scaling: Optional[torch.Tensor] = None,
        prev_topk_indices: Optional[torch.Tensor] = None,
    ):
        from sglang.srt.model_executor.runner import get_is_capture_mode

        # Q8KV8 q-prep/indexer overlap handshake (see the fork site below):
        # True between the alt-stream fork and its consumption in the born
        # block; also suppresses the duplicate split/rope on that path.
        self._q8kv8_qprep_overlap_pending = False
        self._kv_cache_saved_early = False
        attention_output_gate = (
            self.prepare_attention_output_gate(hidden_states)
            if hasattr(self, "prepare_attention_output_gate")
            else None
        )

        cp_overlap = (
            DSAInterleaveCPIndexerOverlap(self, forward_batch)
            if self.use_dsa
            and is_interleave_extend(forward_batch)
            # The overlap helper calls the native indexer CUDA entry directly.
            and getattr(self.run_mla_indexer, "__func__", None)
            is DeepseekMLAForwardMixin.run_mla_indexer
            else None
        )
        fuse_bmm_attention = (
            self.q_lora_rank is not None
            and self._can_fuse_bmm_into_attention(forward_batch)
            and (cp_overlap is None or cp_overlap.can_fuse_bmm)
        )
        # --dcp-replicate-q-proj: project full-head Q locally from pre-gathered
        # weights and skip the per-layer Q all-gather.
        q_replicate_active = (
            self.is_dcp_q_replicate_phase(forward_batch)
            and not self.use_deep_gemm_bmm
            and self.w_kc_qrep is not None
        )
        if q_replicate_active:
            # force standard absorb so the full-head w_kc bmm runs
            fuse_bmm_attention = False
        q_lora = None
        topk_indices = None
        q_nope = None
        q_pe = None
        k_pe = None
        q_nope_out_alt = None
        fusion_plan: Optional[MlaBmmFusionPlan] = None
        h26_pre_idx = None
        if (
            _H26_PRELAUNCH
            and self.use_dsa
            and self.q_lora_rank is not None
            and get_is_capture_mode()
            and (
                forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            )
            and self.should_run_indexer(prev_topk_indices)
            and hasattr(self.indexer, "h26_prelaunch")
        ):
            # SGLANG_OPT_DSA_INDEXER_PRELAUNCH: x-only indexer ops forked from the layer input, before fused_a
            h26_pre_idx = self.indexer
            h26_pre_idx.h26_prelaunch(hidden_states)
        if getattr(self, "_h143_on", False):
            # SGLANG_OPT_NEXTN_DRAFT_ATTN_FRONT: the draft decode front (q/kv norms, q_b, w_kc absorb, E4M3 q cast and KV
            # write) in one PDL launch after FA; the same outputs as the H26 absorb-stream branch below.
            from sglang.srt.models.deepseek_common import h143_dfront as _h143

            (
                q_nope,
                q_pe,
                k_pe,
                k_nope,
                q_nope_out_alt,
                topk_indices,
                latent_cache,
            ) = _h143.qprep(
                self,
                get_attn_tp_context().fetch_qkv_latent(),
                forward_batch,
                prev_topk_indices,
            )
        elif self.q_lora_rank is not None:
            qa_input = get_attn_tp_context().fetch_qkv_latent()
            q, latent_cache = (
                qa_input.split(
                    [self.q_lora_rank, self.kv_lora_rank + self.qk_rope_head_dim],
                    dim=-1,
                )
            )
            k_nope = latent_cache[..., : self.kv_lora_rank]

            # overlap qk norm
            h89_kvn_ev = None
            h89_qn_ev = None
            if (
                (
                    getattr(self, "_qa6_state", None) is not None
                    if C1 else getattr(self, "_tp4_batch_pair", False)
                )
                and self.alt_stream is not None
                and get_is_capture_mode()
                and forward_batch.forward_mode.is_target_verify()
                and not _h89_iq.norm_enabled()
                and qa_input.ndim == 2
                and qa_input.shape[0] in ((6,) if C1 else (6, 12, 18, 24, 30))
                and qa_input.shape[1] == 2048
                and qa_input.dtype == torch.bfloat16
                and qa_input.is_contiguous()
                and qa_input.device == self.q_a_layernorm.weight.device
                and qa_input.data_ptr() % 16 == 0
            ):
                if C1:
                    from sglang.srt.models.deepseek_common.qa6 import pair_norm
                else:
                    from sglang.srt.models.deepseek_common.glm_batch_norm import pair_norm

                q, k_nope = pair_norm(
                    qa_input,
                    self.q_a_layernorm.weight,
                    self.kv_a_layernorm.weight,
                    float(self.q_a_layernorm.variance_epsilon),
                    float(self.kv_a_layernorm.variance_epsilon),
                )
                log_dispatch_once(
                    "qa6_norm" if C1 else "glm_batch_norm", __file__, rows=qa_input.shape[0]
                )
                self.alt_stream.wait_stream(torch.cuda.current_stream())
            elif self.alt_stream is not None and get_is_capture_mode():
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                iqn = (
                    h26_pre_idx is not None
                    and _h89_iq.norm_enabled()
                    and _h89_iq.usable(self.indexer, hidden_states, q)
                )
                if iqn:
                    # SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM: the indexer's IQ kernel norms the raw q_a itself; the q norm (for
                    # q_b) runs on alt_stream. Every main-stream consumer of q waits on h89_qn_ev.
                    q_raw = q
                    with torch.cuda.stream(self.alt_stream):
                        q = self.q_a_layernorm(q)
                        h89_qn_ev = torch.cuda.Event()
                        h89_qn_ev.record(self.alt_stream)
                    self.indexer._h89_qraw = (
                        q_raw,
                        self.q_a_layernorm.weight,
                        float(self.q_a_layernorm.variance_epsilon),
                        h89_qn_ev,
                    )
                else:
                    q = self.q_a_layernorm(q)
                with torch.cuda.stream(self.alt_stream):
                    k_nope = self.kv_a_layernorm(k_nope)
                if _h89_kvn_defer() or iqn:
                    # SGLANG_OPT_DSA_DEFER_KV_NORM_JOIN: do not join the kv norm into the main stream here: the
                    # q chain (wq_b -> q path -> logits, or q_b) only needs q. Every k_nope consumer
                    # below runs on alt_stream (stream-ordered after the norm), or waits on this event.
                    h89_kvn_ev = torch.cuda.Event()
                    h89_kvn_ev.record(self.alt_stream)
                else:
                    current_stream.wait_stream(self.alt_stream)
            else:
                q = self.q_a_layernorm(q)
                k_nope = self.kv_a_layernorm(k_nope)

            # q_lora needed by indexer
            if self.use_dsa:
                if q_lora is None:
                    q_lora = q

            # Q projection/absorb is independent of the indexer in decode and verify.
            if (
                self.alt_stream is not None
                and get_is_capture_mode()
                and (
                    forward_batch.forward_mode.is_decode_or_idle()
                    or (
                        self.dsa_decode_absorb_under_indexer
                        and (
                            forward_batch.forward_mode.is_target_verify()
                            or (
                                self.dsa_absorb_under_indexer_draft_extend
                                and forward_batch.forward_mode.is_draft_extend_v2()
                            )
                        )
                    )
                )
                and q_lora is not None
                and (not q_replicate_active or self.dsa_decode_absorb_under_indexer)
            ):
                current_stream = torch.cuda.current_stream()
                self.alt_stream.wait_stream(current_stream)
                # Decode only (the draft's decode steps, which reuse the extend's top-k and run no
                # indexer): in verify / draft extend the absorb chain must stay behind the indexer's
                # GEMMs on alt_stream, or it takes their SMs (measured: wk starts 9 us late).
                h26 = (
                    _H26_ABSORB_STREAM
                    and forward_batch.forward_mode.is_decode_or_idle()
                    and self.dsa_decode_absorb_under_indexer
                    and not q_replicate_active
                    and self._decode_absorb_on_alt_stream()
                    and uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend)
                    and self.rotary_emb is None
                )
                if h26:
                    h26_fork = torch.cuda.Event()
                    h26_fork.record(current_stream)
                if not self.dsa_decode_absorb_under_indexer:
                    k_nope = k_nope.unsqueeze(1)
                if _H146_ABS6:
                    from sglang.srt.layers import h146_gate as _h146_gate

                    _h146_gate.clear()
                h143_ran_idx = self.should_run_indexer(prev_topk_indices)
                if h143_ran_idx:
                    topk_indices = self.run_mla_indexer(
                        hidden_states, q_lora, positions, forward_batch
                    )
                else:
                    # skip_topk reuses prev layer's indices; mirror into this
                    # layer's slot so the captured buffer matches what's used.
                    topk_indices = maybe_capture_indexer_topk(
                        self.layer_id, prev_topk_indices
                    )
                if h26_pre_idx is not None:
                    h26_pre_idx.h26_join()
                if h26:
                    # Captured after the indexer, as below, but on two fresh streams forked from the
                    # norms: the q chain does not wait for the indexer's alt-stream k-pool write, and the
                    # KV write does not wait for the q chain.
                    abs_s, kv_s = _h26_streams()
                    abs_s.wait_event(h26_fork)
                    kv_s.wait_event(h26_fork)
                    if h89_kvn_ev is not None:
                        kv_s.wait_event(h89_kvn_ev)
                    k_nope = k_nope.unsqueeze(1)
                    with torch.cuda.stream(kv_s):
                        k_pe_kv = latent_cache[..., self.kv_lora_rank :].unsqueeze(1)
                        get_token_to_kv_pool().set_mla_kv_buffer(
                            self.attn_mqa,
                            KVWriteLoc.for_batch(forward_batch),
                            k_nope,
                            k_pe_kv,
                        )
                        self._kv_cache_saved_early = True
                    if _H143_DQSTREAM and not h143_ran_idx:
                        abs_s = current_stream
                    with torch.cuda.stream(abs_s):
                        q = self.q_b_proj_forward(q)
                        q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                        q_nope_out_alt = torch.bmm(
                            q_nope.transpose(0, 1), self.w_kc
                        ).transpose(0, 1)
                        if (
                            _DSA_QFP8_ON_ALT
                            and k_pe.shape[-1] == 0
                            and get_attn_backend().kv_cache_dtype == torch.float8_e4m3fn
                        ):
                            q_fp8 = torch.empty(
                                q_nope_out_alt.shape,
                                dtype=torch.float8_e4m3fn,
                                device=q_nope_out_alt.device,
                            )
                            q_fp8.copy_(q_nope_out_alt)
                            q_nope_out_alt = q_fp8
                    if abs_s is not current_stream:
                        current_stream.wait_stream(abs_s)
                    current_stream.wait_stream(kv_s)
                    if h89_kvn_ev is not None:
                        current_stream.wait_stream(self.alt_stream)
                elif self.dsa_decode_absorb_under_indexer:
                    # Captured after the indexer: replay follows the first-captured
                    # parent's stream; alt first would run the layer's rest on a new one.
                    with torch.cuda.stream(self.alt_stream):
                        k_nope = k_nope.unsqueeze(1)
                        h146_out = None
                        if (
                            _H146_ABS6
                            and not q_replicate_active
                            and _DSA_QFP8_ON_ALT
                            and self.rotary_emb is None
                            and getattr(self, "_h146_state", None) is not None
                            and uses_raw_fp8_dsa_kv_layout(
                                get_exec().kernel.dsa_decode_backend
                            )
                            and get_attn_backend().kv_cache_dtype
                            == torch.float8_e4m3fn
                        ):
                            # SGLANG_OPT_DSA_VERIFY_ABSORB_ONE_LAUNCH: q_b + w_kc absorb + E4M3 q cast + E4M3 KV write in one
                            # clustered launch on this stream (target verify, M <= 8); None: stock below.
                            from sglang.srt.models.deepseek_common import h146_abs6 as _h146

                            h146_out = _h146.try_run(
                                self, q, k_nope, latent_cache, forward_batch,
                                alt_stream=self.alt_stream,
                            )
                        if h146_out is not None:
                            q_nope, q_pe, k_pe, q_nope_out_alt = h146_out
                            self._kv_cache_saved_early = True
                        else:
                            q = (
                                self.q_b_proj_replicated_forward(q)
                                if q_replicate_active
                                else self.q_b_proj_forward(q)
                            )
                        if h146_out is None and self._decode_absorb_on_alt_stream():
                            q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                            w_kc = self.w_kc_qrep if q_replicate_active else self.w_kc
                            if uses_raw_fp8_dsa_kv_layout(
                                get_exec().kernel.dsa_decode_backend
                            ):
                                # The raw-FP8 DSA route concats and casts q itself;
                                # a bf16 [nope | rope] buffer adds a q_pe copy.
                                q_nope_out_alt = torch.bmm(
                                    q_nope.transpose(0, 1), w_kc
                                ).transpose(0, 1)
                                if (
                                    _DSA_QFP8_ON_ALT
                                    and self.rotary_emb is None
                                    and k_pe.shape[-1] == 0
                                    and get_attn_backend().kv_cache_dtype
                                    == torch.float8_e4m3fn
                                ):
                                    q_fp8 = torch.empty(
                                        q_nope_out_alt.shape,
                                        dtype=torch.float8_e4m3fn,
                                        device=q_nope_out_alt.device,
                                    )
                                    q_fp8.copy_(q_nope_out_alt)
                                    q_nope_out_alt = q_fp8
                            else:
                                q_all = q_nope.new_empty(
                                    q_nope.shape[:2]
                                    + (self.kv_lora_rank + self.qk_rope_head_dim,)
                                )
                                torch.bmm(
                                    q_nope.transpose(0, 1),
                                    w_kc,
                                    out=q_all.transpose(0, 1)[..., : self.kv_lora_rank],
                                )
                                q_all[..., self.kv_lora_rank :].copy_(q_pe)
                                q_nope_out_alt = q_all[..., : self.kv_lora_rank]
                                q_pe = q_all[..., self.kv_lora_rank :]
                            if self.rotary_emb is None:
                                get_token_to_kv_pool().set_mla_kv_buffer(
                                    self.attn_mqa,
                                    KVWriteLoc.for_batch(forward_batch),
                                    k_nope,
                                    k_pe,
                                )
                                self._kv_cache_saved_early = True
                else:
                    # Issued after the indexer so the join stays on the main lane at graph replay.
                    with torch.cuda.stream(self.alt_stream):
                        q = self.q_b_proj_forward(q)
                current_stream.wait_stream(self.alt_stream)
            else:
                if h89_kvn_ev is not None:
                    torch.cuda.current_stream().wait_event(h89_kvn_ev)
                if h89_qn_ev is not None:
                    torch.cuda.current_stream().wait_event(h89_qn_ev)
                    self.indexer._h89_qraw = None
                k_nope = k_nope.unsqueeze(1)
                if q_replicate_active:
                    # full-head Q from the gathered weight (skips Q all-gather)
                    q = self.q_b_proj_replicated_forward(q)
                else:
                    q = self.q_b_proj_forward(q)

                # Hoist these above the DSA indexer split op so the indexer
                # and the composite bmm+attention split op are adjacent in FX.
                if fuse_bmm_attention:
                    q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                    fusion_plan = self._make_mla_bmm_fusion_plan(q, q_nope)

                # Q8KV8 q-prep/indexer overlap (opt-in): the born-fp8 q-prep
                # chain (split -> rope -> fused absorbed-bmm+cast, ~173us)
                # and the indexer chain both fork from the q_a_layernorm
                # output and never touch each other's tensors, so the q-prep
                # can run on alt_stream underneath the indexer.  The fork
                # must be enqueued BEFORE the indexer (a later wait_stream
                # would serialize behind it).  The born predicate itself
                # guarantees eager-only and the plain-rope branch (all fused
                # /skip-rope variants make it return None), so applying rope
                # here is exactly what the skipped block below would do.
                if (
                    _ENABLE_DSA_Q8KV8_QPREP_OVERLAP
                    and _ENABLE_DSA_Q8KV8_BORN_FP8_Q
                    and fusion_plan is None
                    and self.alt_stream is not None
                    and q_lora is not None
                    and self.rotary_emb is not None
                    and getattr(self.prepare_mla_qkv, "__func__", None)
                    is DeepseekMLAForwardMixin.prepare_mla_qkv
                ):
                    _born_backend_early = self._q8kv8_born_fp8_q_backend(
                        forward_batch, llama_4_scaling
                    )
                    if _born_backend_early is not None:
                        q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)
                        q_pe, k_pe = self.rotary_emb(positions, q_pe, k_pe)
                        _q_fp8 = _born_backend_early.q8kv8_acquire_born_q_buffer(
                            q_nope.shape[0],
                            self.num_local_heads,
                            self.kv_lora_rank + self.qk_rope_head_dim,
                            q_nope.device,
                        )
                        self.alt_stream.wait_stream(torch.cuda.current_stream())
                        with torch.cuda.stream(self.alt_stream):
                            absorbed_bmm_concat_cast_q_fp8(
                                _q_fp8,
                                q_nope,
                                self.w_kc,
                                q_pe,
                                self.num_local_heads,
                            )
                        self._q8kv8_qprep_overlap_pending = True

                if q_lora is not None:
                    if self.should_run_indexer(prev_topk_indices):
                        if cp_overlap is not None:
                            topk_indices = cp_overlap.run_indexer(
                                x=hidden_states,
                                q_lora=q_lora,
                                positions=positions,
                                forward_batch=forward_batch,
                                layer_id=self.layer_id,
                                k_nope=k_nope,
                                latent_cache=latent_cache,
                            )
                        else:
                            topk_indices = self.run_mla_indexer(
                                hidden_states, q_lora, positions, forward_batch
                            )
                    else:
                        topk_indices = maybe_capture_indexer_topk(
                            self.layer_id, prev_topk_indices
                        )
                    if h26_pre_idx is not None:
                        h26_pre_idx.h26_join()
        else:
            if q_replicate_active:
                q = self.q_b_proj_replicated_forward(hidden_states)
            else:
                q = self.q_proj(hidden_states)[0].view(
                    -1, self.num_local_heads, self.qk_head_dim
                )
            latent_cache = self.kv_a_proj_with_mqa(hidden_states)[0]
            k_nope = latent_cache[..., : self.kv_lora_rank]
            k_nope = self.kv_a_layernorm(k_nope).unsqueeze(1)

        if q_nope is None:
            q_nope, q_pe, k_pe = self._split_q_nope_pe(q, latent_cache)

        _kvb_q = None
        born_q_backend = None
        if (
            _ENABLE_DSA_Q8KV8_BORN_FP8_Q
            and fusion_plan is None
            and q_nope.dtype == torch.bfloat16
        ):
            born_q_backend = self._q8kv8_born_fp8_q_backend(
                forward_batch, llama_4_scaling
            )
        if q_nope_out_alt is not None:
            q_nope_out = q_nope_out_alt
        elif q_replicate_active:
            # full-head absorb with the pre-gathered w_kc (q_nope already full-head)
            q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc_qrep).transpose(
                0, 1
            )
        elif getattr(self, "_kimi_split_gguf_kv_b", False):
            from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

            k_type = int(self.k_b_qweight_type.weight_type)
            q_nope_out = torch.stack(
                [
                    fused_mul_mat_gguf(q_nope[:, head], self.k_b_qweight[head], k_type)
                    for head in range(self.num_local_heads)
                ],
                dim=1,
            )
        elif fusion_plan is not None:
            # The composite split op fills q_nope_out_buf and attention reads
            # this transposed alias directly.
            q_nope_out = fusion_plan.q_nope_out_view
        elif born_q_backend is not None:
            # Born-fp8 q: skip the bf16 absorbed bmm entirely; the fused
            # bmm+concat+cast kernel (launched after rope below) writes the
            # fp8 q directly into the q8kv8 backend buffer.
            q_nope_out = None
        else:
            kv_b_lora = kv_b_lora_correction(self)
            if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                # Fork the kv_b q-correction A-step onto the LoRA side stream to overlap the bmm.
                from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                    kv_b_lora_q_prepare,
                )

                _kvb_q = kv_b_lora_q_prepare(self, q_nope)
            elif kv_b_lora == "v2":
                from sglang.srt.lora.dense import mla_correction

                _kvb_q = mla_correction.prepare_q_correction(self, q_nope)

            if self.use_deep_gemm_bmm:
                (
                    q_nope_val,
                    q_nope_scale,
                    masked_m,
                    expected_m,
                    aligned_m,
                ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                    q_nope.transpose(0, 1)
                )
                q_nope_out = q_nope.new_empty(
                    (self.num_local_heads, aligned_m, self.kv_lora_rank)
                )
                deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                    (q_nope_val, q_nope_scale),
                    (self.w_kc, self.w_scale_k),
                    q_nope_out,
                    masked_m,
                    expected_m,
                )
                q_nope_out = q_nope_out[:, :expected_m, :]
            elif self.w_kc.dtype == torch.float8_e4m3fn and not _is_sail:
                if _is_cpu:
                    q_nope_out = torch.bmm(
                        q_nope.to(torch.bfloat16).transpose(0, 1),
                        self.w_kc.to(torch.bfloat16) * self.w_scale,
                    )
                else:
                    # fix bmm_fp8 error under cublas12.9 caused by bumpallocator, detail in pr#11612
                    q_nope_val, q_nope_scale = per_tensor_quant_mla_fp8(
                        q_nope.transpose(0, 1),
                        (
                            torch.zeros((1,), dtype=torch.float32, device=q_nope.device)
                            if _is_cublas_ge_129
                            else zero_allocator.allocate(1)
                        ),
                    )
                    q_nope_out = bmm_fp8(
                        q_nope_val,
                        self.w_kc,
                        q_nope_scale,
                        self.w_scale,
                        torch.bfloat16,
                    )
            else:
                q_nope_out = torch.bmm(q_nope.transpose(0, 1), self.w_kc)

            q_nope_out = q_nope_out.transpose(0, 1)
            if _SGLANG_EXPERIMENTAL_LORA_OPTI:
                from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                    kv_b_lora_q_apply,
                )

                q_nope_out = kv_b_lora_q_apply(self, q_nope, q_nope_out, _kvb_q)
            elif kv_b_lora == "v2":
                q_nope_out = mla_correction.apply_correction(_kvb_q, q_nope_out)
            elif kv_b_lora == "legacy":
                from sglang.srt.lora import deepseek_mla_correction

                q_nope_out = deepseek_mla_correction.apply_q_correction(
                    self, q_nope, q_nope_out
                )

        fuse_rope_for_trtllm_mla = self._fuse_rope_for_trtllm_mla(forward_batch)
        if (
            self.rotary_emb is not None
            and not fuse_rope_for_trtllm_mla
            # Already applied at the q-prep/indexer overlap fork.
            and not self._q8kv8_qprep_overlap_pending
        ):
            q_nope_out, q_pe, k_nope, k_pe = self.prepare_mla_qkv(
                positions, q_nope_out, q_pe, k_nope, k_pe, forward_batch
            )

        if born_q_backend is not None:
            # Born-fp8 q (SGLANG_ENABLE_DSA_Q8KV8_BORN_FP8_Q): one fused
            # kernel replaces bmm -> bf16 q_nope_out ->
            # concat_and_cast_q_fp8_pad.  q_nope is the pre-absorb bf16 view
            # (rope only touched the disjoint q_pe columns) and q_pe carries
            # the post-rope values.  The stash is consumed by
            # _forward_flashmla_sparse_q8kv8; q_nope_out becomes a
            # NaN-poisoned shape-only sentinel.
            num_tokens = q_nope.shape[0]
            if self._q8kv8_qprep_overlap_pending:
                # q_fp8 was produced on alt_stream at the fork above; join so
                # everything downstream (incl. the next layer's fork, which
                # reuses the single born-q slot) orders after it.
                torch.cuda.current_stream().wait_stream(self.alt_stream)
                self._q8kv8_qprep_overlap_pending = False
            else:
                q_fp8 = born_q_backend.q8kv8_acquire_born_q_buffer(
                    num_tokens,
                    self.num_local_heads,
                    self.kv_lora_rank + self.qk_rope_head_dim,
                    q_nope.device,
                )
                absorbed_bmm_concat_cast_q_fp8(
                    q_fp8, q_nope, self.w_kc, q_pe, self.num_local_heads
                )
            born_q_backend.q8kv8_stash_born_q(
                padded_extend_real_tokens(q_nope.shape[0], forward_batch) or num_tokens,
                self.attn_mqa.layer_id,
            )
            q_nope_out = born_q_backend.q8kv8_born_q_sentinel(
                num_tokens, self.num_local_heads, self.kv_lora_rank, q_nope.device
            )

        if cp_overlap is not None:
            q_nope_out, q_pe, k_nope, k_pe, topk_indices = cp_overlap.prepare_qkv(
                q_nope_out,
                q_pe,
                k_nope,
                k_pe,
                topk_indices,
                defer_materialization=fuse_rope_for_trtllm_mla,
            )
        else:
            k_nope, k_pe = prepare_kv_for_attention(
                self,
                forward_batch,
                k_nope,
                k_pe,
                defer_materialization=fuse_rope_for_trtllm_mla,
            )

        # all_gather q_pe, q_nope_out,take tp8 as an example， q_pe [B, H, ROPE_DIM], q_nope_out [B, H, NOPE_DIM] gathered to [B, H * dcp_world_size, ROPE_DIM] [B, H * dcp_world_size, NOPE_DIM] for decode batch, and all gather k_pe, k_nope for extend batch.
        if self.dcp_size > 1:
            if self.is_dcp_mla_decode_phase(forward_batch):
                if not q_replicate_active:
                    q_nope_out, q_pe = all_gather_q_for_mla_decode(
                        q_nope_out=q_nope_out,
                        q_pe=q_pe,
                    )
            elif forward_batch.forward_mode.is_extend():
                # for extend, gather kv
                if not self.use_dsa:
                    bcg_dcp_extend_kv_gather(
                        get_token_to_kv_pool(),
                        self.attn_mqa,
                        forward_batch,
                        self.kv_lora_rank,
                        k_nope,
                        k_pe,
                    )
            else:
                logger.warning(
                    f"not supported forward_mode {forward_batch.forward_mode}"
                )

        return (
            q_pe,
            k_pe,
            q_nope_out,
            k_nope,
            forward_batch,
            zero_allocator,
            positions,
            topk_indices,
            llama_4_scaling,
            fusion_plan,
            # Bailing's DsV3MLA appends its own gate to inner_state, so this
            # slot is emitted only for models owning the gate hook.
            *(
                (attention_output_gate,)
                if hasattr(self, "prepare_attention_output_gate")
                else ()
            ),
        )

    def forward_absorb_core(
        self: DeepseekV2AttentionMLA,
        q_pe,
        k_pe,
        q_nope_out,
        k_nope,
        forward_batch,
        zero_allocator,
        positions,
        topk_indices,
        llama_4_scaling,
        fusion_plan: Optional[MlaBmmFusionPlan] = None,
        attention_output_gate: Optional[torch.Tensor] = None,
    ):
        save_kv_cache = not self._kv_cache_saved_early

        if self.current_attention_backend in FORWARD_ABSORB_CORE_ATTENTION_BACKENDS:
            extra_args = {}
            if getattr(self, "learnable_sink_param", None) is not None:
                extra_args["attn_sink"] = self.learnable_sink_param
            if q_pe is not None and self._fuse_rope_for_trtllm_mla(forward_batch):
                extra_args.update(
                    cos_sin_cache=self.rotary_emb.cos_sin_cache,
                    is_neox=self.rotary_emb.is_neox_style,
                    llama_4_scaling=llama_4_scaling,
                )
            # SailFlashMLABackend consumes the split q/k and has no
            # llama_4_scaling argument of its own, so scale both halves before
            # dispatch. The concat branch below scales the joined q instead.
            if (
                llama_4_scaling is not None
                and self.current_attention_backend == "flashmla"
            ):
                q_nope_out *= llama_4_scaling
                if q_pe is not None:
                    q_pe *= llama_4_scaling
            if fusion_plan is not None:
                self._eager_bmm_attention(
                    fusion_plan.q_nope_t,
                    self.w_kc,
                    fusion_plan.q_nope_out_buf,
                    q_nope_out,
                    k_nope,
                    fusion_plan.attn_output_buf,
                    save_kv_cache,
                    q_pe,
                    k_pe,
                    cos_sin_cache=extra_args.get("cos_sin_cache"),
                    is_neox=extra_args.get("is_neox"),
                    llama_4_scaling=extra_args.get("llama_4_scaling"),
                    topk_indices=topk_indices,
                )
                attn_output = fusion_plan.attn_output_buf
            elif self.is_dcp_mla_decode_phase(forward_batch):
                # set return_lse=True to correct attn_output
                attn_output, lse = self.attn_mqa_for_dcp_decode(
                    q_nope_out,
                    k_nope,
                    k_nope,
                    forward_batch,
                    save_kv_cache=save_kv_cache,
                    q_rope=q_pe,
                    k_rope=k_pe,
                    **extra_args,
                    **(
                        dict(topk_indices=topk_indices)
                        if topk_indices is not None
                        else {}
                    ),
                )
            else:
                # SGLANG_OPT_DSA_FUSED_SPARSE_MLA_W_UV: the DSA backend may leave its split merge to the W_UV projection below
                # (dsa/h67_smla.py), only when that projection is the plain BF16 bmm.
                _h67_smla.DEFER[0] = _h67_smla.MVC and self._h67_mvc_ok()
                if _h67_smla.PREFETCH:
                    _h67_smla.PF_WEIGHTS[0] = (
                        getattr(self.o_proj, "weight", None),
                        self.w_vc,
                    )
                try:
                    attn_output = self.attn_mqa(
                        q_nope_out,
                        k_nope,
                        k_nope,
                        forward_batch,
                        save_kv_cache=save_kv_cache,
                        q_rope=q_pe,
                        k_rope=k_pe,
                        **extra_args,
                        **(
                            dict(topk_indices=topk_indices)
                            if topk_indices is not None
                            else {}
                        ),
                    )
                finally:
                    _h67_smla.DEFER[0] = False
                    _h67_smla.PF_WEIGHTS[0] = None
        else:
            q = torch.cat([q_nope_out, q_pe], dim=-1)
            k = torch.cat([k_nope, k_pe], dim=-1)

            # Apply llama 4 scaling if provided
            if llama_4_scaling is not None:
                q *= llama_4_scaling

            attn_output = self.attn_mqa(
                q,
                k,
                k_nope,
                forward_batch,
                save_kv_cache=save_kv_cache,
                **(dict(topk_indices=topk_indices) if topk_indices is not None else {}),
            )

        dcp_v_projected = False
        # correct attn_output with respect to lse from other ranks
        if self.is_dcp_mla_decode_phase(forward_batch):
            attn_output = attn_output.view(
                -1,
                self.num_local_heads * self.dcp_size,
                self.kv_lora_rank,
            )
            if get_in_autotune_dummy_run():
                # The synthetic FlashInfer MoE autotune pass discards model
                # outputs. Avoid an unnecessary cross-node MNNVL exchange of
                # zero attention partials.
                attn_output = _select_local_dcp_heads_for_autotune(
                    attn_output, self.num_local_heads
                )
            else:
                dcp_comm_backend = get_parallel().dcp_comm_backend
                is_lse_base_on_e = is_mla_dcp_lse_base_on_e(
                    self.current_attention_backend
                )
                if dcp_comm_backend in ("a2a", "fi_a2a"):
                    # A head's linear V projection commutes with its LSE-weighted
                    # reduction. Exchange the narrower projected partials.
                    if (
                        self.dcp_v_preproject
                        and self.use_dsa
                        and (
                            # gfx950: the unprojected xGMI exchange bottlenecks decode
                            attn_output.shape[0] >= (32 if _is_gfx95_supported else 512)
                            # the push-combine reduce wins at any batch size
                            or dcp_push_combine_fits(
                                attn_output.shape[0] * self.num_local_heads
                            )
                        )
                        and self.w_vc is not None
                        and self.w_vc.dtype == torch.bfloat16
                        and not self.use_deep_gemm_bmm
                        and self.v_head_dim < self.kv_lora_rank
                        and not _SGLANG_EXPERIMENTAL_LORA_OPTI
                        and not is_kv_b_lora_active(self)
                    ):
                        weights = self._dcp_v_weights
                        if (
                            weights is None
                            and not torch.cuda.is_current_stream_capturing()
                        ):
                            weights = self._prepare_dcp_v_weights(
                                get_parallel().dcp_group
                            )
                        if weights is not None:
                            attn_output = torch.bmm(
                                attn_output.transpose(0, 1), weights
                            ).transpose(0, 1)
                            dcp_v_projected = True
                    reduced = None
                    if dcp_v_projected:
                        # One kernel pushes the peers' heads over NVLink and
                        # combines this rank's by LSE.
                        reduced = dcp_push_combine_reduce(
                            attn_output,
                            lse,
                            get_parallel().dcp_group,
                            is_lse_base_on_e=is_lse_base_on_e,
                        )
                    if reduced is not None:
                        attn_output = reduced.view(
                            -1, self.num_local_heads, self.v_head_dim
                        )
                    else:
                        # A2A exchange of head partials + LSE, then local Triton combine.
                        if not (self.use_dsa and dsa_shards_index_k()):
                            # K3.1's DSA partials are strided views the pack reads as is
                            attn_output = attn_output.contiguous()
                            lse = lse.contiguous()
                        attn_output = dcp_a2a_lse_reduce(
                            attn_output,
                            lse,
                            get_parallel().dcp_group,
                            is_lse_base_on_e=is_lse_base_on_e,
                            comm_backend=dcp_comm_backend,
                        )
                else:
                    attn_output = cp_lse_ag_out_rs_mla(
                        attn_output,
                        lse,
                        get_parallel().dcp_group,
                        is_lse_base_on_e=is_lse_base_on_e,
                    )
                    attn_output = attn_output.transpose(0, 1)
        if dcp_v_projected:
            return _finish_absorb_output(
                self, attn_output.flatten(1, 2), attention_output_gate, topk_indices
            )
        attn_output = attn_output.view(-1, self.num_local_heads, self.kv_lora_rank)

        _kvb_v = None
        kv_b_lora = kv_b_lora_correction(self)
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            # Fork the kv_b v-correction A-step onto the LoRA side stream to overlap the bmm.
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_prepare,
            )

            _kvb_v = kv_b_lora_v_prepare(self, attn_output)
        elif kv_b_lora == "v2":
            from sglang.srt.lora.dense import mla_correction

            _kvb_v = mla_correction.prepare_v_correction(self, attn_output)

        attn_bmm_output = self.project_mla_values(attn_output, zero_allocator)
        if _SGLANG_EXPERIMENTAL_LORA_OPTI:
            from sglang.srt.lora.trtllm_lora_temp.deepseek_mla_correction import (
                kv_b_lora_v_apply,
            )

            attn_bmm_output = kv_b_lora_v_apply(
                self, attn_output, attn_bmm_output, _kvb_v
            )
        elif kv_b_lora == "v2":
            attn_bmm_output = mla_correction.apply_correction(_kvb_v, attn_bmm_output)
        elif kv_b_lora == "legacy":
            from sglang.srt.lora import deepseek_mla_correction

            attn_bmm_output = deepseek_mla_correction.apply_v_correction(
                self, attn_output, attn_bmm_output
            )
        return _finish_absorb_output(
            self, attn_bmm_output, attention_output_gate, topk_indices
        )

    def _h67_mvc_ok(self: DeepseekV2AttentionMLA) -> bool:
        """The W_UV projection after attn_mqa is project_mla_values' plain BF16 torch.bmm with no LoRA correction."""
        return (
            not getattr(self, "_kimi_split_gguf_kv_b", False)
            and not self.use_deep_gemm_bmm
            and not _is_musa
            and not _is_cpu
            and not _SGLANG_EXPERIMENTAL_LORA_OPTI
            and kv_b_lora_correction(self) is None
            and _h67_smla.mvc_eligible(
                self.w_vc, self.num_local_heads, self.v_head_dim, self.kv_lora_rank
            )
        )

    def project_mla_values(
        self: DeepseekV2AttentionMLA,
        attn_output: torch.Tensor,
        zero_allocator: BumpAllocator,
    ) -> torch.Tensor:
        """Expand latent values before LoRA correction and output gating.

        MLA_ROCM uses its own projection and bypasses this hook.
        """
        if getattr(self, "_kimi_split_gguf_kv_b", False):
            from sglang.srt.layers.quantization.gguf import fused_mul_mat_gguf

            v_type = int(self.v_b_qweight_type.weight_type)
            attn_bmm_output = torch.stack(
                [
                    fused_mul_mat_gguf(
                        attn_output[:, head], self.v_b_qweight[head], v_type
                    )
                    for head in range(self.num_local_heads)
                ],
                dim=1,
            ).flatten(1, 2)
        elif self.use_deep_gemm_bmm:
            (
                attn_output_val,
                attn_output_scale,
                masked_m,
                expected_m,
                aligned_m,
            ) = per_token_group_quant_mla_deep_gemm_masked_fp8(
                attn_output.transpose(0, 1)
            )
            attn_bmm_output = attn_output.new_empty(
                (self.num_local_heads, aligned_m, self.v_head_dim)
            )
            deep_gemm_wrapper.grouped_gemm_nt_f8f8bf16_masked(
                (attn_output_val, attn_output_scale),
                (self.w_vc, self.w_scale_v),
                attn_bmm_output,
                masked_m,
                expected_m,
            )
            attn_bmm_output = (
                attn_bmm_output[:, :expected_m, :].transpose(0, 1).flatten(1, 2)
            )
        elif self.w_vc.dtype == torch.float8_e4m3fn and not _is_sail:
            if _is_cpu:
                attn_bmm_output = torch.bmm(
                    attn_output.to(torch.bfloat16).transpose(0, 1),
                    self.w_vc.to(torch.bfloat16) * self.w_scale,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
            else:
                attn_output_val, attn_output_scale = per_tensor_quant_mla_fp8(
                    attn_output.transpose(0, 1),
                    (
                        torch.zeros(
                            (1,), dtype=torch.float32, device=attn_output.device
                        )
                        if _is_cublas_ge_129
                        else zero_allocator.allocate(1)
                    ),
                )
                attn_bmm_output = bmm_fp8(
                    attn_output_val,
                    self.w_vc,
                    attn_output_scale,
                    self.w_scale,
                    torch.bfloat16,
                )
                attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        elif _is_musa:
            attn_bmm_output = torch.bmm(
                attn_output.to(torch.bfloat16).transpose(0, 1), self.w_vc
            )
            attn_bmm_output = attn_bmm_output.transpose(0, 1).flatten(1, 2)
        else:
            attn_bmm_output = torch.empty(
                (attn_output.shape[0], self.num_local_heads * self.v_head_dim),
                dtype=attn_output.dtype,
                device=attn_output.device,
            )
            if _h67_smla.MVC and _h67_smla.consume(
                attn_output, self.w_vc, attn_bmm_output, getattr(self, "w_vc_h67", None)
            ):
                return attn_bmm_output
            torch.bmm(
                attn_output.transpose(0, 1),
                self.w_vc,
                out=attn_bmm_output.view(
                    -1, self.num_local_heads, self.v_head_dim
                ).transpose(0, 1),
            )
        return attn_bmm_output

    def _fuse_rope_for_trtllm_mla(
        self: DeepseekV2AttentionMLA, forward_batch: ForwardBatch
    ) -> bool:
        """
        Check if we should skip rope and do fused rope+quantize for TRTLLM MLA decode in fp8_e4m3 path.
        """
        if self.rotary_emb is None:
            return False
        if self.current_attention_backend == "dsa":
            return (
                uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_decode_backend)
                or uses_raw_fp8_dsa_kv_layout(get_exec().kernel.dsa_prefill_backend)
            ) and get_attn_backend().kv_cache_dtype == torch.float8_e4m3fn

        return (
            self.rotary_emb is not None
            and self.current_attention_backend in ("trtllm_mla", "cutedsl_mla")
            and (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
            )
            and get_attn_backend().data_type == torch.float8_e4m3fn
        )

    @eager_on_graph
    def _eager_bmm_attention(
        self,
        q_nope_t: torch.Tensor,
        w_kc: torch.Tensor,
        q_nope_out_buf: torch.Tensor,
        q_nope_out_view: torch.Tensor,
        k_nope: torch.Tensor,
        attn_output_buf: torch.Tensor,
        save_kv_cache: bool,
        q_pe: torch.Tensor,
        k_pe: torch.Tensor,
        cos_sin_cache: Optional[torch.Tensor] = None,
        is_neox: Optional[bool] = None,
        llama_4_scaling: Optional[torch.Tensor] = None,
        topk_indices: Optional[torch.Tensor] = None,
    ) -> None:
        torch.bmm(q_nope_t, w_kc, out=q_nope_out_buf)
        self.attn_mqa._eager_attention.run_eager(
            q_nope_out_view,
            k_nope,
            k_nope,
            attn_output_buf,
            save_kv_cache,
            q_rope=q_pe,
            k_rope=k_pe,
            cos_sin_cache=cos_sin_cache,
            is_neox=is_neox,
            llama_4_scaling=llama_4_scaling,
            topk_indices=topk_indices,
        )
