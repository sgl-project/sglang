from __future__ import annotations

import collections
import concurrent.futures
import copy
import functools
import logging
import os
import threading
from contextlib import nullcontext
from typing import Iterable, List, Optional, Tuple, Union

import msgspec
import torch
import torch.nn.functional as F
from torch import nn

from sglang.kernels.ops.attention.dsv4 import fused_q_norm_rope, fused_rope_inplace
from sglang.kernels.ops.attention.dsv4.decode_glue import repeat_rows
from sglang.kernels.ops.attention.dsv4.wo_a import MAX_M as _FUSED_WO_A_MAX_TOKENS
from sglang.kernels.ops.attention.dsv4.wo_a import (
    can_use_fused_wo_a,
    fused_rope_wo_a_bf16,
)
from sglang.kernels.ops.quantization.fp8_block32_qdq import fp8_block32_quant_dequant
from sglang.kernels.ops.speculative.dspark.dspark_draft_model import CommitKvProj
from sglang.srt.configs.deepseek_v4 import DeepSeekV4Config
from sglang.srt.configs.draft_parallel import DraftParallelSpec, DraftTPExecution
from sglang.srt.distributed.device_communicators.vocab_gather import make_vocab_gather
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35
from sglang.srt.layers.attention.dsv4.unified_kv_gate import (
    is_unified_kv_triton,
)
from sglang.srt.layers.dp_attention import is_dp_attention_enabled
from sglang.srt.layers.dsv41_sm90 import dsv41_sm90_on
from sglang.srt.layers.layer_boundary import get_attn_tp_context, layer_stack
from sglang.srt.layers.layer_boundary.residual import batch as residual_batch
from sglang.srt.layers.layernorm import RMSNorm
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.moe.utils import get_num_fused_shared_experts
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.quantization.fp8_lm_head import (
    attach_fp8_lm_head,
    resolve_fp8_lm_head_use,
)
from sglang.srt.layers.quantization.modelslim.modelslim import (
    remap_dspark_weight_name_npu,
)
from sglang.srt.layers.quantization.mxfp8_input import Mxfp8SwizzledInput
from sglang.srt.layers.radix_attention import RadixAttention
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4TokenToKVPool
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import get_token_to_kv_pool
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_loader.utils import should_async_load
from sglang.srt.model_loader.weight_utils import default_weight_loader
from sglang.srt.models import deepseek_v4_attn_proj as dsv41_attn_proj
from sglang.srt.models import deepseek_v4_boundary as hc_boundary
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_common.utils import _is_cuda
from sglang.srt.models.deepseek_v4 import (
    DEEPSEEK_V4_STACKED_PARAMS_MAPPING,
    DeepseekV4CudaDecoderLayer,
    DeepseekV4ForCausalLM,
    DeepseekV4PlatformDecoderLayer,
    MqaAttentionBase,
    _apply_wo_a_bf16_matmul,
    _clone_if_runai_streamed_tensor,
    _dequant_fp8_wo_a_streaming,
    _fused_wo_a_arch_supported,
    _linear_accepts_block32_ue8m0,
    hc_head_torch,
    make_hc_head_params,
)
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDSparkMixin
from sglang.srt.models.dspark import (
    BaseDSparkMarkovHead,
    DSparkConfidenceHead,
    VocabShard,
    gather_and_crop_vocab,
    project_through_lm_head,
)
from sglang.srt.runtime_context import (
    get_parallel,
    get_platform,
)
from sglang.srt.speculative.dspark_components.dspark_config import (
    builds_confidence_head,
    get_dspark_sample_from_anchor,
    parse_dspark_draft_config,
    resolve_dsv4_dspark_num_stages,
)
from sglang.srt.utils import is_gfx1250_supported, is_npu

logger = logging.getLogger(__name__)

_PAD_NUM_HEADS = 64

_is_npu = is_npu()
_is_gfx1250_supported = is_gfx1250_supported()

if _is_npu:
    from sgl_kernel_npu.operators import norm as npu_norm_ops


def apply_rotary_emb(
    x: torch.Tensor, freqs_cis: torch.Tensor, inverse: bool = False
) -> torch.Tensor:
    y = x
    x = torch.view_as_complex(x.float().unflatten(-1, (-1, 2)))
    if inverse:
        freqs_cis = freqs_cis.conj()
    if x.ndim == 3:
        freqs_cis = freqs_cis.view(x.size(0), 1, x.size(-1))
    else:
        freqs_cis = freqs_cis.view(1, x.size(1), 1, x.size(-1))
    x = torch.view_as_real(x * freqs_cis).flatten(-2)
    y.copy_(x)
    return y


class DSparkAttention(MqaAttentionBase):
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
    ) -> None:
        super().__init__(
            config,
            layer_id,
            quant_config,
            prefix,
            compress_ratio=0,
            fuse_wqa_wkv=False,
            wo_a_fp8=False,
            wo_a_keeps_quant_config=False,
            wo_b_reduce_results=True,
            rope_original_seq_len=0,
        )
        assert self.compress_ratio == 0, (
            "DSpark draft attention requires compress_ratio == 0."
        )
        self.window_size = int(
            getattr(config, "sliding_window", None) or config.window_size
        )

        self.attn = RadixAttention(
            self.n_local_heads,
            self.head_dim,
            self.softmax_scale,
            num_kv_heads=1,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=add_prefix("attn", prefix),
        )

        # The draft rows' TP-local heads (8 at TP8) run as one FlashMLA row per
        # request instead of every row padded to 64 heads.
        self._pack_draft_heads = dsv41_sm90_on("decode") and get_platform().is_sm90
        self.alt_streams = alt_streams
        self._is_npu_arch22 = is_npu_arch22()
        platform = get_platform()
        self._multi_stream_bs_limit = (
            128
            if platform.is_blackwell
            else (
                192
                if platform.is_sm90
                and envs.SGLANG_OPT_DSV41_DECODE_MICRO_HYGIENE.get()
                else 64
            )
        )
        if _is_npu:
            self.register_buffer(
                "_q_post_norm_weight",
                torch.ones(self.head_dim),
                persistent=False,
            )

    def kv_proj_only(
        self, x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]
    ) -> torch.Tensor:
        kv, _ = self.wkv(x)
        return kv

    def _draft_prequant_enabled(self) -> bool:
        if not (
            _is_cuda
            and self.is_dsv41
            and dsv41_sm90_on("decode")
            and dsv41_sm90_on("fp8_gemm")
            and os.environ.get(
                "SGLANG_OPT_DSV41_DRAFT_PREQUANT",
                "1" if dsv41_sm90_on("decode") else "0",
            )
            == "1"
            and os.environ.get("SGLANG_OPT_DSV41_DRAFT_SM90_FAST", "1") != "0"
            and not torch._dynamo.is_compiling()
        ):
            return False
        from sglang.srt.batch_invariant_ops import is_batch_invariant_mode_enabled
        from sglang.srt.runtime_context import get_exec

        return not (
            is_batch_invariant_mode_enabled()
            or get_exec().deterministic.enable_deterministic_inference
        )

    def _wkv_wqa_accept_block32(self) -> bool:
        cached = self.__dict__.get("_wkv_wqa_accept_block32_cached")
        if cached is not None:
            return cached
        ok = (
            not self.fuse_wqa_wkv
            and _linear_accepts_block32_ue8m0(self.wkv, expected_k=self.hidden_size)
            and _linear_accepts_block32_ue8m0(self.wq_a, expected_k=self.hidden_size)
        )
        self.__dict__["_wkv_wqa_accept_block32_cached"] = ok
        return ok

    def _wqb_accepts_block32(self) -> bool:
        cached = self.__dict__.get("_wqb_accepts_block32_cached")
        if cached is not None:
            return cached
        ok = _linear_accepts_block32_ue8m0(self.wq_b, expected_k=self.q_lora_rank)
        self.__dict__["_wqb_accepts_block32_cached"] = ok
        return ok

    def _normalize_q_for_wqb(
        self, q: torch.Tensor
    ) -> Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]]:
        if (
            self._draft_prequant_enabled()
            and q.is_cuda
            and q.dtype == self.q_norm.weight.dtype == torch.bfloat16
            and q.ndim == 2
            and 0 < q.shape[0] <= 512
            and q.shape[1] == 1280
            and q.stride(1) == 1
            and self.q_norm.weight.is_contiguous()
            and not self.q_norm.cast_x_before_out_mul
            and self.q_norm.variance_size_override is None
            and self._wqb_accepts_block32()
        ):
            from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
                rmsnorm_block32_act_quant_ue8m0_mn_major,
            )

            return rmsnorm_block32_act_quant_ue8m0_mn_major(
                q,
                self.q_norm.weight,
                self.q_norm.variance_epsilon,
                emit_normed=False,
            )
        return self._normalize_q_lora(q)[1]

    def _store_block_kv(
        self,
        *,
        kv: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        attn_backend,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        if is_unified_kv_triton():
            # unified_kv: SWA K lives in the shared bf16 ring (swa_kv_pool is
            # None). Use the unified ring write target -- get_unified_swa_loc
            # recomputes it from live positions for multi-step draft decode.
            pool.set_unified_key_buffer_radix_fused_norm_rope(
                layer_id=self.layer_id,
                swa_loc=attn_backend.get_unified_swa_loc(forward_batch),
                kv=kv,
                kv_weight=self.kv_norm.weight.data,
                eps=self.eps,
                freqs_cis=self.freqs_cis,
                positions=positions,
            )
            return
        pool.set_swa_key_buffer_radix_fused_norm_rope(
            layer_id=self.layer_id,
            swa_loc=attn_backend.get_swa_out_cache_loc(forward_batch),
            kv=kv,
            kv_weight=self.kv_norm.weight.data,
            eps=self.eps,
            freqs_cis=self.freqs_cis,
            positions=positions,
        )

    def _compute_q(
        self,
        x: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]],
        positions: torch.Tensor,
        q_out: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        q, _ = self.wq_a(x)
        q_for_wqb = self._normalize_q_for_wqb(q)
        q, _ = self.wq_b(q_for_wqb)
        q = q.view(-1, self.n_local_heads, self.head_dim)
        # The no-head-norm path indexes complex RoPE frequencies, unsupported on arch22.
        if not self.q_head_norm and not self._is_npu_arch22:
            if q_out is not None and q_out.dtype == torch.float8_e4m3fn:
                fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out
            if _is_cuda and q_out is not None:
                # RoPE written straight into q_out (eps None: no norm), no copy.
                fused_q_norm_rope(q, q_out, None, self.freqs_cis, positions)
                return q_out
            if not _is_npu:
                if not (
                    self.attn_proj is not None
                    and dsv41_attn_proj.q_rope_rows(
                        self.attn_proj,
                        q=q,
                        freqs_cis=self.freqs_cis,
                        positions=positions,
                        draft=True,
                    )
                ):
                    fused_rope_inplace(
                        q[..., -self.rope_head_dim :],
                        None,
                        self.freqs_cis,
                        positions=positions,
                    )
            else:
                apply_rotary_emb(
                    q[..., -self.rope_head_dim :], self.freqs_cis[positions]
                )
            if q_out is None:
                return q
            q_out.copy_(q)
            return q_out
        if not _is_npu:
            if q_out is None:
                q_out = torch.empty_like(q)
            fused_q_norm_rope(q, q_out, self.eps, self.freqs_cis, positions)
            return q_out
        from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

        if self.q_head_norm:
            q = npu_norm_ops.rms_norm(q, self._q_post_norm_weight, self.eps)[0]
        cos4, sin4 = Dsv4NpuRoPE.for_freqs(self.freqs_cis).get_cos_sin(
            positions,
            q.dtype,
            view_4d=True,
            inverse=False,
            allow_build=True,
            cache_dtype=torch.float32,
        )
        Dsv4NpuRoPE.apply_rotary_mul_inplace(
            q,
            None,
            cos4,
            sin4,
            qk_nope_dim=q.shape[-1] - self.rope_head_dim,
        )
        if q_out is not None:
            q_out.copy_(q)
            return q_out
        return q

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        forward_batch: ForwardBatch,
        *,
        x_quant: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        defer_all_reduce: bool = False,
    ) -> torch.Tensor:
        if not get_attn_tp_context().input_scattered and hidden_states.shape[0] == 0:
            return hidden_states

        # Idle ranks have no draft KV rows or attention metadata, but still
        # participate in the shared MoE forward later in the draft stage.
        if forward_batch.forward_mode.is_idle():
            return torch.zeros_like(hidden_states)

        from sglang.srt.model_executor.forward_context import get_attn_backend

        pool = _resolve_dspark_pool()
        attn_backend = get_attn_backend()

        enable_multi_stream = (
            self.alt_streams is not None
            and get_is_capture_mode()
            and hidden_states.shape[0] <= self._multi_stream_bs_limit
        )

        pack_draft_rows = (
            self._pack_draft_heads
            and attn_backend.dspark_draft_rows_per_req(
                forward_batch=forward_batch, num_heads=self.n_local_heads
            )
            > 0
        )
        q_padded: Optional[torch.Tensor] = None
        q_out: Optional[torch.Tensor] = None
        if (
            pool.uniform_fp8
            and not self.q_head_norm
            and self.n_local_heads in (8, 16, 32, 64, 128)
        ):
            q_out = torch.empty(
                (hidden_states.shape[0], self.n_local_heads, self.head_dim),
                dtype=torch.float8_e4m3fn,
                device=hidden_states.device,
            )
        elif (
            self.n_local_heads < _PAD_NUM_HEADS
            and not self._is_npu_arch22
            and not pack_draft_rows
        ):
            q_padded = hidden_states.new_empty(
                hidden_states.shape[0], _PAD_NUM_HEADS, self.head_dim
            )
            q_out = q_padded[:, : self.n_local_heads, :]

        if x_quant is not None:
            x_linear: Union[torch.Tensor, Tuple[torch.Tensor, torch.Tensor]] = x_quant
        elif (
            self._draft_prequant_enabled()
            and hidden_states.is_cuda
            and hidden_states.dtype == torch.bfloat16
            and hidden_states.ndim == 2
            and hidden_states.shape[0] > 0
            and hidden_states.shape[1] == self.hidden_size
            and self._wkv_wqa_accept_block32()
        ):
            from sglang.kernels.ops.quantization.fp8_block32_act_quant import (
                block32_act_quant_ue8m0_mn_major,
            )

            x_linear = block32_act_quant_ue8m0_mn_major(hidden_states.contiguous())
        else:
            x_linear = hidden_states

        if enable_multi_stream:
            current_stream = torch.get_device_module().current_stream()
            stream_kv = self.alt_streams[0]
            stream_kv.wait_stream(current_stream)
            with torch.get_device_module().stream(stream_kv):
                kv = self.kv_proj_only(x_linear)
                self._store_block_kv(
                    kv=kv,
                    positions=positions,
                    forward_batch=forward_batch,
                    attn_backend=attn_backend,
                    pool=pool,
                )
            q = self._compute_q(x_linear, positions, q_out=q_out)
            current_stream.wait_stream(stream_kv)
        else:
            kv = self.kv_proj_only(x_linear)
            self._store_block_kv(
                kv=kv,
                positions=positions,
                forward_batch=forward_batch,
                attn_backend=attn_backend,
                pool=pool,
            )
            q = self._compute_q(x_linear, positions, q_out=q_out)

        if q_padded is not None:
            q = q_padded
        attn_sink = self._local_attn_sink(
            self.n_local_heads if self._is_npu_arch22 else None
        )

        o = attn_backend.forward(
            q=q,
            k=kv,
            v=kv,
            layer=self.attn,
            forward_batch=forward_batch,
            compress_ratio=0,
            attn_sink=attn_sink,
            save_kv_cache=False,
            **({"pack_draft_rows": True} if pack_draft_rows else {}),
        )

        if o.shape[1] != self.n_local_heads:
            o = o[:, : self.n_local_heads, :]

        if (
            _is_cuda
            and self._use_fused_wo_a
            and 0 < o.shape[0] <= _FUSED_WO_A_MAX_TOKENS
        ):
            return self._fused_rope_wo_a_wo_b(o, positions, defer_all_reduce)

        o = self._wo_a_input(o, positions)
        wo_a = self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1)
        if not _is_npu:
            o = _apply_wo_a_bf16_matmul(
                o,
                wo_a,
                is_decode=forward_batch.forward_mode.is_decode(),
                is_target_verify=forward_batch.forward_mode.is_target_verify(),
                fast_path=self.is_dsv41,
            )
        else:
            o = torch.einsum("bgd,grd->bgr", o.float(), wo_a.float()).to(q.dtype)
        value = o.reshape(o.shape[0], o.shape[1] * o.shape[2])
        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
        return (
            mhc.AttnOutput(out)
            if _is_cuda and defer_all_reduce and self.attn_tp_size > 1
            else out
        )

    def _wo_a_input(self, o: torch.Tensor, positions: torch.Tensor) -> torch.Tensor:
        """o [T, H, Dh] -> the [T, G, H * Dh / G] wo_a input."""
        rd = self.rope_head_dim
        if not _is_npu and self.attn_proj is not None:
            rows = dsv41_attn_proj.draft_wo_a_rope_qdq(
                self.attn_proj,
                o=o,
                freqs_cis=self.freqs_cis,
                positions=positions,
                num_groups=self.n_local_groups,
            )
            if rows is not None:
                return rows
        if not _is_npu:
            fused_rope_inplace(
                o[..., -rd:], None, self.freqs_cis, positions=positions, inverse=True
            )
        else:
            from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE

            cos4, sin4 = Dsv4NpuRoPE.for_freqs(self.freqs_cis).get_cos_sin(
                positions,
                o.dtype,
                view_4d=True,
                inverse=True,
                allow_build=True,
                cache_dtype=torch.float32,
            )
            Dsv4NpuRoPE.apply_rotary_mul_inplace(
                o,
                None,
                cos4,
                sin4,
                qk_nope_dim=o.shape[-1] - rd,
            )

        o = o.view(
            o.shape[0],
            self.n_local_groups,
            o.shape[1] * o.shape[2] // self.n_local_groups,
        )
        if self.attn_proj is not None:
            # The V4.1 reference rounds the draft's wo_a input too.
            o = fp8_block32_quant_dequant(o)
        return o

    @functools.cached_property
    def _use_fused_wo_a(self) -> bool:
        """The target's inverse-RoPE + WO-A launch (MQALayer.use_fused_wo_a) fits
        this draft stage; read after the weights load."""
        return (
            self.is_dsv41
            and _fused_wo_a_arch_supported()
            and self.wo_a.weight.dtype == torch.bfloat16
            and self.wo_a.weight.shape == (self.n_local_groups * self.o_lora_rank, 4096)
            and can_use_fused_wo_a(self.n_local_groups, self.o_lora_rank)
        )

    def _fused_rope_wo_a_wo_b(
        self, o: torch.Tensor, positions: torch.Tensor, defer_all_reduce: bool
    ):
        """o [T, heads, head_dim] before its inverse RoPE -> the wo_b output; the
        WO-A epilogue quantizes for wo_b when wo_b takes FlashInfer MXFP8."""
        fuse_mxfp8_quant = self.use_flashinfer_mxfp8_wo_b
        out = fused_rope_wo_a_bf16(
            o.view(o.shape[0], self.n_local_groups, -1),
            self.wo_a.weight.view(self.n_local_groups, self.o_lora_rank, -1),
            torch.view_as_real(self.freqs_cis).flatten(1),
            positions,
            out_mxfp8=fuse_mxfp8_quant,
        )
        value = Mxfp8SwizzledInput(*out) if fuse_mxfp8_quant else out[0]
        out, _ = self.wo_b(value, skip_all_reduce=defer_all_reduce)
        return (
            mhc.AttnOutput(out) if defer_all_reduce and self.attn_tp_size > 1 else out
        )

    @staticmethod
    def accepts_mxfp8_swizzled_input():
        return False

    @staticmethod
    def accepts_deepgemm_mxfp8_input():
        return False

    def accepts_block32_ue8m0_input(self) -> bool:
        from sglang.srt.layers.cp.cp_decode_attn_tp import get_cp_decode_attn_tp_ctx

        return (
            self._draft_prequant_enabled()
            and get_parallel().attn_tp_size == 1
            and not get_cp_decode_attn_tp_ctx().is_enabled
            and self._wkv_wqa_accept_block32()
        )


def _resolve_dspark_pool() -> DeepSeekV4TokenToKVPool:
    pool = get_token_to_kv_pool()
    assert isinstance(pool, DeepSeekV4TokenToKVPool), (
        "DSpark draft attention requires a DeepSeekV4TokenToKVPool, "
        f"got {type(pool).__name__}."
    )
    return pool


class MarkovW2ShardGeometry(msgspec.Struct, frozen=True):
    tp_size: int
    org_vocab_start: int
    org_vocab_end: int
    num_embeddings_per_partition: int
    num_embeddings_padded: int


class DSparkV4MarkovHead(BaseDSparkMarkovHead):
    def __init__(
        self, *, vocab_size: int, markov_rank: int, is_dsv41: bool = False
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.markov_rank = int(markov_rank)
        self._is_dsv41 = bool(is_dsv41)
        if self.markov_rank <= 0:
            raise ValueError(
                f"DSparkV4MarkovHead requires markov_rank > 0, got {self.markov_rank}."
            )
        self.markov_w1 = VocabParallelEmbedding(
            self.vocab_size, self.markov_rank, enable_tp=False
        )
        self._opt_markov_w2_bf16 = envs.SGLANG_DSPARK_OPT_MARKOV_W2_BF16.get()
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        markov_w2_dtype = torch.bfloat16 if self._opt_markov_w2_bf16 else torch.float32
        self.markov_w2 = nn.Linear(
            self.markov_rank, self.vocab_size, bias=False, dtype=markov_w2_dtype
        )
        self._tp_shard: Optional[MarkovW2ShardGeometry] = None
        self._shard_group = None
        self._int8_walker_bf16_logits = False

    def configure_tp_shard(self, *, lm_head: nn.Module) -> None:
        if not self._opt_markov_w2_tp_shard:
            return
        if int(lm_head.org_vocab_size) != self.vocab_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard requires lm_head.org_vocab_size == "
                f"markov vocab_size, got {int(lm_head.org_vocab_size)} vs "
                f"{self.vocab_size}."
            )
        tp_size = int(lm_head.tp_size)
        per_partition = int(lm_head.num_embeddings_per_partition)
        num_padded = int(lm_head.num_embeddings_padded)
        if per_partition * tp_size != num_padded:
            raise ValueError(
                "DSpark markov_w2 TP-shard could not align to the lm_head partition: "
                f"num_embeddings_per_partition({per_partition}) * tp_size({tp_size}) != "
                f"num_embeddings_padded({num_padded})."
            )
        # Follow lm_head's group choice; attn_tp_group degenerates to size 1
        # under prefill CP while lm_head still shards over the full TP group.
        parallel = get_parallel()
        shard_group = (
            parallel.attn_tp_group
            if getattr(lm_head, "use_attn_tp_group", False)
            else parallel.tp_group
        )
        shard_group_size = shard_group.world_size
        if shard_group_size != tp_size:
            raise ValueError(
                "DSpark markov_w2 TP-shard needs the per-step all-gather group to "
                f"equal the lm_head shard group, got shard_group_size="
                f"{shard_group_size} vs lm_head tp_size={tp_size}. "
                "Disable SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD."
            )
        self._shard_group = shard_group
        self._tp_shard = MarkovW2ShardGeometry(
            tp_size=tp_size,
            org_vocab_start=int(lm_head.shard_indices.org_vocab_start_index),
            org_vocab_end=int(lm_head.shard_indices.org_vocab_end_index),
            num_embeddings_per_partition=per_partition,
            num_embeddings_padded=num_padded,
        )
        # A rank holding the whole unpadded vocab has nothing to gather, so the
        # draft step adds the bias, keeps the logits and selects in one pass.
        if per_partition == self.vocab_size:
            return
        vocab_gather = make_vocab_gather(
            shard_group,
            local_width=per_partition,
            prefer_nvlink=self._is_dsv41
            and envs.SGLANG_DSPARK_NVLINK_VOCAB_GATHER.get(),
        )
        if shard_group.rank == 0:
            cls_name = type(vocab_gather).__name__
            logger.info("DSpark markov_w2 vocab gather: %s", cls_name)
        self.vocab_shard = VocabShard(
            start=self._tp_shard.org_vocab_start,
            width=self._tp_shard.org_vocab_end - self._tp_shard.org_vocab_start,
            gather=vocab_gather,
        )

    def _greedy_w2_enabled(self) -> bool:
        return (
            os.environ.get("SGLANG_OPT_DSV41_MARKOV_GREEDY_FAST", "0")
            .strip()
            .lower()
            in ("1", "true", "yes", "on")
            or envs.SGLANG_DSPARK_OPT_INT8_MARKOV_WALK.get()
        )

    def greedy_w2_weight(self) -> Optional[torch.Tensor]:
        if not self._greedy_w2_enabled():
            return None
        cls = type(self)
        if (
            cls.step_bias is not DSparkV4MarkovHead.step_bias
            or cls.project_bias is not DSparkV4MarkovHead.project_bias
        ):
            return None
        if self.vocab_shard is not None:
            return None
        if self._tp_shard is not None and (
            self._tp_shard.org_vocab_start != 0
            or self._tp_shard.org_vocab_end != self.vocab_size
        ):
            return None
        if self.step_softcap is not None or self.step_vocab_limit is not None:
            return None
        return self.markov_w2.weight

    def get_prev_embeddings(self, token_ids: torch.Tensor) -> torch.Tensor:
        embeds = self.markov_w1(token_ids.long())
        if self._greedy_w2_enabled() and embeds.dtype != self.markov_w2.weight.dtype:
            return embeds.to(self.markov_w2.weight.dtype)
        return embeds

    def project_bias(
        self, latent_states: torch.Tensor, *, weight: Optional[torch.Tensor] = None
    ) -> torch.Tensor:
        weight = self.markov_w2.weight if weight is None else weight
        if self._opt_markov_w2_bf16:
            return F.linear(latent_states.to(weight.dtype), weight).float()
        return F.linear(latent_states.float(), weight)

    def step_bias(
        self,
        prev_tokens: torch.Tensor,
        *,
        hidden_states: Optional[torch.Tensor],
        state: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        del hidden_states
        latent = self.get_prev_embeddings(prev_tokens)
        shard = self._tp_shard
        if shard is None:
            return self.project_bias(latent), state
        weight_local = self.markov_w2.weight[
            shard.org_vocab_start : shard.org_vocab_end
        ]
        if self._opt_markov_w2_bf16:
            # Keep the bias in BF16; the step add upcasts it to FP32.
            return F.linear(latent.to(weight_local.dtype), weight_local), state
        return F.linear(latent.float(), weight_local), state

    def step_logits_dtype(self, base_dtype: torch.dtype) -> torch.dtype:
        if self._int8_walker_bf16_logits:
            return torch.bfloat16
        # The bias is FP32 or upcast into an FP32 add, sharded or not.
        del base_dtype
        return torch.float32

    def forward(self, token_ids: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        embed = self.get_prev_embeddings(token_ids)
        logits = self.project_bias(embed)
        return logits, embed


def build_dspark_v4_confidence_head(
    *, config: DeepSeekV4Config, markov_rank: int
) -> Optional[DSparkConfidenceHead]:
    if not builds_confidence_head(config):
        return None
    with_markov_cfg = getattr(config, "confidence_head_with_markov", None)
    with_markov = (
        (markov_rank > 0) if with_markov_cfg is None else bool(with_markov_cfg)
    )
    if with_markov and markov_rank <= 0:
        raise ValueError(
            "DSpark V4 confidence_head_with_markov requires markov_rank > 0, "
            f"got markov_rank={markov_rank}."
        )
    return DSparkConfidenceHead(
        hidden_size=int(config.hidden_size),
        markov_rank=int(markov_rank),
        with_markov=with_markov,
        bias=False,
    )


def _dspark_stage_config(config: DeepSeekV4Config) -> DeepSeekV4Config:
    n_routed = int(getattr(config, "dspark_n_routed_experts", 0) or 0)
    n_active = int(getattr(config, "dspark_num_experts_per_tok", 0) or 0)
    has_vision = int(getattr(config, "vision_n_layers", 0) or 0) > 0
    if not (n_routed or n_active or has_vision):
        return config
    stage_config = copy.copy(config)
    if n_routed:
        stage_config.n_routed_experts = n_routed
    if n_active:
        stage_config.num_experts_per_tok = n_active
    if has_vision:
        stage_config.vision_n_layers = 0
    return stage_config


def _fuses_draft_mhc_seams(config: DeepSeekV4Config) -> bool:
    """Whether a stage's posts also collapse the next input, as the target's do."""
    return dsv41_sm90_on("mhc") and config.hc_pre_from_prev_sublayer


class DSparkV4StageMixin:
    def __init__(
        self,
        config: DeepSeekV4Config,
        layer_id: int,
        stage_id: int,
        num_stages: int,
        num_target_layers: int,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
        alt_streams: Optional[List[torch.cuda.Stream]] = None,
        hc_stats_stream: Optional[torch.cuda.Stream] = None,
        moe_routed_quant_stream: Optional[torch.cuda.Stream] = None,
    ) -> None:
        super().__init__(
            config=_dspark_stage_config(config),
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            is_nextn=True,
            boundary_pre_from_prev=config.hc_pre_from_prev_sublayer,
            # The target's fused all-reduce + mHC post at each stage boundary; the
            # draft's numerics only move acceptance, greedy verify decides outputs.
            boundary_mhc_fusions=True,
            alt_streams=alt_streams,
            hc_stats_stream=hc_stats_stream,
            moe_routed_quant_stream=moe_routed_quant_stream,
        )
        self.stage_id = stage_id
        self.dim = config.hidden_size
        self._fuses_draft_mhc_seams = _fuses_draft_mhc_seams(config)

        if stage_id == 0:
            if num_target_layers <= 0:
                raise ValueError(
                    "DSpark needs target layers for the target-hidden projection."
                )
            self.main_proj = ReplicatedLinear(
                config.hidden_size * num_target_layers,
                config.hidden_size,
                bias=False,
                quant_config=quant_config,
                prefix=add_prefix("main_proj", prefix),
            )
            self.main_norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)

        if stage_id == num_stages - 1:
            self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
            if self.hc_pre_from_prev_sublayer:
                # V4.1 collapses the head with the last FFN's pre-mix; the
                # checkpoint carries no hc_head_* tensors for the stages.
                self.hc_head_fn = self.hc_head_base = self.hc_head_scale = None
            else:
                (
                    self.hc_head_fn,
                    self.hc_head_base,
                    self.hc_head_scale,
                ) = make_hc_head_params(config.hc_mult, config.hidden_size)

    def _build_self_attn(
        self,
        *,
        config: DeepSeekV4Config,
        layer_id: int,
        quant_config: Optional[QuantizationConfig],
        prefix: str,
        alt_streams: Optional[List[torch.cuda.Stream]],
        compress_ratio_override: Optional[int],
    ) -> nn.Module:
        del compress_ratio_override
        return DSparkAttention(
            config=config,
            layer_id=layer_id,
            quant_config=quant_config,
            prefix=prefix,
            alt_streams=alt_streams,
        )


class DSparkV4CudaStage(DSparkV4StageMixin, DeepseekV4CudaDecoderLayer):
    def _run_boundary_attention(
        self, hidden_states, positions, forward_batch, quantized
    ):
        return self.self_attn(
            positions,
            hidden_states,
            forward_batch,
            x_quant=quantized,
            defer_all_reduce=True,
        )

    def forward(self, positions, hidden_states, forward_batch):
        return super().forward(
            positions,
            hidden_states,
            None,
            forward_batch,
            None,
            allow_cross_layer_fusion=self._fuses_draft_mhc_seams,
        )


class DSparkV4PlatformStage(
    NonCudaDSparkMixin, DSparkV4StageMixin, DeepseekV4PlatformDecoderLayer
):
    """Non-CUDA draft with platform mHC operations."""


DSparkV4Stage = DSparkV4CudaStage if _is_cuda else DSparkV4PlatformStage


class DeepseekV4ForCausalLMDSpark(nn.Module):
    draft_parallel_spec = DraftParallelSpec(tp_execution=DraftTPExecution.TARGET_LAYOUT)

    # ModelSlim NPU checkpoints carry QuaRot-aligned, MTP-local
    # embedding/head weights. The native CUDA path keeps the original DSpark
    # behavior and shares the target model's vocabulary modules.
    uses_own_vocab_modules = _is_npu and not is_npu_arch35()
    precompile_kernels_after_loading = (
        DeepseekV4ForCausalLM.precompile_kernels_after_loading
    )

    @classmethod
    def shared_experts_fusion_disable_reason(
        cls,
        hf_config,
        quant_config,
    ):
        if cls.uses_own_vocab_modules:
            return (
                "NPU DSpark ModelSlim weight loading does not support mapping "
                "shared experts into fused expert slots."
            )

        return DeepseekV4ForCausalLM.shared_experts_fusion_disable_reason(
            hf_config, quant_config
        )

    @classmethod
    def num_fusable_shared_experts(cls, hf_config) -> int:
        return DeepseekV4ForCausalLM.num_fusable_shared_experts(hf_config)

    def __init__(
        self,
        config: DeepSeekV4Config,
        quant_config: Optional[QuantizationConfig] = None,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.config = config
        self.quant_config = quant_config
        self._is_npu_arch22 = is_npu_arch22()
        self.num_fused_shared_experts = get_num_fused_shared_experts()

        dspark_config = parse_dspark_draft_config(draft_hf_config=config)
        if not dspark_config.require_markov():
            raise ValueError(
                "DSpark V4 draft requires markov_rank > 0, "
                f"got markov_rank={dspark_config.markov_rank}."
            )
        self.gamma = int(
            dspark_config.resolve_gamma(default=int(config.num_hidden_layers))
        )
        self.sample_from_anchor = get_dspark_sample_from_anchor(config)
        self.block_size = self.gamma
        self.num_stages = resolve_dsv4_dspark_num_stages(config)

        target_num_layers = (
            int(dspark_config.num_target_layers)
            if dspark_config.num_target_layers is not None
            else int(getattr(config, "num_hidden_layers", 1))
        )
        if dspark_config.target_layer_ids is not None:
            self.num_target_features = len(dspark_config.target_layer_ids)
        else:
            self.num_target_features = target_num_layers

        self.start_layer = 0
        self.end_layer = self.num_stages
        use_multi_stream = (
            (
                envs.SGLANG_OPT_USE_MULTI_STREAM_OVERLAP.get()
                or envs.SGLANG_NPU_USE_MULTI_STREAM.get()
            )
            and envs.SGLANG_DSPARK_ENABLE_MULTI_STREAM.get()
            and (_is_npu or torch.cuda.is_available())
        )
        self.alt_streams: Optional[List[torch.cuda.Stream]] = (
            [torch.get_device_module().Stream()] if use_multi_stream else None
        )
        self.moe_routed_quant_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        self.hc_stats_stream = (
            torch.cuda.Stream()
            if use_multi_stream
            and torch.version.cuda is not None
            and (
                get_platform().is_blackwell
                or (
                    get_platform().is_sm90
                    and dsv41_sm90_on("mhc")
                    and os.environ.get("SGLANG_OPT_DSV41_DRAFT_STATS_STREAM", "1")
                    == "1"
                    and os.environ.get("SGLANG_OPT_DSV41_DRAFT_SM90_FAST", "1") != "0"
                )
            )
            and getattr(config, "hc_pre_from_prev_sublayer", False)
            else None
        )
        self._final_read = (
            hc_boundary.DraftHeadRead()
            if _fuses_draft_mhc_seams(config)
            else hc_boundary.FinalRead()
        )
        with layer_stack(final_read=self._final_read) if _is_cuda else nullcontext():
            self.stages = nn.ModuleList(
                [
                    DSparkV4Stage(
                        config=config,
                        layer_id=stage_id,
                        stage_id=stage_id,
                        num_stages=self.num_stages,
                        num_target_layers=self.num_target_features,
                        quant_config=quant_config,
                        prefix=add_prefix(f"stages.{stage_id}", prefix),
                        alt_streams=self.alt_streams,
                        hc_stats_stream=self.hc_stats_stream,
                        moe_routed_quant_stream=self.moe_routed_quant_stream,
                    )
                    for stage_id in range(self.num_stages)
                ]
            )
        self.markov_head = DSparkV4MarkovHead(
            vocab_size=int(config.vocab_size),
            markov_rank=int(dspark_config.markov_rank),
            is_dsv41=getattr(config, "model_type", None) == "deepseek_v41",
        )
        self.confidence_head = build_dspark_v4_confidence_head(
            config=config, markov_rank=int(dspark_config.markov_rank)
        )
        self.hc_mult = int(config.hc_mult)
        self._repeat_embed_words = dsv41_sm90_on("decode")
        self.norm_eps = float(config.rms_norm_eps)
        self.hc_eps = float(config.hc_eps)
        self.hc_pre_from_prev_sublayer = bool(
            getattr(config, "hc_pre_from_prev_sublayer", False)
        )

        if self.uses_own_vocab_modules:
            self.embed_tokens = VocabParallelEmbedding(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("embed_tokens", prefix),
                enable_tp=not is_dp_attention_enabled(),
            )
            self.lm_head = ParallelLMHead(
                config.vocab_size,
                config.hidden_size,
                prefix=add_prefix("lm_head", prefix),
                use_attn_tp_group=get_parallel().enable_dp_lm_head,
            )
        else:
            self.embed_tokens: Optional[nn.Module] = None
            self.lm_head: Optional[nn.Module] = None
        self._use_fp32_lm_head = envs.SGLANG_DSPARK_FP32_LM_HEAD.get()
        self._fp8_lm_head_use = resolve_fp8_lm_head_use()
        self._opt_markov_w2_tp_shard = envs.SGLANG_DSPARK_OPT_MARKOV_W2_TP_SHARD.get()
        if self.lm_head is not None:
            self.markov_head.configure_tp_shard(lm_head=self.lm_head)
            if self._fp8_lm_head_use.draft and self.lm_head.fp8_head is None:
                attach_fp8_lm_head(self.lm_head, use=self._fp8_lm_head_use)

    @property
    def enable_confidence_head(self) -> bool:
        return self.confidence_head is not None

    def attach_shared_modules(
        self, *, embed_tokens: nn.Module, lm_head: nn.Module
    ) -> None:
        if not self.uses_own_vocab_modules:
            self.embed_tokens = embed_tokens
            self.lm_head = lm_head
        self.markov_head.configure_tp_shard(lm_head=self.lm_head)
        if self._fp8_lm_head_use.draft and self.lm_head.fp8_head is None:
            attach_fp8_lm_head(self.lm_head, use=self._fp8_lm_head_use)

    def project_target_hidden(self, main_hidden: torch.Tensor) -> torch.Tensor:
        stage0 = self.stages[0]
        projected, _ = stage0.main_proj(main_hidden)
        return stage0.main_norm(projected)

    def write_target_hidden_kv(
        self,
        *,
        main_hidden: torch.Tensor,
        swa_loc: torch.Tensor,
        positions: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        kvs = self.project_commit_kv(main_hidden=main_hidden, pool=pool)
        self.store_commit_kv(kvs=kvs, swa_loc=swa_loc, positions=positions, pool=pool)

    def project_commit_kv(
        self, *, main_hidden: torch.Tensor, pool: DeepSeekV4TokenToKVPool
    ) -> List[torch.Tensor]:
        """The context rows' per-stage KV, before norm / rope / store; reads no KV
        location, so it can run before the accept decides what is committed."""
        main_x = self.project_target_hidden(main_hidden)
        return CommitKvProj.execute(
            main_x=main_x,
            wkv_linears=[stage.self_attn.wkv for stage in self.stages],
            # The FlashMLA writer reads an explicit KV row stride, so views are fine.
            allow_strided_output=(
                get_platform().is_blackwell
                and not is_unified_kv_triton()
                and not pool.uniform_fp8
            ),
        )

    def store_commit_kv(
        self,
        *,
        kvs: List[torch.Tensor],
        swa_loc: torch.Tensor,
        positions: torch.Tensor,
        pool: DeepSeekV4TokenToKVPool,
    ) -> None:
        swa_loc = swa_loc.to(torch.int32)
        # Under unified_kv the swa_kv_pool is None; the caller passes a unified
        # ring loc (state_slot * ring + pos % ring, -1 for uncommitted) so the
        # store just needs to target the bf16 ring instead of the fp8 flashmla
        # buffer. Same swa_loc/positions contract either way.
        store_kv = (
            pool.set_unified_key_buffer_radix_fused_norm_rope
            if is_unified_kv_triton()
            else pool.set_swa_key_buffer_radix_fused_norm_rope
        )
        for stage, kv in zip(self.stages, kvs):
            attn = stage.self_attn
            store_kv(
                layer_id=attn.layer_id,
                swa_loc=swa_loc,
                kv=kv,
                kv_weight=attn.kv_norm.weight.data,
                eps=attn.eps,
                freqs_cis=attn.freqs_cis,
                positions=positions,
            )

    def forward_embed(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.embed_tokens is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target embed_tokens "
                "(call attach_shared_modules first)."
            )
        return self._expand_hc(self.embed_tokens(input_ids))

    def _expand_hc(self, embeds: torch.Tensor) -> torch.Tensor:
        if self._repeat_embed_words:
            return repeat_rows(embeds, self.hc_mult)
        return embeds.unsqueeze(1).repeat(1, self.hc_mult, 1)

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        input_embeds: Optional[torch.Tensor] = None,
        get_embedding: bool = False,
        pp_proxy_tensors=None,
    ) -> LogitsProcessorOutput:
        if not _is_cuda:
            return self._forward_impl(input_ids, positions, forward_batch, input_embeds)
        from sglang.srt.layers.moe.mega_gate import mega_gate_forward_scope

        try:
            with mega_gate_forward_scope(forward_batch):
                return self._forward_impl(
                    input_ids, positions, forward_batch, input_embeds
                )
        finally:
            residual_batch.clear(forward_batch)

    def _forward_impl(self, input_ids, positions, forward_batch, input_embeds):
        if input_embeds is None:
            input_embeds = self.forward_embed(input_ids)
        elif input_embeds.dim() == 2:
            input_embeds = self._expand_hc(input_embeds)
        x = input_embeds
        pre = None
        if _is_cuda:
            residual_batch.start(forward_batch)
        # Draft stages do not have recorder layer indices.
        with get_global_expert_distribution_recorder().disable_this_region():
            for stage in self.stages:
                if _is_cuda:
                    x = stage(positions, x, forward_batch)
                else:
                    x, pre = stage(positions, x, forward_batch, pre)
        if _is_cuda:
            x = residual_batch.read_output(x, forward_batch, self._final_read, None)
            if self.hc_pre_from_prev_sublayer:
                if isinstance(x.input, mhc.HcCombined):
                    return LogitsProcessorOutput(
                        next_token_logits=None, hidden_states=x.input.rows
                    )
                pre, x = x.pre, x.residual
        if self.hc_pre_from_prev_sublayer:
            if self._is_npu_arch22:
                x = mhc.combine_premix(x, pre)
            else:
                from sglang.kernels.ops.layernorm.mhc import mhc_combine

                # The kernel widens each element to fp32 as it loads it.
                x = mhc_combine(x.flatten(1), pre, self.hc_mult, x.dtype)
        return LogitsProcessorOutput(next_token_logits=None, hidden_states=x)

    def collapse_hc_head(self, x: torch.Tensor) -> torch.Tensor:
        if self.hc_pre_from_prev_sublayer:
            assert x.dim() == 2, "V4.1 draft hidden states leave forward() collapsed"
            return x
        last = self.stages[-1]
        if _is_gfx1250_supported and x.is_cuda and x.numel() > 0:
            from sglang.kernels.ops.layernorm.mhc_head import fused_hc_head

            return fused_hc_head(
                x.contiguous(),
                last.hc_head_fn,
                last.hc_head_scale,
                last.hc_head_base,
                norm_eps=self.norm_eps,
                hc_eps=self.hc_eps,
            )
        return hc_head_torch(
            x,
            last.hc_head_fn,
            last.hc_head_scale,
            last.hc_head_base,
            norm_eps=self.norm_eps,
            hc_eps=self.hc_eps,
        )

    def compute_base_logits(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x_post_hc = self.collapse_hc_head(x)
        return self._logits_from_x_post_hc(x_post_hc), x_post_hc

    def _logits_from_x_post_hc(self, x_post_hc: torch.Tensor) -> torch.Tensor:
        if self.lm_head is None:
            raise ValueError(
                "DeepseekV4ForCausalLMDSpark requires the target lm_head "
                "(call attach_shared_modules first)."
            )
        last = self.stages[-1]
        x = last.norm(x_post_hc)
        weight = self.lm_head.weight
        if self._fp8_lm_head_use.draft:
            local_logits = self.lm_head.fp8_head(x)
        elif self._use_fp32_lm_head and weight.is_floating_point():
            local_logits = F.linear(x.float(), weight.float())
        else:
            local_logits = project_through_lm_head(x, self.lm_head)
        if self._opt_markov_w2_tp_shard:
            return local_logits
        return gather_and_crop_vocab(local_logits, self.lm_head)

    def compute_confidence(
        self,
        *,
        anchor_tokens: torch.Tensor,
        draft_tokens: torch.Tensor,
        confidence_features: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.confidence_head.predict(
            confidence_features,
            anchor_tokens=anchor_tokens,
            draft_tokens=draft_tokens,
            markov_head=self.markov_head,
        )

    def load_weights(self, weights: Iterable[Tuple[str, torch.Tensor]]) -> None:
        params_dict = dict(self.named_parameters())
        loaded_params = set()

        weights = _dequant_fp8_wo_a_streaming(weights)
        n_routed_experts = _dspark_stage_config(self.config).n_routed_experts

        stacked_params_mapping = DEEPSEEK_V4_STACKED_PARAMS_MAPPING
        from sglang.srt.layers.moe.fused_moe_triton import FusedMoE

        expert_params_mapping = FusedMoE.make_expert_params_mapping(
            ckpt_gate_proj_name="gate_proj",
            ckpt_down_proj_name="down_proj",
            ckpt_up_proj_name="up_proj",
            num_experts=(n_routed_experts + self.num_fused_shared_experts),
        )

        use_async_startup = dsv41_sm90_on("startup")
        # Lock per module prefix (e.g. "stages.0.mlp.experts") rather than id(param),
        # so paired parameter loaders on the same module (such as fused FP8 shared-expert
        # w13_weight + w13_weight_scale_inv quantization into FP4) never race.
        module_locks: Optional[dict[str, threading.Lock]] = (
            collections.defaultdict(threading.Lock) if use_async_startup else None
        )
        current_device = (
            torch.cuda.current_device()
            if use_async_startup and torch.cuda.is_available()
            else None
        )
        caller_stream = (
            torch.cuda.current_stream(current_device)
            if current_device is not None
            else None
        )
        inflight_sem: Optional[threading.BoundedSemaphore] = (
            threading.BoundedSemaphore(16) if use_async_startup else None
        )
        futures: list[concurrent.futures.Future] = []

        def _drain_done_futures() -> None:
            still_pending: list[concurrent.futures.Future] = []
            for fut in futures:
                if fut.done():
                    fut.result()
                else:
                    still_pending.append(fut)
            futures[:] = still_pending

        def _run_locked(
            mod_lock: threading.Lock,
            src_name: str,
            dst_name: str,
            loader,
            args: tuple,
            kwargs: dict,
        ) -> None:
            try:
                if current_device is not None:
                    torch.cuda.set_device(current_device)
                stream_ctx = (
                    torch.cuda.stream(caller_stream)
                    if caller_stream is not None
                    else nullcontext()
                )
                with stream_ctx, mod_lock:
                    loader(*args, **kwargs)
            except Exception as e:
                e.add_note(f"while loading DSpark weight {src_name!r} -> {dst_name!r}")
                raise
            finally:
                inflight_sem.release()

        def _submit_param_load(
            src_name: str,
            dst_name: str,
            param: nn.Parameter,
            loader,
            loaded_weight: torch.Tensor,
            *extra_args,
            **kwargs,
        ) -> None:
            mod_key = dst_name.rsplit(".", 1)[0]
            mod_lock = module_locks[mod_key]
            # Keep non-stage shared heads (markov_head.*, confidence_head.*) synchronous so
            # multi-stage checkpoint aliases preserve deterministic checkpoint order.
            if dst_name.startswith("stages.") and should_async_load(loaded_weight):
                _drain_done_futures()
                loaded_weight = _clone_if_runai_streamed_tensor(loaded_weight)
                inflight_sem.acquire()
                try:
                    futures.append(
                        executor.submit(
                            _run_locked,
                            mod_lock,
                            src_name,
                            dst_name,
                            loader,
                            (param, loaded_weight, *extra_args),
                            kwargs,
                        )
                    )
                except BaseException:
                    inflight_sem.release()
                    raise
            else:
                with mod_lock:
                    loader(param, loaded_weight, *extra_args, **kwargs)

        executor_ctx = (
            concurrent.futures.ThreadPoolExecutor(
                max_workers=8, thread_name_prefix="dspark-weight-load"
            )
            if use_async_startup
            else nullcontext()
        )
        with executor_ctx as executor:
            for name, loaded_weight in weights:
                mapped = (
                    remap_dspark_weight_name_npu(name)
                    if (_is_npu and not is_npu_arch35())
                    else self._remap_dspark_weight_name(name)
                )
                if mapped is None:
                    continue
                if _is_npu and mapped in ("embed_tokens.weight", "lm_head.weight"):
                    if not self.uses_own_vocab_modules:
                        continue
                    stage_idx = int(name.split(".", 2)[1])
                    vocab_stage = (
                        0 if mapped == "embed_tokens.weight" else self.num_stages - 1
                    )
                    if stage_idx != vocab_stage:
                        continue
                if mapped.startswith("confidence_head.") and self.confidence_head is None:
                    continue
                if self.num_fused_shared_experts > 0 and ".mlp.shared_experts." in mapped:
                    mapped = mapped.replace(
                        ".mlp.shared_experts.",
                        f".mlp.experts.{n_routed_experts}.",
                    )
                for param_name, weight_name, shard_id in stacked_params_mapping:
                    if weight_name not in mapped:
                        continue
                    candidate = mapped.replace(weight_name, param_name)
                    if candidate not in params_dict:
                        continue
                    param = params_dict[candidate]
                    weight_loader = param.weight_loader
                    if use_async_startup:
                        _submit_param_load(
                            name, candidate, param, weight_loader, loaded_weight, shard_id
                        )
                    else:
                        weight_loader(param, loaded_weight, shard_id)
                    loaded_params.add(candidate)
                    break
                else:
                    for (
                        param_name,
                        weight_name,
                        expert_id,
                        shard_id,
                    ) in expert_params_mapping:
                        if weight_name not in mapped:
                            continue
                        candidate = mapped.replace(weight_name, param_name)
                        if candidate not in params_dict:
                            continue
                        param = params_dict[candidate]
                        weight_loader = param.weight_loader
                        if use_async_startup:
                            _submit_param_load(
                                name,
                                candidate,
                                param,
                                weight_loader,
                                loaded_weight,
                                candidate,
                                shard_id=shard_id,
                                expert_id=expert_id,
                            )
                        else:
                            weight_loader(
                                param,
                                loaded_weight,
                                candidate,
                                shard_id=shard_id,
                                expert_id=expert_id,
                            )
                        loaded_params.add(candidate)
                        break
                    else:
                        if mapped not in params_dict:
                            logger.warning(
                                "DSpark V4 draft: unexpected weight %r -> %r",
                                name,
                                mapped,
                            )
                            continue
                        param = params_dict[mapped]
                        weight_loader = getattr(
                            param, "weight_loader", default_weight_loader
                        )
                        if use_async_startup:
                            _submit_param_load(
                                name, mapped, param, weight_loader, loaded_weight
                            )
                        else:
                            weight_loader(param, loaded_weight)
                        loaded_params.add(mapped)

            if use_async_startup:
                for fut in concurrent.futures.as_completed(futures):
                    fut.result()

        for stage_idx, stage in enumerate(self.stages):
            experts = getattr(getattr(stage, "mlp", None), "experts", None)
            if experts is None:
                continue
            unmatched_w = getattr(experts, "_pending_fp8_shared_weights", None)
            unmatched_s = getattr(experts, "_pending_fp8_shared_scales", None)
            if unmatched_w or unmatched_s:
                raise ValueError(
                    f"DSpark stage {stage_idx} has unmatched fused FP8 shared-expert "
                    f"tensors after weight loading: weights={list(unmatched_w or ())}, "
                    f"scales={list(unmatched_s or ())}"
                )

        self._assert_confidence_head_loaded(
            params_dict=params_dict, loaded_params=loaded_params
        )
        self.post_load_weights()

    def post_load_weights(self, is_nextn=False, weight_names=None):
        for stage in self.stages:
            stage.refresh_mhc_norm_weight_cache()

    def _assert_confidence_head_loaded(
        self, *, params_dict: dict, loaded_params: set
    ) -> None:
        if self.confidence_head is None:
            return
        confidence_param_names = {
            name for name in params_dict if name.startswith("confidence_head.")
        }
        missing = confidence_param_names - loaded_params
        if missing:
            raise ValueError(
                f"DSpark V4 confidence head is enabled but the checkpoint is missing "
                f"{sorted(missing)}. Provide a checkpoint with trained confidence weights, "
                f"or set SGLANG_DSPARK_USE_ONLINE_ESTIMATOR=1."
            )

    def _remap_dspark_weight_name(self, name: str) -> Optional[str]:
        if name.startswith(("embed.", "embed_tokens.", "head.", "lm_head.")):
            return None
        if "rotary_emb.inv_freq" in name:
            return None

        if not name.startswith("mtp."):
            return None
        parts = name.split(".", 2)
        if len(parts) < 3:
            return None
        stage_id, rest = parts[1], parts[2]

        if rest.startswith("markov_head."):
            rest = rest.replace("markov_head.embed.", "markov_head.markov_w1.", 1)
            rest = rest.replace("markov_head.head.", "markov_head.markov_w2.", 1)
            return f"markov_head.{rest[len('markov_head.') :]}"

        if rest.startswith("confidence_head."):
            if self.confidence_head is None:
                return None
            return f"confidence_head.{rest[len('confidence_head.') :]}"

        mapped_rest = rest
        mapped_rest = mapped_rest.replace("attn.", "self_attn.", 1)
        mapped_rest = mapped_rest.replace("ffn.", "mlp.", 1)
        mapped_rest = mapped_rest.replace("attn_norm.", "input_layernorm.", 1)
        mapped_rest = mapped_rest.replace("ffn_norm.", "post_attention_layernorm.", 1)
        mapped_rest = mapped_rest.replace(".w1.", ".gate_proj.")
        mapped_rest = mapped_rest.replace(".w2.", ".down_proj.")
        mapped_rest = mapped_rest.replace(".w3.", ".up_proj.")
        mapped_rest = mapped_rest.replace(".gate.tid2eid", ".topk.tid2eid")
        if mapped_rest.endswith(".gate.bias_vl"):
            return None
        mapped_rest = mapped_rest.replace(".gate.bias", ".gate.e_score_correction_bias")
        mapped_rest = mapped_rest.replace(".scale", ".weight_scale_inv")
        return f"stages.{stage_id}.{mapped_rest}"


EntryClass = [DeepseekV4ForCausalLMDSpark]
