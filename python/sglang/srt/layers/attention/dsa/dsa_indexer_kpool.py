from __future__ import annotations

import logging
import math
from typing import TYPE_CHECKING, Any, Dict, List, NamedTuple, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from transformers import PretrainedConfig

from sglang.srt.layers.attention.dsa.dsa_indexer import (
    DUAL_STREAM_TOKEN_THRESHOLD,
    rotate_activation,
)
from sglang.srt.layers.attention.dsa.dsa_indexer_metadata import BaseIndexerMetadata
from sglang.srt.layers.attention.dsa.dsa_topk_backend import TopkTransformMethod
from sglang.srt.layers.attention.dsa.paged_mqa_logits_backend import (
    DSAPagedMQALogitsBackend,
)
from sglang.srt.layers.attention.dsa.utils import (
    aiter_can_use_preshuffle_paged_mqa,
    dsa_use_prefill_cp,
)
from sglang.srt.layers.attention.mqa_logits_utils import (
    MQA_LOGITS_MAX_BYTES_ROCM,
    mqa_logits_budget_bytes,
    mqa_logits_row_bytes,
    mqa_logits_rows_per_chunk,
    mqa_logits_should_chunk,
)
from sglang.srt.layers.layernorm import LayerNorm
from sglang.srt.layers.utils.common import add_prefix
from sglang.srt.layers.utils.multi_platform import MultiPlatformOp
from sglang.srt.utils import (
    ceil_align,
    is_cuda,
    is_gfx95_supported,
    is_gfx1250_supported,
    is_hip,
    is_npu,
    is_sm100_supported,
)

if is_cuda():
    try:
        import deep_gemm
    except ImportError as e:
        deep_gemm = e

if is_npu():
    try:
        import custom_ops  # noqa: F401
    except ImportError:
        pass

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.linear import ReplicatedLinear
from sglang.srt.layers.quantization.base_config import QuantizationConfig
from sglang.srt.layers.rotary_embedding import get_rope_wrapper
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_context import (
    get_attn_backend,
    get_req_to_token_pool,
    get_token_to_kv_pool,
)
from sglang.srt.model_executor.runner import get_is_capture_mode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_utils import capture_mode
from sglang.srt.runtime_context import get_device, get_exec, get_parallel, get_spec

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool

# Query rows x heads the fused indexer q path takes (decode / verify sizes).
_FUSED_QPATH_MAX_ROWS = 16 * 64


class _PrelaunchedXProjections(NamedTuple):
    """The x-only indexer ops forked from the layer input before fused_a."""

    x: torch.Tensor
    # None when the fused q projection computes the head gate itself.
    head_weights: Optional[torch.Tensor]
    head_gate_done: Optional[torch.cuda.Event]
    gate_score: torch.Tensor
    key: torch.Tensor


class _RawQA(NamedTuple):
    """The attention's q_a before q_a_layernorm, for the fused q projection, and
    the event of the norm (run on alt_stream) that the other q_a readers wait on."""

    q_a: torch.Tensor
    norm_weight: torch.Tensor
    norm_eps: float
    normed: torch.cuda.Event


class _VerifyRowsLogitsLayout(NamedTuple):
    """A verify / draft-extend batch as ``batch`` requests of ``next_n`` rows for
    the paged MQA logits: each row's pooled length, each request's block table."""

    next_n: int
    context_lens: torch.Tensor  # [batch, next_n] int32
    block_table: torch.Tensor  # [batch, next_n * width], row b starts with request b's
    schedule_metadata: torch.Tensor


class _TopkPagedMetadata(NamedTuple):
    """The q-independent inputs of the deep_gemm branch of _get_topk_paged."""

    seqlens_32: torch.Tensor
    decode_metadata: Tuple[Any, ...]
    page_table_1: Optional[torch.Tensor]
    topk_offsets: Optional[torch.Tensor]
    verify_rows: Optional[_VerifyRowsLogitsLayout] = None


def _should_fuse_kpool_topk(metadata: BaseIndexerMetadata) -> bool:
    return envs.SGLANG_DSA_FUSE_TOPK.get() and not getattr(
        metadata, "force_unfused_topk", False
    )


def _topk_v2_plan_for(
    *, owned_plan: Optional[torch.Tensor], pool_lens: torch.Tensor
) -> Optional[torch.Tensor]:
    if owned_plan is not None and owned_plan.shape[0] == pool_lens.shape[0] + 1:
        return owned_plan
    return None


def _slice_rows(
    *, tensor: Optional[torch.Tensor], rows: slice
) -> Optional[torch.Tensor]:
    return None if tensor is None else tensor[rows]


# Below this many requests a rank's share of the logits is too small to pay for
# the top-k all-gather.
_KPOOL_TP_SPLIT_MIN_REQS = 4


class _KpoolTpSplit(NamedTuple):
    group: Any
    rank: int
    # rank r scores requests [bounds[r], bounds[r + 1])
    bounds: Tuple[int, ...]
    reqs_per_rank: int
    next_n: int


def _kpool_indexer_tp_split(
    forward_batch: ForwardBatch, n_real: int, next_n: int
) -> Optional[_KpoolTpSplit]:
    # Every input is identical across the group, so all ranks take the same
    # branch and the all-gather cannot diverge.
    if not is_hip():
        return None
    mode = forward_batch.forward_mode
    if not (mode.is_decode() or mode.is_target_verify()):
        return None
    group = get_parallel().attn_tp_group
    world = group.world_size
    reqs = n_real // next_n
    if world <= 1 or reqs * next_n != n_real:
        return None
    if reqs < max(world, _KPOOL_TP_SPLIT_MIN_REQS):
        return None
    # Whole blocks of reqs_per_rank requests in rank order (the last ranks may
    # get fewer or none): the gathered top-k holds the real rows in order up
    # front, so no rank pads and nothing is re-packed after the gather.
    per = -(-reqs // world)
    bounds = tuple(min(r * per, reqs) for r in range(world + 1))
    return _KpoolTpSplit(
        group=group,
        rank=group.rank_in_group,
        bounds=bounds,
        reqs_per_rank=per,
        next_n=next_n,
    )


def _mqa_logits_row_chunks(
    *, num_rows: int, num_cols: int, device: torch.device
) -> Tuple[slice, ...]:
    # Real capture records a fixed launch count; breakable-graph replay also sets
    # get_is_capture_mode(), but its eager breaks run here and need the budget.
    if capture_mode.is_capture_mode or torch.cuda.is_current_stream_capturing():
        return (slice(0, num_rows),)
    device_index = device.index
    assert device_index is not None, "q_fp8 must be on an indexed CUDA device"
    # The logits kernel (DeepGEMM, or AITER on ROCm) allocates them outside every
    # pool sized by mem_fraction_static, so only the free-memory budget bounds them.
    need_chunk, budget_bytes = mqa_logits_should_chunk(
        num_rows=num_rows,
        num_cols=num_cols,
        get_budget_bytes=lambda: mqa_logits_budget_bytes(
            device_index=device_index, allow_sync=True
        ),
        rocm=is_hip(),
    )
    rows_per_chunk = (
        mqa_logits_rows_per_chunk(
            num_rows=num_rows,
            row_bytes=mqa_logits_row_bytes(num_cols),
            budget_bytes=budget_bytes,
        )
        if need_chunk
        else None
    )
    if rows_per_chunk is None:
        return (slice(0, num_rows),)
    logger.debug(
        "kpool indexer chunks %d query rows x %d pooled cols into %d-row "
        "chunks (logits budget %d bytes)",
        num_rows,
        num_cols,
        rows_per_chunk,
        budget_bytes,
    )
    return tuple(
        slice(start, min(start + rows_per_chunk, num_rows))
        for start in range(0, num_rows, rows_per_chunk)
    )


class IndexerKPool(MultiPlatformOp):
    def __init__(
        self,
        hidden_size: int,
        index_n_heads: int,
        index_head_dim: int,
        rope_head_dim: int,
        index_topk: int,
        q_lora_rank: int,
        max_position_embeddings: int,
        rope_theta: float,
        layer_id: int,
        scale_fmt: Optional[str],
        block_size: int = 128,
        rope_scaling: Optional[Dict[str, Any]] = None,
        is_neox_style: bool = True,
        prefix: str = "",
        quant_config: Optional[QuantizationConfig] = None,
        alt_stream: Optional[torch.cuda.Stream] = None,
        skip_rope: bool = False,
        config: Optional[PretrainedConfig] = None,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_heads = index_n_heads
        self.head_dim = index_head_dim
        self.rope_head_dim = rope_head_dim
        self.index_topk = index_topk
        self.q_lora_rank = q_lora_rank
        self.layer_id = layer_id
        self.alt_stream = alt_stream
        self.compress_gate_stream = None
        self.skip_rope = skip_rope

        self.index_kpool = config.index_kpool
        self.index_kpool_always_select_tail = config.index_kpool_always_select_tail
        self.index_kpool_compress = config.index_kpool_compress

        assert (
            self.index_kpool > 1
            and self.index_kpool_compress
            and self.index_kpool_always_select_tail
        )

        assert self.index_topk % self.index_kpool == 0, (
            f"index_topk ({self.index_topk}) must be divisible by "
            f"index_kpool ({self.index_kpool})"
        )
        assert 64 % self.index_kpool == 0, (
            f"index_kpool ({self.index_kpool}) must divide page_size (64)"
        )

        # resolve() pins ROCm to AITER and lets --dsa-paged-mqa-logits-backend reach this path
        self.paged_mqa_logits_backend = DSAPagedMQALogitsBackend.resolve(
            get_exec().kernel.dsa_paged_mqa_logits_backend
        )

        self.index_kpool_compress_ape = nn.Parameter(
            torch.zeros(self.index_kpool, self.head_dim, dtype=torch.float32)
        )
        self.index_kpool_compress_gate = nn.Parameter(
            torch.empty(self.head_dim, self.hidden_size, dtype=torch.bfloat16)
        )

        if is_cuda() and self.alt_stream is not None:
            self.compress_gate_stream = torch.cuda.Stream()
        self.fused_head_gate_proj = (
            is_cuda() and envs.SGLANG_OPT_INDEXER_HEAD_GATE_FUSED.get()
        )
        self.fused_qpath = is_cuda() and envs.SGLANG_OPT_INDEXER_QPATH_FUSED.get()
        self.head_gate_on_side_stream = (
            self.compress_gate_stream is not None
            and envs.SGLANG_OPT_INDEXER_HEAD_GATE_SIDE.get()
        )
        # Recorded on compress_gate_stream after a side-stream head gate.
        self._head_gate_done: Optional[torch.cuda.Event] = None
        # Dependency-minimal stream schedule of the captured verify / draft-extend
        # indexer (_forward_cuda_target_verify_scheduled).
        self.head_gate_stream = None
        self.topk_meta_stream = None
        self.key_stream = None
        if (
            self.compress_gate_stream is not None
            and envs.SGLANG_OPT_DSA_INDEXER_STREAM_SCHED.get()
        ):
            self.head_gate_stream = torch.cuda.Stream()
            self.topk_meta_stream = torch.cuda.Stream()
            if envs.SGLANG_OPT_DSA_INDEXER_PRELAUNCH.get():
                self.key_stream = torch.cuda.Stream()
        self._prelaunched: Optional[_PrelaunchedXProjections] = None

        if is_cuda():
            self.sm_count = deep_gemm.get_num_sms()
            self.half_device_sm_count = ceil_align(self.sm_count // 2, 8)
        self.verify_logits_one_pass = (
            self.head_gate_stream is not None
            and envs.SGLANG_OPT_DSA_VERIFY_LOGITS_ONE_PASS.get()
        )
        self.verify_logits_b1 = (
            self.verify_logits_one_pass
            and envs.SGLANG_OPT_DSA_VERIFY_LOGITS_B1_DYNAMIC_TILES.get()
        )
        if self.verify_logits_one_pass:
            self._prepare_verify_logits_one_pass()
        self.fused_q_proj = (
            self.head_gate_stream is not None
            and envs.SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ.get()
            and is_sm100_supported()
        )
        self.fused_q_proj_norm = (
            self.fused_q_proj
            and self.key_stream is not None
            and envs.SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM.get()
        )
        if self.fused_q_proj:
            from sglang.kernels.ops.attention.dsa.indexer_q_proj import (
                prewarm_indexer_q_proj,
            )

            prewarm_indexer_q_proj()
        self._raw_q_a: Optional[_RawQA] = None
        # [wk; compress gate] for one GEMM on the prelaunched key stream, built
        # by fuse_x_projections().
        self.fused_k_gate_gemm = (
            self.key_stream is not None
            and envs.SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM.get()
        )
        self.key_gate_weight: Optional[torch.Tensor] = None

        self.wq_b = ReplicatedLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wq_b", prefix),
        )

        self.wk = ReplicatedLinear(
            self.hidden_size,
            self.head_dim,
            bias=False,
            quant_config=quant_config,
            prefix=add_prefix("wk", prefix),
        )
        # Keep weights_proj in FP32 because its accumulation/scale path requires FP32;
        # checkpoint BF16 weights are cast on load.
        self.weights_proj = ReplicatedLinear(
            self.hidden_size,
            self.n_heads,
            bias=False,
            params_dtype=torch.float32,
            prefix=add_prefix("weights_proj", prefix),
        )
        self.k_norm = LayerNorm(self.head_dim, dtype=torch.float32)
        # [wk | compress gate | weights_proj] in bf16, built by fuse_x_projections().
        self.x_proj_weight: Optional[torch.Tensor] = None
        if not self.skip_rope:
            self.rotary_emb = get_rope_wrapper(
                rope_head_dim,
                rotary_dim=rope_head_dim,
                max_position=max_position_embeddings,
                base=rope_theta,  # type: ignore
                rope_scaling=rope_scaling,
                is_neox_style=is_neox_style,
                device=get_device().device,
            )
        self.block_size = block_size
        self.scale_fmt = scale_fmt
        self.softmax_scale = self.head_dim**-0.5

    @torch.compile(dynamic=True)
    def _get_logits_head_gate(self, x: torch.Tensor, q_scale: torch.Tensor):
        weights, _ = self.weights_proj(x.float())
        weights = weights * self.n_heads**-0.5
        weights = weights.unsqueeze(-1) * q_scale * self.softmax_scale
        return weights

    @torch.compile(dynamic=True)
    def _project_head_gates(self, x: torch.Tensor) -> torch.Tensor:
        weights, _ = self.weights_proj(x.float())
        return weights

    def _use_fused_head_gate_proj(self, x: torch.Tensor) -> bool:
        from sglang.kernels.ops.attention.dsa.head_gate import (
            INDEXER_HEAD_GATE_PROJ_MAX_M,
        )

        return (
            self.fused_head_gate_proj
            and x.dim() == 2
            and x.shape[0] <= INDEXER_HEAD_GATE_PROJ_MAX_M
            and self.weights_proj.weight.dtype == torch.float32
        )

    def _project_and_scale_head_gates(self, x: torch.Tensor) -> torch.Tensor:
        # The compiled op runs four kernels (cast, split-K sgemm, reduce, scale);
        # the fused one is a single launch for decode / verify row counts.
        if self._use_fused_head_gate_proj(x):
            from sglang.kernels.ops.attention.dsa.head_gate import (
                indexer_head_gate_proj,
            )

            return indexer_head_gate_proj(
                x, self.weights_proj.weight, self.n_heads**-0.5
            )
        return self._project_and_scale_head_gates_compiled(x)

    @torch.compile(dynamic=True)
    def _project_and_scale_head_gates_compiled(self, x: torch.Tensor) -> torch.Tensor:
        weights, _ = self.weights_proj(x.float())
        return weights * self.n_heads**-0.5

    @torch.compile(dynamic=True)
    def _apply_q_scale_and_softmax_scale(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ) -> torch.Tensor:
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    @torch.compile(dynamic=True)
    def _apply_unscaled_head_gate_weights(
        self, weights: torch.Tensor, q_scale: torch.Tensor
    ) -> torch.Tensor:
        weights = weights * self.n_heads**-0.5
        return weights.unsqueeze(-1) * q_scale * self.softmax_scale

    def _resolve_head_gate_weights(
        self, x, q_scale, head_weights, *, head_weights_are_unscaled=False
    ):
        if head_weights is None and self._use_fused_head_gate_proj(x):
            head_weights = self._project_and_scale_head_gates(x)
            head_weights_are_unscaled = False
        if head_weights is not None:
            if head_weights_are_unscaled:
                return self._apply_unscaled_head_gate_weights(head_weights, q_scale)
            return self._apply_q_scale_and_softmax_scale(head_weights, q_scale)
        return self._get_logits_head_gate(x, q_scale)

    def fuse_x_projections(self) -> None:
        """Stack wk, the compress gate and weights_proj into x_proj_weight, so the
        target-verify path projects x once (fp32 out) instead of three GEMMs.

        Must run again after any of the three is reloaded. An existing stack is
        refreshed in place: captured CUDA graphs keep reading its address, so they
        cannot fall back to the unfused path, and a reload that the bf16 stack cannot
        hold exactly is rejected."""
        self._fuse_key_gate_projection()
        if not is_gfx95_supported():
            return
        wk = getattr(self.wk, "weight", None)
        head = self.weights_proj.weight
        if (
            (not self.skip_rope and self.rope_head_dim > 0)
            or wk is None
            or wk.dtype != torch.bfloat16
            or self.index_kpool_compress_gate.dtype != torch.bfloat16
            or not (self.k_norm.elementwise_affine and self.k_norm.use_bias)
        ):
            return
        # weights_proj is held in fp32 but loaded from bf16: stacking it must be exact
        head_exact = torch.equal(head.bfloat16().float(), head.float())
        parts = [wk.data, self.index_kpool_compress_gate.data, head.data.bfloat16()]
        if self.x_proj_weight is None:
            if head_exact:
                self.x_proj_weight = torch.cat(parts).contiguous()
            return
        if not head_exact:
            raise ValueError(
                f"Layer {self.layer_id}: reloaded indexer weights_proj is not bf16-exact, "
                "but target verify already runs on the bf16 stacked x projection; send "
                "bf16-representable weights_proj values."
            )
        torch.cat(parts, out=self.x_proj_weight)

    def _fuse_key_gate_projection(self) -> None:
        """Stack wk and the compress gate into key_gate_weight (refreshed in place
        on reload, as x_proj_weight) for SGLANG_OPT_DSA_INDEXER_FUSED_K_GATE_GEMM."""
        if not self.fused_k_gate_gemm:
            return
        wk = getattr(self.wk, "weight", None)
        gate = self.index_kpool_compress_gate
        if (
            wk is None
            or wk.dtype != torch.bfloat16
            or gate.dtype != torch.bfloat16
            or wk.shape != gate.shape
        ):
            return
        if self.key_gate_weight is None:
            self.key_gate_weight = torch.cat([wk.data, gate.data]).contiguous()
        else:
            torch.cat([wk.data, gate.data], out=self.key_gate_weight)

    def _use_fused_k_gate_gemm(self, x: torch.Tensor) -> bool:
        return (
            self.key_gate_weight is not None
            and not getattr(self.wk, "set_lora", False)
            and x.dim() == 2
            and x.dtype == torch.bfloat16
            and x.is_contiguous()
        )

    def _project_key_and_gate(
        self, x: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """(k_norm(wk(x)), compress gate score) from one GEMM on [wk; gate]."""
        from sglang.srt.layers.quantization.unquant import _bf16_low_m_autotune

        y = _bf16_low_m_autotune(x, self.key_gate_weight, None)
        if y is None:
            y = F.linear(x, self.key_gate_weight)
        return self.k_norm(y[:, : self.head_dim]), y[:, self.head_dim :]

    def _fused_q_proj_usable(self, x: torch.Tensor, q_a: torch.Tensor) -> bool:
        from sglang.kernels.ops.attention.dsa.indexer_q_proj import (
            indexer_q_proj_supported,
        )

        return (
            self.fused_q_proj
            and not getattr(self.wq_b, "set_lora", False)
            and not getattr(self.weights_proj, "set_lora", False)
            and indexer_q_proj_supported(
                q_a, x, self.wq_b.weight, self.weights_proj.weight
            )
        )

    def fused_q_proj_takes_raw_q_a(self, x: torch.Tensor, q_a: torch.Tensor) -> bool:
        """Whether the scheduled verify indexer can norm this raw q_a itself
        (SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ_NORM); then the caller norms q_a on
        alt_stream and passes it with stash_raw_q_a()."""
        return self.fused_q_proj_norm and self._fused_q_proj_usable(x, q_a)

    def stash_raw_q_a(
        self,
        q_a: torch.Tensor,
        norm_weight: torch.Tensor,
        norm_eps: float,
        normed: torch.cuda.Event,
    ) -> None:
        """For the next indexer call: its q_lora is normed on alt_stream (``normed``)."""
        self._raw_q_a = _RawQA(q_a, norm_weight, float(norm_eps), normed)

    def _fused_q_proj(
        self, x: torch.Tensor, q_a: torch.Tensor, raw: Optional[_RawQA] = None
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """wq_b, the head gate and _fused_qpath in one launch; with ``raw``, from
        the raw q_a and its q_a_layernorm."""
        from sglang.kernels.ops.attention.dsa.indexer_q_proj import indexer_q_proj

        return indexer_q_proj(
            q_a,
            x,
            self.wq_b.weight,
            self.weights_proj.weight,
            self.softmax_scale,
            self.scale_fmt,
            q_norm_weight=raw.norm_weight if raw is not None else None,
            q_norm_eps=raw.norm_eps if raw is not None else 1e-5,
        )

    def _use_fused_x_proj(self) -> bool:
        """The stack holds base weights only, built before LoRA wraps any module: an
        adapter on wk or weights_proj must take the unfused path, which applies it.
        wq_b runs as a module call on both paths."""
        return self.x_proj_weight is not None and not any(
            getattr(getattr(self, name, None), "set_lora", False)
            for name in ("wk", "weights_proj")
        )

    def _get_q_k_fused_x_proj(
        self, q_lora: torch.Tensor, x: torch.Tensor, norm_and_rotate: bool = True
    ):
        """``norm_and_rotate=False`` returns the fp32 key projection and the query
        before its Hadamard rotation; the caller applies ``k_norm`` and the rotation."""
        from sglang.kernels.ops.attention.fla.layernorm_gated import _layer_norm_fwd

        d = self.head_dim
        proj = torch.mm(x, self.x_proj_weight.t(), out_dtype=torch.float32)
        query, _ = self.wq_b(q_lora)
        query = rearrange(query, "l (h d) -> l h d", d=d)
        if not norm_and_rotate:
            return query, proj[:, :d], proj[:, d : 2 * d], proj[:, 2 * d :]
        key = torch.empty(x.shape[0], d, dtype=torch.bfloat16, device=x.device)
        _layer_norm_fwd(
            proj[:, :d],
            self.k_norm.weight,
            self.k_norm.bias,
            self.k_norm.variance_epsilon,
            out=key,
            return_stats=False,
        )
        return rotate_activation(query), key, proj[:, d : 2 * d], proj[:, 2 * d :]

    def _can_overlap_prefill(
        self,
        forward_batch: ForwardBatch,
        return_indices: bool,
    ) -> bool:
        return (
            self.alt_stream is not None
            and return_indices
            and forward_batch.forward_mode.is_extend_without_speculative()
            and not get_is_capture_mode()
            and not is_in_breakable_cuda_graph()
            and not dsa_use_prefill_cp(forward_batch)
        )

    @staticmethod
    def _get_index_k_read_buffer(pool, layer_id: int) -> torch.Tensor:
        if hasattr(pool, "get_broadcastable_index_k_with_scale_buffer"):
            return pool.get_broadcastable_index_k_with_scale_buffer(layer_id)
        if hasattr(pool, "_get_broadcastable_index_buffer"):
            return pool._get_broadcastable_index_buffer(layer_id)
        return pool.get_index_k_with_scale_buffer(layer_id=layer_id)

    def _write_compressed_pooled_index_cache(
        self,
        slot_k,
        slot_score,
        write_locs,
        layer_id,
        write_mask=None,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        if slot_k.shape[0] == 0:
            if return_compressed:
                return (
                    torch.empty(
                        (0, self.head_dim),
                        dtype=torch.float8_e4m3fn,
                        device=slot_k.device,
                    ),
                    torch.empty((0,), dtype=torch.float32, device=slot_k.device),
                )
            return None
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_softmax_rotate_write_cache,
        )

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)

        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
        return kpool_softmax_rotate_write_cache(
            pool=pool,
            buf=buf,
            slot_k=slot_k,
            slot_score=slot_score,
            ape=self.index_kpool_compress_ape,
            loc=write_locs.contiguous(),
            write_mask=write_mask.contiguous() if write_mask is not None else None,
            round_scale=self.scale_fmt is not None,
            return_compressed=return_compressed,
            write_cache=write_cache,
        )

    @staticmethod
    def _write_returned_compressed_pooled_index_cache(
        layer_id, write_locs, k_fp8, k_scale
    ):
        if k_fp8.shape[0] == 0:
            return
        get_token_to_kv_pool().set_index_k_scale_buffer(
            layer_id=layer_id,
            loc=write_locs.contiguous(),
            index_k=k_fp8.contiguous(),
            index_k_scale=k_scale.contiguous(),
        )

    def _compress_write_decode(
        self,
        key,
        gate_score,
        positions,
        forward_batch,
        layer_id,
        metadata,
    ):
        batch = key.shape[0]
        if batch == 0:
            return

        pool = get_token_to_kv_pool()
        if hasattr(pool, "invalidate_index_buffer_for_layer"):
            pool.invalidate_index_buffer_for_layer(layer_id)

        pool.kpool_decode_update_index_cache(
            layer_id=layer_id,
            key=key,
            slot_score=gate_score,
            ape=self.index_kpool_compress_ape,
            block_tables=metadata.get_page_table_64(),
            req_pool_indices=forward_batch.req_pool_indices[:batch],
            positions=positions[:batch],
            seq_lens=metadata.get_seqlens_int32()[:batch],
            out_cache_loc=forward_batch.out_cache_loc[:batch],
            round_scale=self.scale_fmt is not None,
        )

    def _compress_write_extend(
        self,
        key,
        gate_score,
        forward_batch,
        layer_id,
        metadata,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )
        attn_metadata = metadata.attn_metadata
        plan = attn_metadata.kpool_extend_plan
        if plan is not None:
            import os

            from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
                kpool_assemble_softmax_rotate_write_cache,
                scatter_kpool_tail_updates,
            )

            pool = get_token_to_kv_pool()
            if hasattr(pool, "invalidate_index_buffer_for_layer"):
                pool.invalidate_index_buffer_for_layer(layer_id)

            writes, tails = plan.writes, plan.tails
            if writes.is_empty and tails.is_empty:
                return None

            tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)
            if os.environ.get("SGLANG_DSA_KPOOL_DEBUG_BOUNDS") == "1":
                if not writes.is_empty:
                    active = torch.ones_like(writes.req, dtype=torch.bool)
                    if bool(active.any().item()):
                        active_req = writes.req[active]
                        active_write_loc = writes.write_loc[active]
                        active_chunk_max = writes.chunk_src[active].to(
                            torch.long
                        ) + torch.clamp(
                            self.index_kpool
                            - writes.n_from_tail[active].to(torch.long)
                            - 1,
                            min=0,
                        )
                        max_chunk = int(active_chunk_max.max().item())
                        min_chunk = int(writes.chunk_src[active].min().item())
                        min_req = int(active_req.min().item())
                        max_req = int(active_req.max().item())
                        min_loc = int(active_write_loc.min().item())
                        max_loc = int(active_write_loc.max().item())
                        max_page = max_loc // int(pool.index_page_size)
                        if (
                            min_chunk < 0
                            or max_chunk >= key.shape[0]
                            or max_chunk >= gate_score.shape[0]
                            or min_req < 0
                            or max_req >= tail_k_buf.shape[0]
                            or min_loc < 0
                            or max_page
                            >= pool.get_index_k_with_scale_buffer(
                                layer_id=layer_id
                            ).shape[0]
                        ):
                            raise RuntimeError(
                                "DSA kpool write plan out of bounds: "
                                f"{key.shape=}, {gate_score.shape=}, {tail_k_buf.shape=}, "
                                f"{pool.get_index_k_with_scale_buffer(layer_id=layer_id).shape=}, "
                                f"{min_chunk=}, {max_chunk=}, {min_req=}, {max_req=}, "
                                f"{min_loc=}, {max_loc=}, {pool.index_page_size=}"
                            )
                if not tails.is_empty:
                    tail_chunk_max = tails.chunk_src.to(torch.long) + torch.clamp(
                        tails.n_write.to(torch.long) - 1, min=0
                    )
                    max_tail_chunk = int(tail_chunk_max.max().item())
                    min_tail_chunk = int(tails.chunk_src.min().item())
                    min_tail_req = int(tails.req.min().item())
                    max_tail_req = int(tails.req.max().item())
                    if (
                        min_tail_chunk < 0
                        or max_tail_chunk >= key.shape[0]
                        or min_tail_req < 0
                        or max_tail_req >= tail_k_buf.shape[0]
                    ):
                        raise RuntimeError(
                            "DSA kpool tail plan out of bounds: "
                            f"{key.shape=}, {tail_k_buf.shape=}, "
                            f"{min_tail_chunk=}, {max_tail_chunk=}, "
                            f"{min_tail_req=}, {max_tail_req=}"
                        )
            if not writes.is_empty:
                buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
                kpool_assemble_softmax_rotate_write_cache(
                    pool=pool,
                    buf=buf,
                    chunk_k=key,
                    chunk_score=gate_score,
                    tail_k=tail_k_buf,
                    tail_score=tail_score_buf,
                    req_pool_idx=writes.req,
                    n_from_tail=writes.n_from_tail,
                    chunk_src_start=writes.chunk_src,
                    tail_logical_base=writes.tail_logical_base,
                    ape=self.index_kpool_compress_ape,
                    loc=writes.write_loc,
                    round_scale=self.scale_fmt is not None,
                )

            if not tails.is_empty:
                scatter_kpool_tail_updates(
                    pool=pool,
                    chunk_k=key,
                    chunk_score=gate_score,
                    tail_k=tail_k_buf,
                    tail_score=tail_score_buf,
                    req_pool_idx=tails.req,
                    dst_logical_start=tails.dst_logical_start,
                    chunk_src_start=tails.chunk_src,
                    n_write=tails.n_write,
                )
            return None

        kpool = self.index_kpool
        block_tables = metadata.get_page_table_64()
        q_offset = 0
        compressed_by_batch = (
            [None for _ in range(forward_batch.batch_size)]
            if return_compressed
            else None
        )

        for i in range(forward_batch.batch_size):
            q_len = int(forward_batch.extend_seq_lens_cpu[i])
            if q_len == 0:
                continue

            req_pool_idx = forward_batch.req_pool_indices[i].to(torch.long)
            key_chunk = key[q_offset : q_offset + q_len]
            score_chunk = gate_score[q_offset : q_offset + q_len]
            seq_len = int(forward_batch.seq_lens_cpu[i].item())
            first_pos = seq_len - q_len
            first_slot = first_pos % kpool

            if first_slot != 0:
                raise NotImplementedError(
                    "index_kpool_compress extend requires kpool-aligned chunk "
                    "starts. Set chunked_prefill_size % index_kpool == 0 and "
                    "avoid non-aligned prefix reuse."
                )

            pool_start_id = first_pos // kpool
            page_size = attn_metadata.page_size
            use_returned_compressed = return_compressed and (
                not write_cache or pool_start_id == 0
            )
            n_pools = q_len // kpool
            n_drain = n_pools * kpool
            if n_pools > 0:
                slot_k = key_chunk[:n_drain].view(n_pools, kpool, self.head_dim)
                slot_score = score_chunk[:n_drain].view(n_pools, kpool, self.head_dim)
                from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
                    compute_pooled_write_locs,
                )

                num_token_pages = (seq_len + page_size - 1) // page_size
                token_page_table = block_tables[i, :num_token_pages].contiguous()
                pool_ids = pool_start_id + torch.arange(
                    n_pools, dtype=torch.int64, device=key.device
                )
                write_locs = compute_pooled_write_locs(
                    token_page_table, pool_ids, kpool
                )
                compressed = self._write_compressed_pooled_index_cache(
                    slot_k,
                    slot_score,
                    write_locs,
                    layer_id,
                    return_compressed=use_returned_compressed,
                    write_cache=write_cache,
                )
                if compressed_by_batch is not None and compressed is not None:
                    compressed_by_batch[i] = (
                        pool_start_id,
                        compressed[0],
                        compressed[1],
                        write_locs.contiguous(),
                    )

            n_remain = q_len - n_drain
            get_token_to_kv_pool().set_compress_tail_for_request(
                layer_id=layer_id,
                req_pool_idx=req_pool_idx,
                key_tail=key_chunk[n_drain:] if n_remain > 0 else key_chunk[:0],
                score_tail=score_chunk[n_drain:] if n_remain > 0 else score_chunk[:0],
                n_remain=n_remain,
                dst_logical_start=first_pos + n_drain,
            )
            q_offset += q_len

        return compressed_by_batch

    def _compress_write(
        self,
        x,
        key,
        positions,
        forward_batch,
        layer_id,
        metadata,
        gate_score: Optional[torch.Tensor] = None,
        return_compressed: bool = False,
        write_cache: bool = True,
    ):
        if gate_score is None:
            gate_score = F.linear(x, self.index_kpool_compress_gate)

        from sglang.srt.layers.cp.interleave_kpool import materialize_compression_inputs

        key, gate_score, positions = materialize_compression_inputs(
            key, gate_score, positions, forward_batch
        )
        if key.shape[0] == 0:
            return None

        if forward_batch.forward_mode.is_decode_or_idle():
            self._compress_write_decode(
                key=key,
                gate_score=gate_score,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
            )
        elif forward_batch.forward_mode.is_extend():
            return self._compress_write_extend(
                key=key,
                gate_score=gate_score,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                return_compressed=return_compressed,
                write_cache=write_cache,
            )
        else:
            raise NotImplementedError(
                "index_kpool_compress currently supports decode and extend only."
            )
        return None

    def _compute_gate_score_if_missing(
        self, x: torch.Tensor, gate_score: Optional[torch.Tensor]
    ) -> torch.Tensor:
        if gate_score is not None:
            return gate_score
        return F.linear(x, self.index_kpool_compress_gate)

    def _get_q_k_bf16(
        self,
        q_lora: torch.Tensor,
        x: torch.Tensor,
        positions: torch.Tensor,
        enable_dual_stream: bool,
        forward_batch: ForwardBatch,
        precompute_compress_gate: bool = False,
        precompute_head_gate: bool = False,
        defer_rotate: bool = False,
        head_gate_side: bool = False,
    ):
        """``defer_rotate``: return the query before its Hadamard rotation (the
        caller fuses it into the quantization). ``head_gate_side``: run the head
        gate on compress_gate_stream; the caller waits on ``_head_gate_done``."""
        gate_score = None
        head_weights = None
        apply_rope = not self.skip_rope and self.rope_head_dim > 0
        if enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if precompute_compress_gate or head_gate_side:
                assert self.compress_gate_stream is not None
                self.compress_gate_stream.wait_stream(current_stream)
            if precompute_head_gate and head_gate_side:
                with torch.cuda.stream(self.compress_gate_stream):
                    head_weights = self._project_and_scale_head_gates(x)
                    # An event, not a stream join: the compress-gate GEMM queued
                    # after it stays off the q chain.
                    self._head_gate_done = torch.cuda.Event()
                    self._head_gate_done.record(self.compress_gate_stream)

            with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                self.half_device_sm_count
            ):
                query, _ = self.wq_b(q_lora)
                query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
                q_rope, _ = torch.split(
                    query,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )
            if precompute_head_gate and not head_gate_side:
                head_weights = self._project_and_scale_head_gates(x)
            if not apply_rope and not defer_rotate:
                query = rotate_activation(query)
            with torch.cuda.stream(self.alt_stream):
                key, _ = self.wk(x)
                key = self.k_norm(key)

                k_rope, _ = torch.split(
                    key,
                    [self.rope_head_dim, self.head_dim - self.rope_head_dim],
                    dim=-1,
                )

            if precompute_compress_gate:
                with torch.cuda.stream(self.compress_gate_stream):
                    gate_score = F.linear(x, self.index_kpool_compress_gate)

            current_stream.wait_stream(self.alt_stream)
        else:
            query, _ = self.wq_b(q_lora)
            query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)
            q_rope, _ = torch.split(
                query, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )
            key, _ = self.wk(x)
            key = self.k_norm(key)
            k_rope, _ = torch.split(
                key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
            )

        if apply_rope:
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)

            query[..., : self.rope_head_dim] = q_rope
            key[..., : self.rope_head_dim] = k_rope

        if (apply_rope or not enable_dual_stream) and not defer_rotate:
            query = rotate_activation(query)

        return query, key, gate_score, head_weights

    def _get_k_bf16(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
    ):
        key, _ = self.wk(x)
        key = self.k_norm(key)
        k_rope, _ = torch.split(
            key, [self.rope_head_dim, self.head_dim - self.rope_head_dim], dim=-1
        )

        if not self.skip_rope:
            _, k_rope = self.rotary_emb(positions, k_rope, k_rope)
            key[..., : self.rope_head_dim] = k_rope
        return key

    def _full_topk_for_short_sequence(
        self, metadata: BaseIndexerMetadata
    ) -> torch.Tensor:
        topk_full = metadata.trivial_topk(self.index_topk)
        if self.index_kpool == 1:
            return topk_full
        padding = torch.full(
            (topk_full.shape[0], self.index_kpool - 1),
            -1,
            dtype=topk_full.dtype,
            device=topk_full.device,
        )
        return torch.cat([topk_full, padding], dim=1)

    def _topk_from_kpool_logits(
        self,
        logits: torch.Tensor,
        pool_lens: torch.Tensor,
        seq_lens: Optional[torch.Tensor] = None,
        page_table: Optional[torch.Tensor] = None,
        topk_offsets: Optional[torch.Tensor] = None,
        row_starts: Optional[torch.Tensor] = None,
        out_rows: Optional[int] = None,
        page_table_row_index: Optional[torch.Tensor] = None,
        topk_v2_plan: Optional[torch.Tensor] = None,
        pad_rows_unset: bool = False,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            topk_from_pooled_history_logits,
        )

        n_rows = logits.shape[0]
        if (
            page_table is not None
            and page_table_row_index is None
            and page_table.shape[0] != n_rows
        ):
            page_table = page_table[:n_rows]
        if topk_offsets is not None and topk_offsets.shape[0] != n_rows:
            topk_offsets = topk_offsets[:n_rows]
        if page_table_row_index is not None and page_table_row_index.shape[0] != n_rows:
            page_table_row_index = page_table_row_index[:n_rows]

        return topk_from_pooled_history_logits(
            logits=logits,
            group_lengths=pool_lens,
            kpool=self.index_kpool,
            topk=self.index_topk,
            page_table=page_table,
            topk_offsets=topk_offsets,
            seq_lens=seq_lens,
            row_starts=row_starts,
            out_rows=out_rows,
            page_table_row_index=page_table_row_index,
            topk_v2_plan=topk_v2_plan,
            pad_rows_unset=pad_rows_unset,
        )

    @staticmethod
    def _kpool_verify_next_n_layout(
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
        pool_seqlens: torch.Tensor,
        pool_block_tables: torch.Tensor,
        n_real: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, int]:
        """AITER paged-MQA inputs that score each request's draft rows as one
        ``next_n`` query instead of one query per row.

        A request's draft rows share one page table, so row ``b * next_n`` read
        ``next_n`` rows wide is that request's table; blocks past its width
        fall in the request's own duplicate rows and only feed columns the
        kernel's ``max_model_len`` store mask drops.
        """
        plan = metadata.attn_metadata.kpool_write_plan
        if (
            not forward_batch.forward_mode.is_target_verify()
            or plan is None
            or plan.pool_context_lens_per_req is None
        ):
            return pool_seqlens, pool_block_tables, 1
        next_n = plan.num_draft_tokens
        if (
            next_n <= 1
            or n_real % next_n != 0
            or pool_block_tables.shape[0] < n_real
            or not pool_block_tables.is_contiguous()
        ):
            return pool_seqlens, pool_block_tables, 1
        bs = n_real // next_n
        return (
            plan.pool_context_lens_per_req[:bs],
            pool_block_tables[:n_real].view(bs, -1),
            next_n,
        )

    def _get_kpool_decode_metadata(
        self,
        metadata: BaseIndexerMetadata,
        block_tables: torch.Tensor,
        seqlens_32: torch.Tensor,
        blocksize: int,
        build_schedule_metadata: bool = True,
    ) -> Tuple[
        torch.Tensor,
        torch.Tensor,
        torch.Tensor,
        Optional[torch.Tensor],
        Optional[torch.Tensor],
    ]:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            build_pooled_page_table_64,
        )

        attn_metadata = metadata.attn_metadata
        plan = attn_metadata.kpool_write_plan
        if plan is not None and plan.pool_seqlens_per_q is not None:
            pool_seqlens = plan.pool_seqlens_per_q[: seqlens_32.shape[0]]
            pool_context_lens = pool_seqlens.contiguous().view(-1, 1)
            pool_block_tables = attn_metadata.pooled_real_page_table
            if (
                pool_block_tables is None
                or attn_metadata.pooled_index_kpool != self.index_kpool
            ):
                pool_block_tables = build_pooled_page_table_64(
                    block_tables, self.index_kpool
                ).contiguous()
            pool_schedule_metadata = plan.pool_schedule_metadata
            if pool_schedule_metadata is None and build_schedule_metadata:
                pool_schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                    pool_context_lens.clamp(min=1), blocksize, self.sm_count
                )
            return (
                pool_seqlens,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                _topk_v2_plan_for(
                    owned_plan=plan.pool_topk_v2_plan, pool_lens=pool_seqlens
                ),
            )

        pool_seqlens = attn_metadata.pooled_cache_seqlens_int32
        topk_v2_plan = attn_metadata.pooled_topk_v2_plan
        pool_block_tables = attn_metadata.pooled_real_page_table
        pool_schedule_metadata = attn_metadata.pooled_paged_mqa_schedule_metadata

        if (
            pool_seqlens is None
            or pool_block_tables is None
            or attn_metadata.pooled_index_kpool != self.index_kpool
        ):
            pool_seqlens = torch.div(
                seqlens_32, self.index_kpool, rounding_mode="floor"
            ).to(torch.int32)
            pool_block_tables = build_pooled_page_table_64(
                block_tables, self.index_kpool
            ).contiguous()
            pool_schedule_metadata = None
            topk_v2_plan = None
        else:
            pool_seqlens = pool_seqlens[: seqlens_32.shape[0]]
            pool_block_tables = pool_block_tables[
                : block_tables.shape[0],
                : (block_tables.shape[1] + self.index_kpool - 1) // self.index_kpool,
            ]

        pool_context_lens = pool_seqlens.contiguous().view(-1, 1)
        if pool_schedule_metadata is None and build_schedule_metadata:
            pool_schedule_metadata = deep_gemm.get_paged_mqa_logits_metadata(
                pool_context_lens.clamp(min=1), blocksize, self.sm_count
            )

        return (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            _topk_v2_plan_for(owned_plan=topk_v2_plan, pool_lens=pool_seqlens),
        )

    @staticmethod
    def _kpool_fused_topk_mapping(
        metadata: BaseIndexerMetadata,
        paged_page_table: Optional[torch.Tensor] = None,
        paged_page_table_row_index: Optional[torch.Tensor] = None,
    ) -> Tuple[Optional[torch.Tensor], Optional[torch.Tensor], Optional[torch.Tensor]]:
        if not _should_fuse_kpool_topk(metadata):
            return None, None, None

        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        if topk_method == TopkTransformMethod.PAGED:
            page_table_1 = (
                paged_page_table
                if paged_page_table is not None
                else attn_metadata.page_table_1
            )
            assert page_table_1 is not None
            row_index = paged_page_table_row_index
            return page_table_1, None, row_index
        if topk_method == TopkTransformMethod.RAGGED:
            return None, attn_metadata.topk_indices_offset, None
        return None, None, None

    @staticmethod
    def _fp8_mqa_logits(
        q_fp8: torch.Tensor,
        k_fp8: torch.Tensor,
        k_scale: torch.Tensor,
        weights: torch.Tensor,
        starts: torch.Tensor,
        ends: torch.Tensor,
        *,
        clean_logits: bool,
    ) -> torch.Tensor:
        """Ragged MQA logits: DeepGEMM on CUDA, AITER's Triton kernel on ROCm."""
        if is_hip():
            from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

            # above 2 GiB of fp32 logits the kernel miscompiles and abort()s the
            # process (ROCm/aiter#5114); rows are independent, so block the queries
            num_q, num_k = q_fp8.shape[0], k_fp8.shape[0]
            rows_per_call = mqa_logits_rows_per_chunk(
                num_rows=num_q,
                # aiter pads each output row to 256 columns
                row_bytes=mqa_logits_row_bytes(num_k),
                budget_bytes=MQA_LOGITS_MAX_BYTES_ROCM,
            )
            if rows_per_call is None:
                return fp8_mqa_logits(
                    q_fp8,
                    k_fp8,
                    k_scale,
                    weights,
                    starts,
                    ends,
                    clean_logits=clean_logits,
                )
            logits = torch.empty(
                (num_q, num_k), dtype=torch.float32, device=q_fp8.device
            )
            for i in range(0, num_q, rows_per_call):
                rows = slice(i, i + rows_per_call)
                logits[rows] = fp8_mqa_logits(
                    q_fp8[rows],
                    k_fp8,
                    k_scale,
                    weights[rows],
                    starts[rows],
                    ends[rows],
                    clean_logits=clean_logits,
                )
            return logits

        return deep_gemm.fp8_mqa_logits(
            q_fp8, (k_fp8, k_scale), weights, starts, ends, clean_logits=clean_logits
        )

    @staticmethod
    def _should_use_tilelang_paged_mqa_logits(q_fp8: torch.Tensor) -> bool:
        # q_fp8 is [tokens, heads, dim], without the next_n dim
        if not is_cuda():
            return False
        arch_major, _ = torch.cuda.get_device_capability(q_fp8.device)
        num_heads = q_fp8.shape[1]
        return arch_major == 9 and num_heads not in (32, 64)

    def _uses_deep_gemm_paged_logits(self, device: torch.device) -> bool:
        # The predicate of _get_topk_paged's deep_gemm branch.
        if self.paged_mqa_logits_backend.is_aiter() or not is_cuda():
            return False
        arch_major, _ = torch.cuda.get_device_capability(device)
        return not (arch_major == 9 and self.n_heads not in (32, 64))

    def _build_topk_paged_metadata(
        self,
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
    ) -> _TopkPagedMetadata:
        """The q-independent calls of _get_topk_paged (deep_gemm branch), in its
        order, so they can be issued on a side stream ahead of the q chain."""
        pool = get_token_to_kv_pool()
        assert pool.index_page_size == 64, "only support page size 64"
        block_tables = metadata.get_page_table_64()
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        decode_metadata = self._get_kpool_decode_metadata(
            metadata=metadata,
            block_tables=block_tables,
            seqlens_32=seqlens_32,
            blocksize=64,
            build_schedule_metadata=True,
        )
        page_table_1, topk_offsets, _ = self._kpool_fused_topk_mapping(metadata)
        return _TopkPagedMetadata(
            seqlens_32=seqlens_32,
            decode_metadata=decode_metadata,
            page_table_1=page_table_1,
            topk_offsets=topk_offsets,
            verify_rows=(
                self._verify_rows_logits_layout(
                    forward_batch, metadata, decode_metadata
                )
                if self.verify_logits_one_pass
                else None
            ),
        )

    def _prepare_verify_logits_one_pass(self) -> None:
        """Build the one-pass logits kernels for the configured draft-token count
        (outside graph capture); other row counts take DeepGEMM's next_n layout."""
        from sglang.kernels.ops.attention.dsa import paged_mqa_logits_one_pass as op

        next_n = get_spec().speculative_num_draft_tokens
        self.verify_logits_rows = (
            next_n if next_n is not None and op.is_supported(next_n) else None
        )
        if self.verify_logits_rows is not None:
            op.prepare_paged_mqa_logits_one_pass(
                self.verify_logits_rows,
                torch.device("cuda", torch.cuda.current_device()),
                b1_prewait=True if self.verify_logits_b1 else None,
            )

    def _verify_rows_logits_layout(
        self,
        forward_batch: ForwardBatch,
        metadata: BaseIndexerMetadata,
        decode_metadata: Tuple[Any, ...],
    ) -> Optional[_VerifyRowsLogitsLayout]:
        """The batch as B requests x next_n rows, or None when it is not."""
        if not (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return None
        plan = metadata.attn_metadata.kpool_write_plan
        if plan is None or plan.pool_seqlens_per_q is None:
            return None
        next_n = int(plan.num_draft_tokens)
        pool_seqlens, _, pool_block_tables, _, _ = decode_metadata
        n_real = pool_seqlens.shape[0]
        if (
            next_n <= 1
            or n_real % next_n != 0
            or pool_block_tables.shape[0] < n_real
            or not pool_block_tables.is_contiguous()
            or not pool_seqlens.is_contiguous()
        ):
            return None
        bs = n_real // next_n
        context_lens = pool_seqlens.view(bs, next_n)
        return _VerifyRowsLogitsLayout(
            next_n=next_n,
            context_lens=context_lens,
            # A request's rows share one page table: row b * next_n read next_n
            # rows wide is request b's table (blocks past its width are masked).
            block_table=pool_block_tables[:n_real].view(bs, -1),
            schedule_metadata=deep_gemm.get_paged_mqa_logits_metadata(
                context_lens.clamp(min=1), 64, self.sm_count
            ),
        )

    def _verify_rows_paged_logits(
        self,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        layout: _VerifyRowsLogitsLayout,
        max_context_len: int,
    ) -> torch.Tensor:
        """The paged MQA logits of B x next_n verify rows, bit-identical to the
        one-row-per-request DeepGEMM call on every row's valid positions."""
        from sglang.kernels.ops.attention.dsa import paged_mqa_logits_one_pass as op

        bs, next_n = layout.context_lens.shape
        q = q_fp8.view(bs, next_n, q_fp8.shape[1], q_fp8.shape[2])
        if next_n == self.verify_logits_rows:
            if bs == 1 and self.verify_logits_b1:
                return op.paged_mqa_logits_one_pass_b1(
                    q,
                    kv_cache_fp8,
                    weights,
                    layout.context_lens,
                    layout.block_table,
                    max_context_len,
                    prewait=True,
                )
            return op.paged_mqa_logits_one_pass(
                q,
                kv_cache_fp8,
                weights,
                layout.context_lens,
                layout.block_table,
                layout.schedule_metadata,
                max_context_len,
            )
        return deep_gemm.fp8_paged_mqa_logits(
            q,
            kv_cache_fp8,
            weights,
            layout.context_lens,
            layout.block_table,
            layout.schedule_metadata,
            max_context_len,
            clean_logits=False,
        )

    def _get_topk_paged_with_metadata(
        self,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        topk_meta: _TopkPagedMetadata,
    ) -> torch.Tensor:
        """_get_topk_paged's deep_gemm branch on prebuilt metadata."""
        pool = get_token_to_kv_pool()
        kv_cache_fp8 = self._get_index_k_read_buffer(pool, layer_id)
        seqlens_32 = topk_meta.seqlens_32
        assert len(q_fp8.shape) == 3
        num_q_padded = q_fp8.shape[0]
        n_real = seqlens_32.shape[0]
        if n_real < num_q_padded:
            q_fp8 = q_fp8[:n_real]
            weights = weights[:n_real]
        assert len(kv_cache_fp8.shape) == 2
        kv_cache_fp8 = kv_cache_fp8.view(kv_cache_fp8.shape[0], 64, 1, 132)
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            topk_v2_plan,
        ) = topk_meta.decode_metadata
        layout = topk_meta.verify_rows
        if (
            layout is not None
            and q_fp8.shape[0] == layout.context_lens.numel()
            and q_fp8.is_contiguous()
        ):
            logits = self._verify_rows_paged_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                layout,
                pool_block_tables.shape[1] * 64,
            )
        else:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_block_tables.shape[1] * 64,
                clean_logits=False,
            )
        return self._topk_from_kpool_logits(
            logits=logits,
            pool_lens=pool_seqlens,
            topk_v2_plan=topk_v2_plan,
            seq_lens=seqlens_32,
            page_table=topk_meta.page_table_1,
            topk_offsets=topk_meta.topk_offsets,
            out_rows=num_q_padded if num_q_padded != n_real else None,
        )

    def _get_topk_paged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        pool = get_token_to_kv_pool()
        page_size = pool.index_page_size
        # DeepGEMM paged-MQA requires 64-token pages.
        assert page_size == 64, "only support page size 64"

        block_tables = metadata.get_page_table_64()

        kv_cache_fp8 = self._get_index_k_read_buffer(pool, layer_id)

        blocksize = page_size
        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            seqlens_32 = metadata.get_seqlens_expanded()
        else:
            seqlens_32 = metadata.get_seqlens_int32()
        assert len(q_fp8.shape) == 3
        num_q_padded = q_fp8.shape[0]
        n_real = seqlens_32.shape[0]
        if n_real < num_q_padded:
            q_fp8 = q_fp8[:n_real]
            weights = weights[:n_real]
        # aiter_paged_mqa_logits adds the next_n dim itself; the other two want it already there
        assert len(kv_cache_fp8.shape) == 2
        block_kv = 64
        num_heads_kv = 1
        head_dim_with_sf = 132
        kv_cache_fp8 = kv_cache_fp8.view(
            kv_cache_fp8.shape[0], block_kv, num_heads_kv, head_dim_with_sf
        )
        assert len(weights.shape) == 3
        weights = weights.squeeze(2)
        use_aiter_paged_mqa = self.paged_mqa_logits_backend.is_aiter()
        use_tilelang_paged_mqa = (
            not use_aiter_paged_mqa
            and self._should_use_tilelang_paged_mqa_logits(q_fp8)
        )

        (
            pool_seqlens,
            pool_context_lens,
            pool_block_tables,
            pool_schedule_metadata,
            topk_v2_plan,
        ) = self._get_kpool_decode_metadata(
            metadata=metadata,
            block_tables=block_tables,
            seqlens_32=seqlens_32,
            blocksize=blocksize,
            build_schedule_metadata=not (use_aiter_paged_mqa or use_tilelang_paged_mqa),
        )
        pool_max_seq_len = pool_block_tables.shape[1] * blocksize
        split = None
        if use_aiter_paged_mqa:
            # kpool_fp8_index writes in AITER's tile order, so a row-major reader would misread the cache
            if not aiter_can_use_preshuffle_paged_mqa():
                raise RuntimeError(
                    "The ROCm k-pool indexer needs AITER's preshuffle paged-MQA "
                    "kernel. It requires Triton >= 3.5.0, or "
                    "AITER_ENABLE_AOT_GLUON_PA_MQA_LOGITS=1 with the AOT gluon "
                    "artifacts present in the image."
                )
            from sglang.kernels.ops.attention.dsa import aiter_paged_mqa_logits

            mqa_seqlens, mqa_block_tables, mqa_next_n = (
                self._kpool_verify_next_n_layout(
                    forward_batch, metadata, pool_seqlens, pool_block_tables, n_real
                )
            )
            split = _kpool_indexer_tp_split(forward_batch, n_real, mqa_next_n)
            if split is not None:
                topk_split = self._get_topk_paged_tp_split(
                    split,
                    index_topk=self.index_topk,
                    index_kpool=self.index_kpool,
                    q_fp8=q_fp8,
                    kv_cache_fp8=kv_cache_fp8,
                    weights=weights,
                    mqa_seqlens=mqa_seqlens,
                    mqa_block_tables=mqa_block_tables,
                    pool_max_seq_len=pool_max_seq_len,
                    pool_seqlens=pool_seqlens,
                    seqlens_32=seqlens_32,
                    metadata=metadata,
                    num_q_padded=num_q_padded,
                    kv_block_size=block_kv,
                )
                return topk_split
            logits = aiter_paged_mqa_logits(
                q_fp8,
                kv_cache_fp8,
                weights,
                mqa_seqlens,
                mqa_block_tables,
                pool_max_seq_len,
                preshuffle=True,
                kv_block_size=block_kv,
                next_n=mqa_next_n,
            )
        elif use_tilelang_paged_mqa:
            from sglang.kernels.ops.attention.dsa.tilelang_kernel import (
                tilelang_fp8_paged_mqa_logits,
            )

            logits = tilelang_fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_seqlens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_max_seq_len,
                clean_logits=False,
            )
        else:
            logits = deep_gemm.fp8_paged_mqa_logits(
                q_fp8.unsqueeze(1),
                kv_cache_fp8,
                weights,
                pool_context_lens,
                pool_block_tables,
                pool_schedule_metadata,
                pool_max_seq_len,
                clean_logits=False,
            )

        page_table_1, topk_offsets, _ = self._kpool_fused_topk_mapping(metadata)
        topk_result = self._topk_from_kpool_logits(
            logits=logits,
            pool_lens=pool_seqlens,
            topk_v2_plan=topk_v2_plan,
            seq_lens=seqlens_32,
            page_table=page_table_1,
            topk_offsets=topk_offsets,
            out_rows=num_q_padded if num_q_padded != n_real else None,
        )
        return topk_result

    @staticmethod
    def _get_topk_paged_tp_split(
        split: _KpoolTpSplit,
        *,
        index_topk: int,
        index_kpool: int,
        q_fp8: torch.Tensor,
        kv_cache_fp8: torch.Tensor,
        weights: torch.Tensor,
        mqa_seqlens: torch.Tensor,
        mqa_block_tables: torch.Tensor,
        pool_max_seq_len: int,
        pool_seqlens: torch.Tensor,
        seqlens_32: torch.Tensor,
        metadata: BaseIndexerMetadata,
        num_q_padded: int,
        kv_block_size: int,
    ) -> torch.Tensor:
        """Score this rank's requests only, then all-gather the ranks' top-k.

        A row's logits and top-k read only that row's query, keys, lengths and
        page-table row, so each rank's rows equal the unsplit pass's.
        """
        from sglang.kernels.ops.attention.dsa import aiter_paged_mqa_logits
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            build_kpool_topk_v2_plan,
            topk_from_pooled_history_logits,
        )

        next_n = split.next_n
        req_lo, req_hi = split.bounds[split.rank], split.bounds[split.rank + 1]
        rows = slice(req_lo * next_n, req_hi * next_n)
        rows_per = split.reqs_per_rank * next_n
        reqs = slice(req_lo, req_hi) if next_n > 1 else rows
        cols = index_topk + index_kpool - 1
        # AITER's custom all-gather takes a rank's block only at a multiple of
        # 16 bytes and otherwise falls back to RCCL, about twice as slow at TP4,
        # so pad each rank's int32 rows up to that.
        row_align = 16 // math.gcd(16, cols * 4)
        rows_gather = -(-rows_per // row_align) * row_align

        # Rows past this rank's requests land past the real rows of the
        # gather, which only the first n_real rows of are read.
        if req_hi == req_lo:
            local = q_fp8.new_empty((rows_gather, cols), dtype=torch.int32)
        else:
            logits = aiter_paged_mqa_logits(
                q_fp8[rows],
                kv_cache_fp8,
                weights[rows],
                mqa_seqlens[reqs],
                mqa_block_tables[reqs],
                pool_max_seq_len,
                preshuffle=True,
                kv_block_size=kv_block_size,
                next_n=next_n,
            )
            pool_lens = pool_seqlens[rows]
            page_table_1, topk_offsets, _ = IndexerKPool._kpool_fused_topk_mapping(
                metadata
            )
            local = topk_from_pooled_history_logits(
                logits=logits,
                group_lengths=pool_lens,
                kpool=index_kpool,
                topk=index_topk,
                topk_v2_plan=build_kpool_topk_v2_plan(pool_lens),
                seq_lens=seqlens_32[rows],
                page_table=_slice_rows(tensor=page_table_1, rows=rows),
                topk_offsets=_slice_rows(tensor=topk_offsets, rows=rows),
                out_rows=(
                    rows_gather if rows.stop - rows.start < rows_gather else None
                ),
                pad_rows_unset=True,
            )

        world = split.group.world_size
        gathered = local.new_empty((world * rows_gather, cols))
        # Aiter's custom all-gather takes float dtypes only; a gather copies bits.
        split.group.all_gather_into_tensor(
            gathered.view(torch.float32), local.contiguous().view(torch.float32)
        )
        if rows_gather != rows_per:
            # Drop each rank's alignment rows so the real rows come first, in order.
            gathered = gathered.view(world, rows_gather, cols)[:, :rows_per]
            gathered = gathered.flatten(0, 1)
        n_real = split.bounds[-1] * next_n
        if num_q_padded == n_real:
            return gathered[:n_real]
        out = gathered.new_full((num_q_padded, cols), -1)
        out[:n_real] = gathered[:n_real]
        return out

    def _kpool_topk_by_row_chunks(
        self,
        *,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        kv_fp8: Optional[Tuple[torch.Tensor, torch.Tensor]],
        logits_starts: Optional[torch.Tensor],
        logits_ends: torch.Tensor,
        pool_lens: torch.Tensor,
        seq_lens: Optional[torch.Tensor],
        page_table: Optional[torch.Tensor],
        page_table_row_index: Optional[torch.Tensor],
        topk_offsets: Optional[torch.Tensor],
        topk_row_starts: Optional[torch.Tensor],
        row_chunks: Tuple[slice, ...],
        out_rows: Optional[int],
    ) -> torch.Tensor:
        # Each row's top-k reads only its own logits row, pooled length and
        # page-table row, so row chunks select the same pages as one pass.
        single_chunk = len(row_chunks) == 1
        topk_result = None
        for rows in row_chunks:
            if kv_fp8 is None:
                # No pooled keys yet: every row scores an empty key set.
                # Width 4 keeps stride(0) % 4 == 0 for top-k v2's 16B loads.
                logits = torch.empty(
                    (rows.stop - rows.start, 4),
                    dtype=torch.float32,
                    device=q_fp8.device,
                )
            else:
                assert logits_starts is not None
                k_fp8, k_scale = kv_fp8
                logits = self._fp8_mqa_logits(
                    q_fp8=q_fp8[rows].contiguous(),
                    k_fp8=k_fp8,
                    k_scale=k_scale,
                    weights=weights[rows].contiguous(),
                    starts=logits_starts[rows],
                    ends=logits_ends[rows],
                    clean_logits=True,
                )
            topk_chunk = self._topk_from_kpool_logits(
                logits=logits,
                pool_lens=pool_lens[rows],
                seq_lens=_slice_rows(tensor=seq_lens, rows=rows),
                # Addressed by request-pool ID through page_table_row_index,
                # so never sliced; without a row index it is per-query.
                page_table=(
                    page_table
                    if page_table_row_index is not None
                    else _slice_rows(tensor=page_table, rows=rows)
                ),
                topk_offsets=_slice_rows(tensor=topk_offsets, rows=rows),
                row_starts=_slice_rows(tensor=topk_row_starts, rows=rows),
                out_rows=out_rows if single_chunk else None,
                page_table_row_index=_slice_rows(
                    tensor=page_table_row_index, rows=rows
                ),
            )
            if single_chunk:
                return topk_chunk
            # Free this chunk's logits before the next one allocates.
            del logits
            if topk_result is None:
                # Rows past the last chunk are padding, matching out_rows.
                num_out_rows = row_chunks[-1].stop if out_rows is None else out_rows
                topk_result = torch.full(
                    (num_out_rows, topk_chunk.shape[1]),
                    -1,
                    dtype=topk_chunk.dtype,
                    device=topk_chunk.device,
                )
            topk_result[rows] = topk_chunk
        assert topk_result is not None
        return topk_result

    def _get_topk_ragged_kpool_plan(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            gather_index_k_scale_prefix_into,
        )

        plan = metadata.attn_metadata.kpool_extend_plan
        assert plan is not None, "kpool extend plan is required"
        assert len(weights.shape) == 3
        weights = weights.squeeze(-1)

        device = q_fp8.device
        total_q = q_fp8.shape[0]
        seq_lens_expanded = plan.seq_lens_expanded
        pool_lens = plan.pooled_seq_lens_expanded
        ks_per_q = plan.ragged_q_ks
        ke_per_q = plan.ragged_q_ke
        total_k_rows = plan.ragged_total_k_rows

        n_real = seq_lens_expanded.shape[0]
        assert n_real <= total_q, (
            f"plan has more real rows ({n_real}) than q_fp8 ({total_q})"
        )

        kv_fp8 = None
        if total_k_rows > 0:
            k_u8 = plan.ragged_k_u8
            k_scale = plan.ragged_k_scale
            assert k_u8 is not None and k_scale is not None
            pool = get_token_to_kv_pool()
            gather_index_k_scale_prefix_into(
                pool=pool,
                buf=self._get_index_k_read_buffer(pool, layer_id),
                page_indices=plan.ragged_concat_page_table,
                seq_len=total_k_rows,
                k_out=k_u8,
                scale_out=k_scale,
            )
            k_fp8 = k_u8.view(torch.float8_e4m3fn)
            kv_fp8 = (k_fp8.contiguous(), k_scale.contiguous())

        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        page_table_all = None
        page_table_row_index_all = None
        topk_offsets_all = None
        if _should_fuse_kpool_topk(metadata):
            if topk_method == TopkTransformMethod.PAGED:
                page_table_all = plan.ragged_paged_page_table
                page_table_row_index_all = plan.ragged_paged_page_table_row_index
            elif topk_method == TopkTransformMethod.RAGGED:
                topk_offsets_all = attn_metadata.topk_indices_offset
        # The plan's table is req_to_token, indexed by request-pool ID.
        assert page_table_all is None or page_table_row_index_all is not None

        return self._kpool_topk_by_row_chunks(
            q_fp8=q_fp8,
            weights=weights,
            kv_fp8=kv_fp8,
            logits_starts=ks_per_q,
            logits_ends=ke_per_q,
            pool_lens=pool_lens,
            seq_lens=seq_lens_expanded,
            page_table=page_table_all,
            page_table_row_index=page_table_row_index_all,
            topk_offsets=topk_offsets_all,
            topk_row_starts=ks_per_q,
            row_chunks=_mqa_logits_row_chunks(
                num_rows=n_real, num_cols=total_k_rows, device=device
            ),
            out_rows=total_q,
        )

    def _get_topk_ragged_kpool(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        extend_pooled_cache: Optional[
            List[Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            build_pooled_page_table_64,
            gather_index_k_scale_prefix_into,
        )

        assert (
            forward_batch.seq_lens_cpu is not None
            and forward_batch.extend_seq_lens_cpu is not None
        )

        kpool = self.index_kpool
        page_size = metadata.attn_metadata.page_size
        index_page_size = get_token_to_kv_pool().index_page_size
        token_nums = q_fp8.shape[0]
        tail_pool = kpool - 1
        topk_result = torch.empty(
            (token_nums, self.index_topk + tail_pool),
            device=q_fp8.device,
            dtype=torch.int32,
        )
        block_tables = metadata.get_page_table_64()
        seq_lens_expanded = metadata.get_seqlens_expanded()
        topk_method = metadata.topk_transform_method
        attn_metadata = metadata.attn_metadata
        topk_offsets = attn_metadata.topk_indices_offset

        q_offset = 0
        cache_write_stream = None
        pending_cache_req_pool_indices = set()
        pending_cache_tensors = []
        for i in range(forward_batch.batch_size):
            q_len = int(forward_batch.extend_seq_lens_cpu[i])
            if q_len == 0:
                continue

            seq_len = int(forward_batch.seq_lens_cpu[i].item())
            pool_seq_len = seq_len // kpool
            req_pool_idx = int(forward_batch.req_pool_indices[i].item())
            if (
                cache_write_stream is not None
                and req_pool_idx in pending_cache_req_pool_indices
            ):
                torch.cuda.current_stream().wait_stream(cache_write_stream)
                cache_write_stream = None
                pending_cache_req_pool_indices.clear()
                pending_cache_tensors.clear()

            q_slice = slice(q_offset, q_offset + q_len)
            local_seqlens = seq_lens_expanded[q_slice]
            local_pool_lens = torch.div(local_seqlens, kpool, rounding_mode="floor").to(
                torch.int32
            )

            if pool_seq_len > 0:
                cached_current = (
                    extend_pooled_cache[i] if extend_pooled_cache is not None else None
                )
                deferred_cache_write = None
                if cached_current is not None:
                    curr_pool_start, curr_k_fp8, curr_k_scale = cached_current[:3]
                    curr_pool_len = curr_k_fp8.shape[0]
                    if len(cached_current) == 4:
                        deferred_cache_write = (
                            cached_current[3],
                            curr_k_fp8,
                            curr_k_scale,
                        )
                else:
                    curr_pool_start, curr_pool_len = pool_seq_len, 0
                if (
                    pool_seq_len > 0
                    and deferred_cache_write is not None
                    and self.alt_stream is not None
                    and not get_is_capture_mode()
                ):
                    write_locs, write_k_fp8, write_k_scale = deferred_cache_write
                    current_stream = torch.cuda.current_stream()
                    self.alt_stream.wait_stream(current_stream)
                    pending_cache_tensors.append(
                        (write_locs, write_k_fp8, write_k_scale)
                    )
                    with torch.cuda.stream(self.alt_stream):
                        self._write_returned_compressed_pooled_index_cache(
                            layer_id,
                            write_locs,
                            write_k_fp8,
                            write_k_scale,
                        )
                    cache_write_stream = self.alt_stream
                    pending_cache_req_pool_indices.add(req_pool_idx)
                    deferred_cache_write = None

                if (
                    cached_current is not None
                    and curr_pool_start == 0
                    and curr_pool_len == pool_seq_len
                ):
                    k_fp8 = curr_k_fp8
                    k_scale = curr_k_scale
                elif (
                    cached_current is not None
                    and curr_pool_start >= 0
                    and curr_pool_start + curr_pool_len == pool_seq_len
                ):
                    if curr_pool_start > 0:
                        num_token_pages = (seq_len + page_size - 1) // page_size
                        token_page_table = block_tables[
                            i, :num_token_pages
                        ].contiguous()
                        pool_pages = (
                            curr_pool_start + index_page_size - 1
                        ) // index_page_size
                        pooled_page_table = build_pooled_page_table_64(
                            token_page_table, kpool
                        )[:pool_pages].contiguous()
                        k_u8 = torch.empty(
                            (pool_seq_len, self.head_dim),
                            dtype=torch.uint8,
                            device=q_fp8.device,
                        )
                        k_scale = torch.empty(
                            (pool_seq_len,), dtype=torch.float32, device=q_fp8.device
                        )
                        pool = get_token_to_kv_pool()
                        gather_index_k_scale_prefix_into(
                            pool=pool,
                            buf=self._get_index_k_read_buffer(pool, layer_id),
                            page_indices=pooled_page_table,
                            seq_len=curr_pool_start,
                            k_out=k_u8,
                            scale_out=k_scale,
                        )
                        k_u8[curr_pool_start:pool_seq_len].copy_(
                            curr_k_fp8.view(torch.uint8)
                        )
                        k_scale[curr_pool_start:pool_seq_len].copy_(curr_k_scale)
                        k_fp8 = k_u8.view(torch.float8_e4m3fn)
                    else:
                        k_fp8 = curr_k_fp8
                        k_scale = curr_k_scale
                else:
                    num_token_pages = (seq_len + page_size - 1) // page_size
                    token_page_table = block_tables[i, :num_token_pages].contiguous()
                    pool_pages = (pool_seq_len + index_page_size - 1) // index_page_size
                    pooled_page_table = build_pooled_page_table_64(
                        token_page_table, kpool
                    )[:pool_pages].contiguous()
                    seq_len_t = torch.tensor(
                        [pool_seq_len], dtype=torch.int32, device=q_fp8.device
                    )
                    k_fp8, k_scale = get_token_to_kv_pool().get_index_k_scale_buffer(
                        layer_id,
                        seq_len_t,
                        pooled_page_table.unsqueeze(0),
                        pool_seq_len,
                        pool_seq_len,
                    )
                    k_fp8 = k_fp8.view(torch.float8_e4m3fn)
                    k_scale = k_scale.view(torch.float32).squeeze(-1)
                row_starts = torch.zeros(
                    (q_len,), dtype=torch.int32, device=q_fp8.device
                )
                local_kv_fp8 = (k_fp8.contiguous(), k_scale.contiguous())
            else:
                row_starts = None
                local_kv_fp8 = None

            page_table_local = None
            topk_offsets_local = None
            if (
                _should_fuse_kpool_topk(metadata)
                and topk_method == TopkTransformMethod.PAGED
            ):
                page_table_local = (
                    get_req_to_token_pool()
                    .req_to_token[req_pool_idx, :seq_len]
                    .to(torch.int32)
                )
                page_table_local = page_table_local.unsqueeze(0).expand(q_len, -1)
            elif (
                _should_fuse_kpool_topk(metadata)
                and topk_method == TopkTransformMethod.RAGGED
                and topk_offsets is not None
            ):
                topk_offsets_local = topk_offsets[q_slice]

            # One request's logits still scale with its own context.
            local_topk = self._kpool_topk_by_row_chunks(
                q_fp8=q_fp8[q_slice],
                weights=weights[q_slice],
                kv_fp8=local_kv_fp8,
                logits_starts=row_starts,
                logits_ends=local_pool_lens,
                pool_lens=local_pool_lens,
                seq_lens=local_seqlens,
                page_table=page_table_local,
                page_table_row_index=None,
                topk_offsets=topk_offsets_local,
                topk_row_starts=None,
                row_chunks=_mqa_logits_row_chunks(
                    num_rows=q_len, num_cols=pool_seq_len, device=q_fp8.device
                ),
                out_rows=None,
            )

            topk_result[q_slice] = local_topk
            if pool_seq_len > 0 and deferred_cache_write is not None:
                write_locs, curr_k_fp8, curr_k_scale = deferred_cache_write
                self._write_returned_compressed_pooled_index_cache(
                    layer_id,
                    write_locs,
                    curr_k_fp8,
                    curr_k_scale,
                )
            q_offset += q_len

        if cache_write_stream is not None:
            torch.cuda.current_stream().wait_stream(cache_write_stream)
            pending_cache_tensors.clear()

        return topk_result

    def _get_topk_ragged(
        self,
        forward_batch: ForwardBatch,
        layer_id: int,
        q_fp8: torch.Tensor,
        weights: torch.Tensor,
        metadata: BaseIndexerMetadata,
        kpool_extend_cache: Optional[
            List[Optional[Tuple[int, torch.Tensor, torch.Tensor, torch.Tensor]]]
        ] = None,
    ) -> torch.Tensor:
        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        assert forward_batch.forward_mode.is_extend_without_speculative()

        page_size = get_token_to_kv_pool().index_page_size
        assert page_size == 64, "only support page size 64"
        assert len(weights.shape) == 3
        weights = weights.squeeze(-1)
        return self._get_topk_ragged_kpool(
            forward_batch,
            layer_id,
            q_fp8,
            weights,
            metadata,
            extend_pooled_cache=kpool_extend_cache,
        )

    def _forward_cuda_skip_logits(
        self,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: BaseIndexerMetadata,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        assert forward_batch.forward_mode.is_extend_without_speculative()

        key = self._get_k_bf16(x, positions)
        self._compress_write(
            x=x,
            key=key,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
        )

        if not return_indices:
            return None

        return self._full_topk_for_short_sequence(metadata)

    def forward_k_only(
        self,
        *,
        x: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
    ) -> None:
        """Write the pooled indexer K cache and tails for the batch's tokens."""
        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return
        self._forward_cuda_skip_logits(
            x,
            positions,
            forward_batch,
            layer_id,
            metadata=metadata,
            return_indices=False,
        )

    def _forward_cuda_target_verify(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        act_quant,
        metadata: BaseIndexerMetadata,
        enable_dual_stream: bool,
        return_indices: bool = True,
        raw_q_a: Optional[_RawQA] = None,
    ) -> Optional[torch.Tensor]:
        assert is_cuda() or is_hip(), "DSA kpool target_verify needs CUDA or ROCm"
        plan = metadata.attn_metadata.kpool_write_plan
        assert plan is not None, "DSA kpool target_verify requires kpool_write_plan"
        num_draft_tokens = plan.num_draft_tokens

        fused_x_proj = self._use_fused_x_proj()
        if (
            self.head_gate_stream is not None
            and enable_dual_stream
            and return_indices
            and not fused_x_proj
            and self._can_fuse_qpath(q_lora)
            and self._uses_deep_gemm_paged_logits(x.device)
        ):
            return self._forward_cuda_target_verify_scheduled(
                x=x,
                q_lora=q_lora,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                plan=plan,
                raw_q_a=raw_q_a,
            )
        if raw_q_a is not None:
            torch.cuda.current_stream().wait_event(raw_q_a.normed)
        # On one stream, the k-pool write launch also applies the key LayerNorm and
        # rotates and quantizes the query.
        fuse_write_quant = (
            fused_x_proj
            and return_indices
            and not enable_dual_stream
            and self.head_dim == self.block_size
        )
        fuse_qpath = (
            not fused_x_proj and return_indices and self._can_fuse_qpath(q_lora)
        )
        head_gate_side = (
            not fused_x_proj
            and enable_dual_stream
            and return_indices
            and self.head_gate_on_side_stream
        )
        if fused_x_proj:
            query, key, gate_score_maybe, head_weights = self._get_q_k_fused_x_proj(
                q_lora, x, norm_and_rotate=not fuse_write_quant
            )
        else:
            query, key, gate_score_maybe, head_weights = self._get_q_k_bf16(
                q_lora,
                x,
                positions,
                enable_dual_stream=enable_dual_stream,
                forward_batch=forward_batch,
                precompute_compress_gate=(
                    enable_dual_stream and self.compress_gate_stream is not None
                ),
                precompute_head_gate=enable_dual_stream and return_indices,
                defer_rotate=fuse_qpath,
                head_gate_side=head_gate_side,
            )

        def _quant_and_gate():
            return self._quant_and_gate_query(
                query=query,
                x=x,
                head_weights=head_weights,
                act_quant=act_quant,
                fuse_qpath=fuse_qpath,
                head_gate_side=head_gate_side,
                head_weights_are_unscaled=fused_x_proj,
            )

        pool = get_token_to_kv_pool()
        tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)

        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_write_tail_and_maybe_compress,
        )

        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)

        fused_quant_args = {}
        if fuse_write_quant:
            fused_quant_args = dict(
                key_norm=(
                    self.k_norm.weight,
                    self.k_norm.bias,
                    self.k_norm.variance_epsilon,
                ),
                query=query,
                head_weights=head_weights,
                head_scale=self.n_heads**-0.5,
                softmax_scale=self.softmax_scale,
            )

        def _compress_write():
            # Only rows covered by the write plan belong to verify sequences;
            # trailing MoE padding must not update per-request KPool state.
            num_write_tokens = plan.req.shape[0] * num_draft_tokens
            return kpool_write_tail_and_maybe_compress(
                pool=pool,
                buf=buf,
                key=key[:num_write_tokens],
                score=self._compute_gate_score_if_missing(x, gate_score_maybe)[
                    :num_write_tokens
                ],
                tail_k=tail_k_buf,
                tail_score=tail_score_buf,
                ape=self.index_kpool_compress_ape,
                req_pool_indices=plan.req,
                write_start=plan.write_start,
                tail_logical_start=plan.tail_logical_start,
                write_loc=plan.write_loc,
                out_cache_loc=forward_batch.out_cache_loc[:num_write_tokens],
                num_draft_tokens=num_draft_tokens,
                round_scale=self.scale_fmt is not None,
                effective_n_per_batch=plan.effective_n_per_batch,
                **fused_quant_args,
            )

        if fuse_write_quant:
            q_fp8, q_scale, weights = _compress_write()
        elif enable_dual_stream:
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if gate_score_maybe is not None and not fused_x_proj:
                assert self.compress_gate_stream is not None
                self.alt_stream.wait_stream(self.compress_gate_stream)
            if return_indices:
                q_fp8, weights = _quant_and_gate()
            with torch.cuda.stream(self.alt_stream):
                _compress_write()
            current_stream.wait_stream(self.alt_stream)
        else:
            _compress_write()
            if return_indices:
                q_fp8, weights = _quant_and_gate()

        if not return_indices:
            return None
        return self._get_topk_paged(forward_batch, layer_id, q_fp8, weights, metadata)

    def prelaunch_x_projections(self, x: torch.Tensor) -> None:
        """Fork the x-only indexer ops (head gate, compress gate, wk -> k_norm)
        from the layer input before fused_a. The next scheduled verify /
        draft-extend indexer call on the same x consumes them;
        join_prelaunched_x_projections() joins them otherwise."""
        from sglang.kernels.ops.attention.dsa.head_gate import (
            INDEXER_HEAD_GATE_PROJ_MAX_M,
        )

        if self.key_stream is None:
            return
        if x.dim() != 2 or x.shape[0] > INDEXER_HEAD_GATE_PROJ_MAX_M:
            return
        cur = torch.cuda.current_stream()
        self.head_gate_stream.wait_stream(cur)
        self.compress_gate_stream.wait_stream(cur)
        self.key_stream.wait_stream(cur)
        head_weights = head_gate_done = None
        if not self.fused_q_proj:
            with torch.cuda.stream(self.head_gate_stream):
                head_weights = self._project_and_scale_head_gates(x)
                head_gate_done = torch.cuda.Event()
                head_gate_done.record(self.head_gate_stream)
        if self._use_fused_k_gate_gemm(x):
            with torch.cuda.stream(self.key_stream):
                key, gate_score = self._project_key_and_gate(x)
        else:
            with torch.cuda.stream(self.compress_gate_stream):
                gate_score = F.linear(x, self.index_kpool_compress_gate)
            with torch.cuda.stream(self.key_stream):
                key, _ = self.wk(x)
                key = self.k_norm(key)
        self._prelaunched = _PrelaunchedXProjections(
            x=x,
            head_weights=head_weights,
            head_gate_done=head_gate_done,
            gate_score=gate_score,
            key=key,
        )

    def join_prelaunched_x_projections(self) -> None:
        self._raw_q_a = None
        if self._prelaunched is None:
            return
        self._join_prelaunch_streams(torch.cuda.current_stream())
        self._prelaunched = None

    def _join_prelaunch_streams(self, stream: torch.cuda.Stream) -> None:
        stream.wait_stream(self.head_gate_stream)
        stream.wait_stream(self.compress_gate_stream)
        stream.wait_stream(self.key_stream)

    def _forward_cuda_target_verify_scheduled(
        self,
        *,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        metadata: BaseIndexerMetadata,
        plan,
        raw_q_a: Optional[_RawQA] = None,
    ) -> torch.Tensor:
        """The dual-stream, fused-q-path, no-RoPE verify / draft-extend indexer of
        _forward_cuda_target_verify with only its data edges:

          main:  wq_b -> [head gate] -> fused q path -> [k-pool write, meta] -> logits -> top-k
          head:  head gate
          meta:  paged-MQA / top-k metadata
          gate:  compress-gate GEMM
          key:   wk -> k_norm -> [compress gate] -> k-pool tail write + compress

        The key chain runs on alt_stream, or on key_stream when prelaunched.
        Same kernels on the same inputs as the default path: bit-exact. With
        SGLANG_OPT_DSA_INDEXER_FUSED_Q_PROJ, wq_b + head gate + fused q path are
        one launch (from the raw q_a with ``raw_q_a``)."""
        from sglang.srt.layers.attention.dsa.kpool_fp8_index import (
            kpool_write_tail_and_maybe_compress,
        )

        cur = torch.cuda.current_stream()
        head_s, gate_s, alt_s = (
            self.head_gate_stream,
            self.compress_gate_stream,
            self.alt_stream,
        )
        prelaunched, self._prelaunched = self._prelaunched, None
        if prelaunched is not None and prelaunched.x is not x:
            self._join_prelaunch_streams(cur)
            prelaunched = None
        if prelaunched is None:
            head_s.wait_stream(cur)
            gate_s.wait_stream(cur)
            alt_s.wait_stream(cur)
            key_s = alt_s
        else:
            key_s = self.key_stream
        self.topk_meta_stream.wait_stream(cur)

        # wq_b heads the q chain: captured first, it keeps the main lane in the graph.
        fused_q_proj = (
            prelaunched is None or prelaunched.head_weights is None
        ) and self._fused_q_proj_usable(x, q_lora)
        if (
            fused_q_proj
            and raw_q_a is not None
            and self._fused_q_proj_usable(x, raw_q_a.q_a)
        ):
            # q_lora (normed on alt_stream) is not read.
            q_fp8, weights = self._fused_q_proj(x, raw_q_a.q_a, raw_q_a)
        else:
            if raw_q_a is not None:
                cur.wait_event(raw_q_a.normed)
            if fused_q_proj:
                q_fp8, weights = self._fused_q_proj(x, q_lora)
            else:
                with deep_gemm_wrapper.configure_deep_gemm_num_sms(
                    self.half_device_sm_count
                ):
                    query, _ = self.wq_b(q_lora)
                    query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)

        if prelaunched is not None:
            # alt_stream, free of the key chain, carries the absorb chain the
            # caller captures after the indexer: hold it behind wq_b so q_b does
            # not share wq_b's SMs.
            wq_b_done = torch.cuda.Event()
            wq_b_done.record(cur)
            alt_s.wait_event(wq_b_done)
            head_weights = prelaunched.head_weights
            head_gate_done = prelaunched.head_gate_done
            gate_score = prelaunched.gate_score
        if not fused_q_proj and (prelaunched is None or head_weights is None):
            # Not prelaunched, or prelaunched for a fused q projection this q_lora
            # cannot take (head_s is already forked after x).
            with torch.cuda.stream(head_s):
                head_weights = self._project_and_scale_head_gates(x)
                head_gate_done = torch.cuda.Event()
                head_gate_done.record(head_s)
        if prelaunched is None:
            with torch.cuda.stream(gate_s):
                gate_score = F.linear(x, self.index_kpool_compress_gate)

        pool = get_token_to_kv_pool()
        tail_k_buf, tail_score_buf = pool.get_compress_tail_buffers(layer_id)
        buf = pool.get_index_k_with_scale_buffer(layer_id=layer_id)
        num_draft_tokens = plan.num_draft_tokens
        with torch.cuda.stream(key_s):
            if prelaunched is not None:
                key = prelaunched.key
            else:
                key, _ = self.wk(x)
                key = self.k_norm(key)
            key_s.wait_stream(gate_s)
            # Only rows covered by the write plan belong to verify sequences.
            num_write_tokens = plan.req.shape[0] * num_draft_tokens
            kpool_write_tail_and_maybe_compress(
                pool=pool,
                buf=buf,
                key=key[:num_write_tokens],
                score=gate_score[:num_write_tokens],
                tail_k=tail_k_buf,
                tail_score=tail_score_buf,
                ape=self.index_kpool_compress_ape,
                req_pool_indices=plan.req,
                write_start=plan.write_start,
                tail_logical_start=plan.tail_logical_start,
                write_loc=plan.write_loc,
                out_cache_loc=forward_batch.out_cache_loc[:num_write_tokens],
                num_draft_tokens=num_draft_tokens,
                round_scale=self.scale_fmt is not None,
                effective_n_per_batch=plan.effective_n_per_batch,
            )

        # Captured last, so it does not take the main lane from the q chain.
        with torch.cuda.stream(self.topk_meta_stream):
            topk_meta = self._build_topk_paged_metadata(forward_batch, metadata)

        if not fused_q_proj:
            cur.wait_event(head_gate_done)
            q_fp8, weights = self._fused_qpath(query, head_weights)
        cur.wait_stream(key_s)
        cur.wait_stream(head_s)
        cur.wait_stream(gate_s)
        cur.wait_stream(self.topk_meta_stream)
        return self._get_topk_paged_with_metadata(layer_id, q_fp8, weights, topk_meta)

    def _can_fuse_qpath(self, q_lora: torch.Tensor) -> bool:
        return (
            self.fused_qpath
            and self.head_dim == 128
            and self.block_size == 128
            and (self.skip_rope or self.rope_head_dim == 0)
            and q_lora.dim() == 2
            and q_lora.shape[0] * self.n_heads <= _FUSED_QPATH_MAX_ROWS
        )

    def _fused_qpath(
        self, query: torch.Tensor, head_weights: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """act_quant(rotate_activation(query)) and the scaled head gates of the
        unrotated query in one launch; head_weights are already scaled."""
        from sglang.kernels.ops.attention.dsa.head_gate import (
            indexer_q_quant_head_gate,
        )

        return indexer_q_quant_head_gate(
            query.contiguous(),
            head_weights,
            self.softmax_scale,
            self.scale_fmt,
            bf16_head_gate=False,
            rotate=True,
            gate_scale=1.0,
        )

    def _quant_and_gate_query(
        self,
        *,
        query: torch.Tensor,
        x: torch.Tensor,
        head_weights: Optional[torch.Tensor],
        act_quant,
        fuse_qpath: bool,
        head_gate_side: bool,
        head_weights_are_unscaled: bool,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        if head_gate_side:
            torch.cuda.current_stream().wait_event(self._head_gate_done)
        if fuse_qpath:
            if head_weights is None:
                head_weights = self._project_and_scale_head_gates(x)
            return self._fused_qpath(query, head_weights)
        q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
        weights = self._resolve_head_gate_weights(
            x,
            q_scale,
            head_weights,
            head_weights_are_unscaled=head_weights_are_unscaled,
        )
        return q_fp8, weights

    def forward_cuda(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
        use_cuda_graph: bool = True,
    ) -> Optional[torch.Tensor]:
        if (
            use_cuda_graph
            and is_in_breakable_cuda_graph()
            and forward_batch.forward_mode.is_extend_without_speculative()
        ):
            from sglang.srt.layers.attention.dsa.kpool_prefill_cuda_graph import (
                bcg_kpool_indexer_prefill_with_output,
            )

            # K-pool prefill plans contain request-specific tensors and launch
            # counts. Like the ordinary DSA indexer, execute them eagerly and
            # bridge the result into a stable buffer for captured attention.
            output = torch.empty(
                (
                    x.shape[0] if return_indices else 0,
                    self.index_topk + self.index_kpool - 1,
                ),
                dtype=torch.int32,
                device=x.device,
            )
            bcg_kpool_indexer_prefill_with_output(
                self, x, q_lora, positions, output, layer_id
            )
            return output if return_indices else None
        return self._forward_cuda_impl(
            x,
            q_lora,
            positions,
            forward_batch,
            layer_id,
            return_indices,
        )

    @property
    def topk_output_width(self):
        return self.index_topk + self.index_kpool - 1

    def _forward_cuda_impl(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        if is_hip() and not is_gfx1250_supported():
            from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant
        elif not is_npu():
            from sglang.kernels.ops.quantization.act_quant_triton import act_quant

        if TYPE_CHECKING:
            assert isinstance(get_token_to_kv_pool(), DSATokenToKVPool)

        raw_q_a, self._raw_q_a = self._raw_q_a, None
        if raw_q_a is not None and not (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            torch.cuda.current_stream().wait_event(raw_q_a.normed)
            raw_q_a = None

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)

        enable_dual_stream = (
            self.alt_stream is not None
            and get_is_capture_mode()
            and q_lora.shape[0] > 0
            and q_lora.shape[0] <= DUAL_STREAM_TOKEN_THRESHOLD
            # The BCG eager break must finish its indexer work before starting
            # the next capture segment; keep its projections on one stream.
            and not (
                is_in_breakable_cuda_graph()
                and forward_batch.forward_mode.is_extend_without_speculative()
            )
        )

        # Skip DSA if the attention backend chooses to skip this batch.
        if metadata is None:
            return None

        # Spec-v2 decode/verify batches may carry no CPU seq_lens mirror (the
        # backend opts out of the D2H); test emptiness on the device shape.
        mode = forward_batch.forward_mode
        if mode.is_idle() or forward_batch.seq_lens.shape[0] == 0:
            return torch.full(
                (x.shape[0], self.index_topk + self.index_kpool - 1),
                -1,
                dtype=torch.int,
                device=x.device,
            )

        if (
            forward_batch.forward_mode.is_target_verify()
            or forward_batch.forward_mode.is_draft_extend_v2()
        ):
            return self._forward_cuda_target_verify(
                x=x,
                q_lora=q_lora,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                act_quant=act_quant,
                metadata=metadata,
                enable_dual_stream=enable_dual_stream,
                return_indices=return_indices,
                raw_q_a=raw_q_a,
            )

        skip_logits_computation = False
        if forward_batch.forward_mode.is_extend_without_speculative():
            if forward_batch.seq_lens_cpu is not None:
                batch_max_kv_len = forward_batch.seq_lens_cpu.max().item()
                skip_logits_computation = batch_max_kv_len <= self.index_topk

        if skip_logits_computation:
            return self._forward_cuda_skip_logits(
                x,
                positions,
                forward_batch,
                layer_id,
                metadata,
                return_indices,
            )

        precompute_compress_gate = (
            self.index_kpool > 1
            and self.index_kpool_compress
            and enable_dual_stream
            and forward_batch.forward_mode.is_decode_or_idle()
            and self.compress_gate_stream is not None
        )
        query, key, gate_score, head_weights = self._get_q_k_bf16(
            q_lora,
            x,
            positions,
            enable_dual_stream,
            forward_batch=forward_batch,
            precompute_compress_gate=precompute_compress_gate,
            precompute_head_gate=enable_dual_stream and return_indices,
        )

        has_kpool_extend_plan = metadata.attn_metadata.kpool_extend_plan is not None
        is_prefill = forward_batch.forward_mode.is_extend_without_speculative()
        defer_kpool_cache_write = (
            is_prefill and return_indices and not has_kpool_extend_plan
        )

        def compress_write():
            return self._compress_write(
                x=x,
                key=key,
                positions=positions,
                forward_batch=forward_batch,
                layer_id=layer_id,
                metadata=metadata,
                gate_score=gate_score,
                return_compressed=is_prefill and return_indices,
                write_cache=not defer_kpool_cache_write,
            )

        overlap_decode = (
            enable_dual_stream and forward_batch.forward_mode.is_decode_or_idle()
        )
        if overlap_decode or self._can_overlap_prefill(forward_batch, return_indices):
            current_stream = torch.cuda.current_stream()
            self.alt_stream.wait_stream(current_stream)
            if gate_score is not None:
                self.alt_stream.wait_stream(self.compress_gate_stream)
            with torch.cuda.stream(self.alt_stream):
                kpool_extend_cache = compress_write()
            if return_indices:
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)
            current_stream.wait_stream(self.alt_stream)
        else:
            if return_indices:
                q_fp8, q_scale = act_quant(query, self.block_size, self.scale_fmt)
            kpool_extend_cache = compress_write()
            if return_indices:
                weights = self._resolve_head_gate_weights(x, q_scale, head_weights)

        if not return_indices:
            return None

        if is_cuda() or is_hip():
            if (
                forward_batch.forward_mode.is_decode_or_idle()
                or forward_batch.forward_mode.is_target_verify()
                or forward_batch.forward_mode.is_draft_extend_v2()
            ):
                topk_result = self._get_topk_paged(
                    forward_batch, layer_id, q_fp8, weights, metadata
                )
            else:
                if has_kpool_extend_plan:
                    topk_result = self._get_topk_ragged_kpool_plan(
                        forward_batch,
                        layer_id,
                        q_fp8,
                        weights,
                        metadata,
                    )
                else:
                    topk_result = self._get_topk_ragged(
                        forward_batch,
                        layer_id,
                        q_fp8,
                        weights,
                        metadata,
                        kpool_extend_cache=kpool_extend_cache,
                    )
        else:
            raise NotImplementedError(
                "kpool indexer is only supported on CUDA and ROCm"
            )
        return topk_result

    def forward_npu(
        self,
        x: torch.Tensor,
        q_lora: torch.Tensor,
        positions: torch.Tensor,
        forward_batch: ForwardBatch,
        layer_id: int,
        layer_scatter_modes=None,
        dynamic_scale: torch.Tensor = None,
        return_indices: bool = True,
    ) -> Optional[torch.Tensor]:
        """BF16/INT8/FP8 compression and request-level pooled-key selection on A3/A5."""

        metadata = get_attn_backend().get_indexer_metadata(layer_id, forward_batch)
        if metadata is None:
            return None

        assert forward_batch.seq_lens_cpu is not None
        mode = forward_batch.forward_mode
        if mode.is_idle() or len(forward_batch.seq_lens_cpu) == 0 or x.shape[0] == 0:
            return torch.full(
                (x.shape[0], self.index_topk + self.index_kpool - 1),
                -1,
                dtype=torch.int,
                device=x.device,
            )

        key, _ = self.wk(x)
        key = self.k_norm(key)
        gate_score = F.linear(x, self.index_kpool_compress_gate)
        query, _ = self.wq_b(q_lora)  # [T,H*D]
        query = rearrange(query, "l (h d) -> l h d", d=self.head_dim)  # [T,H,D]
        if self.rope_head_dim > 0 and not self.skip_rope:  # with RoPE
            q_rope = query[..., : self.rope_head_dim]
            k_rope = key[..., : self.rope_head_dim]
            q_rope, k_rope = self.rotary_emb(positions, q_rope, k_rope)
            query[..., : self.rope_head_dim] = q_rope
            key[..., : self.rope_head_dim] = k_rope

        from sglang.srt.hardware_backend.npu.attention.ascend_dsa_backend import (
            _compress_write_npu,
            _get_topk_npu,
        )

        # --- Write Phase ---
        _compress_write_npu(
            key=key,
            gate_score=gate_score,
            positions=positions,
            forward_batch=forward_batch,
            layer_id=layer_id,
            metadata=metadata,
            compress_ape=self.index_kpool_compress_ape,
            index_kpool=self.index_kpool,
        )

        if not return_indices:
            return None

        # --- Read Phase ---
        # Get model weights. Here only apply 1/sqrt(H). PoolKeyIndexer will apply 1/sqrt(D)
        weights, _ = self.weights_proj(x.float())  # [T,H]
        weights = (weights * self.n_heads**-0.5).contiguous()  # Keep FP32 here
        return _get_topk_npu(
            layer_id=layer_id,
            query=query,
            weights=weights,
            positions=positions,
            metadata=metadata,
            index_topk=self.index_topk,
            index_kpool=self.index_kpool,
        )  # [T, index_topk + index_kpool - 1]
