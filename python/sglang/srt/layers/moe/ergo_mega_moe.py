# SPDX-License-Identifier: Apache-2.0
from __future__ import annotations

import importlib
import importlib.metadata
import inspect
import logging
import time
from typing import TYPE_CHECKING

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.moe.mega_moe import (
    _configure_mega_moe_deep_gemm_num_sms,
    _destroy_mega_moe_localizer,
    _mega_moe_mma_type,
    check_mega_moe_num_experts,
    is_mega_moe_experts_ready,
)
from sglang.srt.layers.moe.utils import get_moe_a2a_backend
from sglang.srt.model_executor.forward_context import (
    get_forward_context,
    has_forward_context,
)
from sglang.srt.runtime_context import get_parallel
from sglang.srt.utils.device import is_sm100_supported

if TYPE_CHECKING:
    from deep_gemm.mega import SymmBuffer

    from sglang.srt.models.ergo import ErgoMoEFeedForward

logger = logging.getLogger(__name__)

_DEFAULT_ERGO_MEGA_MOE_MAX_TOKENS_PER_RANK = 1920
_SYMM_BUFFERS: dict = {}


def _missing_relu2_support_error(
    deep_gemm_or_version, detail: str = ""
) -> RuntimeError:
    version = (
        deep_gemm_or_version
        if isinstance(deep_gemm_or_version, str)
        else _installed_deepgemm_version(deep_gemm_or_version)
    )
    suffix = f" ({detail})" if detail else ""
    return RuntimeError(
        "Ergo --moe-a2a-backend megamoe requires an sgl-deep-gemm build with "
        "non-gated activation='relu2' and 2D per-expert post_expert_norm_weight "
        f"MegaMoE support (sgl-project/DeepGEMM#188; installed sgl-deep-gemm={version})"
        f"{suffix}. Upgrade sgl-deep-gemm or use --moe-a2a-backend deepep_v2."
    )


def _installed_deepgemm_version(deep_gemm) -> str:
    try:
        return importlib.metadata.version("sgl-deep-gemm")
    except importlib.metadata.PackageNotFoundError:
        return str(getattr(deep_gemm, "__version__", "unknown"))


def _has_params(fn, required: tuple[str, ...]) -> bool:
    try:
        params = inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False
    return all(name in params for name in required)


def check_deepgemm_relu2_megamoe_support() -> None:
    # lazy: deep_gemm is an optional CUDA extension
    try:
        import deep_gemm
    except ImportError as exc:
        raise _missing_relu2_support_error("not installed") from exc

    mega_mod = getattr(deep_gemm, "mega", None)
    if mega_mod is None:
        try:
            mega_mod = importlib.import_module("deep_gemm.mega")
        except ImportError as exc:
            raise _missing_relu2_support_error(
                deep_gemm, "missing deep_gemm.mega"
            ) from exc

    symm_buffer_cls = getattr(mega_mod, "SymmBuffer", None)
    fp8_fp4_mega_moe = getattr(deep_gemm, "fp8_fp4_mega_moe", None)
    transform_weights = getattr(deep_gemm, "transform_weights_for_mega_moe", None)
    get_block_m = getattr(deep_gemm, "get_block_m_for_mega_moe", None)
    if (
        symm_buffer_cls is None
        or not callable(fp8_fp4_mega_moe)
        or not callable(transform_weights)
        or not callable(get_block_m)
    ):
        raise _missing_relu2_support_error(deep_gemm, "missing MegaMoE entrypoints")

    if not _has_params(symm_buffer_cls.__init__, ("activation", "gather_output")):
        raise _missing_relu2_support_error(
            deep_gemm, "SymmBuffer lacks activation/gather_output"
        )
    if not _has_params(
        fp8_fp4_mega_moe,
        (
            "activation",
            "post_expert_norm",
            "post_expert_norm_weight",
            "post_expert_norm_eps",
            "broadcast_y",
        ),
    ):
        raise _missing_relu2_support_error(
            deep_gemm, "fp8_fp4_mega_moe lacks post_expert_norm_weight/broadcast_y"
        )
    if not _has_params(transform_weights, ("activation", "mma_type")):
        raise _missing_relu2_support_error(
            deep_gemm, "transform_weights_for_mega_moe lacks activation/mma_type"
        )

    activations = getattr(mega_mod, "_MEGA_MOE_ACTIVATIONS", None)
    if activations is None:
        activations = getattr(mega_mod, "_ACTIVATIONS", None)
    if activations is not None:
        if "relu2" not in activations:
            raise _missing_relu2_support_error(
                deep_gemm, "activation='relu2' not supported"
            )
        return

    # Fallback probe if a future release removes _MEGA_MOE_ACTIVATIONS.
    # Distinct row values detect older versions that silently interleave gate/up.
    dummy_w = (
        torch.arange(128, dtype=torch.int8)
        .view(1, 128, 1)
        .expand(1, 128, 128)
        .contiguous()
    )
    dummy_sf = torch.empty((1, 128, 1), dtype=torch.int32)
    try:
        out_l1, _ = transform_weights(
            (dummy_w, dummy_sf),
            (dummy_w, dummy_sf),
            activation="relu2",
            mma_type="fp8xfp4",
        )
    except (AssertionError, TypeError, ValueError) as exc:
        raise _missing_relu2_support_error(
            deep_gemm, "activation='relu2' probe failed"
        ) from exc
    if not torch.equal(out_l1[0], dummy_w):
        raise _missing_relu2_support_error(
            deep_gemm, "transform_weights_for_mega_moe interleaved non-gated L1 weights"
        )


def use_ergo_mega_moe() -> bool:
    return get_moe_a2a_backend().is_megamoe()


def check_ergo_mega_moe_parallelism() -> None:
    parallel = get_parallel()
    if not is_sm100_supported():
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe requires an SM100-class GPU "
            f"(ep_rank={parallel.moe_ep_rank})."
        )
    if (
        parallel.attn_tp_size != parallel.moe_ep_size
        or parallel.attn_tp_rank != parallel.moe_ep_rank
    ):
        raise ValueError(
            "Ergo --moe-a2a-backend megamoe requires attention TP over the whole EP "
            "group (no attention DP), with matching ranks: attn TP "
            f"{parallel.attn_tp_rank}/{parallel.attn_tp_size}, "
            f"EP {parallel.moe_ep_rank}/{parallel.moe_ep_size}."
        )
    check_deepgemm_relu2_megamoe_support()


def _ep_group():
    return get_parallel().moe_ep_group.device_group


def _ergo_mega_moe_capacity() -> int:
    # DeepGEMM aligns to 1920 rows/rank; larger defaults waste symmetric memory since
    # forward_ergo_mega_moe chunks oversized slices across launches.
    if envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.is_set():
        return envs.SGLANG_OPT_DEEPGEMM_MEGA_MOE_NUM_MAX_TOKENS_PER_RANK.get()
    return _DEFAULT_ERGO_MEGA_MOE_MAX_TOKENS_PER_RANK


def get_ergo_mega_moe_buffer(module: ErgoMoEFeedForward) -> SymmBuffer:
    # lazy: deep_gemm is an optional CUDA extension
    try:
        import deep_gemm
    except ImportError as exc:
        raise _missing_relu2_support_error("not installed") from exc

    experts = module.experts
    group = _ep_group()
    check_mega_moe_num_experts(experts.num_experts, group.size())
    mma_type = _mega_moe_mma_type(experts)
    capacity = _ergo_mega_moe_capacity()
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        key = (
            id(group),
            experts.num_experts,
            capacity,
            experts.top_k,
            experts.hidden_size,
            experts.intermediate_size_per_partition,
            mma_type,
            deep_gemm.get_num_sms(),
        )
        buf = _SYMM_BUFFERS.get(key)
        if buf is None:
            check_deepgemm_relu2_megamoe_support()
            # lazy: deep_gemm is an optional CUDA extension
            from deep_gemm.mega import SymmBuffer

            if torch.cuda.is_current_stream_capturing():
                raise RuntimeError(
                    "Allocate the Ergo MegaMoE buffer before CUDA graph capture "
                    f"(ep_rank={group.rank()})."
                )
            buf = SymmBuffer(
                group,
                experts.num_experts,
                capacity,
                experts.top_k,
                experts.hidden_size,
                experts.intermediate_size_per_partition,
                mma_type=mma_type,
                activation="relu2",
                gather_output=True,
            )
            _SYMM_BUFFERS[key] = buf
            logger.info(
                "Ergo MegaMoE %s buffer: %d tokens/rank, %.2f GiB",
                mma_type,
                buf.num_max_tokens_per_rank,
                buf.buffer.nbytes / (1 << 30),
            )
            _destroy_mega_moe_localizer()
            _warm_up_kernels(module, buf)
    return buf


def _launch(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    y: torch.Tensor,
) -> None:
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    experts = module.experts
    with _configure_mega_moe_deep_gemm_num_sms(deep_gemm):
        deep_gemm.fp8_fp4_mega_moe(
            y,
            experts.mega_l1_weights,
            experts.mega_l2_weights,
            buf,
            recipe=(1, 1, 32),
            activation="relu2",
            fast_math=True,
            post_expert_norm=True,
            post_expert_norm_weight=module.expert_output_norm.scale[
                module.first_local_expert_id : module.end_local_expert_id
            ],
            post_expert_norm_eps=module.rms_norm_eps,
            broadcast_y=True,
        )


@torch.no_grad()
def _warm_up_kernels(module: ErgoMoEFeedForward, buf: SymmBuffer) -> None:
    # lazy: deep_gemm is an optional CUDA extension
    import deep_gemm

    num_ranks = buf.group.size()
    num_tokens_by_block_m = {}
    for num_tokens in range(1, buf.num_max_tokens_per_rank + 1):
        block_m = deep_gemm.get_block_m_for_mega_moe(
            num_ranks=num_ranks,
            num_experts=buf.num_experts,
            num_max_tokens_per_rank=buf.num_max_tokens_per_rank,
            num_tokens=num_tokens,
            num_topk=buf.num_topk,
            mma_type=buf.mma_type,
        )
        num_tokens_by_block_m.setdefault(block_m, num_tokens)
    start = time.perf_counter()
    buf.topk_idx.fill_(-1)
    buf.topk_weights.zero_()
    for num_tokens in num_tokens_by_block_m.values():
        _launch(module, buf, buf.gathered_y[: num_ranks * num_tokens])
    torch.cuda.synchronize()
    logger.info(
        "Ergo MegaMoE kernels for BLOCK_M %s ready in %.1f s",
        sorted(num_tokens_by_block_m),
        time.perf_counter() - start,
    )


def allocate_ergo_mega_moe_buffer(module: ErgoMoEFeedForward):
    if not (module.use_mega_moe and is_mega_moe_experts_ready(module.experts)):
        return None
    return get_ergo_mega_moe_buffer(module)


@torch.no_grad()
def forward_ergo_mega_moe(
    module: ErgoMoEFeedForward, hidden_states: torch.Tensor
) -> torch.Tensor:
    if not getattr(module.experts, "_mega_moe_weights_built", False):
        raise RuntimeError(
            "Ergo MegaMoE weights are not built "
            f"(ep_rank={get_parallel().moe_ep_rank})."
        )
    num_tokens, hidden = hidden_states.shape
    if num_tokens == 0:
        return hidden_states.new_empty((0, hidden))
    group = _ep_group()
    num_ranks, rank = group.size(), group.rank()
    buf = get_ergo_mega_moe_buffer(module)
    rows_per_rank = -(-num_tokens // num_ranks)
    capacity = buf.num_max_tokens_per_rank
    out = None
    if rows_per_rank > capacity:
        out = hidden_states.new_empty((num_ranks * rows_per_rank, hidden))
    for chunk_start in range(0, rows_per_rank, capacity):
        chunk = min(capacity, rows_per_rank - chunk_start)
        first = rank * rows_per_rank + chunk_start
        _route_into_buffer(
            module,
            buf,
            hidden_states[first : min(first + chunk, num_tokens)],
            chunk_start=chunk_start,
        )
        y = buf.gathered_y[: num_ranks * chunk]
        _launch(module, buf, y)
        if out is None:
            # Rank-major slices of ceil(T / ranks) rows hold tokens in order.
            return y[:num_tokens]
        out.view(num_ranks, rows_per_rank, hidden)[
            :, chunk_start : chunk_start + chunk
        ].copy_(y.view(num_ranks, chunk, hidden))
    return out[:num_tokens]


def _route_into_buffer(
    module: ErgoMoEFeedForward,
    buf: SymmBuffer,
    rows: torch.Tensor,
    *,
    chunk_start: int = 0,
) -> None:
    # lazy: dsv4 JIT op pulls in CUDA kernel compilation helpers
    from sglang.kernels.ops.moe.dsv4 import mega_moe_pre_dispatch

    if rows.shape[0] == 0:
        top_k = module.experts.top_k
        topk_ids = rows.new_empty((0, top_k), dtype=torch.int32)
        topk_weights = rows.new_empty((0, top_k), dtype=torch.float32)
    else:
        num_token_non_padded = None
        if chunk_start > 0 and has_forward_context():
            get_bound = get_forward_context().moe_num_token_non_padded
            bound = get_bound() if get_bound is not None else None
            if bound is not None:
                num_token_non_padded = (bound - chunk_start).clamp(min=0)
        topk_output = module.topk_router(
            rows,
            module.compute_router_logits(rows),
            num_token_non_padded=num_token_non_padded,
        )
        topk_ids = topk_output.topk_ids.to(torch.int32)
        topk_weights = topk_output.topk_weights.to(torch.float32)
    mega_moe_pre_dispatch(
        rows,
        topk_ids,
        topk_weights,
        buf.x,
        buf.x_sf,
        buf.topk_idx,
        buf.topk_weights,
        quant_group_size=32,
    )
