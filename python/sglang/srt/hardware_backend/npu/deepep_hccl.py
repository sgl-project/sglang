"""Startup sizing for the Ascend DeepEP HCCL process group."""

import logging
import os

from sglang.srt.arg_groups.model_override_base import model_config_of
from sglang.srt.environ import envs
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    max_prefill_buffer_tokens,
)

logger = logging.getLogger(__name__)

MIB = 1 << 20
# DeepEP documents HCCL_BUFFSIZE >= 2 * (106 MiB + tokens * 3 * hidden * topk) + 20 MiB.
_FRAMEWORK_MIB = 106
_PADDING_MIB = 20
# Conservative alignment policy. HCCL documents no such granularity.
_ALIGNMENT_MIB = 32
# Policy limit of automatic sizing, not a documented HCCL hardware limit.
_MAX_AUTOMATIC_MIB = 4096

_ROUND = "DEEPEP_NORMAL_LONG_SEQ_ROUND"
_PER_ROUND_TOKENS = "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS"
_COMBINE_LONG_SEQ = "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ"


def _align(value, alignment):
    return -(-value // alignment) * alignment


def _low_latency_bytes(model, redundant_experts):
    tokens = envs.SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK.get()
    if not 1 <= tokens <= 1024:
        raise ValueError(
            "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK must be 1..1024"
        )
    routed = (
        getattr(model, "n_routed_experts", None)
        or getattr(model, "num_experts", None)
        or getattr(model, "num_local_experts", None)
    )
    if not routed or routed <= 0:
        raise ValueError("DeepEP low-latency sizing requires a routed expert count")
    experts = routed + redundant_experts
    hidden, topk = model.hidden_size, model.num_experts_per_tok
    # DeepEP V2 CheckWinSize reserves all physical experts across EP ranks.
    # BF16 dispatch includes 32 scale bytes and three int32 indices per row.
    dispatch = _align(_align(hidden * 2, 32) + 44, 512)
    combine = _align(hidden * 2, 512)
    required = 2 * tokens * (dispatch * experts + combine * topk) + MIB
    if (
        os.environ.get("HCCL_INTRA_PCIE_ENABLE") == "1"
        and os.environ.get("HCCL_INTRA_ROCE_ENABLE") == "0"
    ):
        # A2 layered dispatch also needs 4 MiB IPC and 800 MiB RDMA space.
        layered = tokens * experts * (hidden * 2 + 16 * _align(topk, 8)) + 804 * MIB
        required = max(required, layered)
    return required


def _int_env(name) -> int:
    try:
        return int(os.environ[name])
    except ValueError:
        raise ValueError("Invalid DeepEP normal-mode streaming dimensions") from None


def get_deepep_hccl_buffer_size(server_args) -> int | None:
    moe = get_exec().moe
    mode = moe.deepep_mode
    if (
        moe.moe_a2a_backend != "deepep"
        or mode not in ("normal", "low_latency", "auto")
        or get_parallel().moe_ep_size <= 1
        or os.environ.get("DEEP_USE_MODE", "default").lower() != "default"
        or os.environ.get("DEEPEP_HCCL_BUFFSIZE")
        or os.environ.get("HCCL_BUFFSIZE")
    ):
        return None

    model = model_config_of(server_args).hf_text_config
    if getattr(model, "num_experts_per_tok", None) is None:
        raise ValueError("DeepEP HCCL sizing requires num_experts_per_tok")
    if min(model.hidden_size, model.num_experts_per_tok) <= 0:
        raise ValueError("DeepEP HCCL sizing needs positive model dimensions")
    # Both paths share one EP communicator for the lifetime of the engine.
    normal = _normal_bytes(model) if mode != "low_latency" else 0
    low_latency = (
        _low_latency_bytes(model, moe.ep_num_redundant_experts)
        if mode != "normal"
        else 0
    )
    size = _align(max(normal, low_latency), _ALIGNMENT_MIB * MIB) // MIB
    if size > _MAX_AUTOMATIC_MIB:
        hint = (
            "Reduce SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK"
            if low_latency > normal
            else "Enable both long-sequence modes or reduce the prefill size"
        )
        raise ValueError(
            f"DeepEP {mode} dispatch needs {size} MiB of HCCL buffer, above the "
            f"{_MAX_AUTOMATIC_MIB} MiB limit of automatic sizing. {hint}, or set "
            "DEEPEP_HCCL_BUFFSIZE explicitly."
        )
    logger.info("DeepEP %s dispatch HCCL buffer: %d MiB", mode, size)
    return size


def _normal_bytes(model):
    # PP dynamic chunking can probe above the configured chunk size.
    rows = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens

    streamed = _PER_ROUND_TOKENS in os.environ
    if streamed != (_ROUND in os.environ):
        raise ValueError("Set both DeepEP normal-mode streaming dimensions together")
    per_round = 0
    if streamed:
        per_round, round_count = _int_env(_PER_ROUND_TOKENS), _int_env(_ROUND)
        if not (
            32 <= per_round <= 8192
            and 1 <= round_count <= 256
            and per_round * round_count <= 131072
        ):
            raise ValueError("Invalid DeepEP normal-mode streaming dimensions")
        if per_round * round_count < rows:
            raise ValueError(
                f"DeepEP normal-mode long-sequence capacity of "
                f"{per_round * round_count} tokens is below the {rows}-token prefill bound"
            )
    combine = os.environ.get(_COMBINE_LONG_SEQ, "0")
    if combine not in ("0", "1"):
        raise ValueError("Set DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ to 0 or 1")

    # The bound follows a round only when dispatch and combine both stream.
    # Streaming dispatch alone still moves the whole prefill in combine.
    bound = min(rows, per_round) if streamed and combine == "1" else rows
    if bound <= 0:
        raise ValueError("DeepEP HCCL sizing needs a positive prefill bound")
    payload = bound * 3 * model.hidden_size * model.num_experts_per_tok
    return 2 * (_FRAMEWORK_MIB * MIB + payload) + _PADDING_MIB * MIB


_published_size: str | None = None


def clear_buffer_size() -> None:
    global _published_size
    if (
        _published_size is not None
        and os.environ.get("DEEPEP_HCCL_BUFFSIZE") == _published_size
    ):
        del os.environ["DEEPEP_HCCL_BUFFSIZE"]
    _published_size = None


def publish_buffer_size(size: int | None) -> None:
    """Expose the EP group's HCCL buffer size to DeepEP's own window validation.

    DeepEP's C++ tiling reads ``DEEPEP_HCCL_BUFFSIZE`` independently of
    ``ProcessGroupHCCL.Options``. Call only after every process group exists:
    an earlier publication would give WORLD and the non-MoE groups the
    EP-specific size. ``HCCL_BUFFSIZE`` is the global user setting and is
    never written here.
    """
    if size is None:
        return
    global _published_size
    _published_size = str(size)
    os.environ["DEEPEP_HCCL_BUFFSIZE"] = _published_size
    logger.info("Published DEEPEP_HCCL_BUFFSIZE=%d MiB for DeepEP validation", size)
