"""Startup sizing for the Ascend DeepEP normal-mode HCCL process group."""

import logging
import os

from sglang.srt.arg_groups.model_override_base import model_config_of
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


def _required_mib(tokens, hidden, topk) -> int:
    if min(tokens, hidden, topk) <= 0:
        raise ValueError("DeepEP HCCL sizing needs positive model and token dimensions")
    required = (
        2 * (_FRAMEWORK_MIB * MIB + tokens * 3 * hidden * topk) + _PADDING_MIB * MIB
    )
    size = -(-required // (_ALIGNMENT_MIB * MIB)) * _ALIGNMENT_MIB
    if size > _MAX_AUTOMATIC_MIB:
        raise ValueError(
            f"DeepEP normal dispatch needs {size} MiB of HCCL buffer, above the "
            f"{_MAX_AUTOMATIC_MIB} MiB limit of automatic sizing. Enable both "
            "long-sequence modes, reduce the prefill size, or set "
            "DEEPEP_HCCL_BUFFSIZE explicitly."
        )
    return size


def _int_env(name) -> int:
    try:
        return int(os.environ[name])
    except ValueError:
        raise ValueError("Invalid DeepEP normal-mode streaming dimensions") from None


def get_deepep_hccl_buffer_size(server_args) -> int | None:
    moe = get_exec().moe
    if (
        moe.moe_a2a_backend != "deepep"
        or moe.deepep_mode not in ("normal", "auto")
        or get_parallel().moe_ep_size <= 1
        or os.environ.get("DEEP_USE_MODE", "default").lower() != "default"
        or os.environ.get("DEEPEP_HCCL_BUFFSIZE")
        or os.environ.get("HCCL_BUFFSIZE")
    ):
        return None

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

    model = model_config_of(server_args).hf_text_config
    if getattr(model, "num_experts_per_tok", None) is None:
        raise ValueError("DeepEP HCCL sizing requires num_experts_per_tok")
    # The bound follows a round only when dispatch and combine both stream.
    # Streaming dispatch alone still moves the whole prefill in combine.
    bound = min(rows, per_round) if streamed and combine == "1" else rows
    size = _required_mib(bound, model.hidden_size, model.num_experts_per_tok)
    logger.info("DeepEP normal dispatch HCCL buffer: %d MiB", size)
    return size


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
