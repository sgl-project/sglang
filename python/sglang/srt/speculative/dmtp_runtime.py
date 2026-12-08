"""Scoped configuration for the private MTP runner, never process-wide publish."""

import inspect
import logging
import os
from contextlib import ExitStack, contextmanager
from functools import wraps

from sglang.srt.arg_groups.arg_utils import namespace_of
from sglang.srt.model_executor.cuda_graph_config import cuda_graph_fully_disabled
from sglang.srt.runtime_context import get_context
from sglang.srt.server_args import ServerArgs

import torch


def resolve_greedy_mask(*, bs, sampling_info, device):
    if sampling_info is None:
        return torch.ones(bs, dtype=torch.bool, device=device)
    return (sampling_info.top_ks <= 1).view(-1)


@contextmanager
def scoped_config(**fields):
    routes = namespace_of(ServerArgs)
    groups = {}
    for field, value in fields.items():
        path = routes[field]
        groups.setdefault(path, {})[field] = value
    with ExitStack() as stack:
        for path, values in groups.items():
            root, *parts = path.split(".")
            bag = get_context().config_bag(root)
            for part in parts:
                bag = getattr(bag, part)
            stack.enter_context(bag.override(**values))
        yield


def mtp_config(owner):
    return dict(
        speculative_algorithm="EAGLE",
        speculative_draft_model_path=owner.server_args.model_path,
        speculative_draft_model_revision=owner.server_args.revision,
        speculative_eagle_topk=1,
        speculative_num_steps=1,
        speculative_num_draft_tokens=8,
        speculative_draft_attention_backend=(
            owner.server_args.speculative_draft_attention_backend or "fa3"
        ),
    )


def validate_recipe():
    cfg = get_context().config_leaf
    for name in (
        "enable_lora",
        "enable_two_batch_overlap",
        "enable_unified_memory",
        "speculative_dflash_draft_kv_ring",
    ):
        if cfg(name):
            raise ValueError(f"DMTP does not support {name}")
    if (cfg("disaggregation_mode") or "null") != "null":
        raise ValueError("DMTP does not support P/D disaggregation")
    backend = cfg("speculative_draft_attention_backend")
    if backend not in ("fa3", "ascend"):
        raise ValueError("DMTP requires FA3 or Ascend draft attention")
    if cfg("quantization") is not None:
        raise ValueError("DMTP requires unquantized weights")
    if backend == "ascend":
        if os.getenv("DMTP_GRAPH_CONTROL_FILE") is not None:
            raise ValueError(
                "DMTP_GRAPH_CONTROL_FILE was removed; use DMTP_GRAPH_MODE on every rank"
            )
        if cfg("enable_strict_thinking"):
            raise ValueError("Ascend DMTP does not support enable_strict_thinking")
        if cfg("enable_hierarchical_cache"):
            raise ValueError("Ascend DMTP does not support HiCache")
        for name in (
            "SGLANG_DMTP_ASCEND_DRAFT_GRAPH",
            "SGLANG_DMTP_ASCEND_TARGET_GRAPH",
            "SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK",
            "SGLANG_DMTP_ASCEND_FIXED_SDPA_EAGER",
        ):
            if os.getenv(name, "0") not in ("0", "1"):
                raise ValueError(f"{name} must be 0 or 1")
        if os.getenv("DMTP_GRAPH_MODE", "on") not in ("on", "off", "target", "draft"):
            raise ValueError("Unknown DMTP graph experiment mode")
        if os.getenv("SGLANG_DMTP_ASCEND_DRAFT_PARITY_CHECK", "0") != "0":
            raise ValueError(
                "Ascend online draft parity was removed because it repeats live "
                "KV/state writes; compare fixed-eager and graph in separate processes"
            )
        graph_prototype = any(
            os.getenv(name, "0") == "1"
            for name in (
                "SGLANG_DMTP_ASCEND_DRAFT_GRAPH",
                "SGLANG_DMTP_ASCEND_TARGET_GRAPH",
            )
        )
        graphs_disabled = cuda_graph_fully_disabled()
        if not graph_prototype and not graphs_disabled:
            raise ValueError(
                "Ascend DMTP eager mode requires decode and prefill graphs to be disabled"
            )
        if not cfg("disable_overlap_schedule"):
            raise ValueError("Ascend DMTP requires overlap scheduling to be disabled")
        if graph_prototype and graphs_disabled:
            raise ValueError("Ascend DMTP graph prototype requires decode graphs")
        if graph_prototype and os.getenv("SGLANG_DFLASH_SEQUENTIAL_VERIFY", "0") == "1":
            raise ValueError("Ascend DMTP graph prototype requires default verify")
        graph_flags = (
            "SGLANG_MTP_PREFIX_MTP_GRAPH",
            "SGLANG_MTP_PREFIX_TWO_DRAFT_GRAPHS",
            "SGLANG_MTP_PREFIX_CONDITIONER_GRAPH",
            "SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH",
            "SGLANG_MTP_PREFIX_HEAD_GRAPH",
            "SGLANG_MTP_PREFIX_ANCHOR_WINDOW_GRAPH",
        )
        if any(os.getenv(name, "0") != "0" for name in graph_flags):
            raise ValueError("Ascend DMTP requires eager execution")
    expected_page_size = 1 if backend == "fa3" else 16
    if cfg("page_size") != expected_page_size:
        raise ValueError(
            f"DMTP {backend} requires page size {expected_page_size}"
        )
    if cfg("speculative_num_draft_tokens") != 8:
        raise ValueError(
            "DMTP requires eight Target slots, not the checkpoint's DF block size"
        )
    capacity = cfg("max_running_requests")
    if capacity is None or not 1 <= capacity <= 32:
        raise ValueError("DMTP requires an explicit request capacity in 1..32")
    if os.getenv("SGLANG_DFLASH_SEQUENTIAL_VERIFY", "0") == "1":
        if backend != "ascend":
            raise ValueError("Sequential verify is supported only on Ascend DMTP")
        if not 1 <= capacity <= 2:
            raise ValueError(
                "Ascend sequential verify requires max_running_requests in 1..2"
            )


def validate_mtp_target(config):
    from sglang.srt.layers.attention.qsa.config import is_qwen_qsa

    if is_qwen_qsa(config):
        raise ValueError(
            "DMTP private MTP KV commit does not yet support QSA "
            "compressed/indexer/ring state; use the upstream QSA path"
        )


def adapt_legacy_fa3_kernel(kernel):
    """Only the inactive new option can be omitted for a legacy FA3 kernel."""
    if getattr(kernel, "_dmtp_legacy_fa3_compat", False):
        return kernel
    parameters = inspect.signature(kernel).parameters
    if "only_qv" in parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in parameters.values()
    ):
        return kernel

    @wraps(kernel)
    def compatible(*args, only_qv=False, **kwargs):
        if only_qv is not False:
            raise NotImplementedError("Legacy FA3 does not implement only_qv=True")
        return kernel(*args, **kwargs)

    compatible._dmtp_legacy_fa3_compat = True
    return compatible


def install_legacy_fa3_compat():
    if os.getenv("SGLANG_DMTP_LEGACY_FA3_COMPAT", "0") != "1":
        return
    from sglang.kernels.ops.attention.flash_attention_v3 import _load_fa3_kernels

    kernels = _load_fa3_kernels()
    for name in ("flash_attn_with_kvcache", "flash_attn_varlen_func"):
        original = kernels[name]
        kernels[name] = adapt_legacy_fa3_kernel(original)
        if kernels[name] is not original:
            logging.getLogger(__name__).warning(
                "DMTP legacy FA3 compatibility (%s): omit only_qv=False; active only_qv remains unsupported",
                name,
            )
