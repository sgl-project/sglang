"""PLA capability checks and dispatch for the public GDN ReplaySSM entries.

Return whether PLA executed the entry. The common wrappers retain validation,
return values and the original Triton fallback; no Triton implementation is
imported here, so lazy platform dispatch cannot create an import cycle.
"""

import functools
import importlib
import inspect

import torch
import triton

from sglang.srt.environ import envs
from sglang.srt.utils.device import is_sail
from sglang.srt.utils.log_utils import print_info_once

_PLA_FLUSH_DTYPES = (torch.int8, torch.int32, torch.int64)
_PLA_SHARED_MEMORY_LIMIT = 48 * 1024
_PLA_SGLANG_FUNCTIONS = (
    "gdn_replayssm_spec_decode",
    "commit_gdn_replayssm_spec",
    "commit_gdn_replayssm_circular",
    "commit_gdn_replayssm_after_verify",
)


def _is_pla_device(device: torch.device) -> bool:
    return device.type == "cuda"


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


@functools.lru_cache(maxsize=16)
def _cursor_accepts_state_batch_indices(fn) -> bool:
    try:
        return "state_batch_indices" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


@functools.lru_cache(maxsize=4)
def _get_pla_gdn_replayssm_module_cached(is_sail_device: bool, use_pla: bool):
    if not (is_sail_device and use_pla):
        return None
    try:
        mod = importlib.import_module("pla.decode.gdn_replayssm_sglang")
    except ImportError:
        print_info_once(
            "PPU PLA module pla.decode.gdn_replayssm_sglang is unavailable; "
            "using the Triton GDN ReplaySSM kernel."
        )
        return None
    if not all(
        callable(getattr(mod, name, None)) for name in _PLA_SGLANG_FUNCTIONS
    ) or not _cursor_accepts_state_batch_indices(mod.commit_gdn_replayssm_spec):
        print_info_once(
            "Installed PPU PLA build lacks the current SGLang GDN ReplaySSM ABI; "
            "using the Triton GDN ReplaySSM kernel."
        )
        return None
    return mod


def _pla_gdn_replayssm_module():
    return _get_pla_gdn_replayssm_module_cached(is_sail(), envs.SGLANG_SAIL_PLA.get())


def _verify_supported(args: dict) -> bool:
    key_dim = args["q"].shape[-1]
    max_spec_len = args["max_spec_len"]
    max_cache_len = args["max_cache_len"]
    steps = triton.next_power_of_2(max(1, max_spec_len))
    verify_shared = 4 * (
        3 * steps * key_dim
        + 2 * steps * steps
        + 2 * max_cache_len * steps
        + max_cache_len
        + 3 * steps
        + 1
    )
    return (
        _is_pla_device(args["q"].device)
        and args["launch_mode"] in ("both", "verify", "flush")
        and args["dot_precision"] in ("tf32", "ieee")
        and _is_power_of_two(key_dim)
        and key_dim <= 256
        and 1 <= max_spec_len <= 32
        and _is_power_of_two(max_cache_len)
        and max_cache_len >= max_spec_len
        and verify_shared <= _PLA_SHARED_MEMORY_LIMIT
    )


def _cursor_supported(args: dict) -> bool:
    max_cache_len = args["max_cache_len"]
    max_spec_len = args["max_spec_len"]
    buf_len = args["cache_buf_len"]
    if buf_len is None:
        buf_len = max_cache_len
    return (
        _is_pla_device(args["write_pos"].device)
        and args["is_flush"].dtype in _PLA_FLUSH_DTYPES
        and _is_power_of_two(max_cache_len)
        and _is_power_of_two(buf_len)
        and buf_len >= max_cache_len
        and (
            args["fold_every_commit"]
            or (
                max_spec_len is not None
                and 1 <= max_spec_len <= 32
                and max_cache_len >= max_spec_len
            )
        )
    )


def _commit_supported(args: dict, *, after_verify: bool) -> bool:
    if after_verify:
        state = args["spec_state"].temporal
        ring = args["spec_state"].replayssm_d
        device = args["write_pos"].device
    else:
        state = args["checkpoint_state"]
        ring = args["d_cache"]
        device = state.device
    key_dim = state.shape[-1]
    max_cache_len = ring.shape[-2]
    supported = (
        _is_pla_device(device)
        and args["is_flush"].dtype in _PLA_FLUSH_DTYPES
        and _is_power_of_two(key_dim)
        and key_dim <= 256
        and _is_power_of_two(max_cache_len)
        and 4 * (max_cache_len * (key_dim + 10) + 2) <= _PLA_SHARED_MEMORY_LIMIT
    )
    if after_verify:
        max_spec_len = args["max_spec_len"]
        supported = supported and (
            args["fold_every_commit"]
            or (
                max_spec_len is not None
                and 1 <= max_spec_len <= 32
                and max_cache_len >= max_spec_len
            )
        )
    return supported


def try_dispatch(entry: str, args: dict) -> bool:
    """Execute an eligible PLA entry, else leave its inputs for Triton.

    The argument mapping is a snapshot of the public wrapper's parameters,
    taken before fallback-local variables are introduced. A handled commit
    returns True even though the underlying vendor function returns None.
    """
    mod = _pla_gdn_replayssm_module()
    if mod is None:
        return False
    if entry == "gdn_replayssm_spec_decode":
        supported = _verify_supported(args)
    elif entry == "commit_gdn_replayssm_spec":
        supported = _cursor_supported(args)
    elif entry == "commit_gdn_replayssm_circular":
        supported = _commit_supported(args, after_verify=False)
    elif entry == "commit_gdn_replayssm_after_verify":
        supported = _commit_supported(args, after_verify=True)
    else:
        raise ValueError(f"Unknown GDN ReplaySSM PLA entry: {entry}")
    if not supported:
        print_info_once(
            f"PPU PLA does not support this {entry} config; using the Triton kernel."
        )
        return False
    if entry == "gdn_replayssm_spec_decode":
        # Widen at the C++ ABI boundary without changing stored model weights.
        for name in ("A_log", "dt_bias"):
            if args[name].dtype != torch.float32:
                args[name] = args[name].to(torch.float32)
    print_info_once(f"USE PPU SAIL CUDA PLA kernel: {entry}")
    getattr(mod, entry)(**args)
    return True
