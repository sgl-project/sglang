"""Backend-owned PLA dispatch for GDN ReplaySSM with explicit public arguments.

The SAIL attention backend selects this dispatcher once. Unsupported entries
retain the shared validation, return values and Triton implementations.
"""

import functools
import importlib
import inspect

import torch
import triton

from sglang.kernels.ops.attention.linear import gdn_replayssm_spec_decode as shared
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


def _cursor_accepts_state_batch_indices(fn) -> bool:
    try:
        return "state_batch_indices" in inspect.signature(fn).parameters
    except (TypeError, ValueError):
        return False


def _pla_gdn_replayssm_module():
    if not (is_sail() and envs.SGLANG_SAIL_PLA.get()):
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


def _commit_supported(args: dict, after_verify: bool) -> bool:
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


def _bind_entry(shared_fn, pla_fn, supported):
    """Bind the shared signature and adapt its arguments to the PLA ABI."""
    signature = inspect.signature(shared_fn)
    entry = shared_fn.__name__
    verify = shared_fn is shared.gdn_replayssm_spec_decode
    after_verify = shared_fn is shared.commit_gdn_replayssm_after_verify

    @functools.wraps(shared_fn)
    def dispatch(*args, **kwargs):
        bound = signature.bind(*args, **kwargs)
        bound.apply_defaults()
        params = bound.arguments
        # Raw conv indices are a ROCm scatter option outside the PLA ABI.
        raw_indices = after_verify and params.pop("conv_raw_indices")
        # A provider's checkpoint commit runs only in the shared commit.
        compact_commit = params.pop("compact_commit", None)
        if raw_indices or compact_commit is not None or not supported(params):
            print_info_once(
                f"Unsupported PPU PLA {entry} config, using the Triton kernel."
            )
            return shared_fn(*args, **kwargs)

        if verify:
            # Shape fallbacks above retain the shared kernel's own normalization.
            params["scale"], params["is_flush"] = shared.prepare_gdn_replayssm_verify(
                scale=params["scale"],
                checkpoint_state=params["checkpoint_state"],
                is_flush=params["is_flush"],
                launch_mode=params["launch_mode"],
                rawv_cache=params["rawv_cache"],
                rawk_cache=params["rawk_cache"],
                beta_cache=params["beta_cache"],
            )
            for name in ("A_log", "dt_bias"):
                params[name] = params[name].float()
        print_info_once(f"USE PPU SAIL CUDA PLA kernel: {entry}")
        pla_fn(**params)
        if verify:
            return params["out"]

    return dispatch


class SailGDNReplaySSMDispatcher(shared.GDNReplaySSMDispatcher):
    """Bind PLA entries once, with shape-dependent fallback to shared kernels."""

    @classmethod
    def create(cls):
        mod = _pla_gdn_replayssm_module()
        if mod is None:
            return shared.GDNReplaySSMDispatcher
        return cls(mod)

    def __init__(self, mod):
        self.verify = _bind_entry(
            shared.gdn_replayssm_spec_decode,
            mod.gdn_replayssm_spec_decode,
            _verify_supported,
        )
        self.commit_spec = _bind_entry(
            shared.commit_gdn_replayssm_spec,
            mod.commit_gdn_replayssm_spec,
            _cursor_supported,
        )
        self.commit_circular = _bind_entry(
            shared.commit_gdn_replayssm_circular,
            mod.commit_gdn_replayssm_circular,
            functools.partial(_commit_supported, after_verify=False),
        )
        self.commit_after_verify = _bind_entry(
            shared.commit_gdn_replayssm_after_verify,
            mod.commit_gdn_replayssm_after_verify,
            functools.partial(_commit_supported, after_verify=True),
        )
