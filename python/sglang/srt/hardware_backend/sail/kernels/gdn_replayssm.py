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

    The backend dispatcher supplies an explicit mapping of the public parameters.
    A handled commit returns True even though the vendor function returns None.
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


class SailGDNReplaySSMDispatcher(shared.GDNReplaySSMDispatcher):
    """Explicit PLA calls and shared fallbacks selected by the SAIL backend."""

    @staticmethod
    def verify(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        rawv_cache,
        rawk_cache,
        beta_cache,
        out,
        query_start_loc,
        ssm_state_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        max_cache_len,
        max_spec_len,
        scale=None,
        use_qk_l2norm_in_kernel=True,
        null_block_id=0,
        block_v=64,
        num_warps=1,
        num_stages=2,
        nk=2,
        bs_min=4,
        block_v_flush=64,
        num_warps_flush=1,
        num_stages_flush=2,
        nk_flush=2,
        launch_mode="both",
        dot_precision="tf32" if shared.is_tf32_supported else "ieee",
    ):
        scale, is_flush = shared.prepare_gdn_replayssm_verify(
            scale,
            checkpoint_state,
            is_flush,
            launch_mode,
            rawv_cache,
            rawk_cache,
            beta_cache,
        )
        args = dict(
            q=q,
            k=k,
            v=v,
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            checkpoint_state=checkpoint_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            rawv_cache=rawv_cache,
            rawk_cache=rawk_cache,
            beta_cache=beta_cache,
            out=out,
            query_start_loc=query_start_loc,
            ssm_state_indices=ssm_state_indices,
            replay_indices=replay_indices,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=is_flush,
            max_cache_len=max_cache_len,
            max_spec_len=max_spec_len,
            scale=scale,
            use_qk_l2norm_in_kernel=use_qk_l2norm_in_kernel,
            null_block_id=null_block_id,
            block_v=block_v,
            num_warps=num_warps,
            num_stages=num_stages,
            nk=nk,
            bs_min=bs_min,
            block_v_flush=block_v_flush,
            num_warps_flush=num_warps_flush,
            num_stages_flush=num_stages_flush,
            nk_flush=nk_flush,
            launch_mode=launch_mode,
            dot_precision=dot_precision,
        )
        if try_dispatch("gdn_replayssm_spec_decode", args):
            return out
        return shared.gdn_replayssm_spec_decode(**args)

    @staticmethod
    def commit_spec(
        write_pos,
        cache_base,
        is_flush,
        num_accepted,
        replay_indices,
        state_batch_indices,
        max_cache_len,
        max_spec_len,
        fold_every_commit=False,
        cache_buf_len=None,
        null_block_id=0,
    ):
        if max_spec_len is None and not fold_every_commit:
            raise ValueError("the lazy fold needs max_spec_len for its early flush")
        args = dict(
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=is_flush,
            num_accepted=num_accepted,
            replay_indices=replay_indices,
            state_batch_indices=state_batch_indices,
            max_cache_len=max_cache_len,
            max_spec_len=max_spec_len,
            fold_every_commit=fold_every_commit,
            cache_buf_len=cache_buf_len,
            null_block_id=null_block_id,
        )
        if not try_dispatch("commit_gdn_replayssm_spec", args):
            shared.commit_gdn_replayssm_spec(**args)

    @staticmethod
    def commit_circular(
        *,
        checkpoint_state,
        d_cache,
        k_cache,
        g_cache,
        d_residual_cache,
        k_residual_cache,
        state_batch_indices,
        replay_indices,
        write_pos,
        cache_base,
        is_flush,
        accept_lens,
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        null_block_id=-1,
    ):
        args = dict(
            checkpoint_state=checkpoint_state,
            d_cache=d_cache,
            k_cache=k_cache,
            g_cache=g_cache,
            d_residual_cache=d_residual_cache,
            k_residual_cache=k_residual_cache,
            state_batch_indices=state_batch_indices,
            replay_indices=replay_indices,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=is_flush,
            accept_lens=accept_lens,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            null_block_id=null_block_id,
        )
        if not try_dispatch("commit_gdn_replayssm_circular", args):
            shared.commit_gdn_replayssm_circular(**args)

    @staticmethod
    def commit_after_verify(
        *,
        spec_state,
        write_pos,
        cache_base,
        is_flush,
        state_batch_indices,
        replay_indices,
        accept_lens,
        last_correct_step_indices,
        fold_every_commit,
        max_spec_len=None,
        mamba_track_indices=None,
        mamba_steps_to_track=None,
        src_indices_raw=None,
        null_block_id=-1,
    ):
        args = dict(
            spec_state=spec_state,
            write_pos=write_pos,
            cache_base=cache_base,
            is_flush=is_flush,
            state_batch_indices=state_batch_indices,
            replay_indices=replay_indices,
            accept_lens=accept_lens,
            last_correct_step_indices=last_correct_step_indices,
            fold_every_commit=fold_every_commit,
            max_spec_len=max_spec_len,
            mamba_track_indices=mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            src_indices_raw=src_indices_raw,
            null_block_id=null_block_id,
        )
        if not try_dispatch("commit_gdn_replayssm_after_verify", args):
            shared.commit_gdn_replayssm_after_verify(**args)
