from __future__ import annotations

import logging
from typing import TYPE_CHECKING, Any, Callable, Optional

import torch

from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    with_draft_labels,
)
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.pool_patcher.utils import wrap_method
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool, MHATokenToKVPoolFP4
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    Phase,
    check_cuda_graph_backend,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_disagg,
    get_parallel,
    get_spec,
)
from sglang.srt.utils import is_hip

if TYPE_CHECKING:
    from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
    from sglang.srt.model_executor.model_runner import ModelRunner

logger = logging.getLogger(__name__)


def torch_reference_conflicts_with_decode_graph(device: torch.device) -> bool:
    """Whether ``device`` would capture a decode graph over the canary torch reference.

    install_canary runs before capture, and the reference does host work and D2H, so its
    launches never land in the graph and every replayed decode verifies clean.
    """
    # An unpublished cuda_graph_config reads as "not disabled" here, so this refuses rather
    # than waves through: a startup error beats a canary that reports clean forever.
    return (
        use_torch_reference(device)
        and current_platform.capabilities.graph_capture
        and not check_cuda_graph_backend(Phase.DECODE, Backend.DISABLED)
    )


def install_canary(
    *,
    model_runner: ModelRunner,
    token_oracle_manager: Optional[TokenOracleManager] = None,
) -> Optional[CanaryManager]:
    config = CanaryConfig.from_env()
    if config.mode is CanaryMode.NONE:
        return None
    if not model_runner.owns_kv_pool:
        return None

    # Only these layouts have full canary coverage here. Match exact types
    # because MXFP8 also inherits from MHA.
    pool = model_runner.token_to_kv_pool
    if type(pool) not in (
        MHATokenToKVPool,
        MHATokenToKVPoolFP4,
        SWAKVPool,
    ):
        raise NotImplementedError(
            f"kv-canary does not support {type(pool).__name__}. Run without --kv-canary."
        )

    assert not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE), (
        "kv-canary: piecewise cuda graph is not supported by the current "
        "SingleForwardManager design; set --cuda-graph-backend-prefill=disabled "
        "(or =breakable) when canary is enabled"
    )

    perturb_config = PerturbConfig.from_env()
    device = torch.device(model_runner.device)
    if is_hip():
        raise ValueError("kv-canary: ROCm is unsupported, including AITER and Triton")
    if device.type != "cuda":
        raise ValueError(f"kv-canary: {device.type} has no supported canary kernel")
    if torch_reference_conflicts_with_decode_graph(device):
        raise ValueError(
            f"kv-canary: {device.type} has no canary CUDA kernels and its torch reference "
            "cannot be graph-captured; pass --disable-decode-cuda-graph --disable-prefill-cuda-graph (or "
            "--cuda-graph-backend-decode=disabled) when canary is enabled"
        )
    # EAGLE draft worker pools rotate input_ids so slot ``p`` stores K/V for the token at position ``p+1``;
    # multi-layer EAGLE's step k runner rotates them k + 1 times. Target pools have no such shift.
    # The exact verifier applies this shift within the lane’s packed history.
    draft_step = model_runner.draft_model_idx or 0
    kv_token_id_vs_position_offset = (
        1 + draft_step if model_runner.is_draft_worker else 0
    )
    storage = StaticCanaryStorage.attach(
        pool=pool,
        config=config,
        device=device,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    bands = storage.bands()
    allocator = model_runner.token_to_kv_pool_allocator
    entries = label_state_entries(
        bands, page_size=model_runner.page_size, hash_mode=config.real_kv_hash_mode
    )
    pd_storage = kv_storage_of(model_runner.req_to_token_pool, allocator)
    if not model_runner.is_draft_worker:
        pd_storage.bind_label_entries(entries)
    elif get_disagg().disaggregation_mode != "null":
        # Under PD a draft's labels join its target's entries: it shares the
        # target's request table and allocator, and the target installs
        # first. Elsewhere they never travel, so a draft window band (a
        # MiMo-V2 MTP step's) is not refused.
        pd_storage.bind_label_entries(
            with_draft_labels(pd_storage.label_entries(), entries)
        )
    swa_allocator = allocator if allocator.has_window_pool else None
    launch_capacities = CanaryLaunchCapacities.from_args(
        req_to_token_pool_size=model_runner.req_to_token_pool.size,
        max_seq_len_per_req=model_runner.req_to_token_pool.row_width,
        pool_slot_count=model_runner.max_total_num_tokens,
    )
    swa_window_size = model_runner.sliding_window_size or 0
    speculative_num_steps = int(get_spec().speculative_num_steps or 1)
    runner_label = _runner_label(model_runner)
    manager = CanaryManager(
        backend_provider=lambda: model_runner.attn_backend,
        config=config,
        perturb_config=perturb_config,
        bands=bands,
        device=device,
        req_to_token_pool=model_runner.req_to_token_pool,
        launch_capacities=launch_capacities,
        swa_window_size=swa_window_size,
        token_oracle_manager=token_oracle_manager,
        swa_allocator=swa_allocator,
        speculative_num_steps=speculative_num_steps,
        is_eagle_draft_decode=model_runner.is_draft_worker,
        runner_label=runner_label,
    )

    _attach_to_model_runner(model_runner=model_runner, manager=manager)

    # Single-line summary of every knob that controls canary behavior at boot time.
    # Disaggregation mode is included so PD logs are unambiguous about which side this is.
    logger.info(
        "install_canary: runner=%s disaggregation_mode=%s config=%s perturb_config=%s "
        "launch_capacities=%s n_bands=%d band_kinds=%s "
        "swa_window_size=%d speculative_num_steps=%d",
        runner_label,
        get_disagg().disaggregation_mode,
        manager.config,
        perturb_config,
        launch_capacities,
        len(bands),
        [band.kind.name for band in bands],
        swa_window_size,
        speculative_num_steps,
    )
    return manager


def _runner_label(model_runner: ModelRunner) -> str:
    if not model_runner.is_draft_worker:
        return "target"
    if model_runner.draft_model_idx is None:
        return "draft"
    return f"draft_step_{model_runner.draft_model_idx}"


def _attach_to_model_runner(
    *, model_runner: ModelRunner, manager: CanaryManager
) -> None:
    def _with_canary_bracketing(original: Callable, *args: Any, **kwargs: Any) -> Any:
        with manager.model_forward_bracket_scope() as should_bracket:
            if not should_bracket:
                # Nested model.forward calls share the active SingleForwardManager.
                # Only the outermost call may run kv-canary pre/post ops; otherwise
                # the phase checker sees a second pre-op before the first post-op.
                return original(*args, **kwargs)

            forward_batch = _extract_forward_batch(args, kwargs)
            assert forward_batch is not None, (
                "kv-canary: patched model.forward called without a ForwardBatch"
            )

            canary_pre_ops_output = manager.pre_ops_maybe_inside_graph(forward_batch)
            output = original(*args, **kwargs)
            manager.post_ops_maybe_inside_graph(forward_batch, canary_pre_ops_output)
            return output

    wrap_method(model_runner.model, "forward", wrapper=_with_canary_bracketing)
    if get_parallel().enable_prefill_cp:
        # CP prefill calls the transformer body directly, bypassing the outer
        # model.forward. Decode still enters through the outer model; the shared
        # bracket scope prevents the body from running a second pair of hooks.
        wrap_method(
            model_runner.model.model, "forward", wrapper=_with_canary_bracketing
        )


def _extract_forward_batch(args, kwargs) -> Optional[ForwardBatch]:
    if "forward_batch" in kwargs and isinstance(kwargs["forward_batch"], ForwardBatch):
        return kwargs["forward_batch"]
    for arg in args:
        if isinstance(arg, ForwardBatch):
            return arg
    return None
