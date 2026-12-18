from __future__ import annotations

import dataclasses
import logging
from typing import TYPE_CHECKING, Any, Callable, Iterable, Optional

import torch

from sglang.kernels.ops.kv_canary._dispatch import use_torch_reference
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.gate import (
    CanaryGateConfig,
    refuse_unsupported_at_install,
    role_switch_refusal,
)
from sglang.srt.kv_canary.pd_labels import (
    label_state_entries,
    label_wire_key,
    with_draft_labels,
)
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.pool_patcher.utils import wrap_method
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.static import StaticCanaryStorage
from sglang.srt.mem_cache.static_kv_storage import kv_storage_of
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


def refuse_role_switch(
    *, model_runners: Iterable[ModelRunner], new_role: str
) -> Optional[str]:
    """Why the canary cannot keep checking these runners' pools after a live
    PD role switch to ``new_role``, or None. Asked before the switch tears
    anything down, so a refusal leaves the old role serving."""
    for runner in model_runners:
        if (manager := runner.canary_manager) is None:
            continue
        refusal = role_switch_refusal(
            pool=runner.token_to_kv_pool, canary=manager.config, new_role=new_role
        )
        if refusal is not None:
            return refusal
    return None


def install_canary(
    *,
    model_runner: ModelRunner,
    token_oracle_manager: Optional[TokenOracleManager] = None,
) -> Optional[CanaryManager]:
    config = CanaryConfig.from_env()
    if config.mode is CanaryMode.NONE:
        return None

    refuse_unsupported_at_install(
        pool=model_runner.token_to_kv_pool,
        config=CanaryGateConfig.from_runtime(canary=config),
    )
    assert not check_cuda_graph_backend(Phase.PREFILL, Backend.TC_PIECEWISE), (
        "kv-canary: piecewise cuda graph is not supported by the current "
        "SingleForwardManager design; set --cuda-graph-backend-prefill=disabled "
        "(or =breakable) when canary is enabled"
    )

    perturb_config = PerturbConfig.from_env()
    device = torch.device(model_runner.device)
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
    if draft_step > 0 and config.enable_write_input_assert:
        # Step k > 0 writes the last k rows of each window from its own guesses,
        # which no later forward writes again; its labels record them unknown
        # (draft_guesses), so only they skip the token check. The write-input
        # oracle compares the ids those labels replace: under it, such a step
        # checks no row's token.
        config = dataclasses.replace(config, enable_verify_token_assert=False)
    storage = StaticCanaryStorage.attach(
        pool=model_runner.token_to_kv_pool,
        config=config,
        device=device,
        kv_token_id_vs_position_offset=kv_token_id_vs_position_offset,
    )
    bands = storage.bands()
    allocator = model_runner.token_to_kv_pool_allocator
    if storage.carriage().pd:
        entries = label_state_entries(
            bands, page_size=model_runner.page_size, wire_key=label_wire_key(config)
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
        config,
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
    _patch_model_forward(model_runner=model_runner, manager=manager)
    # A decode graph runs its capture-head hooks ahead of its in-graph read-done
    # marker; the patched forward's head then finds the forward resolved.
    model_runner.capture_head_hooks.insert(0, manager.capture_head_hook)


def _patch_model_forward(*, model_runner: ModelRunner, manager: CanaryManager) -> None:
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
