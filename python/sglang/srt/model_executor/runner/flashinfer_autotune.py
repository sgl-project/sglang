# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
from __future__ import annotations

import contextlib
import datetime
import hashlib
import logging
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Callable, Optional

import torch

from sglang.srt.configs.model_execution import target_model_quantization
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_eager_max_batch_size
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_lora,
    get_model,
    get_parallel,
    get_platform,
    get_resources,
    get_schedule,
    max_prefill_buffer_tokens,
    max_speculative_num_draft_tokens,
)
from sglang.srt.utils import empty_context, log_info_on_rank0
from sglang.srt.utils.foundry_adapter import get_foundry_adapter

if TYPE_CHECKING:
    from sglang.srt.distributed.parallel_state import GroupCoordinator
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.base_runner import BaseRunner
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

logger = logging.getLogger(__name__)

FLASHINFER_AUTOTUNE_WORKAROUND_SKIPS = frozenset()


def get_flashinfer_autotune_skip_ops() -> set[str]:
    skip_ops = set(get_exec().kernel.flashinfer_autotune_skip_ops or ())
    skip_ops.update(FLASHINFER_AUTOTUNE_WORKAROUND_SKIPS)
    if get_exec().moe.moe_runner_backend == "flashinfer_prims_ts":
        from sglang.srt.layers.moe.moe_runner.flashinfer_prims_ts_plans import (
            prims_ts_autotune_skip_ops,
        )

        skip_ops.update(prims_ts_autotune_skip_ops())
    return skip_ops


def _serves_block_fp8_as_mxfp8_on_flashinfer(model_runner: ModelRunner) -> bool:
    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod

    for module in model_runner.model.modules():
        method = getattr(module, "quant_method", None)
        if (
            isinstance(method, Fp8LinearMethod)
            and method.block_fp8_as_mxfp8
            and module.block_fp8_mxfp8_ready
            and (
                method.mxfp8_dense_backend.is_flashinfer_cutedsl()
                or method.mxfp8_dense_backend.is_flashinfer_cutlass()
            )
        ):
            return True
    return False


def is_solo_elastic_ep_joiner_warmup(model_runner: ModelRunner) -> bool:
    """A joiner not deferred to cohort recapture warms up alone; a dummy forward would hang in NIXL connect_ranks."""
    return bool(
        get_exec().moe.is_ep_offset_joiner
        and not model_runner._joiner_ready_is_deferred()
    )


def maybe_load_flashinfer_autotune_cache(model_runner: ModelRunner) -> bool:
    """Load persisted per-rank FlashInfer tactics without running a warmup forward."""
    mr = model_runner
    if (
        not envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.get()
        or not _supports_flashinfer_autotune(
            mr, for_speculative_draft=mr.is_draft_worker
        )
    ):
        return False

    # Skip TP agreement: tactics affect only numerics, and deterministic inference is excluded above.
    cache_path = flashinfer_autotune_cache_path(mr, create_dir=False)
    loaded = False
    level = logging.INFO
    if cache_path.is_file():
        from flashinfer.autotuner import AutoTuner

        try:
            loaded = AutoTuner.get().load_configs(str(cache_path)) is not False
            reason = (
                "loaded cached tactics"
                if loaded
                else "cached tactics did not match; serving with defaults"
            )
        except (OSError, ValueError) as exc:
            level = logging.WARNING
            reason = f"failed to load cached tactics ({exc}); serving with defaults"
    else:
        reason = "no cached tactics; serving with defaults"

    logger.log(
        level,
        "Skipping FlashInfer autotune warmup forward on elastic-EP joiner (%s): %s.",
        cache_path,
        reason,
    )
    return loaded


def should_run_flashinfer_autotune(
    model_runner: ModelRunner, *, for_speculative_draft: bool = False
) -> bool:
    """Check if flashinfer autotune should be run."""
    if is_solo_elastic_ep_joiner_warmup(model_runner):
        return False
    return _supports_flashinfer_autotune(
        model_runner, for_speculative_draft=for_speculative_draft
    )


def _supports_flashinfer_autotune(
    model_runner: ModelRunner, *, for_speculative_draft: bool
) -> bool:
    mr = model_runner
    if mr.device != "cuda":
        return False
    if get_parallel().enable_kv_cache_sharding:
        # The generic dummy uses decode-shaped metadata and physical page zero.
        # Sharded P pools only implement logical-page extend; warm them through
        # real extend batches until the dummy owns a rotation-aware allocation.
        return False
    if get_exec().kernel.disable_flashinfer_autotune:
        return False
    if get_exec().deterministic.enable_deterministic_inference:
        # Tuned configs are per problem shape, so the reduction order would follow
        # the batch shape.
        return False
    return _kernels_take_flashinfer_tactics(
        mr, for_speculative_draft=for_speculative_draft
    )


def should_run_flashinfer_tuning_pass(
    model_runner: ModelRunner, *, for_speculative_draft: bool = False
) -> bool:
    # Graph persistence never tunes: a pass would allocate inside the recorded layout.
    return not get_foundry_adapter().enabled and should_run_flashinfer_autotune(
        model_runner, for_speculative_draft=for_speculative_draft
    )


def _kernels_take_flashinfer_tactics(
    model_runner: ModelRunner, *, for_speculative_draft: bool
) -> bool:
    mr = model_runner
    if for_speculative_draft:
        entry = mr.execution_config if mr.is_draft_worker else None
        if entry is not None and entry.moe_backends is not None:
            backend_str = entry.moe_backends.runner_backend.value
            a2a_backend_str = entry.moe_backends.a2a_backend.value
        else:
            from sglang.srt.configs.model_execution import draft_moe_backend_names

            backend_str, a2a_backend_str = draft_moe_backend_names()
    else:
        backend_str = get_exec().moe.moe_runner_backend
        a2a_backend_str = get_exec().moe.moe_a2a_backend

    # Autotune can run before the MoE backend globals are initialized, so read
    # the configured backends -- the draft's resolved entry or the target
    # leaves (`get_exec().moe`) above. CuteDSL v1 bypasses MoeRunner, and its
    # dummy dispatch can exceed DeepEP low-latency's token limit.
    if backend_str == "flashinfer_cutedsl" and a2a_backend_str == "deepep":
        return False

    # TODO smor- support other cases for flashinfer autotune, such as, mamba backend

    moe_needs_autotune = backend_str in [
        "flashinfer_trtllm",
        "flashinfer_trtllm_routed",
        "flashinfer_mxfp4",
        "flashinfer_cutedsl",
        "flashinfer_cutlass",
        "flashinfer_megamoe",
        "flashinfer_prims_ts",
    ]

    from sglang.srt.layers.quantization.fp4_utils import (
        get_fp4_gemm_runner_backend,
    )

    model_quantization = mr.model_config.quantization
    model_uses_fp4 = model_quantization in (
        "modelopt_fp4",
        "modelopt_mixed",
    )
    fp4_gemm_needs_autotune = model_uses_fp4 and (
        get_fp4_gemm_runner_backend().is_flashinfer_cutlass()
        or get_fp4_gemm_runner_backend().is_flashinfer_cutedsl()
    )

    from sglang.srt.layers.quantization.fp8_utils import (
        flashinfer_per_tensor_fp8_supported,
        resolve_mxfp8_dense_gemm_backend,
    )

    if model_quantization in ("mxfp8", "minimax_m3_nvfp4", "mistral5_mx"):
        fp8_gemm_needs_autotune = resolve_mxfp8_dense_gemm_backend().is_flashinfer()
    elif model_quantization in ("modelopt", "modelopt_fp8", "modelopt_mixed"):
        fp8_gemm_needs_autotune = flashinfer_per_tensor_fp8_supported()
    else:
        fp8_gemm_needs_autotune = _serves_block_fp8_as_mxfp8_on_flashinfer(mr)

    from sglang.srt.layers.quantization.unquant import bf16_gemm_needs_autotune

    if not (
        moe_needs_autotune
        or fp4_gemm_needs_autotune
        or fp8_gemm_needs_autotune
        or bf16_gemm_needs_autotune()
    ):
        return False

    if torch.cuda.get_device_capability()[0] < 9:
        return False

    if mr.spec_algorithm.is_speculative():
        return mr.is_draft_worker if for_speculative_draft else not mr.is_draft_worker

    return True


def flashinfer_tactics_cache_for_persistence(
    model_runner: ModelRunner,
) -> Optional[str]:
    """Tactics Foundry SAVE reads: the managed store root or this rank's JSON file;
    None without persistence or tuned kernels."""
    mr = model_runner
    foundry = get_foundry_adapter()
    if not foundry.enabled or not should_run_flashinfer_autotune(
        mr, for_speculative_draft=mr.is_draft_worker
    ):
        return None
    if foundry.mode == "save" and not envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.get():
        # SAVE never tunes: it captures with tactics an earlier start stored, and
        # with reuse off every start has a store of its own. LOAD restores graphs
        # that already hold their kernels, so it stays as it is.
        foundry.deactivate(
            step="FlashInfer tactics",
            reason="SAVE needs the FlashInfer tactics an earlier start stored, and "
            "SGLANG_FLASHINFER_AUTOTUNE_CACHE=0 gives every start a fresh store; "
            "set SGLANG_FLASHINFER_AUTOTUNE_CACHE=1",
        )
        return None
    root = _process_managed_cache_root(mr)
    return str(flashinfer_autotune_cache_path(mr) if root is None else root)


def _autotune_cache_key(
    *,
    dtype: str | torch.dtype,
    config_class: Optional[str] = None,
    extra_parts: tuple[str, ...] = (),
) -> str:
    parallel = get_parallel()
    parts = [
        str(get_model().model_path),
        str(dtype),
        # The served model's method: a draft adds its own via extra_parts.
        str(target_model_quantization()),
        str(get_exec().moe.moe_runner_backend),
        str(parallel.tp_size),
        str(parallel.pp_size),
        str(parallel.attn_dp_size),
        str(parallel.moe_ep_size),
    ]
    if config_class is not None:
        parts.append(config_class)
    # Retune caches created before FlashInfer's default tactic joined the race.
    parts.append("candidate_selection=v2_default")
    parts.append("dummy_tokens=varied")
    # A different skip policy must not reuse previously tuned tactics.
    parts.append("skip_ops=" + ",".join(sorted(get_flashinfer_autotune_skip_ops())))
    disagg_mode = get_disagg().disaggregation_mode
    if disagg_mode != "null":
        # Omit "null" to keep non-PD cache keys stable.
        parts.append(f"disaggregation_mode={disagg_mode}")
    parts.extend(extra_parts)
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def flashinfer_autotune_cache_path(
    model_runner: ModelRunner, *, create_dir: bool = True
) -> Path:
    import flashinfer

    mr = model_runner
    major, minor = torch.cuda.get_device_capability(mr.device)
    arch = f"sm{major}{minor}"
    flashinfer_version = getattr(flashinfer, "__version__", "unknown")

    extra_parts = (
        (f"draft_quant={mr.model_config.quantization}",) if mr.is_draft_worker else ()
    )
    cache_key = _autotune_cache_key(
        dtype=mr.dtype,
        config_class=mr.model_config.hf_config.__class__.__name__,
        extra_parts=extra_parts,
    )
    cache_dir = (
        Path(envs.SGLANG_CACHE_DIR.get())
        / "flashinfer"
        / "autotune"
        / flashinfer_version
        / arch
        / cache_key
    )
    if create_dir:
        cache_dir.mkdir(parents=True, exist_ok=True)
    rank_key = _rank_key()
    if (
        get_exec().moe.moe_runner_backend == "flashinfer_megamoe"
        and not mr.is_draft_worker
    ):
        from sglang.srt.platforms import current_platform

        # Ordinary FlashInfer tactics use best-effort merging, but MegaMoE's
        # namespaced records currently require one writer per file. Follow the
        # P2P cache's device isolation, using physical UUIDs for stable identity
        # across CUDA index remapping and restarts. Engines sharing physical GPUs
        # must use separate SGLANG_CACHE_DIRs.
        rank_key += f"_gpu{current_platform.get_device_uuid(mr.gpu_id)}"
    return cache_dir / f"{rank_key}.json"


def _rank_key() -> str:
    """This rank's place in the deployment, naming its cache file or store."""
    parallel = get_parallel()
    return f"rank_tp{parallel.tp_rank}_pp{parallel.pp_rank}_dp{parallel.dp_rank or 0}"


# FlashInfer's managed store is selected only where its lifecycle was validated
# end to end: SM90, SM100-family, SM110 and SM120-family GPUs. Below SM90 nothing
# autotunes. On SM110 / SM12x the multi-rank layouts are validated on SM9x / SM10x.
_MANAGED_AUTOTUNE_CACHE_SM_MAJORS = (9, 10, 11, 12)


def uses_flashinfer_managed_autotune_cache() -> bool:
    """Whether the parallel layout in scope keeps its tactics in the managed store.
    Runners ask through ``_process_managed_cache_root``, where the target's answer
    holds for its draft too."""
    # Multi-rank only on the layouts validated so far; elastic EP capacity counts as ranks.
    if get_parallel().max_world_size > 1 and not _managed_cache_covers_multi_rank():
        return False
    platform = get_platform()
    return (
        platform.has_flashinfer
        and platform.device_capability[0] in _MANAGED_AUTOTUNE_CACHE_SM_MAJORS
    )


def _managed_cache_covers_multi_rank() -> bool:
    """Fixed TP / EP on one node or several, with or without DP replicas, DP
    attention or pipeline stages. Elastic EP keeps the per-rank JSON cache.

    Across nodes each rank still keeps its own store, named by its global rank, and
    no rank reads another's, so a node-local ``SGLANG_CACHE_DIR`` works. Each
    pipeline stage tunes its own layers over its own TP group, into per-rank stores
    named by its pp rank; a draft on the last stage tunes into that stage's store."""
    parallel = get_parallel()
    return (
        not parallel.max_ep_size
        and not parallel.ep_join_rank_offset
        and get_exec().moe.elastic_ep_backend is None
    )


def flashinfer_managed_autotune_cache_root() -> Path:
    """This rank's store in the parallel layout in scope. Runners attach and tune
    through ``_process_managed_cache_root``, which a draft's narrower scope can't
    change."""
    # FlashInfer keys its version and the GPU below the root. A single
    # rank adds no rank, so data-parallel replicas share one store; each
    # rank of a multi-rank deployment gets its own (below).
    cache_key = _autotune_cache_key(dtype=get_model().dtype)
    root = (
        Path(envs.SGLANG_CACHE_DIR.get()).expanduser()
        / "flashinfer"
        / "autotune"
        / "managed"
        / cache_key
    )
    if not envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.get():
        # Reuse off tunes into a store no earlier run wrote, kept beside the
        # canonical one (which it leaves untouched) for inspection.
        return root / "runs" / f"{_rank_key()}.{_autotune_run_id()}"
    # One writer per store, as with the per-rank JSON files: the ranks agree on
    # every winner while tuning, and no other rank overwrites it afterwards.
    if get_parallel().max_world_size > 1:
        root /= _rank_key()
    return root


def _autotune_run_id() -> str:
    """This process's run, drawn once: every root it computes must name one store."""
    resources = get_resources()
    if resources.flashinfer_autotune_run_id is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        resources.flashinfer_autotune_run_id = f"{timestamp}.{uuid.uuid4().hex}"
    return resources.flashinfer_autotune_run_id


def _process_managed_cache_root(
    model_runner: ModelRunner, *, refresh: bool = False
) -> Optional[Path]:
    """The one store this process tunes into and serves from; None keeps the
    per-rank JSON cache.

    The target decides when attaching and its draft follows; later lookups
    (capture, persistence, live PD role switches) keep that root so they stay
    aligned with FlashInfer's attached store. A draft runs in a narrower layout
    (``patch_tensor_parallel_group`` under DP attention or attention CP,
    ``draft_pp_context`` under pipeline stages), whose widths and ranks name
    another store, or admit the store where the target keeps the JSON cache.
    Attaching a second store replaces the first for every later lookup in the
    process.
    """
    resources = get_resources()
    if resources.flashinfer_autotune_root is None or (
        refresh and not model_runner.is_draft_worker
    ):
        resources.flashinfer_autotune_root = (
            flashinfer_managed_autotune_cache_root()
            if uses_flashinfer_managed_autotune_cache()
            else False
        )
    return resources.flashinfer_autotune_root or None


def attach_flashinfer_managed_autotune_cache(model_runner: ModelRunner) -> None:
    """Attach before anything tunes; serving reads only the attached store."""
    mr = model_runner
    # First, so a target decides for the process even when it attaches nothing:
    # its draft then follows it, and never a target of an earlier engine.
    root = _process_managed_cache_root(mr, refresh=True)
    if root is None:
        return
    # Else the store would serve tuned tactics to a process that declines them.
    if not (
        should_run_flashinfer_autotune(mr)
        or should_run_flashinfer_autotune(mr, for_speculative_draft=True)
    ):
        return
    from flashinfer import autotune_v2

    # Replay mode tunes nothing; the process scope leaves the store attached,
    # and attaching the root a process already has is a no-op.
    with autotune_v2(mode="replay", cache_root=root):
        pass


def uses_flashinfer_capture_replay(runner: DecodeCudaGraphRunner) -> bool:
    """Whether this runner's decode capture must be served entirely by the store."""
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    mr = runner.model_runner
    # Draft runners subclass the decode runner without its full field set, so they
    # are ruled out before any runner field is read.
    # FlashInfer's strict replay is single-rank only: on a miss one rank would tune
    # while the others capture. Checked here, not inherited from the store's scope.
    # Foundry captures or restores each shape itself; a restored graph looks nothing up.
    return (
        not mr.is_draft_worker
        and get_parallel().max_world_size == 1
        and uses_flashinfer_managed_autotune_cache()
        and not get_foundry_adapter().enabled
        and isinstance(runner.backend, FullCudaGraphBackend)
        and runner.capture_forward_mode == ForwardMode.DECODE
        and not runner.enable_torch_compile
        and not get_exec().overlap.enable_two_batch_overlap
        and not get_lora().enable_lora
        and should_run_flashinfer_autotune(mr)
    )


@contextlib.contextmanager
def _managed_autotune_v2(**kwargs):
    from flashinfer import autotune_v2
    from flashinfer.autotuner import autotune

    # Strict replay checks the winner's profiling policy. Use the same replay
    # count for lookups and for tuning misses, leaving tuning mode to v2.
    replays = envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.get()
    policy = (
        autotune(False, cuda_graph_profile_replays=replays)
        if replays is not None
        else contextlib.nullcontext()
    )
    with policy, autotune_v2(**kwargs) as report:
        yield report


def capture_with_flashinfer_replay(
    runner: DecodeCudaGraphRunner,
    capture: Callable[[], None],
    forward_fn: Callable[[], object],
    post_warmup_hook: Optional[Callable[[], None]],
) -> None:
    """Capture one decode shape from stored tactics, tuning any it lacks first."""
    if not uses_flashinfer_capture_replay(runner):
        persisting = get_foundry_adapter().enabled
        capture()
        if persisting and uses_flashinfer_capture_replay(runner):
            # Foundry SAVE fell back and captured this shape with the default tactic;
            # tune it so that the next SAVE finds it.
            _tune_decode_shape(
                store=_capture_store(runner.model_runner),
                forward_fn=forward_fn,
                post_warmup_hook=post_warmup_hook,
            )
        return

    store = _capture_store(runner.model_runner)
    miss = _capture_strictly(store, capture)
    if miss is None:
        return
    logger.info("FlashInfer autotune: %s; tuning this decode shape.", miss)
    # The miss raised in an eager warmup or in capture, neither of which kept a graph.
    _tune_decode_shape(
        store=store, forward_fn=forward_fn, post_warmup_hook=post_warmup_hook
    )
    miss = _capture_strictly(store, capture)
    if miss is None:
        return
    # A bug, not an expected state; capture as without this check rather than fail.
    logger.warning(
        "FlashInfer autotune: %s even after tuning this decode shape; "
        "capturing it with the default tactic.",
        miss,
    )
    capture()


def _capture_store(model_runner: ModelRunner) -> dict:
    # The process's own store, selected for the capture contexts only.
    return dict(
        cache_root=_process_managed_cache_root(model_runner),
        cache_scope="context",
        skip_ops=get_flashinfer_autotune_skip_ops(),
    )


def _tune_decode_shape(
    *,
    store: dict,
    forward_fn: Callable[[], object],
    post_warmup_hook: Optional[Callable[[], None]],
) -> None:
    try:
        with _managed_autotune_v2(mode="tune", **store):
            forward_fn()
    finally:
        if post_warmup_hook is not None:
            post_warmup_hook()


def _capture_strictly(
    store: dict, capture: Callable[[], None]
) -> Optional[RuntimeError]:
    """Capture under strict replay; return FlashInfer's miss error instead of raising it."""
    report = None
    try:
        with _managed_autotune_v2(mode="replay", strict_replay=True, **store) as report:
            capture()
    except RuntimeError as exc:
        if report is None or not report.misses:
            raise
        return exc
    return None


def _autotune_tactic_sync_group(
    tp_group: GroupCoordinator,
) -> Optional[torch.distributed.ProcessGroup]:
    """CPU group over the ranks that must agree on the tuned tactics.

    Per-rank timing noise alone makes each rank's ``argmin`` pick a different
    tactic for the same shape. FlashInfer all-reduces the timings over this
    group so every rank minimizes over the same numbers. TP is the scope: those
    ranks run the same dummy forward, and PP stages are already separate groups.
    """
    if tp_group.world_size <= 1:
        return None
    # The CPU group keeps the reduction of these scalars off the profiled stream.
    return tp_group.cpu_group


@contextlib.contextmanager
def _autotune_process_group(group: Optional[torch.distributed.ProcessGroup]):
    """Set FlashInfer's timing-reduction group, restoring the previous one after."""
    from flashinfer.autotuner import (
        get_autotune_process_group,
        set_autotune_process_group,
    )

    previous = get_autotune_process_group()
    set_autotune_process_group(group)
    try:
        yield
    finally:
        set_autotune_process_group(previous)


@contextlib.contextmanager
def _profile_captures_on_current_stream():
    """Profiles captured while tuning use the current stream, not a pool stream.

    The first ``torch.cuda.graph()`` without a stream draws a pool stream for its
    class-wide capture stream. Only a launch that tunes (a cold tactic cache) captures
    here, so it would draw that stream earlier than a launch served from the cache, and
    every pool stream drawn afterwards would land on another slot and hardware queue.
    """
    graph_cls = torch.cuda.graph
    if graph_cls.default_capture_stream is not None:
        yield
        return
    graph_cls.default_capture_stream = torch.cuda.current_stream()
    try:
        yield
    finally:
        graph_cls.default_capture_stream = None


@contextlib.contextmanager
def flashinfer_autotune_context(model_runner: ModelRunner, *, run_lm_head: bool):
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils
    from sglang.srt.layers.logits_processor import autotune_dummy_run_mode

    mr = model_runner
    root = _process_managed_cache_root(mr)
    if root is not None:
        tuning = _managed_cache_autotune(root)
    else:
        tuning = _json_cache_autotune(mr)

    t0 = time.perf_counter()
    device_module = torch.get_device_module(mr.device)
    # Run warmup on the non-default stream to avoid NCCL 2.29+ cudaMemcpyBatchAsync
    # calls on default stream (unsupported by CUDA) when --enable-symm-mem is used.
    mr.forward_stream.wait_stream(device_module.current_stream())
    with (
        device_module.stream(mr.forward_stream),
        tuning,
        _megamoe_autotune(mr, managed=root is not None),
        autotune_dummy_run_mode(run_lm_head=run_lm_head),
        _profile_captures_on_current_stream(),
        compile_utils.track_deep_gemm_compile_time() as dg_stats,
    ):
        yield
    device_module.current_stream().wait_stream(mr.forward_stream)
    elapsed = time.perf_counter() - t0
    if dg_stats.num_compiled_groups > 0:
        logger.info(
            "FlashInfer autotune completed in %.2fs "
            "(DeepGEMM JIT pre-compile: %.2fs across %d kernel groups).",
            elapsed,
            dg_stats.compile_time_s,
            dg_stats.num_compiled_groups,
        )
    else:
        logger.info("FlashInfer autotune completed in %.2fs.", elapsed)


def _uses_megamoe_autotune(model_runner: ModelRunner) -> bool:
    return (
        get_exec().moe.moe_runner_backend == "flashinfer_megamoe"
        and not model_runner.is_draft_worker
        and "flashinfer_megamoe" not in get_flashinfer_autotune_skip_ops()
    )


def _megamoe_autotune(model_runner: ModelRunner, *, managed: bool):
    """MegaMoE's per-capacity profiles, prepared on its first forward in a target pass.

    Each capacity is tuned once per layer geometry, on a temporary layer. Its
    knobs are kept with the tactics, in the managed store or the JSON cache,
    so a restart builds no temporary layer.
    """
    mr = model_runner
    if not _uses_megamoe_autotune(mr):
        return empty_context()
    from sglang.srt.layers.moe.flashinfer_megamoe_autotune import (
        megamoe_autotune_context,
    )

    # The chunk size is already per DP rank. Prepare one prefill profile
    # independently of the optional full-model EXTEND autotune pass.
    prefill_num_tokens = (
        max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    )
    return megamoe_autotune_context(
        decode_num_tokens=max(
            mr.max_decode_logits_rows(),
            get_eager_max_batch_size(mr.max_running_requests)
            * mr.decode_num_tokens_per_req(
                num_draft_tokens=max_speculative_num_draft_tokens()
            ),
        ),
        prefill_num_tokens=prefill_num_tokens,
        managed=managed,
    )


@contextlib.contextmanager
def _managed_cache_autotune(root: Path):
    """Tune into this rank's managed store, agreeing on winners across TP.

    Over the sync group FlashInfer reduces the timings and checks every cache
    hit, so a rank whose store misses or disagrees makes the whole group
    re-profile that entry together. The process scope keeps the store attached
    for serving after warmup; it is not reloaded, so serving keeps the winners
    the group agreed on.
    """
    sync_group = _autotune_tactic_sync_group(get_parallel().tp_group)
    if envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.get():
        logger.info("Running FlashInfer autotune with managed cache: %s", root)
    else:
        logger.info(
            "Running FlashInfer autotune (cache reuse DISABLED via "
            "SGLANG_FLASHINFER_AUTOTUNE_CACHE=0) with a fresh managed cache: %s",
            root,
        )
    with (
        _autotune_process_group(sync_group),
        _managed_autotune_v2(
            mode="tune",
            cache_root=root,
            skip_ops=get_flashinfer_autotune_skip_ops(),
        ),
    ):
        yield


@contextlib.contextmanager
def _json_cache_autotune(model_runner: ModelRunner):
    """Tune with this rank's JSON cache, loading it before and saving it after."""
    from flashinfer import autotune_v2
    from flashinfer.autotuner import AutoTuner, autotune

    mr = model_runner
    cache_path = flashinfer_autotune_cache_path(mr)
    sync_group = _autotune_tactic_sync_group(get_parallel().tp_group)
    reuse_cache = envs.SGLANG_FLASHINFER_AUTOTUNE_CACHE.get()
    if reuse_cache:
        autotune_cache = cache_path
        logger.info("Running FlashInfer autotune with cache: %s", autotune_cache)
    else:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        runs_dir = cache_path.parent / "runs"
        runs_dir.mkdir(parents=True, exist_ok=True)
        autotune_cache = runs_dir / (
            f"{cache_path.stem}.{timestamp}.{uuid.uuid4().hex}{cache_path.suffix}"
        )
        logger.info(
            "Running FlashInfer autotune (cache reuse DISABLED via "
            "SGLANG_FLASHINFER_AUTOTUNE_CACHE=0); writing fresh result to: %s",
            autotune_cache,
        )

    skip_ops = get_flashinfer_autotune_skip_ops()
    # autotune(cache=...) only saves on exit after new profiling; load and save by
    # hand so a restart that tunes nothing still writes the target's tactics here.
    tuner = AutoTuner.get()
    if not reuse_cache:
        # Reuse off must ignore file-loaded tactics, which autotune(cache=...)
        # keeps since flashinfer-ai/flashinfer#8766; clear_cache() drops tuned too.
        with tuner._lock:
            tuner._file_configs.clear()
            tuner._file_config_policies.clear()
            tuner._file_config_selections.clear()
    elif autotune_cache.is_file():
        tuner.load_configs(str(autotune_cache))
    with (
        _autotune_process_group(sync_group),
        autotune(
            True,
            cache=None if reuse_cache else str(autotune_cache),
            skip_ops=skip_ops,
            cuda_graph_profile_replays=(
                envs.SGLANG_FLASHINFER_AUTOTUNE_PROFILE_REPLAYS.get()
            ),
        ),
        autotune_v2(mode="tune", persistent_cache=False),
    ):
        yield
    if reuse_cache:
        tuner.save_configs(str(autotune_cache))


def _post_capture_kv_view_ctx(model_runner: ModelRunner):
    """Expose only backed MLA pages to decode autotuning before finalize."""
    from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool

    pool = model_runner.token_to_kv_pool
    if not (isinstance(pool, MLATokenToKVPool) and pool.post_capture_active):
        return empty_context()
    decode_max_bs = get_exec().graph.cuda_graph_config.decode.max_bs or 1
    return pool.backed_prefix_view(decode_max_bs * pool.page_size)


@contextlib.contextmanager
def autotune_dummy_run_ctx(model_runner: ModelRunner, buffers):
    """Run context of an autotune dummy forward: canary manager and varied token ids."""
    mr = model_runner
    canary_run_ctx = (
        c.with_active_single_forward_manager(0)
        if (c := mr.canary_manager) is not None
        else empty_context()
    )
    with canary_run_ctx, _post_capture_kv_view_ctx(mr):
        input_ids = buffers.input_ids
        vocab_size = mr.model_config.vocab_size
        generator = torch.Generator().manual_seed(get_parallel().attn_dp_rank)
        ids = torch.randint(
            vocab_size, input_ids.shape, generator=generator, dtype=input_ids.dtype
        )
        log_info_on_rank0(
            logger,
            f"FlashInfer autotune: dummy forward runs varied token ids in [0, {vocab_size}).",
        )
        saved = input_ids.clone()
        input_ids.copy_(ids)
        try:
            yield
        finally:
            input_ids.copy_(saved)


def _is_deep_gemm_backend(backend: object) -> bool:
    is_dg = getattr(backend, "is_deep_gemm", None)
    return bool(is_dg()) if callable(is_dg) else False


def _model_uses_deep_gemm(model_runner: ModelRunner) -> bool:
    """Whether any loaded module in ``model_runner.model`` dispatches to DeepGEMM."""
    if envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.get().lower() == "deep_gemm":
        return True
    model = getattr(model_runner, "model", None)
    modules_fn = getattr(model, "modules", None)
    if modules_fn is None:
        return False

    from sglang.srt.layers.quantization.fp8_utils import (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
        flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    deepgemm_block_fp8_fns = (
        deepgemm_w8a8_block_fp8_linear_with_fallback,
        flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
    )

    for module in modules_fn():
        if _is_deep_gemm_backend(getattr(module, "runner_backend", None)):
            return True
        if getattr(module, "deepgemm_mxfp8_input", False):
            return True
        if getattr(module, "use_deep_gemm_bmm", False):
            return True
        for owner in (
            getattr(module, "quant_method", None),
            getattr(module, "scheme", None),
        ):
            if owner is None:
                continue
            runner = getattr(owner, "runner", None)
            if _is_deep_gemm_backend(getattr(runner, "runner_backend", None)):
                return True
            if _is_deep_gemm_backend(getattr(owner, "mxfp8_dense_backend", None)):
                return True
            block_linear = getattr(owner, "w8a8_block_fp8_linear", None)
            if (
                block_linear is not None
                and getattr(block_linear, "func", block_linear)
                in deepgemm_block_fp8_fns
                and getattr(owner, "block_quant", True)
                and not getattr(owner, "use_marlin", False)
                and not (
                    getattr(owner, "block_fp8_as_mxfp8", False)
                    and getattr(module, "block_fp8_mxfp8_ready", False)
                )
            ):
                return True
    return False


def should_precompile_deep_gemm_before_autotune(model_runner: ModelRunner) -> bool:
    """Whether to finish DeepGEMM JIT pre-compile before FlashInfer autotune.

    Rank-uniform across the TP group (intentionally independent of
    ``_IS_FIRST_RANK_ON_NODE`` / ``_DO_COMPILE_ALL``) so every rank enters
    the pre-compile dummy forward and trailing barrier together.
    """
    if model_runner.device != "cuda":
        return False
    if get_foundry_adapter().enabled:
        return False
    if _uses_megamoe_autotune(model_runner):
        # MegaMoE requires its autotune context on the first forward; running
        # a pre-compile forward outside it triggers its fallback guard.
        return False
    from sglang.srt.layers import deep_gemm_wrapper
    from sglang.srt.layers.deep_gemm_wrapper import compile_utils

    if not (
        deep_gemm_wrapper.ENABLE_JIT_DEEPGEMM
        and compile_utils.is_jit_deepgemm_precompile_enabled()
    ):
        return False
    return _model_uses_deep_gemm(model_runner)


def _precompile_deep_gemm_before_autotune(
    model_runner: ModelRunner,
    forward_fn: Callable[[], None],
    *,
    run_lm_head: bool,
) -> None:
    """Finish DeepGEMM JIT pre-compile outside FlashInfer's autotune window.

    Runs one dummy forward with FlashInfer autotuning disabled so compiling
    ranks finish DeepGEMM pre-compile and all TP ranks synchronize before any
    rank enters FlashInfer's tuning/timing window.
    """
    from flashinfer.autotuner import autotune

    from sglang.srt.layers.deep_gemm_wrapper import compile_utils
    from sglang.srt.layers.logits_processor import autotune_dummy_run_mode

    mr = model_runner
    device_module = torch.get_device_module(mr.device)
    t0 = time.perf_counter()
    log_info_on_rank0(
        logger,
        "Running DeepGEMM JIT pre-compile warmup before FlashInfer autotune.",
    )
    mr.forward_stream.wait_stream(device_module.current_stream())
    with (
        device_module.stream(mr.forward_stream),
        autotune(False, skip_ops=get_flashinfer_autotune_skip_ops()),
        autotune_dummy_run_mode(run_lm_head=run_lm_head),
        compile_utils.track_deep_gemm_compile_time() as stats,
    ):
        forward_fn()
    device_module.current_stream().wait_stream(mr.forward_stream)
    device_module.synchronize()
    tp_group = get_parallel().tp_group
    if tp_group is not None and tp_group.world_size > 1:
        tp_group.barrier()
    wall_elapsed = time.perf_counter() - t0
    tp_rank = get_parallel().tp_rank
    if stats.num_compiled_groups > 0 or tp_rank == 0:
        logger.info(
            "DeepGEMM JIT pre-compile warmup completed in %.2fs "
            "(compile_time=%.2fs, kernel_groups=%d, tp_rank=%d).",
            wall_elapsed,
            stats.compile_time_s,
            stats.num_compiled_groups,
            tp_rank,
        )


def run_flashinfer_autotune_forward(
    model_runner: ModelRunner, forward_fn: Callable[[], None], *, run_lm_head: bool
) -> None:
    """Run flashinfer autotune forward."""
    if should_precompile_deep_gemm_before_autotune(model_runner):
        _precompile_deep_gemm_before_autotune(
            model_runner, forward_fn, run_lm_head=run_lm_head
        )
    with flashinfer_autotune_context(model_runner, run_lm_head=run_lm_head):
        forward_fn()


def maybe_flashinfer_autotune_speculative_draft(
    runner: BaseRunner,
    forward_fn: Callable[[], None],
    *,
    post_warmup_hook: Optional[Callable[[], None]] = None,
    run_lm_head: bool = True,
) -> None:
    """Run speculative draft flashinfer autotune."""
    mr = runner.model_runner
    phase_key = f"{runner.__class__.__module__}.{runner.__class__.__qualname__}"
    tuned_phases = getattr(mr, "_flashinfer_spec_draft_autotuned_phases", None)
    if tuned_phases is None:
        tuned_phases = set()
        mr._flashinfer_spec_draft_autotuned_phases = tuned_phases
    if phase_key in tuned_phases:
        return
    if (
        not mr.spec_algorithm.is_speculative()
        or not mr.is_draft_worker
        or not should_run_flashinfer_tuning_pass(mr, for_speculative_draft=True)
    ):
        return

    def run_and_reset():
        forward_fn()
        if post_warmup_hook is not None:
            post_warmup_hook()

    run_flashinfer_autotune_forward(mr, run_and_reset, run_lm_head=run_lm_head)
    tuned_phases.add(phase_key)


def _even_split_batch_size(*, num_tokens: int, max_batch_size: int) -> int:
    """Most sequences, up to max_batch_size, that split num_tokens evenly."""
    return max(
        size
        for size in range(1, min(num_tokens, max_batch_size) + 1)
        if num_tokens % size == 0
    )


def maybe_flashinfer_autotune_extend(
    runner: BaseRunner, *, decode_num_tokens: int
) -> None:
    """Also autotune kernels at the prefill token ceiling.

    The decode-shaped autotune only covers token counts up to
    ``decode_num_tokens`` (decode or speculative verify rows), so larger
    prefill/extend batches fall outside the tuned buckets and run flashinfer's
    default heuristic — which can be far slower than the tuned tactic (e.g.
    trtllm-gen fp4 MoE is ~30% slower untuned at >=8k tokens on sm100). One
    extra forward at the largest per-rank extend token count tunes all buckets
    up to it. A model-owned ``autotune_prefill_kernels`` hook instead receives
    the larger of the prefill ceiling and ``decode_num_tokens``, so it also
    covers the widest verify-row bucket.
    """
    mr = runner.model_runner
    # Prefer the per-rank scheduler buffer while preserving the legacy ceiling
    # when chunked prefill is disabled.
    num_tokens = max_prefill_buffer_tokens() or get_schedule().max_prefill_tokens
    # DSpark's dummy forward is TARGET_VERIFY-shaped and misses large prefill GEMMs.
    prefill_autotune = getattr(mr.model, "autotune_prefill_kernels", None)
    wants_prefill_autotune = getattr(mr.model, "wants_prefill_autotune", None)
    if wants_prefill_autotune is not None and not wants_prefill_autotune():
        # Entering the autotune context loads / saves the tactic cache and syncs
        # ranks, so a model that has nothing to tune must decline before it.
        prefill_autotune = None
    if prefill_autotune is not None and mr.is_generation and not mr.is_draft_worker:
        with flashinfer_autotune_context(mr, run_lm_head=False):
            tuned = prefill_autotune(
                max(num_tokens, decode_num_tokens or 0), dtype=mr.dtype
            )
        # Release the tuning buffers before graph capture measures free memory.
        torch.cuda.empty_cache()
        if tuned:
            return

    if num_tokens <= (decode_num_tokens or 0):
        return  # decode-shaped autotune already covered these buckets
    if not envs.SGLANG_FLASHINFER_AUTOTUNE_EXTEND.get():
        return
    if not mr.is_generation or mr.is_draft_worker:
        # Speculative targets prefill with plain EXTEND forwards; drafts tune
        # their own phases in maybe_flashinfer_autotune_speculative_draft.
        return
    # Multimodal generation wrappers can still run this text-only EXTEND dummy;
    # an incompatible model should fail the explicit opt-in visibly.

    if mr.attn_backend.extend_dummy_seqs_capped_by_req_pool:
        # Split the ceiling evenly: rounding up would exceed what serving ever
        # dispatches per rank, which fixed-capacity A2A workspaces reject.
        batch_size = _even_split_batch_size(
            num_tokens=num_tokens, max_batch_size=mr.req_to_token_pool.size
        )
        num_tokens_per_req = per_req = num_tokens // batch_size
    else:
        # Packed dummies tune measurably worse tactics for the same token
        # bucket, so pack only where the backend would otherwise crash. None
        # (not 1) keeps the backend's own seq_len_fill_value in _dummy_run.
        num_tokens_per_req = None
        per_req = 1
        batch_size = num_tokens

    buffers = runner._alloc_dummy_decode_buffers(
        batch_size,
        num_tokens_per_req=per_req,
        allocate_logits_buffer=False,
    )

    def forward_fn(buffers=buffers):
        runner._dummy_run(
            batch_size=batch_size,
            buffers=buffers,
            run_ctx=autotune_dummy_run_ctx(mr, buffers),
            forward_mode_override=ForwardMode.EXTEND,
            extend_num_tokens_per_req=num_tokens_per_req,
        )

    log_info_on_rank0(
        logger,
        f"FlashInfer autotune: extra EXTEND pass at {num_tokens} tokens "
        f"({batch_size} seqs x {per_req} tokens).",
    )
    try:
        run_flashinfer_autotune_forward(mr, forward_fn, run_lm_head=False)
    except torch.OutOfMemoryError:
        if _autotune_tactic_sync_group(get_parallel().tp_group) is not None:
            # Tuning is collective: this rank has stopped reducing while its
            # peers wait on the next tactic, so skipping the pass would hang
            # them. Fail instead of degrading alone.
            raise
        # The pass is an optimization; without headroom for the extend-shaped
        # forward, fall back to untuned extend buckets instead of failing.
        log_info_on_rank0(
            logger,
            "FlashInfer extend autotune skipped: not enough free memory "
            f"for a {num_tokens}-token dummy forward.",
        )
    finally:
        # release dummy buffers before capture measures free memory
        del forward_fn, buffers
        torch.cuda.empty_cache()
