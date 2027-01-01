# SPDX-License-Identifier: Apache-2.0
"""Invariants for the auto-residency calibration measurement disk cache.

Guards the exclusion-list SHA-256 key contract and dirty-git-tree bypass,
atomic JSON persistence with 0700/0600 permissions and fail-closed decoding,
Probe A hard/soft validation boundaries, replica-wide and DP consensus vetoes,
Probe A -> check_cache warmup short-circuiting, and immediate cache
invalidation on validation rollback or P6 runtime OOM demotion.
"""

from __future__ import annotations

import asyncio
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import pytest
import torch.nn as nn

from sglang.multimodal_gen.configs.pipeline_configs.base import PipelineConfig
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.disaggregation.transport.request import (
    decode_message,
    encode_message,
    local_types,
)
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    AutoResidencyReq,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    _merge_auto_residency_results,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.budget.host import (
    HostPinBudget,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.calibration_cache import (
    CACHE_SCHEMA_VERSION,
    PROBE_A_PHASE_DRIFT_FRACTION,
    PROBE_A_PHASE_DRIFT_MIN_BYTES,
    CacheKeyResolution,
    CalibrationCacheEntry,
    RuntimeHardwareInfo,
    calibration_cache_entry_path,
    compute_calibration_cache_key,
    invalidate_calibration_cache,
    load_calibration_cache_entry,
    merge_cached_records_with_live_probe_a,
    probe_a_signature_of,
    save_calibration_cache_entry,
    validate_probe_a,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.orchestrator import (
    AutoResidencyController,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.runtime import (
    RuntimeResidencyGovernor,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    PLACEMENT_STATUS_ADJUSTED,
    PLACEMENT_STATUS_CACHE_HIT,
    PLACEMENT_STATUS_CACHE_MISS,
    PLACEMENT_STATUS_ROLLED_BACK,
    PLACEMENT_STATUS_SKIPPED,
    PLACEMENT_STATUS_VALIDATED,
    AppliedResidencyChange,
    AutoResidencyPlan,
    DefaultWorkload,
    H2DBandwidth,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
    Req,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.warmup import server as server_warmup

_TEST_HW = RuntimeHardwareInfo(
    torch_version="2.6.0",
    cuda_version="12.4",
    cudnn_version=90100,
    driver_version="570.00",
    gpu_name="NVIDIA H100 80GB HBM3",
    total_vram_bytes=80 * GIB_BYTES,
    compute_capability=(9, 0),
)


class _CacheTestServerArgs:
    """Real ServerArgs double implementing the residency controller contract."""

    def __init__(self, modes: dict[str, str] | None = None) -> None:
        self._configured = dict(modes or {})
        self._auto: dict[str, str] = {}
        self._host_pin_budget = HostPinBudget(available_bytes=0, reserve_bytes=0)

    def residency_mode(self, component_name: str) -> str:
        if component_name in self._auto:
            return self._auto[component_name]
        return self._configured.get(component_name, COMPONENT_OFFLOAD)

    def auto_residency_mode(self, component_name: str) -> str | None:
        return self._auto.get(component_name)

    def set_auto_residency_mode(self, component_name: str, mode: str) -> None:
        self._auto[component_name] = mode

    def clear_auto_residency_mode(self, component_name: str) -> None:
        self._auto.pop(component_name, None)

    def host_pin_budget(self) -> HostPinBudget:
        return self._host_pin_budget


def _make_model_dir(root: Path) -> Path:
    model_dir = root / "model"
    (model_dir / "transformer").mkdir(parents=True)
    (model_dir / "model_index.json").write_text('{"_class_name": "FluxPipeline"}')
    (model_dir / "transformer" / "config.json").write_text('{"num_layers": 4}')
    (
        model_dir / "transformer" / "diffusion_pytorch_model.safetensors.index.json"
    ).write_text('{"weight_map": {}}')
    return model_dir


def _init_git_repo(repo: Path) -> None:
    repo.mkdir()
    (repo / "tracked.py").write_text("x = 1\n")
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "test",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "test",
        "GIT_COMMITTER_EMAIL": "test@example.com",
    }
    subprocess.run(["git", "init"], cwd=repo, check=True, capture_output=True)
    subprocess.run(["git", "add", "tracked.py"], cwd=repo, check=True)
    subprocess.run(
        ["git", "commit", "-m", "init"],
        cwd=repo,
        check=True,
        capture_output=True,
        env=env,
    )


def _record(
    *,
    width: int = 832,
    height: int = 480,
    num_frames: int = 17,
    num_inference_steps: int = 4,
    succeeded: bool = True,
    peak_bytes: int = 8 * GIB_BYTES,
    phase_peaks: dict[str, int] | None = None,
    layerwise_uses: dict[str, dict[str, tuple[int, ...]]] | None = None,
    layerwise_by_stage: dict[str, dict[str, dict[str, tuple[int, ...]]]] | None = None,
    total_duration_ms: float = 3200.0,
    stage_duration_ms: dict[str, float] | None = None,
) -> WarmupMemoryRecord:
    return WarmupMemoryRecord(
        width=width,
        height=height,
        num_frames=num_frames,
        baseline_allocated_bytes=1 * GIB_BYTES,
        peak_allocated_bytes=peak_bytes,
        succeeded=succeeded,
        peak_reserved_bytes=peak_bytes + 512 * 1024**2,
        phase_peak_allocated_bytes=(
            phase_peaks
            if phase_peaks is not None
            else {"0:encode": 2 * GIB_BYTES, "1:denoise": 8 * GIB_BYTES}
        ),
        phase_active_components={"0:encode": ("text_encoder",), "1:denoise": ("dit",)},
        phase_used_components={"0:encode": ("text_encoder",), "1:denoise": ("dit",)},
        layerwise_layer_uses=(
            layerwise_uses
            if layerwise_uses is not None
            else {"dit": {"blocks": (4, 4, 4)}}
        ),
        layerwise_layer_uses_by_stage=(
            layerwise_by_stage
            if layerwise_by_stage is not None
            else {"DenoisingStage": {"dit": {"blocks": (4, 4, 4)}}}
        ),
        num_inference_steps=num_inference_steps,
        total_duration_ms=total_duration_ms,
        stage_duration_ms=(
            stage_duration_ms
            if stage_duration_ms is not None
            else {"DenoisingStage": 2500.0}
        ),
        step_duration_ms=(700.0, 600.0, 600.0, 600.0),
    )


def _entry(
    cache_key: str,
    records: list[WarmupMemoryRecord],
    *,
    rank: int = 0,
    world_size: int = 1,
    h2d_hint: float | None = 25.0 * GIB_BYTES,
) -> CalibrationCacheEntry:
    return CalibrationCacheEntry(
        schema_version=CACHE_SCHEMA_VERSION,
        cache_key=cache_key,
        created_at_unix=1_798_632_000,
        rank=rank,
        world_size=world_size,
        probe_a_signature=probe_a_signature_of(records[0]),
        records=records,
        h2d_bandwidth_hint_bytes_per_s=h2d_hint,
    )


def _vae_promotion_report(*, rank: int = 0) -> RankResidencyReport:
    current = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=0,
        h2d_bytes_per_request=0,
        target_residency_mode=COMPONENT_OFFLOAD,
        current_placement=True,
    )
    promote = ResidencyTarget(
        component_name="vae",
        residency_mode=COMPONENT_OFFLOAD,
        target_resident_weight_bytes=64,
        h2d_bytes_per_request=10 * GIB_BYTES,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        target_device_weight_bytes=64,
    )
    return RankResidencyReport(
        rank=rank,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
        estimated_request_duration_ns=10_000_000_000,
        candidate_latency_savings_ns={
            current.option_key(): 0,
            promote.option_key(): 1_000_000_000,
        },
        candidates=[current, promote],
    )


def _make_controller(
    *,
    cache_root: Path,
    cache_key: str | None,
    reports: list[RankResidencyReport],
    rank: int = 0,
    world_size: int = 1,
    all_gather=None,
    modes: dict[str, str] | None = None,
    cache_enabled: bool = True,
    bypass_reason: str | None = None,
) -> tuple[
    AutoResidencyController, _CacheTestServerArgs, list[list[WarmupMemoryRecord]]
]:
    server_args = _CacheTestServerArgs(modes=modes or {"vae": COMPONENT_OFFLOAD})
    modules = {"vae": nn.Linear(4, 4, bias=False)}
    report_iter = iter(reports)
    seen_records: list[list[WarmupMemoryRecord]] = []

    def build_report(**kwargs):
        seen_records.append(list(kwargs["records"]))
        return next(report_iter)

    controller = AutoResidencyController(
        rank=rank,
        is_output_rank=(rank == 0),
        server_args=server_args,
        get_modules=lambda: modules,
        build_report=build_report,
        all_gather=all_gather or (lambda value: [value]),
        invalidate_strategies=lambda _names: None,
        resolve_workload=lambda _args: DefaultWorkload(832, 480, 17, 20),
        resolve_cache_key=lambda: CacheKeyResolution(
            cache_key=cache_key, bypass_reason=bypass_reason
        ),
        cache_enabled=lambda: cache_enabled,
        cache_root=cache_root,
        get_h2d_bandwidth=lambda: H2DBandwidth(
            pinned_bytes_per_second=28.0 * GIB_BYTES
        ),
        world_size=world_size,
    )
    return controller, server_args, seen_records


def test_cache_key_exclusion_list_model_metadata_and_dirty_git_bypass(tmp_path):
    """Excluded non-compute ServerArgs stay key-invariant, any non-excluded
    flag or model metadata change invalidates the key, and dirty git trees
    bypass caching."""
    model_dir = _make_model_dir(tmp_path)
    repo = tmp_path / "repo"
    _init_git_repo(repo)

    base = ServerArgs(
        model_path=str(model_dir),
        host="127.0.0.1",
        port=30000,
        log_level="info",
        log_requests=False,
        log_requests_level=0,
        enable_metrics=False,
        output_path=str(tmp_path / "out_a"),
        input_save_path=str(tmp_path / "in_a"),
    )
    same_compute = ServerArgs(
        model_path=str(model_dir),
        host="0.0.0.0",
        port=30123,
        api_key="token-a",
        admin_api_key="admin-a",
        served_model_name="custom-alias",
        log_level="debug",
        log_requests=True,
        log_requests_level=2,
        enable_metrics=True,
        output_path=str(tmp_path / "out_b"),
        input_save_path=str(tmp_path / "in_b"),
    )
    # Runtime auto-residency modes mutated after apply must not perturb the key.
    same_compute.set_auto_residency_mode("vae", RESIDENT)

    changed_compute = ServerArgs(
        model_path=str(model_dir),
        allow_cudnn_tf32=False,
    )
    changed_hw = msgspec.structs.replace(_TEST_HW, driver_version="575.10")

    k_base = compute_calibration_cache_key(base, runtime_hw=_TEST_HW, repo_root=repo)
    k_same = compute_calibration_cache_key(
        same_compute, runtime_hw=_TEST_HW, repo_root=repo
    )
    k_compute = compute_calibration_cache_key(
        changed_compute, runtime_hw=_TEST_HW, repo_root=repo
    )
    k_hw = compute_calibration_cache_key(base, runtime_hw=changed_hw, repo_root=repo)

    assert k_base.cache_key is not None and len(k_base.cache_key) == 32
    assert k_base.cache_key == k_same.cache_key
    assert k_base.cache_key != k_compute.cache_key
    assert k_base.cache_key != k_hw.cache_key

    # Modifying a checkpoint metadata file changes the key without reading weights.
    (model_dir / "transformer" / "config.json").write_text('{"num_layers": 8}')
    k_meta = compute_calibration_cache_key(base, runtime_hw=_TEST_HW, repo_root=repo)
    assert k_meta.cache_key != k_base.cache_key

    # Dirty tracked file or untracked file bypasses cache read/write cleanly.
    (repo / "tracked.py").write_text("x = 2\n")
    k_dirty = compute_calibration_cache_key(base, runtime_hw=_TEST_HW, repo_root=repo)
    assert k_dirty.cache_key is None
    assert k_dirty.bypass_reason == "dirty git working tree"

    (repo / "tracked.py").write_text("x = 1\n")
    (repo / "untracked.py").write_text("y = 1\n")
    k_untracked = compute_calibration_cache_key(
        base, runtime_hw=_TEST_HW, repo_root=repo
    )
    assert k_untracked.cache_key is None
    assert k_untracked.bypass_reason == "dirty git working tree"


def test_atomic_json_roundtrip_permissions_corrupt_fail_closed_and_invalidation(
    tmp_path,
):
    """Cache files persist as 0600 JSON inside 0700 dirs, reject failed records
    and path traversal, fail closed on corruption, and delete cleanly."""
    key = "a" * 32
    records = [
        _record(num_inference_steps=4),
        _record(width=1280, height=720, num_frames=81, num_inference_steps=4),
        _record(num_inference_steps=2),
    ]
    original = _entry(key, records, rank=0, world_size=2)

    path = save_calibration_cache_entry(original, cache_root=tmp_path)
    assert path == calibration_cache_entry_path(key, rank=0, cache_root=tmp_path)
    assert stat.S_IMODE(path.parent.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert [p.name for p in path.parent.iterdir()] == ["rank0.json"]

    # Valid JSON on disk (never pickle), and lossless round-trip into structs.
    parsed = json.loads(path.read_text(encoding="utf-8"))
    assert parsed["schema_version"] == CACHE_SCHEMA_VERSION
    loaded = load_calibration_cache_entry(
        key, rank=0, expected_world_size=2, cache_root=tmp_path
    )
    assert loaded == original

    # Failed records are rejected on save; path traversal is rejected.
    with pytest.raises(ValueError, match="succeeded"):
        save_calibration_cache_entry(
            _entry(key, [_record(succeeded=False)]), cache_root=tmp_path
        )
    with pytest.raises(ValueError, match="Invalid calibration cache key"):
        calibration_cache_entry_path("../escape", rank=0, cache_root=tmp_path)
    assert (
        load_calibration_cache_entry("../escape", rank=0, cache_root=tmp_path) is None
    )

    # Corrupt JSON or world_size mismatch fails closed to None.
    assert (
        load_calibration_cache_entry(
            key, rank=0, expected_world_size=4, cache_root=tmp_path
        )
        is None
    )
    path.write_text("{truncated json", encoding="utf-8")
    assert load_calibration_cache_entry(key, rank=0, cache_root=tmp_path) is None

    # Invalidation removes the file; repeating it on a missing file is a no-op.
    assert invalidate_calibration_cache(key, rank=0, cache_root=tmp_path) is True
    assert not path.exists()
    assert invalidate_calibration_cache(key, rank=0, cache_root=tmp_path) is False


def test_probe_a_validation_hard_boundaries_and_soft_timing_drift():
    """Exact layerwise counts and bounded per-phase allocated drift are hard
    gates; timing drift is logged only and never invalidates."""
    key = "b" * 32
    small_phase = 1 * GIB_BYTES  # 3% = 30.72 MiB -> 256 MiB floor governs
    large_phase = 20 * GIB_BYTES  # 3% = 614.4 MiB -> 3% fraction governs
    cached_a = _record(
        phase_peaks={"small": small_phase, "large": large_phase},
        total_duration_ms=3000.0,
        stage_duration_ms={"DenoisingStage": 2000.0},
    )
    cached_c = _record(width=1280, height=720, num_frames=81, num_inference_steps=4)
    entry = _entry(key, [cached_a, cached_c])

    # Boundary pass: exact 256 MiB on small phase, exact 3% on large phase,
    # plus 2x timing drift (soft only).
    large_limit = int(PROBE_A_PHASE_DRIFT_FRACTION * large_phase)
    live_ok = _record(
        phase_peaks={
            "small": small_phase + PROBE_A_PHASE_DRIFT_MIN_BYTES,
            "large": large_phase - large_limit,
        },
        total_duration_ms=6500.0,
        stage_duration_ms={"DenoisingStage": 4500.0},
    )
    ok_res = validate_probe_a(live_ok, entry)
    assert ok_res.valid is True
    assert len(ok_res.soft_drift_notes) == 2

    # 1 byte past the 256 MiB floor fails.
    live_small_over = _record(
        phase_peaks={
            "small": small_phase + PROBE_A_PHASE_DRIFT_MIN_BYTES + 1,
            "large": large_phase,
        }
    )
    assert validate_probe_a(live_small_over, entry).valid is False

    # Past 3% on large phase fails.
    live_large_over = _record(
        phase_peaks={
            "small": small_phase,
            "large": large_phase + large_limit + 1024,
        }
    )
    assert validate_probe_a(live_large_over, entry).valid is False

    # Phase key set mismatch fails.
    live_missing_phase = _record(phase_peaks={"small": small_phase})
    assert validate_probe_a(live_missing_phase, entry).valid is False

    # Exact layerwise count mismatch (overall or per-stage) fails.
    live_bad_uses = _record(
        phase_peaks={"small": small_phase, "large": large_phase},
        layerwise_uses={"dit": {"blocks": (4, 4, 5)}},
    )
    assert validate_probe_a(live_bad_uses, entry).valid is False

    live_bad_stage_uses = _record(
        phase_peaks={"small": small_phase, "large": large_phase},
        layerwise_by_stage={"DenoisingStage": {"dit": {"blocks": (4, 3, 4)}}},
    )
    assert validate_probe_a(live_bad_stage_uses, entry).valid is False

    # Merging replaces only Probe A with the live record.
    merged = merge_cached_records_with_live_probe_a(
        entry.records, live_ok, probe_a_signature=entry.probe_a_signature
    )
    assert merged == [live_ok, cached_c]


def test_multi_rank_consensus_veto_and_dp_merge_precedence(tmp_path):
    """Any rank miss vetoes the replica hit and clears stale local files;
    DP fan-out merge treats any replica miss as a miss; check_cache round-trips
    over the IPC wire."""
    key = "c" * 32
    probe_a = _record(num_inference_steps=4)
    probe_c = _record(width=1280, height=720, num_frames=81, num_inference_steps=4)
    probe_b = _record(num_inference_steps=2)
    path = save_calibration_cache_entry(
        _entry(key, [probe_a, probe_c, probe_b], rank=0, world_size=2),
        cache_root=tmp_path,
    )
    assert path.exists()

    # Rank 0 validates locally, but peer rank 1 reports a miss -> replica vetoes.
    controller, _, _ = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[],
        rank=0,
        world_size=2,
        all_gather=lambda local: [local, (False, "peer cache miss")],
    )
    resp = controller.check_cache_round([probe_a])
    assert resp.output["status"] == PLACEMENT_STATUS_CACHE_MISS
    assert not path.exists()

    # DP merge: any cache_miss wins over cache_hit.
    hit = OutputBatch(output={"status": PLACEMENT_STATUS_CACHE_HIT, "cache_key": key})
    miss = OutputBatch(output={"status": PLACEMENT_STATUS_CACHE_MISS, "reason": "miss"})
    assert _merge_auto_residency_results([hit, miss]) is miss
    assert _merge_auto_residency_results([hit, hit]) is hit

    # Wire serialization round-trip for check_cache.
    wire_req = AutoResidencyReq(action="check_cache")
    assert decode_message(encode_message(wire_req), local_types()) == wire_req


@pytest.mark.parametrize(
    "cache_enabled,check_status,expected_sequence",
    [
        (True, PLACEMENT_STATUS_CACHE_HIT, ["probe-a", "check_cache"]),
        (
            True,
            PLACEMENT_STATUS_CACHE_MISS,
            ["probe-a", "check_cache", "probe-c", "probe-b"],
        ),
        (False, PLACEMENT_STATUS_CACHE_HIT, ["probe-a", "probe-c", "probe-b"]),
    ],
    ids=["cache-hit-skips-b-c", "cache-miss-runs-b-c", "cache-disabled-runs-all"],
)
def test_warmup_splits_probe_a_check_cache_and_remaining_probes(
    monkeypatch, cache_enabled, check_status, expected_sequence
):
    """Initial auto-residency warmup runs Probe A, queries check_cache, and
    skips Probes B/C only on a confirmed cache hit."""
    monkeypatch.setenv("SGLANG_AUTO_RESIDENCY_CACHE", "1" if cache_enabled else "0")
    reqs = []
    for label in ("probe-a", "probe-c", "probe-b"):
        req = Req(sampling_params=SamplingParams(prompt=label, width=64, height=64))
        req.set_as_warmup(4 if label != "probe-b" else 2)
        req.metrics.auto_residency_calibration = True
        reqs.append(req)

    args = SimpleNamespace(
        scheduler_endpoints=["replica-0"],
        pipeline_config=PipelineConfig(task_type=ModelTaskType.T2V),
    )
    events: list[str] = []

    async def forward(item, **_kwargs):
        if isinstance(item, AutoResidencyReq):
            events.append(item.action)
            return OutputBatch(output={"status": check_status})
        events.append(item.prompt)
        return OutputBatch()

    with (
        patch.object(server_warmup, "auto_residency_skip_reason", return_value=None),
        patch.object(server_warmup, "build_client_warmup_reqs", return_value=reqs),
        patch.object(server_warmup, "should_include_warmup_image", return_value=False),
        patch.object(server_warmup, "should_include_warmup_audio", return_value=False),
    ):
        asyncio.run(server_warmup.run_async_client_warmup(args, forward))

    assert events == expected_sequence


def test_validate_rollback_and_p6_oom_demotion_invalidate_active_cache(tmp_path):
    """A cached startup placement invalidated by either startup validate
    rollback or a P6 runtime OOM demotion immediately removes its disk entry
    and clears active_cache_key; failed rounds never write cache files."""
    key = "d" * 32
    probe_a = _record(num_inference_steps=4)
    probe_c = _record(width=1280, height=720, num_frames=81, num_inference_steps=4)
    probe_b = _record(num_inference_steps=2)

    # 1. Cache miss -> apply -> validate commit saves startup records to disk.
    ok_validate = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
    )
    miss_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[_vae_promotion_report(), ok_validate],
    )
    assert (
        miss_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_MISS
    )
    assert (
        miss_ctrl.apply_round([probe_a, probe_c, probe_b]).output["status"]
        == PLACEMENT_STATUS_ADJUSTED
    )
    # Not persisted until validate commits.
    cache_path = calibration_cache_entry_path(key, rank=0, cache_root=tmp_path)
    assert not cache_path.exists()
    assert (
        miss_ctrl.apply_round([probe_a], validate_only=True).output["status"]
        == PLACEMENT_STATUS_VALIDATED
    )
    assert cache_path.exists()
    assert miss_ctrl.active_cache_key == key

    # 2. Restart hits cache -> P6 non-OOM demotion preserves cache -> P6 OOM
    #    demotion immediately deletes disk entry and clears active_cache_key.
    hit_ctrl, _, seen_records = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[_vae_promotion_report(), ok_validate],
    )
    assert (
        hit_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_HIT
    )
    assert hit_ctrl.apply_round([probe_a]).output["status"] == PLACEMENT_STATUS_ADJUSTED
    # Planner received the merged 3-record calibration set, not just Probe A.
    assert len(seen_records[0]) == 3
    assert (
        hit_ctrl.apply_round([probe_a], validate_only=True).output["status"]
        == PLACEMENT_STATUS_VALIDATED
    )
    assert hit_ctrl.active_cache_key == key

    governor = RuntimeResidencyGovernor(
        on_oom_demotion=hit_ctrl.invalidate_active_cache
    )
    governor.calibrate([probe_a, probe_c], budget_bytes=30 * GIB_BYTES)
    dummy_plan = AutoResidencyPlan()
    dummy_applied = [AppliedResidencyChange("vae", RESIDENT)]
    governor.record_round(dummy_plan, dummy_applied, from_oom=False)
    assert cache_path.exists()
    assert hit_ctrl.active_cache_key == key

    governor.record_round(dummy_plan, dummy_applied, from_oom=True)
    assert not cache_path.exists()
    assert hit_ctrl.active_cache_key is None

    # 3. Startup validate rollback invalidates a cached entry and never writes
    #    rolled-back records back to disk.
    save_calibration_cache_entry(
        _entry(key, [probe_a, probe_c, probe_b]), cache_root=tmp_path
    )
    assert cache_path.exists()
    shortfall_validate = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=29 * GIB_BYTES,
        target_workload_measured=True,
    )
    rb_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[_vae_promotion_report(), shortfall_validate],
    )
    assert (
        rb_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_HIT
    )
    assert rb_ctrl.apply_round([probe_a]).output["status"] == PLACEMENT_STATUS_ADJUSTED
    val_resp = rb_ctrl.apply_round([probe_a], validate_only=True)
    assert val_resp.output["status"] == PLACEMENT_STATUS_ROLLED_BACK
    assert not cache_path.exists()
    assert rb_ctrl.active_cache_key is None

    # 4. A fresh miss that rolls back during validate never writes a cache file.
    no_write_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[_vae_promotion_report(), shortfall_validate],
    )
    assert (
        no_write_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_MISS
    )
    assert (
        no_write_ctrl.apply_round([probe_a, probe_c, probe_b]).output["status"]
        == PLACEMENT_STATUS_ADJUSTED
    )
    assert (
        no_write_ctrl.apply_round([probe_a], validate_only=True).output["status"]
        == PLACEMENT_STATUS_ROLLED_BACK
    )
    assert not cache_path.exists()
    assert no_write_ctrl.active_cache_key is None

    # 5. A fresh miss with no-change (plan optimal) saves the cache cleanly.
    no_change_report = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
        candidates=[
            ResidencyTarget(
                component_name="vae",
                residency_mode=RESIDENT,
                target_resident_weight_bytes=64,
                h2d_bytes_per_request=0,
                permanent_residency=True,
                target_residency_mode=RESIDENT,
                current_placement=True,
                target_device_weight_bytes=64,
            )
        ],
    )
    skip_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        cache_key=key,
        reports=[no_change_report],
        modes={"vae": RESIDENT},
    )
    assert (
        skip_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_MISS
    )
    assert (
        skip_ctrl.apply_round([probe_a, probe_c, probe_b]).output["status"]
        == PLACEMENT_STATUS_SKIPPED
    )
    assert cache_path.exists()
    assert skip_ctrl.active_cache_key == key
