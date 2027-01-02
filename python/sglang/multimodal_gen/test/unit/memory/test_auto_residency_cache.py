# SPDX-License-Identifier: Apache-2.0
"""Invariants for the auto-residency calibration measurement disk cache.

Guards the exclusion-list SHA-256 key contract and dirty-git-tree bypass,
atomic JSON persistence with 0700/0600 permissions and fail-closed decoding,
Probe A hard/soft validation boundaries, replica-wide and DP consensus vetoes,
Probe A -> check_cache warmup short-circuiting, and immediate cache
invalidation on validation rollback or GPUWorker runtime OOM demotion.
"""

from __future__ import annotations

import asyncio
import copy
import json
import os
import stat
import subprocess
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import msgspec
import pytest
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.task_type import ModelTaskType
from sglang.multimodal_gen.runtime.entrypoints.control_requests import (
    AutoResidencyReq,
)
from sglang.multimodal_gen.runtime.entrypoints.scheduler_client import (
    AsyncSchedulerClient,
)
from sglang.multimodal_gen.runtime.managers import gpu_worker as gw
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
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
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.policy import (
    COMPONENT_OFFLOAD,
    RESIDENT,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.runtime import (
    ForwardOOM,
)
from sglang.multimodal_gen.runtime.managers.memory_managers.residency.types import (
    GIB_BYTES,
    PLACEMENT_STATUS_ADJUSTED,
    PLACEMENT_STATUS_CACHE_HIT,
    PLACEMENT_STATUS_CACHE_MISS,
    PLACEMENT_STATUS_ROLLED_BACK,
    PLACEMENT_STATUS_SKIPPED,
    PLACEMENT_STATUS_VALIDATED,
    DefaultWorkload,
    RankResidencyReport,
    ResidencyTarget,
    WarmupMemoryRecord,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import (
    OutputBatch,
)
from sglang.multimodal_gen.runtime.server_args import ServerArgs
from sglang.multimodal_gen.runtime.server_args import auto_tune as auto_tune_module
from sglang.multimodal_gen.runtime.warmup import request_builder
from sglang.multimodal_gen.runtime.warmup import server as server_warmup
from sglang.multimodal_gen.test.unit.memory._helpers import _FakeDeviceModule
from sglang.multimodal_gen.test.unit.memory.test_auto_residency_warmup import (
    _make_controller,
    _vae_promotion_report,
    _warmup_args,
)

_TEST_HW = RuntimeHardwareInfo(
    torch_version="2.6.0",
    cuda_version="12.4",
    cudnn_version=90100,
    driver_version="570.00",
    gpu_name="NVIDIA H100 80GB HBM3",
    total_vram_bytes=80 * GIB_BYTES,
    compute_capability=(9, 0),
)

_VIDEO_DEFAULTS = SamplingParams(
    width=1280,
    height=720,
    num_frames=81,
    num_inference_steps=35,
    adjust_frames=False,
    supported_resolutions=[(1280, 720), (832, 480)],
)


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
    probe_a_record: WarmupMemoryRecord | None = None,
) -> CalibrationCacheEntry:
    return CalibrationCacheEntry(
        schema_version=CACHE_SCHEMA_VERSION,
        cache_key=cache_key,
        created_at_unix=1_798_632_000,
        rank=rank,
        world_size=world_size,
        probe_a_signature=probe_a_signature_of(probe_a_record or records[0]),
        records=records,
    )


def _resident_report(
    *,
    component_name: str = "vae",
    rank: int = 0,
    budget_bytes: int = 30 * GIB_BYTES,
    estimated_peak_bytes: int = 10 * GIB_BYTES,
    demote_savings_bytes: int | None = None,
    active_components: tuple[str, ...] | None = None,
) -> RankResidencyReport:
    current = ResidencyTarget(
        component_name=component_name,
        residency_mode=RESIDENT,
        target_resident_weight_bytes=64,
        h2d_bytes_per_request=0,
        permanent_residency=True,
        target_residency_mode=RESIDENT,
        current_placement=True,
        target_device_weight_bytes=64,
    )
    candidates = [current]
    weight_bytes = demote_savings_bytes or (8 * GIB_BYTES)
    if demote_savings_bytes is not None:
        candidates.append(
            ResidencyTarget(
                component_name=component_name,
                residency_mode=RESIDENT,
                target_resident_weight_bytes=0,
                h2d_bytes_per_request=0,
                device_transition_delta_bytes=-demote_savings_bytes,
                active_device_delta_bytes=-demote_savings_bytes,
                present_device_delta_bytes=-demote_savings_bytes,
                inactive_device_delta_bytes=-demote_savings_bytes,
                target_residency_mode=COMPONENT_OFFLOAD,
            )
        )
    active = active_components or (component_name,)
    weights = {name: weight_bytes for name in active}
    return RankResidencyReport(
        rank=rank,
        budget_bytes=budget_bytes,
        estimated_peak_bytes=estimated_peak_bytes,
        estimated_peak_bytes_by_phase={"denoise": estimated_peak_bytes},
        active_components_by_phase={"denoise": active},
        used_components_by_phase={"denoise": ("vae",)},
        current_device_weight_bytes_by_component=weights,
        current_active_weight_bytes_by_component=weights,
        target_workload_measured=True,
        candidates=candidates,
    )


def _enable_cuda_startup_gate(monkeypatch) -> None:
    """Exercise the real default-on auto_residency_args_skip_reason on CPU CI."""
    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_AUTO_RESIDENCY", raising=False)
    monkeypatch.delenv("SGLANG_CACHE_DIT_ENABLED", raising=False)
    monkeypatch.setattr(
        auto_tune_module, "current_platform", SimpleNamespace(is_cuda=lambda: True)
    )


def test_cache_key_exclusion_list_model_metadata_and_dirty_git_bypass(
    tmp_path, monkeypatch
):
    """Excluded non-compute ServerArgs stay key-invariant, any non-excluded
    flag or model metadata change invalidates the key, and dirty git trees
    bypass caching."""
    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ", raising=False)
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

    k_base = compute_calibration_cache_key(base, runtime_hw=_TEST_HW, repo_root=repo)
    k_same = compute_calibration_cache_key(
        same_compute, runtime_hw=_TEST_HW, repo_root=repo
    )
    assert k_base.cache_key is not None and len(k_base.cache_key) == 32
    assert k_base.cache_key == k_same.cache_key

    # Any non-excluded ServerArgs field (including LoRA, quantization, and
    # parallelism serialized once through _serialize_server_args_for_key) or
    # hardware change invalidates the key. Copy avoids probing GPU 1 on 1-GPU hosts.
    parallel_variant = copy.copy(base)
    parallel_variant.num_gpus = 2
    parallel_variant.tp_size = 2
    for variant in (
        ServerArgs(model_path=str(model_dir), allow_cudnn_tf32=False),
        ServerArgs(model_path=str(model_dir), lora_scale=0.5),
        ServerArgs(model_path=str(model_dir), quantization="fp8"),
        parallel_variant,
    ):
        k_variant = compute_calibration_cache_key(
            variant, runtime_hw=_TEST_HW, repo_root=repo
        )
        assert k_variant.cache_key != k_base.cache_key

    changed_hw = msgspec.structs.replace(_TEST_HW, driver_version="575.10")
    k_hw = compute_calibration_cache_key(base, runtime_hw=changed_hw, repo_root=repo)
    assert k_hw.cache_key != k_base.cache_key

    # Toggling mapped O_DIRECT streaming alters unified-memory measurements.
    monkeypatch.setenv("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ", "1")
    k_direct = compute_calibration_cache_key(base, runtime_hw=_TEST_HW, repo_root=repo)
    assert k_direct.cache_key != k_base.cache_key
    monkeypatch.delenv("SGLANG_DIFFUSION_DISABLE_MAPPED_DIRECT_READ", raising=False)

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
        msgspec.structs.replace(
            _record(num_inference_steps=4),
            phase_prefetched_components={"0:encode": ("dit",)},
            phase_full_weight_transition_components={"1:denoise": ("dit",)},
            step_duration_ms_by_stage={"DenoisingStage": (700.0, 600.0, 600.0, 600.0)},
        ),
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

    # Legacy v1 cache entries containing retired WarmupMemoryRecord fields
    # still decode cleanly because msgspec ignores unknown fields by default.
    legacy = json.loads(path.read_text(encoding="utf-8"))
    legacy["records"][0]["baseline_reserved_bytes"] = 2 * GIB_BYTES
    legacy["records"][0]["stage_iterations"] = {"DenoisingStage": [4, 20]}
    path.write_text(json.dumps(legacy), encoding="utf-8")
    assert (
        load_calibration_cache_entry(
            key, rank=0, expected_world_size=2, cache_root=tmp_path
        )
        == original
    )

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
    entry = _entry(key, [cached_c, cached_a], probe_a_record=cached_a)

    # Boundary pass: exact 256 MiB on small phase, exact 3% on large phase,
    # plus 2x timing drift (soft only), with matched_index pointing at slot 1.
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
    assert ok_res.matched_index == 1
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

    # Merging replaces the validated slot directly without re-scanning.
    merged = merge_cached_records_with_live_probe_a(
        entry.records, live_ok, probe_a_index=ok_res.matched_index
    )
    assert merged == [cached_c, live_ok]


def test_multi_rank_veto_and_dp_mixed_hit_miss_restart(tmp_path, monkeypatch):
    """A peer rank miss vetoes the replica hit and deletes stale local files;
    a DP=2 mixed hit/miss restart fans out through AsyncSchedulerClient, runs
    remaining probes on both replicas, discards the hitting replica's staged
    cache records, and saves fresh measurements on both replicas."""
    _enable_cuda_startup_gate(monkeypatch)
    monkeypatch.setenv("SGLANG_AUTO_RESIDENCY_CACHE", "1")
    key = "c" * 32
    probe_a = _record(num_inference_steps=4)
    stale_c = _record(
        width=1280,
        height=720,
        num_frames=81,
        num_inference_steps=4,
        peak_bytes=12 * GIB_BYTES,
    )
    probe_b = _record(num_inference_steps=2)

    # 1. Intra-replica multi-rank veto clears rank 0's local cache file.
    rank_root = tmp_path / "intra_replica"
    rank_path = save_calibration_cache_entry(
        _entry(key, [probe_a, stale_c, probe_b], rank=0, world_size=2),
        cache_root=rank_root,
    )
    assert rank_path.exists()
    vetoed_ctrl, _, _ = _make_controller(
        cache_root=rank_root,
        resolve_cache_key=lambda: CacheKeyResolution(cache_key=key),
        reports=[],
        rank=0,
        world_size=2,
        all_gather=lambda local: [local, (False, "peer cache miss")],
    )
    resp = vetoed_ctrl.check_cache_round([probe_a])
    assert resp.output["status"] == PLACEMENT_STATUS_CACHE_MISS
    assert not rank_path.exists()

    # 2. DP=2 mixed hit/miss restart through real AsyncSchedulerClient fan-out
    #    and run_async_client_warmup. Replica 0 has a valid cache; replica 1 misses.
    dp_root = tmp_path / "dp_replicas"
    save_calibration_cache_entry(
        _entry(key, [probe_a, stale_c, probe_b], rank=0, world_size=2),
        cache_root=dp_root,
    )
    seen_by_replica: list[list[list[WarmupMemoryRecord]]] = [[], []]
    controllers = [
        _make_controller(
            cache_root=dp_root,
            resolve_cache_key=lambda: CacheKeyResolution(cache_key=key),
            reports=[_resident_report(rank=replica)],
            modes={"vae": RESIDENT},
            rank=replica,
            world_size=2,
            workload=DefaultWorkload(832, 480, 17, 20),
            seen_records=seen_by_replica[replica],
        )[0]
        for replica in (0, 1)
    ]
    recorded_by_replica: list[list[WarmupMemoryRecord]] = [[], []]
    endpoints = ["tcp://replica-0", "tcp://replica-1"]
    args = _warmup_args(task_type=ModelTaskType.T2V, scheduler_endpoints=endpoints)
    client = AsyncSchedulerClient()
    client.context = object()
    client.server_args = args
    client.request_logger = MagicMock()

    async def forward_one(endpoint, item, _timeout_ms):
        replica = endpoints.index(endpoint)
        ctrl = controllers[replica]
        if isinstance(item, AutoResidencyReq):
            if item.action == "check_cache":
                return ctrl.check_cache_round(recorded_by_replica[replica])
            if item.action == "apply":
                return ctrl.apply_round(recorded_by_replica[replica])
            raise AssertionError(f"Unexpected action: {item.action}")
        # Mirror GPUWorker._record_auto_residency_warmup: live probes discard
        # any staged cache hit before appending the new measurement.
        ctrl.discard_pending_cache_hit()
        live_peak = 15 * GIB_BYTES if item.num_frames == 81 else 8 * GIB_BYTES
        recorded_by_replica[replica].append(
            _record(
                width=item.width,
                height=item.height,
                num_frames=item.num_frames,
                num_inference_steps=item.num_inference_steps,
                peak_bytes=live_peak,
            )
        )
        return OutputBatch()

    client._forward_one = forward_one
    assert server_warmup.auto_residency_skip_reason(args) is None

    with patch.object(
        request_builder,
        "get_model_sampling_defaults",
        return_value=_VIDEO_DEFAULTS,
    ):
        asyncio.run(server_warmup.run_async_client_warmup(args, client.forward))
        apply_res = asyncio.run(client.forward(AutoResidencyReq(action="apply")))

    assert apply_res.output["status"] == PLACEMENT_STATUS_SKIPPED
    # Both replicas ran all 3 live probes and planned from live (not stale 12 GiB) data.
    for replica in (0, 1):
        assert len(recorded_by_replica[replica]) == 3
        assert seen_by_replica[replica][0][1].peak_allocated_bytes == 15 * GIB_BYTES
        saved = load_calibration_cache_entry(
            key, rank=replica, expected_world_size=2, cache_root=dp_root
        )
        assert saved is not None
        assert saved.records[1].peak_allocated_bytes == 15 * GIB_BYTES


def test_warmup_splits_probe_a_check_cache_and_remaining_probes(tmp_path, monkeypatch):
    """Real default-on startup warmup builds probes via build_warmup_reqs,
    seeds the disk cache on miss, skips Probes B/C on a warm restart hit,
    and runs all probes without check_cache when caching is disabled."""
    _enable_cuda_startup_gate(monkeypatch)
    key = "f" * 32
    args = _warmup_args(task_type=ModelTaskType.T2V)
    assert server_warmup.auto_residency_skip_reason(args) is None

    def run_startup(
        cache_enabled: bool,
    ) -> tuple[list[object], list[WarmupMemoryRecord]]:
        monkeypatch.setenv("SGLANG_AUTO_RESIDENCY_CACHE", "1" if cache_enabled else "0")
        events: list[object] = []
        recorded: list[WarmupMemoryRecord] = []
        seen_records: list[list[WarmupMemoryRecord]] = []
        ctrl, _, _ = _make_controller(
            cache_root=tmp_path,
            resolve_cache_key=lambda: CacheKeyResolution(cache_key=key),
            reports=[_resident_report()],
            modes={"vae": RESIDENT},
            workload=DefaultWorkload(1280, 720, 81, 35),
            seen_records=seen_records,
        )

        async def forward(item, **_kwargs):
            if isinstance(item, AutoResidencyReq):
                events.append(item.action)
                if item.action == "check_cache":
                    return ctrl.check_cache_round(recorded)
                if item.action == "apply":
                    return ctrl.apply_round(recorded)
                raise AssertionError(f"Unexpected action: {item.action}")
            events.append(
                ((item.width, item.height, item.num_frames), item.num_inference_steps)
            )
            ctrl.discard_pending_cache_hit()
            recorded.append(
                _record(
                    width=item.width,
                    height=item.height,
                    num_frames=item.num_frames,
                    num_inference_steps=item.num_inference_steps,
                )
            )
            return OutputBatch()

        with patch.object(
            request_builder,
            "get_model_sampling_defaults",
            return_value=_VIDEO_DEFAULTS,
        ):
            asyncio.run(server_warmup.run_async_client_warmup(args, forward))
            asyncio.run(server_warmup.maybe_apply_auto_residency(args, forward))
        return events, seen_records[0]

    # 1. Cold seed: Probe A -> check_cache (miss) -> Probes C & B -> apply saves cache.
    cold_events, cold_planned = run_startup(cache_enabled=True)
    assert cold_events == [
        ((832, 480, 17), 4),
        "check_cache",
        ((1280, 720, 81), 4),
        ((832, 480, 17), 2),
        "apply",
    ]
    assert len(cold_planned) == 3
    assert calibration_cache_entry_path(key, rank=0, cache_root=tmp_path).exists()

    # 2. Warm restart: Probe A -> check_cache (hit) skips B/C; apply still plans on 3 records.
    warm_events, warm_planned = run_startup(cache_enabled=True)
    assert warm_events == [((832, 480, 17), 4), "check_cache", "apply"]
    assert len(warm_planned) == 3

    # 3. Cache disabled: all 3 probes run without sending check_cache.
    disabled_events, disabled_planned = run_startup(cache_enabled=False)
    assert disabled_events == [
        ((832, 480, 17), 4),
        ((1280, 720, 81), 4),
        ((832, 480, 17), 2),
        "apply",
    ]
    assert len(disabled_planned) == 3


def test_startup_cache_lifecycle_save_reuse_and_rollback_invalidation(tmp_path):
    """Fresh misses persist only after validation commits (or optimal skip),
    restarts feed merged records into planning, and validation rollback deletes
    cached entries without writing rolled-back measurements."""
    key = "d" * 32
    probe_a = _record(num_inference_steps=4)
    probe_c = _record(width=1280, height=720, num_frames=81, num_inference_steps=4)
    probe_b = _record(num_inference_steps=2)
    cache_path = calibration_cache_entry_path(key, rank=0, cache_root=tmp_path)
    workload = DefaultWorkload(832, 480, 17, 20)

    def resolve_key() -> CacheKeyResolution:
        return CacheKeyResolution(cache_key=key)

    ok_validate = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=10 * GIB_BYTES,
        target_workload_measured=True,
    )
    shortfall_validate = RankResidencyReport(
        rank=0,
        budget_bytes=30 * GIB_BYTES,
        estimated_peak_bytes=29 * GIB_BYTES,
        target_workload_measured=True,
    )

    # 1. Cache miss -> apply -> validate commit saves startup records to disk.
    miss_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        resolve_cache_key=resolve_key,
        reports=[_vae_promotion_report(), ok_validate],
        workload=workload,
    )
    assert (
        miss_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_MISS
    )
    assert (
        miss_ctrl.apply_round([probe_a, probe_c, probe_b]).output["status"]
        == PLACEMENT_STATUS_ADJUSTED
    )
    assert not cache_path.exists()
    assert (
        miss_ctrl.apply_round([probe_a], validate_only=True).output["status"]
        == PLACEMENT_STATUS_VALIDATED
    )
    assert cache_path.exists()
    assert miss_ctrl.active_cache_key == key

    # 2. Restart hits cache and passes the merged 3-record set into planning.
    seen_records: list[list[WarmupMemoryRecord]] = []
    hit_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        resolve_cache_key=resolve_key,
        reports=[_vae_promotion_report(), ok_validate],
        workload=workload,
        seen_records=seen_records,
    )
    assert (
        hit_ctrl.check_cache_round([probe_a]).output["status"]
        == PLACEMENT_STATUS_CACHE_HIT
    )
    assert hit_ctrl.apply_round([probe_a]).output["status"] == PLACEMENT_STATUS_ADJUSTED
    assert len(seen_records[0]) == 3
    assert (
        hit_ctrl.apply_round([probe_a], validate_only=True).output["status"]
        == PLACEMENT_STATUS_VALIDATED
    )
    assert hit_ctrl.active_cache_key == key

    # 3. Startup validate rollback invalidates an active cached entry.
    rb_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        resolve_cache_key=resolve_key,
        reports=[_vae_promotion_report(), shortfall_validate],
        workload=workload,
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
        resolve_cache_key=resolve_key,
        reports=[_vae_promotion_report(), shortfall_validate],
        workload=workload,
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

    # 5. A fresh miss with no-change (baseline optimal) saves the cache cleanly.
    skip_ctrl, _, _ = _make_controller(
        cache_root=tmp_path,
        resolve_cache_key=resolve_key,
        reports=[_resident_report()],
        modes={"vae": RESIDENT},
        workload=workload,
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


def test_gpu_worker_oom_recovery_propagates_cache_invalidation(tmp_path, monkeypatch):
    """Real GPUWorker wiring keeps the active calibration cache on proactive
    non-OOM demotion and deletes the rank JSON file on OOM recovery demotion."""
    key = "e" * 32
    model_dir = _make_model_dir(tmp_path)
    cache_root = tmp_path / "cache"
    monkeypatch.setenv("SGLANG_DIFFUSION_CACHE_ROOT", str(cache_root))
    monkeypatch.setenv("SGLANG_AUTO_RESIDENCY_CACHE", "1")

    probe_a = _record(num_inference_steps=4)
    probe_c = _record(width=1280, height=720, num_frames=81, num_inference_steps=4)
    probe_b = _record(num_inference_steps=2)
    cache_path = save_calibration_cache_entry(
        _entry(key, [probe_a, probe_c, probe_b]), cache_root=cache_root
    )

    vae = nn.Linear(4, 4, bias=False)
    text_encoder = nn.Linear(4, 4, bias=False)
    fake_group = SimpleNamespace(cpu_group=None, world_size=1)
    monkeypatch.setattr(
        GPUWorker,
        "init_device_and_model",
        lambda self: setattr(
            self,
            "pipeline",
            SimpleNamespace(
                modules={"vae": vae, "text_encoder": text_encoder},
                stages=[],
                component_residency_strategies={},
            ),
        ),
    )
    for getter in (
        "get_sp_group",
        "get_tp_group",
        "get_cfg_group",
        "get_pp_group",
        "get_replica_group",
    ):
        monkeypatch.setattr(gw, getter, lambda g=fake_group: g)

    server_args = ServerArgs(model_path=str(model_dir))
    server_args.set_auto_residency_mode("vae", RESIDENT)
    server_args.set_auto_residency_mode("text_encoder", RESIDENT)
    worker = GPUWorker(local_rank=0, rank=0, master_port=30005, server_args=server_args)
    monkeypatch.setattr(torch, "get_device_module", lambda *_args: _FakeDeviceModule)
    worker._auto_residency._resolve_cache_key = lambda: CacheKeyResolution(
        cache_key=key
    )
    worker._auto_residency._resolve_workload = lambda _a: DefaultWorkload(
        832, 480, 17, 20
    )
    worker._auto_residency._ensure_h2d_bandwidth = None

    # Activate the cached entry through GPUWorker's real startup cache hit path.
    worker._auto_residency_warmup_records = [probe_a]
    assert (
        worker.check_auto_residency_cache().output["status"]
        == PLACEMENT_STATUS_CACHE_HIT
    )
    worker._auto_residency._build_report = lambda **_kw: _resident_report()
    assert worker.apply_auto_residency().output["status"] == PLACEMENT_STATUS_SKIPPED
    assert worker._auto_residency.active_cache_key == key
    assert len(worker._auto_residency_warmup_records) == 3
    assert len(worker._auto_residency_last_round_records) == 3

    worker._runtime_residency.calibrate(
        worker._auto_residency_warmup_records,
        budget_bytes=20 * GIB_BYTES,
        residents=frozenset({"vae", "text_encoder"}),
    )
    workload = DefaultWorkload(1280, 720, 81, 20)
    shape = (1280, 720, 81)

    # Proactive non-OOM demotion moves text_encoder off GPU but preserves the cache.
    worker._build_auto_residency_report = lambda **_kw: _resident_report(
        component_name="text_encoder",
        budget_bytes=16 * GIB_BYTES,
        estimated_peak_bytes=18 * GIB_BYTES,
        demote_savings_bytes=4 * GIB_BYTES,
        active_components=("text_encoder", "vae"),
    )
    assert worker._demote_runtime_residency(
        workload=workload,
        measured_need_bytes=18 * GIB_BYTES,
        required_savings_bytes=2 * GIB_BYTES,
        reason="proactive shrink",
    )
    assert server_args.auto_residency_mode("text_encoder") == COMPONENT_OFFLOAD
    assert cache_path.exists()
    assert worker._auto_residency.active_cache_key == key

    # Live OOM recovery propagates from_oom=True -> governor -> invalidate_active_cache.
    worker._auto_residency_budget_bytes = lambda: 12 * GIB_BYTES
    worker._build_auto_residency_report = lambda **_kw: _resident_report(
        budget_bytes=12 * GIB_BYTES,
        estimated_peak_bytes=18 * GIB_BYTES,
        demote_savings_bytes=8 * GIB_BYTES,
    )
    worker._last_forward_oom = ForwardOOM(
        failed_bytes=1 * GIB_BYTES,
        observed_peak_bytes=17 * GIB_BYTES,
        live_allocated_bytes=17 * GIB_BYTES,
        traceback="tb",
        budget_bytes=12 * GIB_BYTES,
    )
    assert worker._demote_after_oom(workload=workload, shape=shape)
    assert server_args.auto_residency_mode("vae") == COMPONENT_OFFLOAD
    assert not cache_path.exists()
    assert worker._auto_residency.active_cache_key is None
