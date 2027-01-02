# SPDX-License-Identifier: Apache-2.0
"""CPU and multi-rank tests for mid-batch cancellation compaction."""

from __future__ import annotations

import json
import os
import time
import uuid
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
import torch.nn as nn
import zmq

from sglang.multimodal_gen.configs.pipeline_configs.wan import WanT2V480PConfig
from sglang.multimodal_gen.configs.pipeline_configs.zimage import (
    ZImageCFGPolicy,
    ZImagePipelineConfig,
)
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.distributed.cfg_policy import CFGPolicy
from sglang.multimodal_gen.runtime.distributed.device_communicators.ipc_a2a_multi import (
    IpcPeerTimeoutError,
)
from sglang.multimodal_gen.runtime.entrypoints.openai import video_cancel
from sglang.multimodal_gen.runtime.managers import request_cancel
from sglang.multimodal_gen.runtime.managers.gpu_worker import GPUWorker
from sglang.multimodal_gen.runtime.managers.progress_reporter import ReportingTqdm
from sglang.multimodal_gen.runtime.managers.request_cancel import (
    CancelListener,
    resolve_surviving_indices,
)
from sglang.multimodal_gen.runtime.managers.request_cancel_error import (
    RequestCancelledError,
)
from sglang.multimodal_gen.runtime.managers.scheduler import Scheduler
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_dpm_solver_multistep import (
    DPMSolverMultistepScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_match_euler_discrete import (
    FlowMatchEulerDiscreteScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_flow_unipc_multistep import (
    FlowUniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.models.schedulers.scheduling_unipc_multistep import (
    UniPCMultistepScheduler,
)
from sglang.multimodal_gen.runtime.pipelines_core import batch_compaction
from sglang.multimodal_gen.runtime.pipelines_core import preview as preview_module
from sglang.multimodal_gen.runtime.pipelines_core.batch_compaction import (
    DynamicBatchLayout,
    can_compact_denoising_batch,
    compact_denoising_batch,
    compact_output_batch_after_forward,
)
from sglang.multimodal_gen.runtime.pipelines_core.preview import LatentPreviewer
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import OutputBatch, Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.denoising import (
    DenoisingContext,
    DenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    set_global_server_args,
)


class _FakeListener:
    def __init__(self, cancelled_ids=()):
        self.cancelled_ids = set(cancelled_ids)

    def _matches(self, request_id: str) -> bool:
        if request_id in self.cancelled_ids:
            return True
        parent, sep, idx = request_id.rpartition(":")
        return bool(sep and parent and idx.isdigit() and parent in self.cancelled_ids)

    def is_cancelled(self, request_ids):
        return bool(request_ids) and all(self._matches(rid) for rid in request_ids)

    def cancelled_mask(self, request_ids):
        return [rid is not None and self._matches(rid) for rid in request_ids]


class _TestableScheduler(Scheduler):
    """Lightweight Scheduler subclass avoiding ZMQ socket binding in unit tests."""

    def __init__(self, server_args, worker=None):
        self.server_args = server_args
        self.worker = worker
        self._async_output_save = False
        self._batching_max_size = 8
        self._batching_delay_s = 0.0
        self._inflight_finalizes = []
        self.metrics = None


class _TestableWorker(GPUWorker):
    """Lightweight GPUWorker subclass avoiding process/GPU setup in unit tests."""

    def __init__(self, server_args, pipeline=None):
        self.server_args = server_args
        self.pipeline = pipeline
        self.is_output_rank = True
        self.local_rank = 0
        self._realtime_sessions = SimpleNamespace(
            attach=lambda req: None,
            commit_actions=lambda reqs: None,
        )
        self._release_warmup_pool = lambda req: None
        self._record_output_peak_memory = lambda output_batch, is_warmup=False: None
        self._deferred_finalize = None
        self._async_output_save = False
        self.defer_cache_release = False


class _TinyDiT(nn.Module):
    """Sample-independent toy DiT that records per-call batch sizes."""

    def __init__(self, *, on_step=None, collective_all_reduce: bool = False):
        super().__init__()
        self.proj = nn.Linear(4, 4, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(
                torch.tensor(
                    [
                        [0.35, -0.15, 0.20, 0.10],
                        [0.10, 0.40, -0.25, 0.15],
                        [-0.20, 0.10, 0.30, 0.25],
                        [0.15, 0.20, -0.10, 0.35],
                    ],
                    dtype=torch.float32,
                )
            )
        self.recorded_batch_sizes: list[int] = []
        self.on_step = on_step
        self.collective_all_reduce = collective_all_reduce
        self._step_counter = 0

    def forward(
        self,
        hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        encoder_attention_mask: torch.Tensor | None = None,
        encoder_hidden_states_mask: torch.Tensor | None = None,
        guidance: torch.Tensor | None = None,
        **kwargs,
    ) -> torch.Tensor:
        del guidance, kwargs
        assert hidden_states.shape[0] == timestep.shape[0]
        assert hidden_states.shape[0] == encoder_hidden_states.shape[0]
        self.recorded_batch_sizes.append(int(hidden_states.shape[0]))
        if self.collective_all_reduce:
            # Cross-rank collective on dim-0-dependent tensor: any shape
            # mismatch across ranks immediately fails or deadlocks.
            synced = hidden_states.clone()
            dist.all_reduce(synced, op=dist.ReduceOp.SUM)
            hidden_states = synced / dist.get_world_size()

        mask = (
            encoder_hidden_states_mask
            if encoder_hidden_states_mask is not None
            else encoder_attention_mask
        )
        if mask is not None:
            weights = mask.to(encoder_hidden_states.dtype).unsqueeze(-1)
            cond = (encoder_hidden_states * weights).sum(dim=1) / weights.sum(
                dim=1
            ).clamp_min(1.0)
        else:
            cond = encoder_hidden_states.mean(dim=1)
        cond_proj = self.proj(cond)
        t_scale = (timestep.to(hidden_states.dtype) / 1000.0).view(
            -1, *([1] * (hidden_states.ndim - 1))
        )
        cond_view = cond_proj.view(
            hidden_states.shape[0],
            hidden_states.shape[1],
            *([1] * (hidden_states.ndim - 2)),
        )
        out = 0.25 * hidden_states + 0.5 * cond_view * (1.0 + t_scale)
        if self.on_step is not None:
            self.on_step(self._step_counter, hidden_states.shape[0])
        self._step_counter += 1
        return out


class _CustomStepDenoisingStage(DenoisingStage):
    """Subclass overriding _run_denoising_step without opting into compaction."""

    def _run_denoising_step(self, ctx, step, batch, server_args):
        super()._run_denoising_step(ctx, step, batch, server_args)


class _BeforeLoopMutatingStage(DenoisingStage):
    """Subclass mimicking MOSSImageDenoisingStage injecting branch kwargs."""

    def _before_denoising_loop(self, ctx, batch, server_args):
        super()._before_denoising_loop(ctx, batch, server_args)
        for branch in ctx.cfg_policy.branches:
            branch.kwargs["prepared_conditioning"] = SimpleNamespace(batch_samples=True)
            branch.kwargs["fuse_qkv"] = True


class _DummyStatefulScheduler:
    """Minimal unknown scheduler class exposing unrecognized per-sample state."""

    order = 1

    def __init__(
        self,
        *,
        unknown_state=None,
        noise_sampler=None,
    ):
        self.timesteps = torch.tensor([900.0, 600.0, 300.0], dtype=torch.float32)
        self.custom_history = unknown_state
        self.noise_sampler = noise_sampler

    def set_begin_index(self, begin_index: int = 0) -> None:
        del begin_index

    def scale_model_input(self, sample: torch.Tensor, timestep) -> torch.Tensor:
        del timestep
        return sample

    def step(self, model_output, timestep, sample, return_dict=False, **kwargs):
        del timestep, kwargs
        prev = sample - 0.1 * model_output
        return (prev,) if not return_dict else SimpleNamespace(prev_sample=prev)


def _make_stage(transformer, scheduler, stage_cls=DenoisingStage):
    stage = stage_cls(transformer=transformer, scheduler=scheduler)
    stage.set_component_residency_manager(
        SimpleNamespace(
            state=SimpleNamespace(stage_name="DenoisingStage"),
            component_name_for_module=lambda _module, phase: phase,
            begin_use=lambda *args, **kwargs: None,
            finish_active_use=lambda *args, **kwargs: None,
            forget_module=lambda *args, **kwargs: None,
        )
    )
    return stage


def _make_server_args(
    *,
    pipeline_config=None,
) -> ServerArgs:
    cfg = pipeline_config if pipeline_config is not None else WanT2V480PConfig()
    args = ServerArgs(
        model_path="dummy-wan",
        pipeline_config=cfg,
        disable_autocast=True,
    )
    set_global_server_args(args)
    return args


def _make_req(
    request_id: str,
    *,
    prompt: str | None = None,
    seed: int = 10,
    num_outputs_per_prompt: int = 1,
    num_inference_steps: int = 6,
    guidance_scale: float = 1.0,
    cancellable: bool = True,
    report_progress: bool = True,
    output_path: str | None = None,
    output_file_name: str | None = None,
    return_file_paths_only: bool = False,
) -> Req:
    req = Req(
        sampling_params=SamplingParams(
            prompt=prompt or f"prompt-{request_id}",
            seed=seed,
            request_id=request_id,
            num_outputs_per_prompt=num_outputs_per_prompt,
            num_inference_steps=num_inference_steps,
            guidance_scale=guidance_scale,
            output_path=output_path,
            output_file_name=output_file_name,
            return_file_paths_only=return_file_paths_only,
        ),
    )
    req.cancellable = cancellable
    req.report_progress = report_progress
    return req


def _build_scheduler(kind: str, num_steps: int):
    if kind == "flow_euler":
        sched = FlowMatchEulerDiscreteScheduler(shift=3.0)
        sched.set_timesteps(num_steps, device="cpu")
        return sched
    if kind == "flow_euler_stochastic":
        sched = FlowMatchEulerDiscreteScheduler(shift=3.0, stochastic_sampling=True)
        sched.set_timesteps(num_steps, device="cpu")
        return sched
    if kind == "flow_unipc":
        sched = FlowUniPCMultistepScheduler(shift=3.0, solver_order=2)
        sched.set_timesteps(num_steps, device="cpu")
        return sched
    if kind == "unipc":
        sched = UniPCMultistepScheduler(solver_order=2)
        sched.set_timesteps(num_steps, device="cpu")
        return sched
    if kind == "dpm_solver":
        sched = DPMSolverMultistepScheduler(solver_order=2)
        sched.set_timesteps(num_steps, device="cpu")
        return sched
    raise ValueError(f"Unknown scheduler kind: {kind}")


def _make_sample_inputs(
    sample_id: int,
    *,
    num_outputs: int = 1,
    base_seed: int = 100,
    do_cfg: bool = False,
):
    gen_cond = torch.Generator("cpu").manual_seed(1000 + sample_id)
    pos_embed = torch.randn(1, 5, 4, generator=gen_cond, dtype=torch.float32)
    neg_embed = (
        torch.randn(1, 5, 4, generator=gen_cond, dtype=torch.float32)
        if do_cfg
        else None
    )
    generators = []
    latents = []
    seeds = []
    for out_idx in range(num_outputs):
        s = base_seed + out_idx
        seeds.append(s)
        g = torch.Generator("cpu").manual_seed(s)
        latents.append(torch.randn(1, 4, 2, 2, 2, generator=g, dtype=torch.float32))
        generators.append(g)
    return pos_embed, neg_embed, torch.cat(latents, dim=0), seeds, generators


def _prepare_batch_for_denoise(
    req: Req,
    *,
    pos_embeds: torch.Tensor,
    neg_embeds: torch.Tensor | None,
    latents: torch.Tensor,
    seeds: list[int],
    generators: list[torch.Generator],
    scheduler,
) -> Req:
    req.prompt_embeds = [pos_embeds.clone()]
    req.negative_prompt_embeds = [neg_embeds.clone()] if neg_embeds is not None else []
    req.latents = latents.clone()
    req.raw_latent_shape = latents.shape
    req.seeds = list(seeds)
    req.generator = generators
    req.scheduler = scheduler
    req.timesteps = scheduler.timesteps.clone()
    req.num_inference_steps = len(scheduler.timesteps)
    return req


@pytest.fixture
def cancel_state(monkeypatch):
    listener = _FakeListener()
    monkeypatch.setattr(request_cancel, "_enabled", True)
    monkeypatch.setattr(request_cancel, "_listener", listener)
    monkeypatch.setattr(request_cancel, "model_parallel_is_initialized", lambda: False)
    monkeypatch.setattr(current_platform, "is_cpu", lambda: True)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)

    def set_cancelled(*request_ids):
        listener.cancelled_ids.clear()
        listener.cancelled_ids.update(request_ids)

    return set_cancelled


def _cancel_endpoint():
    return f"ipc:///tmp/sglang-compact-test-{uuid.uuid4().hex[:8]}"


def _deliver_cancel(publish, listener, request_id):
    for _ in range(500):
        try:
            publish(request_id)
        except video_cancel.CancelDeliveryError:
            pass
        if listener.is_cancelled([request_id]):
            return
        time.sleep(0.01)
    pytest.fail(f"Cancellation for {request_id!r} did not reach the listener")


def test_resolve_surviving_indices_and_split_output_ids(monkeypatch):
    endpoint = _cancel_endpoint()
    publisher = video_cancel.CancelPublisher(endpoint)
    context = zmq.Context()
    listener = CancelListener(context, endpoint)
    monkeypatch.setattr(request_cancel, "_enabled", True)
    monkeypatch.setattr(request_cancel, "_listener", listener)
    monkeypatch.setattr(request_cancel, "model_parallel_is_initialized", lambda: False)
    try:
        assert resolve_surviving_indices(["jobA", "jobB"]) is None

        _deliver_cancel(publisher.publish, listener, "jobA")
        assert resolve_surviving_indices(["jobA", "jobB", "jobC"]) == [1, 2]
        assert resolve_surviving_indices(["jobA:0", "jobA:1", "jobB:0"]) == [2]
        # Non-cancellable member is never dropped even if its id appears cancelled.
        assert resolve_surviving_indices(
            ["jobA", "jobA"], cancellable=[True, False]
        ) == [1]

        with pytest.raises(RequestCancelledError, match="jobA"):
            resolve_surviving_indices(["jobA:0", "jobA:1"])
    finally:
        context.destroy(linger=0)
        publisher.close()


def _gloo_agree_survivors(rank, init_file, driver_cancelled, result_dir):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        request_cancel._enabled = True
        # Rank 1 intentionally holds a conflicting view to prove rank 0 wins.
        if rank == 0:
            request_cancel._listener = _FakeListener(driver_cancelled)
        else:
            request_cancel._listener = _FakeListener(["b"])
        request_cancel.model_parallel_is_initialized = lambda: True
        request_cancel.get_replica_group = lambda: SimpleNamespace(
            world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD
        )
        ids = ["a", "b", "c", "d"]
        try:
            surviving = resolve_surviving_indices(ids)
            outcome = {
                "cancelled_all": False,
                "surviving": surviving,
                "surviving_ids": (
                    [ids[i] for i in surviving] if surviving is not None else ids
                ),
            }
        except RequestCancelledError:
            outcome = {"cancelled_all": True, "surviving": [], "surviving_ids": []}
        dist.barrier()
        with open(os.path.join(result_dir, f"rank-{rank}.json"), "w") as f:
            json.dump(outcome, f)
    finally:
        dist.destroy_process_group()


@pytest.mark.parametrize(
    "driver_cancelled,expected_cancelled_all,expected_ids",
    [
        ([], False, ["a", "b", "c", "d"]),
        (["a", "c"], False, ["b", "d"]),
        (["a", "b", "c", "d"], True, []),
    ],
)
def test_resolve_surviving_indices_multi_rank_gloo(
    tmp_path, driver_cancelled, expected_cancelled_all, expected_ids
):
    mp.spawn(
        _gloo_agree_survivors,
        args=(str(tmp_path / "init"), driver_cancelled, str(tmp_path)),
        nprocs=2,
    )
    outcomes = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)
    ]
    assert outcomes[0] == outcomes[1]
    assert outcomes[0]["cancelled_all"] is expected_cancelled_all
    assert outcomes[0]["surviving_ids"] == expected_ids


@pytest.mark.parametrize(
    "scheduler_kind",
    ["flow_euler", "flow_euler_stochastic", "flow_unipc", "unipc", "dpm_solver"],
)
@pytest.mark.parametrize("do_cfg", [False, True])
def test_partial_cancel_mid_denoise_shrinks_batch_and_matches_reference(
    cancel_state, scheduler_kind, do_cfg
):
    num_steps = 6
    guidance_scale = 5.0 if do_cfg else 1.0
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)

    # 1. Single-request reference run for jobB (seed=202).
    pos_b, neg_b, lat_b, seeds_b, gens_b = _make_sample_inputs(
        1, base_seed=202, do_cfg=do_cfg
    )
    ref_req = _prepare_batch_for_denoise(
        _make_req(
            "jobB",
            seed=202,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
        ),
        pos_embeds=pos_b,
        neg_embeds=neg_b,
        latents=lat_b,
        seeds=seeds_b,
        generators=gens_b,
        scheduler=_build_scheduler(scheduler_kind, num_steps),
    )
    ref_dit = _TinyDiT()
    ref_stage = _make_stage(ref_dit, ref_req.scheduler)
    ref_stage._denoise(ref_req, server_args)
    ref_latents = ref_req.latents.clone()

    # 2. No-cancellation batched run [A, B, C]: verify zero regression.
    reqs_no_cancel = [
        _make_req(
            "jobA",
            seed=101,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
        ),
        _make_req(
            "jobB",
            seed=202,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
        ),
        _make_req(
            "jobC",
            seed=303,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
        ),
    ]
    merged_full = sched_helper._try_merge_generation_reqs(reqs_no_cancel)
    assert merged_full is not None
    samples_full = [
        _make_sample_inputs(i, base_seed=req.seed, do_cfg=do_cfg)
        for i, req in enumerate(reqs_no_cancel)
    ]
    _prepare_batch_for_denoise(
        merged_full,
        pos_embeds=torch.cat([s[0] for s in samples_full], dim=0),
        neg_embeds=torch.cat([s[1] for s in samples_full], dim=0) if do_cfg else None,
        latents=torch.cat([s[2] for s in samples_full], dim=0),
        seeds=[seed for s in samples_full for seed in s[3]],
        generators=[g for s in samples_full for g in s[4]],
        scheduler=_build_scheduler(scheduler_kind, num_steps),
    )
    full_dit = _TinyDiT()
    full_stage = _make_stage(full_dit, merged_full.scheduler)
    full_stage._denoise(merged_full, server_args)
    assert full_dit.recorded_batch_sizes == [3] * (num_steps * (2 if do_cfg else 1))
    torch.testing.assert_close(
        merged_full.latents[1:2], ref_latents, atol=1e-6, rtol=1e-6
    )

    # 3. Partial-cancellation batched run: drop jobA after step 1, then jobC after step 3.
    reqs_partial = [
        _make_req(
            "jobA",
            seed=101,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            output_path="/tmp/out",
            output_file_name="jobA.mp4",
            return_file_paths_only=True,
        ),
        _make_req(
            "jobB",
            seed=202,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            output_path="/tmp/out",
            output_file_name="jobB.mp4",
            return_file_paths_only=True,
        ),
        _make_req(
            "jobC",
            seed=303,
            num_inference_steps=num_steps,
            guidance_scale=guidance_scale,
            output_path="/tmp/out",
            output_file_name="jobC.mp4",
            return_file_paths_only=True,
        ),
    ]
    merged_partial = sched_helper._try_merge_generation_reqs(reqs_partial)
    assert merged_partial is not None
    samples_partial = [
        _make_sample_inputs(i, base_seed=req.seed, do_cfg=do_cfg)
        for i, req in enumerate(reqs_partial)
    ]
    _prepare_batch_for_denoise(
        merged_partial,
        pos_embeds=torch.cat([s[0] for s in samples_partial], dim=0),
        neg_embeds=torch.cat([s[1] for s in samples_partial], dim=0)
        if do_cfg
        else None,
        latents=torch.cat([s[2] for s in samples_partial], dim=0),
        seeds=[seed for s in samples_partial for seed in s[3]],
        generators=[g for s in samples_partial for g in s[4]],
        scheduler=_build_scheduler(scheduler_kind, num_steps),
    )

    branches_per_step = 2 if do_cfg else 1

    def trigger_cancels(call_idx: int, _bsz: int):
        step_idx = call_idx // branches_per_step
        if step_idx == 1:
            cancel_state("jobA")
        elif step_idx == 3:
            cancel_state("jobA", "jobC")

    partial_dit = _TinyDiT(on_step=trigger_cancels)
    partial_stage = _make_stage(partial_dit, merged_partial.scheduler)
    partial_stage._denoise(merged_partial, server_args)

    expected_batch_sizes = (
        [3] * (2 * branches_per_step)
        + [2] * (2 * branches_per_step)
        + [1] * (2 * branches_per_step)
    )
    assert partial_dit.recorded_batch_sizes == expected_batch_sizes
    assert merged_partial.latents.shape[0] == 1
    assert merged_partial.raw_latent_shape[0] == 1
    assert merged_partial.extra["dynamic_batch_active_request_indices"] == [1]
    assert merged_partial.extra["dynamic_batch_output_paths"] == ["/tmp/out/jobB.mp4"]
    assert merged_partial.merged_request_ids == ["jobB"]
    torch.testing.assert_close(
        merged_partial.latents, ref_latents, atol=1e-6, rtol=1e-6
    )


def test_partial_cancel_before_step_zero_drops_before_first_step(cancel_state):
    num_steps = 4
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)

    pos_b, _, lat_b, seeds_b, gens_b = _make_sample_inputs(1, base_seed=55)
    ref_req = _prepare_batch_for_denoise(
        _make_req("jobB", seed=55, num_inference_steps=num_steps),
        pos_embeds=pos_b,
        neg_embeds=None,
        latents=lat_b,
        seeds=seeds_b,
        generators=gens_b,
        scheduler=_build_scheduler("flow_euler", num_steps),
    )
    ref_stage = _make_stage(_TinyDiT(), ref_req.scheduler)
    ref_stage._denoise(ref_req, server_args)

    reqs = [
        _make_req("jobA", seed=44, num_inference_steps=num_steps),
        _make_req("jobB", seed=55, num_inference_steps=num_steps),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=None,
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=[g for s in samples for g in s[4]],
        scheduler=_build_scheduler("flow_euler", num_steps),
    )

    # Cancel jobA before DenoisingStage even starts step 0.
    cancel_state("jobA")
    dit = _TinyDiT()
    stage = _make_stage(dit, merged.scheduler)
    stage._denoise(merged, server_args)

    assert dit.recorded_batch_sizes == [1] * num_steps
    assert merged.extra["dynamic_batch_active_request_indices"] == [1]
    torch.testing.assert_close(merged.latents, ref_req.latents, atol=1e-6, rtol=1e-6)


def test_partial_cancel_then_full_cancel_aborts_immediately(cancel_state):
    num_steps = 6
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req("jobA", seed=1, num_inference_steps=num_steps),
        _make_req("jobB", seed=2, num_inference_steps=num_steps),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=None,
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=[g for s in samples for g in s[4]],
        scheduler=_build_scheduler("flow_euler", num_steps),
    )

    def on_step(step_idx: int, _bsz: int):
        if step_idx == 0:
            cancel_state("jobA")
        elif step_idx == 2:
            cancel_state("jobA", "jobB")

    dit = _TinyDiT(on_step=on_step)
    stage = _make_stage(dit, merged.scheduler)
    with pytest.raises(RequestCancelledError, match="jobB"):
        stage._denoise(merged, server_args)

    assert dit.recorded_batch_sizes == [2, 1, 1]


def test_multi_output_jobs_preserve_conditioning_and_output_mapping(cancel_state):
    num_steps = 4
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)

    # Reference runs for jobA (2 outputs) and jobC (2 outputs).
    refs = {}
    for sample_idx, (rid, seed) in enumerate([("jobA", 10), ("jobC", 30)]):
        pos, neg, lat, seeds, gens = _make_sample_inputs(
            sample_idx * 2, num_outputs=2, base_seed=seed, do_cfg=True
        )
        req = _prepare_batch_for_denoise(
            _make_req(
                rid,
                seed=seed,
                num_outputs_per_prompt=2,
                num_inference_steps=num_steps,
                guidance_scale=3.0,
            ),
            pos_embeds=pos,
            neg_embeds=neg,
            latents=lat,
            seeds=seeds,
            generators=gens,
            scheduler=_build_scheduler("flow_unipc", num_steps),
        )
        stage = _make_stage(_TinyDiT(), req.scheduler)
        stage._denoise(req, server_args)
        refs[rid] = req.latents.clone()

    # Batched multi-output run [jobA(2), jobB(2), jobC(2)] = 6 outputs total.
    reqs = [
        _make_req(
            "jobA",
            seed=10,
            num_outputs_per_prompt=2,
            num_inference_steps=num_steps,
            guidance_scale=3.0,
            output_path="/tmp/multi",
            output_file_name="jobA.mp4",
            return_file_paths_only=True,
        ),
        _make_req(
            "jobB",
            seed=20,
            num_outputs_per_prompt=2,
            num_inference_steps=num_steps,
            guidance_scale=3.0,
            output_path="/tmp/multi",
            output_file_name="jobB.mp4",
            return_file_paths_only=True,
        ),
        _make_req(
            "jobC",
            seed=30,
            num_outputs_per_prompt=2,
            num_inference_steps=num_steps,
            guidance_scale=3.0,
            output_path="/tmp/multi",
            output_file_name="jobC.mp4",
            return_file_paths_only=True,
        ),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    samples = [
        _make_sample_inputs(i, num_outputs=2, base_seed=r.seed, do_cfg=True)
        for i, r in enumerate(reqs)
    ]
    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=torch.cat([s[1] for s in samples], dim=0),
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=[g for s in samples for g in s[4]],
        scheduler=_build_scheduler("flow_unipc", num_steps),
    )

    def cancel_job_b(call_idx: int, _bsz: int):
        if call_idx // 2 == 1:
            cancel_state("jobB")

    dit = _TinyDiT(on_step=cancel_job_b)
    stage = _make_stage(dit, merged.scheduler)
    stage._denoise(merged, server_args)

    # 2 steps at batch 6 (2 CFG branches each), then 2 steps at batch 4.
    assert dit.recorded_batch_sizes == [6, 6, 6, 6, 4, 4, 4, 4]
    assert merged.extra["dynamic_batch_active_request_indices"] == [0, 2]
    assert merged.extra["dynamic_batch_output_paths"] == [
        "/tmp/multi/jobA_0.mp4",
        "/tmp/multi/jobA_1.mp4",
        "/tmp/multi/jobC_0.mp4",
        "/tmp/multi/jobC_1.mp4",
    ]
    torch.testing.assert_close(merged.latents[0:2], refs["jobA"], atol=1e-6, rtol=1e-6)
    torch.testing.assert_close(merged.latents[2:4], refs["jobC"], atol=1e-6, rtol=1e-6)

    # Verify Scheduler._split_batched_output preserves per-job output mapping.
    output_batch = OutputBatch(
        output=merged.latents,
        output_file_paths=list(merged.extra["dynamic_batch_output_paths"]),
        active_request_indices=list(
            merged.extra["dynamic_batch_active_request_indices"]
        ),
    )
    split = sched_helper._split_batched_output(output_batch, reqs)
    assert split is not None and len(split) == 3
    assert not split[0].cancelled
    assert split[0].output_file_paths == [
        "/tmp/multi/jobA_0.mp4",
        "/tmp/multi/jobA_1.mp4",
    ]
    torch.testing.assert_close(split[0].output, refs["jobA"], atol=1e-6, rtol=1e-6)
    assert split[1].cancelled and "jobB" in split[1].error
    assert split[1].output is None and split[1].output_file_paths is None
    assert not split[2].cancelled
    assert split[2].output_file_paths == [
        "/tmp/multi/jobC_0.mp4",
        "/tmp/multi/jobC_1.mp4",
    ]
    torch.testing.assert_close(split[2].output, refs["jobC"], atol=1e-6, rtol=1e-6)


def test_split_output_request_ids_drop_all_outputs_of_cancelled_parent(cancel_state):
    num_steps = 3
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req("jobA:0", seed=1, num_inference_steps=num_steps),
        _make_req("jobA:1", seed=2, num_inference_steps=num_steps),
        _make_req("jobB:0", seed=3, num_inference_steps=num_steps),
        _make_req("jobB:1", seed=4, num_inference_steps=num_steps),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=None,
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=[g for s in samples for g in s[4]],
        scheduler=_build_scheduler("flow_euler", num_steps),
    )

    def cancel_parent(step_idx: int, _bsz: int):
        if step_idx == 0:
            cancel_state("jobA")

    dit = _TinyDiT(on_step=cancel_parent)
    stage = _make_stage(dit, merged.scheduler)
    stage._denoise(merged, server_args)

    assert dit.recorded_batch_sizes == [4, 2, 2]
    assert merged.extra["dynamic_batch_active_request_indices"] == [2, 3]
    split = sched_helper._split_batched_output(
        OutputBatch(
            output=merged.latents,
            active_request_indices=list(
                merged.extra["dynamic_batch_active_request_indices"]
            ),
        ),
        reqs,
    )
    assert split is not None
    assert [o.cancelled for o in split] == [True, True, False, False]
    assert split[2].output.shape[0] == 1 and split[3].output.shape[0] == 1


def test_qwen_cond_kwargs_sp_raw_shape_progress_and_preview(cancel_state):
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req("jobA", seed=1, num_outputs_per_prompt=2, num_inference_steps=4),
        _make_req("jobB", seed=2, num_outputs_per_prompt=2, num_inference_steps=4),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    merged.prompt_embeds = [torch.randn(4, 6, 4)]
    merged.prompt_embeds_mask = [
        torch.tensor(
            [
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 1, 1, 1],
                [1, 1, 1, 0, 0, 0],
                [1, 1, 1, 0, 0, 0],
            ],
            dtype=torch.bool,
        )
    ]
    merged.prompt_seq_lens = [[6, 6, 3, 3]]
    merged.latents = torch.randn(4, 4, 2, 2, 2)
    # Simulate SP: raw_latent_shape holds unsharded temporal dim 8 while local latents has 2.
    merged.raw_latent_shape = torch.Size((4, 4, 8, 2, 2))
    merged.generator = [torch.Generator("cpu").manual_seed(i) for i in range(4)]

    # Shared freqs_cis has length 2 (cos, sin) matching prompt count 2: must NEVER be sliced.
    shared_cos = torch.randn(10, 4)
    shared_sin = torch.randn(10, 4)
    pos_kwargs = {
        "encoder_hidden_states": merged.prompt_embeds[0],
        "encoder_hidden_states_mask": merged.prompt_embeds_mask[0],
        "txt_seq_lens": [6, 6, 3, 3],
        "img_shapes": [[(1, 2, 2)], [(1, 2, 2)], [(1, 3, 3)], [(1, 3, 3)]],
        "freqs_cis": (shared_cos, shared_sin),
    }
    policy = CFGPolicy().build(merged, {}, pos_kwargs, {})
    scheduler = _build_scheduler("flow_euler", 4)
    ctx = DenoisingContext(
        scheduler=scheduler,
        extra_step_kwargs={"generator": list(merged.generator)},
        target_dtype=torch.float32,
        autocast_enabled=False,
        timesteps=scheduler.timesteps,
        num_inference_steps=4,
        num_warmup_steps=0,
        image_kwargs={},
        pos_cond_kwargs=pos_kwargs,
        neg_cond_kwargs={},
        latents=merged.latents,
        boundary_timestep=None,
        z=None,
        reserved_frames_mask=None,
        seq_len=None,
        guidance=torch.ones(4),
        is_warmup=False,
        cfg_policy=policy,
        trajectory_latents=[merged.latents.clone()],
        extra={
            "preview_x0": torch.randn(4, 4, 2, 2, 2),
            "cfg_gate_state": {"delta": (torch.randn(4, 4, 2, 2, 2),)},
        },
    )
    stage = DenoisingStage(transformer=_TinyDiT(), scheduler=scheduler)

    reported = []
    reporter = SimpleNamespace(
        step=lambda request_ids, completed, total: reported.append(list(request_ids))
    )
    pbar = ReportingTqdm(
        total=4,
        disable=True,
        reporter=reporter,
        request_ids=merged.client_request_ids(),
    )
    previewer = LatentPreviewer(
        decoder=SimpleNamespace(device=torch.device("cpu")),
        interval=1,
        num_steps=4,
        request_ids=merged.client_request_ids(),
        fps=16,
        reporter=reporter,
        num_outputs_per_request=[2, 2],
    )

    cancel_state("jobA")
    res = compact_denoising_batch(
        stage, ctx, merged, server_args, progress_bar=pbar, previewer=previewer
    )
    assert res.compacted and res.old_output_count == 4 and res.new_output_count == 2
    # SP unsharded temporal dim 8 is preserved; only batch dim shrunk 4 -> 2.
    assert merged.raw_latent_shape == torch.Size((2, 4, 8, 2, 2))
    # Shared freqs_cis tuple untouched.
    assert ctx.pos_cond_kwargs["freqs_cis"][0] is shared_cos
    assert ctx.pos_cond_kwargs["freqs_cis"][1] is shared_sin
    # Mask, seq_lens, img_shapes, and CFGPolicy branches all compacted.
    assert ctx.pos_cond_kwargs["txt_seq_lens"] == [3, 3]
    assert ctx.pos_cond_kwargs["img_shapes"] == [[(1, 3, 3)], [(1, 3, 3)]]
    assert ctx.pos_cond_kwargs["encoder_hidden_states_mask"].shape == (2, 6)
    assert ctx.cfg_policy.branches[0].kwargs["encoder_hidden_states"].shape[0] == 2
    assert ctx.extra["preview_x0"].shape[0] == 2
    assert ctx.extra["cfg_gate_state"]["delta"][0].shape[0] == 2
    assert ctx.trajectory_latents[0].shape[0] == 2

    # Progress bar and previewer now target only surviving jobB.
    pbar.update(1)
    assert reported == [["jobB"]]
    assert previewer._targets(2) == [("jobB", 0), ("jobB", 1)]
    pbar.close()


@pytest.mark.parametrize("batch_size,seq_lens", [(2, [70, 20]), (32, [32] * 32)])
def test_real_zimage_ragged_list_captions_fall_back_safely(
    cancel_state, batch_size, seq_lens
):
    """Real ZImagePipelineConfig list[2D Tensor] captions must fall back cleanly
    even when batch_size == seq_len (e.g. B=32, seq_len=32)."""
    zimage_cfg = ZImagePipelineConfig()
    server_args = _make_server_args(pipeline_config=zimage_cfg)
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req(f"job{i}", seed=i + 1, num_inference_steps=3)
        for i in range(batch_size)
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    max_seq = max(seq_lens)
    merged.prompt_embeds = [torch.randn(batch_size, max_seq, 4)]
    merged.prompt_seq_lens = [list(seq_lens)]
    merged.latents = torch.randn(batch_size, 4, 2, 2, 2)
    merged.raw_latent_shape = merged.latents.shape
    merged.generator = [
        torch.Generator("cpu").manual_seed(i) for i in range(batch_size)
    ]

    pos_embeds = zimage_cfg.get_pos_prompt_embeds(merged)
    assert isinstance(pos_embeds, list) and len(pos_embeds) == batch_size
    assert all(t.ndim == 2 for t in pos_embeds)

    scheduler = _build_scheduler("flow_euler", 3)
    pos_kwargs = {
        "encoder_hidden_states": pos_embeds,
        "freqs_cis": (torch.randn(max_seq, 4), torch.randn(8, 4)),
    }
    # Test both ZImageCFGPolicy and standard CFGPolicy with 2D-list embeddings:
    # neither may mis-slice token rows when B == seq_len.
    for policy_cls in (ZImageCFGPolicy, CFGPolicy):
        policy = policy_cls().build(merged, {}, pos_kwargs, {})
        ctx = DenoisingContext(
            scheduler=scheduler,
            extra_step_kwargs={"generator": list(merged.generator)},
            target_dtype=torch.float32,
            autocast_enabled=False,
            timesteps=scheduler.timesteps,
            num_inference_steps=3,
            num_warmup_steps=0,
            image_kwargs={},
            pos_cond_kwargs=pos_kwargs,
            neg_cond_kwargs={},
            latents=merged.latents,
            boundary_timestep=None,
            z=None,
            reserved_frames_mask=None,
            seq_len=None,
            guidance=None,
            is_warmup=False,
            cfg_policy=policy,
        )
        stage = _make_stage(_TinyDiT(), scheduler)
        assert not can_compact_denoising_batch(stage, ctx, merged, server_args)
        cancel_state("job0")
        res = compact_denoising_batch(stage, ctx, merged, server_args)
        assert not res.compacted
        assert len(ctx.pos_cond_kwargs["encoder_hidden_states"]) == batch_size
        assert (
            ctx.pos_cond_kwargs["encoder_hidden_states"][0].shape == pos_embeds[0].shape
        )


def test_mixed_report_progress_preview_no_leak_and_no_synthetic_progress_id(
    cancel_state, monkeypatch
):
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req("jobA", seed=1, report_progress=False, cancellable=False),
        _make_req("jobB", seed=2, report_progress=True, cancellable=True),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    assert merged is not None
    merged.sampling_params.preview_interval = 1

    decoded_batches = []
    sent_previews = []

    class _RecordingDecoder:
        device = torch.device("cpu")
        spatial_upscale = 1

        def decode(self, latents, chunk_bytes=0):
            del chunk_bytes
            decoded_batches.append(latents.clone())
            return torch.zeros(latents.shape[0], 3, 4, 4, dtype=torch.float32)

    def _record_progress(request_ids, completed, total):
        del completed, total
        for rid in request_ids:
            sent_previews.append(("progress", rid))

    reporter = SimpleNamespace(
        step=_record_progress,
        preview=lambda **kw: sent_previews.append(
            ("preview", kw["request_id"], kw["output_index"])
        ),
    )
    monkeypatch.setattr(
        preview_module, "get_light_decoder", lambda _c: _RecordingDecoder()
    )
    monkeypatch.setattr(preview_module, "get_progress_reporter", lambda: reporter)
    monkeypatch.setattr(
        preview_module, "encode_preview", lambda _pix, _fps: (b"jpg", "image/jpeg")
    )

    previewer = LatentPreviewer.for_request(merged, num_steps=4)
    assert previewer is not None
    assert previewer.has_targets
    assert previewer._sample_targets(2) == [(1, "jobB", 0)]

    # Submit latents with distinct values for jobA (0.0) and jobB (1.0):
    # only jobB's latent (index 1) may be decoded and sent.
    latents = torch.stack([torch.zeros(3, 4, 4), torch.ones(3, 4, 4)], dim=0)
    previewer.submit(0, latents)
    assert previewer._inflight is not None
    previewer._inflight.result(timeout=10)
    assert len(decoded_batches) == 1 and decoded_batches[0].shape[0] == 1
    assert torch.all(decoded_batches[0] == 1.0)
    assert sent_previews == [("preview", "jobB", 0)]

    # Now cancel jobB so only non-reporting jobA survives:
    # ReportingTqdm must NOT leak synthetic "dynamic_batch::..." id, and
    # previewer.has_targets becomes False.
    sent_previews.clear()
    scheduler = _build_scheduler("flow_euler", 4)
    merged.prompt_embeds = [torch.randn(2, 5, 4)]
    merged.latents = torch.randn(2, 4, 2, 2, 2)
    merged.raw_latent_shape = merged.latents.shape
    merged.generator = [torch.Generator("cpu").manual_seed(i) for i in range(2)]
    pos_kwargs = {"encoder_hidden_states": merged.prompt_embeds[0]}
    ctx = DenoisingContext(
        scheduler=scheduler,
        extra_step_kwargs={"generator": list(merged.generator)},
        target_dtype=torch.float32,
        autocast_enabled=False,
        timesteps=scheduler.timesteps,
        num_inference_steps=4,
        num_warmup_steps=0,
        image_kwargs={},
        pos_cond_kwargs=pos_kwargs,
        neg_cond_kwargs={},
        latents=merged.latents,
        boundary_timestep=None,
        z=None,
        reserved_frames_mask=None,
        seq_len=None,
        guidance=None,
        is_warmup=False,
        cfg_policy=CFGPolicy().build(merged, {}, pos_kwargs, {}),
    )
    stage = _make_stage(_TinyDiT(), scheduler)
    pbar = ReportingTqdm(total=4, disable=True, reporter=reporter, request_ids=["jobB"])

    cancel_state("jobB")
    res = compact_denoising_batch(
        stage, ctx, merged, server_args, progress_bar=pbar, previewer=previewer
    )
    assert res.compacted and res.new_request_count == 1
    assert pbar._request_ids == []
    assert not previewer.has_targets
    pbar.update(1)
    assert sent_previews == []
    pbar.close()


@pytest.mark.parametrize(
    "reason",
    [
        "bcg",
        "torch_compile",
        "cache_dit",
        "teacache",
        "spectrum",
        "shared_generator",
        "custom_stage",
        "before_loop_branch_kwarg",
        "unknown_cond_kwarg",
        "unknown_scheduler_state",
        "unknown_scheduler_1d_tensor",
        "unknown_scheduler_list",
        "unknown_scheduler_minimal",
        "noise_sampler",
    ],
)
def test_fallback_keeps_running_on_partial_cancel_and_stops_on_full_cancel(
    cancel_state, reason
):
    num_steps = 4
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)
    reqs = [
        _make_req("jobA", seed=1, num_inference_steps=num_steps),
        _make_req("jobB", seed=2, num_inference_steps=num_steps),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    if reason == "teacache":
        merged.enable_teacache = True
    if reason == "spectrum":
        merged.enable_spectrum = True

    samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
    if reason == "unknown_scheduler_state":
        scheduler = _DummyStatefulScheduler(unknown_state=torch.randn(2, 4))
    elif reason == "unknown_scheduler_1d_tensor":
        scheduler = _DummyStatefulScheduler(unknown_state=torch.tensor([1.0, 2.0]))
    elif reason == "unknown_scheduler_list":
        scheduler = _DummyStatefulScheduler(unknown_state=["stateA", "stateB"])
    elif reason == "unknown_scheduler_minimal":
        scheduler = _DummyStatefulScheduler()
    elif reason == "noise_sampler":
        scheduler = _DummyStatefulScheduler(noise_sampler=lambda *a, **kw: None)
    else:
        scheduler = _build_scheduler("flow_euler", num_steps)

    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=None,
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=(
            torch.Generator("cpu").manual_seed(7)
            if reason == "shared_generator"
            else [g for s in samples for g in s[4]]
        ),
        scheduler=scheduler,
    )

    if reason == "custom_stage":
        stage_cls = _CustomStepDenoisingStage
    elif reason == "before_loop_branch_kwarg":
        stage_cls = _BeforeLoopMutatingStage
    else:
        stage_cls = DenoisingStage
    dit = _TinyDiT()
    stage = _make_stage(dit, scheduler, stage_cls=stage_cls)
    if reason == "bcg":
        server_args.enable_breakable_cuda_graph = True
    if reason == "torch_compile":
        server_args.enable_torch_compile = True
        stage._maybe_torch_compile = lambda _module: None
    if reason == "cache_dit":
        stage._cache_dit_enabled = True

    ctx = stage._prepare_denoising_loop(merged, server_args)
    if reason == "bcg":
        stage._bcg_runners[(id(dit), stage._mounted_quality)] = lambda **kw: dit(**kw)
    if reason == "unknown_cond_kwarg":
        ctx.pos_cond_kwargs["custom_per_sample_feat"] = torch.randn(2, 3)
        ctx.cfg_policy = CFGPolicy().build(
            merged, ctx.image_kwargs, ctx.pos_cond_kwargs, ctx.neg_cond_kwargs
        )

    assert not can_compact_denoising_batch(stage, ctx, merged, server_args)

    # Partial cancel: falls back to full-batch execution without crashing.
    cancel_state("jobA")
    stage._run_denoising_loop(ctx, merged, server_args)
    assert dit.recorded_batch_sizes == [2] * len(ctx.timesteps)
    assert merged.extra["dynamic_batch_active_request_indices"] == [0, 1]
    if reason == "before_loop_branch_kwarg":
        # Branch kwargs added in _before_denoising_loop must stay intact.
        assert ctx.cfg_policy.branches[0].kwargs.get("fuse_qkv") is True
        assert "prepared_conditioning" in ctx.cfg_policy.branches[0].kwargs

    # Full cancel before step 0: aborts immediately without wasting a step.
    dit.recorded_batch_sizes.clear()
    cancel_state("jobA", "jobB")
    ctx_full = stage._prepare_denoising_loop(merged, server_args)
    if reason == "unknown_cond_kwarg":
        ctx_full.pos_cond_kwargs["custom_per_sample_feat"] = torch.randn(2, 3)
        ctx_full.cfg_policy = CFGPolicy().build(
            merged,
            ctx_full.image_kwargs,
            ctx_full.pos_cond_kwargs,
            ctx_full.neg_cond_kwargs,
        )
    with pytest.raises(RequestCancelledError):
        stage._run_denoising_loop(ctx_full, merged, server_args)
    assert dit.recorded_batch_sizes == []

    # Mid-loop full cancel after an earlier partial-cancel fallback still stops
    # cleanly right after the step where the last member is cancelled.
    dit.recorded_batch_sizes.clear()
    dit._step_counter = 0
    cancel_state("jobA")
    dit.on_step = lambda step_idx, _bsz: (
        cancel_state("jobA", "jobB") if step_idx == 0 else None
    )
    ctx_mid_full = stage._prepare_denoising_loop(merged, server_args)
    if reason == "unknown_cond_kwarg":
        ctx_mid_full.pos_cond_kwargs["custom_per_sample_feat"] = torch.randn(2, 3)
        ctx_mid_full.cfg_policy = CFGPolicy().build(
            merged,
            ctx_mid_full.image_kwargs,
            ctx_mid_full.pos_cond_kwargs,
            ctx_mid_full.neg_cond_kwargs,
        )
    with pytest.raises(RequestCancelledError):
        stage._run_denoising_loop(ctx_mid_full, merged, server_args)
    assert dit.recorded_batch_sizes == [2]


def _gloo_denoise_compaction_worker(rank, init_file, result_dir):
    torch.backends.mps.is_available = lambda: False
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        num_steps = 5
        server_args = _make_server_args()
        sched_helper = _TestableScheduler(server_args)
        group = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)

        listener = _FakeListener()
        request_cancel._enabled = True
        request_cancel._listener = listener if rank == 0 else None
        request_cancel.model_parallel_is_initialized = lambda: True
        request_cancel.get_replica_group = lambda: group
        batch_compaction.model_parallel_is_initialized = lambda: True
        batch_compaction.get_replica_group = lambda: group

        vote_calls = 0
        orig_vote = batch_compaction._agree_can_compact_across_replica

        def counting_vote(local_can_compact: bool) -> bool:
            nonlocal vote_calls
            vote_calls += 1
            return orig_vote(local_can_compact)

        batch_compaction._agree_can_compact_across_replica = counting_vote

        # Reference run for jobB alone (with same multi-rank collective).
        pos_b, _, lat_b, seeds_b, gens_b = _make_sample_inputs(1, base_seed=202)
        ref_req = _prepare_batch_for_denoise(
            _make_req("jobB", seed=202, num_inference_steps=num_steps),
            pos_embeds=pos_b,
            neg_embeds=None,
            latents=lat_b,
            seeds=seeds_b,
            generators=gens_b,
            scheduler=_build_scheduler("flow_unipc", num_steps),
        )
        ref_dit = _TinyDiT(collective_all_reduce=True)
        _make_stage(ref_dit, ref_req.scheduler)._denoise(ref_req, server_args)

        reqs = [
            _make_req("jobA", seed=101, num_inference_steps=num_steps),
            _make_req("jobB", seed=202, num_inference_steps=num_steps),
            _make_req("jobC", seed=303, num_inference_steps=num_steps),
        ]
        merged = sched_helper._try_merge_generation_reqs(reqs)
        samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
        _prepare_batch_for_denoise(
            merged,
            pos_embeds=torch.cat([s[0] for s in samples], dim=0),
            neg_embeds=None,
            latents=torch.cat([s[2] for s in samples], dim=0),
            seeds=[seed for s in samples for seed in s[3]],
            generators=[g for s in samples for g in s[4]],
            scheduler=_build_scheduler("flow_unipc", num_steps),
        )

        def on_step(step_idx: int, _bsz: int):
            # Only rank 0 receives cancellations; rank 1 must follow via gloo broadcast.
            if rank == 0:
                if step_idx == 1:
                    listener.cancelled_ids.add("jobA")
                elif step_idx == 3:
                    listener.cancelled_ids.add("jobC")

        dit = _TinyDiT(on_step=on_step, collective_all_reduce=True)
        _make_stage(dit, merged.scheduler)._denoise(merged, server_args)
        max_diff = float((merged.latents - ref_req.latents).abs().max().item())
        dist.barrier()
        with open(os.path.join(result_dir, f"rank-{rank}.json"), "w") as f:
            json.dump(
                {
                    "batch_sizes": dit.recorded_batch_sizes,
                    "active_indices": merged.extra[
                        "dynamic_batch_active_request_indices"
                    ],
                    "max_diff": max_diff,
                    "vote_calls": vote_calls,
                },
                f,
            )
    finally:
        dist.destroy_process_group()


def test_multi_rank_denoising_compaction_gloo(tmp_path):
    mp.spawn(
        _gloo_denoise_compaction_worker,
        args=(str(tmp_path / "init"), str(tmp_path)),
        nprocs=2,
    )
    results = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)
    ]
    assert results[0]["batch_sizes"] == [3, 3, 2, 2, 1]
    assert results[1]["batch_sizes"] == [3, 3, 2, 2, 1]
    assert results[0]["active_indices"] == [1]
    assert results[1]["active_indices"] == [1]
    assert results[0]["max_diff"] < 1e-6
    assert results[1]["max_diff"] < 1e-6
    # Compaction eligibility vote runs only on the 2 steps with a partial cancel.
    assert results[0]["vote_calls"] == 2
    assert results[1]["vote_calls"] == 2


def test_end_to_end_scheduler_worker_partial_post_decode_and_error(
    cancel_state, monkeypatch
):
    server_args = _make_server_args()
    saved_calls: list[tuple[list[str] | None, int]] = []

    def fake_save_output_paths(req: Req, output_batch: OutputBatch) -> None:
        paths = list(req.extra.get("dynamic_batch_output_paths") or [])
        saved_calls.append((paths, int(output_batch.output.shape[0])))
        output_batch.output_file_paths = paths
        output_batch.output = None

    # Case 1: Mid-denoise cancel of jobB + post-decode cancel of jobA -> only jobC saved.
    def forward_decode_cancel(req: Req, _args) -> OutputBatch:
        # Simulate denoising having already compacted out jobB (index 1).
        layout = DynamicBatchLayout.from_req(req)
        assert layout is not None
        req.extra["dynamic_batch_active_request_indices"] = [0, 2]
        req.extra["dynamic_batch_output_paths"] = [
            "/tmp/e2e/jobA_0.mp4",
            "/tmp/e2e/jobA_1.mp4",
            "/tmp/e2e/jobC_0.mp4",
            "/tmp/e2e/jobC_1.mp4",
        ]
        req.merged_request_ids = ["jobA", "jobC"]
        # Now jobA is cancelled during decoding, before output finalization.
        cancel_state("jobA", "jobB")
        return OutputBatch(
            output=torch.arange(4, dtype=torch.float32).view(4, 1),
            trajectory_decoded=[
                torch.arange(4, dtype=torch.float32).view(4, 1),
                torch.arange(4, dtype=torch.float32).view(4, 1),
            ],
        )

    worker = _TestableWorker(
        server_args,
        pipeline=SimpleNamespace(forward=forward_decode_cancel),
    )
    monkeypatch.setattr(worker, "_save_output_paths", fake_save_output_paths)
    scheduler = _TestableScheduler(server_args, worker=worker)
    scheduler.worker.is_sleeping = lambda: False

    reqs = [
        _make_req(
            rid,
            seed=i + 1,
            num_outputs_per_prompt=2,
            output_path="/tmp/e2e",
            output_file_name=f"{rid}.mp4",
            return_file_paths_only=True,
        )
        for i, rid in enumerate(("jobA", "jobB", "jobC"))
    ]
    outputs = scheduler._handle_generation(reqs)

    assert saved_calls == [(["/tmp/e2e/jobC_0.mp4", "/tmp/e2e/jobC_1.mp4"], 2)]
    assert [o.cancelled for o in outputs] == [True, True, False]
    assert outputs[2].output_file_paths == [
        "/tmp/e2e/jobC_0.mp4",
        "/tmp/e2e/jobC_1.mp4",
    ]

    # Case 2: Mid-denoise cancel of jobA, then surviving jobB hits fatal_error.
    cancel_state()

    def forward_fail_after_compact(req: Req, _args) -> OutputBatch:
        req.extra["dynamic_batch_active_request_indices"] = [1]
        req.merged_request_ids = ["jobB"]
        raise IpcPeerTimeoutError("peer timed out on survivor")

    worker.pipeline = SimpleNamespace(forward=forward_fail_after_compact)
    reqs_err = [_make_req("jobA", seed=1), _make_req("jobB", seed=2)]
    err_outputs = scheduler._handle_generation(reqs_err)
    assert err_outputs[0].cancelled and "jobA" in err_outputs[0].error
    assert err_outputs[0].fatal_error is None
    assert not err_outputs[1].cancelled
    assert "peer timed out on survivor" in err_outputs[1].error
    assert err_outputs[1].fatal_error == "peer timed out on survivor"


def _gloo_rank_local_fallback_worker(rank, init_file, result_dir):
    torch.backends.mps.is_available = lambda: False
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        server_args = _make_server_args()
        sched_helper = _TestableScheduler(server_args)
        group = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
        listener = _FakeListener(["jobA"])
        request_cancel._enabled = True
        request_cancel._listener = listener if rank == 0 else None
        request_cancel.model_parallel_is_initialized = lambda: True
        request_cancel.get_replica_group = lambda: group
        batch_compaction.model_parallel_is_initialized = lambda: True
        batch_compaction.get_replica_group = lambda: group

        vote_calls = 0
        orig_vote = batch_compaction._agree_can_compact_across_replica

        def counting_vote(local_can_compact: bool) -> bool:
            nonlocal vote_calls
            vote_calls += 1
            return orig_vote(local_can_compact)

        batch_compaction._agree_can_compact_across_replica = counting_vote

        reqs = [
            _make_req("jobA", seed=1, num_inference_steps=3),
            _make_req("jobB", seed=2, num_inference_steps=3),
        ]
        merged = sched_helper._try_merge_generation_reqs(reqs)
        samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
        _prepare_batch_for_denoise(
            merged,
            pos_embeds=torch.cat([s[0] for s in samples], dim=0),
            neg_embeds=None,
            latents=torch.cat([s[2] for s in samples], dim=0),
            seeds=[seed for s in samples for seed in s[3]],
            generators=[g for s in samples for g in s[4]],
            scheduler=_build_scheduler("flow_euler", 3),
        )
        dit = _TinyDiT(collective_all_reduce=True)
        stage = _make_stage(dit, merged.scheduler)
        ctx = stage._prepare_denoising_loop(merged, server_args)
        # Simulate TI2V + SP asymmetry: rank 0 holds ctx.z while rank 1 has None.
        if rank == 0:
            ctx.z = torch.zeros_like(ctx.latents)
        else:
            ctx.z = None

        # Partial cancel: both ranks must agree to fall back (zero deadlock).
        stage._run_denoising_loop(ctx, merged, server_args)
        partial_batch_sizes = list(dit.recorded_batch_sizes)
        votes_after_partial = vote_calls

        # Full cancel: both ranks must abort before step 0 without voting.
        if rank == 0:
            listener.cancelled_ids.add("jobB")
        dit.recorded_batch_sizes.clear()
        ctx2 = stage._prepare_denoising_loop(merged, server_args)
        if rank == 0:
            ctx2.z = torch.zeros_like(ctx2.latents)
        try:
            stage._run_denoising_loop(ctx2, merged, server_args)
            aborted = False
        except RequestCancelledError:
            aborted = True
        dist.barrier()
        with open(os.path.join(result_dir, f"rank-{rank}.json"), "w") as f:
            json.dump(
                {
                    "partial_batch_sizes": partial_batch_sizes,
                    "aborted": aborted,
                    "full_cancel_batch_sizes": list(dit.recorded_batch_sizes),
                    "votes_on_full_cancel": vote_calls - votes_after_partial,
                },
                f,
            )
    finally:
        dist.destroy_process_group()


def test_multi_rank_rank_local_predicate_divergence_agrees_on_fallback_gloo(tmp_path):
    mp.spawn(
        _gloo_rank_local_fallback_worker,
        args=(str(tmp_path / "init"), str(tmp_path)),
        nprocs=2,
    )
    results = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)
    ]
    assert results[0] == results[1]
    assert results[0]["partial_batch_sizes"] == [2, 2, 2]
    assert results[0]["aborted"] is True
    assert results[0]["full_cancel_batch_sizes"] == []
    assert results[0]["votes_on_full_cancel"] == 0


def test_heun_partial_cancel_on_first_order_substep_compacts_on_next_substep(
    cancel_state,
):
    """2nd-order predictor-corrector schedulers temporarily hold batch-sized
    substep state on odd indices and clear it on even indices; a partial cancel
    landing on a first-order substep must still compact on the next substep."""
    from diffusers import HeunDiscreteScheduler

    num_steps = 4
    server_args = _make_server_args()
    sched_helper = _TestableScheduler(server_args)

    def make_heun():
        sched = HeunDiscreteScheduler()
        sched.set_timesteps(num_steps, device="cpu")
        return sched

    pos_b, _, lat_b, seeds_b, gens_b = _make_sample_inputs(1, base_seed=202)
    ref_req = _prepare_batch_for_denoise(
        _make_req("jobB", seed=202, num_inference_steps=num_steps),
        pos_embeds=pos_b,
        neg_embeds=None,
        latents=lat_b,
        seeds=seeds_b,
        generators=gens_b,
        scheduler=make_heun(),
    )
    _make_stage(_TinyDiT(), ref_req.scheduler)._denoise(ref_req, server_args)

    reqs = [
        _make_req("jobA", seed=101, num_inference_steps=num_steps),
        _make_req("jobB", seed=202, num_inference_steps=num_steps),
    ]
    merged = sched_helper._try_merge_generation_reqs(reqs)
    samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
    _prepare_batch_for_denoise(
        merged,
        pos_embeds=torch.cat([s[0] for s in samples], dim=0),
        neg_embeds=None,
        latents=torch.cat([s[2] for s in samples], dim=0),
        seeds=[seed for s in samples for seed in s[3]],
        generators=[g for s in samples for g in s[4]],
        scheduler=make_heun(),
    )

    def cancel_on_first_order_substep(step_idx: int, _bsz: int):
        # Step 0 sets prev_derivative/sample (non-compactable); step 1 clears them.
        if step_idx == 0:
            cancel_state("jobA")

    dit = _TinyDiT(on_step=cancel_on_first_order_substep)
    _make_stage(dit, merged.scheduler)._denoise(merged, server_args)

    # Heun with num_steps=4 has 7 substeps: substeps 0 and 1 run at batch 2,
    # then compaction happens after substep 1 so substeps 2..6 run at batch 1.
    assert dit.recorded_batch_sizes == [2, 2, 1, 1, 1, 1, 1]
    assert merged.extra["dynamic_batch_active_request_indices"] == [1]
    torch.testing.assert_close(merged.latents, ref_req.latents, atol=1e-6, rtol=1e-6)


def _gloo_no_cancel_collective_worker(rank, init_file, result_dir):
    torch.backends.mps.is_available = lambda: False
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        num_steps = 4
        server_args = _make_server_args()
        sched_helper = _TestableScheduler(server_args)
        group = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
        listener = _FakeListener()
        request_cancel._enabled = True
        request_cancel._listener = listener if rank == 0 else None
        request_cancel.model_parallel_is_initialized = lambda: True
        request_cancel.get_replica_group = lambda: group
        batch_compaction.model_parallel_is_initialized = lambda: True
        batch_compaction.get_replica_group = lambda: group

        counts = {
            "broadcast": 0,
            "vote_calls": 0,
            "vote_all_reduce": 0,
            "can_compact": 0,
        }
        orig_broadcast = dist.broadcast
        orig_all_reduce = dist.all_reduce
        orig_vote = batch_compaction._agree_can_compact_across_replica
        orig_can_compact = batch_compaction.can_compact_denoising_batch

        def wrapped_broadcast(*args, **kwargs):
            counts["broadcast"] += 1
            return orig_broadcast(*args, **kwargs)

        def wrapped_vote(local_can_compact: bool) -> bool:
            counts["vote_calls"] += 1
            return orig_vote(local_can_compact)

        def wrapped_all_reduce(*args, **kwargs):
            if kwargs.get("group") is group.cpu_group:
                counts["vote_all_reduce"] += 1
            return orig_all_reduce(*args, **kwargs)

        def wrapped_can_compact(*args, **kwargs):
            counts["can_compact"] += 1
            return orig_can_compact(*args, **kwargs)

        dist.broadcast = wrapped_broadcast
        dist.all_reduce = wrapped_all_reduce
        batch_compaction._agree_can_compact_across_replica = wrapped_vote
        batch_compaction.can_compact_denoising_batch = wrapped_can_compact

        reqs = [
            _make_req("jobA", seed=1, num_inference_steps=num_steps),
            _make_req("jobB", seed=2, num_inference_steps=num_steps),
        ]
        merged = sched_helper._try_merge_generation_reqs(reqs)
        samples = [_make_sample_inputs(i, base_seed=r.seed) for i, r in enumerate(reqs)]
        _prepare_batch_for_denoise(
            merged,
            pos_embeds=torch.cat([s[0] for s in samples], dim=0),
            neg_embeds=None,
            latents=torch.cat([s[2] for s in samples], dim=0),
            seeds=[seed for s in samples for seed in s[3]],
            generators=[g for s in samples for g in s[4]],
            scheduler=_build_scheduler("flow_euler", num_steps),
        )
        dit = _TinyDiT(collective_all_reduce=True)
        _make_stage(dit, merged.scheduler)._denoise(merged, server_args)
        dist.barrier()
        with open(os.path.join(result_dir, f"rank-{rank}.json"), "w") as f:
            json.dump(counts, f)
    finally:
        dist.destroy_process_group()


def test_no_cancellation_path_skips_compaction_vote_gloo(tmp_path):
    """No-cancellation steps must pay only the cancellation broadcast, never a vote."""
    mp.spawn(
        _gloo_no_cancel_collective_worker,
        args=(str(tmp_path / "init"), str(tmp_path)),
        nprocs=2,
    )
    results = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)
    ]
    assert results[0] == results[1]
    # 1 pre-step-0 broadcast + 4 post-step broadcasts, 0 compaction votes or checks.
    assert results[0] == {
        "broadcast": 5,
        "vote_calls": 0,
        "vote_all_reduce": 0,
        "can_compact": 0,
    }


def _gloo_post_decode_stale_req_worker(rank, init_file, result_dir):
    dist.init_process_group(
        "gloo", init_method=f"file://{init_file}", rank=rank, world_size=2
    )
    try:
        server_args = _make_server_args()
        sched_helper = _TestableScheduler(server_args)
        group = SimpleNamespace(world_size=2, ranks=[0, 1], cpu_group=dist.group.WORLD)
        listener = _FakeListener(["jobA", "jobB"])
        request_cancel._enabled = True
        request_cancel._listener = listener if rank == 0 else None
        request_cancel.model_parallel_is_initialized = lambda: True
        request_cancel.get_replica_group = lambda: group
        batch_compaction.model_parallel_is_initialized = lambda: True
        batch_compaction.get_replica_group = lambda: group

        reqs = [
            _make_req(rid, seed=i + 1) for i, rid in enumerate(("jobA", "jobB", "jobC"))
        ]
        merged = sched_helper._try_merge_generation_reqs(reqs)
        if rank == 0:
            # Driver already compacted out jobB during denoising; decoded [jobA, jobC].
            merged.extra["dynamic_batch_active_request_indices"] = [0, 2]
            output_batch = OutputBatch(
                output=torch.tensor([[10.0], [30.0]]),
                active_request_indices=[0, 2],
            )
        else:
            # Non-driver rank still holds pre-compaction req.extra (e.g. replaced
            # batch in ParallelExecutor) and no decoded output (MAIN_RANK_ONLY).
            output_batch = OutputBatch(output=None)

        compact_output_batch_after_forward(merged, output_batch)
        dist.barrier()
        with open(os.path.join(result_dir, f"rank-{rank}.json"), "w") as f:
            json.dump(
                {
                    "active": output_batch.active_request_indices,
                    "output": (
                        output_batch.output.tolist()
                        if output_batch.output is not None
                        else None
                    ),
                },
                f,
            )
    finally:
        dist.destroy_process_group()


def test_multi_rank_post_decode_compaction_with_stale_non_driver_req_gloo(tmp_path):
    mp.spawn(
        _gloo_post_decode_stale_req_worker,
        args=(str(tmp_path / "init"), str(tmp_path)),
        nprocs=2,
    )
    results = [
        json.loads((tmp_path / f"rank-{rank}.json").read_text()) for rank in (0, 1)
    ]
    assert results[0]["active"] == [2]
    assert results[1]["active"] == [2]
    assert results[0]["output"] == [[30.0]]
    assert results[1]["output"] is None
