"""A warmup probe that does not fit is retried smaller instead of abandoned."""

from types import SimpleNamespace
from unittest.mock import patch

from sglang.multimodal_gen.configs.pipeline_configs.longlive2 import LongLive2T2VConfig
from sglang.multimodal_gen.configs.pipeline_configs.nomas import NomasPipelineConfig
from sglang.multimodal_gen.configs.sample.nomas import NomasSamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.request_validation import (
    plan_segments,
)
from sglang.multimodal_gen.runtime.warmup.request_builder import lighten_warmup_req


def _server_args(temporal_compression_ratio: int = 4) -> SimpleNamespace:
    arch_config = SimpleNamespace(
        temporal_compression_ratio=temporal_compression_ratio,
        vae_scale_factor=8,
        spatial_compression_ratio=8,
    )
    return SimpleNamespace(
        pipeline_class_name=None,
        pipeline_config=SimpleNamespace(
            adjust_num_frames=lambda num_frames, **kwargs: num_frames,
            vae_config=SimpleNamespace(arch_config=arch_config),
            vae_scale_factor=8,
        ),
    )


def _req(width: int, height: int, num_frames: int) -> Req:
    return Req(
        sampling_params=SamplingParams(
            width=width, height=height, num_frames=num_frames
        )
    )


class TestLightenWarmupReq:
    def test_video_probe_halves_latent_frames_first(self):
        lighter = lighten_warmup_req(_server_args(), _req(832, 480, 17))
        assert (lighter.width, lighter.height) == (832, 480)
        assert lighter.num_frames == 9

    def test_nomas_event_probe_shrinks_area_and_preserves_timeline(self):
        server_args = _server_args()
        server_args.pipeline_config = NomasPipelineConfig()
        req = Req(
            sampling_params=NomasSamplingParams(
                width=640,
                height=352,
                num_frames=61,
                segments=[{"frames": 61, "caption": "A fox in a forest."}],
            )
        )
        lighter = lighten_warmup_req(server_args, req)
        assert lighter.width * lighter.height <= 640 * 352 // 2
        assert lighter.num_frames == 61
        plan = plan_segments(
            lighter.num_frames,
            lighter.prompt,
            lighter.segments,
            lighter.continuation_prompts,
            server_args.pipeline_config.segment_latent_frames,
        )
        assert [(s.start, s.end, s.caption) for s in plan] == [
            (0, 16, "A fox in a forest.")
        ]

    def test_frames_step_down_to_a_single_frame(self):
        server_args = _server_args()
        frames = []
        req = _req(832, 480, 17)
        for _ in range(4):
            req = lighten_warmup_req(server_args, req)
            if req is None:
                break
            frames.append(req.num_frames)
        assert frames[:3] == [9, 5, 1]

    def test_image_probe_halves_the_area(self):
        lighter = lighten_warmup_req(_server_args(), _req(1024, 1024, 1))
        assert lighter.num_frames == 1
        assert lighter.width * lighter.height <= 1024 * 1024 // 2
        assert lighter.width % 16 == 0 and lighter.height % 16 == 0

    def test_the_original_request_is_left_alone(self):
        req = _req(832, 480, 17)
        lighten_warmup_req(_server_args(), req)
        assert req.num_frames == 17

    def test_a_probe_at_the_floor_cannot_shrink(self):
        assert lighten_warmup_req(_server_args(), _req(16, 16, 1)) is None

    def test_frames_follow_the_model_frame_contract(self):
        server_args = _server_args()
        server_args.pipeline_config = LongLive2T2VConfig()

        lighter = lighten_warmup_req(server_args, _req(960, 928, 61))
        assert lighter.num_frames == 29
        assert (lighter.width, lighter.height) == (960, 928)

        # At the smallest valid frame count the probe shrinks the area instead.
        floor = lighten_warmup_req(server_args, lighter)
        assert floor.num_frames == 29
        assert floor.width * floor.height <= 960 * 928 // 2

    def test_internal_frame_search_is_quiet_but_user_adjustment_warns(self):
        server_args = _server_args()
        config = server_args.pipeline_config = LongLive2T2VConfig()
        with (
            patch(
                "sglang.multimodal_gen.configs.pipeline_configs.wan.logger.warning"
            ) as wan_warning,
            patch(
                "sglang.multimodal_gen.configs.pipeline_configs.longlive2.logger.warning"
            ) as causal_warning,
            patch.object(
                config, "adjust_num_frames", wraps=config.adjust_num_frames
            ) as adjust,
        ):
            lighter = lighten_warmup_req(server_args, _req(1280, 704, 29))
            assert lighter.num_frames == 29
            assert adjust.call_count == 1
            wan_warning.assert_not_called()
            causal_warning.assert_not_called()

            assert config.adjust_num_frames(2) == 29
            wan_warning.assert_called_once()
            causal_warning.assert_called_once()


def _record(width: int, height: int, num_frames: int, *, peak_gib: float):
    from sglang.multimodal_gen.runtime.managers.memory_managers.residency.planner import (
        WarmupMemoryRecord,
    )

    return WarmupMemoryRecord(
        width=width,
        height=height,
        num_frames=num_frames,
        baseline_allocated_bytes=2 << 30,
        peak_allocated_bytes=int(peak_gib * (1 << 30)),
        succeeded=True,
    )


class TestFitAutoResidencyProbe:
    def test_probe_shrinks_until_its_extrapolated_peak_fits(self):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        fitted, estimate, steps = fit_auto_residency_probe(
            _req(1280, 720, 81),
            records=[_record(832, 480, 81, peak_gib=20.0)],
            free_bytes=40 << 30,
            total_bytes=80 << 30,
            server_args=_server_args(),
        )
        assert steps >= 1
        assert (fitted.width, fitted.height) == (1280, 720)
        assert fitted.num_frames < 81
        assert estimate is not None and estimate <= 40 << 30

    def test_probe_that_fits_runs_at_full_shape(self):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        fitted, _, steps = fit_auto_residency_probe(
            _req(1280, 720, 81),
            records=[_record(832, 480, 81, peak_gib=20.0)],
            free_bytes=79 << 30,
            total_bytes=80 << 30,
            server_args=_server_args(),
        )
        assert steps == 0
        assert fitted.num_frames == 81

    def test_probe_never_shrinks_below_the_bounded_warmup_shape(self):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        # Nothing fits the extrapolation, but the bounded 832x480x17f warmup
        # already ran, so the ladder (81 -> 41 -> 21 -> 9 frames) stops at the
        # first shape at or below it instead of reaching a 16x16x1f probe.
        fitted, _, steps = fit_auto_residency_probe(
            _req(832, 480, 81),
            records=[_record(832, 480, 17, peak_gib=30.0)],
            free_bytes=8 << 30,
            total_bytes=80 << 30,
            server_args=_server_args(),
        )
        assert steps >= 1
        assert (fitted.width, fitted.height) == (832, 480)
        assert fitted.num_frames == 9

    def test_without_a_trusted_estimate_the_probe_runs_as_requested(self):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        fitted, estimate, steps = fit_auto_residency_probe(
            _req(1280, 720, 81),
            records=[],
            free_bytes=1 << 30,
            total_bytes=80 << 30,
            server_args=_server_args(),
        )
        assert (steps, estimate) == (0, None)
        assert fitted.num_frames == 81

    def test_longlive_probe_stops_at_the_measured_workload_floor(self):
        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        server_args = _server_args()
        server_args.pipeline_config = LongLive2T2VConfig()
        fitted, _, steps = fit_auto_residency_probe(
            _req(1280, 704, 61),
            records=[_record(832, 480, 29, peak_gib=30.0)],
            free_bytes=8 << 30,
            total_bytes=80 << 30,
            server_args=server_args,
        )
        assert steps > 0
        assert fitted.num_frames == 29
        assert fitted.width > 16 and fitted.height > 16
        assert fitted.width * fitted.height <= 832 * 480


class TestProbeFitTerminates:
    def test_pinned_frame_count_ends_the_shrink_ladder(self):
        """A model whose sampling params pin num_frames must not hang the probe fit.

        The lightened request comes back at the same size, so the fit must stop
        instead of retrying the same shape forever. The request is larger than the
        bounded warmup, so the measured-shape floor does not end the ladder first.
        """
        from dataclasses import dataclass

        from sglang.multimodal_gen.runtime.managers.gpu_worker import (
            fit_auto_residency_probe,
        )

        @dataclass
        class _PinnedFrames(SamplingParams):
            def __post_init__(self) -> None:
                self.num_frames = 37
                super().__post_init__()

        req = Req(sampling_params=_PinnedFrames(width=576, height=1024))
        fitted, estimate, steps = fit_auto_residency_probe(
            req,
            records=[_record(640, 800, 37, peak_gib=54.0)],
            free_bytes=20 << 30,
            total_bytes=80 << 30,
            server_args=_server_args(),
        )
        assert steps == 0
        assert (fitted.width, fitted.height, fitted.num_frames) == (576, 1024, 37)
        assert estimate is not None and estimate > 20 << 30


class TestOutOfMemoryClassification:
    def test_allocation_failures_from_libraries_count_as_out_of_memory(self):
        from sglang.multimodal_gen.runtime.warmup.server import _is_out_of_memory

        assert _is_out_of_memory("CUDA error: out of memory")
        assert _is_out_of_memory("cuBLAS error: CUBLAS_STATUS_ALLOC_FAILED")
        assert _is_out_of_memory(
            "RuntimeError: cudaErrorMemoryAllocation: out of memory"
        )
        assert not _is_out_of_memory("shape mismatch in attention")
