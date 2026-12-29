"""Unit tests for the post-capture startup weight-loading component."""

import contextlib
import dataclasses
import re
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import Mock, call, patch

import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import (
    CustomTestCase,
    maybe_stub_sgl_kernel,
)

maybe_stub_sgl_kernel()

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.load_config import _DEFAULT_LOAD_GROUP, LoadConfig, LoadFormat
from sglang.srt.configs.model_config import ModelImpl
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.model_runner_components import load_model_utils
from sglang.srt.model_executor.model_runner_components.startup_weight_load import (
    ModelStorageManifest,
    StartupWeightLoadManager,
    StartupWeightLoadOptions,
    StartupWeightLoadState,
)
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.srt.model_loader.weight_utils import initialize_capture_safe_weights
from sglang.srt.platforms.device_mixin import DeviceCapability
from sglang.srt.runtime_context import (
    get_exec,
    get_model,
    get_parallel,
    get_spec,
    publish,
    reset_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.srt.weight_cache import coordinator
from sglang.srt.weight_cache.coordinator import RankMessage

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


_STARTUP_MODULE = (
    "sglang.srt.model_executor.model_runner_components.startup_weight_load"
)


class _CanonicalModel:
    supports_startup_weight_overlap = True


class _ExternalModel:
    pass


def _make_options(**overrides):
    options = StartupWeightLoadOptions(
        device="cuda",
        is_cuda_platform=True,
        is_npu=False,
        cuda_graph_enabled=True,
        prefill_cuda_graph_backend=Backend.FULL,
        is_draft_worker=False,
        speculative_algorithm=None,
        tp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        pp_size=1,
        num_dp_ranks=1,
        ep_size=1,
        cpu_offload_gb=0,
        offload_group_size=-1,
        enable_memory_saver=False,
        enable_weights_cpu_backup=False,
        enable_lora=False,
        has_lora_paths=False,
        weight_loader_disable_mmap=False,
        weight_loader_drop_cache_after_load=False,
        has_custom_weight_loader=False,
        enable_torch_compile=False,
        prefetch_num_threads=4,
    )
    return dataclasses.replace(options, **overrides)


def _make_model_config(**overrides):
    values = dict(
        hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
        dtype=torch.bfloat16,
        quantization=None,
        modelopt_quant=None,
        is_multimodal=False,
        is_generation=True,
        model_impl=ModelImpl.SGLANG,
        _resolved_model_impl=ModelImpl.SGLANG,
    )
    values.update(overrides)
    return SimpleNamespace(**values)


class _RecordingPrefetchHandle:
    def __init__(self, trace, *, done=False, errors=()):
        self._trace = trace
        self.done = done
        self.errors = errors

    @property
    def failed(self):
        return bool(self.errors)

    def wait(self, timeout=None):
        self._trace.append("wait_prefetch")

    def stop(self, timeout=None):
        self._trace.append("stop_prefetch")
        self.wait()
        self.done = True


class _RecordingLoader:
    def __init__(self, model, trace):
        self._model = model
        self._trace = trace
        self.prefetch_handle = _RecordingPrefetchHandle(trace)

    def initialize_model_for_startup(self, *, model_config, device_config):
        self._trace.append("initialize")
        return self._model

    def resolve_model_weights(self, model_config, model):
        self._trace.append("resolve")
        return (object(),)

    def start_checkpoint_prefetch(self, resolved_sources, *, num_threads):
        self._trace.append("start_prefetch")
        return self.prefetch_handle

    def prepare_model_for_capture(self, *, model, model_config):
        self._trace.append("prepare_capture")
        return model

    def commit_model_weights(
        self,
        *,
        model,
        model_config,
        resolved_sources,
        target_device,
        startup_prefetch_active,
    ):
        self._trace.append("commit")
        self.startup_prefetch_active = startup_prefetch_active
        with torch.no_grad():
            for parameter in model.parameters():
                parameter.fill_(3)


class _TiedWeightModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(2, 2))
        self.tied_weight = self.weight
        self.register_buffer("scale", torch.ones(2))


class TestStartupWeightLoadSelector(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")
        self.load_config = LoadConfig(load_format=LoadFormat.SAFETENSORS)
        self.loader = DefaultModelLoader(self.load_config)
        self.device_config = DeviceConfig("cuda", 0)

    def _create(
        self,
        *,
        options=None,
        model_config=None,
        load_config=None,
        loader=None,
        resolved_model_class=None,
    ):
        model_config = _make_model_config() if model_config is None else model_config
        architecture = model_config.hf_config.architectures[0]
        with (
            patch(
                f"{_STARTUP_MODULE}.get_model_architecture",
                return_value=(
                    resolved_model_class or _CanonicalModel,
                    architecture,
                ),
            ),
        ):
            return StartupWeightLoadManager.create(
                loader=self.loader if loader is None else loader,
                model_config=model_config,
                load_config=self.load_config if load_config is None else load_config,
                device_config=self.device_config,
                options=_make_options() if options is None else options,
            )

    def test_unsupported_overlap_is_rejected_instead_of_falling_back(self):
        cases = (
            (
                "non_cuda",
                dict(
                    options=_make_options(
                        device="cpu", is_cuda_platform=False, is_npu=False
                    )
                ),
                "CUDA or NPU only",
            ),
            (
                "graphs_disabled",
                dict(options=_make_options(cuda_graph_enabled=False)),
                "CUDA graph capture is disabled",
            ),
            (
                "tc_piecewise_prefill",
                dict(
                    options=_make_options(
                        prefill_cuda_graph_backend=Backend.TC_PIECEWISE
                    )
                ),
                "tc_piecewise prefill CUDA graphs are not supported",
            ),
            (
                "pt_checkpoint",
                dict(load_config=LoadConfig(load_format=LoadFormat.PT)),
                "load format must be auto or safetensors",
            ),
            (
                "draft_worker",
                dict(options=_make_options(is_draft_worker=True)),
                "draft workers are not supported",
            ),
            (
                "draft_model_checkpoint",
                dict(
                    load_config=LoadConfig(
                        load_format=LoadFormat.SAFETENSORS,
                        draft_model_idx=0,
                    )
                ),
                "draft model loading is unsupported",
            ),
            (
                "speculative_decoding",
                dict(options=_make_options(speculative_algorithm="EAGLE")),
                "speculative decoding is not supported",
            ),
            (
                "tp3",
                dict(options=_make_options(tp_size=3)),
                "only TP1 and TP2 are supported",
            ),
            (
                "attention_context_parallel",
                dict(options=_make_options(tp_size=2, attn_cp_size=2)),
                "attention context parallelism is not supported",
            ),
            (
                "decode_context_parallel",
                dict(options=_make_options(tp_size=2, dcp_size=2)),
                "decode context parallelism is not supported",
            ),
            (
                "pipeline_parallel",
                dict(options=_make_options(pp_size=2)),
                "pipeline parallelism is not supported",
            ),
            (
                "attention_data_parallel",
                dict(options=_make_options(tp_size=2, num_dp_ranks=2)),
                "data parallelism is not supported",
            ),
            (
                "expert_parallel",
                dict(options=_make_options(tp_size=2, ep_size=2)),
                "expert parallelism is not supported",
            ),
            (
                "quantized_model",
                dict(model_config=_make_model_config(quantization="fp8")),
                "quantization is not supported",
            ),
            (
                "layer_group_offload",
                dict(options=_make_options(offload_group_size=1)),
                "layer-group offloading is not supported",
            ),
            (
                "torch_compile",
                dict(options=_make_options(enable_torch_compile=True)),
                "torch.compile is not supported",
            ),
            (
                "transformers_model_impl",
                dict(
                    model_config=_make_model_config(
                        model_impl=ModelImpl.TRANSFORMERS,
                        _resolved_model_impl=ModelImpl.TRANSFORMERS,
                    ),
                    resolved_model_class=_ExternalModel,
                ),
                "the native SGLang model implementation is required",
            ),
            (
                "external_model_implementation",
                dict(resolved_model_class=_ExternalModel),
                "the native SGLang model implementation is required",
            ),
            (
                "unknown_architecture",
                dict(
                    model_config=_make_model_config(
                        hf_config=SimpleNamespace(architectures=["OtherForCausalLM"])
                    )
                ),
                "model architecture is not in the startup-overlap allowlist",
            ),
        )
        for name, kwargs, reason in cases:
            with self.subTest(name=name):
                with self.assertRaisesRegex(ValueError, re.escape(reason)):
                    self._create(**kwargs)


class TestStartupWeightLoadManager(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def _manager(self, loader):
        return StartupWeightLoadManager(
            loader=loader,
            model_config=_make_model_config(),
            device_config=DeviceConfig("cpu", 0),
            options=_make_options(),
        )

    def test_prepare_capture_finalize_state_and_order(self):
        trace = []
        model = _TiedWeightModel()
        manager = self._manager(_RecordingLoader(model, trace))

        self.assertEqual(manager.state, StartupWeightLoadState.CREATED)
        self.assertIs(manager.prepare(), model)
        self.assertEqual(manager.state, StartupWeightLoadState.CAPTURE_READY)
        manager.start_prefetch()
        self.assertEqual(manager.state, StartupWeightLoadState.PREFETCHING)

        # CUDA graph capture is owned by Scheduler and occurs between these calls.
        trace.append("capture")
        with (
            patch(
                f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"
            ) as parallel_state_patch,
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            patch(f"{_STARTUP_MODULE}.logger.info") as log_info,
        ):
            manager.finalize()

        self.assertEqual(manager.state, StartupWeightLoadState.READY)
        self.assertEqual(
            trace,
            [
                "initialize",
                "resolve",
                "prepare_capture",
                "start_prefetch",
                "capture",
                "commit",
                "stop_prefetch",
                "wait_prefetch",
            ],
        )

        # Finalization is idempotent after a successful commit.
        manager.finalize()
        self.assertEqual(trace.count("commit"), 1)
        self.assertIs(model.weight, model.tied_weight)
        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 3))
        self.assertTrue(log_info.call_args.args[0].startswith("Load weight end."))
        self.assertTrue(manager._loader.startup_prefetch_active)
        self.assertEqual(
            parallel_state_patch.call_args_list,
            [call(), call(reverse=True)],
        )

    def test_flashinfer_warmup_uses_real_weights(self):
        from sglang.srt.layers.cp.cp_decode_attn_tp import CpDecodeAttnTpContext
        from sglang.srt.model_executor.model_runner import ModelRunner
        from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
        from sglang.srt.model_executor.runner import base_runner

        class TinyDecodeModel(_TiedWeightModel):
            def __init__(self):
                super().__init__()
                with get_parallel().override(
                    enable_cp_decode_attn_tp=True,
                    tp_size=2,
                    tp_rank=1,
                    attn_cp_size=2,
                    attn_cp_rank=1,
                    moe_tp_size=2,
                ):
                    self.decode_tp = CpDecodeAttnTpContext()

            def forward(self, x):
                self.decode_tp._activate(self, "weight", dim=1)
                try:
                    return torch.nn.functional.linear(x, self.weight)
                finally:
                    self.decode_tp._restore(self, "weight")

        trace = []
        model = TinyDecodeModel()
        manager = self._manager(_RecordingLoader(model, trace))
        manager.prepare()
        manager.start_prefetch()
        mr = SimpleNamespace(
            startup_weight_load=manager,
            load_group=None,
            model=model,
            model_config=_make_model_config(),
            device="cuda",
            is_draft_worker=False,
        )
        mr.finalize_startup_weight_load = MethodType(
            ModelRunner.finalize_startup_weight_load, mr
        )
        runner = Mock(model_runner=mr)
        runner._autotune_buffers.return_value = object(), 1
        warmed_weights = []
        token = torch.ones(1, 1)

        def check_warmup(phase):
            trace.append(phase)
            self.assertEqual(manager.state, StartupWeightLoadState.READY)
            self.assertIsNone(mr.startup_weight_load)

        def autotune(**_):
            check_warmup("decode_autotune")
            warmed_weights.append(model.weight.detach().clone())
            model(token)

        def autotune_extend(*_, **__):
            check_warmup("extend_autotune")
            torch.testing.assert_close(model(token), torch.full((1, 2), 3.0))

        def eager_runner(model_runner, *, run_warmup):
            self.assertIs(model_runner, mr)
            self.assertTrue(run_warmup)
            base_runner.BaseRunner._warmup(runner)
            return runner

        def capture_prefill(**_):
            check_warmup("capture")
            torch.testing.assert_close(model(token), torch.full((1, 2), 3.0))
            return Mock()

        runner._flashinfer_autotune.side_effect = autotune

        @contextlib.contextmanager
        def record_sync(*, load_group):
            self.assertIsNone(load_group)
            yield
            trace.append("barrier")

        with (
            patch.object(cuda_graph_setup.GraphSharedOutput, "create_for_model_runner"),
            patch.object(cuda_graph_setup, "EagerRunner", side_effect=eager_runner),
            patch.object(cuda_graph_setup, "refresh_deep_gemm_layout_memory_budget"),
            patch.object(
                cuda_graph_setup, "capture_prefill_graph", side_effect=capture_prefill
            ),
            patch.object(base_runner, "attach_flashinfer_managed_autotune_cache"),
            patch.object(base_runner, "prepare_megakernel"),
            patch.object(base_runner, "hybrid_gdn_config", return_value=None),
            patch.object(
                base_runner, "should_run_flashinfer_tuning_pass", return_value=True
            ),
            patch.object(
                base_runner,
                "maybe_flashinfer_autotune_extend",
                side_effect=autotune_extend,
            ),
            base_runner.envs.SGLANG_PP_PARALLEL_DEEPGEMM_WARMUP.override(False),
            get_parallel().override(tp_rank=0),
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            patch(
                "sglang.srt.model_executor.model_runner.sync_after_load",
                side_effect=record_sync,
            ) as barrier,
        ):
            cuda_graph_setup.capture_cuda_graphs(
                model_runner=mr, capture_decode_cuda_graph=False, finalize=False
            )
            mr.finalize_startup_weight_load()
            torch.testing.assert_close(model(token), torch.full((1, 2), 3.0))
            torch.testing.assert_close(
                warmed_weights[0], torch.full_like(model.weight, 3)
            )

        barrier.assert_called_once()
        self.assertEqual(
            trace[-7:],
            [
                "commit",
                "stop_prefetch",
                "wait_prefetch",
                "barrier",
                "decode_autotune",
                "extend_autotune",
                "capture",
            ],
        )
        self.assertEqual(manager.state, StartupWeightLoadState.READY)
        self.assertIsNone(mr.startup_weight_load)

    def test_finalize_without_startup_weights_skips_barrier(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        runner = SimpleNamespace(startup_weight_load=None)
        with patch("sglang.srt.model_executor.model_runner.sync_after_load") as barrier:
            ModelRunner.finalize_startup_weight_load(runner)

        barrier.assert_not_called()
        self.assertIsNone(runner.startup_weight_load)

    def test_finalize_rejects_graph_visible_storage_rebind(self):
        trace = []
        model = _TiedWeightModel()
        loader = _RecordingLoader(model, trace)

        def rebind_tied_weight(**kwargs):
            trace.append("commit")
            model.tied_weight = nn.Parameter(model.tied_weight.detach().clone())

        loader.commit_model_weights = rebind_tied_weight
        manager = self._manager(loader)
        manager.prepare()
        manager.start_prefetch()

        with (
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            self.assertRaisesRegex(
                RuntimeError,
                "changed graph-visible tensor storage: parameter:tied_weight",
            ),
        ):
            manager.finalize()

    def test_finalize_rejects_parameter_left_at_capture_sentinel(self):
        trace = []
        model = _TiedWeightModel()
        loader = _RecordingLoader(model, trace)

        def skip_commit(**kwargs):
            trace.append("commit")

        loader.commit_model_weights = skip_commit
        manager = self._manager(loader)
        manager.prepare()
        with torch.no_grad():
            model.weight.fill_(1e-3)
        manager.start_prefetch()

        with (
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            self.assertRaisesRegex(
                RuntimeError,
                "did not replace capture-safe dummy values: parameter:tied_weight",
            ),
        ):
            manager.finalize()

    def test_completed_prefetch_restores_normal_loader(self):
        trace = []
        model = _TiedWeightModel()
        loader = _RecordingLoader(model, trace)
        loader.prefetch_handle.done = True
        manager = self._manager(loader)
        manager.prepare()
        manager.start_prefetch()

        with (
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
        ):
            manager.finalize()

        self.assertFalse(loader.startup_prefetch_active)
        self.assertIn("wait_prefetch", trace)
        self.assertNotIn("stop_prefetch", trace)

    def test_failed_prefetch_falls_back_and_logs_summary(self):
        trace = []
        model = _TiedWeightModel()
        loader = _RecordingLoader(model, trace)
        loader.prefetch_handle.errors = (("bad.safetensors", OSError("failed")),)
        manager = self._manager(loader)
        manager.prepare()
        manager.start_prefetch()

        with (
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            patch(f"{_STARTUP_MODULE}.logger.warning") as warning,
        ):
            manager.finalize()

        self.assertFalse(loader.startup_prefetch_active)
        warning.assert_called_once()
        self.assertIn("falling back", warning.call_args.args[2])

    def test_stop_timeout_after_commit_does_not_fail_startup(self):
        trace = []
        model = _TiedWeightModel()
        loader = _RecordingLoader(model, trace)

        def _stop_times_out(timeout=None):
            trace.append("stop_prefetch")
            raise TimeoutError("Timed out waiting for checkpoint prefetching")

        loader.prefetch_handle.stop = _stop_times_out
        manager = self._manager(loader)
        manager.prepare()
        manager.start_prefetch()

        with (
            patch(f"{_STARTUP_MODULE}.monkey_patch_vllm_parallel_state"),
            patch(f"{_STARTUP_MODULE}.torch.cuda.synchronize"),
            patch(f"{_STARTUP_MODULE}.logger.warning") as warning,
        ):
            manager.finalize()

        self.assertEqual(manager.state, StartupWeightLoadState.READY)
        self.assertIn("stop_prefetch", trace)
        warning.assert_called_once()
        self.assertIn("did not stop within its timeout", warning.call_args.args[0])

    def test_start_prefetch_requires_capture_ready_and_starts_once(self):
        trace = []
        manager = self._manager(_RecordingLoader(nn.Linear(2, 2), trace))

        with self.assertRaisesRegex(RuntimeError, "from state"):
            manager.start_prefetch()

        manager.prepare()
        manager.start_prefetch()
        self.assertEqual(manager.state, StartupWeightLoadState.PREFETCHING)

        with self.assertRaisesRegex(RuntimeError, "from state"):
            manager.start_prefetch()
        self.assertEqual(trace.count("start_prefetch"), 1)


class TestLoadSync(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy", tp_size=2), role="tokenizer")

    def test_preflight_checks_resolved_settings_before_loader_collectives(self):
        """Raw BF16 loads can span devices with different compute capabilities."""
        group = Mock(world_size=2, ranks=[4, 5])
        config = LoadConfig(load_group=group, tp_rank=0)
        model = _make_model_config(is_draft_model=False, revision="v1")

        def check():
            load_model_utils.sync_before_load(model_config=model, load_config=config)

        with (
            patch.object(torch.distributed, "get_backend", return_value="gloo"),
            patch.object(torch.distributed, "monitored_barrier") as barrier,
            patch.object(
                load_model_utils.current_platform,
                "get_device_capability",
                return_value=DeviceCapability(10, 0),
            ) as capability,
        ):
            group.all_gather_object.side_effect = lambda local: [local, local]
            check()
            peer = group.all_gather_object.call_args.args[0]
            self.assertLess(barrier.call_args.kwargs["timeout"].total_seconds(), 480)
            group.all_gather_object.side_effect = lambda local: [peer, local]
            config.tp_rank = 1
            capability.return_value = DeviceCapability(10, 3)
            check()  # rank-local settings are allowed to differ
            for target, key, value in (
                (model, "dtype", torch.float32),
                (model, "revision", "v2"),
                (config, "load_format", LoadFormat.IPC_CACHE),
            ):
                with (
                    self.subTest(key=key),
                    patch.object(target, key, value),
                    self.assertRaisesRegex(RuntimeError, "conflicting agreement"),
                ):
                    check()

    def test_preflight_compares_requested_checkpoints_across_cache_roots(self):
        """The same ModelScope repo can resolve to different local directories."""
        group = Mock(world_size=2, ranks=[0, 1])
        config = LoadConfig(load_group=group)

        def check(model, root, *, target="dummy", draft="org/draft"):
            args = ServerArgs(
                model_path=target, speculative_draft_model_path=draft, tp_size=2
            )
            publish(args, role="tokenizer")
            with (
                get_model().override(model_path=f"{root}/target"),
                get_spec().override(speculative_draft_model_path=f"{root}/draft"),
            ):
                load_model_utils.sync_before_load(
                    model_config=model, load_config=config
                )

        for is_draft, changed in (
            (False, {"target": "none"}),
            (True, {"draft": "org/other"}),
        ):
            model = _make_model_config(is_draft_model=is_draft, revision="v1")
            with (
                self.subTest(is_draft=is_draft),
                patch.object(torch.distributed, "get_backend", return_value="gloo"),
                patch.object(torch.distributed, "monitored_barrier"),
            ):
                group.all_gather_object.side_effect = lambda local: [local, local]
                check(model, "/node-a")
                peer = group.all_gather_object.call_args.args[0]
                group.all_gather_object.side_effect = lambda local: [peer, local]
                check(model, "/node-b")
                with self.assertRaisesRegex(RuntimeError, "conflicting agreement"):
                    check(model, "/node-a", **changed)

    def test_target_readiness_reports_failure_on_another_pipeline_stage(self):
        """At TP=1, a stage-local barrier would miss the other stage's failure."""
        publish(ServerArgs(model_path="dummy", pp_size=2, tp_size=1), role="tokenizer")
        world = Mock(world_size=2, ranks=[0, 1])
        world.all_gather_object.return_value = [
            RankMessage(),
            RankMessage(error="invalid scales"),
        ]
        with (
            get_parallel().override(world_group=world, tp_group=Mock(world_size=1)),
            patch.object(torch.distributed, "is_initialized", return_value=True),
            patch.object(torch.distributed, "get_backend", return_value="gloo"),
            patch.object(torch.distributed, "monitored_barrier"),
            self.assertRaisesRegex(RuntimeError, r"\[rank 1\] invalid scales"),
            load_model_utils.sync_after_load(load_group=_DEFAULT_LOAD_GROUP),
        ):
            pass

    def test_draft_uses_the_captured_stage_group(self):
        stage, tp = Mock(world_size=2), Mock(world_size=2)
        with (
            get_parallel().override(tp_group=tp),
            patch.object(coordinator, "sync_ranks") as sync,
        ):
            for group in (None, stage):
                with load_model_utils.sync_after_load(load_group=group):
                    pass
        self.assertEqual(
            sync.call_args_list,
            [call(group=group, message=RankMessage()) for group in (tp, stage)],
        )

    def test_sentinels_and_mooncake_joiners_do_not_report_readiness(self):
        with (
            get_parallel().override(tp_group=Mock(world_size=2)),
            patch.object(coordinator, "sync_ranks") as sync,
        ):
            with load_model_utils.sync_after_load(load_group=None, deferred=True):
                pass
            with (
                get_exec().moe.override(
                    elastic_ep_backend="mooncake", is_ep_joiner=True
                ),
                self.assertRaisesRegex(ValueError, "local failure"),
                load_model_utils.sync_after_load(load_group=None),
            ):
                raise ValueError("local failure")
            sync.assert_not_called()

    def test_commit_failure_on_either_rank_keeps_startup_pending(self):
        from sglang.srt.model_executor.model_runner import ModelRunner

        group = Mock(world_size=2, ranks=[0, 1])
        for failed_rank in (0, 1):
            manager = Mock()
            runner = SimpleNamespace(startup_weight_load=manager, load_group=group)
            if failed_rank == 0:
                manager.finalize.side_effect = ValueError("sentinel left")
                peer = RankMessage()
            else:
                peer = RankMessage(error="sentinel left")
            group.all_gather_object.side_effect = lambda message: [message, peer]
            with (
                self.subTest(failed_rank=failed_rank),
                patch.object(torch.distributed, "get_backend", return_value="gloo"),
                patch.object(torch.distributed, "monitored_barrier"),
                self.assertRaisesRegex(
                    RuntimeError, rf"\[rank {failed_rank}\].*sentinel left"
                ),
            ):
                ModelRunner.finalize_startup_weight_load(runner)
            manager.finalize.assert_called_once_with()
            self.assertIs(runner.startup_weight_load, manager)


class TestModelStorageManifest(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_in_place_updates_preserve_the_manifest(self):
        model = _TiedWeightModel()
        manifest = ModelStorageManifest.capture(model)

        with torch.no_grad():
            model.weight.fill_(2)
            model.scale.fill_(3)

        self.assertEqual(manifest.changed_names(model), ())

    def test_capture_sentinel_check_ignores_buffers(self):
        model = _TiedWeightModel()
        with torch.no_grad():
            model.weight.fill_(1e-3)
            model.scale.fill_(1e-3)
        manifest = ModelStorageManifest.capture(model)

        self.assertEqual(
            manifest.unchanged_parameter_names(1e-3),
            ("parameter:tied_weight",),
        )

    def test_parameter_rebind_and_alias_break_are_detected(self):
        model = _TiedWeightModel()
        manifest = ModelStorageManifest.capture(model)

        model.tied_weight = nn.Parameter(model.tied_weight.detach().clone())

        self.assertEqual(
            manifest.changed_names(model),
            ("parameter:tied_weight",),
        )


class TestCaptureSafeWeightInitialization(CustomTestCase):
    def setUp(self):
        # The code under test reads its config from the bags.
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_only_parameters_are_filled(self):
        model = _TiedWeightModel()

        initialize_capture_safe_weights(model, value=0.125)

        torch.testing.assert_close(model.weight, torch.full_like(model.weight, 0.125))
        torch.testing.assert_close(model.scale, torch.ones_like(model.scale))


if __name__ == "__main__":
    unittest.main()
