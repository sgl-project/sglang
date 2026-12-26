"""Unit tests for decoupling DeepGEMM JIT pre-compile from FlashInfer autotune."""

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

import contextlib
import functools
import sys
import unittest
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers import deep_gemm_wrapper
from sglang.srt.layers.deep_gemm_wrapper import compile_utils
from sglang.srt.layers.logits_processor import get_in_autotune_dummy_run
from sglang.srt.layers.moe.utils import MoeRunnerBackend
from sglang.srt.layers.quantization.fp8_utils import (
    Mxfp8DenseGemmBackend,
    deepgemm_w8a8_block_fp8_linear_with_fallback,
    flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner import flashinfer_autotune as autotune
from sglang.srt.runtime_context import get_context, get_exec, get_parallel
from sglang.test.test_utils import CustomTestCase

_GEMM = compile_utils.DeepGemmKernelType.GEMM_NT_F8F8BF16
_GROUPED = compile_utils.DeepGemmKernelType.GROUPED_GEMM_NT_F8F8BF16_MASKED
_STREAM = SimpleNamespace(wait_stream=lambda _other: None)


class _DummyLayer(torch.nn.Module):
    def __init__(self, **attrs):
        super().__init__()
        for key, value in attrs.items():
            setattr(self, key, value)


def _model_with(*layers: torch.nn.Module) -> torch.nn.Module:
    return torch.nn.Sequential(*layers)


def _deepgemm_model() -> torch.nn.Module:
    return _model_with(
        _DummyLayer(
            quant_method=SimpleNamespace(
                w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback
            )
        )
    )


def _runner(device="cuda", *, is_draft=False, model=None):
    return SimpleNamespace(
        device=device,
        forward_stream=_STREAM,
        is_draft_worker=is_draft,
        is_generation=True,
        canary_manager=None,
        token_to_kv_pool=None,
        attn_backend=SimpleNamespace(extend_dummy_seqs_capped_by_req_pool=False),
        model=_deepgemm_model() if model is None else model,
        model_config=SimpleNamespace(vocab_size=32),
        spec_algorithm=SimpleNamespace(is_speculative=lambda: is_draft),
    )


def _touch(n=256, num_groups=1, kernel_type=_GEMM):
    with compile_utils.deep_gemm_execution_hook(8, n, 128, num_groups, kernel_type):
        pass


class TestDeepGemmPrecompileAutotuneSplit(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        self.events, self.autotune_calls, self.in_autotune, self.now = [], [], None, 0.0

    @contextlib.contextmanager
    def _runtime(
        self,
        *,
        deepgemm=True,
        precompile=True,
        compile_all=True,
        tp_rank=0,
        world_size=2,
        foundry=False,
        durations=(),
    ):
        dur = iter(durations)

        @contextlib.contextmanager
        def fake_autotune(enabled=True, **kwargs):
            prev, self.in_autotune = self.in_autotune, enabled
            self.autotune_calls.append((enabled, kwargs))
            tag = "fi_on" if enabled else "fi_off"
            self.events.append(tag)
            try:
                yield
            finally:
                self.events.append(f"/{tag}")
                self.in_autotune = prev

        fi, tuner = ModuleType("flashinfer"), ModuleType("flashinfer.autotuner")
        tuner.autotune, fi.autotuner = fake_autotune, tuner
        tp_group = SimpleNamespace(
            world_size=world_size,
            cpu_group=None,
            barrier=lambda: self.events.append("barrier"),
        )
        fake_dev = SimpleNamespace(
            current_stream=lambda: _STREAM,
            stream=lambda _s: contextlib.nullcontext(),
            synchronize=lambda: self.events.append("sync"),
        )

        def fake_compile(kernel_type, n, k, num_groups, m_list):
            self.events.append(f"compile:{n}")
            self.now += next(dur, 0.0)

        parallel_kw = {
            "max_world_size": world_size,
            "tp_size": world_size,
            "attn_tp_size": world_size,
            "moe_tp_size": world_size,
            "tp_rank": tp_rank,
            "attn_tp_rank": tp_rank,
            "attn_dp_rank": 0,
            "attn_cp_rank": 0,
            "tp_group": tp_group,
        }
        with (
            patch.dict(sys.modules, {"flashinfer": fi, "flashinfer.autotuner": tuner}),
            get_parallel().override(**parallel_kw),
            envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.override(precompile),
            patch.object(deep_gemm_wrapper, "ENABLE_JIT_DEEPGEMM", deepgemm),
            patch.multiple(
                compile_utils,
                _ENABLE_JIT_DEEPGEMM_PRECOMPILE=precompile,
                _DO_COMPILE_ALL=compile_all,
                _IS_FIRST_RANK_ON_NODE=compile_all,
                _IN_PRECOMPILE_STAGE=True,
                _INITIALIZATION_DICT={},
                _local_rank_compile_lock=lambda *a, **kw: contextlib.nullcontext(),
                _compile_deep_gemm_one_type_all=fake_compile,
            ),
            patch.multiple(
                autotune,
                get_foundry_adapter=lambda: SimpleNamespace(enabled=foundry),
                _process_managed_cache_root=lambda _mr: None,
                _json_cache_autotune=lambda _mr: fake_autotune(True),
                _profile_captures_on_current_stream=contextlib.nullcontext,
            ),
            patch("time.perf_counter", side_effect=lambda: self.now),
            patch.object(torch, "get_device_module", return_value=fake_dev),
        ):
            yield

    def _run(self, fwd, mr=None):
        autotune.run_flashinfer_autotune_forward(
            mr or _runner(), fwd, run_lm_head=False
        )

    def test_precompile_ordering_and_skip_ops_forwarding(self):
        dummy_flags = []

        def fwd():
            dummy_flags.append(get_in_autotune_dummy_run())
            _touch()
            self.events.append(f"fwd:{self.in_autotune}")

        with (
            self._runtime(durations=[1.25]),
            get_exec().kernel.override(flashinfer_autotune_skip_ops=["op_a"]),
        ):
            self._run(fwd)

        self.assertEqual(dummy_flags, [True, True])
        self.assertFalse(get_in_autotune_dummy_run())
        self.assertEqual(self.autotune_calls[0], (False, {"skip_ops": {"op_a"}}))
        self.assertEqual(
            self.events,
            "fi_off compile:256 fwd:False /fi_off sync barrier fi_on fwd:True /fi_on".split(),
        )

    def test_non_first_rank_barriers_without_completion_log_spam(self):
        with (
            self._runtime(compile_all=False, tp_rank=1, world_size=2),
            patch.object(autotune.logger, "info") as info_log,
        ):
            mr = _runner()
            self.assertTrue(autotune.should_precompile_deep_gemm_before_autotune(mr))
            self._run(
                lambda: (_touch(), self.events.append(f"fwd:{self.in_autotune}")), mr
            )
        self.assertEqual(
            self.events,
            "fi_off fwd:False /fi_off sync barrier fi_on fwd:True /fi_on".split(),
        )
        self.assertFalse(
            any("compile_time=" in c.args[0] for c in info_log.call_args_list)
        )

    def test_negative_controls_megamoe_gate_and_runtime_override(self):
        gate = autotune.should_precompile_deep_gemm_before_autotune
        for name, kw in (
            ("deepgemm_off", dict(deepgemm=False)),
            ("foundry", dict(foundry=True)),
        ):
            with self.subTest(name), self._runtime(**kw):
                self.events.clear()
                self.assertFalse(gate(_runner()))
                self._run(lambda: self.events.append(f"fwd:{self.in_autotune}"))
                self.assertEqual(self.events, ["fi_on", "fwd:True", "/fi_on"])

        with self._runtime():
            self.events.clear()
            self.assertFalse(gate(_runner("cpu")))
            with envs.SGLANG_JIT_DEEPGEMM_PRECOMPILE.override(False):
                self.assertFalse(gate(_runner()))
                _touch()
                self.assertEqual(self.events, [])
            with get_exec().moe.override(moe_runner_backend="flashinfer_megamoe"):
                self.assertFalse(gate(_runner()))
                self.assertTrue(gate(_runner(is_draft=True)))
                with get_exec().kernel.override(
                    flashinfer_autotune_skip_ops=["flashinfer_megamoe"]
                ):
                    self.assertTrue(gate(_runner()))

    def test_model_uses_deep_gemm_gating(self):
        gate = autotune.should_precompile_deep_gemm_before_autotune
        bf16_model = _model_with(_DummyLayer(quant_method=SimpleNamespace()))
        fi_moe_model = _model_with(
            _DummyLayer(runner_backend=MoeRunnerBackend.FLASHINFER_TRTLLM)
        )
        block_fp8_as_mxfp8_fi = _model_with(
            _DummyLayer(
                block_fp8_mxfp8_ready=True,
                quant_method=SimpleNamespace(
                    w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback,
                    block_fp8_as_mxfp8=True,
                    mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                ),
            )
        )
        per_tensor_fp8_model = _model_with(
            _DummyLayer(
                quant_method=SimpleNamespace(
                    w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback,
                    block_quant=False,
                )
            )
        )
        marlin_fp8_model = _model_with(
            _DummyLayer(
                quant_method=SimpleNamespace(
                    w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback,
                    block_quant=True,
                    use_marlin=True,
                )
            )
        )
        block_fp8_as_mxfp8_fallback = _model_with(
            _DummyLayer(
                block_fp8_mxfp8_ready=False,
                quant_method=SimpleNamespace(
                    w8a8_block_fp8_linear=deepgemm_w8a8_block_fp8_linear_with_fallback,
                    block_fp8_as_mxfp8=True,
                    mxfp8_dense_backend=Mxfp8DenseGemmBackend.FLASHINFER_CUTLASS,
                ),
            )
        )
        fi_deepgemm_block_fp8 = _model_with(
            _DummyLayer(
                quant_method=SimpleNamespace(
                    w8a8_block_fp8_linear=flashinfer_deepgemm_w8a8_block_fp8_linear_with_fallback,
                    block_quant=True,
                )
            )
        )
        partial_block_fp8 = _model_with(
            _DummyLayer(
                scheme=SimpleNamespace(
                    w8a8_block_fp8_linear=functools.partial(
                        deepgemm_w8a8_block_fp8_linear_with_fallback
                    )
                )
            )
        )
        mxfp8_dg_model = _model_with(
            _DummyLayer(
                quant_method=SimpleNamespace(
                    mxfp8_dense_backend=Mxfp8DenseGemmBackend.DEEP_GEMM
                )
            )
        )
        packed_mxfp8_input_model = _model_with(_DummyLayer(deepgemm_mxfp8_input=True))
        mla_dg_bmm_model = _model_with(_DummyLayer(use_deep_gemm_bmm=True))
        dg_moe_attr = _model_with(
            _DummyLayer(runner_backend=MoeRunnerBackend.DEEP_GEMM)
        )
        dg_moe_runner = _model_with(
            _DummyLayer(
                quant_method=SimpleNamespace(
                    runner=SimpleNamespace(runner_backend=MoeRunnerBackend.DEEP_GEMM)
                )
            )
        )

        with self._runtime():
            for name, model, expected in (
                ("bf16_dense", bf16_model, False),
                ("flashinfer_moe", fi_moe_model, False),
                ("per_tensor_fp8", per_tensor_fp8_model, False),
                ("marlin_fp8", marlin_fp8_model, False),
                ("block_fp8_as_mxfp8_on_flashinfer", block_fp8_as_mxfp8_fi, False),
                ("no_modules_stub", SimpleNamespace(), False),
                ("block_fp8_direct", _deepgemm_model(), True),
                ("flashinfer_deepgemm_block_fp8", fi_deepgemm_block_fp8, True),
                ("block_fp8_partial_scheme", partial_block_fp8, True),
                ("block_fp8_as_mxfp8_fallback", block_fp8_as_mxfp8_fallback, True),
                ("mxfp8_deepgemm", mxfp8_dg_model, True),
                ("deepgemm_mxfp8_input", packed_mxfp8_input_model, True),
                ("mla_deepgemm_bmm", mla_dg_bmm_model, True),
                ("moe_runner_backend_attr", dg_moe_attr, True),
                ("moe_quant_method_runner", dg_moe_runner, True),
            ):
                with self.subTest(name):
                    self.assertEqual(gate(_runner(model=model)), expected)

            with envs.SGLANG_OPT_BF16_FP32_GEMM_ALGO.override("deep_gemm"):
                self.assertTrue(gate(_runner(model=bf16_model)))

            # BF16 model skips the extra pre-compile forward and TP barrier.
            self.events.clear()
            self._run(
                lambda: self.events.append(f"fwd:{self.in_autotune}"),
                _runner(model=bf16_model),
            )
            self.assertEqual(self.events, ["fi_on", "fwd:True", "/fi_on"])

    def test_extend_and_draft_passes_reuse_callbacks_cleanly(self):
        buffers = SimpleNamespace(input_ids=torch.zeros((8,), dtype=torch.int64))
        runs, hooks = [], []

        def fake_dummy(*, batch_size, run_ctx, forward_mode_override, **_):
            with run_ctx:
                runs.append((self.in_autotune, forward_mode_override, batch_size))

        ext = SimpleNamespace(
            model_runner=_runner(),
            _alloc_dummy_decode_buffers=Mock(return_value=buffers),
            _dummy_run=fake_dummy,
        )
        with (
            self._runtime(world_size=1),
            envs.SGLANG_FLASHINFER_AUTOTUNE_EXTEND.override(True),
            patch.object(autotune, "max_prefill_buffer_tokens", return_value=8),
            patch.object(torch.cuda, "empty_cache"),
        ):
            autotune.maybe_flashinfer_autotune_extend(ext, decode_num_tokens=4)
        self.assertEqual(
            runs, [(False, ForwardMode.EXTEND, 8), (True, ForwardMode.EXTEND, 8)]
        )

        draft = SimpleNamespace(model_runner=_runner(is_draft=True))
        with (
            self._runtime(durations=[0.75], world_size=2),
            patch.object(
                autotune, "should_run_flashinfer_tuning_pass", return_value=True
            ),
        ):
            for _ in range(2):
                autotune.maybe_flashinfer_autotune_speculative_draft(
                    draft,
                    lambda: _touch(n=128),
                    post_warmup_hook=lambda: hooks.append(self.in_autotune),
                )
        self.assertEqual(hooks, [False, True])

    def test_compile_time_attributed_separately_and_resets(self):
        def fwd():
            _touch(n=256, kernel_type=_GEMM)
            _touch(n=512, num_groups=4, kernel_type=_GROUPED)
            if self.in_autotune:
                self.now += 2.0

        with self._runtime(durations=[3.5, 1.5, 1.25, 1.5], world_size=1):
            with self.assertLogs(autotune.logger, "INFO") as logs:
                self._run(fwd)
            dg = [m for m in logs.output if "compile_time=" in m]
            fi = [m for m in logs.output if "FlashInfer autotune completed" in m]
            self.assertEqual(len(dg), 1)
            self.assertIn("compile_time=5.00s, kernel_groups=2", dg[0])
            self.assertEqual(len(fi), 1)
            self.assertTrue("2.00s" in fi[0] and "DeepGEMM" not in fi[0])

            with self.assertLogs(autotune.logger, "INFO") as warm:
                self._run(fwd)
            self.assertTrue(
                any("compile_time=0.00s, kernel_groups=0" in m for m in warm.output)
            )

            with self.assertRaisesRegex(RuntimeError, "boom"):
                with compile_utils.track_deep_gemm_compile_time():
                    raise RuntimeError("boom")
            with compile_utils.track_deep_gemm_compile_time() as stats:
                _touch(n=1024)
            self.assertEqual(
                (round(stats.compile_time_s, 2), stats.num_compiled_groups), (1.25, 1)
            )

            with self.assertLogs(autotune.logger, "INFO") as direct:
                with autotune.flashinfer_autotune_context(_runner(), run_lm_head=False):
                    _touch(n=2048)
                    self.now += 0.5
            self.assertTrue(any("2.00s" in m and "1.50s" in m for m in direct.output))


if __name__ == "__main__":
    unittest.main()
