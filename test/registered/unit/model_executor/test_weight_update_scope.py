"""A runner's online weight update restores, loads and post-processes its
weights with the MoE choices its layers were built with, so a draft built with
its own MoE runner prepares reloaded weights for that runner."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.configs.model_execution import (
    ModelExecutionConfig,
    ModelRole,
    build_moe_backends,
    model_execution_config,
)
from sglang.srt.layers.moe.utils import (
    _fp4_allgather_disabled,
    get_moe_a2a_backend,
    get_moe_runner_backend,
    initialize_moe_config,
    uses_speculative_a2a_workspace,
)
from sglang.srt.model_executor import model_runner as mr
from sglang.srt.model_executor.model_runner_components import (
    weight_updater as updater_module,
)
from sglang.srt.runtime_context import (
    ParallelContext,
    RuntimeContext,
    get_context,
    install_model_execution_configs,
    use_context,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, enter_scope

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

# (runner, all-to-all, FP4 allgather disabled, speculative workspace)
_TARGET_VIEW = ("triton", "none", False, False)
# A STANDALONE draft builds with its own runner and all-to-all backend.
_DRAFT_VIEW = ("cutlass", "none", True, True)


def _moe_view():
    return (
        get_moe_runner_backend().value,
        get_moe_a2a_backend().value,
        _fp4_allgather_disabled(),
        uses_speculative_a2a_workspace(),
    )


class TestWeightUpdateScope(CustomTestCase):
    def setUp(self):
        enter_scope(self, use_context(RuntimeContext(ParallelContext())))
        override = get_context().override_server_args(
            moe_runner_backend="triton",
            moe_a2a_backend="none",
            speculative_moe_runner_backend="cutlass",
            speculative_algorithm="STANDALONE",
            speculative_num_steps=3,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=4,
        )
        override.install()
        self.addCleanup(override.restore)
        initialize_moe_config()
        install_model_execution_configs(
            {
                role: ModelExecutionConfig(moe_backends=build_moe_backends(role))
                for role in (ModelRole.TARGET, ModelRole.DRAFT)
            }
        )

    def _updater(self, is_draft_worker):
        runner = mr.ModelRunner.__new__(mr.ModelRunner)
        runner.is_draft_worker = is_draft_worker
        runner.execution_config = model_execution_config(runner.model_role)
        runner.model = SimpleNamespace()
        return runner, updater_module.WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: runner.model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: runner,
            weight_scope=runner.weight_update_scope,
        )

    def _session_runners(self, updater):
        seen = {}

        def record(name):
            def call(*args, **kwargs):
                seen[name] = _moe_view()

            return call

        loader = updater_module.DefaultModelLoader
        with (
            mock.patch.object(
                loader, "restore_weights_before_loading", record("restore")
            ),
            mock.patch.object(loader, "postprocess_weights", record("postprocess")),
            mock.patch.object(updater_module, "post_load_weights", record("post_load")),
            mock.patch.object(updater_module, "_discard_pending_weight_halves"),
            mock.patch.object(
                updater_module, "_unpaired_weight_halves_error", return_value=None
            ),
        ):
            updater.begin_weight_update()
            updater.end_weight_update(run_post_load=True)
        return seen

    def test_draft_update_post_processes_for_the_draft_choices(self):
        _, updater = self._updater(is_draft_worker=True)
        seen = self._session_runners(updater)
        self.assertEqual(
            seen,
            {
                "restore": _DRAFT_VIEW,
                "post_load": _DRAFT_VIEW,
                "postprocess": _DRAFT_VIEW,
            },
        )
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()

    def test_target_update_post_processes_for_the_target_choices(self):
        _, updater = self._updater(is_draft_worker=False)
        seen = self._session_runners(updater)
        self.assertEqual(
            seen,
            {
                "restore": _TARGET_VIEW,
                "post_load": _TARGET_VIEW,
                "postprocess": _TARGET_VIEW,
            },
        )

    def test_draft_tensor_update_loads_with_the_draft_choices(self):
        runner, updater = self._updater(is_draft_worker=True)
        seen = []
        runner.model = SimpleNamespace(
            load_weights=lambda named_tensors: seen.append(_moe_view())
        )
        with (
            mock.patch.object(
                updater_module,
                "_unsupported_derived_weight_cache_error",
                return_value=None,
            ),
            mock.patch.object(updater_module, "assert_weight_cache_inactive"),
            mock.patch.object(updater_module, "monkey_patch_torch_reductions"),
            mock.patch.object(updater_module, "_engine_rank", return_value=0),
        ):
            ok, message = updater.update_weights_from_tensor(
                [("w", torch.zeros(1))], load_format=None
            )
        self.assertTrue(ok, message)
        self.assertEqual(seen, [_DRAFT_VIEW])
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()

    def test_a_failing_draft_update_restores_the_target_choices(self):
        _, updater = self._updater(is_draft_worker=True)
        failing = mock.Mock(side_effect=RuntimeError("restore failed"))
        with (
            mock.patch.object(
                updater_module.DefaultModelLoader,
                "restore_weights_before_loading",
                failing,
            ),
            mock.patch.object(updater_module, "_discard_pending_weight_halves"),
        ):
            with self.assertRaisesRegex(RuntimeError, "restore failed"):
                updater.begin_weight_update()
        failing.assert_called_once()
        # Outside every model scope a serving process has no current model.
        with self.assertRaisesRegex(RuntimeError, "outside any model scope"):
            get_moe_runner_backend()

    def test_ipc_mid_restore_failure_repacks_without_requantizing(self):
        from sglang.srt.layers.quantization import fp8 as fp8_mod
        from sglang.srt.layers.quantization import fp8_utils
        from sglang.srt.layers.quantization.fp8_utils import Mxfp8DenseGemmBackend

        with (
            mock.patch.object(
                fp8_utils,
                "resolve_mxfp8_dense_gemm_backend",
                return_value=Mxfp8DenseGemmBackend.GFX95_MXFP8_AITER_1X32,
            ),
            mock.patch.object(fp8_mod, "_is_fp8_fnuz", False),
        ):
            qm = fp8_mod.Fp8LinearMethod(
                fp8_mod.Fp8Config(is_checkpoint_fp8_serialized=False, use_mxfp8=True)
            )
            w = (
                torch.arange(32 * 64, dtype=torch.int64)
                .remainder(127)
                .to(torch.uint8)
                .view(32, 64)
                .view(torch.float8_e4m3fn)
            )
            s = torch.full((32, 2), 127, dtype=torch.uint8)

            def _layer():
                m = torch.nn.Module()
                m.weight = torch.nn.Parameter(w.clone(), requires_grad=False)
                m.weight.is_shuffled = True
                m.weight_scale_inv = torch.nn.Parameter(s.clone(), requires_grad=False)
                m.aiter_bpreshuffled = True
                m.mxfp8_aiter_preshuffled = True
                return m

            def _run(fail_repack: bool):
                m0, m1 = _layer(), _layer()
                model = torch.nn.Module()
                model._weights_invalid_error = None
                real_unshuffle = fp8_mod.unshuffle_aiter_fp8_weight
                calls = 0

                def _unshuffle_fail_second(tensor):
                    nonlocal calls
                    calls += 1
                    if calls == 2:
                        raise RuntimeError("OOM")
                    return real_unshuffle(tensor)

                worker = SimpleNamespace(
                    get_model_loader=lambda: lambda *_a, **_k: None,
                    get_post_hook=lambda: lambda: None,
                    update_weights_from_ipc=lambda _h: worker.get_model_loader()([]),
                )
                _, updater = self._updater(is_draft_worker=False)
                ctx = (
                    mock.patch.object(
                        fp8_mod,
                        "shuffle_aiter_fp8_weight",
                        side_effect=RuntimeError("repack oom"),
                    )
                    if fail_repack
                    else mock.patch.object(
                        qm,
                        "_quantize_mxfp8_weights",
                        side_effect=AssertionError("requant"),
                    )
                )
                with (
                    mock.patch.object(
                        fp8_mod,
                        "unshuffle_aiter_fp8_weight",
                        side_effect=_unshuffle_fail_second,
                    ),
                    ctx,
                    self.assertRaisesRegex(RuntimeError, "OOM"),
                ):
                    updater._update_ipc_with_staged_scales(
                        worker,
                        SimpleNamespace(zmq_handles=[]),
                        model,
                        [(m0, qm), (m1, qm)],
                    )
                return m0, m1, model

            m0, m1, model = _run(fail_repack=False)
            self.assertIsNone(model._weights_invalid_error)
            self.assertTrue(m0.aiter_bpreshuffled and m1.aiter_bpreshuffled)
            self.assertTrue(m0.mxfp8_aiter_preshuffled and m0.weight.is_shuffled)
            self.assertTrue(m1.mxfp8_aiter_preshuffled and m1.weight.is_shuffled)
            self.assertIsNone(getattr(m0, "_restored_aiter_bpreshuffle", None))
            self.assertIsNone(getattr(m1, "_restored_aiter_bpreshuffle", None))
            self.assertTrue(
                torch.equal(m0.weight.data.view(torch.uint8), w.view(torch.uint8))
            )
            self.assertTrue(torch.equal(m0.weight_scale_inv.data, s))
            self.assertTrue(
                torch.equal(m1.weight.data.view(torch.uint8), w.view(torch.uint8))
            )

            _, _, bad = _run(fail_repack=True)
            self.assertIn("repack oom", bad._weights_invalid_error)


if __name__ == "__main__":
    unittest.main()
