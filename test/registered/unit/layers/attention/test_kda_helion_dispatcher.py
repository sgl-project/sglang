import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.srt.layers.attention.linear.kernels.kda_helion import HelionKDAKernel
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHelionKDADispatcher(unittest.TestCase):
    def _make_dispatcher(
        self,
        decode_backend,
        prefill_backend,
        verify_backend=LinearAttnKernelBackend.TRITON,
    ):
        helion_kernel = MagicMock(
            spec=HelionKDAKernel,
            supports_packed_decode=True,
            supports_packed_decode_safe_gate=HelionKDAKernel.supports_packed_decode_safe_gate,
            supports_safe_gate_verify=HelionKDAKernel.supports_safe_gate_verify,
        )
        with (
            patch(
                "sglang.srt.layers.attention.linear.kda_backend.is_cuda",
                return_value=True,
            ),
            patch(
                "sglang.srt.layers.attention.linear.kernels.kda_helion.HelionKDAKernel",
                return_value=helion_kernel,
            ) as constructor,
        ):
            dispatcher = KDAKernelDispatcher(
                decode_backend=decode_backend,
                prefill_backend=prefill_backend,
                verify_backend=verify_backend,
            )
        return dispatcher, helion_kernel, constructor

    def test_replayssm_accepts_helion_and_rejects_other_backends(self):
        with (
            override_platform(is_sm100=False),
            override_platform(is_cuda=False),
        ):
            helion_args = ServerArgs(
                model_path="dummy",
                linear_attn_decode_backend="helion",
                enable_linear_replayssm=True,
            )
            handle_linear_attn_backend(helion_args)

            flashinfer_args = ServerArgs(
                model_path="dummy",
                linear_attn_decode_backend="flashinfer",
                enable_linear_replayssm=True,
            )
            with self.assertRaisesRegex(ValueError, "Triton, or Helion"):
                handle_linear_attn_backend(flashinfer_args)


class TestDeterministicKDAChecks(unittest.TestCase):
    """Deterministic inference refuses the resolved KDA settings under which a
    request's result depends on where chunked prefill cuts it or on its batchmates."""

    @staticmethod
    def _check(
        state_dtype=torch.float32,
        prefill="triton",
        decode="triton",
        verify="triton",
        int8_checkpoint=False,
    ):
        from sglang.srt.layers.attention.linear.kda_backend import (
            check_deterministic_kda,
        )

        check_deterministic_kda(
            state_dtype=state_dtype,
            backends=_backends(prefill=prefill, decode=decode, verify=verify),
            int8_checkpoint=int8_checkpoint,
        )

    def test_non_fp32_state_is_refused(self):
        # The pool dtype, also when it comes from SGLANG_MAMBA_SSM_DTYPE or the config.
        for dtype in (torch.bfloat16, torch.float16):
            with self.assertRaisesRegex(ValueError, "fp32 recurrent state"):
                self._check(state_dtype=dtype)

    def test_non_triton_backend_is_refused_in_every_phase(self):
        for phase, backend in (
            ("prefill", "flashinfer"),
            ("prefill", "flashkda"),
            ("decode", "flashinfer"),
            ("decode", "cutedsl"),
            ("verify", "flashinfer"),
            ("verify", "nv_cutedsl"),
        ):
            with self.assertRaisesRegex(
                ValueError, f"--linear-attn-{phase}-backend resolved to {backend}"
            ):
                self._check(**{phase: backend})

    def test_int8_checkpoint_is_refused(self):
        with self.assertRaisesRegex(ValueError, "int8-mamba-checkpoint"):
            self._check(int8_checkpoint=True)

    def test_fp32_state_and_triton_everywhere_pass(self):
        self._check()


class _StopInit(Exception):
    pass


class TestKDABackendDeterministicWiring(unittest.TestCase):
    """KDAAttnBackend checks the runner's resolved backends and the pool's state dtype
    at init in deterministic (batch-invariant) mode only, and the runner turns on the
    batch-invariant flag the KDA backend and kernels read."""

    def _init_backend(self, *, deterministic, check):
        from sglang.srt.layers.attention.linear import kda_backend

        def base_init(backend, model_runner):
            backend.state_pool = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.zeros(1, dtype=torch.bfloat16),
                    conv=[torch.zeros(2, 3)],
                )
            )

        exec_cfg = SimpleNamespace(
            mamba=SimpleNamespace(enable_int8_mamba_checkpoint=True),
        )
        backends = _backends(prefill="triton", decode="flashinfer", verify="triton")
        with (
            patch.object(kda_backend.MambaAttnBackendBase, "__init__", base_init),
            patch.object(kda_backend, "get_exec", return_value=exec_cfg),
            patch.object(
                kda_backend,
                "is_batch_invariant_mode_enabled",
                return_value=deterministic,
            ),
            patch.object(
                kda_backend, "bound_linear_attn_backends", return_value=backends
            ),
            patch.object(kda_backend, "check_deterministic_kda", check),
            patch.object(
                kda_backend,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=None),
            ),
            # Stop right after the check; the rest of init needs real pools.
            patch.object(
                KDAAttnBackend, "_create_kernel_dispatcher", side_effect=_StopInit
            ),
        ):
            with self.assertRaises(_StopInit):
                KDAAttnBackend(SimpleNamespace())
        return backends

    def test_init_checks_the_resolved_settings_in_deterministic_mode(self):
        check = MagicMock()
        backends = self._init_backend(deterministic=True, check=check)
        check.assert_called_once_with(
            state_dtype=torch.bfloat16, backends=backends, int8_checkpoint=True
        )

    def test_init_skips_the_check_in_normal_mode(self):
        check = MagicMock()
        self._init_backend(deterministic=False, check=check)
        check.assert_not_called()

    def _chain_verify_fns(self, *, deterministic):
        from sglang.srt.layers.attention.linear import kda_backend

        installed = {}

        def base_init(backend, model_runner):
            installed["backend"] = backend
            backend.req_to_token_pool = SimpleNamespace(size=1)
            backend.state_pool = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.zeros(1, dtype=torch.float32),
                    conv=[torch.zeros(2, 3)],
                ),
                verify_scratch_by_request_unit=False,
            )

        backends = _backends(prefill="triton", decode="triton", verify="triton")

        def stop(*args, **kwargs):
            backend = installed.pop("backend")
            installed["fused"] = backend._fused_chain_verify_fn
            installed["hip"] = backend._hip_chain_verify_fn
            raise _StopInit

        with (
            patch.object(kda_backend.MambaAttnBackendBase, "__init__", base_init),
            patch.object(
                kda_backend,
                "get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(enable_int8_mamba_checkpoint=False)
                ),
            ),
            patch.object(
                kda_backend,
                "is_batch_invariant_mode_enabled",
                return_value=deterministic,
            ),
            patch.object(
                kda_backend, "bound_linear_attn_backends", return_value=backends
            ),
            patch.object(
                kda_backend,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=None),
            ),
            patch.object(
                KDAAttnBackend,
                "_create_kernel_dispatcher",
                return_value=SimpleNamespace(
                    verify_kernel=SimpleNamespace(supports_fused_chain_verify=True)
                ),
            ),
            patch.object(kda_backend, "_validate_flashinfer_kda_state_offsets"),
            patch.object(kda_backend, "is_hip", return_value=True),
            patch.object(kda_backend, "is_gfx95_supported", return_value=True),
            patch("sglang.kernels.ops.attention.linear.kda_gfx950_prefill.preload"),
            patch.object(kda_backend, "build_verify_intermediate_state_indices", stop),
            envs.SGLANG_OPT_FUSED_KDA_VERIFY.override(True),
        ):
            with self.assertRaises(_StopInit):
                KDAAttnBackend(SimpleNamespace(device="cpu"))
        return installed

    def test_batch_invariant_mode_installs_no_chain_verify(self):
        """The one-kernel chain verifies take only some batch sizes, so a request's
        verify would follow its batch."""
        normal = self._chain_verify_fns(deterministic=False)
        self.assertIsNotNone(normal["fused"])
        self.assertIsNotNone(normal["hip"])
        self.assertEqual(
            self._chain_verify_fns(deterministic=True), {"fused": None, "hip": None}
        )

    def test_deterministic_inference_enables_batch_invariant_mode(self):
        from sglang.srt.model_executor import model_runner

        for deterministic in (False, True):
            exec_cfg = SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=deterministic
                )
            )
            with (
                patch.object(model_runner, "get_exec", return_value=exec_cfg),
                patch(
                    "sglang.srt.batch_invariant_ops.enable_batch_invariant_mode"
                ) as enable,
            ):
                model_runner.ModelRunner.maybe_enable_batch_invariant_mode(
                    SimpleNamespace()
                )
            self.assertEqual(enable.called, deterministic)


def _backends(*, prefill, decode, verify):
    return LinearAttnBackends(
        prefill=LinearAttnKernelBackend(prefill),
        decode=LinearAttnKernelBackend(decode),
        verify=LinearAttnKernelBackend(verify),
    )


class TestKDACuteDslVerifySelection(unittest.TestCase):
    def test_cute_verify_gate_admits_sm90_and_sm100_only(self):
        """Outside the gate, nv_cutedsl verify silently runs Triton instead.

        SM90 passes only in CUDA graph capture; its eager verify keeps Triton.
        """
        heads, dim, steps = 2, 128, 4
        width = heads * dim
        layer = SimpleNamespace(
            bias=None,
            lower_bound=-5.0,
            num_q_heads=heads,
            num_k_heads=heads,
            num_v_heads=heads,
            head_q_dim=dim,
            head_k_dim=dim,
            head_v_dim=dim,
            q_dim=width,
            k_dim=width,
            v_dim=width,
            conv_weights=torch.zeros(3 * width, 4, dtype=torch.float32),
        )
        backend = KDAAttnBackend.__new__(KDAAttnBackend)
        backend.state_pool = None
        backend.kernel_dispatcher = KDAKernelDispatcher(
            decode_backend=LinearAttnKernelBackend.TRITON,
            prefill_backend=LinearAttnKernelBackend.TRITON,
            verify_backend=LinearAttnKernelBackend.NV_CUTEDSL,
        )
        verify_args = dict(
            layer=layer,
            mixed_qkv=torch.zeros(steps, 3 * width, dtype=torch.bfloat16),
            a=torch.zeros(1, steps, width, dtype=torch.bfloat16),
            b=torch.zeros(1, steps, heads, dtype=torch.bfloat16),
            draft_token_num=steps,
            ragged_layout=None,
            conv_states=torch.zeros(2, 3, 3 * width, dtype=torch.bfloat16),
            ssm_states=torch.zeros(2, heads, dim, dim, dtype=torch.float32),
            intermediate_state_cache=torch.zeros(
                1, steps, heads, dim, dim, dtype=torch.float32
            ),
            intermediate_conv_window_cache=torch.zeros(
                1, steps, 3, 3 * width, dtype=torch.bfloat16
            ),
            retrieve_parent_token=None,
            replayssm_rawv=None,
        )
        for capability, capturing, admitted in (
            (None, True, False),
            ((9, 0), True, True),
            ((9, 0), False, False),
            ((10, 0), True, True),
            ((10, 0), False, True),
            ((8, 0), True, False),
            ((12, 0), True, False),
        ):
            with (
                self.subTest(capability=capability, capturing=capturing),
                patch(
                    "sglang.srt.layers.attention.linear.kda_backend.is_cuda",
                    return_value=True,
                ),
                patch(
                    "sglang.srt.layers.attention.linear.kda_backend."
                    "get_is_capture_mode",
                    return_value=capturing,
                ),
                patch("importlib.util.find_spec", return_value=SimpleNamespace()),
                patch(
                    "sglang.srt.layers.attention.linear.kda_backend.current_arch",
                    return_value=SimpleNamespace(
                        cuda=(
                            SimpleNamespace(major=capability[0])
                            if capability is not None
                            else None
                        )
                    ),
                ),
            ):
                self.assertIs(
                    backend._can_run_dspark_cutedsl_mtp(**verify_args), admitted
                )


class TestDeterministicKdaVerifyDefault(unittest.TestCase):
    """The Kimi and GLM-5-Next hooks run before handle_deterministic_inference.
    With speculative decoding and no verify backend, deterministic inference
    (explicit, or from --rl-on-policy-target) must resolve verify to triton;
    otherwise the CuTeDSL defaults stay, and an explicit backend is kept."""

    def _resolve(self, model_hook, *, platform, **fields):
        from sglang.srt.arg_groups.attention_hook import (
            handle_deterministic_inference,
        )
        from sglang.srt.arg_groups.overrides import resolution_result

        server_args = ServerArgs(
            model_path="dummy", speculative_algorithm="EAGLE", **fields
        )
        with (
            override_platform(**platform),
            envs.SGLANG_VLM_CACHE_SIZE_MB.override(envs.SGLANG_VLM_CACHE_SIZE_MB.get()),
            envs.SGLANG_ENABLE_DETERMINISTIC_INFERENCE.override(False),
        ):
            model_hook(server_args)
            handle_deterministic_inference(server_args)
        return (
            resolution_result(server_args, "linear_attn_verify_backend"),
            bool(resolution_result(server_args, "enable_deterministic_inference")),
        )

    def _check(self, model_hook, platform, **extra):
        for name, fields, expected in (
            ("neither", {}, ("nv_cutedsl", False)),
            ("explicit", {"enable_deterministic_inference": True}, ("triton", True)),
            ("on-policy", {"rl_on_policy_target": "fsdp"}, ("triton", True)),
            (
                "explicit backend",
                {
                    "enable_deterministic_inference": True,
                    "linear_attn_verify_backend": "nv_cutedsl",
                },
                ("nv_cutedsl", True),
            ),
        ):
            with self.subTest(name=name):
                self.assertEqual(
                    self._resolve(model_hook, platform=platform, **fields, **extra),
                    expected,
                )

    def test_kimi_sm100(self):
        from sglang.srt.arg_groups.kimi_k3_hook import (
            apply_kimi_k3_spec_backend_defaults,
        )

        self._check(
            apply_kimi_k3_spec_backend_defaults,
            dict(is_cuda=True, is_hip=False, is_gfx95=False, is_sm100=True),
        )

    def test_glm5_next_sm100_and_sm90_replayssm(self):
        from sglang.srt.arg_groups.glm5_next_hook import (
            apply_glm5_next_spec_backend_defaults,
        )

        self._check(
            apply_glm5_next_spec_backend_defaults,
            dict(is_cuda=True, is_hip=False, is_gfx95=False, is_sm100=True),
        )
        self._check(
            apply_glm5_next_spec_backend_defaults,
            dict(is_cuda=True, is_hip=False, is_gfx95=False, is_sm90=True),
            enable_linear_replayssm_spec=True,
        )

    def test_the_startup_check_keeps_refusing_an_explicit_backend(self):
        from sglang.srt.layers.attention.linear.kda_backend import (
            check_deterministic_kda,
        )

        with self.assertRaisesRegex(ValueError, "verify only on the triton"):
            check_deterministic_kda(
                state_dtype=torch.float32,
                backends=_backends(
                    prefill="triton", decode="triton", verify="nv_cutedsl"
                ),
                int8_checkpoint=False,
            )


if __name__ == "__main__":
    unittest.main()
