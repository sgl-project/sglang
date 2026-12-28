import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
from sglang.srt.environ import envs
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.srt.layers.attention.linear.utils import (
    LinearAttnBackends,
    LinearAttnKernelBackend,
)
from sglang.srt.runtime_context import override_platform
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestHelionKDADispatcher(unittest.TestCase):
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


class TestKDABackendDeterministicWiring(unittest.TestCase):
    """KDAAttnBackend checks the runner's resolved backends and the pool's state dtype
    at init in deterministic (batch-invariant) mode only, and the runner turns on the
    batch-invariant flag the KDA backend and kernels read."""

    def _init_backend(
        self,
        *,
        deterministic,
        state_dtype=torch.float32,
        int8_checkpoint=False,
        decode="triton",
        verify="triton",
    ):
        from sglang.srt.layers.attention.linear import kda_backend

        def base_init(backend, model_runner):
            backend.req_to_token_pool = SimpleNamespace(size=1)
            backend.state_pool = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.zeros(1, dtype=state_dtype),
                    conv=[torch.zeros(2, 3)],
                ),
                verify_scratch_by_request_unit=False,
            )

        backends = _backends(prefill="triton", decode=decode, verify=verify)
        with (
            patch.object(kda_backend.MambaAttnBackendBase, "__init__", base_init),
            patch.object(
                kda_backend,
                "get_exec",
                return_value=SimpleNamespace(
                    mamba=SimpleNamespace(enable_int8_mamba_checkpoint=int8_checkpoint)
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
                return_value=SimpleNamespace(
                    speculative_eagle_topk=None, speculative_algorithm=None
                ),
            ),
            # Keep the real dispatcher and allocate only one CPU scratch row.
            patch(
                "sglang.srt.layers.attention.linear.utils.max_verify_batch_size",
                return_value=1,
            ),
        ):
            return KDAAttnBackend(SimpleNamespace(device="cpu"))

    def test_init_checks_the_resolved_settings_in_deterministic_mode(self):
        for settings, error in (
            (dict(state_dtype=torch.bfloat16), "fp32 recurrent state"),
            (dict(int8_checkpoint=True), "int8-mamba-checkpoint"),
            (
                dict(decode="flashinfer"),
                "--linear-attn-decode-backend resolved to flashinfer",
            ),
            (
                dict(verify="nv_cutedsl"),
                "--linear-attn-verify-backend resolved to nv_cutedsl",
            ),
        ):
            with self.subTest(**settings), self.assertRaisesRegex(ValueError, error):
                self._init_backend(deterministic=True, **settings)

    def test_init_skips_the_check_in_normal_mode(self):
        backend = self._init_backend(
            deterministic=False,
            state_dtype=torch.bfloat16,
            int8_checkpoint=True,
            verify="nv_cutedsl",
        )
        self.assertEqual(backend.state_pool.mamba_cache.temporal.dtype, torch.bfloat16)
        self.assertIs(
            backend.kernel_dispatcher.verify_backend, LinearAttnKernelBackend.NV_CUTEDSL
        )

    def test_batch_invariant_mode_installs_no_chain_verify(self):
        """The one-kernel chain verifies take only some batch sizes, so a request's
        verify would follow its batch."""
        from sglang.srt.layers.attention.linear import kda_backend

        with (
            patch.object(
                kda_backend.TritonKDAKernel, "supports_fused_chain_verify", True
            ),
            patch.object(kda_backend, "is_gfx95_supported", return_value=True),
            patch("sglang.kernels.ops.attention.linear.kda_gfx950_prefill.preload"),
            envs.SGLANG_OPT_FUSED_KDA_VERIFY.override(True),
        ):
            normal = self._init_backend(deterministic=False)
            invariant = self._init_backend(deterministic=True)
        self.assertIsNotNone(normal._fused_chain_verify_fn)
        self.assertIsNotNone(normal._hip_chain_verify_fn)
        self.assertIsNone(invariant._fused_chain_verify_fn)
        self.assertIsNone(invariant._hip_chain_verify_fn)

    def test_deterministic_inference_enables_batch_invariant_mode(self):
        from sglang.srt.batch_invariant_ops import batch_invariant_ops as ops
        from sglang.srt.layers.attention.linear import kda_backend
        from sglang.srt.model_executor import model_runner

        for deterministic in (False, True):
            exec_cfg = SimpleNamespace(
                deterministic=SimpleNamespace(
                    enable_deterministic_inference=deterministic
                )
            )
            with (
                self.subTest(deterministic=deterministic),
                ops.set_batch_invariant_mode(False),
                patch.object(model_runner, "get_exec", return_value=exec_cfg),
                # Exercise the real mode switch without registering device kernels.
                patch.object(ops, "get_dispatch_device_backend", return_value="CPU"),
                patch.object(ops, "_is_npu", False),
                patch.object(torch.library, "Library"),
            ):
                model_runner.ModelRunner.maybe_enable_batch_invariant_mode(
                    SimpleNamespace()
                )
                self.assertIs(
                    kda_backend.is_batch_invariant_mode_enabled(), deterministic
                )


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


class TestDeterministicKdaPrefillDefault(unittest.TestCase):
    """An automatic prefill default never leaves Triton in deterministic mode; an
    explicit choice passes selection and the startup check refuses it."""

    def _select(self, *, deterministic, explicit, is_cuda, platform_backend):
        from sglang.srt.layers.attention.linear.selection import (
            LinearAttnFamily,
            LinearAttnLaunch,
            LinearAttnModelFacts,
            LinearAttnPlatformFacts,
            select_linear_attn_backends,
        )

        return select_linear_attn_backends(
            launch=LinearAttnLaunch(
                backend="triton",
                decode_backend=None,
                prefill_backend=explicit,
                verify_backend=None,
                deterministic_inference=deterministic,
                chunked_prefill_size=8192,
                dynamic_chunking=False,
                two_batch_overlap=False,
                full_prefill_cuda_graph=False,
            ),
            model=LinearAttnModelFacts(
                family=LinearAttnFamily.KDA, kda_gate_lower_bound=-5.0
            ),
            platform=LinearAttnPlatformFacts(
                is_cuda=is_cuda,
                is_npu=False,
                device_capability=(10, 0) if is_cuda else None,
                cuda_version="13.0",
                flashinfer_gdn_prefill_available=lambda: True,
                kda_prefill_backend=platform_backend,
            ),
        ).prefill.value

    def test_unset_backend_stays_on_triton(self):
        # A platform with FlashKDA (SAIL PLA) and a CUDA device with FlashInfer.
        for is_cuda, platform_backend, normal in (
            (False, "flashkda", "flashkda"),
            (True, None, "flashinfer"),
        ):
            with self.subTest(is_cuda=is_cuda, platform_backend=platform_backend):
                kwargs = dict(
                    explicit=None, is_cuda=is_cuda, platform_backend=platform_backend
                )
                self.assertEqual(self._select(deterministic=False, **kwargs), normal)
                self.assertEqual(self._select(deterministic=True, **kwargs), "triton")

    def test_explicit_backend_is_kept_and_refused_at_startup(self):
        from sglang.srt.layers.attention.linear.kda_backend import (
            check_deterministic_kda,
        )

        chosen = self._select(
            deterministic=True,
            explicit="flashkda",
            is_cuda=False,
            platform_backend="flashkda",
        )
        self.assertEqual(chosen, "flashkda")
        with self.assertRaisesRegex(ValueError, "prefill only on the triton"):
            check_deterministic_kda(
                state_dtype=torch.float32,
                backends=_backends(prefill=chosen, decode="triton", verify="triton"),
                int8_checkpoint=False,
            )


class TestGlm5NextFusedOnormHandoff(unittest.TestCase):
    def test_batch_invariant_mode_never_offers_the_fused_norm_gate(self):
        """The fused decode kernel engages only below a token count, so in
        batch-invariant mode no step offers it the output-norm gate."""
        from sglang.srt.models import glm5_next

        for invariant in (False, True):
            with (
                self.subTest(invariant=invariant),
                patch.object(
                    glm5_next,
                    "is_batch_invariant_mode_enabled",
                    return_value=invariant,
                ),
            ):
                offered = [
                    glm5_next.kda_fused_onorm_offered(
                        is_decode=True, num_tokens=n, max_tokens=64
                    )
                    for n in (1, 63, 64, 512)
                ]
                expected = [False] * 4 if invariant else [True, True, False, False]
                self.assertEqual(offered, expected)
                self.assertFalse(
                    glm5_next.kda_fused_onorm_offered(
                        is_decode=False, num_tokens=1, max_tokens=64
                    )
                )


if __name__ == "__main__":
    unittest.main()
