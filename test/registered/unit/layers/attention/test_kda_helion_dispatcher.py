import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups.attention_hook import handle_linear_attn_backend
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.srt.layers.attention.linear.kernels.kda_helion import HelionKDAKernel
from sglang.srt.layers.attention.linear.utils import LinearAttnKernelBackend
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


class TestKDAPrefillConvOnCpu(unittest.TestCase):
    def test_cpu_prefill_conv_keeps_interleaved_qkv(self):
        triton = LinearAttnKernelBackend.TRITON
        with patch(
            "sglang.srt.layers.attention.linear.kda_backend.is_cpu", return_value=True
        ):
            dispatcher = KDAKernelDispatcher(
                decode_backend=triton, prefill_backend=triton, verify_backend=triton
            )

        def conv_cpu(x, *args, output_split_size=0, **kwargs):
            # The contract of sgl_kernel.mamba.causal_conv1d_fn_cpu.
            assert output_split_size == 0
            return x

        layer = SimpleNamespace(q_dim=4, k_dim=4, v_dim=4, conv_weights=None, bias=None)
        mixed_qkv = torch.arange(24.0).reshape(2, 12)
        with patch(
            "sglang.srt.layers.attention.linear.kda_backend.causal_conv1d_fn", conv_cpu
        ):
            qkv = KDAAttnBackend._convolve_prefill(
                SimpleNamespace(
                    kernel_dispatcher=dispatcher,
                    forward_metadata=SimpleNamespace(query_start_loc=None),
                ),
                layer,
                SimpleNamespace(
                    extend_prefix_lens=torch.zeros(1, dtype=torch.int64),
                    extend_seq_lens_cpu=[2],
                ),
                mixed_qkv,
                None,
                None,
            )
        for got, want in zip(qkv, mixed_qkv.split(4, dim=-1)):
            self.assertTrue(torch.equal(got, want))


if __name__ == "__main__":
    unittest.main()
