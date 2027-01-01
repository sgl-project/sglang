"""Ascend GDP selection and dispatch without an accelerator."""

import multiprocessing
import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _select_npu():
    maybe_stub_sgl_kernel()
    from sglang.srt.layers.attention.linear.gdp_backend import _gdp_prefill_backend

    torch.utils.rename_privateuse1_backend("npu")
    with patch.object(torch.cuda, "get_device_capability", side_effect=AssertionError):
        return [_gdp_prefill_backend(torch.device(d)) for d in ("npu", "npu:0")]


class TestGDPDispatch(CustomTestCase):
    def test_npu_does_not_query_cuda(self):
        # Renaming PrivateUse1 is irreversible in the current process.
        with multiprocessing.get_context("fork").Pool(1) as pool:
            self.assertEqual(pool.apply(_select_npu), ["npu", "npu"])

    def test_npu_forward_paths(self):
        maybe_stub_sgl_kernel()
        from sglang.srt.hardware_backend.npu.attention import gdp_triton as npu
        from sglang.srt.layers.attention import hybrid_linear_attn_backend as hybrid
        from sglang.srt.layers.attention.linear import gdp_backend as gdp

        runner = Mock(device="cpu", is_draft_worker=False)
        runner.server_args.enable_mis = False
        runner.req_to_token_pool.size = 4
        runner.model_config.hf_text_config.gdp_num_householder = 2
        pool = runner.token_to_kv_pool.layer_router.part_view.return_value
        pool.mamba_cache.conv = [torch.zeros(4, 5, 8)]
        with (
            patch.object(
                hybrid,
                "get_spec",
                return_value=SimpleNamespace(speculative_eagle_topk=1),
            ),
            patch.object(
                hybrid,
                "get_memory",
                return_value=SimpleNamespace(enable_unified_memory=False),
            ),
            patch.object(gdp, "_gdp_prefill_backend", return_value="npu"),
            patch.object(
                gdp,
                "build_verify_intermediate_state_indices",
                return_value=torch.arange(4, dtype=torch.int32),
            ),
            patch.object(gdp, "get_exec", side_effect=AssertionError),
        ):
            backend = gdp.GDPAttnBackend(runner)
        self.assertFalse(backend.fused_gdp)
        self.assertEqual(tuple(backend.conv_states_shape), (4, 8, 5))
        slots = torch.tensor([2, 0], dtype=torch.int32)
        qsl_decode = torch.tensor([0, 1, 2], dtype=torch.int32)
        backend.forward_metadata = SimpleNamespace(
            mamba_cache_indices=slots,
            query_start_loc=qsl_decode,
            retrieve_parent_token=None,
        )
        # Ascend conv_states layout: [pool, window + extra_conv_len, channels]
        conv_states = torch.zeros(4, 5, 5)
        cache = Mock(
            conv=[conv_states],
            temporal=torch.zeros(4, 1, 1, 1),
            intermediate_ssm=torch.zeros(4, 3, 1, 1, 1),
            intermediate_conv_window=[None],
        )
        backend.state_layer_cache = Mock(return_value=cache)
        layer = SimpleNamespace(
            layer_id=0,
            num_v_heads=1,
            head_k_dim=1,
            head_v_dim=1,
            conv_weights=torch.randn(5, 4),
            bias=torch.zeros(5),
            activation="silu",
            A_log=torch.zeros(1),
            dt_bias=torch.zeros(1),
        )
        batch = Mock(
            mamba_track_mask=None,
            req_pool_indices=torch.tensor([3, 1], dtype=torch.int32),
            extend_prefix_lens=torch.tensor([0, 0], dtype=torch.int32),
        )
        batch.forward_mode.is_target_verify.return_value = False
        batch.spec_info.draft_token_num = 3
        mixed_decode = torch.arange(10.0).view(2, 5)
        mixed_verify = torch.arange(30.0).view(6, 5)
        q_decode = torch.ones(2, 1, 1)
        q_verify = torch.ones(6, 1, 1)

        conv_calls = []

        def fake_npu_conv1d(x, w_t, **kw):
            conv_calls.append((x.shape, w_t.shape, kw))
            return x

        fake_mamba_mod = types.ModuleType("sgl_kernel_npu.operators.mamba")
        fake_mamba_mod.causal_conv1d = fake_npu_conv1d
        fake_ops_mod = types.ModuleType("sgl_kernel_npu.operators")
        fake_ops_mod.mamba = fake_mamba_mod
        fake_pkg_mod = types.ModuleType("sgl_kernel_npu")
        fake_pkg_mod.operators = fake_ops_mod

        with (
            patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": fake_pkg_mod,
                    "sgl_kernel_npu.operators": fake_ops_mod,
                    "sgl_kernel_npu.operators.mamba": fake_mamba_mod,
                },
            ),
            patch.object(gdp, "causal_conv1d_fn", side_effect=AssertionError),
            patch.object(gdp, "causal_conv1d_update", side_effect=AssertionError),
            patch.object(npu, "gdp_prefill_npu", autospec=True, return_value=q_decode),
            patch.object(
                npu, "gdp_decode_npu", autospec=True, return_value=q_decode + 1
            ),
            patch.object(
                npu, "gdp_verify_npu", autospec=True, return_value=q_verify + 2
            ) as mock_verify,
            patch.dict("os.environ", {"SGLANG_ENABLE_PP_SPEC": "1"}),
        ):
            self.assertIs(
                backend._prefill(
                    q_decode,
                    q_decode,
                    q_decode,
                    q_decode,
                    q_decode,
                    q_decode,
                    slots,
                    qsl_decode,
                ),
                q_decode,
            )
            torch.testing.assert_close(
                backend.forward_decode(layer, batch, mixed_decode, None, None),
                (q_decode + 1).unsqueeze(0),
            )
            # Decode uses Ascend causal_conv1d with run_mode=1 and transposed weights [K, C].
            self.assertEqual(conv_calls[-1][1], (4, 5))
            self.assertEqual(conv_calls[-1][2]["run_mode"], 1)
            self.assertEqual(conv_calls[-1][2]["activation_mode"], 1)

            # Prefill slices the trailing kernel_size-1 window and runs with run_mode=0.
            a_prefill = torch.zeros(2, 1)
            b_prefill = torch.zeros(2, 2)
            torch.testing.assert_close(
                backend.forward_extend(
                    layer, batch, mixed_decode, a_prefill, b_prefill
                ),
                q_decode.unsqueeze(0),
            )
            self.assertEqual(conv_calls[-1][2]["run_mode"], 0)
            self.assertEqual(conv_calls[-1][2]["conv_states"].shape, (4, 3, 5))

            # Verify uses run_mode=1, num_accepted_tokens=draft_token_num, and positional scratch rows.
            backend.forward_metadata.query_start_loc = torch.tensor(
                [0, 3, 6], dtype=torch.int32
            )
            torch.testing.assert_close(
                backend._forward_target_verify(layer, batch, mixed_verify, None, None),
                q_verify + 2,
            )
            self.assertEqual(conv_calls[-1][2]["run_mode"], 1)
            self.assertEqual(conv_calls[-1][2]["num_accepted_tokens"].tolist(), [3, 3])
            # Even with SGLANG_ENABLE_PP_SPEC=1 and req_pool_indices=[3, 1],
            # Ascend verify writes positional scratch rows [0, 1] matching commit.
            self.assertEqual(
                mock_verify.call_args.kwargs["scratch_rows"].tolist(), [0, 1]
            )


if __name__ == "__main__":
    unittest.main()
