"""Compare Ascend KDA prefill on one NPU without starting a model server."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
import torch_npu  # noqa: F401  # Registers the NPU device.

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.attention.ascend_kda_backend import (
    AscendKDAAttnBackend,
    _AscendKDAExtendKernel,
    _flash_state_positions,
)
from sglang.srt.layers.attention.linear.kda_backend import (
    KDAAttnBackend,
    KDAKernelDispatcher,
)
from sglang.test.test_utils import CustomTestCase


class TestAscendFlashKDA(CustomTestCase):
    def test_flash_state_positions(self):
        slots = torch.tensor([-1, 0, 3, -1], dtype=torch.int32, device="npu")
        cache = {}

        def positions(slots, cache):
            return _flash_state_positions(slots >= 0, slots, cache, window=2)

        first = positions(slots, cache)
        self.assertEqual(first.tolist(), [1, 2])
        self.assertIs(first, positions(slots, cache))
        self.assertIs(first, positions(slots, cache))
        self.assertEqual(len(cache["kda_events"]), 2)
        self.assertIsNot(first, positions(slots, {}))
        self.assertIsNot(first, positions(slots.clone(), cache))
        slots.fill_(-1)
        self.assertEqual(positions(slots, cache).numel(), 0)

    def assert_precision(self, label, actual, expected):
        self.assertEqual(actual.shape, expected.shape)
        self.assertEqual(actual.dtype, expected.dtype)
        actual = actual.cpu().float()
        expected = expected.cpu().float()
        self.assertTrue(actual.isfinite().all().item(), label)
        error = actual - expected
        relative_l2 = error.norm() / expected.norm().clamp_min(1e-12)
        print(
            f"  {label}: relative L2={relative_l2:.6f}, "
            f"max abs={error.abs().max():.6f}",
            flush=True,
        )
        self.assertLessEqual(relative_l2.item(), 0.01, label)
        torch.testing.assert_close(actual, expected, rtol=0.02, atol=0.005, msg=label)

    @torch.inference_mode()
    def test_prefill_matches_chunk_kda(self):
        device = "npu:0"
        heads, head_dim = 16, 128
        original = _AscendKDAExtendKernel()
        candidate = _AscendKDAExtendKernel(use_flash_kda=True)
        candidate.flash_kda = Mock(wraps=candidate.flash_kda)
        rng = torch.Generator().manual_seed(20261202)
        cases = (
            ([1], False, False, None),
            ([63, 64, 65], True, True, -5.0),
            ([65, 127, 129], True, True, None),
            ([512, 513, 7], True, True, -5.0),
            ([2048, 1025], True, True, -5.0),
            ([16384], True, False, -5.0),
        )

        def randn(shape, dtype=torch.float32):
            return torch.randn(shape, generator=rng).to(device=device, dtype=dtype)

        for lengths, has_prefix, track, lower_bound in cases:
            with self.subTest(lengths=lengths, track=track, lower_bound=lower_bound):
                print(
                    f"lengths={lengths}, prefix={has_prefix}, track={track}, "
                    f"lower_bound={lower_bound}",
                    flush=True,
                )
                total = sum(lengths)
                shape = (1, total, heads, head_dim)
                # Q/K/V are non-contiguous views of the post-convolution projection.
                packed = randn((total, 3, heads, head_dim), torch.bfloat16)
                q, k, v = (tensor.unsqueeze(0) for tensor in packed.unbind(dim=1))
                raw_gate = randn((1, total, heads * head_dim), torch.bfloat16)
                a_log = randn((1, 1, heads, 1)) * 0.25
                dt_bias = randn((heads * head_dim,)) - 2
                beta = randn(shape[:-1], torch.bfloat16)
                offsets = torch.tensor(
                    [0, *torch.tensor(lengths).cumsum(0).tolist()],
                    device=device,
                    dtype=torch.int32,
                )
                slots = torch.tensor(
                    [4, 2, 1][: len(lengths)], device=device, dtype=torch.int32
                )
                # Mix fresh and prefix requests, and use the transposed pool layout.
                base = (randn((6, heads, head_dim, head_dim)) * 0.1).transpose(-1, -2)
                base[slots[:1].long()] = 0
                if not has_prefix:
                    base[slots.long()] = 0
                pool_ref, pool_test = base.clone(), base.clone()
                kwargs = dict(
                    cache_indices=slots,
                    query_start_loc=offsets,
                    return_intermediate_states=track,
                    A_log=a_log,
                    dt_bias=dt_bias,
                    lower_bound=lower_bound,
                )
                expected = original.extend(
                    q, k, v, raw_gate, beta, ssm_states=pool_ref, **kwargs
                )
                candidate.flash_kda.reset_mock()
                actual = candidate.extend(
                    q, k, v, raw_gate, beta, ssm_states=pool_test, **kwargs
                )
                candidate.flash_kda.assert_called_once()
                call = candidate.flash_kda.call_args
                self.assertIs(call.kwargs["use_qk_l2norm_in_kernel"], True)
                self.assertIs(call.kwargs["use_gate_in_kernel"], True)
                self.assertIs(call.kwargs["use_beta_sigmoid_in_kernel"], True)
                torch.testing.assert_close(call.args[0], q.squeeze(0), rtol=0, atol=0)
                torch.testing.assert_close(call.args[1], k.squeeze(0), rtol=0, atol=0)
                torch.testing.assert_close(
                    call.args[3], raw_gate.view_as(v).squeeze(0), rtol=0, atol=0
                )
                torch.testing.assert_close(
                    call.args[4], beta.squeeze(0), rtol=0, atol=0
                )
                torch.npu.synchronize()
                if track:
                    self.assert_precision("chunk states", actual[1], expected[1])
                    actual, expected = actual[0], expected[0]
                self.assert_precision("output", actual, expected)
                self.assert_precision(
                    "final state", pool_test[slots.long()], pool_ref[slots.long()]
                )
                inactive = sorted(set(range(base.shape[0])) - set(slots.cpu().tolist()))
                torch.testing.assert_close(
                    pool_test[inactive], base[inactive], rtol=0, atol=0
                )

    @torch.inference_mode()
    def test_forward_extend_and_prefix_checkpoints(self):
        heads, dim, tokens = 16, 128, 194
        channels = heads * dim
        rng = torch.Generator().manual_seed(1729)

        def randn(shape):
            return torch.randn(shape, generator=rng).to(
                device="npu", dtype=torch.bfloat16
            )

        slots = torch.tensor([3, 1], dtype=torch.int32, device="npu")
        metadata = SimpleNamespace(
            # A 64-token first row leaves one unused native FlashKDA slot.
            query_start_loc=torch.tensor([0, 64, 194], dtype=torch.int32, device="npu"),
            mamba_cache_indices=slots,
            has_mamba_track_mask=True,
            track_conv_indices=torch.tensor(
                [[61, 62, 63], [190, 191, 192]], device="npu"
            ),
            conv_states_mask_indices=torch.tensor([2, 4], device="npu"),
            track_ssm_h_src=torch.tensor([0, 2], device="npu"),
            track_ssm_h_dst=torch.tensor([2, 4], device="npu"),
            track_ssm_recompute_dst=None,
            track_ssm_final_src=torch.empty(0, dtype=torch.long, device="npu"),
        )
        layer = SimpleNamespace(
            layer_id=0,
            conv_weights=randn((3 * channels, 4)).float() * 0.2,
            bias=None,
            q_dim=channels,
            k_dim=channels,
            v_dim=channels,
            head_q_dim=dim,
            head_k_dim=dim,
            head_v_dim=dim,
            A_log=randn((1, 1, heads, 1)).float() * 0.25,
            dt_bias=randn((channels,)).float() - 2,
            lower_bound=-5.0,
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_target_verify=lambda: False,
                is_draft_extend_v2=lambda: False,
                is_extend_without_speculative=lambda: True,
            ),
            extend_prefix_lens=torch.tensor([0, 512], device="npu"),
            extend_seq_lens_cpu=[64, 130],
            tbo_parent_token_range=None,
        )
        projection = randn((tokens, channels * 3))
        gate, beta = randn((1, tokens, channels)), randn((1, tokens, heads))
        base_conv = randn((5, 3, 3 * channels))
        base_ssm = (randn((5, heads, dim, dim)).float() * 0.1).transpose(-1, -2)
        base_ssm[3].zero_()

        def init_dispatcher(backend, model_runner):
            dispatcher = object.__new__(KDAKernelDispatcher)
            dispatcher.prefill_backend = SimpleNamespace(is_flashinfer=lambda: False)
            backend.kernel_dispatcher = dispatcher

        for enable in (False, True):
            cache = SimpleNamespace(conv=[base_conv.clone()], temporal=base_ssm.clone())
            model_runner = SimpleNamespace(
                req_to_token_pool=SimpleNamespace(
                    mamba_pool=SimpleNamespace(
                        mamba_cache=SimpleNamespace(conv=[cache.conv[0].unsqueeze(0)])
                    )
                )
            )
            with (
                patch.object(KDAAttnBackend, "__init__", init_dispatcher),
                envs.SGLANG_NPU_FLASH_KDA.override(enable),
                envs.SGLANG_NPU_FLASH_KDA_MAX_INFLIGHT.override(2),
            ):
                backend = AscendKDAAttnBackend(model_runner)
            backend.forward_metadata = metadata
            backend.state_layer_cache = lambda layer_id: cache
            kernel = backend.kernel_dispatcher.extend_kernel
            if enable:
                kernel.flash_kda = Mock(wraps=kernel.flash_kda)
                kernel.flash_kda_metadata = Mock(wraps=kernel.flash_kda_metadata)
            out = backend.forward_extend(layer, batch, projection, gate, beta)
            torch.npu.synchronize()
            if not enable:
                out_ref, cache_ref = out, cache
            else:
                kernel.flash_kda.assert_called_once()
                self.assert_precision("forward_extend output", out, out_ref)
                self.assert_precision(
                    "working SSM", cache.temporal[[3, 1]], cache_ref.temporal[[3, 1]]
                )
                self.assert_precision(
                    "tracked SSM", cache.temporal[[2, 4]], cache_ref.temporal[[2, 4]]
                )
                torch.testing.assert_close(
                    cache.conv[0], cache_ref.conv[0], rtol=0, atol=0
                )
                torch.testing.assert_close(
                    cache.temporal[0], base_ssm[0], rtol=0, atol=0
                )

                kernel.flash_kda_metadata.assert_called_once()
                first_call = kernel.flash_kda.call_args
                cache.temporal.copy_(base_ssm)
                cache.conv[0].copy_(base_conv)
                repeated = backend.forward_extend(layer, batch, projection, gate, beta)
                self.assert_precision("same forward output", repeated, out_ref)
                self.assertEqual(kernel.flash_kda.call_count, 2)
                kernel.flash_kda_metadata.assert_called_once()
                repeated_call = kernel.flash_kda.call_args
                self.assertIs(repeated_call.args[5], first_call.args[5])
                self.assertIs(
                    repeated_call.kwargs["cu_seqlens"], first_call.kwargs["cu_seqlens"]
                )
                self.assert_precision(
                    "same forward state",
                    cache.temporal[[3, 1]],
                    cache_ref.temporal[[3, 1]],
                )

                # Even the same length tensor starts a new plan in a new forward.
                next_metadata = vars(metadata).copy()
                next_metadata.pop("ascend_flash_kda_plans")
                backend.forward_metadata = SimpleNamespace(**next_metadata)
                cache.temporal.copy_(base_ssm)
                cache.conv[0].copy_(base_conv)
                following = backend.forward_extend(layer, batch, projection, gate, beta)
                self.assert_precision("next forward output", following, out_ref)
                self.assertEqual(kernel.flash_kda_metadata.call_count, 2)
                self.assertIsNot(kernel.flash_kda.call_args.args[5], first_call.args[5])
                self.assertEqual(metadata.track_ssm_h_src.tolist(), [0, 2])
                plan = next(iter(metadata.ascend_flash_kda_plans.values()))
                self.assertEqual(plan.track_indices.tolist(), [0, 3])

                # Final-state-only tracking needs no intermediate state output.
                backend.forward_metadata.track_ssm_h_src = slots.new_empty(0)
                backend.forward_extend(layer, batch, projection, gate, beta)
                self.assertFalse(
                    kernel.flash_kda.call_args.kwargs["return_intermediate_states"]
                )


if __name__ == "__main__":
    unittest.main()
