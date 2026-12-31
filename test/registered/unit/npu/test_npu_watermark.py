"""Ascend NPU watermark configuration and PyTorch fallback tests.

These tests exercise the shared PyTorch path on CPU without an accelerator.
"""

import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups import serving_hook, validation_hook
from sglang.srt.sampling.sampling_batch_info import SamplingFacts
from sglang.srt.sampling.watermarking.config import parse_watermark_key
from sglang.srt.sampling.watermarking.gumbel.state import WatermarkState
from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
from sglang.srt.sampling.watermarking.synthid.state import SynthIDStatePool
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=5, suite="extra-a-test-npu")

_DEVICE = "cpu"
_KEY = parse_watermark_key("0123456789abcdef")


def _sampling_info(device, top_ks):
    return SimpleNamespace(
        temperatures=torch.ones((len(top_ks), 1), device=device),
        top_ks=torch.tensor(top_ks, dtype=torch.int32, device=device),
        top_ps=torch.ones(len(top_ks), device=device),
        min_ps=torch.zeros(len(top_ks), device=device),
        facts=SamplingFacts(max_top_k=max(top_ks)),
    )


def _watermark_rows(device, num_rows, context_window):
    return (
        torch.full((num_rows,), _KEY, dtype=torch.int64, device=device),
        torch.full((num_rows,), context_window, dtype=torch.int32, device=device),
    )


class TestWatermarkServerArgs(CustomTestCase):
    def _resolve_watermark_args(self, algorithm, config):
        from sglang.srt.sampling.watermarking.synthid import adapter

        args = ServerArgs(
            model_path="dummy",
            device="npu",
            enable_watermark=True,
            watermark_algorithm=algorithm,
            watermark_config=json.dumps(config),
        )
        serving_hook.handle_watermark_config(args)
        with (
            patch.object(adapter, "is_cuda", return_value=False),
            patch.object(adapter, "is_npu", return_value=True),
        ):
            validation_hook.check_watermark_server_args(args)
        from sglang.srt.arg_groups.model_override_base import resolving_view

        return resolving_view(args)

    def test_npu_resolves_key_config_for_both_algorithms(self):
        gumbel = self._resolve_watermark_args(
            "gumbel",
            {
                "key": "0123456789abcdef",
                "key_b": "fedcba9876543210",
                "context_window": 3,
                "mixing_probability": 0.4,
                "max_probability": 0.9,
                "default_enabled": True,
            },
        )
        self.assertEqual(gumbel.watermark_key, "0123456789abcdef")
        self.assertEqual(gumbel.watermark_key_b, "fedcba9876543210")
        self.assertEqual(gumbel.watermark_context_window, 3)
        self.assertAlmostEqual(gumbel.watermark_mixing_probability, 0.4)
        self.assertAlmostEqual(gumbel.watermark_max_probability, 0.9)
        self.assertTrue(gumbel.watermark_default_enabled)

        synthid = self._resolve_watermark_args(
            "synthid",
            {
                "keys": [11, 22, 33],
                "ngram_len": 3,
                "num_candidates": 64,
                "context_history_size": 128,
                "skip_first_ngram_calls": True,
                "default_enabled": True,
            },
        )
        self.assertEqual(synthid.watermark_keys, [11, 22, 33])
        self.assertEqual(synthid.watermark_ngram_len, 3)
        self.assertEqual(synthid.watermark_num_candidates, 64)
        self.assertEqual(synthid.watermark_context_history_size, 128)
        self.assertTrue(synthid.watermark_skip_first_ngram_calls)
        self.assertTrue(synthid.watermark_default_enabled)

    def test_watermark_config_and_device_validation(self):
        with self.assertRaisesRegex(
            ValueError, "--watermark-config requires --enable-watermark"
        ):
            validation_hook.check_watermark_server_args(
                ServerArgs(
                    model_path="dummy",
                    device="npu",
                    watermark_config=json.dumps({"key": "abcd"}),
                )
            )
        with self.assertRaisesRegex(ValueError, "requires --device cuda or npu"):
            validation_hook.check_watermark_server_args(
                ServerArgs(
                    model_path="dummy",
                    device="cpu",
                    enable_watermark=True,
                    watermark_algorithm="gumbel",
                    watermark_config=json.dumps({"key": "abcd"}),
                )
            )

    def test_synthid_rejects_non_cuda_npu_platform(self):
        from sglang.srt.sampling.watermarking.synthid import adapter

        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            enable_watermark=True,
            watermark_algorithm="synthid",
            watermark_config=json.dumps({"keys": [11, 22]}),
        )
        serving_hook.handle_watermark_config(args)
        with (
            patch.object(adapter, "is_cuda", return_value=False),
            patch.object(adapter, "is_npu", return_value=False),
            self.assertRaisesRegex(ValueError, "requires NVIDIA CUDA or Ascend NPU"),
        ):
            validation_hook.check_watermark_server_args(args)


# Mimic transfer_to_npu reporting is_cuda=True on non-CUDA tensors.
@patch.object(torch.Tensor, "is_cuda", True)
class TestWatermarkTorchFallback(CustomTestCase):
    def test_synthid_commit_uses_torch_fallback(self):
        state = SynthIDStatePool(
            SynthIDConfig(keys=(11, 22), ngram_len=3), num_slots=1, device=_DEVICE
        )
        self.assertFalse(state.use_triton)
        slots = torch.tensor([0], device=_DEVICE)
        state.commit(slots, torch.tensor([12], device=_DEVICE))
        self.assertEqual(state.context.tolist(), [[0, 12]])
        self.assertEqual(state.num_calls.tolist(), [1])

    def test_force_and_append_use_torch_fallback(self):
        state = WatermarkState(
            max_num_reqs=3,
            context_window=2,
            max_contexts_per_req=8,
            vocab_size=64,
            device=_DEVICE,
        )
        self.assertEqual(state.partial_scores_buffer.numel(), 0)

        req_pool_indices = torch.arange(3, device=_DEVICE)
        state.init_from_prompt(req_pool_indices, [[10, 11], [20, 21], [30, 31]])
        keys, context_windows = _watermark_rows(_DEVICE, 3, 2)
        logits = torch.zeros((3, 64), device=_DEVICE)
        # Enabled sampling, disabled sampling, and enabled greedy decoding.
        state.force(
            logits,
            req_pool_indices,
            _sampling_info(_DEVICE, [64, 64, 1]),
            keys,
            context_windows,
            torch.tensor([True, False, True], dtype=torch.bool, device=_DEVICE),
        )
        self.assertEqual(int(torch.isfinite(logits[0]).sum()), 1)
        self.assertTrue(torch.equal(logits[1:], torch.zeros_like(logits[1:])))
        self.assertEqual(state.num_watermarked_contexts.tolist(), [1, 0, 0])
        self.assertEqual(state.partial_scores_buffer.numel(), 0)

        state.append(
            req_pool_indices[:1], torch.tensor([12], dtype=torch.int32, device=_DEVICE)
        )
        contexts, lengths = state.contexts_tail(
            req_pool_indices[:1], context_windows[:1]
        )
        self.assertEqual(lengths.tolist(), [2])
        self.assertEqual(contexts[0].tolist(), [11, 12])

    def test_speculative_paths_use_torch_fallback(self):
        draft_token_num = 4
        vocab_size = 257
        req_pool_indices = torch.tensor([1], dtype=torch.int32, device=_DEVICE)
        state = WatermarkState(
            max_num_reqs=4,
            context_window=4,
            max_contexts_per_req=16,
            vocab_size=vocab_size,
            device=_DEVICE,
        )
        state.init_from_prompt(req_pool_indices, [[10, 11, 12, 13]])

        draft_tokens = torch.tensor([30, 31, 31, 33], dtype=torch.int32, device=_DEVICE)
        positions = torch.tensor([6, 7, 7, 8], dtype=torch.int64, device=_DEVICE)
        tree_rows = (
            (True, False, False, False),
            (True, True, False, False),
            (True, False, True, False),
            (True, True, False, True),
        )
        custom_mask = torch.tensor(
            [value for row in tree_rows for value in (True,) * 6 + row],
            dtype=torch.bool,
            device=_DEVICE,
        )
        keys, context_windows = _watermark_rows(_DEVICE, 1, 4)
        logits = torch.zeros((draft_token_num, vocab_size), device=_DEVICE)

        contexts, context_lengths = state.speculative_contexts(
            req_pool_indices=req_pool_indices,
            draft_tokens=draft_tokens,
            custom_mask=custom_mask,
            positions=positions,
            draft_token_num=draft_token_num,
            full_mask=True,
            context_windows=context_windows,
        )
        hashes, selected = state.force_speculative(
            logits=logits,
            req_pool_indices=req_pool_indices,
            contexts=contexts,
            context_lengths=context_lengths,
            sampling_info=_sampling_info(_DEVICE, [64]),
            draft_token_num=draft_token_num,
            keys=keys,
            watermark_enabled=torch.tensor([True], dtype=torch.bool, device=_DEVICE),
        )
        # Rows 1 and 2 share a context, so repeated-context admission leaves row 2 alone.
        self.assertEqual(selected.tolist(), [True, True, False, True])
        self.assertEqual(hashes[1].item(), hashes[2].item())
        self.assertEqual(
            torch.isfinite(logits).sum(dim=1).tolist(), [1, 1, vocab_size, 1]
        )

        # Accepted path 0 -> 1 -> 3 commits three contexts and the sampled tokens.
        accept_lens = torch.tensor([3], dtype=torch.int32, device=_DEVICE)
        state.record_speculative(
            req_pool_indices,
            hashes,
            selected,
            torch.tensor([[0, 1, 3, -1]], dtype=torch.int64, device=_DEVICE),
            accept_lens,
        )
        state.append_speculative(
            req_pool_indices,
            torch.tensor([[14, 15, 16, 0]], dtype=torch.int32, device=_DEVICE),
            accept_lens,
        )
        self.assertEqual(state.num_watermarked_contexts.tolist(), [0, 3, 0, 0])
        self.assertEqual(
            state.watermarked_context_hashes[1, :3].tolist(),
            hashes[selected].to(torch.int32).tolist(),
        )
        contexts, lengths = state.contexts_tail(req_pool_indices)
        self.assertEqual(contexts.tolist(), [[13, 14, 15, 16]])
        self.assertEqual(lengths.tolist(), [4])


if __name__ == "__main__":
    unittest.main()
