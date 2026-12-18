"""Unit tests for re-preparing LoRA batch metadata across DeepSeek-V4 SWA bounded replay tail."""

import unittest
from types import SimpleNamespace

import torch

from sglang.srt.layers.attention.deepseek_v4_backend import (
    _enter_late_layer_tail_lora,
    _exit_late_layer_tail_lora,
)


class _RecordingLoRAManager:
    def __init__(self):
        self.calls = []

    def prepare_lora_batch(self, forward_batch):
        self.calls.append(
            {
                "extend_seq_lens_cpu": list(forward_batch.extend_seq_lens_cpu),
                "extend_num_tokens": forward_batch.extend_num_tokens,
                "extend_logprob_start_lens_cpu": (
                    list(forward_batch.extend_logprob_start_lens_cpu)
                    if forward_batch.extend_logprob_start_lens_cpu is not None
                    else None
                ),
                "extend_seq_lens_list": forward_batch.extend_seq_lens.tolist(),
            }
        )


class TestDeepseekV4SwaTailLoRA(unittest.TestCase):
    def test_enter_and_exit_reprepares_and_restores_lora_batch(self):
        lora_mgr = _RecordingLoRAManager()
        model_runner = SimpleNamespace(lora_manager=lora_mgr)
        orig_seq_lens = torch.tensor([14080, 4096], dtype=torch.int32)
        tail_seq_lens = torch.tensor([128, 128], dtype=torch.int32)
        forward_batch = SimpleNamespace(
            lora_ids=["adapter_a", None],
            extend_seq_lens=orig_seq_lens,
            extend_seq_lens_cpu=[14080, 4096],
            extend_num_tokens=18176,
            extend_logprob_start_lens_cpu=[14079, 4095],
        )
        tail = SimpleNamespace(
            extend_seq_lens=tail_seq_lens,
            extend_seq_lens_cpu=[128, 128],
        )

        saved = _enter_late_layer_tail_lora(model_runner, forward_batch, tail)
        self.assertIsNotNone(saved)
        self.assertEqual(len(lora_mgr.calls), 1)
        self.assertEqual(lora_mgr.calls[0]["extend_seq_lens_cpu"], [128, 128])
        self.assertEqual(lora_mgr.calls[0]["extend_seq_lens_list"], [128, 128])
        self.assertEqual(lora_mgr.calls[0]["extend_num_tokens"], 256)
        # Clamped to tail length so lm_head pruned_len never goes negative under return_logprob
        self.assertEqual(lora_mgr.calls[0]["extend_logprob_start_lens_cpu"], [128, 128])

        _exit_late_layer_tail_lora(model_runner, forward_batch, saved)
        self.assertEqual(len(lora_mgr.calls), 2)
        self.assertEqual(lora_mgr.calls[1]["extend_seq_lens_cpu"], [14080, 4096])
        self.assertEqual(lora_mgr.calls[1]["extend_num_tokens"], 18176)
        self.assertEqual(lora_mgr.calls[1]["extend_logprob_start_lens_cpu"], [14079, 4095])
        self.assertIs(forward_batch.extend_seq_lens, orig_seq_lens)

    def test_noop_when_lora_disabled(self):
        model_runner = SimpleNamespace(lora_manager=None)
        forward_batch = SimpleNamespace(
            lora_ids=None,
            extend_seq_lens=torch.tensor([14080], dtype=torch.int32),
            extend_seq_lens_cpu=[14080],
            extend_num_tokens=14080,
            extend_logprob_start_lens_cpu=None,
        )
        tail = SimpleNamespace(
            extend_seq_lens=torch.tensor([128], dtype=torch.int32),
            extend_seq_lens_cpu=[128],
        )
        saved = _enter_late_layer_tail_lora(model_runner, forward_batch, tail)
        self.assertIsNone(saved)
        _exit_late_layer_tail_lora(model_runner, forward_batch, saved)
        self.assertEqual(forward_batch.extend_num_tokens, 14080)


if __name__ == "__main__":
    unittest.main()
