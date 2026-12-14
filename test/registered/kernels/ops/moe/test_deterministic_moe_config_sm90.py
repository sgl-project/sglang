"""Deterministic mode on SM90 picks the unquantized Triton MoE config by token count.

A token's result must not depend on how many tokens share its batch, so every
config that can be picked (tuned files, or the two SM90 configs when no file
matches) has to agree bit for bit with the config every other device keeps; a
tolerance would hide exactly the drift this guards against.
"""

import unittest
from unittest.mock import patch

import torch

import sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe_triton_config as cfg
from sglang.srt.batch_invariant_ops import set_batch_invariant_mode
from sglang.srt.layers.moe.moe_runner import MoeRunnerConfig
from sglang.srt.layers.moe.moe_runner.triton_utils import override_config
from sglang.srt.layers.moe.moe_runner.triton_utils.fused_moe import fused_moe
from sglang.srt.layers.moe.topk import StandardTopKOutput
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="1-gpu-large")

# (experts, top-k, hidden, intermediate per expert): Qwen3-30B-A3B and
# DeepSeek-V2-Lite at TP1, and Qwen3-30B-A3B's experts as sharded at TP4.
SHAPES = ((128, 8, 2048, 768), (64, 6, 2048, 1408), (128, 8, 2048, 192))
NUM_TOKENS = 1024
# (first row, rows) of small batches cut from the large one, up to the switch point.
ROW_WINDOWS = ((0, 1), (5, 7), (100, 64), (700, cfg._DETERMINISTIC_SM90_SMALL_M))
# Entries of the tuned H100 files for the first shape, keyed by token count: grouped
# tile order, both dot instructions (BLOCK_SIZE_M 16 and 128), TMA on either GEMM.
UP_TABLE = {
    1: {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 64,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 64,
        "num_warps": 4,
        "num_stages": 5,
    },
    64: {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 128,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 3,
    },
    1024: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 4,
        "USE_TMA": True,
    },
}
DOWN_TABLE = {
    1: {
        "BLOCK_SIZE_M": 16,
        "BLOCK_SIZE_N": 128,
        "BLOCK_SIZE_K": 256,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 3,
    },
    1024: {
        "BLOCK_SIZE_M": 128,
        "BLOCK_SIZE_N": 256,
        "BLOCK_SIZE_K": 64,
        "GROUP_SIZE_M": 1,
        "num_warps": 8,
        "num_stages": 4,
        "USE_TMA": True,
    },
}


def _inputs(dtype, experts, topk, hidden, inter):
    g = torch.Generator(device="cuda").manual_seed(experts + inter)
    w1 = torch.randn(experts, 2 * inter, hidden, device="cuda", generator=g)
    w1 = (w1 / hidden**0.5).to(dtype)
    w2 = torch.randn(experts, hidden, inter, device="cuda", generator=g)
    w2 = (w2 / inter**0.5).to(dtype)
    x = torch.randn(NUM_TOKENS, hidden, device="cuda", generator=g).to(dtype)
    scores = torch.rand(NUM_TOKENS, experts, device="cuda", generator=g)
    weights, ids = scores.softmax(-1).topk(topk, dim=-1)
    weights = weights / weights.sum(-1, keepdim=True)
    return x, w1, w2, weights, ids.to(torch.int32)


def _moe(x, w1, w2, topk_weights, topk_ids, config=None):
    """One layer under `config`, or under what deterministic mode selects."""

    def run():
        return fused_moe(
            x,
            w1,
            w2,
            StandardTopKOutput(topk_weights, topk_ids, None),
            moe_runner_config=MoeRunnerConfig(inplace=False),
        )

    if config is None:
        return run()
    with override_config(dict(config)):
        return run()


def _tuned_tables(*args, down_moe, **kwargs):
    return DOWN_TABLE if down_moe else UP_TABLE


@unittest.skipUnless(
    torch.cuda.is_available() and torch.cuda.get_device_capability()[0] == 9,
    "the configs under test are only selected on sm90",
)
class TestDeterministicMoeConfigSm90(CustomTestCase):
    def _assert_selected_configs_match_pinned(self, row_windows):
        with (
            get_context().override_server_args(enable_deterministic_inference=True),
            get_parallel().override(tp_group=None),
            set_batch_invariant_mode(True),
        ):
            for dtype in (torch.bfloat16, torch.float16):
                for experts, topk, hidden, inter in SHAPES:
                    with self.subTest(dtype=dtype, experts=experts, inter=inter):
                        x, w1, w2, weights, ids = _inputs(
                            dtype, experts, topk, hidden, inter
                        )
                        full = _moe(x, w1, w2, weights, ids, cfg._DETERMINISTIC_CONFIG)
                        self.assertFalse(full.isnan().any())
                        self.assertGreater(full.abs().max().item(), 0.1)
                        for start, rows in row_windows:
                            window = slice(start, start + rows)
                            part = _moe(x[window], w1, w2, weights[window], ids[window])
                            self.assertTrue(
                                torch.equal(part, full[window]),
                                f"rows {start}:{start + rows}",
                            )

    def test_fallback_configs_give_the_same_bits(self):
        with patch.object(cfg, "get_moe_configs", return_value=None):
            self._assert_selected_configs_match_pinned(((0, NUM_TOKENS),) + ROW_WINDOWS)

    def test_tuned_tables_give_the_same_bits(self):
        with patch.object(cfg, "get_moe_configs", side_effect=_tuned_tables) as read:
            self._assert_selected_configs_match_pinned(
                ((0, NUM_TOKENS), (0, 1), (5, 7), (100, 64))
            )
        self.assertTrue(read.called)


if __name__ == "__main__":
    unittest.main()
