"""DFLASH reads of AMX-packed weights on CPU.

A packed bf16 weight keeps its shape and dtype but not its row layout, so the
draft's greedy head and its context K/V projection must go through the packed
kernel instead of slicing rows.
"""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.quantization.unquant import UnquantizedLinearMethod
from sglang.srt.models.dflash import DFlashAttention
from sglang.srt.speculative import dflash_worker_v2 as worker_mod
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.cpu_test_utils import precision
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

torch.manual_seed(1234)

# Wide enough that a row's dot product with itself dominates every other row.
HIDDEN = 256
NUM_ORG = 80
NUM_ORG_PADDED = 96
NUM_ADDED = 5
NUM_ADDED_PADDED = 16
ORG_VOCAB_START = 1000
ADDED_VOCAB_START = 5000


def _head_weight(num_rows: int) -> torch.Tensor:
    """Padding rows are scaled copies of real rows: an argmax that reads them
    picks a padding row."""
    weight = torch.randn(num_rows, HIDDEN, dtype=torch.bfloat16)
    weight[NUM_ORG:NUM_ORG_PADDED] = 3 * weight[: NUM_ORG_PADDED - NUM_ORG]
    added_end = NUM_ORG_PADDED + NUM_ADDED
    if num_rows > added_end:
        weight[added_end:] = 3 * weight[: num_rows - added_end]
    return weight


def _shard_indices(num_added: int) -> SimpleNamespace:
    return SimpleNamespace(
        num_org_elements=NUM_ORG,
        num_org_elements_padded=NUM_ORG_PADDED,
        num_added_elements=num_added,
        org_vocab_start_index=ORG_VOCAB_START,
        added_vocab_start_index=ADDED_VOCAB_START,
    )


def _greedy_tokens(lm_head, hidden_states: torch.Tensor) -> torch.Tensor:
    worker = SimpleNamespace(
        _draft_greedy_local_cap=0,
        _draft_greedy_local_max_buf=None,
        _draft_greedy_local_arg_buf=None,
    )
    parallel = SimpleNamespace(tp_group=SimpleNamespace(world_size=1))
    with patch.object(worker_mod, "get_parallel", return_value=parallel):
        return worker_mod.DFlashWorkerV2._greedy_sample_from_vocab_parallel_head(
            worker, hidden_states=hidden_states, lm_head=lm_head
        )


class _PackedQKV:
    """A fused QKV projection as UnquantizedLinearMethod loads it."""

    def __init__(self, weight: torch.Tensor):
        self.quant_method = UnquantizedLinearMethod()
        self.weight = torch.nn.Parameter(weight.clone(), requires_grad=False)
        self.bias = None
        self.quant_method.process_weights_after_loading(self)

    def __call__(self, x: torch.Tensor):
        return self.quant_method.apply(self, x), None


@unittest.skipUnless(cpu_has_amx_support(), "requires the Intel AMX backend")
class TestDFlashPackedGreedyHead(CustomTestCase):
    def _check(self, weight, shard_indices, local_rows, expected_tokens):
        dense = SimpleNamespace(weight=weight)
        packed = SimpleNamespace(
            weight=torch.ops.sgl_kernel.convert_weight_packed(weight),
            use_intel_amx_backend=True,
        )
        if shard_indices is not None:
            dense.shard_indices = packed.shard_indices = shard_indices

        hidden_states = weight[local_rows].clone()
        for name, lm_head in (("dense", dense), ("packed", packed)):
            with self.subTest(head=name):
                tokens = _greedy_tokens(lm_head, hidden_states)
                self.assertEqual(tokens.tolist(), expected_tokens)

    def test_unsharded_head(self):
        weight = torch.randn(NUM_ORG, HIDDEN, dtype=torch.bfloat16)
        local_rows = [0, 17, NUM_ORG - 1]
        self._check(weight, None, local_rows, local_rows)

    def test_shard_without_added_vocab(self):
        local_rows = [0, 3, NUM_ORG - 1]
        self._check(
            _head_weight(NUM_ORG_PADDED),
            _shard_indices(num_added=0),
            local_rows,
            [ORG_VOCAB_START + row for row in local_rows],
        )

    def test_shard_with_added_vocab(self):
        self._check(
            _head_weight(NUM_ORG_PADDED + NUM_ADDED_PADDED),
            _shard_indices(num_added=NUM_ADDED),
            [2, NUM_ORG - 1, NUM_ORG_PADDED, NUM_ORG_PADDED + NUM_ADDED - 1],
            [
                ORG_VOCAB_START + 2,
                ORG_VOCAB_START + NUM_ORG - 1,
                ADDED_VOCAB_START,
                ADDED_VOCAB_START + NUM_ADDED - 1,
            ],
        )


@unittest.skipUnless(cpu_has_amx_support(), "requires the Intel AMX backend")
class TestDFlashPackedContextKV(CustomTestCase):
    def test_kv_proj_only_matches_dense_rows(self):
        q_size, kv_size = 64, 32
        weight = torch.randn(q_size + 2 * kv_size, HIDDEN, dtype=torch.bfloat16)
        hidden_states = torch.randn(7, HIDDEN, dtype=torch.bfloat16)
        qkv_proj = _PackedQKV(weight)
        self.assertTrue(qkv_proj.use_intel_amx_backend)
        attn = SimpleNamespace(
            qkv_proj=qkv_proj, q_size=q_size, kv_size=kv_size, v_scale=None
        )

        k, v = DFlashAttention.kv_proj_only(attn, hidden_states)

        ref = torch.matmul(hidden_states.float(), weight[q_size:].float().T)
        ref_k, ref_v = ref.bfloat16().split([kv_size, kv_size], dim=-1)
        atol = rtol = precision[torch.bfloat16]
        torch.testing.assert_close(k, ref_k, atol=atol, rtol=rtol)
        torch.testing.assert_close(v, ref_v, atol=atol, rtol=rtol)


if __name__ == "__main__":
    unittest.main()
