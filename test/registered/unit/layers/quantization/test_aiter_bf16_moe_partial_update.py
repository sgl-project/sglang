"""A weight-update session must leave the BF16 experts it does not write unchanged."""

import unittest
from unittest.mock import patch

import torch

from sglang.srt.layers.moe.moe_runner.base import MoeRunnerConfig
from sglang.srt.layers.quantization import unquant
from sglang.srt.model_loader.loader import DefaultModelLoader
from sglang.test.ci.ci_register import register_amd_ci, register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_amd_ci(est_time=15, suite="base-b-test-1-gpu-small-amd")

try:
    from aiter.ops.shuffle import shuffle_weight
except ImportError:

    def shuffle_weight(x, layout):
        """AITER's (16, 16) order for two-byte elements."""
        n, k = x.shape[-2:]
        tiles = x.view(-1, n // 16, 16, k // 8, 8).transpose(2, 3)
        return tiles.reshape(x.shape)


EXPERTS, HIDDEN, INTERMEDIATE = 4, 64, 128


class _Experts(torch.nn.Module):
    _skip_aiter_moe_shuffle = False

    def __init__(self, seed: int):
        super().__init__()
        self.quant_method = unquant.UnquantizedFusedMoEMethod()
        self.moe_runner_config = MoeRunnerConfig()
        self.num_local_experts = EXPERTS
        self.hidden_size = HIDDEN
        self.intermediate_size_per_partition = INTERMEDIATE
        rng = torch.Generator().manual_seed(seed)
        for name, shape in (
            ("w13_weight", (EXPERTS, 2 * INTERMEDIATE, HIDDEN)),
            ("w2_weight", (EXPERTS, HIDDEN, INTERMEDIATE)),
        ):
            weight = torch.randn(shape, generator=rng).to(torch.bfloat16)
            self.register_parameter(name, torch.nn.Parameter(weight, False))


class TestAiterBf16MoePartialUpdate(CustomTestCase):
    def setUp(self):
        for name, value in (
            ("aiter_unquantized_moe_preshuffle_enabled", lambda *args: True),
            ("shuffle_weight", shuffle_weight),
        ):
            self.enterContext(patch.object(unquant, name, value, create=True))

    def _session(self, model, updates):
        cpu = torch.device("cpu")
        DefaultModelLoader.restore_weights_before_loading(model, cpu)
        for name, expert, value in updates:
            getattr(model[0], name).data[expert].copy_(value)
        DefaultModelLoader.postprocess_weights(model, cpu)

    def _served(self, experts):
        """What a cold load of these checkpoint-order experts serves."""
        model = torch.nn.Sequential(experts)
        DefaultModelLoader.postprocess_weights(model, torch.device("cpu"))
        return model

    def _check(self, model, reference):
        for name, want in reference[0].named_parameters():
            got = getattr(model[0], name)
            self.assertTrue(got.is_shuffled, name)
            wrong = (got != want).flatten(1).any(1).nonzero().flatten().tolist()
            self.assertEqual(wrong, [], f"{name}: experts served with wrong values")

    def test_session_without_expert_writes(self):
        model = self._served(_Experts(seed=0))
        for _ in range(3):
            self._session(model, [])
            self._check(model, self._served(_Experts(seed=0)))

    def test_session_writing_one_expert(self):
        new, merged = _Experts(seed=1), _Experts(seed=0)
        merged.w13_weight.data[2] = new.w13_weight.data[2]
        model = self._served(_Experts(seed=0))
        self._session(model, [("w13_weight", 2, new.w13_weight.data[2])])
        self._check(model, self._served(merged))

    def test_session_writing_every_expert(self):
        new = _Experts(seed=1)
        writes = [
            (name, expert, param.data[expert].clone())
            for name, param in new.named_parameters()
            for expert in range(EXPERTS)
        ]
        model = self._served(_Experts(seed=0))
        self._session(model, writes)
        self._check(model, self._served(new))


if __name__ == "__main__":
    unittest.main()
