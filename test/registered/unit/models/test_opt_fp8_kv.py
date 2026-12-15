import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

from sglang.srt.models import opt as opt_module
from sglang.srt.models.opt import OPTForCausalLM
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, suite="base-a-test-cpu")


class TestOptFP8KV(CustomTestCase):
    def test_inplace_fp8_kv_scaling_with_grad_enabled_at_startup(self):
        # OPT's native LayerNorm has trainable parameters even in eval mode.
        norm = nn.LayerNorm(64, dtype=torch.float32).eval()
        proj = nn.Linear(64, 192, dtype=torch.float32)
        proj.requires_grad_(False)
        hidden = torch.randn(4, 64, dtype=torch.float32)
        scale = torch.tensor(1.5)

        def model(**kwargs):
            # Match the QKV split in OPTAttention and in-place KV scaling.
            _, k, _ = proj(norm(hidden)).chunk(3, dim=-1)
            return k.view(-1, 4, 16).div_(scale).to(torch.float8_e4m3fn)

        config = opt_module.OPTConfig(tie_word_embeddings=True)
        with (
            patch.object(opt_module, "OPTModel") as build_model,
            patch.object(opt_module, "LogitsProcessor"),
            patch.object(opt_module, "get_parallel") as parallel,
        ):
            build_model.return_value.side_effect = model
            parallel.return_value.pp_group = SimpleNamespace(is_last_rank=False)
            opt = OPTForCausalLM(config)
        with torch.no_grad():
            expected = model()

        with torch.enable_grad():
            result = opt(None, None, None)
            self.assertTrue(torch.is_grad_enabled())
        self.assertFalse(result.requires_grad)
        self.assertTrue(
            torch.equal(result.view(torch.uint8), expected.view(torch.uint8))
        )


if __name__ == "__main__":
    unittest.main()
