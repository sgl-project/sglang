"""FP8 cached weights must produce the same result under decode TP slicing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp.cp_decode_attn_tp import CpDecodeAttnTpContext
from sglang.srt.layers.linear import ColumnParallelLinear, RowParallelLinear
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
CTX = "sglang.srt.layers.cp.cp_decode_attn_tp"


class TestCPFP8Views(CustomTestCase):
    def test_decode_shards_and_restored_prefill_match_full_linear(self):
        weight = torch.arange(64.0).reshape(8, 8)
        x = torch.arange(8.0).reshape(1, 8)
        expected = x @ weight.T
        for cls, dim in ((ColumnParallelLinear, 0), (RowParallelLinear, 1)):
            outputs = []
            for rank in range(2):
                layer = cls(8, 8, bias=False, parallel_group="replicated")
                with torch.no_grad():
                    layer.weight.copy_(weight)
                layer._block_fp8_bf16_weight = weight.clone()
                parallel = SimpleNamespace(
                    cp_decode_attn_mode="tp", attn_cp_rank=rank, attn_cp_size=2
                )
                with (
                    patch(f"{CTX}.get_parallel", return_value=parallel),
                    patch(f"{CTX}.is_cp_active", return_value=False),
                    patch(f"{CTX}.dsa_use_prefill_cp", return_value=False),
                ):
                    ctx = CpDecodeAttnTpContext()
                    with ctx.maybe_use_decode_attn_tp(None, [layer]):
                        local_x = x.chunk(2, dim=1)[rank] if dim else x
                        outputs.append(local_x @ layer._block_fp8_bf16_weight.T)
                torch.testing.assert_close(x @ layer._block_fp8_bf16_weight.T, expected)
            actual = sum(outputs) if dim else torch.cat(outputs, dim=1)
            torch.testing.assert_close(actual, expected)


if __name__ == "__main__":
    unittest.main()
