"""UNO's draft LoRA on AMX-packed layers.

The packed kernel computes the base output and the adapter is added to it, for the
draft rows only: every request's seed row runs on the base weights.
"""

import unittest

import sgl_kernel  # noqa: F401
import torch

from sglang.srt.layers.linear import (
    MergedColumnParallelLinear,
    QKVParallelLinear,
    RowParallelLinear,
)
from sglang.srt.lora.backend.uno_cublas_backend import UnoCublasLoRABackend
from sglang.srt.lora.layers import (
    MergedColumnParallelLinearWithLoRA,
    QKVParallelLinearWithLoRA,
    RowParallelLinearWithLoRA,
)
from sglang.srt.utils import cpu_has_amx_support
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="extra-test-cpu-intel")

HIDDEN = 64
RANK = 4
SCALING = 2.0
FORWARD_WIDTH = 8


def _integers(*shape):
    """Sums of products of values this small are exact in bf16."""
    return torch.randint(-1, 2, shape).to(torch.bfloat16)


@unittest.skipUnless(cpu_has_amx_support(), "requires the Intel AMX backend")
class TestUnoPackedLoRA(CustomTestCase):
    def _check(self, base_layer, wrapper, output_sizes):
        weight = _integers(sum(output_sizes), HIDDEN)
        base_layer.weight.data.copy_(weight)
        base_layer.quant_method.process_weights_after_loading(base_layer)
        self.assertTrue(base_layer.use_intel_amx_backend)

        backend = UnoCublasLoRABackend(2, torch.device("cpu"))
        layer = wrapper(base_layer, backend)
        lora_a = _integers(2, len(output_sizes) * RANK, HIDDEN)
        lora_b = _integers(2, sum(output_sizes), RANK)
        layer.set_lora_info(lora_a, lora_b)

        # One request skips its seed row; several zero theirs between the two GEMMs.
        for batch_size in (1, 3):
            with self.subTest(layer=wrapper.__name__, batch_size=batch_size):
                backend.prepare_lora_token_segments(
                    segment_lens=[1, FORWARD_WIDTH - 1] * batch_size,
                    weight_indices=[0, 1] * batch_size,
                    lora_ranks=[0, RANK],
                    scalings=[0.0, SCALING],
                )
                backend.batch_info.has_active_lora = True
                x = _integers(batch_size * FORWARD_WIDTH, HIDDEN)

                output, _ = layer(x)

                slices = zip(lora_a[1].split(RANK), lora_b[1].split(output_sizes))
                delta = torch.cat([x @ a.T @ b.T for a, b in slices], dim=-1)
                delta.view(batch_size, FORWARD_WIDTH, -1)[:, 0] = 0
                want = x @ weight.T + SCALING * delta
                torch.testing.assert_close(output, want, atol=0, rtol=0)

    def test_only_draft_rows_take_the_adapter(self):
        torch.manual_seed(0)
        kwargs = dict(
            bias=False, params_dtype=torch.bfloat16, parallel_group="replicated"
        )
        self._check(
            QKVParallelLinear(HIDDEN, 16, 4, 2, **kwargs),
            QKVParallelLinearWithLoRA,
            [64, 32, 32],
        )
        self._check(
            MergedColumnParallelLinear(HIDDEN, [48, 48], **kwargs),
            MergedColumnParallelLinearWithLoRA,
            [48, 48],
        )
        self._check(
            RowParallelLinear(HIDDEN, 48, **kwargs), RowParallelLinearWithLoRA, [48]
        )


if __name__ == "__main__":
    unittest.main()
