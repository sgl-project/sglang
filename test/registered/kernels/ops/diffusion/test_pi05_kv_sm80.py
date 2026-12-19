# SPDX-License-Identifier: Apache-2.0
import unittest
from unittest.mock import patch

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")


@unittest.skipUnless(
    torch.version.cuda
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (8, 0),
    "Requires CUDA SM80",
)
class TestPi05KVSM80(CustomTestCase):
    @torch.no_grad()
    def test_strided_values_and_replay(self):
        from sglang.kernels.ops.diffusion import pi05_append_kv
        from sglang.multimodal_gen.runtime.vla.prefix_cache import VLADensePrefixCache

        def sample(n, stride):
            return torch.randn(1, 1, n, stride, device="cuda", dtype=torch.bfloat16)[
                ..., :256
            ]

        for n in (1, 918, 919):
            pk, pv = sample(n, 256), sample(n, 2560)
            k, v = sample(50, 256), sample(50, 2560)
            saved = pk.clone(), pv.clone()
            cache = VLADensePrefixCache([(pk, pv, None)], read_only=True)
            self.assertIsNotNone(pi05_append_kv(pk, pv, k, v))
            graph = torch.cuda.CUDAGraph()
            with patch(
                "sglang.kernels.ops.diffusion.pi05_append_kv", wraps=pi05_append_kv
            ) as append:
                cache.update(k, v, 0)
                append.assert_not_called()
                with torch.cuda.graph(graph):
                    keys, values = cache.update(k, v, 0)
                append.assert_called_once()
            k.normal_()
            v.normal_()
            graph.replay()
            self.assertTrue(torch.equal(keys, torch.cat([saved[0], k], -2)))
            self.assertTrue(torch.equal(values, torch.cat([saved[1], v], -2)))
            self.assertTrue(
                all(torch.equal(a, b) for a, b in zip(saved, cache.get_prefix(0)))
            )

    def test_fallback(self):
        from sglang.kernels.ops.diffusion import pi05_append_kv
        from sglang.multimodal_gen.runtime.vla.prefix_cache import VLADensePrefixCache

        x = torch.zeros(1, 1, 50, 256, device="cuda", dtype=torch.bfloat16)
        with torch.enable_grad():
            self.assertIsNone(pi05_append_kv(x, x, x, x))
        with torch.no_grad():
            for t in (
                x.float(),
                x.expand(2, -1, -1, -1),
                x[:, :, :0],
                x.repeat(1, 1, 1, 2)[..., ::2],
            ):
                self.assertIsNone(pi05_append_kv(t, t, t, t))
                cache = VLADensePrefixCache([(t, t, None)], read_only=True)
                self.assertTrue(
                    torch.equal(cache.update(t, t, 0)[0], torch.cat([t, t], -2))
                )
            cache = VLADensePrefixCache()
            cache.update(x, x, 0)
            cache.update(x, x, 0)
            self.assertEqual(cache.get_prefix(0)[0].size(-2), 100)


if __name__ == "__main__":
    unittest.main()
