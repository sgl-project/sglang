# SPDX-License-Identifier: Apache-2.0
"""Exercise MAGI-2 Base SSA2 at the unpadded post-Ulysses boundary."""

import math
import os
import unittest
from itertools import product

import torch


def _cases():
    # Width, height. The two frame rates use 4k+2 and 4k+1 delivered frames.
    sizes = (
        (1280, 720),
        (720, 1280),
        (1120, 832),
        (832, 1120),
        (960, 960),
        (1472, 640),
        (896, 512),
        (512, 896),
        (832, 624),
        (624, 832),
        (720, 720),
        (1120, 480),
    )
    durations = (2, 4, 5, 6, 8, 10, 12, 15, 20, 30)
    for (w, h), seconds, fps, u in product(sizes, durations, (25, 12.5), (1, 2, 4, 8)):
        first = 2 if fps == 25 else 1
        t = math.ceil((seconds * fps - first) / 4)
        frames = first + t * 4
        grid = [t + 1, h // 16, w // 16]
        valid = math.prod(grid) + math.ceil(frames / fps * 44100 / 1024) + 128
        yield (w, h, seconds, fps, u), grid, valid, 64 // u


@unittest.skipUnless(
    torch.cuda.is_available()
    and torch.version.cuda is not None
    and torch.cuda.get_device_capability() in ((9, 0), (10, 0), (10, 3), (12, 0)),
    "Requires MAGI-2 Base SSA2 on CUDA",
)
class TestMagi2SSA2Shapes(unittest.TestCase):
    def test_partitions(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            _ssa2_partition,
        )

        devices = torch.device("cuda")
        unique = set()
        count = 0
        for key, grid, valid, heads in _cases():
            with self.subTest(shape=key):
                p = _ssa2_partition(grid, valid=valid, sparsity=0.9, device=devices)
                self.assertIsNotNone(p)
                n, keep64, stride = p
                self.assertEqual(n, math.prod(grid) // 64 * 64)
                self.assertEqual(stride, grid[1] * grid[2])
                self.assertEqual((keep64 + 1) // 2, math.ceil(n / 1280))
                self.assertGreater(valid, n)
                unique.add((n, valid, stride, heads))
                count += 1
        self.assertEqual((count, len(unique)), (960, 560))

    def test_reference_video_partition(self):
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            _ssa2_partition,
        )

        # Two video references add 144,064 valid rows. The last eight
        # generated rows are dense even though more visual rows follow.
        for valid in (346_503, 490_567):
            partition = _ssa2_partition(
                [95, 52, 70], valid=valid, sparsity=0.75, device=torch.device("cuda")
            )
            self.assertEqual(partition, (345_792, 1351, 3640))

    @unittest.skipUnless(
        os.getenv("MAGI2_SSA2_FULL_MATRIX") == "1",
        "Set MAGI2_SSA2_FULL_MATRIX=1 to allocate full video tensors",
    )
    @torch.inference_mode()
    def test_full_attention(self):
        from sglang.multimodal_gen.runtime.layers.attention.backends import flash_attn
        from sglang.multimodal_gen.runtime.layers.attention.backends.subblock_sparse.ssa2_gqa import (
            gqa_video_attention,
        )
        from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.magi2.base_denoising import (
            _ssa2_partition,
        )

        self.addCleanup(flash_attn.set_fa_ver, flash_attn.fa_ver)
        flash_attn.set_fa_ver(3 if torch.cuda.get_device_capability() == (9, 0) else 4)
        unique = set()
        device = torch.device("cuda")
        gen = torch.Generator(device=device).manual_seed(514)
        for key, grid, valid, heads in _cases():
            p = _ssa2_partition(grid, valid=valid, sparsity=0.9, device=device)
            geom = p, valid, heads
            if geom in unique:
                continue
            unique.add(geom)
            with self.subTest(shape=key):
                groups = heads // 8
                dense = flash_attn.FlashAttentionImpl(
                    heads,
                    128,
                    False,
                    128**-0.5,
                    num_kv_heads=groups,
                    is_cross_attention=True,
                )
                q, k, v = torch.randn(
                    valid,
                    heads + 2 * groups,
                    128,
                    device=device,
                    dtype=torch.bfloat16,
                    generator=gen,
                ).split((heads, groups, groups), 1)
                sinks = torch.randn(heads, device=device, generator=gen)
                y = gqa_video_attention(q, k, v, partition=p, dense=dense, sinks=sinks)
                self.assertEqual((y.shape, y.dtype), (q.shape, q.dtype))
                self.assertTrue(y.is_contiguous())
                finite = torch.ones((), dtype=torch.bool, device=device)
                for chunk in y.split(8192):
                    finite &= chunk.isfinite().all()
                self.assertTrue(finite.item())
                # The dense suffix sees every real key plus one attention sink.
                for head in (0, heads - 1):
                    rows = [p[0], valid - 1]
                    scores = (
                        q[rows, head].float() @ k[:, head // 8].float().mT * 128**-0.5
                    )
                    prob = torch.cat([scores, sinks[head].expand(2, 1)], 1).softmax(1)
                    ref = prob[:, :-1] @ v[:, head // 8].float()
                    self.assertLess(
                        (y[rows, head] - ref).norm().item(), 0.04 * ref.norm().item()
                    )
                del q, k, v, y, chunk
        self.assertEqual(len(unique), 560)
