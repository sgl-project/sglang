# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""A quantized KV recipe keeps its packed rows and scales on SCALA arenas (CPU only)."""

import unittest
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.families import TensorGeometry
from sglang.srt.scala.qwen import build_qwen_family
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _FakeQuantMethod:
    name = "fake_quant"

    def dequant_workspace_dtype(self):
        return torch.float32

    def create_buffers(self, size, head_num, head_dim, layer_num, device):
        def per_layer(width):
            return [
                torch.zeros((size, head_num, width), dtype=torch.uint8, device=device)
                for _ in range(layer_num)
            ]

        def workspace():
            return torch.zeros(
                (size, head_num, head_dim), dtype=torch.float32, device=device
            )

        return {
            "k_buffer": per_layer(head_dim),
            "v_buffer": per_layer(head_dim),
            "k_scale_buffer": per_layer(1),
            "v_scale_buffer": per_layer(1),
            "dq_k_buffer": workspace(),
            "dq_v_buffer": workspace(),
            "store_dtype": torch.uint8,
        }


class TestScalaQuantizedKVPool(CustomTestCase):
    def test_hybrid_family_preserves_packed_rows_and_scales(self):
        pool = ScalaDenseMHATokenToKVPool(
            size=8,
            page_size=4,
            dtype=torch.bfloat16,
            head_num=2,
            head_dim=8,
            layer_num=16,
            device="cpu",
            enable_memory_saver=False,
            quant_method=_FakeQuantMethod(),
        )
        self.assertEqual(pool.layer_num, 16)
        buffers_by_name = {
            "k_buffer": pool.k_buffer,
            "v_buffer": pool.v_buffer,
            "k_scale_buffer": pool.k_scale_buffer,
            "v_scale_buffer": pool.v_scale_buffer,
        }
        self.assertEqual(pool.scala_buffer_names(), tuple(buffers_by_name))
        for name, buffers in buffers_by_name.items():
            self.assertEqual(len(buffers), 16)
            self.assertEqual(len({t.data_ptr() for t in buffers}), 2)
            self.assertEqual(buffers[0].dtype, torch.uint8)
            host = pool.scala_storage.canonical[name]
            self.assertEqual(host.buffer.shape, (16, *buffers[0].shape))
            self.assertEqual(host.buffer.dtype, torch.uint8)

        def geometry(*, host_layers, arena_layers):
            self.assertEqual(len(host_layers), 16)
            self.assertEqual(len(arena_layers), 2)
            return TensorGeometry(
                host_base=np.array([t.data_ptr() for t in host_layers], dtype=np.int64),
                arena_base=np.array(
                    [t.data_ptr() for t in arena_layers], dtype=np.int64
                ),
                rows=host_layers[0].shape[0],
                row_bytes=host_layers[0][0].numel() * host_layers[0].element_size(),
            )

        with patch.object(TensorGeometry, "from_layers", side_effect=geometry):
            family = build_qwen_family(
                pool=pool, layer_ids=tuple(range(3, 64, 4)), slot_base=6, name="gqa"
            )
        self.assertEqual(len(family.tensors), 4)
        self.assertEqual(family.arena_bytes, pool.scala_arena_bytes())
        self.assertEqual(family.canonical_bytes, pool.scala_host_bytes())
        self.assertEqual(family.arena_bytes, 2 * 12 * 2 * (8 + 8 + 1 + 1))
        # The native recipe's dequant workspace is compute scratch, not another
        # persistent sequence-state scale or a canonical host allocation.
        self.assertEqual(pool.dq_k_buffer.shape, (12, 2, 8))

    def test_native_fp4_scale_state_is_rejected(self):
        """SCALA must not start with a scale buffer it does not stream."""

        class NativeScaleQuantMethod(_FakeQuantMethod):
            def needs_native_fp4_scales(self):
                return True

            def create_buffers(self, size, head_num, head_dim, layer_num, device):
                buffers = super().create_buffers(
                    size, head_num, head_dim, layer_num, device
                )
                for name in ("native_k_scale_buffer", "native_v_scale_buffer"):
                    buffers[name] = [
                        torch.zeros((size, head_num, 1), device=device)
                        for _ in range(layer_num)
                    ]
                return buffers

        with self.assertRaisesRegex(ValueError, "native FP4 KV scale"):
            ScalaDenseMHATokenToKVPool(
                size=8,
                page_size=4,
                dtype=torch.bfloat16,
                head_num=2,
                head_dim=8,
                layer_num=16,
                device="cpu",
                enable_memory_saver=False,
                quant_method=NativeScaleQuantMethod(),
            )


if __name__ == "__main__":
    unittest.main()
