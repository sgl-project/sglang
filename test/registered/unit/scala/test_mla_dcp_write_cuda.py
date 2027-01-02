# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""CUDA unit test: under DCP an MLA write lands rank-locally in the SCALA arenas.

SGLang hands ``set_mla_kv_buffer`` DCP-widened rows and its Triton kernel
applies the owner rule. The SCALA pool aliases the buffers that kernel writes,
so the rows this rank owns must appear at their rank-local index in the arena
its transfers stream, and the rows of other ranks nowhere.
"""

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")

import unittest
from types import SimpleNamespace

import torch

from sglang.srt import runtime_context as rc
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import KIMI_LINEAR_48B_MLA_LAYER_IDS
from sglang.test.test_utils import CustomTestCase

NOPE_DIM, ROPE_DIM = 4, 2


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestScalaMlaDcpWrite(CustomTestCase):
    def test_owned_widened_rows_land_rank_locally_in_the_arenas(self):
        # The pool reads its resident selection when it creates its buffers.
        override = rc.get_context().override_server_args()
        override.install()
        self.addCleanup(override.restore)
        pool = ScalaHybridLinearKVPool(
            size=8,
            dtype=torch.bfloat16,
            page_size=4,
            head_num=1,
            head_dim=1,
            full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
            device="cuda",
            mamba_pool=SimpleNamespace(),
            use_mla=True,
            kv_lora_rank=NOPE_DIM,
            qk_rope_head_dim=ROPE_DIM,
            full_kv_pool_class=ScalaKimiMLATokenToKVPool,
        )
        arenas = pool.full_kv_pool.arenas
        self.assertEqual(len(arenas), 2)

        tokens = torch.arange(
            1, 1 + 4 * (NOPE_DIM + ROPE_DIM), dtype=torch.bfloat16, device="cuda"
        ).reshape(4, 1, NOPE_DIM + ROPE_DIM)
        cache_k_nope = tokens[..., :NOPE_DIM].contiguous()
        cache_k_rope = tokens[..., NOPE_DIM:].contiguous()
        # Rank 1 of 2 owns the odd widened rows: 17 and 19 are its local rows
        # 8 and 9, written from tokens 1 and 3.
        widened_rows = torch.arange(16, 20, device="cuda")

        with rc.get_parallel().override(
            dcp_enabled=True, attn_dcp_size=2, attn_dcp_rank=1
        ):
            for ordinal, layer_id in enumerate(KIMI_LINEAR_48B_MLA_LAYER_IDS[:2]):
                with self.subTest(layer_id=layer_id):
                    pool.set_mla_kv_buffer(
                        SimpleNamespace(layer_id=layer_id),
                        widened_rows,
                        cache_k_nope,
                        cache_k_rope,
                    )
                    torch.cuda.synchronize()
                    arena = arenas[ordinal]
                    self.assertTrue(torch.equal(arena[8], tokens[1]))
                    self.assertTrue(torch.equal(arena[9], tokens[3]))
                    written = arena.abs().sum(dim=(1, 2)).nonzero().flatten()
                    self.assertEqual(written.tolist(), [8, 9])
                    # The logical layer aliases the arena the kernel wrote.
                    self.assertEqual(
                        pool.get_key_buffer(layer_id).data_ptr(), arena.data_ptr()
                    )


if __name__ == "__main__":
    unittest.main()
