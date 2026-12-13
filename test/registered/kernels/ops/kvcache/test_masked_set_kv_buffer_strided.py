# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""``masked_set_kv_buffer`` must store each token's row where its view puts it.
The unified pool's per-layer K/V buffers are strided views (slot stride >
head_num * head_dim), a (page, layer)-major layout keeps a layer's rows a page
stride apart, and an HND pool's heads are a page of rows apart. A hardcoded
``loc * H * D`` would write into the wrong row without any error.

    python -m pytest test/registered/kernels/ops/kvcache/test_masked_set_kv_buffer_strided.py -v
"""

import unittest

import torch

from sglang.kernels.ops.kvcache.cache_move import masked_set_kv_buffer
from sglang.kernels.ops.kvcache.paged_rows import kernel_page_size, row_index
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=10, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=10, stage="base-a-jit-kernel-unit", runner_config="amd")

_N, _H, _D, _PAGE, _PAGES = 16, 4, 64, 8, 4
_SLOTS = _PAGE * _PAGES


def _strided_slots(device):
    """K and V columns of one token-major entry, with a gap after V."""
    entry = 2 * _H * _D + 128
    backing = torch.zeros(_SLOTS, entry, dtype=torch.bfloat16, device=device)
    k = backing[:, : _H * _D].view(_SLOTS, _H, _D)
    v = backing[:, _H * _D : 2 * _H * _D].view(_SLOTS, _H, _D)
    return backing, k, v


def _layer_major(device):
    """K and V regions of each page, with a gap after V."""
    region = _PAGE * _H * _D
    backing = torch.zeros(_PAGES, 2 * region + 64, dtype=torch.bfloat16, device=device)
    k = backing[:, :region].view(_PAGES, _PAGE, _H, _D)
    v = backing[:, region : 2 * region].view(_PAGES, _PAGE, _H, _D)
    return backing, k, v


def _hnd(device):
    """Head-major pages read in token order: heads a page of rows apart."""
    backing = torch.zeros(2, _PAGES, _H, _PAGE, _D, dtype=torch.bfloat16, device=device)
    return backing, backing[0].transpose(1, 2), backing[1].transpose(1, 2)


# Each placement with the PAGE_SIZE the store reads it at: strided slots are one
# run of rows, the paged placements step by page.
_PLACEMENTS = {
    "strided_slots": (_strided_slots, 1),
    "layer_major": (_layer_major, _PAGE),
    "hnd": (_hnd, _PAGE),
}


class TestMaskedSetKvBufferStrided(unittest.TestCase):
    @unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
    def test_writes_land_at_each_placements_rows(self):
        device = "cuda"
        for name, (placement, page_size) in _PLACEMENTS.items():
            with self.subTest(placement=name):
                torch.manual_seed(0)
                backing, k_buffer, v_buffer = placement(device)
                self.assertEqual(kernel_page_size(k_buffer, v_buffer), page_size)
                cache_k = torch.randn(_N, _H, _D, dtype=torch.bfloat16, device=device)
                cache_v = torch.randn(_N, _H, _D, dtype=torch.bfloat16, device=device)
                loc = torch.randperm(_SLOTS, device=device)[:_N]
                mask = torch.arange(_N, device=device) % 3 != 0

                masked_set_kv_buffer(cache_k, cache_v, k_buffer, v_buffer, loc, mask)

                # The same rows assigned by index into a second copy of the
                # placement; every byte outside them stays zero in both.
                expected, ref_k, ref_v = placement(device)
                ref_k[row_index(ref_k, loc[mask])] = cache_k[mask]
                ref_v[row_index(ref_v, loc[mask])] = cache_v[mask]
                torch.testing.assert_close(backing, expected, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
