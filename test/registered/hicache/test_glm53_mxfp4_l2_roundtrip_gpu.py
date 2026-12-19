"""GPU: L2 round trip of 400-byte ``mxfp4_ds_mla`` rows on the serving path is byte-exact.

The device pools are MLA pools with uint8 [slots, 1, 400] rows, the NextN draft
layer rides in the same pinned page-first host pages (packed MTP), and transfers
use the serving ``kernel`` IO backend.
"""

import unittest

import torch

from sglang.srt.mem_cache.memory_pool import MLATokenToKVPool
from sglang.srt.mem_cache.pool_host.mla import MLATokenToKVPoolHost
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=30, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

# Serving never frees a registered pinned host pool; keep every pool alive so a later test
# cannot get an address range that is still host-registered.
_KEEP = []


def _pool(pages, layers):
    return MLATokenToKVPool(
        size=pages * 64,
        page_size=64,
        dtype=torch.uint8,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        layer_num=layers,
        device="cuda",
        enable_memory_saver=False,
        use_dsa=True,
        override_kv_cache_dim=400,
    )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestGLM53MXFP4L2RoundTripGPU(CustomTestCase):
    def _run(self, pages=40, layers=6, n_xfer=17):
        target, draft = _pool(pages, layers), _pool(pages, 1)
        self.assertTrue(target.dsa_kv_cache_store_mxfp4)
        g = torch.Generator(device="cuda").manual_seed(5)
        buffers = [*target.kv_buffer, *draft.kv_buffer]
        for b in buffers:
            b.copy_(torch.randint(0, 256, b.shape, device="cuda", generator=g))
        host = MLATokenToKVPoolHost(
            target.get_device_pool_infos()[0].buffer_info,
            host_to_device_ratio=2,
            host_size=0,
            page_size=64,
            layout="page_first",
            pin_memory=True,
            override_kv_cache_dim=400,
            draft_buffer_infos=(draft.get_device_pool_infos()[0].buffer_info,),
            device_capacity_tokens=target.size,
            start_layer=target.start_layer,
            end_layer=target.end_layer,
            target_layer_num=target.layer_num,
        )
        _KEEP.append((target, draft, host))
        self.assertEqual(host.get_size_per_token(), 400 * (layers + 1))

        def pick(count, seed):
            perm = torch.randperm(
                count - 1, generator=torch.Generator().manual_seed(seed)
            )
            return perm[:n_xfer] + 1

        src_pages, host_pages = pick(pages, 1), pick(host.page_num, 2)
        dst_pages = torch.arange(pages - n_xfer, pages)  # other device pages
        tok = lambda pg: (pg[:, None] * 64 + torch.arange(64)).reshape(-1)
        saved = [b.clone() for b in buffers]
        # Like HiCacheController._move_write_operation: the page-first staged
        # write-back keeps host indices on the CPU.
        backup_host = tok(host_pages)
        if not host.can_use_write_back_jit:
            backup_host = backup_host.cuda()
        host.backup_from_device_all_layer(
            target, backup_host, tok(src_pages).cuda(), "kernel"
        )
        torch.cuda.synchronize()
        for b in buffers:
            b.fill_(0xA5)
        for layer in range(layers):
            host.load_to_device_per_layer(
                target, tok(host_pages).cuda(), tok(dst_pages).cuda(), layer, "kernel"
            )
        host.load_to_device_per_layer(
            draft,
            tok(host_pages).cuda(),
            tok(dst_pages).cuda(),
            layers,
            "kernel",
            is_draft=True,
        )
        torch.cuda.synchronize()
        bad = [
            (i, s, t)
            for i, (now, before) in enumerate(zip(buffers, saved))
            for s, t in zip(src_pages.tolist(), dst_pages.tolist())
            if not torch.equal(
                now[t * 64 : (t + 1) * 64], before[s * 64 : (s + 1) * 64]
            )
        ]
        self.assertEqual(bad, [])

    def test_roundtrip_target_and_packed_draft(self):
        self._run()

    def test_roundtrip_large_batch(self):
        self._run(pages=300, layers=3, n_xfer=257)


if __name__ == "__main__":
    unittest.main()
