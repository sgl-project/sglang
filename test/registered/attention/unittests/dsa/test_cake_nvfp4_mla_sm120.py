import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")


def _latent_rows(values: tuple[float, ...]) -> torch.Tensor:
    rows = torch.zeros((len(values), 512), device="cuda", dtype=torch.bfloat16)
    rows[:, ::2] = torch.tensor(values, device="cuda", dtype=torch.bfloat16)[:, None]
    return rows


@unittest.skipUnless(
    torch.version.cuda is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0),
    "CAKE NVFP4 sparse MLA requires an SM120 GPU.",
)
class TestCakeNvfp4MlaSM120(CustomTestCase):
    @torch.inference_mode()
    def test_dual_pool_reads_sequential_appends(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            CakeSparseMLASm120Attention,
        )
        from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool

        layout = KVLayout.V4_NVFP4

        def make_pool(page_size):
            pool = DeepSeekV4SingleKVPool(
                size=page_size,
                page_size=page_size,
                dtype=torch.float8_e4m3fn,
                qk_nope_head_dim=448,
                qk_rope_head_dim=64,
                layer_num=1,
                device="cuda",
                enable_memory_saver=False,
                kv_layout=layout,
            )
            cache = pool.get_key_buffer(0).view(
                -1, page_size, 1, layout.bytes_per_token
            )
            return pool, cache

        def append(pool, slots, values):
            pool.set_key_buffer_fused(
                0,
                torch.tensor(slots, device="cuda", dtype=torch.int64),
                _latent_rows(values),
            )

        swa_page_size, compressed_page_size = 256, 128
        swa, swa_cache = make_pool(swa_page_size)
        compressed, compressed_cache = make_pool(compressed_page_size)
        swa_slots = (swa_page_size - 1, swa_page_size, swa_page_size + 1)
        compressed_slot = compressed_page_size + 1
        append(swa, swa_slots[:1], (6.0,))
        append(compressed, (compressed_slot,), (3.0,))

        swa_indices = torch.full((1, 128), -1, device="cuda", dtype=torch.int32)
        swa_indices[0, :3] = torch.tensor(swa_slots, device="cuda", dtype=torch.int32)
        compressed_indices = torch.full_like(swa_indices, -1)
        compressed_indices[0, 0] = compressed_slot
        compressed_length = torch.ones(1, device="cuda", dtype=torch.int32)

        # Q and KV occupy alternating channels, so each visible row has zero
        # logit. The nonzero KV values survive block-16 NVFP4 packing exactly.
        query = torch.zeros((1, 16, 512), device="cuda", dtype=torch.bfloat16)
        query[..., 1::2] = 1
        attention = CakeSparseMLASm120Attention(query.device, 512)

        def check_attention(swa_length, expected_mean):
            output = attention.run(
                query,
                swa_cache,
                swa_indices,
                512**-0.5,
                attn_sink=None,
                topk_length=torch.full(
                    (1,), swa_length, device="cuda", dtype=torch.int32
                ),
                extra_k_cache=compressed_cache,
                extra_indices=compressed_indices,
                extra_topk_length=compressed_length,
            )
            expected = _latent_rows((expected_mean,)).unsqueeze(1).expand_as(query)
            torch.testing.assert_close(output, expected, rtol=0, atol=0.05)

        check_attention(1, (6.0 + 3.0) / 2)

        # Slot 0 is padding. Appending on page 1 must leave page 0, including
        # its data rows and the scale footer, byte-for-byte unchanged.
        first_page = swa_cache[0].clone()
        append(swa, (0, *swa_slots[1:]), (3.0, -6.0, 1.5))
        torch.testing.assert_close(swa_cache[0], first_page, rtol=0, atol=0)
        check_attention(3, (6.0 + 3.0 - 6.0 + 1.5) / 4)


if __name__ == "__main__":
    unittest.main()
