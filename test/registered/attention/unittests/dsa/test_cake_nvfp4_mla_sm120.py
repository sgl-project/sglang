import unittest

import torch

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=45, stage="base-b", runner_config="1-gpu-small")


def _latent_rows(values: tuple[float, ...]) -> torch.Tensor:
    rows = torch.zeros((len(values), 512), device="cuda", dtype=torch.bfloat16)
    rows[:, ::2] = torch.tensor(values, device="cuda", dtype=torch.bfloat16)[:, None]
    return rows


def _make_pool(page_size):
    from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
    from sglang.srt.mem_cache.deepseek_v4_memory_pool import DeepSeekV4SingleKVPool

    layout = KVLayout.V4_NVFP4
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
    cache = pool.get_key_buffer(0).view(-1, page_size, 1, layout.bytes_per_token)
    return pool, cache


@unittest.skipUnless(
    torch.version.cuda is not None
    and torch.cuda.is_available()
    and torch.cuda.get_device_capability() == (12, 0),
    "CAKE NVFP4 sparse MLA requires an SM120 GPU.",
)
class TestCakeNvfp4MlaSM120(CustomTestCase):
    @torch.inference_mode()
    def test_dual_pool_reads_sequential_appends(self):
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            CakeSparseMLASm120Attention,
        )

        def append(pool, slots, values):
            pool.set_key_buffer_fused(
                0,
                torch.tensor(slots, device="cuda", dtype=torch.int64),
                _latent_rows(values),
            )

        swa_page_size, compressed_page_size = 256, 128
        swa, swa_cache = _make_pool(swa_page_size)
        compressed, compressed_cache = _make_pool(compressed_page_size)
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

    @torch.inference_mode()
    def test_decode_graph_replays_after_larger_eager_call(self):
        from sglang.kernels.ops.attention.flash_mla_sm120 import (
            CakeSparseMLASm120Attention,
        )

        pool, cache = _make_pool(page_size=256)
        compressed, compressed_cache = _make_pool(page_size=128)
        slot = torch.tensor([1], device="cuda", dtype=torch.int64)
        compressed_slot = torch.tensor([129], device="cuda", dtype=torch.int64)
        latent = _latent_rows((3.0,))
        compressed_latent = _latent_rows((-3.0,))
        compressed.set_key_buffer_fused(0, compressed_slot, compressed_latent)
        # Eight heads always select decode. The two lists exercise split-KV
        # workspace even though each cache has only one live candidate.
        query = torch.zeros((8, 8, 512), device="cuda", dtype=torch.bfloat16)
        indices = torch.full((8, 128), -1, device="cuda", dtype=torch.int32)
        extra_indices = torch.full((8, 384), -1, device="cuda", dtype=torch.int32)
        indices[:, 0] = 1
        extra_indices[:, 0] = 129
        lengths = torch.ones(8, device="cuda", dtype=torch.int32)
        attention = CakeSparseMLASm120Attention(query.device, 512)

        def attend(num_tokens):
            return attention.run(
                query[:num_tokens],
                cache,
                indices[:num_tokens],
                512**-0.5,
                attn_sink=None,
                topk_length=lengths[:num_tokens],
                extra_k_cache=compressed_cache,
                extra_indices=extra_indices[:num_tokens],
                extra_topk_length=lengths[:num_tokens],
            )

        def append_and_attend():
            pool.set_key_buffer_fused(0, slot, latent)
            return attend(1)

        stream = torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            append_and_attend()
        torch.cuda.current_stream().wait_stream(stream)

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            output = append_and_attend()

        attend(8)
        # Release the eager allocator's cached blocks after the wrapper grows.
        torch.cuda.empty_cache()
        latent.copy_(_latent_rows((6.0,)))
        graph.replay()
        expected = (latent + compressed_latent) / 2
        torch.testing.assert_close(output, expected.unsqueeze(1).expand_as(output))


if __name__ == "__main__":
    unittest.main()
