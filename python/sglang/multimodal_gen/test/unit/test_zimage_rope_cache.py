import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.multimodal_gen.runtime.managers.forward_context import (
    DENOISING_LOOP_STATE,
    set_forward_context,
)
from sglang.multimodal_gen.runtime.models.dits import zimage
from sglang.multimodal_gen.runtime.models.dits.zimage import ZImageTransformer2DModel
from sglang.multimodal_gen.runtime.platforms import current_platform


class _RopeCacheHost(torch.nn.Module):
    """The Z-Image DiT's RoPE caches on a module without weights."""

    _get_rope_cache = ZImageTransformer2DModel._get_rope_cache
    _build_rope_cache = staticmethod(ZImageTransformer2DModel._build_rope_cache)
    _get_unified_freqs_cis = ZImageTransformer2DModel._get_unified_freqs_cis
    _pin_for_active_capture = ZImageTransformer2DModel._pin_for_active_capture

    def __init__(self):
        super().__init__()
        self._rope_caches = {}
        self._unified_freqs_cis = None


def _table(seed, rows, dim=16):
    generator = torch.Generator(device="cuda").manual_seed(seed)
    return tuple(
        torch.randn(rows, dim, device="cuda", generator=generator) for _ in range(2)
    )


def _expected_cache(table):
    return torch.cat([table[0].float(), table[1].float()], dim=-1)


@unittest.skipUnless(
    torch.cuda.is_available() and current_platform.is_cuda(),
    "the RoPE caches are CUDA-only",
)
class TestZImageRopeCache(unittest.TestCase):
    @torch.inference_mode()
    def test_refined_caption_follows_live_inputs_and_loop(self):
        model = ZImageTransformer2DModel.__new__(ZImageTransformer2DModel)
        torch.nn.Module.__init__(model)
        model.eval()
        model._unquantized = True
        model._rope_caches = {}
        model.context_refiner = [lambda x, *args, **kwargs: 2 * x]
        model.cap_embedder = lambda x: (x, None)
        caption = torch.ones(8, 4, device="cuda", dtype=torch.bfloat16)
        model.cap_pad_token = caption.new_zeros(4)
        freqs = _table(1, 8)
        lengths = torch.tensor([5], device="cuda")
        req = SimpleNamespace(extra={}, is_cfg_negative=False, runtime_lora_scale=1.0)

        def refine(source=caption, lens=lengths, table=freqs, mask=None):
            return model._refine_caption(
                source, source.unsqueeze(0), lens, mask, [8], table
            )

        with (
            patch.object(zimage, "get_world_size", return_value=1),
            set_forward_context(0, None, req),
        ):
            first = refine()
            self.assertIs(refine(), first)
            self.assertEqual(first[0, 5:].count_nonzero().item(), 0)
            req.is_cfg_negative = True
            self.assertIsNot(refine(), first)
            req.is_cfg_negative = False
            self.assertIs(refine(), first)
            req.runtime_lora_scale = 0.5
            self.assertIsNot(refine(), first)
            self.assertTrue(torch.equal(refine(source=-caption)[:, :5], -first[:, :5]))
            self.assertTrue(torch.equal(refine(), first))
            longer = refine(lens=lengths + 1)
            self.assertTrue(torch.equal(longer[0, 5], 2 * caption[5]))
            current = refine()
            self.assertIsNot(refine(table=_table(2, 8)), current)
            current = refine()
            req.extra.pop(DENOISING_LOOP_STATE)
            mask = torch.ones(1, 8, device="cuda", dtype=torch.bool)
            self.assertTrue(torch.equal(refine(mask=mask)[0], 2 * caption))
            with patch.object(zimage, "is_in_breakable_cuda_graph", return_value=True):
                refine()
            self.assertNotIn(DENOISING_LOOP_STATE, req.extra)
            self.assertIsNot(refine(), current)

    def test_new_table_at_a_freed_address_is_not_served_stale(self):
        # the server warmup's table is freed and the next request of the same
        # length allocates its own at that address
        host = _RopeCacheHost()
        host._get_rope_cache("unified", _table(0, 64))
        table = _table(1, 64)
        cache, positions, _ = host._get_rope_cache("unified", table)
        self.assertTrue(torch.equal(cache, _expected_cache(table)))
        self.assertIsNone(positions)

    def test_unified_tables_are_built_once_per_request(self):
        host = _RopeCacheHost()
        x_freqs, cap_freqs = _table(0, 48), _table(1, 16)
        unified = host._get_unified_freqs_cis(x_freqs, cap_freqs)
        self.assertIs(host._get_unified_freqs_cis(x_freqs, cap_freqs), unified)
        for got, image, caption in zip(unified, x_freqs, cap_freqs):
            self.assertTrue(torch.equal(got, torch.cat([image, caption])))
        cache = host._get_rope_cache("unified", unified)
        self.assertIs(host._get_rope_cache("unified", unified), cache)

        # the next request has the same unified length from another split
        x_freqs, cap_freqs = _table(2, 32), _table(3, 32)
        unified = host._get_unified_freqs_cis(x_freqs, cap_freqs)
        for got, image, caption in zip(unified, x_freqs, cap_freqs):
            self.assertTrue(torch.equal(got, torch.cat([image, caption])))
        cache, _, _ = host._get_rope_cache("unified", unified)
        self.assertTrue(torch.equal(cache, _expected_cache(unified)))


if __name__ == "__main__":
    unittest.main()
