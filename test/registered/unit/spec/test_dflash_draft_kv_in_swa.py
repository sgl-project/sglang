"""Which DFLASH drafts may keep their KV in the target's SWA sub-pool
(SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA): every draft layer must slide within the
target's window, since the pool keeps only what SWA eviction retains."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.hybrid_cache import hybrid_pool_assembler
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MHATokenToKVPool
from sglang.srt.mem_cache.swa_memory_pool import SWAKVPool
from sglang.srt.speculative.dflash_draft_window import (
    check_draft_kv_layouts_exclusive,
)
from sglang.srt.speculative.dflash_utils import dflash_draft_kv_fits_swa
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _draft(layer_types, sliding_window=None, **dflash_config):
    return {
        "num_hidden_layers": len(layer_types),
        "layer_types": list(layer_types),
        "sliding_window": sliding_window,
        "dflash_config": dflash_config,
    }


class TestDflashDraftKvFitsSwa(CustomTestCase):
    def fits(
        self,
        draft,
        target_window,
        *,
        draft_window_size=None,
        disagg="null",
        transfer_backend="mooncake",
        host_receive_threshold=1.0,
        offload_kvcache=False,
        pp_size=1,
        cuda=True,
        backend="fa4",
        kv_dtype="auto",
    ):
        with (
            patch(
                "sglang.srt.speculative.dflash_utils.get_spec",
                return_value=SimpleNamespace(
                    speculative_draft_window_size=draft_window_size,
                    speculative_draft_attention_backend=backend,
                ),
            ),
            patch(
                "sglang.srt.runtime_context.get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode=disagg,
                    disaggregation_transfer_backend=transfer_backend,
                    disaggregation_decode_host_receive_threshold=(
                        host_receive_threshold
                    ),
                    disaggregation_decode_enable_offload_kvcache=offload_kvcache,
                ),
            ),
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(pp_size=pp_size),
            ),
            patch(
                "sglang.srt.platforms.current_platform",
                SimpleNamespace(is_cuda=lambda: cuda),
            ),
        ):
            return dflash_draft_kv_fits_swa(
                draft_hf_config=draft,
                target_window=target_window,
                draft_kv_cache_dtype=kv_dtype,
            )

    def test_all_sliding_draft_within_the_target_window(self):
        sliding = ["sliding_attention"] * 3
        # HF windows include the current token: 2048 -> window_left 2047
        self.assertTrue(self.fits(_draft(sliding, 2048), 2047))
        self.assertTrue(self.fits(_draft(sliding, 1024), 2047))
        self.assertFalse(self.fits(_draft(sliding, 2049), 2047))
        # window_left 0 is read as full attention (-1), so it must not qualify.
        self.assertTrue(self.fits(_draft(sliding, 2), 2047))
        self.assertFalse(self.fits(_draft(sliding, 1), 2047))

    def test_a_full_attention_layer_or_no_target_window_disqualifies(self):
        mixed = ["sliding_attention", "full_attention"]
        self.assertFalse(self.fits(_draft(mixed, 1024), 2047))
        self.assertFalse(self.fits(_draft(["full_attention"] * 2), 2047))
        self.assertFalse(self.fits(_draft(["sliding_attention"] * 2, 1024), None))

    def test_mla_draft_and_compact_window_disqualify(self):
        sliding = ["sliding_attention"] * 2
        self.assertFalse(self.fits(_draft(sliding, 1024, attention_mode="mla"), 2047))
        self.assertFalse(self.fits(_draft(sliding, 1024), 2047, draft_window_size=512))

    def test_pd_keeps_the_layout_on_mooncake_and_refuses_it_loudly_elsewhere(self):
        """Both PD roles must lay the draft out alike, so a PD setup that cannot
        send the window raises on the side that refuses instead of falling back
        to a full-token pool there alone."""
        sliding = _draft(["sliding_attention"] * 2, 1024)
        for role in ("prefill", "decode"):
            self.assertTrue(self.fits(sliding, 2047, disagg=role))
        refusals = (
            ({"transfer_backend": "nixl"}, "nixl PD transfer backend"),
            ({"pp_size": 2}, "pipeline parallelism"),
            ({"host_receive_threshold": 0.5}, "host KV buffering"),
            ({"offload_kvcache": True}, "KV offload"),
        )
        for overrides, reason in refusals:
            with self.subTest(**overrides):
                with self.assertRaisesRegex(ValueError, reason):
                    self.fits(sliding, 2047, disagg="decode", **overrides)
        # A draft that does not qualify anyway keeps its full-token pool quietly.
        mixed = _draft(["sliding_attention", "full_attention"], 1024)
        self.assertFalse(
            self.fits(mixed, 2047, disagg="decode", transfer_backend="nixl")
        )

    def test_only_cuda_backends_that_map_into_the_swa_sub_pool_qualify(self):
        """Ascend builds a plain NPU pool with no register_mapping, which would
        fail the draft's startup; other platforms and backends never take it."""
        sliding = _draft(["sliding_attention"] * 2, 1024)
        self.assertTrue(self.fits(sliding, 2047, backend="fa3"))
        self.assertFalse(self.fits(sliding, 2047, backend="flashinfer"))
        self.assertFalse(self.fits(sliding, 2047, cuda=False, backend="ascend"))
        self.assertFalse(self.fits(sliding, 2047, cuda=False, backend="triton"))
        self.assertFalse(self.fits(sliding, 2047, backend="torch_native"))
        self.assertFalse(self.fits(sliding, 2047, backend=None))

    def test_only_kv_dtypes_the_plain_swa_sub_pool_stores_qualify(self):
        """The draft's SWA sub-pool is a plain MHA pool: an mxfp8 or FP4 draft KV
        would lose its scale buffers / quant method there."""
        sliding = _draft(["sliding_attention"] * 2, 1024)
        self.assertTrue(self.fits(sliding, 2047, kv_dtype="fp8_e4m3"))
        for kv_dtype in ("mxfp8", "nvfp4", "fp4_mx_block16"):
            self.assertFalse(self.fits(sliding, 2047, kv_dtype=kv_dtype), kv_dtype)


class TestDflashDraftKvLayoutsExclusive(CustomTestCase):
    def test_the_ring_and_the_swa_slots_are_not_both_asked_for(self):
        """With both set, the pool configurator would silently pick the ring
        (it charges no per-token draft KV); the launch refuses instead."""
        for ring, window, refused in (
            (True, True, True),
            (True, False, False),
            (False, True, False),
        ):
            with self.subTest(ring=ring, window=window):
                with (
                    envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING.override(ring),
                    envs.SGLANG_DFLASH_DRAFT_KV_IN_TARGET_SWA.override(window),
                ):
                    if refused:
                        with self.assertRaisesRegex(ValueError, "at most one"):
                            check_draft_kv_layouts_exclusive()
                    else:
                        check_draft_kv_layouts_exclusive()


def _window_pool(*, full_tokens=64, swa_tokens=24, page=4, layers=2, heads=2, dim=8):
    return SWAKVPool(
        size=full_tokens,
        size_swa=swa_tokens,
        page_size=page,
        dtype=torch.bfloat16,
        head_num=heads,
        head_dim=dim,
        swa_attention_layer_ids=list(range(layers)),
        full_attention_layer_ids=[],
        device="cpu",
        v_head_dim=dim,
    )


class TestDraftWindowHiCacheSidecar(CustomTestCase):
    def test_hicache_backs_up_only_the_swa_side_on_the_targets_window(self):
        """The draft's host sidecar must follow the target's window pages: a
        full-token sidecar would size host memory per full token and restore
        rows the draft pool does not have."""
        pool = _window_pool()
        with (
            patch.object(
                hybrid_pool_assembler,
                "build_swa_draft_pools",
                return_value=(["swa spec"], ["swa entry"]),
            ) as swa,
            patch.object(hybrid_pool_assembler, "build_full_draft_pools") as full,
            patch.object(
                hybrid_pool_assembler, "target_window_host_pool", return_value="swa"
            ),
        ):
            specs, entries = hybrid_pool_assembler.build_hicache_draft_sidecars(
                draft_device_pools=(pool,), tree_cache="tree"
            )
        swa.assert_called_once_with(
            draft_kv_pool=pool, tree_cache="tree", target_window_host="swa"
        )
        full.assert_not_called()
        self.assertEqual((specs, entries), (["swa spec"], ["swa entry"]))


class TestDraftWindowPoolReadsTheSameBytes(CustomTestCase):
    """The premise of bit-identical draft outputs: for every position inside the
    draft's window, the SWA-slot pool returns the same K/V bytes as a pool with
    one row per full token, so the attention kernel sees identical inputs."""

    def test_window_reads_match_a_full_token_pool(self):
        torch.manual_seed(0)
        page, full_tokens, swa_tokens, layers = 4, 64, 24, 2
        heads, head_dim, window_left = 2, 8, 6
        full_pool = MHATokenToKVPool(
            full_tokens,
            page_size=page,
            dtype=torch.bfloat16,
            head_num=heads,
            head_dim=head_dim,
            layer_num=layers,
            device="cpu",
            enable_memory_saver=False,
        )
        window_pool = _window_pool(
            full_tokens=full_tokens,
            swa_tokens=swa_tokens,
            page=page,
            layers=layers,
            heads=heads,
            dim=head_dim,
        )
        # One request on full pages 3..7. The target keeps SWA pages 5, 1, 3
        # for its newest three full pages (the window plus a page) and has
        # evicted the rest, which map to -1.
        seq_len = 20
        full_ids = torch.arange(3 * page, 3 * page + seq_len)
        kept = full_ids[-3 * page :]
        mapping = torch.full((full_tokens + page + 1,), -1, dtype=torch.int64)
        mapping[kept] = (
            torch.tensor([5, 1, 3]).repeat_interleave(page) * page
            + torch.arange(3 * page) % page
        )
        window_pool.register_mapping(mapping)
        self.assertFalse(any(window_pool.get_contiguous_buf_infos()[0]))

        for layer_id in range(layers):
            layer = SimpleNamespace(layer_id=layer_id)
            k = torch.randn(seq_len, heads, head_dim, dtype=torch.bfloat16)
            v = torch.randn(seq_len, heads, head_dim, dtype=torch.bfloat16)
            full_pool.set_kv_buffer(layer, full_ids, k, v)
            # Writes carry the plan's full->SWA translation as their window ids.
            window_locs = {
                window_pool.WINDOW_SUB_POOL: (
                    window_pool.translate_loc_from_full_to_swa(kept)
                )
            }
            window_pool.set_kv_buffer(
                layer,
                KVWriteLoc(kept, window_locs=window_locs),
                k[-len(kept) :],
                v[-len(kept) :],
            )
            # The newest query reads keys at >= seq_len - 1 - window_left.
            window = full_ids[seq_len - 1 - window_left :]
            swa_rows = window_pool.translate_loc_from_full_to_swa(window)
            self.assertTrue(bool((swa_rows >= 0).all()))
            for get in ("get_key_buffer", "get_value_buffer"):
                expected = getattr(full_pool, get)(layer_id)[window]
                actual = getattr(window_pool, get)(layer_id)[swa_rows]
                self.assertTrue(
                    torch.equal(expected.view(torch.int16), actual.view(torch.int16))
                )


if __name__ == "__main__":
    unittest.main()
