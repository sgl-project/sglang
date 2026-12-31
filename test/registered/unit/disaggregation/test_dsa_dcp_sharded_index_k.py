"""CPU byte-exact tests of the index-K a DCP1 prefill sends a token-sharded decode."""

import ctypes
import unittest
from types import MethodType, SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np

from sglang.srt.disaggregation import utils as disagg_utils
from sglang.srt.disaggregation.common import conn as common_conn
from sglang.srt.disaggregation.mooncake import conn as mooncake_conn
from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PAGE = 64
KEY = 128
SCALE = 4
PAGE_BYTES = PAGE * (KEY + SCALE)
TILE = dsa_utils.INDEXER_K_CACHE_PRESHUFFLE_TILE


def _write(buf, row, key, scale):
    """Store one token the way AITER's preshuffled page holds it."""
    page, slot = divmod(row, PAGE)
    for chunk in range(KEY // TILE):
        at = page * PAGE_BYTES + slot // TILE * TILE * KEY
        at += (chunk * TILE + slot % TILE) * TILE
        buf[at : at + TILE] = key[chunk * TILE : (chunk + 1) * TILE]
    at = page * PAGE_BYTES + PAGE * KEY + slot * SCALE
    buf[at : at + SCALE] = scale


class TestShardedIndexKTransfer(CustomTestCase):
    def _send(self, src, dst, src_rows, dst_rows, *, preshuffled=True):
        manager = SimpleNamespace(
            kv_args=SimpleNamespace(
                page_size=PAGE, dsa_index_k_token_bytes=(KEY, SCALE)
            )
        )
        index_k = mooncake_conn._DcpIndexK(
            src_ptrs=[src.ctypes.data],
            src_keys=[src.ctypes.data],
            dst_keys=[dst.ctypes.data],
            page_bytes=PAGE_BYTES,
        )
        with patch.object(
            dsa_utils, "aiter_can_use_preshuffle_paged_mqa", return_value=preshuffled
        ):
            copies = mooncake_conn.MooncakeKVManager._dsa_index_k_dcp_copies(
                manager, index_k, src_rows, dst_rows, None, 0
            )
        for copy in copies:
            width = copy.token_bytes
            for src_unit, dst_unit, count in copy.units.tolist():
                ctypes.memmove(
                    copy.dst + copy.dst_offset + dst_unit * width,
                    copy.src + copy.src_offset + src_unit * width,
                    count * width,
                )

    def test_every_rank_receives_its_own_tokens(self):
        rng = np.random.default_rng(0)
        for dcp_size in (2, 4, 8):
            for tokens in (1, 63, PAGE * dcp_size, 5 * PAGE * dcp_size + 37):
                keys = rng.integers(0, 256, (tokens, KEY), dtype=np.uint8)
                scales = rng.integers(0, 256, (tokens, SCALE), dtype=np.uint8)
                num_src = -(-tokens // PAGE)
                src_pages = rng.permutation(num_src + 3)[:num_src]
                src = np.zeros((num_src + 3) * PAGE_BYTES, np.uint8)
                src_rows = src_pages[np.arange(tokens) // PAGE] * PAGE
                src_rows = src_rows + np.arange(tokens) % PAGE
                for row, key, scale in zip(src_rows, keys, scales):
                    _write(src, row, key, scale)
                num_dst = -(-tokens // (PAGE * dcp_size))
                dst_pages = rng.permutation(num_dst + 2)[:num_dst]
                for rank in range(dcp_size):
                    with self.subTest(dcp_size=dcp_size, tokens=tokens, rank=rank):
                        owned = np.arange(rank, tokens, dcp_size)
                        local = owned // dcp_size
                        rows = dst_pages[local // PAGE] * PAGE + local % PAGE
                        dst = np.full((num_dst + 2) * PAGE_BYTES, 0xA5, np.uint8)
                        expected = dst.copy()
                        for row, token in zip(rows, owned):
                            _write(expected, row, keys[token], scales[token])
                        self._send(src, dst, src_rows[owned], rows)
                        np.testing.assert_array_equal(dst, expected)

    def test_moving_whole_keys_out_of_a_preshuffled_page_scrambles_them(self):
        # What a build that predates the tiled sender does, and why it is refused.
        tokens = 4 * PAGE
        rng = np.random.default_rng(1)
        keys = rng.integers(0, 256, (tokens, KEY), dtype=np.uint8)
        scales = rng.integers(0, 256, (tokens, SCALE), dtype=np.uint8)
        src = np.zeros(4 * PAGE_BYTES, np.uint8)
        for token in range(tokens):
            _write(src, token, keys[token], scales[token])
        owned = np.arange(1, tokens, 4)
        expected = np.zeros(PAGE_BYTES, np.uint8)
        for row, token in enumerate(owned):
            _write(expected, row, keys[token], scales[token])
        dst = np.zeros(PAGE_BYTES, np.uint8)
        self._send(src, dst, owned, owned // 4, preshuffled=False)
        self.assertFalse(np.array_equal(dst[: PAGE * KEY], expected[: PAGE * KEY]))
        np.testing.assert_array_equal(dst[PAGE * KEY :], expected[PAGE * KEY :])


class TestShardedIndexKLayoutGuard(CustomTestCase):
    def test_a_preshuffled_dsa_pool_states_its_layout(self):
        pool = MagicMock(spec=DSATokenToKVPool)
        for preshuffled, layout in (
            (True, disagg_utils.PRESHUFFLED_INDEX_K_LAYOUT),
            (False, None),
        ):
            with patch.object(
                dsa_utils,
                "aiter_can_use_preshuffle_paged_mqa",
                return_value=preshuffled,
            ):
                self.assertEqual(disagg_utils.get_pd_kv_layout(pool), layout)
                self.assertIsNone(disagg_utils.get_pd_kv_layout(object()))

    def _validate(self, *, sharded, decode, prefill):
        manager = SimpleNamespace(kv_layout=decode)
        with patch.object(common_conn, "dsa_shards_index_k", return_value=sharded):
            common_conn.CommonKVManager.validate_prefill_index_k_layout(
                manager, prefill
            )

    def test_only_a_sharded_decode_refuses_a_prefill_that_states_no_layout(self):
        layout = disagg_utils.PRESHUFFLED_INDEX_K_LAYOUT
        self._validate(sharded=True, decode=layout, prefill=layout)
        # A replicated or DCP1 decode takes whole pages, whatever they hold.
        self._validate(sharded=False, decode=layout, prefill=None)
        # Kimi-K3.1 on CUDA shards index-K too, in pages that hold whole keys.
        self._validate(sharded=True, decode=None, prefill=None)
        with self.assertRaisesRegex(ValueError, "index-K layout mismatch"):
            self._validate(sharded=True, decode=layout, prefill=None)

    def test_the_mismatch_fails_the_room_and_not_the_decode(self):
        addr = "prefill:8998"
        failures, statuses = {}, {}
        manager = SimpleNamespace(
            kv_layout=disagg_utils.PRESHUFFLED_INDEX_K_LAYOUT,
            exchange_aux_item_lens=False,
            defer_decode_allocation=False,
            prefill_info_table={
                addr: SimpleNamespace(
                    decode_allocation_policy="early", aux_item_lens=None, kv_layout=None
                )
            },
            record_failure=failures.__setitem__,
            update_status=statuses.__setitem__,
        )
        # The two checks init runs over the prefill's advertised layout.
        for name in ("validate_prefill_aux_buffers", "validate_prefill_index_k_layout"):
            setattr(
                manager,
                name,
                MethodType(getattr(common_conn.CommonKVManager, name), manager),
            )
        receiver = SimpleNamespace(
            kv_mgr=manager, bootstrap_addr=addr, bootstrap_room=7, conclude_state=None
        )
        with (
            patch.object(common_conn, "dsa_shards_index_k", return_value=True),
            patch.object(
                common_conn,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_decode_allocation_policy="early"
                ),
            ),
        ):
            common_conn.CommonKVReceiver.init(receiver, 0)
        self.assertEqual(receiver.conclude_state, common_conn.KVPoll.Failed)
        self.assertEqual(statuses, {7: common_conn.KVPoll.Failed})
        self.assertIn("index-K layout mismatch", failures[7])


if __name__ == "__main__":
    unittest.main()
