import unittest
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.arg_groups.speculative_hook import _resolve_dspark_draft_kv_tail_ring
from sglang.srt.disaggregation.base.conn import KVTransferMetric, StateType
from sglang.srt.disaggregation.common.conn import (
    CommonKVManager,
    CommonKVSender,
    check_deferred_allocation_state_types,
)
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.environ import envs
from sglang.srt.platforms import current_platform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_draft_ring import (
    draft_kv_ring_paged_rows_per_req,
    draft_kv_ring_pool_rows,
)
from sglang.srt.speculative.dspark_components.dspark_draft_tail_ring import (
    DSparkDraftTailRing,
    DSparkDraftTailSender,
    draft_kv_tail_ring_unsupported_reason,
    draft_tail_floor,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE = 128
WINDOW_LEFT = 4095
BLOCK = 8
REQ_ROWS = 6
MHA_DRAFT = {
    "num_hidden_layers": 5,
    "layer_types": ["sliding_attention"] * 5,
    "sliding_window": 4096,
}


def _pool():
    return SimpleNamespace(page_size=PAGE, maybe_get_custom_mem_pool=lambda: None)


def _ring(context_cap=0) -> DSparkDraftTailRing:
    return DSparkDraftTailRing(
        context_cap=context_cap,
        rows_per_req=draft_kv_ring_paged_rows_per_req(
            window_left=WINDOW_LEFT, block_size=BLOCK, page_size=PAGE
        ),
        dcp_size=1,
        req_to_token_rows=REQ_ROWS,
        device=torch.device("cpu"),
        window_left=WINDOW_LEFT,
        dcp_rank=0,
        pool=_pool(),
        page_size=PAGE,
    )


def _reason(**overrides):
    kwargs = dict(
        draft_backend="trtllm_mha",
        disaggregation_mode="decode",
        disaggregation_enable_kv_checksum=False,
        disaggregation_transfer_backend="mooncake",
        disaggregation_decode_host_receive_threshold=1.0,
        enable_unified_memory=False,
        attn_tp_size=1,
        attn_cp_size=1,
        dcp_size=1,
        pp_size=1,
        draft_window_size=None,
        is_cuda=True,
    )
    kwargs.update(overrides)
    draft = kwargs.pop("draft", MHA_DRAFT)
    return draft_kv_tail_ring_unsupported_reason(
        lambda: SimpleNamespace(**draft, to_dict=lambda: draft), **kwargs
    )


def _hf_config(draft=MHA_DRAFT):
    return SimpleNamespace(**draft, to_dict=lambda: draft)


def _dspark_args(**overrides) -> ServerArgs:
    kwargs = dict(
        model_path="dummy",
        speculative_algorithm="DSPARK",
        speculative_draft_model_path="draft",
        speculative_num_draft_tokens=8,
        disaggregation_mode="decode",
        disaggregation_transfer_backend="mooncake",
    )
    kwargs.update(overrides)
    return ServerArgs(**kwargs)


def _resolve_tail_ring(args: ServerArgs, draft_hf_config) -> bool:
    """Runs the launch check with the switch on; the draft checkpoint's raw
    config is ``draft_hf_config``."""
    with (
        envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True),
        patch("sglang.srt.hf_transformers.get_config", return_value=draft_hf_config),
        patch.object(current_platform, "is_cuda", return_value=True),
    ):
        _resolve_dspark_draft_kv_tail_ring(args)
    return bool(resolution_result(args, "speculative_dflash_draft_kv_ring"))


class _Sender(CommonKVSender):
    def poll(self):
        raise NotImplementedError

    def failure_exception(self):
        raise NotImplementedError


class TestDSparkDraftKVTailRing(CustomTestCase):
    def test_transfer_metric_counts_ring_rows_at_their_own_size(self):
        mgr = CommonKVManager.__new__(CommonKVManager)
        mgr.kv_item_lens_sum = 100
        mgr.state_item_lens_sum = 7  # the other states
        mgr.draft_ring_state_index = 1
        mgr.draft_ring_row_bytes = 1000
        mgr._kv_replica_factor = 1
        sender = _Sender.__new__(_Sender)
        sender._transfer_metric = KVTransferMetric()
        sender._transfer_num_kv_indices = 0
        sender._transfer_num_state_indices = 0
        sender.kv_mgr = mgr
        sender._record_transfer_indices(
            np.arange(10, dtype=np.int32),
            [np.arange(10, dtype=np.int32), np.arange(3, dtype=np.int32), None],
        )
        self.assertEqual(
            sender.get_transfer_metric().transfer_total_bytes,
            10 * 100 + 10 * 7 + 3 * 1000,
        )

    def test_floor(self):
        self.assertEqual(draft_tail_floor(100, WINDOW_LEFT, PAGE), 0)
        self.assertEqual(draft_tail_floor(4096 + 127, WINDOW_LEFT, PAGE), 0)
        self.assertEqual(draft_tail_floor(4096 + 128, WINDOW_LEFT, PAGE), 128)
        self.assertEqual(
            draft_tail_floor(150000, WINDOW_LEFT, PAGE), (150000 - 4096) // PAGE * PAGE
        )
        self.assertEqual(draft_tail_floor(150000, WINDOW_LEFT, PAGE, 512), 149376)
        self.assertEqual(draft_tail_floor(300, WINDOW_LEFT, PAGE, 512), 0)

    def test_decode_pages_hold_the_ring_locs_of_the_window(self):
        ring = _ring()
        for req, seq_len in ((0, 5), (2, 4096), (3, 4097), (5, 123457)):
            pages = ring.transfer_rows(req, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT, PAGE)
            self.assertEqual(int(ring.min_pos[req]), floor)
            self.assertEqual(pages.dtype, np.int32)
            self.assertEqual(len(pages), -(-(seq_len - floor) // PAGE))
            self.assertLessEqual(len(pages), ring.pages_per_req - 1)
            # Page j of the transfer is where the ring keeps positions
            # floor + j * PAGE ...: the rows the draft reads them from.
            positions = torch.arange(floor, seq_len)
            want = ring.locs(torch.full_like(positions, req), positions)
            got = (
                torch.from_numpy(pages).to(torch.int64)[(positions - floor) // PAGE]
                * PAGE
                + (positions - floor) % PAGE
            )
            self.assertTrue(torch.equal(got, want))
            # The rows a later draft block writes do not alias a key its window
            # still reads.
            block = torch.arange(seq_len, seq_len + BLOCK)
            block_rows = ring.locs(torch.full_like(block, req), block)
            read_from = max(floor, seq_len + BLOCK - (WINDOW_LEFT + 1))
            still_read = want[read_from - floor :]
            self.assertFalse(set(block_rows.tolist()) & set(still_read.tolist()))

    def test_window_rows_equal_locs_and_are_shared_within_a_step(self):
        ring = _ring()
        ring.transfer_rows(1, 5000)
        ring.transfer_rows(3, 123457)
        ring.reset_floor(4, 77)
        reqs = torch.tensor([3, 1, 4, 0])
        starts = torch.tensor([123457, 5000, 77, 9])
        for step in range(0, 9000, 1777):
            positions_2d = (starts + step)[:, None] + torch.arange(BLOCK)[None, :]
            rows = ring.window_rows(reqs, positions_2d)
            want = ring.locs(reqs.repeat_interleave(BLOCK), positions_2d.reshape(-1))
            self.assertTrue(torch.equal(rows.reshape(-1), want))
            self.assertIs(ring.window_rows(reqs, positions_2d), rows)
        # A padded batch: more request indices than window rows.
        positions_2d = starts[:2, None] + torch.arange(BLOCK)[None, :]
        self.assertEqual(ring.window_rows(reqs, positions_2d).shape, (2, BLOCK))

    def test_pages_fit_the_pool(self):
        ring = _ring()
        pool_rows = draft_kv_ring_pool_rows(
            req_to_token_rows=REQ_ROWS, rows_per_req=ring.rows_per_req, page_size=PAGE
        )
        pages = ring.transfer_rows(REQ_ROWS - 1, 99999)
        self.assertLessEqual((int(pages.max()) + 1) * PAGE, pool_rows)

    def test_prefill_pages_pair_with_decode_pages(self):
        req_to_token = torch.arange(PAGE, PAGE + 3 * 200064, dtype=torch.int32).view(
            3, -1
        )
        sender = DSparkDraftTailSender(pool=_pool(), window_left=WINDOW_LEFT)
        ring = _ring()
        for seq_len in (7, 4096, 150001):
            src = sender.target_rows(req_to_token, 1, seq_len).numpy()
            dst = ring.transfer_rows(4, seq_len)
            floor = draft_tail_floor(seq_len, WINDOW_LEFT, PAGE)
            want = (req_to_token[1, floor:seq_len:PAGE] // PAGE).numpy()
            self.assertTrue(np.array_equal(src, want))
            a, b = draft_kv_ring_row_pairs(src, dst)
            self.assertEqual(len(a), len(dst))
            self.assertEqual(len(b), len(dst))

    def test_context_cap(self):
        ring = _ring(context_cap=512)
        pages = ring.transfer_rows(1, 10000)
        self.assertEqual(int(ring.min_pos[1]), (10000 - 512) // PAGE * PAGE)
        self.assertEqual(len(pages), 5)

    def test_both_sides_register_one_item_per_page(self):
        pool = _pool()
        infos = ([10, 20], [1 << 20, 1 << 20], [PAGE * 512] * 2)
        pool.get_contiguous_buf_infos = lambda: infos
        sender = DSparkDraftTailSender(pool=pool, window_left=WINDOW_LEFT)
        self.assertEqual(sender.ring_buf_infos(), infos)
        self.assertEqual(sender.floor_buf_infos(), ([], [], []))
        self.assertTrue(sender.paged)
        ring = _ring()
        ring.pool = pool
        self.assertEqual(ring.ring_buf_infos(), infos)
        self.assertEqual(ring.floor_buf_infos(), ([], [], []))

    def test_unsupported_reasons(self):
        self.assertIsNone(_reason())
        self.assertIsNone(_reason(disaggregation_mode="prefill"))
        self.assertIn("PD", _reason(disaggregation_mode="null"))
        self.assertIn("nixl", _reason(disaggregation_transfer_backend="nixl"))
        self.assertIn("trtllm_mha", _reason(draft_backend="fa4"))
        self.assertIn("attention TP 1", _reason(attn_tp_size=2))
        self.assertIn("attention TP 1", _reason(dcp_size=2))
        self.assertIn("unified", _reason(enable_unified_memory=True))
        for mode in ("prefill", "decode"):
            self.assertIn(
                "kv-checksum",
                _reason(
                    disaggregation_mode=mode, disaggregation_enable_kv_checksum=True
                ),
            )
        self.assertIn(
            "sliding_attention",
            _reason(draft={**MHA_DRAFT, "layer_types": ["full_attention"] * 5}),
        )

    def test_launch_check_uses_the_backend_the_draft_worker_runs(self):
        # No draft override: the draft worker runs the target's backend.
        self.assertTrue(
            _resolve_tail_ring(
                _dspark_args(attention_backend="trtllm_mha"), _hf_config()
            )
        )
        self.assertTrue(
            _resolve_tail_ring(
                _dspark_args(
                    attention_backend="fa3",
                    speculative_draft_attention_backend="trtllm_mha",
                ),
                _hf_config(),
            )
        )
        with self.assertRaisesRegex(ValueError, "'fa3' is not trtllm_mha"):
            _resolve_tail_ring(_dspark_args(attention_backend="fa3"), _hf_config())

    def test_launch_check_refuses_the_kv_checksum(self):
        with self.assertRaisesRegex(ValueError, "kv-checksum"):
            _resolve_tail_ring(
                _dspark_args(
                    attention_backend="trtllm_mha",
                    disaggregation_enable_kv_checksum=True,
                ),
                _hf_config(),
            )

    def test_ragged_commit_reuses_the_draft_blocks_ring_rows(self):
        ring = _ring()
        ring.transfer_rows(1, 5000)
        ring.transfer_rows(3, 123457)
        reqs = torch.tensor([3, 1])
        seq_lens = torch.tensor([123457, 5000])
        positions_2d = seq_lens[:, None] + torch.arange(BLOCK)[None, :]
        # The draft block of the step asks for the window first.
        draft_rows = ring.window_rows(reqs, positions_2d)

        injector = TargetHiddenKvInjector.__new__(TargetHiddenKvInjector)
        injector.draft_kv_ring = ring
        injector.verify_num_draft_tokens = BLOCK
        injector._block_pos_offsets = torch.arange(BLOCK)
        injector.draft_model_runner = SimpleNamespace(token_to_kv_pool=object())
        written = {}
        injector.inject_target_hidden = lambda **kw: written.update(kw)
        injector.inject_ragged(
            batch=SimpleNamespace(seq_lens=seq_lens, req_pool_indices=reqs),
            layout=None,
            hidden_strided=torch.zeros(2 * BLOCK, 4),
            commit_lens=torch.tensor([3, BLOCK]),
            bs=2,
            iteration_ids=None,
            verify_positions_2d=positions_2d,
        )
        # The commit reads the cached rows: same storage, no recompute.
        self.assertEqual(written["cache_loc"].data_ptr(), draft_rows.data_ptr())
        self.assertTrue(torch.equal(written["cache_loc"], draft_rows.reshape(-1)))
        self.assertTrue(torch.equal(written["positions"], positions_2d.reshape(-1)))
        self.assertIsNone(written["iteration_ids"])

    def test_deferred_allocation_accepts_the_ring_only_with_the_switch(self):
        states = [StateType.DSA, StateType.DRAFT_RING, StateType.REQUEST_ROW]
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(False):
            with self.assertRaises(ValueError):
                check_deferred_allocation_state_types(states)
        with envs.SGLANG_DSPARK_DRAFT_KV_TAIL_RING.override(True):
            check_deferred_allocation_state_types(states)
            with self.assertRaises(ValueError):
                check_deferred_allocation_state_types(states + [StateType.SWA])


if __name__ == "__main__":
    unittest.main()
