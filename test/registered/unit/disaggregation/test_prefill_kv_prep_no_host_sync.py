"""Prefill hands off CP and staged KV pages and MiniMax rows without waiting
on the scheduler stream, even with two forwards of one request in flight.
"""

import unittest
from array import array
from contextlib import contextmanager
from types import SimpleNamespace

import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVSender
from sglang.srt.disaggregation.nixl.conn import NixlKVSender
from sglang.srt.disaggregation.prefill import (
    SchedulerDisaggregationPrefillMixin,
    _prefetch_last_send_indices,
)
from sglang.srt.disaggregation.utils import TransferBackend
from sglang.srt.managers.req import Req
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.utils.device import is_pin_memory_available
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=12, stage="base-b", runner_config="1-gpu-small")


@contextmanager
def _sync_debug():
    previous = torch.cuda.get_sync_debug_mode()
    torch.cuda.set_sync_debug_mode("error")
    try:
        yield
    finally:
        torch.cuda.set_sync_debug_mode(previous)


def _make_send(slots, sender_cls, staging):
    chunks = []

    def enqueue(room, pages, index_slice, last, *, aux_index, **kwargs):
        chunks.append(
            TransferKVChunk(room, pages, index_slice, last, aux_index, **kwargs)
        )

    manager = SimpleNamespace(
        kv_args=SimpleNamespace(
            state_types=[StateType.MINIMAX_INDEX_K],
            state_sub_pools=[None],
            state_item_lens=[[4]],
        ),
        sender_trace_module=None,
        deferred_bootstrap=None,
        update_status=lambda room, status: None,
        kv_shard_size=1,
        enable_all_cp_ranks_for_transfer=not staging,
        attn_cp_rank=1 if not staging else 0,
        attn_cp_size=2 if not staging else 1,
        is_dummy_cp_rank=False,
        prepare_send_state_indices=lambda rows: rows,
        add_transfer_request=enqueue,
    )
    sender = sender_cls(manager, "127.0.0.1:8998", 1)
    sender.init(num_kv_indices=6, aux_index=0)
    req = Req(
        rid="chunked",
        origin_input_text="",
        origin_input_ids=array("q", range(26)),
        sampling_params=SamplingParams(),
        bootstrap_host="127.0.0.1",
    )
    req.kv.req_pool_idx = 0
    req.start_send_idx = req.disagg_decode_prefix_len = 4
    req.disagg_kv_sender = sender
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.device_module = torch.cuda
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.transfer_backend = (
        TransferBackend.NIXL if sender_cls is NixlKVSender else TransferBackend.MOONCAKE
    )
    scheduler.enable_staging = staging
    scheduler.tree_cache = SimpleNamespace(supports_prefix_sharing=lambda: False)
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=4, storage=None, translate_kv_indices_for_transfer=lambda ids: ids
    )
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=slots)
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(kv_manager=manager)
    scheduler.disagg_metadata_buffers = SimpleNamespace(set_buf=lambda req: None)
    scheduler.kv_checksum_computer = None

    batch = SimpleNamespace(reqs=[req])

    def send():
        for end in (24, 26):
            req.extend_end = end
            _prefetch_last_send_indices(scheduler, batch)
        first, final = req.disagg_send_prefetch
        scheduler._send_kv(req, end_idx=24)
        scheduler._send_kv(req, end_idx=26)
        return chunks, first.event, final.event

    return send


@unittest.skipUnless(torch.cuda.is_available(), "sync detection needs CUDA")
class TestPrefillKVPrepNoHostSync(CustomTestCase):
    def test_chunked_minimax_with_cp_or_staging(self):
        with (
            get_context().override_server_args(
                chunked_prefill_size=8, enable_unified_memory=False
            ),
            torch.cuda.stream(torch.cuda.Stream()),
        ):
            # Page 10 is cached, pages 11..16 are new, page 16 is partial.
            slots = torch.arange(40, 66, dtype=torch.int32, device="cuda").view(1, -1)
            if not is_pin_memory_available(slots.device):
                self.skipTest("asynchronous D2H requires pinned memory")
            with _sync_debug(), self.assertRaisesRegex(RuntimeError, "synchroniz"):
                slots.cpu()

            for sender in (NixlKVSender, MooncakeKVSender):
                for staging in (False, True):
                    with self.subTest(sender=sender.__name__, staging=staging):
                        _make_send(slots, sender, staging)()
                        torch.cuda.synchronize()
                        send = _make_send(slots, sender, staging)
                        with _sync_debug():
                            chunks, first, final = send()
                        self._check_chunks(chunks, first, final, staging=staging)

    def _check_chunks(self, chunks, first, final, *, staging):
        # Rank 1 owns suffix pages 3..5. Staging cuts at two-page
        # boundaries relative to the decode prefix.
        spans = [(0, 2), (2, 4), (4, 6)] if staging else [(3, 5), (5, 6)]
        self.assertEqual(len(chunks), len(spans))
        self.assertIsNot(first, final)
        for chunk, (start, end) in zip(chunks, spans):
            self.assertEqual(chunk.index_slice, slice(start, end))
            self.assertIs(chunk.indices_event, final if end == 6 else first)
            chunk.indices_event.synchronize()
            pages = chunk.prefill_kv_indices
            self.assertTrue(pages.is_cpu and pages.is_pinned())
            self.assertEqual(pages.tolist(), list(range(11 + start, 11 + end)))
            if end != 6:
                self.assertIsNone(chunk.state_indices)
        (rows,) = chunks[-1].state_indices
        self.assertEqual(rows.tolist(), [11, 12, 13, 14, 15, 16])


if __name__ == "__main__":
    unittest.main()
