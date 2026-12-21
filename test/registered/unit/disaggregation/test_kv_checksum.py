"""Tests for KV checksum integration in PD disaggregation."""

import ctypes
import random
import re
import unittest
import zlib
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch._subclasses.fake_tensor import FakeTensor, FakeTensorMode

from sglang.kernels.ops.memory.adler32 import (
    _check_item_args,
    adler32_items_checksum,
    adler32_strided_checksum,
)
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.checksum import (
    KvChecksumComputer,
    _ItemTable,
    _pieces,
    is_health_check_req,
    page_indices_for_request,
    state_entry_rows,
)
from sglang.srt.disaggregation.common.utils import contiguous_runs
from sglang.srt.disaggregation.decode import (
    DecodePreallocQueue,
    DecodeRequest,
    DecodeTransferQueue,
    SchedulerDisaggregationDecodeMixin,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import (
    MetadataBuffers,
    TransferBackend,
    build_dsa_tail_transfer_blocks,
    kv_layout_signature,
)
from sglang.srt.environ import envs
from sglang.srt.managers.req_types import FINISH_ABORT
from sglang.srt.managers.scheduler_components.request_list import (
    KeyedReqList,
    ListKind,
)
from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.scheduler_test_utils import FakeReq, release_only_retirer

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")


def _ref_strided_adler32(tensors, indices, strides) -> int:
    parts = []
    for tensor, idx, stride in zip(tensors, indices, strides):
        raw = tensor.cpu().contiguous().flatten().view(torch.uint8)
        for i in idx.cpu().tolist():
            parts.append(raw[i * stride : (i + 1) * stride].numpy().tobytes())
    return zlib.adler32(b"".join(parts))


def _make_buf(size=4, *, kv_checksum_enabled=True, output_dsa_topk_indices_dim=0):
    return MetadataBuffers(
        size=size,
        hidden_size=16,
        hidden_states_dtype=torch.float32,
        max_sampling_mask_tokens=128,
        output_dsa_topk_indices_dim=output_dsa_topk_indices_dim,
        kv_checksum_enabled=kv_checksum_enabled,
    )


class TestMetadataBuffers(unittest.TestCase):
    def test_extends_aux_with_kv_checksum(self):
        for sampling_mask in (False, True):
            for seed_dim in (0, 32):
                with (
                    self.subTest(sampling_mask=sampling_mask, seed_dim=seed_dim),
                    envs.SGLANG_ENABLE_DISAGG_SAMPLING_MASK.override(sampling_mask),
                ):
                    buf = _make_buf(size=8, output_dsa_topk_indices_dim=seed_dim)
                    disabled = _make_buf(
                        size=8,
                        kv_checksum_enabled=False,
                        output_dsa_topk_indices_dim=seed_dim,
                    )
                    ptrs, data_lens, item_lens = buf.get_buf_infos()
                    base_ptrs, base_data_lens, base_item_lens = disabled.get_buf_infos()
                    self.assertEqual(len(ptrs), len(base_ptrs) + 1)
                    self.assertEqual(data_lens[:-1], base_data_lens)
                    self.assertEqual(item_lens[:-1], base_item_lens)
                    self.assertEqual(ptrs[-1], buf.kv_checksum.data_ptr())
                    self.assertEqual(data_lens[-1], buf.kv_checksum.nbytes)
                    self.assertEqual(item_lens[-1], buf.kv_checksum[0].nbytes)
                    self.assertEqual(item_lens[-1], item_lens[-2])
                    self.assertEqual(len(buf.get_buf(2)), len(disabled.get_buf(2)))

    def test_set_get_kv_checksum_roundtrip(self):
        buf = _make_buf()
        buf.set_kv_checksum(SimpleNamespace(metadata_buffer_index=1), 0xDEADBEEF, 0xAB)
        self.assertEqual(buf.get_kv_checksum(1), (0xDEADBEEF, 0xAB))
        # An untouched row reads as "no digest".
        self.assertEqual(buf.get_kv_checksum(0), (0, 0))

    def test_clear_slot_resets_what_the_next_owner_reads(self):
        buf = _make_buf()
        buf.set_kv_checksum(SimpleNamespace(metadata_buffer_index=1), 0xDEADBEEF, 0xAB)
        buf.bootstrap_room[1, 0] = 42
        buf.clear_slot(1)
        self.assertEqual(buf.get_kv_checksum(1), (0, 0))
        self.assertEqual(int(buf.bootstrap_room[1, 0]), 0)
        _make_buf(kv_checksum_enabled=False).clear_slot(1)


class TestKvLayoutSignature(unittest.TestCase):
    def test_tracks_layout_and_is_never_zero(self):
        def make(**kw):
            base = dict(
                page_size=1,
                kv_cache_dtype_str="bf16",
                kv_layout=None,
                swa_kv_cache_layout=None,
                state_types=[StateType.SWA],
                kv_item_lens=[64, 64],
                state_item_lens=[[32]],
            )
            base.update(kw)
            return kv_layout_signature(SimpleNamespace(**base))

        same = make()
        self.assertNotEqual(same, 0)
        self.assertEqual(same, make())
        # A different TP width shows up as different per-page item lengths.
        self.assertNotEqual(same, make(kv_item_lens=[32, 32]))
        # A layer-sharded or PP prefill owns fewer buffers.
        self.assertNotEqual(same, make(kv_item_lens=[64]))
        self.assertNotEqual(same, make(page_size=16))
        self.assertNotEqual(same, make(state_item_lens=[[16]]))
        # Same byte sizes, other bytes: another dtype of the same width, or
        # another page layout of the same pool.
        self.assertNotEqual(same, make(kv_cache_dtype_str="fp16"))
        self.assertNotEqual(same, make(kv_layout="bucketed"))
        self.assertNotEqual(same, make(state_types=[StateType.DSA]))
        # A prefill keeping a longer window tail than its decode, a pairing
        # the PD bootstrap accepts, digests more pages of that window.
        tails = make(state_window_tails=[128])
        self.assertEqual(tails, make(state_window_tails=[128]))
        self.assertNotEqual(tails, make(state_window_tails=[192]))


class TestKvChecksumComputerConfig(unittest.TestCase):
    def test_flattens_nested_state_descriptor_components(self):
        computer = KvChecksumComputer(
            torch.device("cpu"),
            kv_data_ptrs=[11, 22],
            kv_item_lens=[33, 44],
            state_data_ptrs=[[55, 66], [77]],
            state_item_lens=[[88, 99], [111]],
        )

        self.assertEqual(computer._state_entries, [([55, 66], [88, 99]), ([77], [111])])

    def test_leaves_out_the_dflash_draft_kv_ring_and_corrector_window(self):
        kv_args = SimpleNamespace(
            kv_data_ptrs=[11],
            kv_item_lens=[33],
            state_types=[StateType.MAMBA, StateType.DRAFT_RING, StateType.REQUEST_ROW],
            state_data_ptrs=[[55, 66], [77, 78], [79]],
            state_item_lens=[[88, 99], [111, 112], [4]],
        )
        computer = KvChecksumComputer.for_kv_args(kv_args, torch.device("cpu"))
        self.assertEqual(computer._state_entries, [([55, 66], [88, 99])])
        # It still takes one payload per registered entry, reading the first.
        self.assertEqual((computer._entry_positions, computer._num_payloads), ([0], 3))

        kv_args.state_types = [StateType.MAMBA, StateType.REQUEST_ROW]
        kv_args.state_data_ptrs = [[55, 66], [79]]
        kv_args.state_item_lens = [[88, 99], [4]]
        computer = KvChecksumComputer.for_kv_args(kv_args, torch.device("cpu"))
        self.assertEqual(computer._state_entries, [([55, 66], [88, 99]), ([79], [4])])

        kv_args.state_types = [
            StateType.MAMBA,
            StateType.CORRECTOR_RING,
            StateType.REQUEST_ROW,
            StateType.DRAFT_RING,
            StateType.REQUEST_ROW,
        ]
        kv_args.state_data_ptrs = [[55, 66], [70], [71], [77, 78], [79]]
        kv_args.state_item_lens = [[88, 99], [512], [4], [111, 112], [4]]
        computer = KvChecksumComputer.for_kv_args(kv_args, torch.device("cpu"))
        self.assertEqual(computer._state_entries, [([55, 66], [88, 99])])
        self.assertEqual((computer._entry_positions, computer._num_payloads), ([0], 5))


class TestKvChecksumStateIndices(unittest.TestCase):
    def test_checksum_translates_only_the_transferred_kv_suffix(self):
        for pages in ([0, 7, 3, 2], [0, 2, 9, 4]):
            with self.subTest(pages=pages):

                def translate(ids):
                    return torch.tensor(pages)[ids // 4] * 4 + ids % 4

                scheduler = SimpleNamespace(
                    token_to_kv_pool_allocator=SimpleNamespace(
                        page_size=4,
                        translate_kv_indices_for_transfer=translate,
                    ),
                    req_to_token_pool=SimpleNamespace(
                        req_to_token=torch.arange(16).reshape(1, -1)
                    ),
                )
                req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=0))
                result = page_indices_for_request(
                    scheduler, req, end_idx=11, start_idx=4
                )
                self.assertEqual(result.tolist(), pages[1:3])


# Rows of each registered state entry, on both peers.
_E2E_ROWS = 8
_E2E_PAGES = 40
_E2E_PAGE = 2
# DSA tail ring: 4-token compression groups, one speculative slot.
_E2E_GROUP, _E2E_TAIL = 4, 5
# (state type, item lens): Mamba conv and temporal state, QSA pending ring row,
# QSA compressed pages (K and RoPE), a DSA tail ring row (K and score) and a
# request row.
_E2E_ENTRIES = [
    (StateType.MAMBA, [96, 160]),
    (StateType.QSA_PENDING, [256]),
    (StateType.QSA_COMPRESSED, [64, 32]),
    (StateType.DSA_TAIL, [48 * _E2E_TAIL, 16 * _E2E_TAIL]),
    (StateType.REQUEST_ROW, [8]),
]
_E2E_KV_LENS = [128, 128]


class _Peer:
    """One side's device buffers, request row and Mamba slot."""

    def __init__(self, gen, *, req_row, mamba_slot, pages):
        def buffers(lens, rows):
            return [
                torch.randint(
                    0, 256, (rows * n,), dtype=torch.uint8, generator=gen
                ).cuda()
                for n in lens
            ]

        self.kv = buffers(_E2E_KV_LENS, _E2E_PAGES)
        self.state = [
            buffers(lens, _E2E_PAGES if t == StateType.QSA_COMPRESSED else _E2E_ROWS)
            for t, lens in _E2E_ENTRIES
        ]
        self.kv_args = SimpleNamespace(
            kv_data_ptrs=[t.data_ptr() for t in self.kv],
            kv_item_lens=_E2E_KV_LENS,
            state_types=[t for t, _ in _E2E_ENTRIES],
            state_sub_pools=[None] * len(_E2E_ENTRIES),
            state_data_ptrs=[[t.data_ptr() for t in entry] for entry in self.state],
            state_item_lens=[lens for _, lens in _E2E_ENTRIES],
        )
        req_to_token = torch.zeros((_E2E_ROWS, 64), dtype=torch.int64)
        tokens = torch.tensor(pages)[:, None] * _E2E_PAGE + torch.arange(_E2E_PAGE)
        req_to_token[req_row, : tokens.numel()] = tokens.reshape(-1)
        mapping = torch.zeros((_E2E_ROWS, 1), dtype=torch.int64)
        mapping[req_row] = mamba_slot
        self.kvcache = SimpleNamespace(
            page_size=_E2E_PAGE,
            kpool_use_compress=True,
            index_kpool=_E2E_GROUP,
            tail_extra_slots=_E2E_TAIL - _E2E_GROUP,
        )
        self.allocator = SimpleNamespace(
            page_size=_E2E_PAGE,
            state_ids=lambda sub_pool: SimpleNamespace(ids=lambda idx: idx),
            get_kvcache=lambda: self.kvcache,
            translate_kv_indices_for_transfer=lambda ids: ids,
            storage=None,
        )
        self.req_to_token_pool = SimpleNamespace(
            req_to_token=req_to_token.cuda(),
            state_sub_pool="mamba",
            req_index_to_mamba_index_mapping=mapping,
        )
        self.req_row = req_row
        self.computer = KvChecksumComputer.for_kv_args(
            self.kv_args, torch.device("cuda")
        )


def _publishing_queue(peer, sent):
    """A decode queue running the real `_publish_destination` and
    `state_transfer_payloads` over peer's pools; the metadata send records the
    state payloads it would ship."""
    queue = object.__new__(DecodePreallocQueue)
    queue.req_to_token_pool = peer.req_to_token_pool
    queue.token_to_kv_pool_allocator = peer.allocator
    queue.token_to_kv_pool = peer.kvcache
    queue.draft_token_to_kv_pool = None
    queue.scheduler = SimpleNamespace(enable_hisparse=False)
    queue.transfer_queue = SimpleNamespace(enable_staging=False)
    queue.kv_manager = SimpleNamespace(
        kv_args=peer.kv_args, should_verify_kv_checksum=lambda bootstrap_addr: True
    )
    queue.kv_checksum_mismatch_injector = random.Random(0)
    queue._send_kv_metadata = lambda decode_req, kv, page_size, states, **kw: (
        sent.append(states)
    )
    return queue


def _flat(payload):
    if isinstance(payload, list):
        return np.concatenate([np.asarray(part).reshape(-1) for part in payload])
    return np.asarray(payload).reshape(-1)


def _transfer_ranges(state_type, item_len, src, dst):
    """(source offset, destination offset, bytes) the transfer copies for one
    buffer of an entry, from the two peers' payloads, as the transfer builds them."""
    if state_type == StateType.DSA_TAIL:
        return build_dsa_tail_transfer_blocks([0], [item_len], [0], src, dst)
    if state_type == StateType.MAMBA:
        (s,), (d,) = _flat(src), _flat(dst)
        return [(int(s) * item_len, int(d) * item_len, item_len)]
    starts_s, starts_d, lengths = contiguous_runs(_flat(src), _flat(dst))
    return [
        (int(a) * item_len, int(b) * item_len, int(n) * item_len)
        for a, b, n in zip(starts_s, starts_d, lengths)
    ]


def _move(src_bufs, dst_bufs, item_lens, state_type, src, dst) -> bytes:
    """Copy what the transfer copies; return the bytes it moved, buffer by buffer."""
    moved = []
    for src_buf, dst_buf, item_len in zip(src_bufs, dst_bufs, item_lens):
        for s, d, n in _transfer_ranges(state_type, item_len, src, dst):
            dst_buf[d : d + n] = src_buf[s : s + n]
            moved.append(src_buf[s : s + n].cpu().numpy().tobytes())
    return b"".join(moved)


class TestChecksumDigestsTheBytesTheTransferMoves(unittest.TestCase):
    """BUG REGRESSION. Prefill digests the state payloads its last send ships,
    decode those its publish ships, so both digest exactly the bytes the
    transfer copies: a DSA tail's live slots (not its descriptor read as rows),
    and Mamba and each QSA entry at its own rows, on peers holding them in
    different rows."""

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        gen = torch.Generator().manual_seed(7)
        self.prefill = _Peer(gen, req_row=1, mamba_slot=5, pages=list(range(3, 17)))
        self.decode = _Peer(
            gen, req_row=6, mamba_slot=2, pages=[30 - p for p in range(14)]
        )

    def _handoff(self, seq_len, computers=True):
        """Prefill's last send and decode's publish of one request; returns
        the prefill scheduler, the decode request and both payload lists."""
        prefill, decode = self.prefill, self.decode
        src_req = SimpleNamespace(
            rid="r",
            bootstrap_host="10.0.0.1",
            kv=SimpleNamespace(req_pool_idx=prefill.req_row),
            origin_input_ids=list(range(seq_len)),
            extend_end=seq_len,
            disagg_decode_prefix_len=0,
        )
        sched = _FakePrefillScheduler(prefill.computer, peer=prefill)
        if not computers:
            sched.kv_checksum_computer = None
        src_req.start_send_idx = 0
        src_req.disagg_kv_sender = sched.sender
        with patch("sglang.srt.disaggregation.prefill.record_network_transfer"):
            sched._send_kv(src_req, seq_len)
        src = sched.sender.send.call_args.args[1]
        dst_req = FakeReq(
            rid="r",
            bootstrap_host="10.0.0.1",
            bootstrap_port=8998,
            bootstrap_room=1,
            kv=SimpleNamespace(req_pool_idx=decode.req_row, cache_protected_len=0),
            origin_input_ids=list(range(seq_len)),
            output_ids=[],
            expected_kv_checksum=0,
        )
        decode_req = object.__new__(DecodeRequest)
        decode_req.req = dst_req
        sent = []
        _publishing_queue(decode, sent)._publish_destination(
            decode_req,
            dst_kv_indices=torch.empty(0),
            prefix_len=0,
            total_prefix_len=0,
            fill_len=seq_len,
        )
        (dst,) = sent
        return sched, dst_req, src, dst

    def _transfer(self, seq_len, src, dst) -> bytes:
        prefill, decode = self.prefill, self.decode
        src_pages = _flat(sched_pages(prefill, seq_len))
        dst_pages = _flat(sched_pages(decode, seq_len))
        moved = _move(prefill.kv, decode.kv, _E2E_KV_LENS, None, src_pages, dst_pages)
        for i, (state_type, lens) in enumerate(_E2E_ENTRIES):
            moved += _move(
                prefill.state[i], decode.state[i], lens, state_type, src[i], dst[i]
            )
        return moved

    def _verify(self, dst_req, expected) -> bool:
        """The real `_verify_kv_checksums`; whether it found a mismatch."""
        return _verify_on(self.decode, dst_req, expected)

    def test_both_peers_digest_the_moved_bytes(self):
        # A wrapping partial tail, a partial tail and a full last group.
        for seq_len in (27, 25, 28):
            with self.subTest(seq_len=seq_len):
                self.setUp()
                sched, dst_req, src, dst = self._handoff(seq_len)
                if seq_len == 27:
                    self.assertEqual(src[3], [1, 4, 1, 0, 2, _E2E_TAIL])
                moved = self._transfer(seq_len, src, dst)
                (_, digest, signature), _ = (
                    sched.disagg_metadata_buffers.set_kv_checksum.call_args
                )
                self.assertEqual(signature, 0x1234)
                self.assertEqual(digest, zlib.adler32(moved))
                self.assertFalse(self._verify(dst_req, digest))

    def test_rows_the_transfer_does_not_move_are_not_digested(self):
        sched, dst_req, src, dst = self._handoff(27)
        self._transfer(27, src, dst)
        digest = sched.disagg_metadata_buffers.set_kv_checksum.call_args.args[1]
        decode = self.decode
        slot_bytes = _E2E_ENTRIES[3][1][0] // _E2E_TAIL
        # Live slots 4, 0 and 1 of the ring row; slots 2 and 3 are stale.
        stale = (decode.req_row * _E2E_TAIL + 2) * slot_bytes
        decode.state[3][0][stale : stale + 2 * slot_bytes] += 1
        # Another request's Mamba slot and pending ring row.
        decode.state[0][0][0] += 1
        decode.state[1][0][0] += 1
        self.assertFalse(self._verify(dst_req, digest))

    def test_a_corrupt_moved_byte_of_any_entry_is_caught(self):
        # (entry, buffer, byte offset of a moved byte), on the decode side.
        def targets(decode, dst):
            row = decode.req_row
            return {
                "kv": (decode.kv[1], 17 * _E2E_KV_LENS[1]),
                "mamba temporal": (decode.state[0][1], 2 * 160 + 159),
                "qsa pending": (decode.state[1][0], row * 256),
                "qsa compressed": (decode.state[2][1], int(_flat(dst[2])[5]) * 32),
                "dsa tail score": (decode.state[3][1], (row * _E2E_TAIL + 1) * 16 + 3),
                "request row": (decode.state[4][0], row * 8 + 7),
            }

        for name in targets(self.decode, [None, None, [0] * 6]):
            with self.subTest(entry=name):
                self.setUp()
                sched, dst_req, src, dst = self._handoff(27)
                self._transfer(27, src, dst)
                digest = sched.disagg_metadata_buffers.set_kv_checksum.call_args.args[1]
                buf, offset = targets(self.decode, dst)[name]
                buf[offset] += 1
                self.assertTrue(self._verify(dst_req, digest))

    def test_without_the_checksum_the_same_payloads_ship(self):
        _, on_req, on_src, on_dst = self._handoff(27)
        self.setUp()
        sched, off_req, off_src, off_dst = self._handoff(27, computers=False)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_not_called()
        for on, off in ((on_src, off_src), (on_dst, off_dst)):
            self.assertEqual(
                [_flat(p).tolist() for p in on], [_flat(p).tolist() for p in off]
            )


def _verify_on(peer, dst_req, expected) -> bool:
    """The real `_verify_kv_checksums` on peer's decode, its payloads rebuilt by
    the real `state_transfer_payloads`; whether it found a mismatch."""
    sched = _FakeScheduler(peer.computer, peer.req_to_token_pool.req_to_token)
    sched.token_to_kv_pool_allocator = peer.allocator
    sched.disagg_decode_prealloc_queue = _publishing_queue(peer, [])
    sched._handle_kv_checksum_mismatch = Mock()
    dst_req.expected_kv_checksum = expected
    with patch(
        "sglang.srt.disaggregation.decode.all_reduce_flags",
        lambda flags, group, op: flags,
    ):
        sched._verify_kv_checksums(Mock(reqs=[dst_req]))
    return sched._handle_kv_checksum_mismatch.called


_WINDOW = 6


class _WindowPeer:
    """One side of a paged sliding-window pool: KV pages, and a window
    sub-pool whose units hold the request's retained tail, elsewhere on each
    side."""

    def __init__(self, gen, *, req_row, pages, window_units):
        self.kv = [
            torch.randint(
                0, 256, (_E2E_PAGES * n,), dtype=torch.uint8, generator=gen
            ).cuda()
            for n in _E2E_KV_LENS
        ]
        self.window = [
            torch.randint(
                0, 256, (_E2E_PAGES * 96,), dtype=torch.uint8, generator=gen
            ).cuda()
        ]
        self.kv_args = SimpleNamespace(
            kv_data_ptrs=[t.data_ptr() for t in self.kv],
            kv_item_lens=_E2E_KV_LENS,
            state_types=[StateType.SWA],
            state_sub_pools=["window"],
            state_data_ptrs=[[self.window[0].data_ptr()]],
            state_item_lens=[[96]],
        )
        req_to_token = torch.zeros((_E2E_ROWS, 64), dtype=torch.int64)
        tokens = torch.tensor(pages)[:, None] * _E2E_PAGE + torch.arange(_E2E_PAGE)
        req_to_token[req_row, : tokens.numel()] = tokens.reshape(-1)
        self.window_units = torch.tensor(window_units)
        self.kvcache = SimpleNamespace(page_size=_E2E_PAGE)
        self.allocator = SimpleNamespace(
            page_size=_E2E_PAGE,
            get_kvcache=lambda: self.kvcache,
            translate_kv_indices_for_transfer=lambda ids: ids,
            storage=None,
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token.cuda())
        self.req_row = req_row
        self.computer = KvChecksumComputer.for_kv_args(
            self.kv_args, torch.device("cuda")
        )

    def resume_units(self, sub_pool, req, *, token_start, token_boundary):
        """The window pages of the retained tail, as the storage resumes them."""
        assert sub_pool == "window"
        start = max(token_start, token_boundary - _WINDOW)
        first, end = start // _E2E_PAGE, -(-token_boundary // _E2E_PAGE)
        return SimpleNamespace(unit_ids=self.window_units[first:end])


class TestHostReceivedWindowChecksum(unittest.TestCase):
    """BUG REGRESSION. A request received through the host pool is published
    by no device destination; decode verifies it from the rows its window and
    KV hold after the restore, rebuilt then, and must not crash on a paged
    sliding-window state entry."""

    def setUp(self):
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        gen = torch.Generator().manual_seed(11)
        self.prefill = _WindowPeer(
            gen, req_row=2, pages=list(range(3, 17)), window_units=list(range(20, 34))
        )
        self.decode = _WindowPeer(
            gen, req_row=5, pages=list(range(17, 31)), window_units=list(range(9, 23))
        )

    def test_a_host_received_window_request_verifies_from_its_rows(self):
        seq_len = 27
        prefill, decode = self.prefill, self.decode
        src_req = SimpleNamespace(
            rid="r",
            bootstrap_host="10.0.0.1",
            kv=SimpleNamespace(req_pool_idx=prefill.req_row),
            origin_input_ids=list(range(seq_len)),
            extend_end=seq_len,
            disagg_decode_prefix_len=0,
        )
        sched = _FakePrefillScheduler(prefill.computer, peer=prefill)
        src_req.start_send_idx = 0
        src_req.disagg_kv_sender = sched.sender
        with (
            patch("sglang.srt.disaggregation.prefill.record_network_transfer"),
            patch(
                "sglang.srt.disaggregation.prefill.kv_storage_of",
                lambda *args, **kwargs: prefill,
            ),
        ):
            sched._send_kv(src_req, seq_len)
        (src_window,) = sched.sender.send.call_args.args[1]
        digest = sched.disagg_metadata_buffers.set_kv_checksum.call_args.args[1]
        # The rows land in decode's KV pages and window units (through the
        # host pool, then the restore), and nothing is published.
        dst_req = FakeReq(
            rid="r",
            bootstrap_host="10.0.0.1",
            bootstrap_port=8998,
            bootstrap_room=1,
            kv=SimpleNamespace(req_pool_idx=decode.req_row, cache_protected_len=0),
            origin_input_ids=list(range(seq_len)),
            output_ids=[0],
        )
        dst_window = decode.resume_units(
            "window", dst_req, token_start=0, token_boundary=seq_len
        ).unit_ids
        moved = _move(
            prefill.kv,
            decode.kv,
            _E2E_KV_LENS,
            None,
            sched_pages(prefill, seq_len),
            sched_pages(decode, seq_len),
        ) + _move(
            prefill.window, decode.window, [96], StateType.SWA, src_window, dst_window
        )
        self.assertEqual(digest, zlib.adler32(moved))
        with patch(
            "sglang.srt.disaggregation.decode.kv_storage_of",
            lambda *args, **kwargs: decode,
        ):
            self.assertFalse(_verify_on(decode, dst_req, digest))
            decode.window[0][int(dst_window[-1]) * 96] += 1
            self.assertTrue(_verify_on(decode, dst_req, digest))


def sched_pages(peer, seq_len):
    """The KV pages a peer's row holds for the request, as the transfer names them."""
    scheduler = SimpleNamespace(
        token_to_kv_pool_allocator=peer.allocator,
        req_to_token_pool=peer.req_to_token_pool,
    )
    req = SimpleNamespace(kv=SimpleNamespace(req_pool_idx=peer.req_row))
    return page_indices_for_request(scheduler, req, seq_len).cpu()


class TestStateEntryRows(unittest.TestCase):
    """Each state type's payload as the rows the digest reads."""

    def test_row_payloads_name_whole_items_in_payload_order(self):
        cases = {
            StateType.MAMBA: ([np.array([5])], [5]),
            StateType.QSA_PENDING: (np.array([3], dtype=np.int32), [3]),
            StateType.QSA_COMPRESSED: (np.array([9, 2, 4]), [9, 2, 4]),
            StateType.SWA: (np.array([7, 8]), [7, 8]),
            StateType.BLOCK_SCALE_SWA: (np.array([7, 8]), [7, 8]),
            StateType.BLOCK_SCALE: (np.array([4, 5]), [4, 5]),
            StateType.KV_CANARY: (np.array([4, 5]), [4, 5]),
            StateType.KV_CANARY_SWA: (np.array([7, 8]), [7, 8]),
            StateType.DSA: (np.array([11, 3]), [11, 3]),
            StateType.MINIMAX_INDEX_K: (np.array([1]), [1]),
            StateType.MINIMAX_DENSE_KV: (np.array([1, 0]), [1, 0]),
            StateType.SWA_RING: (np.array([13, 14, 10], dtype=np.int32), [13, 14, 10]),
            StateType.DSV4_REQUEST_STATE: ([6, 2], [6, 2]),
            StateType.REQUEST_ROW: (np.array([2], dtype=np.int32), [2]),
        }
        for state_type, (payload, rows) in cases.items():
            with self.subTest(state_type=state_type):
                got, rows_per_item = state_entry_rows(state_type, payload)
                self.assertEqual((list(got), rows_per_item), (rows, 1))
        # A Mamba payload whose slot stays on the device.
        got, _ = state_entry_rows(StateType.MAMBA, [torch.tensor([4])])
        self.assertEqual(got.tolist(), [4])

    def test_a_dsa_tail_payload_names_its_live_slots_in_token_order(self):
        cases = [
            ([3, 4, 1, 0, 2, 5], [19, 15, 16]),  # wraps the ring
            ([0, 1, 3, 0, 0, 5], [1, 2, 3]),
            ([], []),
        ]
        for payload, slots in cases:
            with self.subTest(payload=payload):
                got, rows_per_item = state_entry_rows(StateType.DSA_TAIL, payload)
                self.assertEqual(got.tolist(), slots)
                self.assertEqual(rows_per_item, 5 if payload else 1)
        with self.assertRaisesRegex(ValueError, "exceeds ring size"):
            state_entry_rows(StateType.DSA_TAIL, [0, 4, 2, 0, 0, 5])

    def test_a_tail_row_that_does_not_split_into_slots_is_refused(self):
        kv = [torch.zeros(64, dtype=torch.uint8)]
        tail = [torch.zeros(4 * 30, dtype=torch.uint8)]
        computer = _host_computer(
            kv, [8], [[tail[0].data_ptr()]], [[30]], [StateType.DSA_TAIL]
        )
        with self.assertRaisesRegex(ValueError, "do not split into 4 rows"):
            _host_items_digest(computer, torch.tensor([0]), [[1, 0, 1, 0, 0, 4]])


class TestKvChecksumHealthCheck(unittest.TestCase):
    def test_detects_health_check_request(self):
        self.assertTrue(is_health_check_req(SimpleNamespace(rid="HEALTH_CHECK_1")))
        self.assertFalse(is_health_check_req(SimpleNamespace(rid="user_req")))
        self.assertFalse(is_health_check_req(SimpleNamespace(rid=None)))


def _make_kv(num_layers, num_pages, page_elems, dtype=torch.float16):
    return [
        torch.randn(num_pages, page_elems, dtype=dtype, device="cuda:0")
        for _ in range(2 * num_layers)
    ]


def _make_computer(kv, item_len, state=None, state_item_lens=None):
    return KvChecksumComputer(
        torch.device("cuda:0"),
        kv_data_ptrs=[t.data_ptr() for t in kv],
        kv_item_lens=[item_len] * len(kv),
        state_data_ptrs=[t.data_ptr() for t in (state or [])],
        state_item_lens=state_item_lens or [],
    )


class TestKvChecksumComputer(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")

    def test_kv_only_matches_reference(self):
        kv = _make_kv(num_layers=4, num_pages=32, page_elems=128, dtype=torch.bfloat16)
        idx = torch.tensor([3, 7, 8, 15, 31], dtype=torch.int64, device=self.device)
        item_len = 128 * 2
        value = _make_computer(kv, item_len).compute(idx)
        expected = _ref_strided_adler32(kv, [idx] * len(kv), [item_len] * len(kv))
        self.assertEqual(value, expected)

    def test_kv_corruption_detected(self):
        kv = _make_kv(num_layers=2, num_pages=16, page_elems=64)
        idx = torch.tensor([5], dtype=torch.int64, device=self.device)
        computer = _make_computer(kv, 64 * 2)
        v1 = computer.compute(idx)
        kv[0][5, 0] += 1
        self.assertNotEqual(v1, computer.compute(idx))

    def test_state_only_matches_reference(self):
        state = _make_kv(num_layers=1, num_pages=4, page_elems=16)
        idx = torch.tensor([1, 3], dtype=torch.int64, device=self.device)
        value = _make_computer([], 0, state, [32, 32]).compute(idx, [idx, idx])
        self.assertEqual(value, _ref_strided_adler32(state, [idx, idx], [32, 32]))

    def test_kv_plus_state_matches_reference(self):
        kv = _make_kv(num_layers=2, num_pages=8, page_elems=32)
        state = [
            torch.randn(4, 16, dtype=torch.float16, device=self.device)
            for _ in range(2)
        ]
        kv_idx = torch.tensor([0, 1, 2], dtype=torch.int64, device=self.device)
        state_idx = torch.tensor([1], dtype=torch.int64, device=self.device)
        kv_len, state_lens = 32 * 2, [16 * 2, 16 * 2]
        computer = _make_computer(kv, kv_len, state, state_lens)
        value = computer.compute(kv_idx, [state_idx, state_idx])
        expected = _ref_strided_adler32(
            kv + state,
            [kv_idx] * len(kv) + [state_idx] * len(state),
            [kv_len] * len(kv) + state_lens,
        )
        self.assertEqual(value, expected)
        state[0][1, 0] += 1
        self.assertNotEqual(value, computer.compute(kv_idx, [state_idx, state_idx]))

    def test_nested_state_components_match_reference(self):
        kv = _make_kv(num_layers=1, num_pages=8, page_elems=32)
        state_components = [
            [torch.randn(4, 16, dtype=torch.float16, device=self.device)],
            [
                torch.randn(4, 8, dtype=torch.float16, device=self.device),
                torch.randn(4, 12, dtype=torch.float16, device=self.device),
            ],
        ]
        kv_idx = torch.tensor([0, 3, 7], dtype=torch.int64, device=self.device)
        state_idx = torch.tensor([1, 2], dtype=torch.int64, device=self.device)
        state_tensors = [tensor for comp in state_components for tensor in comp]
        kv_len = 32 * 2
        state_lens = [[16 * 2], [8 * 2, 12 * 2]]
        computer = KvChecksumComputer(
            self.device,
            kv_data_ptrs=[t.data_ptr() for t in kv],
            kv_item_lens=[kv_len] * len(kv),
            state_data_ptrs=[
                [tensor.data_ptr() for tensor in comp] for comp in state_components
            ],
            state_item_lens=state_lens,
        )

        value = computer.compute(kv_idx, [state_idx, state_idx])
        expected = _ref_strided_adler32(
            kv + state_tensors,
            [kv_idx] * len(kv) + [state_idx] * len(state_tensors),
            [kv_len] * len(kv) + [item for comp in state_lens for item in comp],
        )
        self.assertEqual(value, expected)


_ROWS = 64


class _Launched(Exception):
    """Stands in for the kernel module a valid input reaches."""


def _fake_on(mode: FakeTensorMode, tensor: torch.Tensor, device: str) -> FakeTensor:
    """A fake of ``tensor``'s shape and type that reports ``device``, so device checks run on the CPU."""
    # Making a fake on a CUDA device also touches that real device on some torch
    # versions, and this host need not have it: the check reads only attributes.
    with patch("torch._subclasses.fake_tensor.init_gpu_context"):
        return FakeTensor(
            mode, torch.empty_like(tensor, device="meta"), torch.device(device)
        )


class TestAdler32ItemsChecksumInputs(unittest.TestCase):
    """The items entry point refuses inputs its kernel would misread, before any launch, on the CPU."""

    def test_refuses_each_input_its_kernel_would_misread(self):
        ptrs = torch.arange(4, dtype=torch.int64)
        lens = torch.ones(4, dtype=torch.int32)
        fakes = FakeTensorMode()
        for case, args, text in [
            # A stride-2 slice of item pointers hashes other rows' bytes.
            (
                "a stride-2 slice of pointers",
                (torch.arange(8, dtype=torch.int64)[::2], lens),
                "ptrs must be 1-D and contiguous, got a non-contiguous 1-D tensor",
            ),
            (
                "a stride-2 slice of lengths",
                (ptrs, torch.ones(8, dtype=torch.int32)[::2]),
                "lens must be 1-D and contiguous",
            ),
            (
                "2-D pointers",
                (ptrs.view(2, 2), lens),
                "ptrs must be 1-D and contiguous, got a 2-D tensor",
            ),
            ("2-D lengths", (ptrs, lens.view(2, 2)), "lens must be 1-D and contiguous"),
            (
                "a 0-D pointer",
                (ptrs[0], lens[:1]),
                "ptrs must be 1-D and contiguous, got a 0-D tensor",
            ),
            # A strided nested tensor has no sizes or strides to read.
            (
                "nested pointers",
                (
                    torch.nested.nested_tensor(
                        [ptrs[:2], ptrs[2:3]], layout=torch.strided
                    ),
                    lens[:3],
                ),
                "ptrs must be 1-D and contiguous, got a 2-D tensor",
            ),
            (
                "sparse pointers",
                (ptrs.to_sparse(), lens),
                "ptrs must be a strided tensor, got torch.sparse_coo",
            ),
            (
                "int32 pointers",
                (ptrs.to(torch.int32), lens),
                "ptrs must be torch.int64",
            ),
            ("int64 lengths", (ptrs, lens.to(torch.int64)), "lens must be torch.int32"),
            # A lazily negated view hands the kernel its stored, negated values.
            (
                "lazily negated pointers",
                (torch._neg_view(-ptrs), lens),
                "ptrs must not be a lazily negated view",
            ),
            (
                "lazily negated lengths",
                (ptrs, torch._neg_view(-lens)),
                "lens must not be a lazily negated view",
            ),
            ("unequal lengths", (ptrs, lens[:3]), "equal lengths, got 4 and 3"),
            ("an extra length", (ptrs[:3], lens), "equal lengths, got 3 and 4"),
            ("two devices", (ptrs, lens.to("meta")), "on one device, got cpu and meta"),
            (
                "two CUDA devices",
                (_fake_on(fakes, ptrs, "cuda:0"), _fake_on(fakes, lens, "cuda:1")),
                "on one device, got cuda:0 and cuda:1",
            ),
            ("a host pair", (ptrs, lens), "on a CUDA device, got cpu"),
            (
                "a meta pair",
                (ptrs.to("meta"), lens.to("meta")),
                "on a CUDA device, got meta",
            ),
            (
                "an empty input of the wrong type",
                (ptrs[:0].to(torch.int32), lens[:0]),
                "ptrs must be torch.int64",
            ),
        ]:
            with (
                self.subTest(case),
                patch("sglang.kernels.ops.memory.adler32._jit_adler32_module") as jit,
            ):
                with self.assertRaisesRegex(ValueError, re.escape(text)):
                    adler32_items_checksum(*args)
                jit.assert_not_called()

    def test_an_empty_input_of_the_right_types_hashes_to_one_with_no_launch(self):
        with patch("sglang.kernels.ops.memory.adler32._jit_adler32_module") as jit:
            self.assertEqual(
                adler32_items_checksum(
                    torch.empty(0, dtype=torch.int64), torch.empty(0, dtype=torch.int32)
                ),
                1,
            )
        jit.assert_not_called()

    def test_a_pair_on_one_cuda_device_reaches_the_kernel_module(self):
        fakes = FakeTensorMode()
        ptrs = _fake_on(fakes, torch.empty(2, dtype=torch.int64), "cuda:0")
        lens = _fake_on(fakes, torch.empty(2, dtype=torch.int32), "cuda:0")
        with patch(
            "sglang.kernels.ops.memory.adler32._jit_adler32_module",
            side_effect=_Launched,
        ) as jit:
            with self.assertRaises(_Launched):
                adler32_items_checksum(ptrs, lens)
        jit.assert_called_once_with()

    def test_the_strided_entry_hands_2_d_and_0_d_indices_over_in_flattened_order(self):
        with patch(
            "sglang.kernels.ops.memory.adler32.adler32_items_checksum", return_value=7
        ) as items:
            index = torch.arange(4).view(2, 2)
            # A one-element 0-D index hands over its one item.
            scalar = torch.tensor(3)
            self.assertEqual(
                adler32_strided_checksum([0x1000, 0x8000], [64, 32], [index, scalar]),
                7,
            )
        ((ptrs, lens),) = [call.args for call in items.call_args_list]
        self.assertEqual(
            ptrs.tolist(), [0x1000 + 64 * row for row in range(4)] + [0x8000 + 32 * 3]
        )
        self.assertEqual(lens.tolist(), [64] * 4 + [32])

    def test_an_item_tables_items_pass_the_check(self):
        table = _ItemTable([0x1000, 0x2000], [64, 128], torch.device("cpu"))
        _check_item_args(*table.items(torch.tensor([3, 0, 2])))


class TestKvChecksumItemTables(unittest.TestCase):
    """The item tables a CUDA computer reads its buffers through, in byte order."""

    def test_piece_counts(self):
        self.assertEqual(_pieces(34816), 17)
        self.assertEqual(_pieces(32768), 16)
        self.assertEqual(
            [_pieces(n) for n in (8192, 6144, 4096, 2048, 48, 40, 4100)],
            [4, 3, 2, 1, 1, 1, 1],
        )
        # Two 2056-byte pieces would be 8-byte aligned only: the item stays whole.
        self.assertEqual(_pieces(4112), 1)
        # A piece count divides the item: 17, 2 and 3 pieces would leave a remainder.
        self.assertEqual(_pieces(34832), 7)
        self.assertEqual([_pieces(4097), _pieces(6145)], [1, 1])

    def test_a_table_reads_each_buffer_in_byte_order_with_empty_padding(self):
        # A narrower buffer before a wider one: the table is as wide as the widest.
        table = _ItemTable([1000, 900000], [4096, 8192], torch.device("cpu"))
        ptrs, lens = table.items(torch.tensor([5, 2]))
        # Two 2 KiB pieces of each 4 KiB item, then two empty; four of each 8 KiB item.
        self.assertEqual(
            ptrs.tolist(),
            [
                p
                for row in (5, 2)
                for p in (
                    1000 + row * 4096,
                    1000 + row * 4096 + 2048,
                    1000 + row * 4096,
                    1000 + row * 4096,
                )
            ]
            + [
                900000 + row * 8192 + piece * 2048
                for row in (5, 2)
                for piece in range(4)
            ],
        )
        self.assertEqual(lens.tolist(), [2048, 2048, 0, 0] * 2 + [2048] * 8)

    def test_a_draft_pool_beside_the_target_keeps_its_pieces(self):
        # A separate draft KV pool's buffers join the target's in the KV group.
        lens = [34816, 34816, 32768, 32768]
        table = _ItemTable([0, 10**9, 2 * 10**9, 3 * 10**9], lens, torch.device("cpu"))
        _, piece_lens = table.items(torch.tensor([3]))
        rows = piece_lens.view(len(lens), 17).tolist()
        self.assertEqual(rows[:2], [[2048] * 17] * 2)
        self.assertEqual(rows[2:], [[2048] * 16 + [0]] * 2)
        self.assertEqual([sum(r) for r in rows], lens)

    def test_an_int32_index_gives_the_exact_pointer_past_2_31(self):
        ptrs, _ = _ItemTable([0], [8192], torch.device("cpu")).items(
            torch.tensor([300000], dtype=torch.int32)
        )
        self.assertEqual(int(ptrs[0]), 300000 * 8192)
        self.assertGreater(int(ptrs[0]), 2**31)

    def test_a_2d_index_reads_as_its_flattened_rows(self):
        table = _ItemTable([1000, 900000], [4096, 8192], torch.device("cpu"))
        flat = table.items(torch.tensor([5, 2]))
        for got, want in zip(table.items(torch.tensor([[5], [2]])), flat):
            self.assertEqual(got.tolist(), want.tolist())

    def test_tables_only_on_a_device_torch_can_use_as_cuda(self):
        def build(device, cuda_available):
            with patch("torch.cuda.is_available", return_value=cuda_available):
                return KvChecksumComputer(
                    device, kv_data_ptrs=[11], kv_item_lens=[8192]
                )

        self.assertFalse(build(torch.device("cpu"), True)._use_item_tables)
        self.assertFalse(build(torch.device("meta"), True)._use_item_tables)
        # An NPU engine: handed cuda:N, with CUDA unavailable after init_npu_backend.
        self.assertFalse(build(torch.device("cuda:0"), False)._use_item_tables)


def _host_digest(items) -> int:
    """zlib's Adler-32 over the bytes at each (pointer, length) item, in order."""
    return zlib.adler32(b"".join(ctypes.string_at(ptr, n) for ptr, n in items))


class _HostTable(_ItemTable):
    """An item table built on the host for any device."""

    def __init__(self, ptrs, item_lens, device):
        super().__init__(ptrs, item_lens, torch.device("cpu"))


class _OnCuda(torch.Tensor):
    """Host indices that report the CUDA device the table path takes."""

    @property
    def device(self):
        return torch.device("cuda")


def _on_cuda(rows, device):
    """Payload rows as host indices that report the CUDA device."""
    if not isinstance(rows, torch.Tensor):
        rows = torch.from_numpy(np.ascontiguousarray(rows))
    return rows.to(torch.int64).contiguous().as_subclass(_OnCuda)


def _host_items_digest(computer, pages, payloads) -> int:
    """KvChecksumComputer's own table path over host tables: the zlib digest
    of the items compute hands the items kernel."""
    calls = []

    def record(ptrs, lens):
        plain = [x.as_subclass(torch.Tensor).tolist() for x in (ptrs, lens)]
        calls.append(list(zip(*plain)))
        return 0

    with (
        patch(
            "sglang.kernels.ops.memory.adler32.adler32_items_checksum",
            side_effect=record,
        ),
        patch(
            "sglang.kernels.ops.memory.adler32.adler32_strided_checksum",
            side_effect=AssertionError("the per-buffer path ran"),
        ),
        patch("sglang.srt.disaggregation.checksum._ItemTable", _HostTable),
        patch.object(KvChecksumComputer, "_rows_on", lambda self, r, d: _on_cuda(r, d)),
    ):
        computer.compute(_on_cuda(pages, None), payloads)
    (items,) = calls
    return _host_digest(items)


def _host_computer(kv, kv_lens, state_data_ptrs, state_item_lens, state_types=None):
    with (
        patch("torch.cuda.is_available", return_value=True),
        patch("sglang.srt.disaggregation.checksum._ItemTable", _HostTable),
    ):
        return KvChecksumComputer(
            torch.device("cuda"),
            kv_data_ptrs=[t.data_ptr() for t in kv],
            kv_item_lens=kv_lens,
            state_data_ptrs=state_data_ptrs,
            state_item_lens=state_item_lens,
            state_types=state_types,
        )


class TestKvChecksumComputerOnTheHost(unittest.TestCase):
    """KvChecksumComputer's own table path over host tables, its kernel call recorded."""

    def setUp(self) -> None:
        self.gen = torch.Generator().manual_seed(20261130)

    def _buffers(self, item_lens):
        return [
            torch.randint(0, 256, (_ROWS * n,), dtype=torch.uint8, generator=self.gen)
            for n in item_lens
        ]

    def test_canary_labels_follow_the_payload_of_their_band(self):
        pages, window = torch.tensor([1, 2]), torch.tensor([27])
        for types, payloads in (
            ([StateType.KV_CANARY], [pages]),
            ([StateType.BLOCK_SCALE, StateType.KV_CANARY], [pages, pages]),
            (
                [StateType.SWA, StateType.KV_CANARY, StateType.KV_CANARY_SWA],
                [window, pages, window],
            ),
        ):
            with self.subTest(types=types):
                kv = self._buffers([64])
                labels = self._buffers([32] * len(types))
                computer = _host_computer(
                    kv,
                    [64],
                    [[x.data_ptr()] for x in labels],
                    [[32]] * len(types),
                    types,
                )
                expected = _ref_strided_adler32(
                    kv + labels, [pages, *payloads], [64] + [32] * len(types)
                )
                self.assertEqual(
                    _host_items_digest(computer, pages, payloads), expected
                )

    def test_each_state_entry_reads_its_own_buffers_at_its_own_rows(self):
        kv_lens, entry_lens = [8192, 48], [[4100], [2048, 6144]]
        kv = self._buffers(kv_lens)
        entries = [self._buffers(lens) for lens in entry_lens]
        computer = _host_computer(
            kv,
            kv_lens,
            [[t.data_ptr() for t in entry] for entry in entries],
            entry_lens,
        )
        pages, rows = (
            torch.tensor([9, 2, 63]),
            [torch.tensor([5, 1]), np.array([7], dtype=np.int32)],
        )
        expected = _ref_strided_adler32(
            kv + entries[0] + entries[1],
            [pages] * 2 + [rows[0]] + [torch.from_numpy(rows[1])] * 2,
            kv_lens + [4100, 2048, 6144],
        )
        self.assertEqual(_host_items_digest(computer, pages, rows), expected)

    def test_an_entry_without_a_payload_or_rows_is_not_read(self):
        kv_lens, entry_lens = [8192], [[4096], [2048, 48], [64]]
        kv = self._buffers(kv_lens)
        entries = [self._buffers(lens) for lens in entry_lens]
        computer = _host_computer(
            kv, kv_lens, [[t.data_ptr() for t in e] for e in entries], entry_lens
        )
        pages, rows = torch.tensor([3, 9]), torch.tensor([1, 4])
        expected = _ref_strided_adler32(
            kv + entries[1], [pages] + [rows] * 2, kv_lens + [2048, 48]
        )
        self.assertEqual(
            _host_items_digest(computer, pages, [None, rows, np.array([])]),
            expected,
        )
        with self.assertRaisesRegex(AssertionError, "takes 3 state payloads"):
            _host_items_digest(computer, pages, [rows])

    def test_tables_are_built_once_per_entry_and_row_size(self):
        tail = 4
        kv_lens, entry_lens = [8192], [[4096], [2048 * tail, 48 * tail]]
        kv = self._buffers(kv_lens)
        entries = [self._buffers(lens) for lens in entry_lens]
        computer = _host_computer(
            kv,
            kv_lens,
            [[t.data_ptr() for t in entry] for entry in entries],
            entry_lens,
            state_types=[StateType.REQUEST_ROW, StateType.DSA_TAIL],
        )
        self.assertEqual(list(computer._tables), [(-1, 1)])
        pages, rows = torch.tensor([3, 9]), torch.tensor([1, 4])
        payloads = [rows, [2, 3, 1, 0, 0, tail]]
        first = _host_items_digest(computer, pages, payloads)
        built = dict(computer._tables)
        self.assertEqual(sorted(built), [(-1, 1), (0, 1), (1, tail)])
        self.assertEqual(_host_items_digest(computer, pages, payloads), first)
        for key, table in computer._tables.items():
            self.assertIs(table, built[key])


class TestKvChecksumItemTablesParity(unittest.TestCase):
    """The tables against the per-buffer path (adler32_strided_checksum) and zlib."""

    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        torch.manual_seed(20261122)

    def _buffers(self, item_lens):
        return [
            torch.randint(0, 256, (_ROWS * n,), dtype=torch.uint8, device="cuda")
            for n in item_lens
        ]

    def _check(self, kv_lens, state_lens, pages, states, kv=None):
        kv = kv if kv is not None else self._buffers(kv_lens)
        entries = [self._buffers(lens) for lens in state_lens]
        computer = KvChecksumComputer(
            torch.device("cuda"),
            kv_data_ptrs=[t.data_ptr() for t in kv],
            kv_item_lens=list(kv_lens),
            state_data_ptrs=[[t.data_ptr() for t in entry] for entry in entries],
            state_item_lens=[list(lens) for lens in state_lens],
        )
        self.assertTrue(computer._use_item_tables)
        per_entry = states if states is not None else [None] * len(entries)
        tensors, indices, strides = list(kv), [pages] * len(kv), list(kv_lens)
        for entry, lens, idx in zip(entries, state_lens, per_entry):
            if idx is not None:
                tensors += entry
                indices += [idx] * len(entry)
                strides += list(lens)
        with patch(
            "sglang.kernels.ops.memory.adler32.adler32_strided_checksum",
            side_effect=AssertionError("the per-buffer path ran"),
        ):
            tables = computer.compute(pages, per_entry)
        per_buffer = adler32_strided_checksum(
            [t.data_ptr() for t in tensors], strides, indices
        )
        self.assertEqual(tables, per_buffer)
        self.assertEqual(tables, _ref_strided_adler32(tensors, indices, strides))
        # A computer without tables takes the per-buffer path to the same digest.
        computer._use_item_tables = False
        self.assertEqual(computer.compute(pages, per_entry), tables)
        return computer

    def _rows(self, *values, dtype=torch.int64):
        return torch.tensor(values, dtype=dtype, device="cuda")

    def test_mixed_item_lengths(self):
        self._check(
            [8192, 8192, 48],
            [[6144, 6144], [4100]],
            self._rows(9, 2, 63, 0),
            [self._rows(5, 1), self._rows(7)],
        )

    def test_kv_pages_in_any_order(self):
        for pages in (
            self._rows(3),
            self._rows(9, 2, 9, 63, 0),
            self._rows(5, 7, 1, dtype=torch.int32),
        ):
            self._check([48, 48, 80, 16], [], pages, None)

    def test_the_same_rows_for_every_entry(self):
        rows = self._rows(6, 0, 2)
        self._check([32, 32], [[24, 40], [8]], self._rows(1, 4), [rows, rows])

    def test_state_rows_per_entry(self):
        self._check(
            [32, 64],
            [[24, 40, 24], [8], [16, 16]],
            self._rows(5, 1),
            [self._rows(6, 0, 2), self._rows(), self._rows(11, dtype=torch.int32)],
        )
        # A state entry with no buffers.
        self._check([32], [[]], self._rows(3), None)

    def test_no_pages(self):
        self._check([32], [[16]], self._rows(), [self._rows(2)])
        self._check([32], [[16]], self._rows(), [self._rows()])

    def test_state_buffers_only(self):
        self._check([], [[16, 48]], self._rows(0), [self._rows(3, 1)])

    def test_unaligned_items(self):
        # Every item starts 5 bytes past a 16-byte boundary.
        raw = [
            torch.randint(
                0, 256, (_ROWS * 8192 + 16,), dtype=torch.uint8, device="cuda"
            )
            for _ in range(2)
        ]
        self._check(
            [8192, 8192],
            [],
            torch.randperm(_ROWS, device="cuda")[:40].contiguous(),
            None,
            kv=[t[5:] for t in raw],
        )

    def test_a_large_layout(self):
        pages = torch.randint(0, _ROWS, (257,), device="cuda")
        rows = torch.randint(0, _ROWS, (65,), device="cuda")
        self._check([34816] * 32, [[34816] * 92], pages, [rows])

    def test_a_draft_pool_beside_the_target(self):
        pages = torch.randperm(_ROWS, device="cuda")[:40].contiguous()
        self._check(
            [34816] * 4 + [32768] * 2, [[34816] * 4], pages, [self._rows(9, 3, 50)]
        )


class _FakeScheduler(SchedulerDisaggregationDecodeMixin):
    def __init__(self, computer, req_to_token):
        self.kv_checksum_computer = computer
        self.waiting_queue = []
        self.running_reqs = KeyedReqList(ListKind.DECODING)
        # A static pool: no unified storage.
        self.token_to_kv_pool_allocator = SimpleNamespace(
            page_size=1,
            storage=None,
            translate_kv_indices_for_transfer=lambda ids: ids,
        )
        self.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
        self.tree_cache = None
        self.request_retirer = Mock()
        self.enable_hisparse = False
        self.output_streamer = SimpleNamespace(stream_output=self.stream_output)
        self.metrics_reporter = SimpleNamespace(enable_metrics=True)
        self.metrics_collector = Mock()
        self.streamed_aborts = []
        self.ngram_embedding_manager = Mock()
        self.spec_algorithm = SimpleNamespace(is_ngram=lambda: False)
        self.chunked_req = None
        self.future_map = None
        self.attn_tp_cpu_group = None
        self.disagg_decode_prealloc_queue = SimpleNamespace(
            kv_manager=SimpleNamespace(
                should_verify_kv_checksum=lambda bootstrap_addr: True
            ),
            kv_checksum_mismatch_injector=random.Random(0),
            # No state entries: a plain KV pool.
            state_transfer_payloads=Mock(return_value=[]),
        )

    def stream_output(self, reqs, return_logprob):
        self.streamed_aborts.extend(reqs)


class _FakePrefillScheduler(SchedulerDisaggregationPrefillMixin):
    """Runs the real `_send_kv` over a request's row, with no state entries
    unless a peer's pools are given."""

    def __init__(self, computer=None, peer=None):
        self.kv_checksum_computer = computer or object()
        self.disagg_metadata_buffers = Mock()
        kv_args = (
            peer.kv_args
            if peer is not None
            else SimpleNamespace(state_types=[], state_sub_pools=[])
        )
        manager = SimpleNamespace(
            enable_all_cp_ranks_for_transfer=False, kv_shard_size=1, kv_args=kv_args
        )
        self.disagg_prefill_bootstrap_queue = SimpleNamespace(
            kv_checksum_signature=0x1234, kv_manager=manager
        )
        self.sender = SimpleNamespace(
            supports_host_tensor_indices=False, kv_mgr=manager, send=Mock()
        )
        self.enable_staging = False
        self.disaggregation_mode = DisaggregationMode.PREFILL
        self.transfer_backend = TransferBackend.NIXL
        if peer is not None:
            self.token_to_kv_pool_allocator = peer.allocator
            self.req_to_token_pool = peer.req_to_token_pool
        else:
            self.token_to_kv_pool_allocator = SimpleNamespace(
                page_size=1,
                translate_kv_indices_for_transfer=lambda ids: ids,
                storage=None,
            )
            self.req_to_token_pool = SimpleNamespace(
                req_to_token=torch.arange(16).reshape(1, -1)
            )

    def last_send(self, req, end_idx=None):
        """send_kv's last send of req; returns the page-index mock it digested."""
        req.start_send_idx = 0
        req.disagg_kv_sender = self.sender
        page_indices = Mock(return_value=None)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.page_indices_for_request",
                page_indices,
            ),
            # The page-move ledger is not under test.
            patch("sglang.srt.disaggregation.prefill.record_network_transfer"),
        ):
            if end_idx is None:
                self.send_kv(req)
            else:
                self._send_kv(req, end_idx)
        return page_indices


def _make_req(
    expected_chksum,
    num_input_tokens,
    rid="r0",
    bootstrap_host="127.0.0.1",
    start_idx=0,
    output_ids=(),
):
    return FakeReq(
        rid=rid,
        bootstrap_host=bootstrap_host,
        bootstrap_port=8998,
        bootstrap_room=12345,
        # start_idx: the decode-cached prefix, as each role records it.
        kv=SimpleNamespace(req_pool_idx=0, cache_protected_len=start_idx),
        origin_input_ids=list(range(num_input_tokens)),
        output_ids=list(output_ids),
        fill_ids=list(range(num_input_tokens)),
        extend_end=num_input_tokens,
        expected_kv_checksum=expected_chksum,
        disagg_decode_prefix_len=start_idx,
        return_logprob=False,
    )


class TestPrefillChecksum(unittest.TestCase):
    def _send_last(self, sched, req):
        return sched.last_send(req)

    def test_health_check_clears_metadata_checksum(self):
        sched = _FakePrefillScheduler()
        req = _make_req(0xDEADBEEF, 1, rid="HEALTH_CHECK_1")
        self._send_last(sched, req)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once_with(req, 0, 0)

    def test_last_send_ships_digest_with_layout_signature(self):
        sched = _FakePrefillScheduler(SimpleNamespace(compute=lambda *args: 0x55))
        req = _make_req(0, 7)
        self._send_last(sched, req)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once_with(
            req, 0x55, 0x1234
        )

    def test_digest_starts_where_the_decode_cached_prefix_ends(self):
        """A decode-side radix hit makes prefill send only the suffix; the
        digest must cover that suffix, not the whole prompt."""
        sched = _FakePrefillScheduler(SimpleNamespace(compute=lambda *args: 0x55))
        req = _make_req(0, 7, start_idx=4)
        page_indices = self._send_last(sched, req)
        page_indices.assert_called_once_with(sched, req, 7, start_idx=4)

    def test_digest_is_set_before_the_send_that_carries_it(self):
        sched = _FakePrefillScheduler(SimpleNamespace(compute=lambda *args: 0x55))
        order = []
        sched.disagg_metadata_buffers.set_kv_checksum.side_effect = lambda *args: (
            order.append("digest")
        )
        sched.sender.send.side_effect = lambda *args, **kwargs: order.append("send")
        self._send_last(sched, _make_req(0, 7))
        self.assertEqual(order, ["digest", "send"])

    def test_a_last_chunk_sent_at_forward_end_carries_the_digest(self):
        """A PP last stage sends the last chunk from `_send_kv` directly."""
        sched = _FakePrefillScheduler(SimpleNamespace(compute=lambda *args: 0x55))
        req = _make_req(0, 7)
        sched.last_send(req, end_idx=7)
        sched.disagg_metadata_buffers.set_kv_checksum.assert_called_once_with(
            req, 0x55, 0x1234
        )

    def test_without_the_checksum_nothing_is_digested(self):
        sched = _FakePrefillScheduler()
        sched.kv_checksum_computer = None
        page_indices = self._send_last(sched, _make_req(0, 7))
        page_indices.assert_not_called()
        sched.disagg_metadata_buffers.set_kv_checksum.assert_not_called()
        sched.sender.send.assert_called_once()


class TestKvChecksumComparable(unittest.TestCase):
    def _queue(self, signature=0x77):
        return SimpleNamespace(
            scheduler=SimpleNamespace(
                disagg_decode_prealloc_queue=SimpleNamespace(
                    kv_checksum_signature=signature
                )
            ),
            _skipped_checksum_signatures=set(),
        )

    def test_same_layout_compares(self):
        self.assertTrue(
            DecodeTransferQueue._kv_checksum_comparable(self._queue(), 0x77)
        )

    def test_no_digest_skips_quietly(self):
        queue = self._queue()
        self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0))
        self.assertEqual(queue._skipped_checksum_signatures, set())

    def test_other_layout_skips_and_logs_once(self):
        queue = self._queue()
        with self.assertLogs(
            "sglang.srt.disaggregation.decode", level="WARNING"
        ) as logs:
            self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0x99))
        self.assertEqual(len(logs.output), 1)
        with patch("sglang.srt.disaggregation.decode.logger.warning") as warning:
            self.assertFalse(DecodeTransferQueue._kv_checksum_comparable(queue, 0x99))
        warning.assert_not_called()


class TestGetNewPrebuiltBatchChecksum(unittest.TestCase):
    def setUp(self) -> None:
        if not torch.cuda.is_available():
            self.skipTest("CUDA not available")
        self.device = torch.device("cuda:0")
        self.enterContext(
            get_context().override_server_args(disable_overlap_schedule=True)
        )
        self.num_pages = 8
        self.kv = _make_kv(num_layers=2, num_pages=self.num_pages, page_elems=32)
        self.item_len = 32 * 2
        self.req_to_token = torch.arange(
            self.num_pages, dtype=torch.int64, device=self.device
        ).view(1, self.num_pages)
        self.true_chksum = _ref_strided_adler32(
            self.kv,
            [torch.arange(self.num_pages, dtype=torch.int64, device=self.device)]
            * len(self.kv),
            [self.item_len] * len(self.kv),
        )

    def _make_sched(self, computer=None):
        if computer is _SENTINEL:
            computer = _make_computer(self.kv, self.item_len)
        return _FakeScheduler(computer, self.req_to_token)

    def _run_once(self, sched, batch_ret=None, reduce=None):
        batch = Mock(reqs=sched.waiting_queue) if batch_ret is None else batch_ret
        batch.is_empty.side_effect = lambda: not batch.reqs

        def filter_batch(*, keep_indices):
            batch.reqs = [batch.reqs[i] for i in keep_indices]

        batch.filter_batch.side_effect = filter_batch
        sched.waiting_queue = []
        running_batch = SimpleNamespace()
        with (
            patch.object(
                SchedulerDisaggregationDecodeMixin,
                "_get_new_prebuilt_batch",
                lambda s, rb: batch,
            ),
            # Single rank unless a test stands in for the peers.
            patch(
                "sglang.srt.disaggregation.decode.all_reduce_flags",
                reduce or (lambda flags, group, op: flags),
            ),
        ):
            return sched.get_new_prebuilt_batch(running_batch)

    def test_match_keeps_req(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(self.true_chksum, self.num_pages)]
        batch = self._run_once(sched)
        self.assertEqual(len(batch.reqs), 1)
        self.assertEqual(sched.streamed_aborts, [])

    def test_mismatch_aborts(self):
        sched = self._make_sched(_SENTINEL)
        req = _make_req(0xDEADBEEF, self.num_pages)
        valid = _make_req(self.true_chksum, self.num_pages, rid="valid")
        sched.waiting_queue = [req, valid]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            batch = self._run_once(sched)
            self.assertIsNone(self._run_once(sched))
        self.assertEqual(batch.reqs, [valid])
        batch.process_prebuilt.assert_called_once_with(sched.future_map)
        self.assertEqual(sched.waiting_queue, [])
        self.assertEqual(sched.streamed_aborts, [req])
        mock_abort.assert_called_once()
        sched.request_retirer.release.assert_called_once_with(req, checkpoint=False)
        sched.metrics_collector.increment_transfer_failed_reqs.assert_called_once_with()

    def test_mismatch_raises_in_ci(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(0xDEADBEEF, self.num_pages)]
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
            self.assertRaisesRegex(RuntimeError, "KV checksum mismatch"),
        ):
            self._run_once(sched)
        mock_abort.assert_not_called()
        sched.metrics_collector.increment_transfer_failed_reqs.assert_not_called()

    def test_health_check_skips_checksum(self):
        sched = self._make_sched(_SENTINEL)
        req = _make_req(0xDEADBEEF, self.num_pages, rid="HEALTH_CHECK_1")
        sched.waiting_queue = [req]
        with patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort:
            batch = self._run_once(sched)
        self.assertEqual(batch.reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])
        mock_abort.assert_not_called()
        sched.request_retirer.release.assert_not_called()

    def test_injected_mismatch_aborts_without_raising_in_ci(self):
        """The injector must not trip the in-CI raise it exists to exercise."""
        sched = self._make_sched(_SENTINEL)
        req = _make_req(self.true_chksum, self.num_pages)
        sched.waiting_queue = [req]
        with (
            envs.SGLANG_IS_IN_CI.override(True),
            envs.SGLANG_TEST_DISAGG_KV_CHECKSUM_MISMATCH_PROB.override(1.0),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            self.assertIsNone(self._run_once(sched))
        self.assertEqual(sched.streamed_aborts, [req])
        mock_abort.assert_called_once()

    def test_mismatch_decision_is_all_reduced(self):
        """Every rank drops the same requests, even if only a peer saw the fault."""
        sched = self._make_sched(_SENTINEL)
        clean = _make_req(self.true_chksum, self.num_pages, rid="clean")
        sched.waiting_queue = [clean]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort"),
        ):
            batch = self._run_once(
                sched, reduce=lambda flags, group, op: [1] * len(flags)
            )
        self.assertIsNone(batch)
        self.assertEqual(sched.streamed_aborts, [clean])

    def test_verified_once(self):
        """A request is digested when it first enters a batch, not again after
        a retraction, by which time decode has written into its last page."""
        sched = self._make_sched(_SENTINEL)
        req = _make_req(self.true_chksum, self.num_pages)
        sched.waiting_queue = [req]
        batch = self._run_once(sched)
        self.assertEqual(req.expected_kv_checksum, 0)
        self.kv[0][0, 0] += 1
        sched.waiting_queue = batch.reqs
        self.assertEqual(self._run_once(sched).reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])

    def test_suffix_digest_skips_decode_cached_prefix(self):
        """After a decode-side radix hit the digest covers only the pages
        prefill sent; the prefix decode cached itself is not corruption."""
        start = self.num_pages // 2
        suffix = torch.arange(
            start, self.num_pages, dtype=torch.int64, device=self.device
        )
        expected = _ref_strided_adler32(
            self.kv, [suffix] * len(self.kv), [self.item_len] * len(self.kv)
        )
        sched = self._make_sched(_SENTINEL)
        req = _make_req(expected, self.num_pages, start_idx=start)
        sched.waiting_queue = [req]
        self.kv[0][0, 0] += 1
        self.assertEqual(self._run_once(sched).reqs, [req])
        self.assertEqual(sched.streamed_aborts, [])

    def test_a_rebootstrapped_request_digests_its_kept_outputs(self):
        """BUG REGRESSION. A request rebootstrapped with outputs kept receives
        them past its input; the digest covers every row decode published,
        up to the pending decode input."""
        start = 2
        sched = self._make_sched(_SENTINEL)
        rows = torch.arange(
            start, self.num_pages, dtype=torch.int64, device=self.device
        )
        expected = _ref_strided_adler32(
            self.kv, [rows] * len(self.kv), [self.item_len] * len(self.kv)
        )
        # 5 input tokens and 4 outputs: the last output is the next decode
        # input, so rows [start, 8) were filled.
        req = _make_req(expected, 5, start_idx=start, output_ids=range(4))
        sched.waiting_queue = [req]
        with envs.SGLANG_IS_IN_CI.override(True):
            self.assertEqual(self._run_once(sched).reqs, [req])
        sched.disagg_decode_prealloc_queue.state_transfer_payloads.assert_called_once_with(
            req, total_prefix_len=start, seq_len=self.num_pages
        )

    def test_disabled_delegates_to_batch_builder(self):
        sched = self._make_sched(computer=None)
        sched.waiting_queue = [_make_req(0xABCD, 4)]
        sentinel = Mock(reqs=sched.waiting_queue)
        self.assertIs(self._run_once(sched, batch_ret=sentinel), sentinel)

    def test_zero_expected_skips_checksum(self):
        sched = self._make_sched(_SENTINEL)
        sched.waiting_queue = [_make_req(0, self.num_pages)]
        self.assertEqual(len(self._run_once(sched).reqs), 1)

    def test_backend_can_skip_incomparable_checksum(self):
        """A request whose sender the backend declares incomparable is admitted
        without a digest, decided per bootstrap address, and skipping it must not
        disturb the index-based filtering of a mismatching sibling."""
        sched = self._make_sched(_SENTINEL)
        sched.disagg_decode_prealloc_queue.kv_manager.should_verify_kv_checksum = (
            lambda bootstrap_addr: not bootstrap_addr.startswith("10.0.0.1:")
        )
        aborted = _make_req(0xDEADBEEF, self.num_pages, rid="aborted")
        skipped = _make_req(
            0xDEADBEEF, self.num_pages, rid="skipped", bootstrap_host="10.0.0.1"
        )
        sched.waiting_queue = [aborted, skipped]
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort") as mock_abort,
        ):
            batch = self._run_once(sched)
        self.assertEqual(batch.reqs, [skipped])
        self.assertEqual(sched.streamed_aborts, [aborted])
        mock_abort.assert_called_once()


class TestKvChecksumMismatchHiSparse(unittest.TestCase):
    def test_mismatch_releases_hisparse_before_kv(self):
        # Transfer already admitted the request into HiSparse; the abort must
        # free its host pages before the KV itself.
        sched = _FakeScheduler(None, None)
        calls = []
        hisparse_coordinator = Mock()
        hisparse_coordinator.release_request.side_effect = lambda req: calls.append(
            ("hisparse", req)
        )
        sched.request_retirer = release_only_retirer(Mock(), hisparse_coordinator)
        req = _make_req(0xDEADBEEF, 4)
        req.kv = SimpleNamespace(
            holds_kv=True, holds_mamba=False, retraction_backup=None
        )
        # What the patched `prepare_abort` would set.
        req.finished_reason = FINISH_ABORT("KV checksum mismatch")
        req.cache_request_handle = None
        req.session = None
        req.get_mm_token_counts = Mock()
        req.release_mm_inputs_on_abort = Mock()
        with (
            envs.SGLANG_IS_IN_CI.override(False),
            patch("sglang.srt.disaggregation.decode.prepare_abort"),
            patch(
                "sglang.srt.managers.scheduler_components.request_retirer.release_kv_cache",
                side_effect=lambda req, *a, **kw: calls.append(("kv", req)),
            ),
        ):
            sched._handle_kv_checksum_mismatch(req, "KV checksum mismatch")
        self.assertEqual(calls, [("hisparse", req), ("kv", req)])


_SENTINEL = object()


if __name__ == "__main__":
    unittest.main()
