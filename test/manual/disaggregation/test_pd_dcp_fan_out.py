"""PD DCP-N prefill -> DCP-kN decode fan-out: bit-exactness and routing.

Builds one request's KV, DSA index-K, DFLASH draft ring and KDA (conv + FP32
SSM) state twice:

  (a) in a DCP2 prefill layout (attention TP2 == DCP2), then moved to every
      rank of a DCP8 / attention-TP8 decode group by the real fan-out send
      path (``MooncakeKVManager.send_kvcache_dcp_fan_out`` -> the DCP pack
      kernel -> ``send_kvcache_dcp``, ``maybe_send_extra`` ->
      ``_send_mamba_state_slice``), with the real ``MooncakeTransport`` over a
      fake transfer engine that copies bytes between the registered buffers;
  (b) natively in the DCP8 / TP8 layout (sglang's own DCP owner rule
      ``dcp_local_row`` and TP column sharding), i.e. what a native DCP8 / TP8
      prefill holds and a matched DCP8 -> DCP8 page copy delivers;

and requires every decode buffer of (a) to equal (b) bitwise, untouched rows
included. It also checks the decode-side rank mapping
(``CommonKVManager._resolve_rank_mapping``) against the prefill-side roles
(``dcp_fan_out_roles_for``) for several (N, kN) pairs.

The batched send (``MooncakeKVManager._dcp_fan_out_batch_send``: one plan for
every KV peer of a segment, one fused pack kernel, one event, one transfer
batch per peer) is checked the same way against (b), and its blocks and bytes
against the per-peer path's; its fallback (pack too small) and the pack
kernel's pre-JIT (no new compiled variant at send time) are checked too.

Runs on one GPU (the DCP pack kernel is Triton). Usage:
    python test_pd_dcp_fan_out.py [--out results.json]
"""

from __future__ import annotations

import argparse
import itertools
import json
import sys
import threading
import time
from types import SimpleNamespace

import numpy as np
import torch

from sglang.srt.disaggregation.base.conn import KVPoll, StateType
from sglang.srt.disaggregation.common.conn import PrefillServerInfo
from sglang.srt.disaggregation.common.utils import (
    TransferKVChunk,
    dcp_fan_out,
    dcp_fan_out_dsts,
    dcp_fan_out_num_dsts,
)
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys, BufferKind
from sglang.srt.disaggregation.mooncake.conn import (
    KVArgsRegisterInfo,
    MooncakeKVManager,
)
from sglang.srt.disaggregation.mooncake.transport import MooncakeTransport
from sglang.srt.disaggregation.utils import draft_kv_ring_row_pairs
from sglang.srt.layers.dcp.layout import dcp_local_row
from sglang.srt.speculative.dflash_draft_ring import (
    DFlashDraftKVRing,
    draft_kv_ring_rows_per_req,
)

RESULTS = []


def record(name, ok, **info):
    RESULTS.append({"test": name, "pass": bool(ok), **info})
    print(("PASS " if ok else "FAIL ") + name + " " + json.dumps(info, default=str))
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Byte arena: every "device buffer" is a slice of one uint8 tensor so the fake
# transfer engine can turn raw pointers back into tensors.
# ---------------------------------------------------------------------------


class Arena:
    def __init__(self, device):
        self.device = device
        self.buffers = []  # (ptr, nbytes, tensor)

    def alloc(self, nbytes):
        t = torch.zeros(int(nbytes), dtype=torch.uint8, device=self.device)
        self.buffers.append((t.data_ptr(), t.numel(), t))
        return t

    def register(self, t):
        t8 = (
            t.view(torch.uint8).reshape(-1) if t.dtype != torch.uint8 else t.reshape(-1)
        )
        self.buffers.append((t8.data_ptr(), t8.numel(), t8))

    def locate(self, ptr, n):
        for base, size, t in self.buffers:
            if base <= ptr and ptr + n <= base + size:
                return t, ptr - base
        raise RuntimeError(f"pointer {ptr:#x}+{n} outside every registered buffer")

    def extent(self, ptr):
        """Bytes from ``ptr`` to the end of the buffer that holds it. Looks up
        one byte, not zero: a buffer the allocator placed right after another
        starts where that one ends."""
        t, off = self.locate(ptr, 1)
        return t.numel() - off

    def copy(self, blocks):
        for src, dst, n in blocks:
            n = int(n)
            st, so = self.locate(int(src), n)
            dt, do = self.locate(int(dst), n)
            dt[do : do + n].copy_(st[so : so + n])


class FakeEngine:
    """The Mooncake engine calls the send paths make, over the byte arena: every
    write (MooncakeTransport.write_all and the raw-address batched send) lands in
    batch_transfer_sync."""

    def __init__(self, arena, transfer_log):
        self.arena = arena
        self.transfer_log = transfer_log

    def get_session_id(self):
        return "prefill"

    def batch_register(self, ptrs, lengths):
        return 0

    def batch_deregister(self, ptrs):
        return 0

    def batch_transfer_sync(self, session_id, src, dst, lengths, intent=None):
        self.transfer_log.append(
            (session_id, "engine", len(src), sum(int(x) for x in lengths))
        )
        self.arena.copy(list(zip(src, dst, lengths)))
        torch.cuda.current_stream().synchronize()
        return 0


class LoggingTransport(MooncakeTransport):
    """The real MooncakeTransport over the fake engine. Also records, per decode
    session, which buffers each write targets ("kv" or the state type)."""

    def __init__(self, *, engine, key_log, state_types):
        super().__init__(engine=engine)
        self.key_log = key_log
        self.state_types = list(state_types)

    def write_all(self, remote, copies):
        for c in copies:
            if not len(c.ranges):
                continue
            kind, index, _ = c.dst._value
            tag = (
                str(self.state_types[index])
                if kind == BufferKind.STATE
                else kind.name.lower()
            )
            self.key_log.append((remote.session_id, tag))
        return super().write_all(remote, copies)


def add_peer(mgr, info):
    """Import a decode peer's buffers as the bootstrap thread does on registration."""
    mgr._peers[info.mooncake_session_id] = mgr._import_peer(
        info.mooncake_session_id, info
    )


def make_manager(
    arena,
    *,
    dcp_size,
    dcp_rank,
    page_size,
    kv_ptrs,
    kv_item_lens,
    num_draft,
    draft_collapsed,
    state_types,
    state_ptrs,
    state_item_lens,
    state_dims,
    state_conv_groups,
    state_outer,
    state_layer_ids,
    dsa_token_bytes,
    pack_buffers,
    transfer_log,
    key_log=None,
):
    """A MooncakeKVManager carrying only what the fan-out send path reads."""
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.kv_args = SimpleNamespace(
        page_size=page_size,
        kv_data_ptrs=list(kv_ptrs),
        kv_item_lens=list(kv_item_lens),
        kv_layer_ids=[],
        num_draft_entries=num_draft,
        draft_rows_dcp_collapsed=draft_collapsed,
        state_types=list(state_types),
        state_data_ptrs=[list(p) for p in state_ptrs],
        state_item_lens=[list(x) for x in state_item_lens],
        state_dim_per_tensor=[list(x) for x in state_dims],
        state_conv_shard_groups=[list(x) for x in state_conv_groups],
        state_slice_outer_counts=[list(x) for x in state_outer],
        state_layer_ids=[list(x) for x in state_layer_ids],
        state_sub_pools=[None] * len(state_types),
        dsa_index_k_token_bytes=dsa_token_bytes,
        draft_kv_ring_paged=False,
        engine_rank=dcp_rank,
        prefill_start_layer=0,
        prefill_end_layer=len(kv_ptrs),
    )
    mgr.dcp_size = dcp_size
    mgr.dcp_rank = dcp_rank
    mgr.attn_tp_size = dcp_size
    mgr.state_tp_size = dcp_size
    mgr.is_mla_backend = False
    mgr.is_hybrid_mla_backend = True
    mgr.enable_custom_mem_pool = False
    mgr.max_transfer_batch_indices = 4096
    mgr.pp_size = 1
    # The room being sent (maybe_send_extra stops on a Failed room).
    mgr.request_status = {1: KVPoll.WaitingForInput}
    mgr._dcp_pack_buffers = pack_buffers
    mgr._dcp_fan_out_stats_lock = threading.Lock()
    mgr._dcp_fan_out_logged = set()
    mgr._dcp_fan_out_stats = {
        "chunks": 0,
        "rows": 0,
        "blocks": 0,
        "bytes": 0,
        "seconds": 0.0,
        "max_seconds": 0.0,
        "failures": 0,
    }
    mgr._dcp_fan_out_last_log = 0.0
    # Batched send state.
    mgr._dcp_fan_out_prejit_done = False
    mgr._dcp_fan_out_pools = {}
    mgr._dcp_fan_out_peer_plans = {}
    mgr._dcp_fan_out_fallback_logged = set()
    mgr._dcp_fan_out_batch_stats = {
        "segments": 0,
        "peers": 0,
        "rows": 0,
        "blocks": 0,
        "bytes": 0,
        "seconds": 0.0,
        "pack_seconds": 0.0,
        "max_seconds": 0.0,
        "fallbacks": 0,
        "failures": 0,
    }
    mgr._dcp_fan_out_batch_last_log = 0.0
    mgr.session_lock = threading.Lock()
    mgr.failed_sessions = set()
    mgr.state_layout_rejections = {}
    # Empty: every state transfer runs the per-transfer stride check.
    mgr.state_strides_validated = set()
    mgr.decode_kv_args_table = {}
    mgr.kv_args.gpu_id = torch.cuda.current_device()
    # The batched fan-out send writes by absolute address through the engine;
    # every other path writes Copy ranges of registered keys through the transport.
    mgr.engine = FakeEngine(arena, transfer_log)
    mgr.transport = LoggingTransport(
        engine=mgr.engine,
        key_log=key_log if key_log is not None else [],
        state_types=state_types,
    )
    mgr._local_keys = BufferKeys.for_buffers(kv_ptrs, [], state_ptrs)
    for key, ptr in mgr._local_keys.pair(kv_ptrs, [], state_ptrs):
        mgr.transport.register(key, ptr, arena.extent(ptr), mgr.kv_args.gpu_id)
    mgr._peers = {}
    mgr._staging_keys = {}
    for buf in pack_buffers or []:
        mgr._register_staging_memory(buf.get_ptr(), buf.size_bytes)
    return mgr


# ---------------------------------------------------------------------------
# 1. Routing: decode rank mapping vs prefill roles.
# ---------------------------------------------------------------------------


def decode_mapping(src_dcp, dst_dcp, d):
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.kv_args = SimpleNamespace(engine_rank=d)
    mgr.attn_tp_size = dst_dcp
    mgr.dcp_size = dst_dcp
    mgr.dcp_rank = d
    mgr.is_mla_backend = False
    mgr.is_hybrid_mla_backend = True
    mgr.attn_cp_size = 1
    mgr.attn_cp_rank = 0
    mgr.pp_size = 1
    mgr.pp_rank = 0
    mgr.enable_all_cp_ranks_for_transfer = False
    info = PrefillServerInfo(
        attn_tp_size=src_dcp,
        attn_cp_size=1,
        dp_size=4,
        pp_size=1,
        page_size=64,
        kv_cache_dtype="fp8_e4m3",
        follow_bootstrap_room=True,
        attn_dcp_size=src_dcp,
    )
    mgr._resolve_rank_mapping(info)
    return info


def prefill_roles(src_dcp, s, dst_dcp, d, dst_dp_rank=1):
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.kv_args = SimpleNamespace(engine_rank=5 * src_dcp + s)  # attn-DP group 5
    mgr.dcp_size = src_dcp
    mgr.dcp_rank = s
    mgr.attn_tp_size = src_dcp
    mgr.state_tp_size = src_dcp
    mgr.is_mla_backend = False
    mgr.is_hybrid_mla_backend = True
    assert mgr.requires_dcp_relayout(dst_dcp, d)
    return mgr.dcp_fan_out_roles_for(dst_dcp, d, dst_dp_rank * dst_dcp + d, dst_dcp)


def test_routing():
    for src_dcp, dst_dcp in [(2, 8), (2, 4), (4, 8), (2, 16), (4, 16)]:
        k = dst_dcp // src_dcp
        ok = dcp_fan_out(src_dcp, src_dcp, dst_dcp, dst_dcp) == k
        kv_src_count = {}
        state_src_count = {}
        aux_writers = {}
        per_src_peers = {s: set() for s in range(src_dcp)}
        details = []
        for d in range(dst_dcp):
            info = decode_mapping(src_dcp, dst_dcp, d)
            targets = set(info.target_tp_ranks)
            ok &= info.target_tp_rank is None and info.required_dst_info_num is None
            ok &= info.required_prefill_response_num == len(targets)
            pulled_by = set()
            for s in range(src_dcp):
                kv_peer, state_peer = prefill_roles(src_dcp, s, dst_dcp, d)
                if kv_peer or state_peer:
                    pulled_by.add(s)
                    per_src_peers[s].add(d)
                kv_src_count[d] = kv_src_count.get(d, 0) + int(kv_peer)
                state_src_count[d] = state_src_count.get(d, 0) + int(state_peer)
                aux_writers[d] = aux_writers.get(d, 0) + int(state_peer)
                if kv_peer:
                    ok &= s == d % src_dcp
                if state_peer:
                    ok &= s == d // k
            ok &= pulled_by == targets
            for s in targets:
                ok &= info.required_dst_info_num_by_tp[s] == dcp_fan_out_num_dsts(
                    s, src_dcp, dst_dcp
                )
            details.append((d, sorted(targets)))
        for s in range(src_dcp):
            ok &= len(per_src_peers[s]) == dcp_fan_out_num_dsts(s, src_dcp, dst_dcp)
            kv_dsts, state_dsts = dcp_fan_out_dsts(s, src_dcp, dst_dcp)
            ok &= set(kv_dsts) | set(state_dsts) == per_src_peers[s]
        ok &= all(v == 1 for v in kv_src_count.values())
        ok &= all(v == 1 for v in state_src_count.values())
        ok &= all(v == 1 for v in aux_writers.values())
        record(
            f"routing dcp{src_dcp}->dcp{dst_dcp}",
            ok,
            k=k,
            decode_targets=details,
            peers_per_prefill_rank={s: sorted(v) for s, v in per_src_peers.items()},
        )
    # Unsupported shapes keep raising; other backends do not fan out.
    mgr = MooncakeKVManager.__new__(MooncakeKVManager)
    mgr.dcp_size, mgr.dcp_rank, mgr.attn_tp_size = 2, 0, 2
    mgr.is_mla_backend, mgr.is_hybrid_mla_backend = False, True
    raised = False
    try:
        mgr.requires_dcp_relayout(3, 0)
    except RuntimeError:
        raised = True
    mgr.supports_dcp_fan_out = False
    raised2 = False
    try:
        mgr.requires_dcp_relayout(8, 0)
    except RuntimeError:
        raised2 = True
    # A DCP-8 prefill feeding a DCP-4 decode (a fan-in) is not relaid out.
    fan_in = MooncakeKVManager.__new__(MooncakeKVManager)
    fan_in.dcp_size, fan_in.dcp_rank, fan_in.attn_tp_size = 8, 0, 8
    fan_in.is_mla_backend, fan_in.is_hybrid_mla_backend = False, True
    raised3 = False
    try:
        fan_in.requires_dcp_relayout(4, 0)
    except RuntimeError:
        raised3 = True
    record(
        "routing rejects 2->3, 8->4 and non-mooncake fan-out",
        raised and raised2 and raised3,
    )


# ---------------------------------------------------------------------------
# 2. KV + DSA index-K (+ collapsed draft) relayout, bit-exact.
# ---------------------------------------------------------------------------

P = 64
KV_WIDTHS = [656, 656, 656]  # FP8 MLA rows (3 layers)
IDX_VALUE, IDX_SCALE = 128, 4  # FP8 indexer keys + fp32 scales
N_IDX_LAYERS = 2
POOL_PAGES = 160


def build_side(arena, dcp, rank, widths, gen_pages, n_idx_layers):
    """One rank's KV entries and DSA index-K entries (zeroed)."""
    kv = [arena.alloc(POOL_PAGES * P * w) for w in widths]
    idx = [
        arena.alloc(POOL_PAGES * P * (IDX_VALUE + IDX_SCALE))
        for _ in range(n_idx_layers)
    ]
    return kv, idx


def write_rows(kv, idx, widths, rows, truth_kv, truth_idx, positions):
    """Write ground-truth token rows into physical rows ``rows`` (global
    positions ``positions``)."""
    rows = torch.as_tensor(rows, dtype=torch.int64, device=kv[0].device)
    pos = torch.as_tensor(positions, dtype=torch.int64, device=kv[0].device)
    for e, w in enumerate(widths):
        view = kv[e].view(-1, w)
        view[rows] = truth_kv[e][pos]
    pb = P * (IDX_VALUE + IDX_SCALE)
    for e in range(len(idx)):
        pages, off = rows // P, rows % P
        vals = idx[e].view(-1, pb)[:, : P * IDX_VALUE].reshape(-1, P, IDX_VALUE)
        scl = idx[e].view(-1, pb)[:, P * IDX_VALUE :].reshape(-1, P, IDX_SCALE)
        vals[pages, off] = truth_idx[e][0][pos]
        scl[pages, off] = truth_idx[e][1][pos]


def run_kv_case(
    src_dcp,
    dst_dcp,
    n_tokens,
    decode_prefix_len,
    chunk_tokens,
    num_draft,
    use_pack,
    seed,
    mode="per_peer",
    record_result=True,
    windowed=False,
):
    """mode: "per_peer" (send_kvcache_dcp_fan_out per KV peer), "batched"
    (_dcp_fan_out_batch_send per segment, pack sized for the batch) or
    "batched_small_pack" (pack sized per peer: the batch must fall back to
    the per-peer path, as the transfer worker does). windowed: the worker gets
    the whole transfer as one chunk and cuts it into pack windows of
    chunk_tokens (_dcp_fan_out_windows), instead of the chunks arriving cut."""
    device = torch.device("cuda")
    g = torch.Generator(device="cpu").manual_seed(seed)
    k = dst_dcp // src_dcp
    widths = KV_WIDTHS + [656] * num_draft
    arena = Arena(device)
    truth_kv = [
        torch.randint(0, 256, (n_tokens, w), generator=g, dtype=torch.uint8).to(device)
        for w in widths
    ]
    truth_idx = [
        (
            torch.randint(
                0, 256, (n_tokens, IDX_VALUE), generator=g, dtype=torch.uint8
            ).to(device),
            torch.randint(
                0, 256, (n_tokens, IDX_SCALE), generator=g, dtype=torch.uint8
            ).to(device),
        )
        for _ in range(N_IDX_LAYERS)
    ]
    rng = np.random.default_rng(seed)

    def page_ids(n, run_start, run_len):
        # Distinct page ids: a physically consecutive run (merged blocks)
        # followed by scattered pages.
        run = np.arange(run_start, run_start + run_len, dtype=np.int64)
        rest = np.setdiff1d(np.arange(POOL_PAGES, dtype=np.int64), run)
        ids = np.concatenate((run, rng.permutation(rest)[: n - run_len]))
        assert len(set(ids.tolist())) == n
        return ids

    # Prefill: virtual pages of P * src_dcp tokens, the same page id on each rank.
    n_src_pages = -(-n_tokens // (P * src_dcp))
    src_page_ids = page_ids(n_src_pages, 3, n_src_pages // 2)
    n_dst_pages = -(-n_tokens // (P * dst_dcp))
    dst_page_ids = page_ids(n_dst_pages, 100, n_dst_pages // 3)

    positions = np.arange(n_tokens, dtype=np.int64)

    def widened(page_ids, dcp):
        vps = P * dcp
        return page_ids[positions // vps] * vps + positions % vps

    # (a) prefill: rows by the DCP owner rule on the prefill geometry.
    src_slots = widened(src_page_ids, src_dcp)
    src = []
    for s in range(src_dcp):
        kv, idx = build_side(arena, src_dcp, s, widths, POOL_PAGES, N_IDX_LAYERS)
        own = (src_slots % src_dcp) == s
        rows = dcp_local_row(torch.as_tensor(src_slots[own]), src_dcp).numpy()
        write_rows(kv, idx, widths, rows, truth_kv, truth_idx, positions[own])
        src.append((kv, idx))
    # (b) native DCP-kN decode layout: what a native DCP-kN prefill holds and a
    # matched page copy delivers. Prefix rows (< decode_prefix_len) are the
    # decode's own cache in both worlds; the transfer must not touch them.
    dst_slots = widened(dst_page_ids, dst_dcp)
    expected, actual = [], []
    for d in range(dst_dcp):
        own = ((dst_slots % dst_dcp) == d) & (positions >= decode_prefix_len)
        rows = dcp_local_row(torch.as_tensor(dst_slots[own]), dst_dcp).numpy()
        ekv, eidx = build_side(arena, dst_dcp, d, widths, POOL_PAGES, N_IDX_LAYERS)
        write_rows(ekv, eidx, widths, rows, truth_kv, truth_idx, positions[own])
        expected.append((ekv, eidx))
        actual.append(build_side(arena, dst_dcp, d, widths, POOL_PAGES, N_IDX_LAYERS))

    transfer_log = []
    pack_buffers = None
    if use_pack:
        from sglang.srt.disaggregation.common.dcp_pack import init_dcp_pack_buffers

        pack_kv_args = SimpleNamespace(
            kv_item_lens=[w * P for w in widths],
            page_size=P,
            num_draft_entries=num_draft,
            dsa_index_k_token_bytes=(IDX_VALUE, IDX_SCALE),
            state_types=[StateType.DSA],
            state_item_lens=[[P * (IDX_VALUE + IDX_SCALE)] * N_IDX_LAYERS],
            gpu_id=torch.cuda.current_device(),
        )
        # Sized as _init_dcp_pack_buffers_once sizes a fan-out pack buffer
        # (batched: every KV peer's rows of a segment).
        pack_rows = (
            -(-chunk_tokens // src_dcp) + k
            if mode == "batched"
            else -(-chunk_tokens // dst_dcp) + 1
        )
        pack_buffers = init_dcp_pack_buffers(
            lambda ptr, size: None,
            pack_kv_args,
            1,
            1,
            pack_rows,
            device_type="cuda",
            include_draft=True,
        )
        for buf in pack_buffers:
            arena.register(buf.buffer)

    t_send = 0.0
    n_blocks = 0
    n_bytes = 0
    batched = mode != "per_peer"
    binfo = {
        "segments": 0,
        "fallback_segments": 0,
        "peers_per_segment": set(),
        "prejit_done": None,
        "windows": 0,
    }

    def new_manager(s, kv, idx):
        mgr = make_manager(
            arena,
            dcp_size=src_dcp,
            dcp_rank=s,
            page_size=P,
            kv_ptrs=[t.data_ptr() for t in kv],
            kv_item_lens=[w * P for w in widths],
            num_draft=num_draft,
            draft_collapsed=True,
            state_types=[StateType.DSA],
            state_ptrs=[[t.data_ptr() for t in idx]],
            state_item_lens=[[P * (IDX_VALUE + IDX_SCALE)] * N_IDX_LAYERS],
            state_dims=[[]],
            state_conv_groups=[[]],
            state_outer=[[]],
            state_layer_ids=[[]],
            dsa_token_bytes=(IDX_VALUE, IDX_SCALE),
            pack_buffers=pack_buffers,
            transfer_log=transfer_log,
        )
        mgr._dcp_pack_max_tokens = chunk_tokens if windowed else None
        return mgr

    def register(mgr, d):
        akv, aidx = actual[d]
        info = KVArgsRegisterInfo(
            room="None",
            endpoint="x",
            dst_port=0,
            mooncake_session_id=f"d{d}",
            dst_kv_ptrs=[t.data_ptr() for t in akv],
            dst_aux_ptrs=[],
            dst_state_data_ptrs=[[t.data_ptr() for t in aidx]],
            dst_tp_rank=8 * 1 + d,
            dst_attn_tp_size=dst_dcp,
            dst_kv_item_len=widths[0] * P,
            dst_state_item_lens=[[P * (IDX_VALUE + IDX_SCALE)] * N_IDX_LAYERS],
            dst_state_dim_per_tensor=[[]],
            dst_kv_layer_ids=[],
            dst_state_layer_ids=[[]],
            dst_dcp_size=dst_dcp,
            dst_dcp_rank=d,
            dst_kv_item_lens=[w * P for w in widths],
            dst_draft_rows_dcp_collapsed=True,
        )
        info.requires_dcp_relayout = mgr.requires_dcp_relayout(dst_dcp, d)
        info.dcp_token_item_lens = mgr.prepare_dcp_token_item_lens(
            [widths[0] * P] * len(KV_WIDTHS) + [None] * num_draft,
            dst_dcp,
            draft_rows_collapsed=True,
        )
        reject = mgr._register_dcp_fan_out_peer(info)
        assert reject is None, reject
        assert info.dcp_fan_out == k
        mgr.decode_kv_args_table[f"d{d}"] = info
        add_peer(mgr, info)
        return info

    def chunks():
        # Chunks of the transfer, as _send_kv_chunk cuts them: from the
        # decode prefix, page-aligned (prefill virtual page) boundaries.
        start = decode_prefix_len
        pages_sent = 0
        vps = P * src_dcp
        if windowed:
            # One chunk: the worker cuts it into pack windows itself.
            yield src_page_ids[start // vps : -(-n_tokens // vps)], 0, n_tokens - start
            return
        while start < n_tokens:
            end = min(n_tokens, start + chunk_tokens)
            first_page = start // vps
            last_page = -(-end // vps)
            chunk_pages = src_page_ids[first_page:last_page]
            yield chunk_pages, pages_sent, end - start
            pages_sent += len(chunk_pages)
            start = end

    dst_pages_sent = dst_page_ids[decode_prefix_len // (P * dst_dcp) :].astype(np.int32)

    def send_per_peer(mgr, d, info, chunk_pages, pages_sent, num_tokens):
        return mgr.send_kvcache_dcp_fan_out(
            f"d{d}",
            info,
            chunk_pages.astype(np.int32),
            dst_pages_sent,
            src_page_offset=pages_sent,
            decode_prefix_len=decode_prefix_len,
            num_kv_tokens=num_tokens,
            executor=None,
            pack_buffer=pack_buffers[0] if pack_buffers else None,
        )

    def whole_chunk(chunk_pages, pages_sent, num_tokens):
        return TransferKVChunk(
            room=1,
            prefill_kv_indices=chunk_pages.astype(np.int32),
            index_slice=slice(pages_sent, pages_sent + len(chunk_pages)),
            is_last_chunk=True,
            prefill_aux_index=None,
            state_indices=None,
            num_kv_tokens=num_tokens,
        )

    def send_peer(mgr, d, info, chunk_pages, pages_sent, num_tokens):
        # The transfer worker's per-peer path: window by window when windowed.
        if not windowed:
            return send_per_peer(mgr, d, info, chunk_pages, pages_sent, num_tokens)
        windows = mgr._dcp_fan_out_windows(
            whole_chunk(chunk_pages, pages_sent, num_tokens), info
        )
        binfo["windows"] = max(binfo["windows"], len(windows))
        for pages, src_page_offset, n in windows:
            rc = send_per_peer(mgr, d, info, chunk_pages[pages], src_page_offset, n)
            if rc != 0:
                return rc
        return 0

    def account(before):
        nonlocal n_blocks, n_bytes
        for entry in transfer_log[before:]:
            n_blocks += entry[2]
            n_bytes += entry[3]

    for s in range(src_dcp):
        kv, idx = src[s]
        if not batched:
            for d in range(dst_dcp):
                mgr = new_manager(s, kv, idx)
                info = register(mgr, d)
                if not info.dcp_kv_peer:
                    continue
                for chunk_pages, pages_sent, num_tokens in chunks():
                    t0 = time.perf_counter()
                    before = len(transfer_log)
                    rc = send_peer(mgr, d, info, chunk_pages, pages_sent, num_tokens)
                    torch.cuda.synchronize()
                    t_send += time.perf_counter() - t0
                    account(before)
                    assert rc == 0
            continue
        # Batched: one manager per prefill rank, every decode rank registered
        # (state-only peers included), one call per segment, as the transfer
        # worker does it.
        mgr = new_manager(s, kv, idx)
        infos = {d: register(mgr, d) for d in range(dst_dcp)}
        binfo["prejit_done"] = mgr._dcp_fan_out_prejit_done
        reqs = [
            SimpleNamespace(
                is_dummy=False,
                mooncake_session_id=f"d{d}",
                dst_kv_indices=dst_pages_sent,
                decode_prefix_len=decode_prefix_len,
            )
            for d in range(dst_dcp)
        ]
        kv_peer_ids = {f"d{d}" for d, info in infos.items() if info.dcp_kv_peer}
        first_kv_peer = next(info for info in infos.values() if info.dcp_kv_peer)

        def batch_send(kv_chunk):
            if windowed:
                return mgr._dcp_fan_out_batch_send_windows(
                    kv_chunk, reqs, 0, first_kv_peer
                )
            return mgr._dcp_fan_out_batch_send(kv_chunk, reqs, 0)

        for chunk_pages, pages_sent, num_tokens in chunks():
            kv_chunk = whole_chunk(chunk_pages, pages_sent, num_tokens)
            if windowed:
                binfo["windows"] = len(
                    mgr._dcp_fan_out_windows(kv_chunk, first_kv_peer)
                )
            t0 = time.perf_counter()
            before = len(transfer_log)
            rcs = batch_send(kv_chunk)
            if rcs is None:
                # The transfer worker's fallback: every KV peer per peer.
                binfo["fallback_segments"] += 1
                for d, info in infos.items():
                    if info.dcp_kv_peer:
                        assert (
                            send_peer(mgr, d, info, chunk_pages, pages_sent, num_tokens)
                            == 0
                        )
            else:
                binfo["segments"] += 1
                binfo["peers_per_segment"].add(len(rcs))
                assert set(rcs) == kv_peer_ids, (sorted(rcs), sorted(kv_peer_ids))
                assert all(rc == 0 for rc in rcs.values()), rcs
            torch.cuda.synchronize()
            t_send += time.perf_counter() - t0
            account(before)
            if rcs is not None:
                # A re-enqueued chunk (staging defer) keeps its results and
                # sends nothing again.
                before = len(transfer_log)
                assert batch_send(kv_chunk) is rcs
                assert len(transfer_log) == before
                # One pointer plan per KV peer, built once for all segments.
                assert set(mgr._dcp_fan_out_peer_plans) == kv_peer_ids
        for pool in mgr._dcp_fan_out_pools.values():
            pool.shutdown(wait=True)
    torch.cuda.synchronize()
    mism = []
    for d in range(dst_dcp):
        for which, (a_list, e_list) in enumerate(
            ((actual[d][0], expected[d][0]), (actual[d][1], expected[d][1]))
        ):
            for e, (a, b) in enumerate(zip(a_list, e_list)):
                if not torch.equal(a, b):
                    diff = int((a != b).sum().item())
                    mism.append(("kv" if which == 0 else "idx", d, e, diff))
    expected_bytes = (
        sum(int((positions >= decode_prefix_len).sum()) * w for w in widths)
        + int((positions >= decode_prefix_len).sum())
        * (IDX_VALUE + IDX_SCALE)
        * N_IDX_LAYERS
    )
    if not batched and not record_result:
        return {
            "blocks": n_blocks,
            "bytes": n_bytes,
            "bitwise_ok": not mism and n_bytes == expected_bytes,
            "windows": binfo["windows"],
        }
    if not batched:
        record(
            f"kv+indexK fan-out dcp{src_dcp}->dcp{dst_dcp} n={n_tokens} prefix={decode_prefix_len} "
            f"chunk={chunk_tokens} draft={num_draft} pack={use_pack}",
            not mism and n_bytes == expected_bytes,
            mismatches=mism[:8],
            rdma_blocks=n_blocks,
            rdma_bytes=n_bytes,
            expected_bytes=expected_bytes,
            send_ms=round(t_send * 1e3, 2),
        )
        return {"blocks": n_blocks, "bytes": n_bytes}
    want_fallback = mode == "batched_small_pack"
    activation_ok = (
        binfo["fallback_segments"] > 0 and binfo["segments"] == 0
        if want_fallback
        else binfo["fallback_segments"] == 0
        and binfo["segments"] > 0
        and binfo["peers_per_segment"] == {k}
    )
    return {
        "blocks": n_blocks,
        "bytes": n_bytes,
        "mismatches": mism[:8],
        "expected_bytes": expected_bytes,
        "send_ms": round(t_send * 1e3, 2),
        "bitwise_ok": not mism and n_bytes == expected_bytes,
        "activation_ok": activation_ok,
        "segments": binfo["segments"],
        "fallback_segments": binfo["fallback_segments"],
        "peers_per_segment": sorted(binfo["peers_per_segment"]),
        "prejit_done": binfo["prejit_done"],
        "windows": binfo["windows"],
    }


def run_batched_case(
    src_dcp, dst_dcp, n_tokens, decode_prefix_len, chunk_tokens, num_draft, seed
):
    """Batched send vs the native layout (bitwise), and vs the per-peer path
    on the same geometry (same blocks and bytes)."""
    ref = run_kv_case(
        src_dcp,
        dst_dcp,
        n_tokens,
        decode_prefix_len,
        chunk_tokens,
        num_draft,
        True,
        seed,
        mode="per_peer",
        record_result=False,
    )
    got = run_kv_case(
        src_dcp,
        dst_dcp,
        n_tokens,
        decode_prefix_len,
        chunk_tokens,
        num_draft,
        True,
        seed,
        mode="batched",
    )
    ok = (
        got["bitwise_ok"]
        and got["activation_ok"]
        and ref["bitwise_ok"]
        and got["bytes"] == ref["bytes"]
        and got["blocks"] == ref["blocks"]
    )
    record(
        f"batched kv+indexK fan-out dcp{src_dcp}->dcp{dst_dcp} n={n_tokens} "
        f"prefix={decode_prefix_len} chunk={chunk_tokens} draft={num_draft}",
        ok,
        per_peer_blocks=ref["blocks"],
        per_peer_bytes=ref["bytes"],
        **got,
    )


def run_batched_fallback_case(seed=11):
    """A pack sized per peer cannot hold the batch: every segment falls back
    to the per-peer path, still bitwise."""
    got = run_kv_case(2, 8, 5000, 0, 2048, 0, True, seed, mode="batched_small_pack")
    record(
        "batched fan-out falls back to per peer when the pack is too small",
        got["bitwise_ok"] and got["activation_ok"],
        **got,
    )


def run_windowed_case(n_tokens, decode_prefix_len, num_draft, seed, chunk=2048):
    """The worker cuts a whole transfer into pack windows (_dcp_fan_out_windows):
    the per-peer and batched paths stay bitwise and send what the same transfer
    sends when it arrives pre-cut into chunks of the window size."""
    args = (2, 8, n_tokens, decode_prefix_len, chunk, num_draft, True, seed)
    ref = run_kv_case(*args, mode="per_peer", record_result=False)
    per_peer = run_kv_case(*args, mode="per_peer", record_result=False, windowed=True)
    batched = run_kv_case(*args, mode="batched", windowed=True)
    want_windows = -(-(n_tokens - decode_prefix_len) // chunk)
    ok = (
        ref["bitwise_ok"]
        and per_peer["bitwise_ok"]
        and batched["bitwise_ok"]
        and batched["activation_ok"]
        and per_peer["windows"] == batched["windows"] == want_windows > 1
        and per_peer["bytes"] == batched["bytes"] == ref["bytes"]
        and per_peer["blocks"] == ref["blocks"]
    )
    record(
        f"windowed fan-out dcp2->dcp8 n={n_tokens} prefix={decode_prefix_len} "
        f"window={chunk} draft={num_draft} (per peer and batched)",
        ok,
        windows=batched["windows"],
        ref_blocks=ref["blocks"],
        per_peer_blocks=per_peer["blocks"],
        batched_blocks=batched["blocks"],
        bytes=batched["bytes"],
    )


def _n_variants(fn):
    """Compiled variants of a Triton JIT function (None if not introspectable)."""
    caches = getattr(fn, "device_caches", None)
    if isinstance(caches, dict):
        total = 0
        for v in caches.values():
            kc = v[0] if isinstance(v, (tuple, list)) else v
            if not isinstance(kc, dict):
                return None
            total += len(kc)
        return total
    cache = getattr(fn, "cache", None)
    if isinstance(cache, dict):
        return sum(len(v) for v in cache.values() if isinstance(v, dict))
    return None


def test_pack_kernel_and_prejit(seed=5):
    """The fused paged-row pack kernel equals a torch gather bitwise (token-
    linear and paged entries, copy units 4 and 1, 1 / 17 / 4099 rows), and
    after the pre-JIT no row count compiles a new variant."""
    from sglang.kernels.ops.kvcache import pd_dcp_gather as G
    from sglang.srt.disaggregation.common.dcp_pack import (
        pack_fan_out_rows,
        prejit_fan_out_pack,
    )
    from sglang.srt.disaggregation.common.staging_buffer import StagingBuffer

    dev = torch.device("cuda", torch.cuda.current_device())
    kern = G._copy_paged_rows_into_pack_kernel
    v0 = _n_variants(kern)
    t0 = time.perf_counter()
    prejit_fan_out_pack(dev)
    prejit_ms = (time.perf_counter() - t0) * 1e3
    v1 = _n_variants(kern)
    g = torch.Generator(device="cpu").manual_seed(seed)
    rng = np.random.default_rng(seed)
    ps, pages = 64, 40
    page_bytes = ps * (IDX_VALUE + IDX_SCALE)
    kv = torch.randint(0, 256, (pages * ps * 656,), generator=g, dtype=torch.uint8).to(
        dev
    )
    idx = torch.randint(
        0, 256, (pages * page_bytes,), generator=g, dtype=torch.uint8
    ).to(dev)
    odd = torch.randint(0, 256, (pages * ps * 3,), generator=g, dtype=torch.uint8).to(
        dev
    )
    layouts = {
        "unit4": [
            (kv.data_ptr(), 656, 656, 656 * ps, ps, kv),
            (idx.data_ptr(), IDX_VALUE, IDX_VALUE, page_bytes, ps, idx),
            (
                idx.data_ptr() + ps * IDX_VALUE,
                IDX_SCALE,
                IDX_SCALE,
                page_bytes,
                ps,
                idx,
            ),
        ],
        "unit1": [(odd.data_ptr(), 3, 3, 3 * ps, ps, odd)],
    }
    mism = []
    for name, entries in layouts.items():
        for n in (1, 17, 4099):
            rows = rng.integers(0, pages * ps, size=n).astype(np.int64)
            row_bytes_total = sum(e[1] for e in entries)
            buf = StagingBuffer(n * row_bytes_total + 64, str(dev), dev.index)
            packed = pack_fan_out_rows(buf, rows, [e[:5] for e in entries])
            if packed is None:
                mism.append((name, n, "no fit"))
                continue
            r = torch.as_tensor(rows, device=dev)
            for (ptr, rb, rs, pstride, prows, t), pp in zip(entries, packed):
                base = ptr - t.data_ptr()
                starts = base + (r // prows) * pstride + (r % prows) * rs
                ref = t[
                    (starts[:, None] + torch.arange(rb, device=dev)[None, :]).reshape(
                        -1
                    )
                ]
                off = pp - buf.get_ptr()
                got = buf.buffer[off : off + n * rb]
                if not torch.equal(got, ref):
                    mism.append((name, n, rb, int((got != ref).sum().item())))
    torch.cuda.synchronize()
    v2 = _n_variants(kern)
    # Both pack dtypes are compiled after the pre-JIT (an earlier KV-peer
    # registration in this process may have compiled them already), and no
    # row count compiles a new variant at send time.
    variants_ok = v1 is None or (v1 >= 2 and v2 == v1)
    record(
        "fan-out fused pack kernel == torch gather (n=1/17/4099, unit 4/1); pre-JIT covers every row count",
        not mism and variants_ok,
        mismatches=mism[:8],
        variants_before=v0,
        variants_after_prejit=v1,
        variants_after_sends=v2,
        prejit_ms=round(prejit_ms, 1),
    )


# ---------------------------------------------------------------------------
# 3. KDA state (FP32 SSM + conv) TP-N -> TP-kN head re-split, DFLASH draft
#    ring and the request floor row, through maybe_send_extra.
# ---------------------------------------------------------------------------


def kda_shapes(tp, H=32, hd=128, Hk=32, hdk=128, K=4):
    from sglang.srt.configs.mamba_utils import KimiLinearStateShape

    shape = KimiLinearStateShape.create(
        tp_world_size=tp,
        num_heads=H,
        head_dim=hd,
        num_k_heads=Hk,
        head_k_dim=hdk,
        conv_kernel_size=K,
    )
    return shape


def shard_conv(full, groups, tp, r):
    """TP rank r's [K-1, sum(g / tp)] conv state from the full [K-1, sum(g)]."""
    parts, off = [], 0
    for gsz in groups:
        w = gsz // tp
        parts.append(full[:, off + r * w : off + (r + 1) * w])
        off += gsz
    return torch.cat(parts, dim=1).contiguous()


def test_state_and_ring(src_dcp=2, dst_dcp=8, seed=7):
    device = torch.device("cuda")
    k = dst_dcp // src_dcp
    g = torch.Generator(device="cpu").manual_seed(seed)
    arena = Arena(device)
    n_layers, n_slots = 3, 5
    s_shape = kda_shapes(src_dcp)
    d_shape = kda_shapes(dst_dcp)
    full = kda_shapes(1)
    groups = list(full.conv_shard_groups)
    Km1 = full.conv[0][0]
    conv_full = [
        torch.randn(Km1, full.conv[0][1], generator=g, dtype=torch.float32).to(device)
        for _ in range(n_layers)
    ]
    temp_full = [
        torch.randn(*full.temporal, generator=g, dtype=torch.float32).to(device)
        for _ in range(n_layers)
    ]
    src_slot, dst_slot = 3, 1

    def pool(shape):
        conv = [
            torch.zeros(n_slots, *shape.conv[0], dtype=torch.float32, device=device)
            for _ in range(n_layers)
        ]
        temp = [
            torch.zeros(n_slots, *shape.temporal, dtype=torch.float32, device=device)
            for _ in range(n_layers)
        ]
        for t in conv + temp:
            arena.register(t)
        return conv, temp

    def mamba_meta(conv, temp, shape):
        # Mirrors MambaPool: tensor-major x layer; conv slices axis 1 of a
        # [K-1, dim] slot (outer count K-1), temporal axis 0.
        ptrs = [t.data_ptr() for t in conv] + [t.data_ptr() for t in temp]
        item_lens = [t[0].nbytes for t in conv] + [t[0].nbytes for t in temp]
        dims = [shape.conv[0][1]] * n_layers + [shape.temporal[0]] * n_layers
        groups_ = [list(shape.conv_shard_groups)] * n_layers + [None] * n_layers
        outer = [shape.conv[0][0]] * n_layers + [1] * n_layers
        layer_ids = list(range(n_layers)) * 2
        return ptrs, item_lens, dims, groups_, outer, layer_ids

    # DFLASH draft ring: rows_per_req per DCP rank, ring rows of one item each.
    window_left, block = 127, 8
    ring_w = 656
    seq_len = 3000
    req_rows = 4
    # The ring is position-matched; every rank owns positions p % dcp == rank.
    ring_truth = torch.randint(
        0, 256, (seq_len, ring_w), generator=g, dtype=torch.uint8
    ).to(device)

    class _Pool:
        page_size = 1

        def maybe_get_custom_mem_pool(self):
            return None

    def make_ring(dcp, rank):
        rpr = draft_kv_ring_rows_per_req(
            window_left=window_left, block_size=block, dcp_size=dcp
        )
        ring = DFlashDraftKVRing(
            rows_per_req=rpr,
            dcp_size=dcp,
            req_to_token_rows=req_rows,
            device="cpu",
            window_left=window_left,
            dcp_rank=rank,
            pool=_Pool(),
        )
        buf = torch.zeros(
            (1 + req_rows * rpr), ring_w, dtype=torch.uint8, device=device
        )
        arena.register(buf)
        return ring, buf

    # Domino corrector ring (CorrectorContext): one DCP-1 window per request,
    # the same on every rank of both sides.
    corr_window, corr_w = 64, 48
    corr_truth = torch.randint(
        0, 256, (seq_len, corr_w), generator=g, dtype=torch.uint8
    ).to(device)

    def make_corrector():
        ring = DFlashDraftKVRing(
            rows_per_req=corr_window,
            req_to_token_rows=req_rows,
            window_left=corr_window - 1,
            dcp_size=1,
            dcp_rank=0,
            pool=_Pool(),
            device="cpu",
        )
        buf = torch.zeros(
            (1 + req_rows * corr_window), corr_w, dtype=torch.uint8, device=device
        )
        arena.register(buf)
        return ring, buf

    def corrector_rows(ring, req):
        pos = torch.arange(seq_len - corr_window, seq_len)
        return pos, ring.locs(torch.full_like(pos, req), pos).to(device)

    src_req, dst_req = 2, 0
    srcs = []
    for s in range(src_dcp):
        conv, temp = pool(s_shape)
        for l in range(n_layers):
            conv[l][src_slot] = shard_conv(conv_full[l], groups, src_dcp, s)
            h = full.temporal[0] // src_dcp
            temp[l][src_slot] = temp_full[l][s * h : (s + 1) * h]
        ring, rbuf = make_ring(src_dcp, s)
        # The prefill wrote every position it owns (the whole window here).
        pos = torch.arange(seq_len - ring.span, seq_len)
        own = pos[pos % src_dcp == s]
        rows = ring.locs(torch.full_like(own, src_req), own) // src_dcp
        rbuf[rows.to(device)] = ring_truth[own.to(device)]
        ring.min_pos[src_req] = 1234
        floor = ring.min_pos.clone().to(device)
        arena.register(floor)
        cring, cbuf = make_corrector()
        cpos, crows = corrector_rows(cring, src_req)
        cbuf[crows] = corr_truth[cpos.to(device)]
        cring.min_pos[src_req] = 1500
        cfloor = cring.min_pos.clone().to(device)
        arena.register(cfloor)
        srcs.append((conv, temp, ring, rbuf, floor, cring, cbuf, cfloor))

    mism = []
    calls = {}
    for d in range(dst_dcp):
        conv_d, temp_d = pool(d_shape)
        ring_d, rbuf_d = make_ring(dst_dcp, d)
        floor_d = torch.zeros(req_rows, dtype=torch.int32, device=device)
        arena.register(floor_d)
        cring_d, cbuf_d = make_corrector()
        cfloor_d = torch.zeros(req_rows, dtype=torch.int32, device=device)
        arena.register(cfloor_d)
        dptrs, dlens, ddims, _, _, dlayers = mamba_meta(conv_d, temp_d, d_shape)
        for s in range(src_dcp):
            conv, temp, ring, rbuf, floor, cring, cbuf, cfloor = srcs[s]
            sptrs, slens, sdims, sgroups, souter, slayers = mamba_meta(
                conv, temp, s_shape
            )
            log = []
            state_types = [
                StateType.MAMBA,
                StateType.CORRECTOR_RING,
                StateType.REQUEST_ROW,
                StateType.DRAFT_RING,
                StateType.REQUEST_ROW,
            ]
            mgr = make_manager(
                arena,
                dcp_size=src_dcp,
                dcp_rank=s,
                page_size=P,
                kv_ptrs=[],
                kv_item_lens=[],
                num_draft=0,
                draft_collapsed=True,
                state_types=state_types,
                state_ptrs=[
                    sptrs,
                    [cbuf.data_ptr()],
                    [cfloor.data_ptr()],
                    [rbuf.data_ptr()],
                    [floor.data_ptr()],
                ],
                state_item_lens=[slens, [corr_w], [4], [ring_w], [4]],
                state_dims=[sdims, [], [], [], []],
                state_conv_groups=[sgroups, [], [], [], []],
                state_outer=[souter, [], [], [], []],
                state_layer_ids=[slayers, [], [], [], []],
                dsa_token_bytes=None,
                pack_buffers=None,
                transfer_log=[],
                key_log=log,
            )
            info = KVArgsRegisterInfo(
                room="None",
                endpoint="x",
                dst_port=0,
                mooncake_session_id=f"d{d}",
                dst_kv_ptrs=[],
                dst_aux_ptrs=[],
                dst_state_data_ptrs=[
                    dptrs,
                    [cbuf_d.data_ptr()],
                    [cfloor_d.data_ptr()],
                    [rbuf_d.data_ptr()],
                    [floor_d.data_ptr()],
                ],
                dst_tp_rank=dst_dcp * 1 + d,
                dst_attn_tp_size=dst_dcp,
                dst_kv_item_len=0,
                dst_state_item_lens=[dlens, [corr_w], [4], [ring_w], [4]],
                dst_state_dim_per_tensor=[ddims, [], [], [], []],
                dst_kv_layer_ids=[],
                dst_state_layer_ids=[dlayers, [], [], [], []],
                dst_dcp_size=dst_dcp,
                dst_dcp_rank=d,
                dst_draft_rows_dcp_collapsed=True,
            )
            info.requires_dcp_relayout = mgr.requires_dcp_relayout(dst_dcp, d)
            reject = mgr._register_dcp_fan_out_peer(info)
            assert reject is None, reject
            if not (info.dcp_kv_peer or info.dcp_state_peer):
                continue  # this prefill rank is not a peer of d at all
            add_peer(mgr, info)
            req = SimpleNamespace(
                mooncake_session_id=f"d{d}",
                room=1,
                dst_state_indices=[
                    [dst_slot],
                    list(cring_d.transfer_rows(dst_req, seq_len)),
                    [dst_req],
                    list(ring_d.transfer_rows(dst_req, seq_len)),
                    [dst_req],
                ],
            )
            src_state_indices = [
                [src_slot],
                list(cring.transfer_rows(src_req, seq_len)),
                [src_req],
                list(ring.transfer_rows(src_req, seq_len)),
                [src_req],
            ]
            rc = mgr.maybe_send_extra(req, src_state_indices, None, info)
            assert rc == 0, rc
            calls[(s, d)] = sorted({c[1] for c in log})
        torch.cuda.synchronize()
        # Native TP-kN / DCP-kN reference.
        for l in range(n_layers):
            exp_conv = shard_conv(conv_full[l], groups, dst_dcp, d)
            h = full.temporal[0] // dst_dcp
            exp_temp = temp_full[l][d * h : (d + 1) * h]
            if not torch.equal(conv_d[l][dst_slot], exp_conv):
                mism.append(("conv", d, l))
            if not torch.equal(temp_d[l][dst_slot], exp_temp):
                mism.append(("ssm", d, l))
            others = [i for i in range(n_slots) if i != dst_slot]
            if conv_d[l][others].abs().sum() != 0 or temp_d[l][others].abs().sum() != 0:
                mism.append(("other-slot-written", d, l))
        exp_ring = torch.zeros_like(rbuf_d)
        pos = torch.arange(max(0, seq_len - window_left - 1), seq_len)
        own = pos[pos % dst_dcp == d]
        rows = ring_d.locs(torch.full_like(own, dst_req), own) // dst_dcp
        exp_ring[rows.to(device)] = ring_truth[own.to(device)]
        if not torch.equal(rbuf_d, exp_ring):
            mism.append(("ring", d, int((rbuf_d != exp_ring).any(dim=1).sum())))
        if int(floor_d[dst_req]) != 1234 or int(floor_d.sum()) != 1234:
            mism.append(("floor", d))
        # The whole corrector window on every decode rank, nothing else.
        exp_corr = torch.zeros_like(cbuf_d)
        cpos, crows = corrector_rows(cring_d, dst_req)
        exp_corr[crows] = corr_truth[cpos.to(device)]
        if not torch.equal(cbuf_d, exp_corr):
            mism.append(("corrector", d, int((cbuf_d != exp_corr).any(dim=1).sum())))
        if int(cfloor_d[dst_req]) != 1500 or int(cfloor_d.sum()) != 1500:
            mism.append(("corrector-floor", d))
    # Each decode rank: MAMBA from exactly prefill d // k; the rings and the
    # floors from d % N.
    routing_ok = True
    for d in range(dst_dcp):
        for s in range(src_dcp):
            got = calls.get((s, d), [])
            want_kv = s == d % src_dcp
            want_state = s == d // k
            routing_ok &= (str(StateType.MAMBA) in got) == want_state
            routing_ok &= (str(StateType.DRAFT_RING) in got) == want_kv
            routing_ok &= (str(StateType.CORRECTOR_RING) in got) == want_kv
            routing_ok &= (str(StateType.REQUEST_ROW) in got) == want_kv
    record(
        f"KDA conv+SSM TP{src_dcp}->TP{dst_dcp} + draft ring + corrector ring + floors "
        "via maybe_send_extra",
        not mism and routing_ok,
        mismatches=mism[:8],
        routing_ok=routing_ok,
        calls={f"{s}->{d}": v for (s, d), v in sorted(calls.items())},
    )

    # The ring from the wrong (state) peer pairs no position: shows why it
    # must ride with the KV peer.
    d = 1
    ring_d, _ = make_ring(dst_dcp, d)
    wrong = d // k
    a, b = draft_kv_ring_row_pairs(
        list(srcs[wrong][2].transfer_rows(src_req, seq_len)),
        list(ring_d.transfer_rows(dst_req, seq_len)),
    )
    right = d % src_dcp
    a2, _ = draft_kv_ring_row_pairs(
        list(srcs[right][2].transfer_rows(src_req, seq_len)),
        list(ring_d.transfer_rows(dst_req, seq_len)),
    )
    n_own = int(
        (torch.arange(max(0, seq_len - window_left - 1), seq_len) % dst_dcp == d).sum()
    )
    record(
        "draft ring pairs only with the KV peer",
        len(a) == 0 and len(a2) == n_own,
        state_peer_pairs=len(a),
        kv_peer_pairs=len(a2),
        owned_positions=n_own,
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=None)
    ap.add_argument("--skip-batched", action="store_true")
    args = ap.parse_args()
    t0 = time.time()
    test_routing()
    for (src_dcp, dst_dcp), n, prefix, chunk, draft, pack in itertools.product(
        [(2, 8)], [5000, 4096 + 37], [0, 1024], [2048, 32768], [0, 1], [True, False]
    ):
        run_kv_case(
            src_dcp, dst_dcp, n, prefix, chunk, draft, pack, seed=n + prefix + chunk
        )
    for src_dcp, dst_dcp in [(2, 4), (4, 8), (2, 16)]:
        run_kv_case(
            src_dcp,
            dst_dcp,
            6000 + 11,
            0 if src_dcp == 2 else 2048,
            2048,
            0,
            True,
            seed=src_dcp * 100 + dst_dcp,
        )
    test_state_and_ring(2, 8)
    test_state_and_ring(2, 4)
    test_state_and_ring(4, 8)
    if not args.skip_batched:
        # Batched send (_dcp_fan_out_batch_send).
        test_pack_kernel_and_prejit()
        for (src_dcp, dst_dcp), n, prefix, chunk, draft in itertools.product(
            [(2, 8)], [5000, 4096 + 37], [0, 1024], [2048, 32768], [0, 1]
        ):
            run_batched_case(
                src_dcp, dst_dcp, n, prefix, chunk, draft, seed=n + prefix + chunk + 1
            )
        for src_dcp, dst_dcp in [(2, 4), (4, 8), (2, 16)]:
            run_batched_case(
                src_dcp,
                dst_dcp,
                6000 + 11,
                0 if src_dcp == 2 else 2048,
                2048,
                0,
                seed=src_dcp * 100 + dst_dcp + 1,
            )
        run_batched_fallback_case()
        for n, prefix, draft in [(5000, 0, 0), (4096 + 37, 1024, 1), (9000, 512, 1)]:
            run_windowed_case(n, prefix, draft, seed=n + prefix + 3)
    n_pass = sum(r["pass"] for r in RESULTS)
    summary = {
        "passed": n_pass,
        "failed": len(RESULTS) - n_pass,
        "seconds": round(time.time() - t0, 1),
        "results": RESULTS,
    }
    print(f"SUMMARY passed={n_pass} failed={len(RESULTS) - n_pass}")
    if args.out:
        with open(args.out, "w") as f:
            json.dump(summary, f, indent=1, default=str)
    sys.exit(0 if n_pass == len(RESULTS) else 1)


if __name__ == "__main__":
    main()
