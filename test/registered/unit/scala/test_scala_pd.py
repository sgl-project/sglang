# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical PD export and source-read retirement contracts (CPU only)."""

import threading
import unittest
from array import array
from collections import defaultdict
from concurrent.futures import Future
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import torch

from sglang.srt.configs.mamba_utils import KimiLinearStateShape
from sglang.srt.disaggregation.base.conn import KVPoll
from sglang.srt.disaggregation.common.staging_buffer import compute_grid_segments
from sglang.srt.disaggregation.common.utils import (
    DCPTokenTransferPlan,
    TransferKVChunk,
    build_dcp_token_transfer_plan,
)
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.buffers import BufferKeys
from sglang.srt.disaggregation.nixl.conn import (
    NixlKVManager,
    NixlKVSender,
    PeerBuffers,
    _NixlPostError,
    _require_posted,
)
from sglang.srt.disaggregation.nixl.transport import (
    NixlHandle,
    NixlTransport,
    Registration,
    _expand_runs,
)
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import (
    KVClassType,
    TransferBackend,
    get_kv_class,
)
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.mem_cache.allocation import alloc_paged_token_slots_decode
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
    get_kv_cache_configurator_class,
)
from sglang.srt.mem_cache.memory_pool import (
    MambaPool,
    MHATokenToKVPool,
    ReqToTokenPool,
)
from sglang.srt.mem_cache.static_kv_storage import acquire_rows
from sglang.srt.mem_cache.unified_cache.components import ComponentType
from sglang.srt.observability.trace import TraceNullContext
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.scala import build as scala_build
from sglang.srt.scala.allocator import ScalaPagedTokenToKVPoolAllocator
from sglang.srt.scala.decode import ScalaHybridMambaDecodeReqToTokenPool
from sglang.srt.scala.dense_pool import ScalaDenseMHATokenToKVPool
from sglang.srt.scala.engine import ScalaEngine
from sglang.srt.scala.hybrid_pool import (
    ScalaHybridLinearKVPool,
    ScalaHybridMambaPool,
    ScalaKimiK3HybridReqToTokenPool,
    ScalaKimiK3MLATokenToKVPool,
    ScalaKimiMLATokenToKVPool,
)
from sglang.srt.scala.kimi import (
    KIMI_LINEAR_48B_KDA_LAYER_IDS,
    KIMI_LINEAR_48B_MLA_LAYER_IDS,
)
from sglang.srt.scala.kimi_k3 import (
    KIMI_K3_KDA_LAYER_IDS,
    KIMI_K3_MLA_LAYER_IDS,
)
from sglang.srt.scala.kv_cache_configurator import ScalaKVCacheConfigurator
from sglang.srt.scala.membership import MembershipLedger, attach_membership_ledger
from sglang.srt.scala.nixl import ScalaNixlKVManager, ScalaNixlTransport
from sglang.srt.scala.paged_layout import PagedStateLayout
from sglang.srt.scala.tree_cache import ScalaUnifiedRadixCache
from sglang.srt.scala_server_args import _validate_final_runtime
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _attach_agent(manager, agent):
    """Give a bare manager the SCALA transport over a stub NIXL agent."""
    manager.agent = agent
    if isinstance(manager, ScalaNixlKVManager):
        manager.transport = ScalaNixlTransport(agent=agent)
        manager.transport.on_post = manager._track_source_read
    else:
        manager.transport = NixlTransport(agent=agent)
    manager._staging_keys = {}
    manager._peers = {}


def _register_kv(manager, peers):
    """Register the manager's canonical KV regions and import `peers`
    ({agent name: registration info}) as the bootstrap handshake does."""
    args = manager.kv_args
    manager._local_keys = BufferKeys.for_buffers(args.kv_data_ptrs, [], [])
    manager.transport.register_all(
        [
            Registration(key=key, ptr=ptr, length=length, device=-1)
            for key, ptr, length in zip(
                manager._local_keys.kv, args.kv_data_ptrs, args.kv_data_lens
            )
        ]
    )
    for name, info in peers.items():
        keys = BufferKeys.for_buffers(info.dst_kv_ptrs, [], [])
        remote = manager.transport.import_registration(
            agent_name=name,
            metadata=b"",
            bases=dict(keys.pair(info.dst_kv_ptrs, [], [])),
            devices=dict.fromkeys(keys.kv, info.gpu_id),
        )
        manager._peers[name] = PeerBuffers(remote=remote, keys=keys)
    manager.agent.register_memory.reset_mock()


def _post_read(manager, xfer, post_msg):
    """Post one transfer as the native send paths do."""
    return _require_posted(
        [manager.transport._post(xfer)], create_msg="create failed", post_msg=post_msg
    )


class TestScalaPD(unittest.TestCase):
    def test_native_pd_modules_do_not_depend_on_scala(self):
        root = Path(__file__).resolve().parents[4]
        for path in (
            "base/conn.py",
            "common/utils.py",
            "decode.py",
            "prefill.py",
            "nixl/conn.py",
        ):
            with self.subTest(path=path):
                source = (root / "python/sglang/srt/disaggregation" / path).read_text()
                # SCALA's own spellings, not the bare substring: native
                # comments use the word "scalar".
                for identifier in (
                    "sglang.srt.scala",
                    "enable_scala",
                    "scala_",
                    "Scala",
                    "SCALA",
                ):
                    self.assertNotIn(identifier, source)

    def test_scala_manager_reuses_native_args_without_extra_fields(self):
        args = SimpleNamespace(kv_data_ptrs=[1000, 2000])
        engine = Mock()
        with (
            patch.object(NixlKVManager, "__init__", return_value=None),
            patch("sglang.srt.scala.nixl.get_runtime", return_value=engine),
        ):
            manager = ScalaNixlKVManager(args, "prefill", Mock())
        self.assertIs(manager.engine, engine)
        self.assertTrue(engine.pd_enabled)
        self.assertEqual(
            vars(args),
            {"kv_data_ptrs": [1000, 2000], "kv_data_mem_kinds": ["DRAM", "DRAM"]},
        )
        self.assertEqual(manager.state_mem_kind, "DRAM")
        self.assertNotIn("completion", TransferKVChunk.__dataclass_fields__)

    def test_native_factory_selects_only_the_scala_nixl_manager(self):
        with patch(
            "sglang.srt.runtime_context.get_memory",
            return_value=SimpleNamespace(enable_scala=False),
        ):
            native = {
                kind: get_kv_class(TransferBackend.NIXL, kind) for kind in KVClassType
            }
            fake = get_kv_class(TransferBackend.FAKE, KVClassType.MANAGER)
        self.assertIs(native[KVClassType.MANAGER], NixlKVManager)
        with (
            patch(
                "sglang.srt.runtime_context.get_memory",
                return_value=SimpleNamespace(enable_scala=True),
            ),
            patch("sglang.srt.scala.state.get_runtime", return_value=None) as runtime,
        ):
            for kind in KVClassType:
                expected = (
                    ScalaNixlKVManager if kind == KVClassType.MANAGER else native[kind]
                )
                self.assertIs(get_kv_class(TransferBackend.NIXL, kind), expected)
            self.assertIs(get_kv_class(TransferBackend.FAKE, KVClassType.MANAGER), fake)
            runtime.assert_not_called()

    def test_scala_manager_requires_the_installed_runtime(self):
        with patch("sglang.srt.scala.nixl.get_runtime", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "installed SCALA runtime"):
                ScalaNixlKVManager(Mock(), "prefill", Mock())

    def test_manager_rejects_the_staging_buffer(self):
        # The completion table assumes one dequeue per chunk, and the staging
        # path puts a chunk back on its queue.
        args = SimpleNamespace(kv_data_ptrs=[1000])
        engine = SimpleNamespace(pd_enabled=False)
        with (
            patch.object(NixlKVManager, "__init__", return_value=None) as native,
            patch("sglang.srt.scala.nixl.get_runtime", return_value=engine),
            patch(
                "sglang.srt.environ.envs.SGLANG_DISAGG_STAGING_BUFFER.get",
                return_value=True,
            ),
        ):
            with self.assertRaisesRegex(ValueError, "staging"):
                ScalaNixlKVManager(args, "prefill", Mock())
        native.assert_not_called()
        self.assertFalse(engine.pd_enabled)
        self.assertEqual(vars(args), {"kv_data_ptrs": [1000]})

    def test_dcp_packing_coalesces_rows_and_keeps_each_posted_source_alive(self):
        import ctypes

        manager = self._manager()
        source = torch.arange(64, dtype=torch.int64).reshape(8, 8)
        manager.engine.families = [
            SimpleNamespace(tensors=[SimpleNamespace(host_tensors=[source])])
        ]
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[source.data_ptr()],
            kv_data_lens=[source.nbytes],
            num_draft_entries=0,
            page_size=4,
            gpu_id=3,
        )
        manager.is_mla_backend = True
        manager.src_mem_kind = "DRAM"
        manager._dcp_pack_buffers = None
        manager._dcp_pack_max_tokens = None
        _attach_agent(manager, Mock())
        manager.agent.initialize_xfer.return_value = "read"
        manager.agent.transfer.return_value = "PROC"
        manager.agent.check_xfer_state.return_value = "DONE"
        allocate = torch.empty

        def cpu_allocate(*args, **kwargs):
            self.assertEqual(kwargs.pop("pin_memory"), True)
            self.assertEqual(kwargs["device"], "cpu")
            return allocate(*args, **kwargs)

        def peer(rank):
            return SimpleNamespace(
                dst_dcp_size=2,
                dst_dcp_rank=rank,
                dst_homogeneous_mem_kind="VRAM",
                dcp_token_item_lens=[64],
                dcp_dst_region_indices=[0],
                dst_kv_ptrs=[2000],
                gpu_id=5,
            )

        def send(rows, rank, packed_source_by_dcp_rank):
            rows = np.array(rows, dtype=np.int64)
            empty = np.empty((0,), dtype=np.int64)
            plan = DCPTokenTransferPlan(
                rows, np.arange(len(rows), dtype=np.int64), empty, empty
            )
            dst_info = peer(rank)
            with patch("sglang.srt.scala.nixl.torch.empty", side_effect=cpu_allocate):
                packed = manager._pack_dcp_rank_once(
                    None, dst_info, rows, packed_source_by_dcp_rank
                )
            handles = manager.send_kvcache_dcp("peer", dst_info, plan, packed)
            self.assertEqual([handle.xfer for handle in handles], ["read"])
            descriptors = manager.agent.get_xfer_descs.call_args_list[-2].args[0]
            # Four alternating canonical rows must become ONE bulk descriptor.
            self.assertEqual(len(descriptors), 1)
            ptr, size, device = map(int, descriptors[0])
            self.assertEqual(device, 0)
            contents = np.frombuffer(ctypes.string_at(ptr, size), dtype=np.int64)
            np.testing.assert_array_equal(contents, source[rows].numpy().ravel())
            return ptr, size, packed

        with patch(
            "sglang.srt.scala.nixl.get_schedule",
            return_value=SimpleNamespace(chunked_prefill_size=4),
        ):
            _register_kv(manager, {"peer": peer(0)})
            manager._init_dcp_pack_buffers_once(2)
            # No HBM pack buffer: the worker passes pack_buffer=None.
            self.assertEqual(manager._dcp_pack_buffers, [])
            self.assertEqual(manager._dcp_pack_max_tokens, 4)
            manager.agent.register_memory.assert_not_called()

            chunk_sources = {}
            even_ptr, even_size, even_packed = send([0, 2, 4, 6], 0, chunk_sources)
            odd_ptr, _, _ = send([1, 3, 5, 7], 1, chunk_sources)
            self.assertNotEqual(even_ptr, odd_ptr)
            # Packing another rank cannot overwrite the first rank's live reads.
            np.testing.assert_array_equal(
                np.frombuffer(ctypes.string_at(even_ptr, even_size), dtype=np.int64),
                source[[0, 2, 4, 6]].numpy().ravel(),
            )
            # A second peer on DCP rank 0 reuses the packed source and its slot.
            shared_ptr, _, shared_packed = send([0, 2, 4, 6], 0, chunk_sources)
            self.assertIs(shared_packed, even_packed)
            self.assertEqual(shared_ptr, even_ptr)
            self.assertEqual(manager._source_reads.packed_cursor, 2)
            self.assertEqual(manager.agent.register_memory.call_count, 2)
            # An empty rank packs nothing and posts nothing.
            empty_sources = {}
            empty_peer = peer(0)
            none = np.empty((0,), dtype=np.int64)
            self.assertIsNone(
                manager._pack_dcp_rank_once(None, empty_peer, none, empty_sources)
            )
            self.assertEqual(
                manager.send_kvcache_dcp(
                    "peer",
                    empty_peer,
                    DCPTokenTransferPlan(none, none, none, none),
                    None,
                ),
                [],
            )
            self.assertEqual(manager._source_reads.packed_cursor, 2)
            manager.transfer_queues = [Mock()]
            chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
            manager._enqueue_transfer_chunk(chunk, 0)
            manager._finish_transfer(chunk)
            self.assertEqual(send([6, 4, 2, 0], 0, {})[0], even_ptr)
        # Stable Grace allocation is reused only after source reads retire.
        self.assertEqual(manager.agent.register_memory.call_count, 2)
        np.testing.assert_array_equal(source.numpy(), np.arange(64).reshape(8, 8))

    def test_dcp_packing_cannot_resize_a_registered_buffer(self):
        manager = self._manager()
        source = torch.arange(8, dtype=torch.int64).reshape(8, 1)
        manager.engine.families = [
            SimpleNamespace(tensors=[SimpleNamespace(host_tensors=[source])])
        ]
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[source.data_ptr()],
            kv_data_lens=[source.nbytes],
            page_size=4,
        )
        _attach_agent(manager, Mock())
        with (
            patch(
                "sglang.srt.scala.nixl.get_schedule",
                return_value=SimpleNamespace(chunked_prefill_size=4),
            ),
            self.assertRaisesRegex(RuntimeError, "chunk exceeds"),
        ):
            manager._pack_dcp_rows([source.data_ptr()], [8], np.arange(5))
        manager.agent.register_memory.assert_not_called()

    def test_dcp_packing_fail_stops_after_unknown_read_retirement(self):
        manager = self._manager()
        manager._source_reads.handles = [NixlHandle(xfer="read")]
        _attach_agent(manager, Mock())
        manager.agent.check_xfer_state.side_effect = RuntimeError("unknown state")
        manager.transfer_queues = [Mock()]
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        manager._finish_transfer(chunk)
        with self.assertRaisesRegex(RuntimeError, "unproven retirement"):
            manager._pack_dcp_rows([], [], np.array([]))

    def test_dcp_relayout_send_longer_than_capacity_is_segmented(self):
        import ctypes

        page_size, dcp_size, chunk_size = 4, 2, 6
        capacity = 8  # the chunk size rounded up to a page
        prefix_len = page_size * dcp_size  # the decode's cached prefix
        send_tokens = 5 * capacity
        host = torch.arange(prefix_len + send_tokens, dtype=torch.int64).reshape(-1, 1)
        allocate = torch.empty

        def cpu_allocate(*args, **kwargs):
            self.assertEqual(kwargs.pop("pin_memory"), True)
            self.assertEqual(kwargs["device"], "cpu")
            return allocate(*args, **kwargs)

        def build(chunked_prefill_size):
            manager = self._manager()
            manager.kv_args = SimpleNamespace(
                page_size=page_size,
                kv_data_ptrs=[host.data_ptr()],
                kv_data_lens=[host.nbytes],
                kv_item_lens=[8 * page_size],
                num_draft_entries=0,
                gpu_id=3,
            )
            manager.engine.families = [
                SimpleNamespace(tensors=[SimpleNamespace(host_tensors=[host])])
            ]
            manager._dcp_pack_buffers = None
            manager._dcp_pack_max_tokens = None
            manager.transfer_queues = [Mock()]
            _attach_agent(manager, Mock())
            manager.agent.check_xfer_state.return_value = "DONE"
            manager.decode_kv_args_table = {
                f"peer{rank}": SimpleNamespace(
                    dst_dcp_size=dcp_size,
                    dst_dcp_rank=rank,
                    dst_draft_rows_dcp_collapsed=False,
                    dcp_token_item_lens=[8],
                    requires_dcp_relayout=True,
                )
                for rank in range(dcp_size)
            }
            manager.transfer_infos = {
                1: {
                    name: SimpleNamespace(is_dummy=False)
                    for name in manager.decode_kv_args_table
                }
            }
            sender = NixlKVSender.__new__(NixlKVSender)
            sender.kv_mgr, sender.bootstrap_room = manager, 1
            schedule = SimpleNamespace(chunked_prefill_size=chunked_prefill_size)
            return manager, sender, schedule

        manager, sender, schedule = build(chunk_size)
        src_pages = np.arange(host.shape[0] // page_size, dtype=np.int32)
        dst_pages = np.arange(send_tokens // dcp_size // page_size, dtype=np.int32)

        def plan_for(peer, start, end):
            # What the native worker builds for one chunk of the request.
            first_page = start // page_size
            return build_dcp_token_transfer_plan(
                src_pages[first_page : -(-end // page_size)],
                dst_pages,
                physical_page_size=page_size,
                dcp_size=dcp_size,
                dcp_rank=peer.dst_dcp_rank,
                src_page_offset=(start - prefix_len) // page_size,
                decode_prefix_len=prefix_len,
                num_kv_tokens=end - start,
                draft_rows_collapsed=peer.dst_draft_rows_dcp_collapsed,
            )

        with (
            patch("sglang.srt.scala.nixl.get_schedule", return_value=schedule),
            patch("sglang.srt.scala.nixl.torch.empty", side_effect=cpu_allocate),
            patch(
                "sglang.srt.disaggregation.common.dcp_pack.init_dcp_pack_buffers"
            ) as native_pack_buffers,
        ):
            manager._init_dcp_pack_buffers_once(dcp_size)
            self.assertEqual(manager._dcp_pack_buffers, [])
            self.assertEqual(manager._dcp_pack_max_tokens, capacity)
            # Nothing is allocated or registered for packing until a row is packed.
            native_pack_buffers.assert_not_called()
            manager.agent.register_memory.assert_not_called()
            self.assertEqual(sender.get_max_transfer_tokens(), capacity)

            start, end = prefix_len, prefix_len + send_tokens
            # In one piece the send does not fit one packing buffer.
            with self.assertRaisesRegex(RuntimeError, "chunk exceeds"):
                manager._pack_dcp_rank_once(
                    None,
                    manager.decode_kv_args_table["peer0"],
                    plan_for(
                        manager.decode_kv_args_table["peer0"], start, end
                    ).target_src_token_indices,
                    {},
                )
            manager.agent.register_memory.assert_not_called()

            segments = compute_grid_segments(
                start, end, prefix_len, sender.get_max_transfer_tokens()
            )
            self.assertEqual(
                segments,
                [(lo, lo + capacity) for lo in range(start, end, capacity)],
            )
            sent = []
            for seg_start, seg_end in segments:
                chunk = TransferKVChunk(
                    1, np.array([0]), slice(0, 1), seg_end == end, None, None
                )
                manager._enqueue_transfer_chunk(chunk, 0)
                packed_source_by_dcp_rank = {}
                for peer in manager.decode_kv_args_table.values():
                    plan = plan_for(peer, seg_start, seg_end)
                    ptrs, rows = manager._pack_dcp_rank_once(
                        None,
                        peer,
                        plan.target_src_token_indices,
                        packed_source_by_dcp_rank,
                    )
                    np.testing.assert_array_equal(rows, np.arange(len(rows)))
                    packed = np.frombuffer(
                        ctypes.string_at(ptrs[0], 8 * len(rows)), dtype=np.int64
                    )
                    np.testing.assert_array_equal(packed, plan.target_src_token_indices)
                    sent.extend(packed.tolist())
                manager._finish_transfer(chunk)
            # Every token after the prefix went out exactly once.
            self.assertEqual(sorted(sent), list(range(start, end)))
            # One packing slot per DCP rank, reused by every segment.
            self.assertEqual(manager.agent.register_memory.call_count, dcp_size)

        for disabled in (None, 0, -1):
            with self.subTest(chunked_prefill_size=disabled):
                manager, sender, schedule = build(disabled)
                with patch("sglang.srt.scala.nixl.get_schedule", return_value=schedule):
                    manager._init_dcp_pack_buffers_once(dcp_size)
                self.assertEqual(manager._dcp_pack_buffers, [])
                self.assertIsNone(manager._dcp_pack_max_tokens)
                self.assertIsNone(sender.get_max_transfer_tokens())

    def test_rejected_post_bounds_retirement_and_fail_stops(self):
        def rejected(handle):
            raise RuntimeError("post rejected")

        for name, transfer in (("raises", rejected), ("ERR", lambda handle: "ERR")):
            with self.subTest(post=name):
                manager = self._manager()
                manager.transfer_queues = [Mock()]
                polls = []

                def check(handle):
                    polls.append(handle)
                    return "PROC"  # never reports a terminal state

                _attach_agent(
                    manager,
                    SimpleNamespace(transfer=transfer, check_xfer_state=check),
                )
                chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, 0, None)
                manager._enqueue_transfer_chunk(chunk, 0)
                (completion,) = manager._room_completions(1)
                with self.assertRaises(_NixlPostError):
                    _post_read(manager, "read", "post failed")
                # The read may have started: it stays tracked.
                self.assertEqual(
                    [h.xfer for h in manager._source_reads.handles], ["read"]
                )
                with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
                    manager._finish_transfer(chunk)
                self.assertEqual(polls, ["read"])
                self.assertTrue(completion.done())
                with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
                    completion.result()
                self.assertTrue(manager._source_reads.retirement_failed)
                self.assertEqual(manager._source_reads.handles, [])
                self.assertFalse(manager._source_reads.post_rejected)
                # The existing fail-stop: no terminal poll, no further packing.
                self.assertEqual(len(manager._pending_transfers), 1)
                with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
                    manager.check_status(1)
                with self.assertRaisesRegex(RuntimeError, "unproven retirement"):
                    manager._pack_dcp_rows([], [], np.array([]))

        # With every post accepted the same wait has no deadline.
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        states = ["PROC", "PROC", "DONE"]
        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=lambda handle: "PROC",
                check_xfer_state=lambda handle: states.pop(0),
            ),
        )
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, 0, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        (completion,) = manager._room_completions(1)
        _post_read(manager, "read", "post failed")
        with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager._finish_transfer(chunk)
        self.assertEqual(states, [])
        self.assertIsNone(completion.result())
        self.assertEqual(manager._pending_transfers, {})
        self.assertFalse(getattr(manager._source_reads, "retirement_failed", False))

    @staticmethod
    def _manager():
        manager = ScalaNixlKVManager.__new__(ScalaNixlKVManager)
        manager.engine = Mock()
        manager._source_reads = threading.local()
        manager._pending_transfers = {}
        manager._send_records = None
        manager._pending_lock = threading.Lock()
        manager._retirement_failure = None
        manager.request_status = {1: KVPoll.Transferring}
        return manager

    def test_dense_export_is_distinct_canonical_layers_with_native_geometry(self):
        kwargs = dict(
            size=128,
            dtype=torch.bfloat16,
            page_size=64,
            head_num=2,
            head_dim=8,
            layer_num=4,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        pool = ScalaDenseMHATokenToKVPool(**kwargs)
        native = MHATokenToKVPool(**kwargs)
        arena_bytes = pool.scala_arena_bytes()
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        _, native_lens, native_items = native.get_contiguous_buf_infos()
        self.assertEqual(lens, native_lens)
        self.assertEqual(items, native_items)
        self.assertEqual(len(set(ptrs)), 8)
        self.assertTrue(set(ptrs).isdisjoint(t.data_ptr() for t in pool.k_buffer))
        self.assertEqual(pool.k_buffer[0].data_ptr(), pool.k_buffer[2].data_ptr())
        pool.canonical_k.buffer[0].fill_(11)
        pool.canonical_k.buffer[2].fill_(23)
        self.assertEqual(pool._pd_registerable_tensors()[0][0, 0, 0].item(), 11)
        self.assertEqual(pool._pd_registerable_tensors()[2][0, 0, 0].item(), 23)
        self.assertEqual(pool.scala_arena_bytes(), arena_bytes)

    def test_mla_export_has_one_distinct_canonical_region_per_layer(self):
        with get_context().override_server_args(scala_resident_layers=None):
            pool = ScalaKimiMLATokenToKVPool(
                size=128,
                dtype=torch.bfloat16,
                page_size=64,
                layer_num=len(KIMI_LINEAR_48B_MLA_LAYER_IDS),
                device="cpu",
                enable_memory_saver=False,
                kv_lora_rank=4,
                qk_rope_head_dim=2,
            )
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        self.assertEqual(len(set(ptrs)), len(KIMI_LINEAR_48B_MLA_LAYER_IDS))
        self.assertEqual(items, [64 * 6 * 2] * len(ptrs))
        self.assertEqual(lens, [192 * 6 * 2] * len(ptrs))
        self.assertTrue(set(ptrs).isdisjoint(t.data_ptr() for t in pool.arenas))

    def test_recurrent_export_contains_all_logical_layers_in_tensor_order(self):
        cache_params = SimpleNamespace(
            shape=KimiLinearStateShape.create(
                tp_world_size=1, num_heads=4, head_dim=2, conv_kernel_size=4
            ),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            is_kda=True,
        )
        with patch(
            "sglang.srt.scala.hybrid_pool.get_memory",
            return_value=SimpleNamespace(scala_resident_layers=None),
        ):
            pool = ScalaHybridMambaPool(
                size=2,
                spec_state_size=3,
                device="cpu",
                enable_memory_saver=False,
                cache_params=cache_params,
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
            )
        native = MambaPool(
            size=2,
            spec_state_size=3,
            device="cpu",
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
        )
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        layers = [t for storage in pool.canonical_hosts for t in storage.layers]
        self.assertEqual(ptrs, [t.data_ptr() for t in layers])
        self.assertEqual(lens, [t.nbytes for t in layers])
        self.assertEqual(items, [t[0].nbytes for t in layers])
        self.assertEqual(len(set(ptrs)), len(ptrs))
        _, native_lens, native_items = native.get_contiguous_buf_infos()
        self.assertEqual(lens, native_lens)
        self.assertEqual(items, native_items)
        self.assertEqual(
            pool.get_state_layer_ids(),
            list(KIMI_LINEAR_48B_KDA_LAYER_IDS) * len(pool.canonical_hosts),
        )
        for method in (
            "get_state_dim_per_tensor",
            "get_state_slice_outer_counts",
            "get_state_conv_shard_groups",
        ):
            values = getattr(pool, method)()
            self.assertEqual(len(values), len(ptrs))
            self.assertEqual(values, getattr(native, method)())

    def test_prefill_writeback_joins_native_completion_without_host_wait(self):
        order = []
        streams = [Mock(name="kv"), Mock(name="state")]
        compute = Mock()
        compute.wait_stream.side_effect = lambda stream: order.append(stream)
        engine = SimpleNamespace(
            _poisoned=False,
            pd_enabled=True,
            unit_mode="prefill",
            _launched=True,
            machine=SimpleNamespace(
                device="cuda:0",
                transfer_streams=streams,
                end_prefill_unit=Mock(),
            ),
        )
        engine._join_canonical_writeback = lambda: (
            ScalaEngine._join_canonical_writeback(engine)
        )
        with patch("torch.cuda.current_stream", return_value=compute):
            ScalaEngine.finish_unit(engine)
        self.assertEqual(order, streams)
        engine.machine.end_prefill_unit.assert_called_once()
        self.assertIsNone(engine.unit_mode)
        for stream in streams:
            stream.synchronize.assert_not_called()
        # Joining at A's forward boundary captures A's writeback, rather than
        # synchronizing the transfer streams later when B is already launched.
        engine.unit_mode, engine._launched, engine.pd_enabled = "prefill", True, False
        engine._join_canonical_writeback = Mock()
        ScalaEngine.finish_unit(engine)
        engine._join_canonical_writeback.assert_not_called()

    def test_manager_publishes_retirement_before_asynchronous_enqueue(self):
        manager = self._manager()
        chunk = TransferKVChunk(1, np.array([1]), slice(0, 1), False, None, None)

        def put(chunk):
            self.assertEqual(len(manager._room_completions(1)), 1)

        manager.transfer_queues = [SimpleNamespace(put=put)]
        manager._enqueue_transfer_chunk(chunk, 0)
        self.assertEqual(len(manager._room_completions(1)), 1)
        manager._finish_transfer(chunk)
        self.assertEqual(manager._pending_transfers, {})

    def test_unproven_retirement_prevents_terminal_poll_and_abort_cleanup(self):
        manager = self._manager()
        manager._source_reads.handles = [NixlHandle(xfer="read")]
        _attach_agent(manager, Mock())
        manager.agent.check_xfer_state.side_effect = RuntimeError("unknown read state")
        chunk = TransferKVChunk(1, np.array([1]), slice(0, 1), False, None, None)
        manager.transfer_queues = [SimpleNamespace(put=manager._finish_transfer)]
        manager._enqueue_transfer_chunk(chunk, 0)
        with self.assertRaisesRegex(RuntimeError, "unknown read state"):
            manager.check_status(1)
        with self.assertRaisesRegex(RuntimeError, "unknown read state"):
            manager.update_status(1, KVPoll.Failed)
        self.assertEqual(len(manager._pending_transfers), 1)

    def test_guarded_abort_cannot_drop_the_unproven_retirement_fail_stop(self):
        """Native request release logs and drops a sender abort error; the next
        poll, send or abort of any room must still fail-stop the prefill server."""
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        manager.failure_lock, manager.failure_records = threading.Lock(), {}
        manager.deferred_bootstrap = manager._send_records = None
        manager._staging_ctx = None
        manager.req_to_decode_prefix_len, manager.transfer_infos = {}, {1: {}}
        manager._staging_outstanding, manager._deferred_ack_targets = {}, {}
        manager._deferred_ack_poisoned_rooms = set()
        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=Mock(side_effect=RuntimeError("post rejected")),
                check_xfer_state=lambda handle: "PROC",  # never terminal
            ),
        )
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        with self.assertRaises(_NixlPostError):
            _post_read(manager, "read", "post failed")
        with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager._finish_transfer(chunk)
        # The native worker concludes the room once the post is rejected.
        manager.request_status[1] = KVPoll.Failed

        sender = NixlKVSender.__new__(NixlKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, 1
        sender.conclude_state, sender._transfer_start_time = None, None
        sender._owns_bootstrap_room = True
        sender.trace_ctx = TraceNullContext()
        req = SimpleNamespace(
            rid="r",
            disagg_kv_sender=sender,
            metadata_buffer_index=-1,
            pending_bootstrap=False,
        )
        scheduler = SimpleNamespace(req_to_metadata_buffer_idx_allocator=Mock())
        with self.assertLogs("sglang.srt.disaggregation.prefill", "ERROR") as logs:
            SchedulerDisaggregationPrefillMixin.release_prefill_sender(
                scheduler, req, abort_sender=True
            )
        # The abort raised and was dropped; clearing the room then succeeded.
        self.assertEqual(len(logs.output), 1)
        self.assertIn("could not prove retirement", logs.output[0])
        self.assertNotIn(1, manager.request_status)

        manager.request_status[2] = KVPoll.WaitingForInput
        with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
            manager.check_status(2)
        other = TransferKVChunk(2, np.array([0]), slice(0, 1), False, None, None)
        with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
            manager._enqueue_transfer_chunk(other, 0)
        self.assertEqual(len(manager._pending_transfers), 1)
        manager.transfer_queues[0].put.assert_called_once_with(chunk)
        with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
            manager.update_status(2, KVPoll.Failed)
        # A transfer worker still has to drain its queue.
        manager._source_reads.in_worker = True
        self.assertEqual(manager.check_status(2), KVPoll.Failed)

    def test_native_queue_counts_once_and_tracks_source_before_submission(self):
        manager = self._manager()
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.enable_staging = False
        manager.transfer_infos = {1: {0: SimpleNamespace(dst_port=3)}}
        manager.transfer_queues = [Mock(), Mock()]
        manager.send_record = Mock(return_value=object())
        manager.note_send_enqueued = Mock()

        def check_pending(chunk):
            self.assertIn(id(chunk), manager._pending_transfers)
            self.assertIs(chunk.send_record, manager.send_record.return_value)

        manager.transfer_queues[1].put.side_effect = check_pending
        manager.add_transfer_request(1, np.array([1]), slice(0, 1), False, 0)
        manager.note_send_enqueued.assert_called_once_with(1)
        manager.transfer_queues[0].put.assert_not_called()
        manager.transfer_queues[1].put.assert_called_once()

    def test_cleared_room_uses_native_no_enqueue_workflow(self):
        manager = self._manager()
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.enable_staging = False
        manager.transfer_infos = {}
        manager.add_transfer_request(1, np.array([1]), slice(0, 1), False, 0)
        self.assertEqual(manager._pending_transfers, {})

    def test_terminal_status_waits_for_every_chunk_in_the_room(self):
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        chunks = [
            TransferKVChunk(1, np.array([page]), slice(0, 1), last, index, None)
            for index, (page, last) in enumerate(((2, False), (3, True)))
        ]
        for chunk in chunks:
            manager._enqueue_transfer_chunk(chunk, 0)
        for terminal in (KVPoll.Success, KVPoll.Failed):
            manager.request_status[1] = terminal
            self.assertEqual(manager.check_status(1), KVPoll.Transferring)
            manager._source_reads.in_worker = True
            self.assertEqual(manager.check_status(1), terminal)
            manager._source_reads.in_worker = False
        # Even if the final chunk completes first, source ownership is retained.
        manager._finish_transfer(chunks[1])
        self.assertEqual(manager.check_status(1), KVPoll.Transferring)
        manager._finish_transfer(chunks[0])
        self.assertEqual(manager.check_status(1), KVPoll.Failed)

    def test_native_overlap_loop_launches_next_batch_before_previous_send(self):
        order = []
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        batches = [SimpleNamespace(name=name) for name in ("A", "B")]
        for batch in batches:
            batch.copy = lambda batch=batch: batch
        plans = iter(batches + [None])
        scheduler = SimpleNamespace(
            gracefully_exit=False,
            increment_scheduler_iterations=Mock(),
            ingest_requests=Mock(side_effect=[False, False, False, StopIteration]),
            pause_state=SimpleNamespace(paused=False, may_launch=lambda: True),
            waiting_queue=[],
            disagg_prefill_bootstrap_queue=SimpleNamespace(
                move_bootstrapped=lambda waiting_queue: []
            ),
            running_batch=None,
            last_batch=None,
            enable_staging=False,
            chunked_req=None,
            ngram_embedding_manager=SimpleNamespace(
                prepare_for_forward=lambda batch, **_: batch
            ),
            _is_continuous_input_polling_enabled=lambda: False,
            _is_transfer_wait_polling_enabled=lambda: False,
            _is_hicache_wait_polling_enabled=lambda: False,
            _war_barrier_is_coarse=lambda: False,
            _apply_war_barrier=Mock(),
            on_idle=Mock(),
            launch_batch_sample_if_needed=Mock(),
            invariant_checker=SimpleNamespace(run=Mock()),
        )
        scheduler.get_next_disagg_prefill_batch_to_run = lambda **_: SimpleNamespace(
            running_batch=None, batch_to_run=next(plans)
        )

        def forward(batch):
            order.append(f"launch {batch.name}")
            return batch.name

        def process(batch, result):
            self.assertEqual(batch.name, result)
            order.append(f"send {batch.name}")
            manager._enqueue_transfer_chunk(
                TransferKVChunk(1, np.array([len(order)]), slice(0, 1), False, 0, None),
                0,
            )

        scheduler.run_batch, scheduler.process_batch_result = forward, process
        scheduler.process_disagg_prefill_transfer_queue = lambda: order.append("poll")
        with self.assertRaises(StopIteration):
            SchedulerDisaggregationPrefillMixin.event_loop_overlap_disagg_prefill(
                scheduler
            )
        self.assertEqual(
            order, ["launch A", "poll", "launch B", "send A", "poll", "send B", "poll"]
        )
        # Both sends returned to native scheduling while the chunks remain live.
        self.assertEqual(len(manager._room_completions(1)), 2)

    def test_native_abort_waits_for_posted_reads_and_queued_chunks(self):
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        manager.record_failure = Mock()
        manager.deferred_bootstrap = None
        manager.defer_decode_allocation = False
        manager._staging_outstanding = {}
        chunks = [
            TransferKVChunk(1, np.array([page]), slice(0, 1), False, index, None)
            for index, page in enumerate((2, 3))
        ]
        for chunk in chunks:
            manager._enqueue_transfer_chunk(chunk, 0)
        sender = NixlKVSender.__new__(NixlKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, 1
        sender.trace_ctx = TraceNullContext()
        posted, retire, returned = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        errors = []

        def check(_):
            posted.set()
            return "DONE" if retire.is_set() else "PROC"

        _attach_agent(manager, SimpleNamespace(check_xfer_state=check))

        def worker():
            manager._source_reads.handles = [NixlHandle(xfer="read")]
            manager._finish_transfer(chunks[0])
            # The second chunk was queued before abort but posted no reads.
            manager._finish_transfer(chunks[1])

        def abort():
            try:
                sender.abort()
            except BaseException as error:
                errors.append(error)
            finally:
                returned.set()

        worker_thread = threading.Thread(target=worker)
        abort_thread = threading.Thread(target=abort)
        worker_thread.start()
        try:
            self.assertTrue(posted.wait(2))
            abort_thread.start()
            self.assertFalse(returned.wait(0.05))
            self.assertEqual(manager.request_status[1], KVPoll.Failed)
            self.assertEqual(manager.check_status(1), KVPoll.Transferring)
        finally:
            retire.set()
            worker_thread.join(2)
            if abort_thread.ident is not None:
                abort_thread.join(2)
        self.assertFalse(worker_thread.is_alive())
        self.assertFalse(abort_thread.is_alive())
        self.assertEqual(errors, [])
        self.assertTrue(returned.is_set())
        self.assertEqual(manager.check_status(1), KVPoll.Failed)
        self.assertEqual(manager._pending_transfers, {})

    def test_enqueue_failure_does_not_leave_an_outstanding_chunk(self):
        manager = self._manager()
        manager.transfer_queues = [
            SimpleNamespace(put=Mock(side_effect=RuntimeError("enqueue")))
        ]
        chunk = TransferKVChunk(1, np.array([1]), slice(0, 1), False, 0, None)
        with self.assertRaisesRegex(RuntimeError, "enqueue"):
            manager._enqueue_transfer_chunk(chunk, 0)
        self.assertEqual(manager._pending_transfers, {})

    def test_native_inflight_queue_releases_source_only_after_retirement(self):
        manager = self._manager()
        manager.enable_staging = False
        manager._staging_outstanding = {}
        manager.transfer_infos = {1: {}}
        manager.req_to_decode_prefix_len = {}
        manager.failure_lock = threading.Lock()
        manager.failure_records = {}
        manager._deferred_ack_targets = {}
        manager._deferred_ack_poisoned_rooms = set()
        manager.transfer_queues = [Mock()]
        chunk = TransferKVChunk(1, np.array([1]), slice(0, 1), True, 0, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        manager.request_status[1] = KVPoll.Success
        sender = NixlKVSender.__new__(NixlKVSender)
        sender.kv_mgr, sender.bootstrap_room = manager, 1
        sender.conclude_state, sender._transfer_start_time = None, None
        sender.trace_ctx = TraceNullContext()
        sender.get_transfer_metric = Mock(return_value=None)
        req = SimpleNamespace(
            rid="request",
            disagg_kv_sender=sender,
            pending_bootstrap=False,
            finished_reason=None,
            finish_outside_step=Mock(),
            time_stats=Mock(),
            return_logprob=False,
            return_routed_experts=False,
            bootstrap_host="native",
        )
        req.time_stats.compute_and_observe_kv_transfer_metrics.return_value = None
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            disaggregation_mode=DisaggregationMode.PREFILL,
            transfer_backend=TransferBackend.NIXL,
            disagg_prefill_transfer_queue=[req],
            attn_cp_cpu_group=None,
            attn_tp_cpu_group=None,
            output_streamer=Mock(),
            req_to_metadata_buffer_idx_allocator=Mock(),
            _release_mm_inputs=Mock(),
        )
        # The retirer takes a released request out of the list that owns it.
        release = Mock(
            side_effect=lambda req, *, checkpoint: (
                scheduler.disagg_prefill_transfer_queue.remove(req)
            )
        )
        scheduler.request_retirer = SimpleNamespace(release=release)
        with (
            patch(
                "sglang.srt.disaggregation.prefill.poll_and_all_reduce_transfer_release",
                side_effect=lambda senders, *_: (
                    [s.poll() for s in senders],
                    frozenset(),
                ),
            ),
            patch(
                "sglang.srt.disaggregation.prefill.maybe_release_metadata_buffer"
            ) as metadata_release,
            patch(
                "sglang.srt.disaggregation.prefill.get_parallel",
                return_value=SimpleNamespace(pp_size=1),
            ),
        ):
            poll = SchedulerDisaggregationPrefillMixin.process_disagg_prefill_transfer_queue
            self.assertEqual(poll(scheduler), [])
            release.assert_not_called()
            metadata_release.assert_not_called()
            self.assertEqual(scheduler.disagg_prefill_transfer_queue, [req])
            manager._finish_transfer(chunk)
            self.assertEqual(poll(scheduler), [req])
            release.assert_called_once_with(req, checkpoint=True)
            metadata_release.assert_called_once()
            self.assertEqual(scheduler.disagg_prefill_transfer_queue, [])
            self.assertNotIn(1, manager.request_status)

    def _send_recurrent_state(self, *, dst_kv_mem_kinds, length):
        """One recurrent-state send through real registration and peer import."""
        manager = self._manager()
        manager.pp_size = 1
        manager.kv_args = SimpleNamespace(
            gpu_id=3,
            kv_data_ptrs=[],
            kv_data_lens=[],
            kv_data_mem_kinds=[],
            aux_data_ptrs=[],
            aux_data_lens=[],
            state_data_ptrs=[[1000]],
            state_data_lens=[[4096]],
        )
        manager._local_keys = BufferKeys.for_buffers([], [], [[1000]])
        _attach_agent(manager, Mock())
        manager.agent.initialize_xfer.return_value = "state"
        manager.agent.transfer.return_value = "PROC"
        manager.register_buffer_to_engine()
        peer = manager._import_peer(
            SimpleNamespace(
                agent_name="peer",
                agent_metadata=b"",
                gpu_id=4,
                dst_kv_ptrs=[500],
                dst_kv_mem_kinds=dst_kv_mem_kinds,
                dst_aux_ptrs=[],
                dst_state_data_ptrs=[[2000]],
                staging_base_ptr=0,
            )
        )
        manager._peers = {"peer": peer}
        manager._send_mamba_state(
            "peer",
            [2],
            [1000],
            [length],
            [2000],
            [5],
            src_layer_ids=[7],
            dst_layer_ids=[7],
            src_keys=manager._local_keys.state[0],
            dst_keys=peer.keys.state[0],
        )
        src, dst = manager.agent.get_xfer_descs.call_args_list
        return (
            manager,
            (src.args[0].tolist(), src.args[1]),
            (dst.args[0].tolist(), dst.args[1]),
        )

    def test_mamba_transfer_uses_dram_source_and_native_vram_destination(self):
        _, src, dst = self._send_recurrent_state(dst_kv_mem_kinds=["VRAM"], length=64)
        self.assertEqual(src, ([[1128, 64, 0]], "DRAM"))
        self.assertEqual(dst, ([[2320, 64, 4]], "VRAM"))

    def test_recurrent_registration_preserves_native_default(self):
        for kind, device in (("DRAM", 0), ("VRAM", 3)):
            with self.subTest(kind=kind):
                manager_cls = ScalaNixlKVManager if kind == "DRAM" else NixlKVManager
                manager = manager_cls.__new__(manager_cls)
                manager.kv_args = SimpleNamespace(
                    gpu_id=3,
                    kv_data_ptrs=[],
                    kv_data_lens=[],
                    kv_data_mem_kinds=[],
                    aux_data_ptrs=[500],
                    aux_data_lens=[32],
                    state_data_ptrs=[[1000]],
                    state_data_lens=[[128]],
                )
                manager._local_keys = BufferKeys.for_buffers([], [500], [[1000]])
                _attach_agent(manager, Mock())
                manager.agent.register_memory.return_value = ["desc"]
                manager.register_buffer_to_engine()
                registered = {
                    (tuple(region), call.args[1])
                    for call in manager.agent.register_memory.call_args_list
                    for region in call.args[0]
                }
                self.assertIn(((1000, 128, device, ""), kind), registered)

    def test_error_does_not_retire_another_inflight_source_read(self):
        manager = self._manager()
        calls = []
        states = {"bad": ["ERR"], "slow": ["PROC", "DONE"]}

        def check(handle):
            calls.append(handle)
            return states[handle].pop(0)

        _attach_agent(manager, SimpleNamespace(check_xfer_state=check))
        manager._retire_source_reads([NixlHandle(xfer="bad"), NixlHandle(xfer="slow")])
        self.assertEqual(calls, ["bad", "slow", "slow"])

    def test_worker_retires_reads_posted_before_a_later_component_fails(self):
        manager = self._manager()
        manager.kv_args = SimpleNamespace(kv_data_ptrs=[1000])
        manager._staging_outstanding = defaultdict(int)
        manager.enable_staging = False
        manager.enable_kv_packing = False
        manager.enable_deferred_decode_kv_release = False
        manager.exchange_aux_item_lens = False
        manager.attn_tp_size = 1
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.req_to_decode_prefix_len = {}
        manager.failure_lock = threading.Lock()
        manager.failure_records = {}
        manager.check_status = Mock(return_value=KVPoll.Transferring)
        manager.update_status = Mock()
        manager.send_kv_status_message = Mock()
        manager.transfer_infos = {
            1: {
                "peer": SimpleNamespace(
                    room=1,
                    is_dummy=False,
                    agent_name="peer",
                    endpoint="decode",
                    dst_port=1,
                    dst_kv_indices=np.array([3]),
                    dst_state_indices=[[4]],
                )
            }
        }
        manager.decode_kv_args_table = {
            "peer": SimpleNamespace(
                decode_tp_size=1,
                requires_dcp_relayout=False,
                unified_layout_error=None,
                kv_xfer_segments=None,
                dst_homogeneous_mem_kind="VRAM",
                dst_kv_ptrs=[2000],
                gpu_id=0,
                dst_aux_ptrs=[4000],
                dst_aux_item_lens=None,
                dst_state_data_ptrs=[[3000]],
                decode_tp_rank=0,
                dst_state_item_lens=[[64]],
                dst_state_dim_per_tensor=[[]],
                dst_state_layer_ids=[[7]],
            )
        }
        completion = Future()
        calls = []
        resolved_at_poll = []
        # The native worker settles the handle it was given ("kv") before it
        # reports the failure; "state" was posted but never returned to it.
        states = {"kv": ["PROC", "DONE", "DONE"], "state": ["PROC", "ERR"]}

        def check(handle):
            calls.append(handle)
            resolved_at_poll.append(completion.done())
            return states[handle].pop(0)

        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=lambda handle: "PROC",
                check_xfer_state=check,
                check_remote_metadata=lambda agent_name: True,
            ),
        )

        def send_kv(*args, **kwargs):
            return _post_read(manager, "kv", "post kv")

        def send_state(*args, **kwargs):
            _post_read(manager, "state", "post state")
            raise RuntimeError("later component failed")

        manager.send_kvcache = send_kv
        manager.maybe_send_extra = send_state
        chunk = TransferKVChunk(
            room=1,
            prefill_kv_indices=np.array([1]),
            index_slice=slice(0, 1),
            is_last_chunk=True,
            prefill_aux_index=0,
            state_indices=[[2]],
        )
        manager._pending_transfers[id(chunk)] = (chunk.room, completion)
        queue = SimpleNamespace(get=Mock(side_effect=[chunk, StopIteration]))
        with self.assertRaises(StopIteration):
            manager.transfer_worker(queue)
        self.assertTrue(completion.done())
        completion.result()
        # Native settle of "kv", then SCALA's retirement of both posted reads.
        self.assertEqual(calls, ["kv", "kv", "kv", "state", "state"])
        self.assertEqual(states, {"kv": [], "state": []})
        # Every posted read retired before the completion resolved.
        self.assertEqual(resolved_at_poll, [False] * len(calls))
        manager.update_status.assert_called_with(1, KVPoll.Failed)
        self.assertEqual(manager._pending_transfers, {})

    def test_canonical_peer_requires_matching_tp_and_homogeneous_decoder(self):
        manager = self._manager()
        manager.attn_tp_size = 2
        peer = SimpleNamespace(
            decode_tp_size=1, dst_dcp_size=1, dst_kv_mem_kinds=["VRAM"]
        )
        with self.assertRaisesRegex(ValueError, "matching"):
            manager._prepare_payload_xfer(peer)
        peer.decode_tp_size = 2
        peer.dst_kv_mem_kinds = ["DRAM"]
        with patch.object(NixlKVManager, "_prepare_payload_xfer") as prepare:
            manager._prepare_payload_xfer(peer)
        prepare.assert_called_once_with(peer)
        peer.dst_kv_mem_kinds = ["DRAM", "VRAM"]
        with self.assertRaisesRegex(ValueError, "one memory kind"):
            manager._prepare_payload_xfer(peer)

    def test_recurrent_state_uses_the_decoder_canonical_memory_kind(self):
        manager, src, dst = self._send_recurrent_state(
            dst_kv_mem_kinds=["DRAM"], length=32
        )
        self.assertEqual(src, ([[1064, 32, 0]], "DRAM"))
        self.assertEqual(dst, ([[2160, 32, 0]], "DRAM"))
        self.assertEqual([h.xfer for h in manager._source_reads.handles], ["state"])

    def test_decode_preallocation_imports_pages_and_transferred_recurrent_state(self):
        request_table = SimpleNamespace(record_scala_request_slots=Mock())
        ledger = MembershipLedger(
            page_size=4, track_request_slots=True, request_table=request_table
        )
        allocator = SimpleNamespace(
            take_scala_allocated_pages=Mock(return_value=(3, 7))
        )
        req = SimpleNamespace(rid="decode", kv=ReqKvInfo(mamba_needs_clear=True))
        ledger.import_pd_decode_preallocation(req, allocator, fill_len=8)
        self.assertEqual(req.kv.scala_kv_pages, [3, 7])
        self.assertEqual(req.kv.scala_last_kv_slot, 31)
        self.assertTrue(req.kv.scala_membership_registered)
        self.assertFalse(req.kv.mamba_needs_clear)
        request_table.record_scala_request_slots.assert_called_once_with([req])

    def test_decode_prealloc_queue_registers_the_request_with_the_ledger(self):
        """A request the native decode queue preallocates must enter the ledger
        there; its first decode step otherwise finds no host membership."""
        from sglang.srt.disaggregation.decode import DecodePreallocQueue

        page_size, num_pages = 4, 16
        pool = ScalaDenseMHATokenToKVPool(
            size=num_pages * page_size,
            dtype=torch.float32,
            page_size=page_size,
            head_num=1,
            head_dim=2,
            layer_num=4,
            device="cpu",
            enable_memory_saver=False,
            enable_alt_stream=False,
        )
        allocator = ScalaPagedTokenToKVPoolAllocator(
            size=num_pages * page_size,
            page_size=page_size,
            dtype=torch.float32,
            device="cpu",
            kvcache=pool,
            need_sort=False,
        )
        # CPU tensors: take the torch-native allocation kernels on every platform.
        allocator.use_triton_kernels = False
        attach_membership_ledger(
            allocator,
            track_request_slots=False,
            dcp_size=1,
            dcp_rank=0,
            mamba_cache_chunk_size=0,
            mamba_track_interval=0,
        )
        table = ReqToTokenPool(
            size=4, row_width=64, device="cpu", enable_memory_saver=False
        )
        cache = ScalaUnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=table,
                token_to_kv_pool_allocator=allocator,
                page_size=page_size,
                tree_slots=tree_slots_of((ComponentType.FULL,)),
            )
        )
        queue = DecodePreallocQueue.__new__(DecodePreallocQueue)
        queue.tree_cache = cache
        queue.token_to_kv_pool = pool
        queue.token_to_kv_pool_allocator = allocator
        queue.req_to_token_pool = table
        queue.scheduler = SimpleNamespace(
            enable_hisparse=False, tp_worker=SimpleNamespace(is_hybrid_swa=False)
        )
        req = Req(
            rid="decode",
            origin_input_text="",
            origin_input_ids=array("q", range(1, 7)),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=16),
            bootstrap_host="localhost",
        )
        req.output_ids.append(101)  # the token prefill sampled

        with get_context().override_server_args(disaggregation_mode="decode"):
            kv_loc = queue._pre_alloc(req)
        self.assertEqual(kv_loc.tolist(), [4, 5, 6, 7, 8, 9])
        self.assertTrue(req.kv.scala_membership_registered)
        self.assertEqual(req.kv.scala_kv_pages, [1, 2])
        self.assertEqual(req.kv.scala_last_kv_slot, 9)
        # The import consumed the allocation record of the preallocation.
        self.assertEqual(allocator.take_scala_allocated_pages(), ())

        # The first decode step appends one row on the second imported page.
        row, seq_len = req.kv.req_pool_idx, req.kv.kv_committed_len
        seq_lens = torch.tensor([seq_len])
        new_row = alloc_paged_token_slots_decode(
            tree_cache=cache,
            seq_lens=seq_lens + 1,
            seq_lens_cpu=seq_lens + 1,
            last_loc=table.req_to_token[torch.tensor([row]), seq_lens - 1],
        )
        table.write((row, seq_len), new_row.to(torch.int32))
        req.kv.allocate_decode(1)
        snapshot = allocator.scala_ledger.decode_snapshot(
            SimpleNamespace(
                reqs=[req],
                seq_lens_cpu=seq_lens,
                tree_cache=cache,
                token_to_kv_pool_allocator=allocator,
                req_to_token_pool=table,
            )
        )
        np.testing.assert_array_equal(snapshot.pages, [1, 2])
        np.testing.assert_array_equal(snapshot.rows, [10])

    def test_kv_cache_configurator_selection(self):
        from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool

        for enabled, expected_configurator, expected_pool in (
            (False, KVCacheConfigurator, HybridMambaDecodeReqToTokenPool),
            (True, ScalaKVCacheConfigurator, ScalaHybridMambaDecodeReqToTokenPool),
        ):
            with self.subTest(enable_scala=enabled):
                configurator_cls = get_kv_cache_configurator_class(
                    SimpleNamespace(enable_scala=enabled)
                )
                self.assertIs(configurator_cls, expected_configurator)
                configurator = configurator_cls.__new__(configurator_cls)
                self.assertIs(
                    configurator.get_hybrid_mamba_decode_req_pool_class(), expected_pool
                )

    def test_decode_request_pool_preserves_native_capacity_and_tracks_slots(self):
        from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool
        from sglang.srt.runtime_context import get_context
        from sglang.srt.scala.hybrid_pool import ScalaHybridReqToTokenPool

        params = SimpleNamespace(
            shape=SimpleNamespace(conv=[(3, 2), (2, 4)], temporal=(2, 3, 4)),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            is_kda=True,
        )
        with get_context().override_server_args(
            enable_int8_mamba_checkpoint=False, scala_resident_layers=None
        ):
            configurator_cls = get_kv_cache_configurator_class(
                SimpleNamespace(enable_scala=True)
            )
            configurator = configurator_cls.__new__(configurator_cls)
            req_pool_cls = configurator.get_hybrid_mamba_decode_req_pool_class()
            pool = req_pool_cls(
                size=2,
                pre_alloc_size=3,
                mamba_size=2,
                row_width=8,
                device="cpu",
                enable_memory_saver=False,
                cache_params=params,
                mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
                enable_mamba_extra_buffer=False,
                enable_overlap_schedule=True,
                speculative_num_draft_tokens=None,
            )
        self.assertIsInstance(pool, ScalaHybridMambaDecodeReqToTokenPool)
        self.assertIsInstance(pool, HybridMambaDecodeReqToTokenPool)
        self.assertIsInstance(pool, ScalaHybridReqToTokenPool)
        self.assertIsInstance(pool.mamba_pool, ScalaHybridMambaPool)
        self.assertEqual(pool.available_size(), 5)
        self.assertEqual(pool._scala_mamba_slots_cpu.numel(), 6)
        req = SimpleNamespace(rid="decode", kv=ReqKvInfo())
        # Upstream binds the row and its state slot through the storage call;
        # the ledger then mirrors the slot at the PD import.
        self.assertEqual(acquire_rows(pool, pool.state, [req]), [req.kv.req_pool_idx])
        with self.assertRaisesRegex(RuntimeError, "unmapped request"):
            pool.get_scala_mamba_slot(req.kv.req_pool_idx)
        pool.record_scala_request_slots([req])
        self.assertEqual(
            pool.get_scala_mamba_slot(req.kv.req_pool_idx), int(req.kv.mamba_pool_idx)
        )
        self.assertEqual(pool.mamba_pool.size, 5)

    def test_kimi_k3_engine_builds_over_the_decode_request_pool(self):
        """A Kimi K3 PD decode node must build its engine: decode nodes get one
        request pool class for every hybrid model, not the K3 one."""
        hf_config = SimpleNamespace(
            model_type="kimi_k3",
            architectures=("KimiK3ForConditionalGeneration",),
            language_only=True,
            text_config=SimpleNamespace(
                model_type="kimi_linear",
                num_hidden_layers=93,
                num_attention_heads=96,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                v_head_dim=128,
                mla_use_nope=True,
                linear_attn_config={
                    "num_heads": 96,
                    "head_dim": 128,
                    "short_conv_kernel_size": 4,
                    "use_full_rank_gate": True,
                },
                linear_layer_ids=KIMI_K3_KDA_LAYER_IDS,
                full_attention_layer_ids=KIMI_K3_MLA_LAYER_IDS,
            ),
        )
        configurator = ScalaKVCacheConfigurator.__new__(ScalaKVCacheConfigurator)
        configurator.model_config = SimpleNamespace(hf_config=hf_config)
        pool_kwargs = dict(
            size=2,
            mamba_size=2,
            row_width=8,
            device="cpu",
            enable_memory_saver=False,
            cache_params=SimpleNamespace(
                shape=SimpleNamespace(
                    conv=[(3, 2), (2, 4)], temporal=(2, 3, 4), conv_shard_groups=None
                ),
                dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
                is_kda=True,
            ),
            mamba_layer_ids=list(KIMI_K3_KDA_LAYER_IDS),
            enable_mamba_extra_buffer=False,
            enable_overlap_schedule=True,
        )
        with get_context().override_server_args(scala_resident_layers=None):
            standalone_cls = configurator.get_hybrid_req_pool_class()
        for role, req_pool_cls, expected_cls, role_kwargs in (
            # The standalone pool is the control: it must keep building.
            (
                "standalone",
                standalone_cls,
                ScalaKimiK3HybridReqToTokenPool,
                dict(mamba_spec_state_size=3),
            ),
            (
                "decode",
                configurator.get_hybrid_mamba_decode_req_pool_class(),
                ScalaHybridMambaDecodeReqToTokenPool,
                dict(pre_alloc_size=3, speculative_num_draft_tokens=None),
            ),
        ):
            with (
                self.subTest(role=role),
                get_context().override_server_args(
                    enable_int8_mamba_checkpoint=False, scala_resident_layers=None
                ),
            ):
                req_pool = req_pool_cls(**pool_kwargs, **role_kwargs)
                self.assertIs(type(req_pool), expected_cls)
                kv_pool = ScalaHybridLinearKVPool(
                    size=8,
                    dtype=torch.bfloat16,
                    page_size=1,
                    head_num=1,
                    head_dim=1,
                    full_attention_layer_ids=list(KIMI_K3_MLA_LAYER_IDS),
                    device="cpu",
                    mamba_pool=req_pool.mamba_pool,
                    use_mla=True,
                    kv_lora_rank=4,
                    qk_rope_head_dim=2,
                    full_kv_pool_class=ScalaKimiK3MLATokenToKVPool,
                )
                req_pool.state.bind_routes(kv_pool.layer_router)
                with (
                    # CPU tensors stand in for pinned host and device memory.
                    patch.object(torch.Tensor, "is_pinned", return_value=True),
                    patch.object(
                        torch.Tensor,
                        "is_cuda",
                        new_callable=PropertyMock,
                        return_value=True,
                    ),
                    patch.object(scala_build, "_machine"),
                    patch.object(scala_build, "ScalaEngine") as engine_cls,
                ):
                    scala_build.build_scala_engine(
                        hf_config=hf_config,
                        token_to_kv_pool=kv_pool,
                        req_to_token_pool=req_pool,
                        ledger=Mock(),
                        capture_batch_sizes=[1, 2],
                        max_running_requests=2,
                    )
                families = engine_cls.call_args.kwargs["families"]
                self.assertEqual(
                    [(family.name, family.layer_ids) for family in families],
                    [("kda", KIMI_K3_KDA_LAYER_IDS), ("mla", KIMI_K3_MLA_LAYER_IDS)],
                )

    def test_retraction_round_trips_canonical_kv_and_recurrent_state(self):
        kv_storage = SimpleNamespace(
            buffer=torch.arange(32, dtype=torch.float32).reshape(2, 8, 2)
        )
        kv_pool = ScalaKimiMLATokenToKVPool.__new__(ScalaKimiMLATokenToKVPool)
        kv_pool._scala_canonical = {"kv_buffer": kv_storage}

        state_storage = SimpleNamespace(
            buffer=torch.arange(48, dtype=torch.float32).reshape(2, 8, 3)
        )
        state_pool = ScalaHybridMambaPool.__new__(ScalaHybridMambaPool)
        state_pool.canonical_hosts = (state_storage,)
        state_pool.resident_pool = None

        pool = ScalaHybridLinearKVPool.__new__(ScalaHybridLinearKVPool)
        pool.full_kv_pool = kv_pool
        pool.mamba_pool = state_pool
        pool._mamba_translate = lambda rows: rows

        token_rows = torch.tensor([1, 3], dtype=torch.int64)
        state_rows = torch.tensor([2, 5], dtype=torch.int64)
        expected_kv = kv_storage.buffer[:, token_rows].clone()
        expected_state = state_storage.buffer[:, state_rows].clone()
        backup = pool.get_cpu_copy(token_rows, mamba_indices=state_rows)

        kv_storage.buffer[:, token_rows] = -1
        state_storage.buffer[:, state_rows] = -1
        pool.load_cpu_copy(backup, token_rows, mamba_indices=state_rows)

        torch.testing.assert_close(kv_storage.buffer[:, token_rows], expected_kv)
        torch.testing.assert_close(state_storage.buffer[:, state_rows], expected_state)

    def test_retraction_localizes_dcp_token_rows_before_canonical_copy(self):
        storage = SimpleNamespace(
            buffer=torch.arange(32, dtype=torch.float32).reshape(2, 8, 2)
        )
        pool = ScalaKimiMLATokenToKVPool.__new__(ScalaKimiMLATokenToKVPool)
        pool._scala_canonical = {"kv_buffer": storage}
        pool.set_scala_paged_state_layout(
            PagedStateLayout(
                allocator_page_size=8,
                physical_page_size=4,
                dcp_size=2,
                dcp_rank=1,
            )
        )
        virtual_rows = torch.tensor([8, 9, 10, 11], dtype=torch.int64)
        expected = storage.buffer[:, [4, 5]].clone()

        backup = pool.get_cpu_copy(virtual_rows)
        torch.testing.assert_close(backup["kv_buffer"], expected)
        storage.buffer[:, [4, 5]] = -1
        pool.load_cpu_copy(backup, virtual_rows)
        torch.testing.assert_close(storage.buffer[:, [4, 5]], expected)

    def test_decode_preallocation_fails_closed_on_incomplete_or_cow_state(self):
        request_table = SimpleNamespace(record_scala_request_slots=Mock())
        ledger = MembershipLedger(
            page_size=4, track_request_slots=True, request_table=request_table
        )
        req = SimpleNamespace(rid="decode", kv=ReqKvInfo(mamba_needs_clear=True))
        allocator = SimpleNamespace(take_scala_allocated_pages=Mock(return_value=(3,)))
        with self.assertRaisesRegex(RuntimeError, "incomplete"):
            ledger.import_pd_decode_preallocation(req, allocator, fill_len=8)
        req.kv.mamba_cow_src_index = torch.tensor(9)
        allocator.take_scala_allocated_pages.return_value = (3, 7)
        with self.assertRaisesRegex(RuntimeError, "radix state COW"):
            ledger.import_pd_decode_preallocation(req, allocator, fill_len=8)
        self.assertFalse(req.kv.scala_membership_registered)
        self.assertEqual(req.kv.scala_kv_pages, [])
        request_table.record_scala_request_slots.assert_not_called()

    def test_first_decode_uses_imported_pages_and_only_claims_the_new_page(self):
        ledger = MembershipLedger(page_size=4, track_request_slots=False)
        req = SimpleNamespace(rid="decode", kv=ReqKvInfo())
        allocator = SimpleNamespace(
            take_scala_allocated_pages=Mock(side_effect=[(3, 7), (9,)])
        )
        ledger.import_pd_decode_preallocation(req, allocator, fill_len=8)
        batch = SimpleNamespace(
            reqs=[req],
            seq_lens_cpu=torch.tensor([8]),
            token_to_kv_pool_allocator=allocator,
            req_to_token_pool=SimpleNamespace(),
        )
        snapshot = ledger.decode_snapshot(batch)
        np.testing.assert_array_equal(snapshot.pages, [3, 7])
        np.testing.assert_array_equal(snapshot.rows, [36])
        self.assertEqual(req.kv.scala_kv_pages, [3, 7, 9])

    def test_decode_batch_builder_skips_a_step_the_scheduler_bubbles(self):
        from sglang.srt.disaggregation.decode import (
            SchedulerDisaggregationDecodeMixin,
        )

        running = SimpleNamespace(is_empty=lambda: False)
        scheduler = SimpleNamespace(
            scheduler_stage_metrics=None,
            get_new_prebuilt_batch=lambda running_batch: None,
            dp_attn_adapter=SimpleNamespace(
                maybe_prepare_mlp_sync_batch=lambda batch: batch
            ),
        )
        build = SchedulerDisaggregationDecodeMixin.get_next_disagg_decode_batch_to_run
        with patch("sglang.srt.disaggregation.decode.set_schedule_time_batch") as stamp:
            # None is the scheduler's "skip decode this step": nothing is
            # launched and the running batch stays bound.
            scheduler.update_running_batch = Mock(return_value=None)
            plan = build(scheduler, running)
            self.assertIsNone(plan.batch_to_run)
            self.assertIs(plan.running_batch, running)
            stamp.assert_not_called()
            scheduler.update_running_batch = Mock(return_value=running)
            plan = build(scheduler, running)
            self.assertIs(plan.batch_to_run, running)
            self.assertIs(plan.running_batch, running)
            stamp.assert_called_once_with(running)

    def test_dcp_topologies_reuse_native_validation(self):
        manager = self._manager()
        manager.is_mla_backend = False
        manager.is_hybrid_mla_backend = True
        for size in (2, 4, 16):
            for rank in range(size):
                with self.subTest(size=size, rank=rank):
                    manager.dcp_size, manager.dcp_rank = 1, 0
                    self.assertTrue(manager.requires_dcp_relayout(size, rank))
                    manager.dcp_size, manager.dcp_rank = size, rank
                    self.assertFalse(manager.requires_dcp_relayout(size, rank))
                    with self.assertRaisesRegex(RuntimeError, "matching DCP ranks"):
                        manager.requires_dcp_relayout(size, (rank + 1) % size)
                    for destination in (1, size * 2):
                        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
                            manager.requires_dcp_relayout(destination, 0)
        manager.dcp_size, manager.dcp_rank = 1, 0
        manager.is_hybrid_mla_backend = False
        with self.assertRaisesRegex(RuntimeError, "Unsupported"):
            manager.requires_dcp_relayout(2, 0)

    def test_dcp_peer_preparation_preserves_dram_and_page_geometry(self):
        manager = self._manager()
        manager.attn_tp_size = 2
        manager.src_mem_kind = "DRAM"
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[1000, 2000],
            kv_item_lens=[32, 32],
            kv_data_lens=[256, 256],
            kv_layer_ids=[1, 3],
            num_draft_entries=0,
            page_size=4,
            gpu_id=3,
        )
        manager.pp_size = 1
        manager.is_mla_backend = True
        manager.prep_handles = {}
        manager._num_slots_src = 8
        manager._init_equal_tp_prep_handle = Mock()
        _attach_agent(manager, Mock())
        for relayout in (True, False):
            with self.subTest(relayout=relayout):
                peer = SimpleNamespace(
                    decode_tp_size=2,
                    dst_dcp_size=2,
                    dst_kv_mem_kinds=["VRAM", "VRAM"],
                    dst_kv_item_lens=[32, 32],
                    dst_kv_layer_ids=[1, 3],
                    dst_kv_ptrs=[3000, 4000],
                    requires_dcp_relayout=relayout,
                    unified_layout_error=None,
                    dst_draft_rows_dcp_collapsed=False,
                    dst_num_slots=8,
                    agent_name="peer",
                    gpu_id=5,
                )
                _register_kv(manager, {"peer": peer})
                manager._prepare_payload_xfer(peer)
                if relayout:
                    self.assertEqual(peer.dcp_token_item_lens, [8, 8])
                    self.assertEqual(peer.dcp_dst_region_indices, [0, 1])
                    manager._init_equal_tp_prep_handle.assert_not_called()
                else:
                    source, destination = (
                        manager._init_equal_tp_prep_handle.call_args_list
                    )
                    # The memory kind of a list follows its keys' registration.
                    registrations = manager.transport._registrations
                    self.assertEqual(
                        [registrations[key][2] for key in source.args[1]], [-1, -1]
                    )
                    devices = manager._peers["peer"].remote.devices
                    self.assertEqual(
                        [devices[key] for key in destination.args[1]], [5, 5]
                    )
                    self.assertEqual(destination.kwargs["kv_xfer_lens"], [32, 32])

    def test_matching_dcp_transfers_rank_local_pages_with_native_prepared_handles(self):
        manager = self._manager()
        manager.attn_tp_size = 2
        manager.dcp_size, manager.dcp_rank = 2, 1
        manager.is_mla_backend = True
        manager.src_mem_kind = "DRAM"
        manager.pp_size = 1
        manager.prep_handles = {}
        manager._num_slots_src = 8
        manager.kv_args = SimpleNamespace(
            kv_data_ptrs=[1000, 2000],
            kv_item_lens=[32, 32],
            kv_data_lens=[256, 256],
            kv_layer_ids=[1, 3],
            gpu_id=3,
        )
        _attach_agent(manager, Mock())
        manager.agent.prep_xfer_dlist.side_effect = lambda name, *_: name or "source"
        manager.agent.make_prepped_xfer.return_value = "read"
        manager.agent.transfer.return_value = "PROC"
        peer = SimpleNamespace(
            decode_tp_size=2,
            dst_dcp_size=2,
            dst_dcp_rank=1,
            dst_kv_mem_kinds=["VRAM", "VRAM"],
            dst_kv_item_lens=[32, 32],
            dst_kv_layer_ids=[1, 3],
            dst_kv_ptrs=[3000, 4000],
            unified_layout_error=None,
            dst_draft_rows_dcp_collapsed=False,
            dst_num_slots=8,
            agent_name="peer",
            gpu_id=5,
        )
        peer.requires_dcp_relayout = manager.requires_dcp_relayout(2, 1)
        manager.decode_kv_args_table = {"peer": peer}
        _register_kv(manager, {"peer": peer})
        manager._prepare_payload_xfer(peer)
        src_dlist, dst_dlist = manager.agent.prep_xfer_dlist.call_args_list
        self.assertEqual(src_dlist.args[2], "DRAM")
        self.assertEqual(dst_dlist.args[2], "VRAM")
        # With DCP2, the scheduler's virtual page has eight token rows,
        # but each rank transfers a physical four-row page (32 bytes).
        source_pages = np.array([2, 5], dtype=np.int32)
        destination_pages = np.array([3, 1], dtype=np.int32)
        manager.send_kvcache("peer", source_pages, destination_pages)
        transfer = manager.agent.make_prepped_xfer.call_args.args
        # The prepared dlists are strided runs: one descriptor per slot once expanded.
        expand = _expand_runs
        src_descs = expand(src_dlist.args[1])[transfer[2]]
        dst_descs = expand(dst_dlist.args[1])[transfer[4]]
        np.testing.assert_array_equal(src_descs[:, 0], [1064, 1160, 2064, 2160])
        np.testing.assert_array_equal(dst_descs[:, 0], [3096, 3032, 4096, 4032])
        np.testing.assert_array_equal(src_descs[:, 1], [32] * 4)
        np.testing.assert_array_equal(dst_descs[:, 1], [32] * 4)
        self.assertEqual([h.xfer for h in manager._source_reads.handles], ["read"])

    def test_dcp_relayout_bulk_descriptors_preserve_canonical_rows(self):
        # Exercise actual native planning and descriptor creation. Resolve the
        # descriptors against CPU buffers instead of requiring a NIXL device.
        import ctypes

        allocate = torch.empty

        def cpu_allocate(*args, **kwargs):
            kwargs.pop("pin_memory")
            return allocate(*args, **kwargs)

        page_size = 4
        source_pages = np.array([7, 2], dtype=np.int32)
        destination_pages = np.array([6, 1, 4], dtype=np.int32)
        source = np.arange(40, dtype=np.int64)
        host = torch.from_numpy(source.reshape(-1, 1))
        for size in (2, 4, 16):
            for rank in range(size):
                for offset, count in ((0, 1), (0, 7), (1, 8), (3, 5)):
                    with self.subTest(size=size, rank=rank, offset=offset, count=count):
                        destination = np.full(40, -1, dtype=np.int64)
                        manager = self._manager()
                        manager.is_mla_backend = True
                        manager.src_mem_kind = "DRAM"
                        manager.kv_args = SimpleNamespace(
                            page_size=page_size,
                            kv_data_ptrs=[host.data_ptr()],
                            kv_data_lens=[host.nbytes],
                            num_draft_entries=0,
                            gpu_id=3,
                        )
                        manager.engine.families = [
                            SimpleNamespace(
                                tensors=[SimpleNamespace(host_tensors=[host])]
                            )
                        ]
                        manager._dcp_pack_buffers = None
                        manager._dcp_pack_max_tokens = None
                        _attach_agent(manager, Mock())
                        manager.agent.initialize_xfer.return_value = "read"
                        manager.agent.transfer.return_value = "PROC"
                        peer = SimpleNamespace(
                            dst_dcp_size=size,
                            dst_dcp_rank=rank,
                            dst_homogeneous_mem_kind="VRAM",
                            dst_draft_rows_dcp_collapsed=False,
                            dcp_token_item_lens=[8],
                            dcp_dst_region_indices=[0],
                            dst_kv_ptrs=[2000],
                            gpu_id=5,
                        )
                        _register_kv(manager, {"peer": peer})
                        # The native worker's sequence for one relayout peer.
                        plan = build_dcp_token_transfer_plan(
                            source_pages,
                            destination_pages,
                            physical_page_size=page_size,
                            dcp_size=size,
                            dcp_rank=rank,
                            src_page_offset=offset,
                            decode_prefix_len=page_size * size,
                            num_kv_tokens=count,
                            draft_rows_collapsed=peer.dst_draft_rows_dcp_collapsed,
                        )
                        with (
                            patch(
                                "sglang.srt.scala.nixl.torch.empty",
                                side_effect=cpu_allocate,
                            ),
                            patch(
                                "sglang.srt.scala.nixl.get_schedule",
                                return_value=SimpleNamespace(chunked_prefill_size=8),
                            ),
                        ):
                            manager._init_dcp_pack_buffers_once(size)
                            packed = manager._pack_dcp_rank_once(
                                None, peer, plan.target_src_token_indices, {}
                            )
                            handles = manager.send_kvcache_dcp(
                                "peer", peer, plan, packed
                            )
                        expected = destination.copy()
                        for token in range(count):
                            position = offset * page_size + token
                            if position % size == rank:
                                src_row = (
                                    source_pages[token // page_size] * page_size
                                    + token % page_size
                                )
                                local = position // size
                                dst_row = (
                                    destination_pages[local // page_size] * page_size
                                    + local % page_size
                                )
                                expected[dst_row] = source[src_row]
                        if np.all(expected == -1):
                            # A rank that owns no row of the chunk: nothing is
                            # packed and no transfer is created for it.
                            self.assertIsNone(packed)
                            self.assertEqual(handles, [])
                            manager.agent.initialize_xfer.assert_not_called()
                            manager.agent.transfer.assert_not_called()
                            continue
                        self.assertEqual([h.xfer for h in handles], ["read"])
                        src_call, dst_call = manager.agent.get_xfer_descs.call_args_list
                        self.assertEqual(src_call.args[1], "DRAM")
                        self.assertEqual(dst_call.args[1], "VRAM")
                        for src_desc, dst_desc in zip(
                            src_call.args[0], dst_call.args[0]
                        ):
                            src_addr, length, src_device = map(int, src_desc)
                            dst_addr, dst_length, dst_device = map(int, dst_desc)
                            self.assertEqual((src_device, dst_device), (0, 5))
                            self.assertEqual(length, dst_length)
                            dst_row = (dst_addr - 2000) // 8
                            destination[dst_row : dst_row + length // 8] = (
                                np.frombuffer(
                                    ctypes.string_at(src_addr, length), dtype=np.int64
                                )
                            )
                        np.testing.assert_array_equal(destination, expected)
                        self.assertEqual(
                            [h.xfer for h in manager._source_reads.handles], ["read"]
                        )

    def test_native_sender_with_scala_manager_sends_asynchronously(self):
        posted = threading.Event()
        returned = threading.Event()
        queued = []
        manager = self._manager()
        manager._source_reads.handles = [NixlHandle(xfer="read")]
        _attach_agent(manager, SimpleNamespace(check_xfer_state=lambda _: "DONE"))
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.enable_staging = False
        manager.transfer_infos = {1: {0: SimpleNamespace(dst_port=0)}}

        def put(chunk):
            queued.append(chunk)
            posted.set()

        manager.transfer_queues = [SimpleNamespace(put=put)]
        sender = NixlKVSender.__new__(NixlKVSender)
        sender.conclude_state = None
        sender._transfer_start_time = None
        sender._next_send_wait_event = None
        sender.trace_ctx = TraceNullContext()
        sender.bootstrap_room = 1
        sender.aux_index = 0
        sender._prepare_send_indices = Mock(return_value=([], slice(0, 0), True, False))
        sender._record_transfer_indices = Mock()
        sender.kv_mgr = manager

        def send():
            try:
                sender.send(np.array([], dtype=np.int32))
            finally:
                returned.set()

        thread = threading.Thread(target=send)
        thread.start()
        try:
            self.assertTrue(posted.wait(2))
            self.assertTrue(returned.wait(2))
            self.assertEqual(len(manager._room_completions(1)), 1)
            self.assertFalse(hasattr(queued[0], "completion"))
        finally:
            if queued:
                manager._finish_transfer(queued[0])
            thread.join(2)
        self.assertTrue(returned.is_set())
        self.assertEqual(manager._pending_transfers, {})

    def test_native_sender_remains_asynchronous(self):
        sender = NixlKVSender.__new__(NixlKVSender)
        sender.conclude_state = None
        sender._transfer_start_time = None
        sender._next_send_wait_event = None
        sender.trace_ctx = TraceNullContext()
        sender.bootstrap_room = 1
        sender.aux_index = 0
        sender._prepare_send_indices = Mock(return_value=([], slice(0, 0), True, False))
        sender._record_transfer_indices = Mock()
        sender.kv_mgr = SimpleNamespace(
            add_transfer_request=Mock(return_value=None),
            prepare_send_state_indices=lambda state_indices: state_indices,
        )
        sender.send(np.array([], dtype=np.int32))
        sender._record_transfer_indices.assert_called_once()
        # The sender no longer numbers chunks: one send is one queued request.
        sender.kv_mgr.add_transfer_request.assert_called_once()

    def test_pd_policy_allows_decode_without_radix_staging_or_wrong_backend(self):
        args = SimpleNamespace(
            _model_config=None,
            attn_dp_size=1,
            enable_mixed_chunk=False,
            enable_deterministic_inference=False,
            disable_radix_cache=True,
            radix_cache_backend="scala",
            elastic_ep_backend=None,
            disaggregation_mode="prefill",
            disaggregation_transfer_backend="nixl",
            disaggregation_decode_retraction_backup=None,
            disaggregation_decode_enable_offload_kvcache=False,
            disaggregation_enable_kv_checksum=False,
            disable_overlap_schedule=True,
            dcp_size=1,
            page_size=64,
            scala_resident_layers=None,
            kv_cache_dtype="bfloat16",
            enable_two_batch_overlap=False,
            lora_paths=None,
            enable_lora=False,
            dllm_algorithm=None,
            enable_hierarchical_cache=False,
            enable_lmcache=False,
            enable_flexkv=False,
            enable_unified_cache_external_linker=False,
            enable_unified_memory=False,
            enable_kv_cache_sharding=False,
            enable_nvidia_megakernel=False,
            enable_amd_monokernel=False,
            enable_hisparse=False,
            enable_streaming_session=False,
            enable_pd_role_switch=False,
            enable_paged_experts=False,
        )
        with patch(
            "sglang.srt.environ.envs.SGLANG_DISAGG_STAGING_BUFFER.get",
            return_value=False,
        ):
            _validate_final_runtime(args)
            args.dcp_size = 2
            args.disable_overlap_schedule = False
            _validate_final_runtime(args)
            args.disaggregation_mode = "decode"
            _validate_final_runtime(args)
            args.disable_radix_cache = False
            with self.assertRaisesRegex(ValueError, "radix cache"):
                _validate_final_runtime(args)
            args.disable_radix_cache = True
            args.disaggregation_decode_retraction_backup = "host_pool"
            with self.assertRaisesRegex(ValueError, "CPU tensor"):
                _validate_final_runtime(args)
            args.disaggregation_decode_retraction_backup = None
            for field, value, error in (
                ("disaggregation_transfer_backend", "mooncake", "NIXL"),
                ("scala_resident_layers", [0], "fully streamed"),
                ("kv_cache_dtype", "fp4_mx_block16", "FP4"),
            ):
                original = getattr(args, field)
                setattr(args, field, value)
                with self.assertRaisesRegex(ValueError, error):
                    _validate_final_runtime(args)
                setattr(args, field, original)
        with patch(
            "sglang.srt.environ.envs.SGLANG_DISAGG_STAGING_BUFFER.get",
            return_value=True,
        ):
            with self.assertRaisesRegex(ValueError, "staging"):
                _validate_final_runtime(args)


if __name__ == "__main__":
    unittest.main()
