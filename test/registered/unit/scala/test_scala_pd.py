# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0

"""Canonical PD export and source-read retirement contracts (CPU only)."""

import itertools
import sys
import threading
import unittest
from array import array
from collections import defaultdict
from concurrent.futures import Future
from copy import copy
from types import SimpleNamespace
from unittest.mock import Mock, PropertyMock, patch

import numpy as np
import torch

from sglang.srt.arg_groups.scala_hook import _validate_final_runtime
from sglang.srt.configs.mamba_utils import KimiLinearStateShape
from sglang.srt.disaggregation.base.conn import KVArgs, KVPoll
from sglang.srt.disaggregation.common.dcp.plan import (
    DCPTokenTransferPlan,
    build_dcp_token_transfer_plan,
)
from sglang.srt.disaggregation.common.messages import Inbound
from sglang.srt.disaggregation.common.negotiation import WireVersion
from sglang.srt.disaggregation.common.utils import TransferKVChunk
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.nixl.buffers import BufferKeys
from sglang.srt.disaggregation.nixl.conn import (
    NixlKVBootstrapServer,
    NixlKVManager,
    NixlKVReceiver,
    NixlKVSender,
)
from sglang.srt.disaggregation.nixl.peer_info import TransferInfo
from sglang.srt.disaggregation.nixl.transport import (
    NixlTransferError,
    Registration,
    _expand_runs,
)
from sglang.srt.disaggregation.nixl.wire import legacy as nixl_legacy
from sglang.srt.disaggregation.nixl.wire import v1 as nixl_v1
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import (
    KVClassType,
    TransferBackend,
    get_kv_class,
)
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.managers.scheduler_components.inflight_steps import InflightSteps
from sglang.srt.mem_cache.allocation import alloc_paged_token_slots_decode
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv_cache_configurator.configurator import (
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
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.nixl_utils import nixl_peer, nixl_peer_layout, nixl_registration
from sglang.test.test_utils import CustomTestCase
from sglang.test.tree_slots import tree_slots_of

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _attach_agent(manager, agent):
    """Run the SCALA transport over a stub NIXL agent."""
    manager.agent = agent
    manager.transport = ScalaNixlTransport(agent=agent)
    manager.transport.on_uncertain_read = manager._track_source_read
    manager._staging_key_indices = itertools.count()
    manager._staging_keys = {}
    manager._peers = {}


def _register_kv(manager):
    """Register the manager's canonical KV regions as pinned host memory."""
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
    manager.agent.register_memory.reset_mock()


def _dcp_peer(manager, *, size, rank, width, name="peer", gpu_id=5):
    return nixl_peer(
        manager.transport,
        name,
        gpu_id=gpu_id,
        kv=[2000],
        layout=nixl_peer_layout(
            attn_tp_size=size, tp_rank=rank, dcp_size=size, dcp_rank=rank
        ),
        dst_homogeneous_mem_kind="VRAM",
        dcp_token_item_lens=[width],
        dcp_dst_region_indices=[0],
    )


def _page_peer(manager, rank):
    return nixl_peer(
        manager.transport,
        "peer",
        gpu_id=5,
        kv=[3000, 4000],
        layout=nixl_peer_layout(
            attn_tp_size=2,
            dcp_size=2,
            dcp_rank=rank,
            kv_item_lens=[32, 32],
            kv_layer_ids=[1, 3],
            num_slots=8,
        ),
    )


class _PrefillScheduler(SchedulerDisaggregationPrefillMixin, SimpleNamespace):
    """Exercise the native prefill loop and release paths without a model."""


class TestScalaPD(CustomTestCase):
    def test_native_pd_modules_do_not_depend_on_scala(self):
        # The native NIXL stack must be usable even if the adapter cannot load.
        with (
            patch.dict(sys.modules, {"sglang.srt.scala.nixl": None}),
            get_context().override_server_args(enable_scala=False),
        ):
            native = {
                KVClassType.KVARGS: KVArgs,
                KVClassType.MANAGER: NixlKVManager,
                KVClassType.SENDER: NixlKVSender,
                KVClassType.RECEIVER: NixlKVReceiver,
                KVClassType.BOOTSTRAP_SERVER: NixlKVBootstrapServer,
            }
            for kind, expected in native.items():
                with self.subTest(kind=kind):
                    self.assertIs(get_kv_class(TransferBackend.NIXL, kind), expected)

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

    def _cpu_pack_allocations(self):
        allocate = torch.empty

        def cpu_allocate(*args, **kwargs):
            self.assertTrue(kwargs.pop("pin_memory"))
            self.assertEqual(kwargs["device"], "cpu")
            return allocate(*args, **kwargs)

        return patch("sglang.srt.scala.nixl.torch.empty", side_effect=cpu_allocate)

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
        _attach_agent(manager, Mock())
        manager.agent.initialize_xfer.return_value = "read"
        manager.agent.transfer.return_value = "PROC"
        manager.agent.check_xfer_state.return_value = "DONE"

        peers = [_dcp_peer(manager, size=2, rank=rank, width=64) for rank in range(2)]

        def send(rows, rank, packed_source_by_dcp_rank):
            rows = np.array(rows, dtype=np.int64)
            empty = np.empty((0,), dtype=np.int64)
            plan = DCPTokenTransferPlan(
                rows, np.arange(len(rows), dtype=np.int64), empty, empty
            )
            dst_info = peers[rank]
            with self._cpu_pack_allocations():
                packed = manager._pack_dcp_rank_once(
                    None, dst_info, rows, packed_source_by_dcp_rank
                )
            manager.agent.check_xfer_state.reset_mock()
            manager.send_kvcache_dcp(dst_info, plan, packed)
            manager.agent.check_xfer_state.assert_called_once_with("read")
            self.assertEqual(manager._source_reads.uncertain, [])
            descriptors = manager.agent.get_xfer_descs.call_args_list[-2].args[0]
            # Four alternating canonical rows must become ONE bulk descriptor.
            self.assertEqual(len(descriptors), 1)
            ptr, size, device = map(int, descriptors[0])
            self.assertEqual(device, 0)
            contents = np.frombuffer(ctypes.string_at(ptr, size), dtype=np.int64)
            np.testing.assert_array_equal(contents, source[rows].numpy().ravel())
            return ptr, size, packed

        with get_context().override_server_args(chunked_prefill_size=8):
            _register_kv(manager)
            manager._init_dcp_pack_buffers_once(2)
            # No HBM pack buffer: the worker passes pack_buffer=None.
            self.assertEqual(manager._dcp_pack_buffers, [])
            self.assertEqual(manager._dcp_pack_max_tokens, 8)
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
            self.assertEqual(manager.agent.register_memory.call_count, 2)
            # An empty rank packs nothing and posts nothing.
            empty_sources = {}
            empty_peer = peers[0]
            none = np.empty((0,), dtype=np.int64)
            self.assertIsNone(
                manager._pack_dcp_rank_once(None, empty_peer, none, empty_sources)
            )
            manager.agent.transfer.reset_mock()
            manager.send_kvcache_dcp(
                empty_peer, DCPTokenTransferPlan(none, none, none, none), None
            )
            manager.agent.transfer.assert_not_called()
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
        manager.kv_args = SimpleNamespace(page_size=4)
        peer = nixl_peer(None, "peer", layout=nixl_peer_layout(dcp_size=2))
        _attach_agent(manager, Mock())
        with get_context().override_server_args(
            chunked_prefill_size=-1, max_prefill_tokens=4
        ):
            manager._init_dcp_pack_buffers_once(2)
        with self.assertRaisesRegex(RuntimeError, "chunk exceeds"):
            manager._pack_dcp_rows(peer, np.arange(3))
        manager.agent.register_memory.assert_not_called()

    def _assert_packing_blocked(self, manager):
        peer = nixl_peer(None, "peer", layout=nixl_peer_layout(dcp_size=2))
        with self.assertRaisesRegex(RuntimeError, "unproven retirement"):
            manager._pack_dcp_rows(peer, np.array([0]))

    def test_dcp_packing_fail_stops_after_unknown_read_retirement(self):
        manager = self._manager()
        _attach_agent(manager, Mock())
        manager.agent.transfer.return_value = "PROC"
        manager.agent.check_xfer_state.side_effect = RuntimeError("unknown state")
        with self.assertRaisesRegex(NixlTransferError, "state unreadable"):
            manager.transport._transfer_sync("read")
        manager.transfer_queues = [Mock()]
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        manager._finish_transfer(chunk)
        self._assert_packing_blocked(manager)

    def test_dcp_worker_reuses_rank_buffers_only_after_each_window_settles(self):
        """One send spanning three windows must reuse two registered buffers
        without overwriting a source that NIXL is still reading."""
        import ctypes

        manager = self._manager()
        host = torch.arange(28, dtype=torch.int64).reshape(-1, 1)
        manager.kv_args = SimpleNamespace(
            page_size=4,
            kv_data_ptrs=[host.data_ptr()],
            kv_data_lens=[host.nbytes],
            num_draft_entries=0,
        )
        manager.engine.families = [
            SimpleNamespace(tensors=[SimpleNamespace(host_tensors=[host])])
        ]
        manager.src_mem_kind = "DRAM"
        manager.aux_writer_tp = None
        manager.send_kv_status_message = Mock()
        agent = Mock()
        _attach_agent(manager, agent)
        _register_kv(manager)
        manager.transfer_infos[1] = {
            _dcp_peer(
                manager, size=2, rank=rank, width=8, name=f"peer{rank}", gpu_id=rank
            ): TransferInfo(
                room=1,
                endpoint="decode",
                dst_port=1000 + rank,
                agent_name=f"peer{rank}",
                dst_kv_indices=np.arange(3, dtype=np.int32),
                dst_aux_index=0,
                required_dst_info_num=2,
                dst_state_indices=[],
                decode_prefix_len=8,
            )
            for rank in range(2)
        }
        agent.get_xfer_descs.side_effect = lambda descs, kind: descs
        agent.initialize_xfer.side_effect = lambda op, src, dst, peer: SimpleNamespace(
            peer=peer, src=src, dst=dst, pending=True
        )
        agent.transfer.return_value = "PROC"
        queue = Mock()
        manager.transfer_queues = [queue]
        sender = self._sender(manager)
        sender.init(num_kv_indices=5, aux_index=0)
        sender.send(np.arange(2, 7, dtype=np.int32), num_kv_tokens=19)
        (completion,) = manager._room_completions(1)
        (chunk,) = queue.put.call_args.args
        queue.get.side_effect = [chunk, StopIteration]

        # Sample the actual packed bytes on completion, one poll after posting.
        received = defaultdict(list)

        def check(xfer):
            if xfer.pending:
                xfer.pending = False
                return "PROC"
            self.assertFalse(completion.done())
            [(ptr, size, _)] = xfer.src
            [(dest, _, _)] = xfer.dst
            self.assertEqual(int(dest), 2000 + 8 * len(received[xfer.peer]))
            received[xfer.peer].extend(
                np.frombuffer(ctypes.string_at(int(ptr), int(size)), dtype=np.int64)
            )
            return "DONE"

        agent.check_xfer_state.side_effect = check
        with (
            get_context().override_server_args(chunked_prefill_size=6),
            self._cpu_pack_allocations(),
        ):
            manager._init_dcp_pack_buffers_once(2)
            self.assertEqual(manager._dcp_pack_max_tokens, 8)
            agent.register_memory.assert_not_called()
            with self.assertRaises(StopIteration):
                manager.transfer_worker(queue)

        self.assertEqual(sender.poll(), KVPoll.Success)
        self.assertEqual(manager.send_counts(1), (1, 1))
        self.assertTrue(completion.done())
        completion.result()
        self.assertEqual(received["peer0"], list(range(8, 27, 2)))
        self.assertEqual(received["peer1"], list(range(9, 27, 2)))
        self.assertEqual(agent.transfer.call_count, 6)
        # Two four-row registrations cover all three windows.
        self.assertEqual(
            [call.args[0][0][1] for call in agent.register_memory.call_args_list],
            [32, 32],
        )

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
                with self.assertRaisesRegex(
                    NixlTransferError, "rejected the post"
                ) as post:
                    manager.transport._transfer_sync("read")
                self.assertTrue(post.exception.rejected)
                # The read may have started: it stays tracked.
                self.assertEqual(manager._source_reads.uncertain, ["read"])
                with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
                    manager._finish_transfer(chunk)
                self.assertEqual(polls, ["read"])
                self.assertTrue(completion.done())
                with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
                    completion.result()
                self.assertTrue(manager._source_reads.retirement_failed)
                self.assertEqual(manager._source_reads.uncertain, [])
                # The existing fail-stop: no terminal poll, no further packing.
                self.assertEqual(len(manager._pending_transfers), 1)
                with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
                    manager.check_status(1)
                self._assert_packing_blocked(manager)

        # Healthy reads still have no error deadline.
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
        with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager.transport._transfer_sync("read")
            self.assertEqual(states, [])
            self.assertFalse(completion.done())
            self.assertEqual(manager._source_reads.uncertain, [])
            manager._finish_transfer(chunk)
        self.assertIsNone(completion.result())
        self.assertEqual(manager._pending_transfers, {})
        self.assertFalse(manager._source_reads.retirement_failed)

    @staticmethod
    def _manager():
        # Keep SCALA's constructor, without native network and worker startup.
        with (
            patch.object(NixlKVManager, "__init__", return_value=None),
            patch("sglang.srt.scala.nixl.get_runtime", return_value=SimpleNamespace()),
        ):
            manager = ScalaNixlKVManager(
                SimpleNamespace(kv_data_ptrs=[]), DisaggregationMode.PREFILL, Mock()
            )
        manager.disaggregation_mode = DisaggregationMode.PREFILL
        manager.enable_staging = manager.enable_kv_packing = False
        manager.exchange_aux_item_lens = False
        manager.is_dummy_cp_rank = manager.enable_all_cp_ranks_for_transfer = False
        manager._dcp_pack_buffers = None
        manager.request_status = {1: KVPoll.Transferring}
        manager.transfer_infos = {}
        manager.req_to_decode_prefix_len = {}
        manager.failure_lock, manager.failure_records = threading.Lock(), {}
        manager._staging_outstanding, manager._deferred_ack_targets = {}, {}
        manager._deferred_ack_poisoned_rooms = set()
        return manager

    @staticmethod
    def _sender(manager):
        with patch(
            "sglang.srt.disaggregation.common.conn.get_parallel",
            return_value=SimpleNamespace(num_dp_ranks=1),
        ):
            return NixlKVSender(manager, "localhost", 1)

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

    @staticmethod
    def _mla_pool(size, page_size):
        with get_context().override_server_args(scala_resident_layers=None):
            return ScalaKimiMLATokenToKVPool(
                size=size,
                dtype=torch.bfloat16,
                page_size=page_size,
                layer_num=len(KIMI_LINEAR_48B_MLA_LAYER_IDS),
                device="cpu",
                enable_memory_saver=False,
                kv_lora_rank=4,
                qk_rope_head_dim=2,
            )

    def test_mla_export_has_one_distinct_canonical_region_per_layer(self):
        pool = self._mla_pool(size=128, page_size=64)
        ptrs, lens, items = pool.get_contiguous_buf_infos()
        self.assertEqual(len(set(ptrs)), len(KIMI_LINEAR_48B_MLA_LAYER_IDS))
        self.assertEqual(items, [64 * 6 * 2] * len(ptrs))
        self.assertEqual(lens, [192 * 6 * 2] * len(ptrs))
        self.assertTrue(set(ptrs).isdisjoint(t.data_ptr() for t in pool.arenas))

    @staticmethod
    def _mamba_pool_kwargs(size):
        cache_params = SimpleNamespace(
            shape=KimiLinearStateShape.create(
                tp_world_size=1, num_heads=4, head_dim=2, conv_kernel_size=4
            ),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            is_kda=True,
        )
        return dict(
            size=size,
            spec_state_size=3,
            device="cpu",
            enable_memory_saver=False,
            cache_params=cache_params,
            mamba_layer_ids=list(KIMI_LINEAR_48B_KDA_LAYER_IDS),
        )

    def test_recurrent_export_contains_all_logical_layers_in_tensor_order(self):
        kwargs = self._mamba_pool_kwargs(size=2)
        with get_context().override_server_args(scala_resident_layers=None):
            pool = ScalaHybridMambaPool(**kwargs)
        native = MambaPool(**kwargs)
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
        for scala_method, native_method in (
            (pool.get_state_dim_per_tensor, native.get_state_dim_per_tensor),
            (pool.get_state_slice_outer_counts, native.get_state_slice_outer_counts),
            (pool.get_state_conv_shard_groups, native.get_state_conv_shard_groups),
        ):
            values = scala_method()
            self.assertEqual(len(values), len(ptrs))
            self.assertEqual(values, native_method())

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
        _attach_agent(manager, Mock())
        manager.agent.transfer.return_value = "PROC"
        manager.agent.check_xfer_state.side_effect = RuntimeError("unknown read state")
        with self.assertRaisesRegex(NixlTransferError, "state unreadable"):
            manager.transport._transfer_sync("read")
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
        sender = self._sender(manager)
        manager.transfer_queues = [Mock()]
        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=Mock(side_effect=RuntimeError("post rejected")),
                check_xfer_state=lambda handle: "PROC",  # never terminal
            ),
        )
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        with self.assertRaisesRegex(NixlTransferError, "rejected the post"):
            manager.transport._transfer_sync("read")
        with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager._finish_transfer(chunk)
        # The native worker concludes the room once the post is rejected.
        manager.request_status[1] = KVPoll.Failed

        req = SimpleNamespace(
            rid="r",
            disagg_kv_sender=sender,
            metadata_buffer_index=-1,
            pending_bootstrap=False,
        )
        scheduler = _PrefillScheduler(req_to_metadata_buffer_idx_allocator=Mock())
        with self.assertLogs("sglang.srt.disaggregation.prefill", "ERROR") as logs:
            scheduler.release_prefill_sender(req, abort_sender=True)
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
        batches = [SimpleNamespace(name=name, reqs=[]) for name in ("A", "B")]
        for batch in batches:
            batch.copy = lambda batch=batch: batch
        plans = iter(batches + [None])
        scheduler = _PrefillScheduler(
            gracefully_exit=False,
            inflight_steps=InflightSteps(),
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
            scheduler.event_loop_overlap_disagg_prefill()
        self.assertEqual(
            order, ["launch A", "poll", "launch B", "send A", "poll", "send B", "poll"]
        )
        # Both sends returned to native scheduling while the chunks remain live.
        self.assertEqual(len(manager._room_completions(1)), 2)

    def test_native_abort_waits_for_posted_reads_and_queued_chunks(self):
        manager = self._manager()
        sender = self._sender(manager)
        manager.transfer_queues = [Mock()]
        chunks = [
            TransferKVChunk(1, np.array([page]), slice(0, 1), False, index, None)
            for index, page in enumerate((2, 3))
        ]
        for chunk in chunks:
            manager._enqueue_transfer_chunk(chunk, 0)
        posted, retire, returned = (
            threading.Event(),
            threading.Event(),
            threading.Event(),
        )
        errors = []

        def check(_):
            posted.set()
            return "DONE" if retire.is_set() else "PROC"

        _attach_agent(
            manager, SimpleNamespace(transfer=lambda _: "PROC", check_xfer_state=check)
        )

        def worker():
            manager.transport._transfer_sync("read")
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
        sender = self._sender(manager)
        manager.transfer_queues = [Mock()]
        chunk = TransferKVChunk(1, np.array([1]), slice(0, 1), True, 0, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        manager.request_status[1] = KVPoll.Success
        sender.get_transfer_metric = Mock(return_value=None)
        req = Req(
            rid="request",
            origin_input_text="",
            origin_input_ids=array("q", [1]),
            sampling_params=SamplingParams(temperature=0, max_new_tokens=16),
            bootstrap_host="native",
        )
        req.disagg_kv_sender = sender
        req.time_stats = Mock()
        req.time_stats.compute_and_observe_kv_transfer_metrics.return_value = None
        scheduler = _PrefillScheduler(
            scheduler_stage_metrics=None,
            disaggregation_mode=DisaggregationMode.PREFILL,
            transfer_backend=TransferBackend.NIXL,
            disagg_prefill_transfer_queue=[req],
            disagg_prefill_deferred_frees={req: [1]},
            tree_cache=Mock(),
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
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [])
            release.assert_not_called()
            scheduler.tree_cache.apply_deferred_frees.assert_not_called()
            metadata_release.assert_not_called()
            self.assertEqual(scheduler.disagg_prefill_transfer_queue, [req])
            manager._finish_transfer(chunk)
            self.assertEqual(scheduler.process_disagg_prefill_transfer_queue(), [req])
            scheduler.tree_cache.apply_deferred_frees.assert_called_once_with([1])
            release.assert_called_once_with(req, checkpoint=True)
            metadata_release.assert_called_once()
            self.assertEqual(scheduler.disagg_prefill_transfer_queue, [])
            self.assertNotIn(1, manager.request_status)

    def _send_recurrent_state(self, *, dst_kv_mem_kinds, length):
        """One recurrent-state send through real registration and peer import."""
        manager = self._manager()
        manager.pp_size = 1
        manager.attn_tp_size = manager.dcp_size = 1
        manager.dcp_rank = 0
        manager.is_mla_backend = manager.is_hybrid_mla_backend = False
        manager._peer_wire_versions = None
        manager._peer_agents = {}
        manager._prepared_state_plans = {}
        manager._prepared_state_components = manager._prepared_state_component_indices(
            "UCX"
        )
        manager._num_slots_src = 8
        manager.kv_args = SimpleNamespace(
            gpu_id=3,
            kv_data_ptrs=[100],
            kv_data_lens=[256],
            kv_data_mem_kinds=["DRAM"],
            kv_item_lens=[32],
            kv_layer_ids=[1],
            dsa_kv_format=None,
            aux_data_ptrs=[],
            aux_data_lens=[],
            state_data_ptrs=[[1000]],
            state_data_lens=[[4096]],
        )
        manager._local_keys = BufferKeys.for_buffers([100], [], [[1000]])
        _attach_agent(manager, Mock())
        manager.agent.initialize_xfer.return_value = "state"
        manager.agent.transfer.return_value = "PROC"
        manager.agent.check_xfer_state.return_value = "DONE"
        manager.register_buffer_to_engine()
        registration = nixl_registration(
            "peer",
            gpu_id=4,
            kv=[500],
            state=[[2000]],
            layout=nixl_peer_layout(
                kv_mem_kinds=dst_kv_mem_kinds,
                kv_item_len=32,
                kv_item_lens=[32],
                kv_layer_ids=[1],
                num_slots=8,
                state_item_lens=[[length]],
                state_layer_ids=[[7]],
                state_dim_per_tensor=[[]],
            ),
        )
        frames = nixl_legacy.encode_register(registration)
        manager._on_register(nixl_legacy.parse_register(frames[1:]))
        peer = manager._peers["peer"]
        self.assertIsNone(peer.layout_rejection)
        # A repeated REGISTER must reuse the peer already bound to live rooms,
        # including when the same registration arrives on the newer wire.
        for version in (1, 2):
            body, blobs = nixl_v1.encode_register(registration, transport_ver=version)
            inbound = Inbound(WireVersion(1, version), body, blobs)
            manager._on_register(nixl_v1.parse_register(inbound))
            self.assertIs(manager._peers["peer"], peer)
        manager._send_mamba_state(
            peer,
            [2],
            [1000],
            [length],
            peer.state_registered[0],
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
                args = SimpleNamespace(
                    gpu_id=3,
                    kv_data_ptrs=[],
                    kv_data_lens=[],
                    kv_data_mem_kinds=[],
                    aux_data_ptrs=[500],
                    aux_data_lens=[32],
                    state_data_ptrs=[[1000]],
                    state_data_lens=[[128]],
                )
                agent = Mock()
                agent.register_memory.return_value = ["desc"]
                manager = SimpleNamespace(
                    kv_args=args,
                    _local_keys=BufferKeys.for_buffers([], [500], [[1000]]),
                    state_mem_kind=manager_cls.state_mem_kind,
                    transport=manager_cls.transport_class(agent=agent),
                )
                manager_cls.register_buffer_to_engine(manager)
                registered = {
                    (tuple(region), call.args[1])
                    for call in agent.register_memory.call_args_list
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
        manager._retire_source_reads(["bad", "slow"])
        self.assertEqual(calls, ["bad", "slow", "slow"])

    def test_failed_window_bounds_retirement_of_a_pending_peer(self):
        manager = self._manager()
        manager.transfer_queues = [Mock()]
        chunk = TransferKVChunk(1, np.array([0]), slice(0, 1), False, None, None)
        manager._enqueue_transfer_chunk(chunk, 0)
        agent = Mock()
        _attach_agent(manager, agent)
        agent.transfer.return_value = "PROC"
        # The first write reports ERR. A second peer loses its poll result
        # and still owns its source at the retirement deadline.
        slow = iter(["unreadable", "PROC", "DONE"])

        def check(xfer):
            if xfer == "bad":
                return "ERR"
            state = next(slow)
            if state == "unreadable":
                raise RuntimeError("poll failed")
            return state

        agent.check_xfer_state.side_effect = check
        with self.assertRaisesRegex(NixlTransferError, "reported ERR"):
            manager.transport._transfer_sync("bad")
        with self.assertRaisesRegex(NixlTransferError, "state unreadable"):
            manager.transport._transfer_sync("slow")
        self.assertEqual(manager._source_reads.uncertain, ["bad", "slow"])
        with patch("sglang.srt.scala.nixl.NIXL_ERR_SETTLE_TIMEOUT_S", 0):
            manager._finish_transfer(chunk)
        with self.assertRaisesRegex(RuntimeError, "could not prove retirement"):
            manager.check_status(1)
        self._assert_packing_blocked(manager)
        self.assertEqual(list(slow), ["DONE"])

    def test_worker_retires_reads_posted_before_a_later_component_fails(self):
        manager = self._manager()
        manager.kv_args = SimpleNamespace(kv_data_ptrs=[1000])
        manager.enable_deferred_decode_kv_release = False
        manager.attn_tp_size = 1
        manager.is_mla_backend = True
        manager.is_hybrid_mla_backend = False
        manager.check_status = Mock(return_value=KVPoll.Transferring)
        manager.update_status = Mock()
        manager.send_kv_status_message = Mock()
        completion = Future()
        calls = []
        resolved_at_poll = []
        # KV completes synchronously. The state poll fails before the NIC
        # reports a terminal state, so the worker must recover that read.
        states = {"kv": ["PROC", "DONE"], "state": ["PROC", "unreadable", "ERR"]}

        def check(handle):
            calls.append(handle)
            resolved_at_poll.append(completion.done())
            state = states[handle].pop(0)
            if state == "unreadable":
                raise RuntimeError("later component failed")
            return state

        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=lambda handle: "PROC",
                check_xfer_state=check,
                check_remote_metadata=lambda agent_name: True,
                add_remote_agent=lambda metadata: None,
            ),
        )

        peer = nixl_peer(
            manager.transport,
            "peer",
            kv=[2000],
            aux=[4000],
            state=[[3000]],
            dst_homogeneous_mem_kind="VRAM",
            layout=nixl_peer_layout(
                state_item_lens=[[64]], state_dim_per_tensor=[[]], state_layer_ids=[[7]]
            ),
        )
        manager.transfer_infos[1] = {
            peer: TransferInfo(
                room=1,
                agent_name="peer",
                endpoint="decode",
                dst_port=1,
                dst_kv_indices=np.array([3]),
                dst_aux_index=0,
                required_dst_info_num=1,
                dst_state_indices=[[4]],
            )
        }

        def send_kv(*args, **kwargs):
            manager.transport._transfer_sync("kv")

        def send_state(*args, **kwargs):
            manager.transport._transfer_sync("state")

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
        self.assertEqual(calls, ["kv", "kv", "state", "state", "state"])
        self.assertEqual(states, {"kv": [], "state": []})
        # Every posted read retired before the completion resolved.
        self.assertEqual(resolved_at_poll, [False] * len(calls))
        manager.update_status.assert_called_with(1, KVPoll.Failed)
        self.assertEqual(manager._pending_transfers, {})

    def test_canonical_peer_requires_matching_tp_and_homogeneous_decoder(self):
        manager = self._manager()
        manager.attn_tp_size = 2

        def peer(tp_size, kinds):
            return nixl_peer(
                None,
                "peer",
                kv=[1000, 2000],
                layout=nixl_peer_layout(attn_tp_size=tp_size, kv_mem_kinds=kinds),
            )

        with self.assertRaisesRegex(ValueError, "matching"):
            manager._prepare_payload_xfer(peer(1, ["VRAM", "VRAM"]))
        valid = peer(2, ["DRAM", "DRAM"])
        manager.kv_args = SimpleNamespace(kv_item_lens=[])
        with patch.object(
            NixlKVManager,
            "_prepare_payload_xfer",
            autospec=True,
            side_effect=NixlKVManager._prepare_payload_xfer,
        ) as prepare:
            self.assertIs(manager._prepare_payload_xfer(valid), valid)
        prepare.assert_called_once_with(manager, valid)
        with self.assertRaisesRegex(ValueError, "one memory kind"):
            manager._prepare_payload_xfer(peer(2, ["DRAM", "VRAM"]))

    def test_recurrent_state_uses_the_decoder_canonical_memory_kind(self):
        manager, src, dst = self._send_recurrent_state(
            dst_kv_mem_kinds=["DRAM"], length=32
        )
        self.assertEqual(src, ([[1064, 32, 0]], "DRAM"))
        self.assertEqual(dst, ([[2160, 32, 0]], "DRAM"))
        manager.agent.check_xfer_state.assert_called_once_with("state")
        self.assertEqual(manager._source_reads.uncertain, [])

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
        from sglang.srt.mem_cache.decode_prealloc import (
            DecodePreallocator,
            binds_window_tails,
        )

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

        queue = SimpleNamespace(
            preallocator=DecodePreallocator(
                table,
                allocator,
                reserve=0,
                tree_cache=cache,
                bind_window_tails=binds_window_tails(pool, allocator),
            ),
            tree_cache=cache,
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
            kv_loc = DecodePreallocQueue._pre_alloc(queue, req)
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
                seq_lens_cpu=seq_lens + 1,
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
                self.assertIs(
                    configurator_cls.get_hybrid_mamba_decode_req_pool_class(
                        SimpleNamespace()
                    ),
                    expected_pool,
                )

    def test_decode_request_pool_preserves_native_capacity_and_tracks_slots(self):
        from sglang.srt.disaggregation.decode import HybridMambaDecodeReqToTokenPool
        from sglang.srt.scala.hybrid_pool import ScalaHybridReqToTokenPool

        params = SimpleNamespace(
            shape=SimpleNamespace(conv=[(3, 2), (2, 4)], temporal=(2, 3, 4)),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
            is_kda=True,
        )
        with get_context().override_server_args(
            enable_int8_mamba_checkpoint=False, scala_resident_layers=None
        ):
            pool = ScalaHybridMambaDecodeReqToTokenPool(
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
        configurator = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=hf_config)
        )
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
            standalone_cls = ScalaKVCacheConfigurator.get_hybrid_req_pool_class(
                configurator
            )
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
                ScalaKVCacheConfigurator.get_hybrid_mamba_decode_req_pool_class(
                    configurator
                ),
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
        with get_context().override_server_args(scala_resident_layers=None):
            state_pool = ScalaHybridMambaPool(**self._mamba_pool_kwargs(size=8))
        pool = ScalaHybridLinearKVPool(
            size=8,
            dtype=torch.bfloat16,
            page_size=4,
            head_num=1,
            head_dim=1,
            full_attention_layer_ids=list(KIMI_LINEAR_48B_MLA_LAYER_IDS),
            device="cpu",
            mamba_pool=state_pool,
            use_mla=True,
            full_kv_pool=self._mla_pool(size=8, page_size=4),
        )
        kv_storage = pool.full_kv_pool.canonical_host
        state_storage = state_pool.canonical_hosts[0]
        for storage in (kv_storage, state_storage):
            storage.buffer.copy_(
                torch.arange(storage.buffer.numel()).view_as(storage.buffer)
            )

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
        pool = self._mla_pool(size=8, page_size=4)
        storage = pool.canonical_host
        storage.buffer.copy_(
            torch.arange(storage.buffer.numel()).view_as(storage.buffer)
        )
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
            seq_lens_cpu=torch.tensor([9]),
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
            scheduler._try_update_running_batch = Mock(return_value=None)
            plan = build(scheduler, running)
            self.assertIsNone(plan.batch_to_run)
            self.assertIs(plan.running_batch, running)
            stamp.assert_not_called()
            scheduler._try_update_running_batch = Mock(return_value=running)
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
                manager.dcp_size, manager.dcp_rank = (1 if relayout else 2), 0
                _register_kv(manager)
                peer = manager._prepare_payload_xfer(_page_peer(manager, rank=0))
                self.assertEqual(peer.requires_dcp_relayout, relayout)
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
                    devices = peer.remote.devices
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
        manager.agent.check_xfer_state.return_value = "DONE"
        _register_kv(manager)
        peer = manager._prepare_payload_xfer(_page_peer(manager, rank=1))
        self.assertFalse(peer.requires_dcp_relayout)
        src_dlist, dst_dlist = manager.agent.prep_xfer_dlist.call_args_list
        self.assertEqual(src_dlist.args[2], "DRAM")
        self.assertEqual(dst_dlist.args[2], "VRAM")
        # With DCP2, the scheduler's virtual page has eight token rows,
        # but each rank transfers a physical four-row page (32 bytes).
        source_pages = np.array([2, 5], dtype=np.int32)
        destination_pages = np.array([3, 1], dtype=np.int32)
        manager.send_kvcache(peer, source_pages, destination_pages)
        transfer = manager.agent.make_prepped_xfer.call_args.args
        # The prepared dlists are strided runs: one descriptor per slot once expanded.
        expand = _expand_runs
        src_descs = expand(src_dlist.args[1])[transfer[2]]
        dst_descs = expand(dst_dlist.args[1])[transfer[4]]
        np.testing.assert_array_equal(src_descs[:, 0], [1064, 1160, 2064, 2160])
        np.testing.assert_array_equal(dst_descs[:, 0], [3096, 3032, 4096, 4032])
        np.testing.assert_array_equal(src_descs[:, 1], [32] * 4)
        np.testing.assert_array_equal(dst_descs[:, 1], [32] * 4)
        manager.agent.check_xfer_state.assert_called_once_with("read")
        self.assertEqual(manager._source_reads.uncertain, [])

    def test_dcp_relayout_bulk_descriptors_preserve_canonical_rows(self):
        # Exercise actual native planning and descriptor creation. Resolve the
        # descriptors against CPU buffers instead of requiring a NIXL device.
        import ctypes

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
                        _attach_agent(manager, Mock())
                        manager.agent.initialize_xfer.return_value = "read"
                        manager.agent.transfer.return_value = "PROC"
                        manager.agent.check_xfer_state.return_value = "DONE"
                        _register_kv(manager)
                        peer = _dcp_peer(manager, size=size, rank=rank, width=8)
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
                            draft_rows_collapsed=peer.layout.draft_rows_dcp_collapsed,
                        )
                        with (
                            self._cpu_pack_allocations(),
                            get_context().override_server_args(chunked_prefill_size=8),
                        ):
                            manager._init_dcp_pack_buffers_once(size)
                            packed = manager._pack_dcp_rank_once(
                                None, peer, plan.target_src_token_indices, {}
                            )
                            manager.send_kvcache_dcp(peer, plan, packed)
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
                            manager.agent.check_xfer_state.assert_not_called()
                            manager.agent.initialize_xfer.assert_not_called()
                            manager.agent.transfer.assert_not_called()
                            continue
                        manager.agent.transfer.assert_called_once_with("read")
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
                        manager.agent.check_xfer_state.assert_called_once_with("read")
                        self.assertEqual(manager._source_reads.uncertain, [])

    def test_native_sender_with_scala_manager_sends_asynchronously(self):
        posted = threading.Event()
        returned = threading.Event()
        queued = []
        manager = self._manager()
        _attach_agent(
            manager,
            SimpleNamespace(
                transfer=lambda _: "PROC", check_xfer_state=lambda _: "DONE"
            ),
        )
        manager.transfer_infos = {1: {0: SimpleNamespace(dst_port=0)}}

        def put(chunk):
            queued.append(chunk)
            posted.set()

        manager.transfer_queues = [SimpleNamespace(put=put)]
        sender = self._sender(manager)
        sender.init(num_kv_indices=0, aux_index=0)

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
        finally:
            if queued:
                manager.transport._transfer_sync("read")
                manager._finish_transfer(queued[0])
            thread.join(2)
        self.assertTrue(returned.is_set())
        self.assertEqual(manager._pending_transfers, {})

    def test_native_sender_remains_asynchronous(self):
        status = {1: KVPoll.Transferring}
        manager = SimpleNamespace(
            sender_trace_module=None,
            deferred_bootstrap=None,
            request_status=status,
            check_status=status.__getitem__,
            staging_holds_success=lambda _: False,
            reports_transfer_latency=False,
            is_dummy_cp_rank=False,
            kv_shard_size=1,
            enable_all_cp_ranks_for_transfer=False,
            update_status=Mock(),
            add_transfer_request=Mock(return_value=None),
            prepare_send_state_indices=lambda state_indices: state_indices,
        )
        sender = self._sender(manager)
        sender.init(num_kv_indices=2, aux_index=0)
        sender.send(np.array([2, 5], dtype=np.int32))
        # The sender no longer numbers chunks: one send is one queued request.
        manager.add_transfer_request.assert_called_once()
        self.assertEqual(
            manager.add_transfer_request.call_args.args[2:], (slice(0, 2), True)
        )
        # Queueing the final chunk must not complete the transfer before the worker.
        self.assertEqual(sender.poll(), KVPoll.Transferring)
        self.assertIsNone(sender.conclude_state)
        status[1] = KVPoll.Success
        self.assertEqual(sender.poll(), KVPoll.Success)
        del status[1]
        self.assertEqual(sender.poll(), KVPoll.Success)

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
            kv_canary="none",
            enable_megakernel=False,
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

            mooncake = copy(args)
            mooncake.disaggregation_transfer_backend = "mooncake"
            with self.assertRaisesRegex(ValueError, "NIXL"):
                _validate_final_runtime(mooncake)

            resident = copy(args)
            resident.scala_resident_layers = [0]
            with self.assertRaisesRegex(ValueError, "fully streamed"):
                _validate_final_runtime(resident)

            fp4 = copy(args)
            fp4.kv_cache_dtype = "fp4_mx_block16"
            with self.assertRaisesRegex(ValueError, "FP4"):
                _validate_final_runtime(fp4)
        with patch(
            "sglang.srt.environ.envs.SGLANG_DISAGG_STAGING_BUFFER.get",
            return_value=True,
        ):
            with self.assertRaisesRegex(ValueError, "staging"):
                _validate_final_runtime(args)


if __name__ == "__main__":
    unittest.main()
