"""Hybrid DSA MTP state transfer, including CP8 prefill / TP8 EP8 decode.

Re-based onto the key-addressed Mooncake/NIXL wire: transfers run through the
production ``maybe_send_extra`` entry with registered buffer keys, so registration,
layer pairing, CP routing and byte placement are exercised for real while
only the RDMA engine is replaced by a CPU copy.
"""

import ctypes
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.common.conn import CommonKVManager, PrefillServerInfo
from sglang.srt.disaggregation.mooncake.buffers import BufferKeys as MooncakeBufferKeys
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager, PeerBuffers
from sglang.srt.disaggregation.nixl.buffers import BufferKeys as NixlBufferKeys
from sglang.srt.disaggregation.nixl.conn import NixlKVManager
from sglang.srt.disaggregation.utils import build_kv_layer_ids, setup_state_kv_args
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import DSATokenToKVPool, HybridLinearKVPool
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.mooncake_utils import attach_mooncake_transport, engine_writes
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

_ROOM = 42

_NO_SHARDING = SimpleNamespace(
    enable_dsa_cache_layer_split=False,
    enable_cp_tp_group_sharing=False,
    enable_kv_cache_sharding=False,
    enable_unified_memory=False,
)


class _CPUStatePool:
    """CPU-backed KDA state descriptors; allocation is the test boundary."""

    def __init__(self, heads, state_shard_on_attn_cp=False):
        self.heads = heads
        self.state_shard_on_attn_cp = state_shard_on_attn_cp
        self.conv = torch.zeros((4, 3, heads, 2), dtype=torch.int32)
        self.ssm = torch.zeros((4, heads, 2, 2), dtype=torch.int32)

    def get_contiguous_buf_infos(self):
        tensors = (self.conv, self.ssm)
        return (
            [t.data_ptr() for t in tensors],
            [t.nbytes for t in tensors],
            [t[0].nbytes for t in tensors],
        )

    def get_state_dim_per_tensor(self):
        return [self.heads, self.heads]

    def get_state_slice_outer_counts(self):
        return [3, 1]

    def get_state_conv_shard_groups(self):
        return [None, None]

    def get_state_layer_ids(self):
        return [0, 0]


def _dsa_pool(layers, *, compress=False):
    with (
        envs.SGLANG_OPT_USE_FP4_INDEXER_CACHE.override(False),
        envs.SGLANG_SAIL_BF16_INDEXER.override(False),
    ):
        return DSATokenToKVPool(
            size=1024,
            page_size=128 if compress else 64,
            kv_lora_rank=8,
            qk_rope_head_dim=8,
            kv_cache_dim=16,
            dtype=torch.bfloat16,
            layer_num=layers,
            index_head_dim=128,
            device="cpu",
            enable_memory_saver=False,
            index_kpool=2 if compress else 1,
            index_kpool_compress=compress,
            max_running_requests=4,
        )


def _hybrid_pool(ids=(3, 7), *, heads=8, compress=False, state_shard_on_attn_cp=False):
    return HybridLinearKVPool(
        size=1024,
        dtype=torch.bfloat16,
        page_size=64,
        head_num=heads,
        head_dim=16,
        full_attention_layer_ids=list(ids),
        device="cpu",
        mamba_pool=_CPUStatePool(heads, state_shard_on_attn_cp),
        use_mla=True,
        use_dsa=True,
        full_kv_pool=_dsa_pool(len(ids), compress=compress),
    )


def _static_storage(pool, draft=None, state_pool=None):
    allocator = SimpleNamespace(
        storage=None,
        state=None if state_pool is None else SimpleNamespace(pool=state_pool),
        get_kvcache=lambda: pool,
    )
    return StaticKVStorage(
        None, allocator, draft_token_to_kv_pool=draft, num_hidden_layers=45
    )


def _register(target, draft):
    args = KVArgs()
    setup_state_kv_args(args, _static_storage(target, draft), draft, total_kv_layers=45)
    args.engine_rank = 0
    return args


def _state_tensor_lists(pool, draft_pool):
    """Entry-ordered tensors per registered component (MAMBA then DSA)."""
    mamba = [pool.mamba_pool.conv, pool.mamba_pool.ssm]
    dsa = list(pool.full_kv_pool.index_k_with_scale_buffer)
    if draft_pool is not None:
        dsa += list(draft_pool.index_k_with_scale_buffer)
    return [mamba, dsa]


def _manager(args, *, peer_state=None, peer_session="session"):
    manager = object.__new__(MooncakeKVManager)
    manager.kv_args = args
    manager._mamba_state_cp_sharded = args.mamba_state_shard_on_attn_cp
    manager.attn_tp_size = 1
    manager.state_tp_size = 1
    manager.attn_cp_size = 8
    manager.attn_cp_rank = 0
    manager.pp_size = 1
    manager.is_mla_backend = False
    manager.is_hybrid_mla_backend = True
    manager.enable_custom_mem_pool = False
    manager.max_transfer_batch_indices = 0
    manager.request_status = {}
    manager.state_strides_validated = set()
    manager.blocks = []

    def copy_blocks(session, written):
        manager.blocks.extend(written)
        for src, dst, length in written:
            ctypes.memmove(dst, src, length)
        return 0

    attach_mooncake_transport(
        manager,
        engine_writes(copy_blocks),
        state=[list(e) for e in args.state_data_ptrs],
        peer_state=(
            [list(e) for e in peer_state.state_data_ptrs]
            if peer_state is not None
            else [list(e) for e in args.state_data_ptrs]
        ),
        sessions=(peer_session,),
    )
    manager.request_status[_ROOM] = Mock()
    return manager


def _import_peer(manager, session, peer_args):
    """Register one decode side under ``session`` (dsa wire)."""
    state = [list(e) for e in peer_args.state_data_ptrs]
    keys = MooncakeBufferKeys.for_buffers([], [], state)
    bases = dict(keys.pair([], [], state))
    remote = manager.transport.import_registration(session_id=session, bases=bases)
    manager._peers[session] = PeerBuffers(remote=remote, keys=keys)


def _req(session, dst_state_indices):
    return SimpleNamespace(
        room=_ROOM, mooncake_session_id=session, dst_state_indices=dst_state_indices
    )


def _decode_info(args, *, dst_attn_tp_size=1, dst_tp_rank=0):
    return SimpleNamespace(
        dst_attn_tp_size=dst_attn_tp_size,
        dst_tp_rank=dst_tp_rank,
        requires_dcp_relayout=False,
        dst_state_data_ptrs=args.state_data_ptrs,
        dst_state_item_lens=args.state_item_lens,
        dst_state_dim_per_tensor=args.state_dim_per_tensor,
        dst_state_layer_ids=args.state_layer_ids,
    )


def _send(manager, session, prefill_state_indices, dst_state_indices, info):
    with (
        patch(
            "sglang.srt.disaggregation.common.conn.get_parallel",
            return_value=_NO_SHARDING,
        ),
        patch(
            "sglang.srt.disaggregation.mooncake.conn.get_parallel",
            return_value=_NO_SHARDING,
        ),
    ):
        return MooncakeKVManager.maybe_send_extra(
            manager,
            _req(session, dst_state_indices),
            prefill_state_indices,
            None,
            target_rank_registration_info=info,
        )


class TestGLM5PDMTP(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(
            get_context().override_server_args(tp_size=8, attn_cp_size=8, ep_size=1)
        )

    def test_draft_index_k_is_registered_with_its_own_layer_id(self):
        for wrapped in (False, True):
            with self.subTest(wrapped=wrapped):
                target, draft = _hybrid_pool(), _dsa_pool(1)
                raw_draft = draft
                if wrapped:
                    draft = _hybrid_pool((0,))
                    raw_draft = draft.full_kv_pool
                args = _register(target, draft)
                index = args.state_types.index(StateType.DSA)
                self.assertEqual(
                    args.state_data_ptrs[index],
                    target.full_kv_pool.get_state_buf_infos()[0]
                    + raw_draft.get_state_buf_infos()[0],
                )
                self.assertEqual(args.state_layer_ids[index], [3, 7, 45])
                self.assertEqual(
                    build_kv_layer_ids(
                        token_to_kv_pool=target,
                        draft_token_to_kv_pool=draft,
                        num_draft_entries=1,
                        num_hidden_layers=45,
                        storage=_static_storage(target, draft),
                    ),
                    [3, 7, 45],
                )

    def test_without_draft_keeps_existing_state_registration(self):
        target = _hybrid_pool()
        args = _register(target, None)
        self.assertEqual(args.state_types, [StateType.MAMBA, StateType.DSA])
        self.assertEqual(args.state_layer_ids, [[0, 0], [3, 7]])
        self.assertEqual(
            args.state_data_ptrs[1], target.full_kv_pool.get_state_buf_infos()[0]
        )

    def test_plain_dsa_draft_registration_keeps_existing_layout(self):
        target, draft = _dsa_pool(2), _dsa_pool(1)
        args = _register(target, draft)
        self.assertEqual(args.state_types, [StateType.DSA])
        self.assertEqual(args.state_layer_ids, [[]])
        self.assertEqual(
            args.state_data_ptrs[0],
            target.get_state_buf_infos()[0] + draft.get_state_buf_infos()[0],
        )

    def test_compressed_tail_includes_draft_buffers(self):
        target, draft = _hybrid_pool(compress=True), _dsa_pool(1, compress=True)
        args = _register(target, draft)
        self.assertEqual(
            args.state_types, [StateType.MAMBA, StateType.DSA, StateType.DSA_TAIL]
        )
        for field, position in (
            ("state_data_ptrs", 0),
            ("state_data_lens", 1),
            ("state_item_lens", 2),
        ):
            self.assertEqual(
                getattr(args, field)[2],
                target.full_kv_pool.get_compress_tail_buf_infos()[position]
                + draft.get_compress_tail_buf_infos()[position],
            )

    def test_pp_stage_pairs_draft_index_k_with_the_decode_draft(self):
        source, draft = _hybrid_pool((7,)), _dsa_pool(1)
        destination, destination_draft = _hybrid_pool((3, 7, 11)), _dsa_pool(1)
        source.full_kv_pool.index_k_with_scale_buffer[0].fill_(17)
        draft.index_k_with_scale_buffer[0].fill_(91)
        src, dst = _register(source, draft), _register(destination, destination_draft)
        manager = _manager(src, peer_state=dst)
        manager.pp_size = 2
        manager.kv_args.prefill_start_layer = 1
        # None skips a state component. Production always supplies a single
        # slot for MAMBA; [] is not a skip sentinel and trips the base
        # _send_mamba_state single-index assertion.
        self.assertEqual(
            _send(
                manager,
                "session",
                [None, [1]],
                [None, [2]],
                _decode_info(dst),
            ),
            0,
        )
        self.assertTrue(
            torch.all(destination.full_kv_pool.index_k_with_scale_buffer[0] == 0)
        )
        self.assertTrue(
            torch.all(destination.full_kv_pool.index_k_with_scale_buffer[1][2] == 17)
        )
        self.assertTrue(
            torch.all(destination_draft.index_k_with_scale_buffer[0][2] == 91)
        )

    def test_nixl_pairs_target_and_draft_index_k_by_layer_id(self):
        source, draft = _hybrid_pool((7,)), _dsa_pool(1)
        destination, destination_draft = _hybrid_pool((3, 7, 11)), _dsa_pool(1)
        source.full_kv_pool.index_k_with_scale_buffer[0].fill_(17)
        draft.index_k_with_scale_buffer[0].fill_(91)
        src, dst = _register(source, draft), _register(destination, destination_draft)
        src.gpu_id = 0
        src.kv_data_ptrs = []
        src.prefill_start_layer = 1

        manager = object.__new__(NixlKVManager)
        manager.kv_args = src
        manager.attn_tp_size = 1
        manager.state_tp_size = 1
        manager.pp_size = 2
        manager.is_mla_backend = False
        manager._state_layout_rejections = {}
        manager._prepared_state_plans = {}
        local_ids = [list(range(len(e))) for e in src.state_data_ptrs]
        peer_ids = [list(range(len(e))) for e in dst.state_data_ptrs]
        manager._local_keys = NixlBufferKeys.for_buffers([], [], local_ids)
        peer_keys = NixlBufferKeys.for_buffers([], [], peer_ids)
        manager._peers = {"peer": SimpleNamespace(keys=peer_keys)}
        src_by_key = {
            key: tensor
            for keys, tensors in zip(
                manager._local_keys.state, _state_tensor_lists(source, draft)
            )
            for key, tensor in zip(keys, tensors)
        }
        dst_by_key = {
            key: tensor
            for keys, tensors in zip(
                peer_keys.state, _state_tensor_lists(destination, destination_draft)
            )
            for key, tensor in zip(keys, tensors)
        }

        def transfer(peer, requests):
            self.assertEqual(peer, "peer")
            for request in requests:
                src_tensor = src_by_key[request.src]
                dst_tensor = dst_by_key[request.dst]
                for s, d, n in request.ranges.tolist():
                    ctypes.memmove(
                        dst_tensor.data_ptr() + int(d),
                        src_tensor.data_ptr() + int(s),
                        int(n),
                    )
            return [SimpleNamespace(xfer=object(), result=None, error=None)]

        manager._transfer_copies = transfer
        # Same state collection as the Mooncake PP test: skip MAMBA with None.
        handles = list(
            manager.maybe_send_extra(
                "peer",
                [None, [1]],
                dst.state_data_ptrs,
                [None, [2]],
                decode_tp_size=1,
                dst_state_item_lens=dst.state_item_lens,
                dst_state_layer_ids=dst.state_layer_ids,
            )
        )
        self.assertEqual(len(handles), 1)
        self.assertTrue(
            torch.all(destination.full_kv_pool.index_k_with_scale_buffer[0] == 0)
        )
        self.assertTrue(
            torch.all(destination.full_kv_pool.index_k_with_scale_buffer[1][2] == 17)
        )
        self.assertTrue(
            torch.all(destination.full_kv_pool.index_k_with_scale_buffer[2] == 0)
        )
        self.assertTrue(
            torch.all(destination_draft.index_k_with_scale_buffer[0][2] == 91)
        )

    def test_replicated_cp_state_to_tp8_transfers_index_k_and_kda_slices(self):
        parallel = get_parallel()
        self.assertEqual(
            (
                parallel.attn_tp_size,
                parallel.attn_cp_size,
                parallel.moe_tp_size,
                parallel.moe_ep_size,
            ),
            (1, 8, 8, 1),
        )
        source, draft = _hybrid_pool(), _dsa_pool(1)
        src = _register(source, draft)
        for i, pool in enumerate((source.full_kv_pool, draft)):
            for layer, buf in enumerate(pool.index_k_with_scale_buffer):
                buf.fill_(50 + 10 * i + layer)
        for buf in (source.mamba_pool.conv, source.mamba_pool.ssm):
            buf.copy_(torch.arange(buf.numel()).reshape(buf.shape))
        destinations = []
        decode_infos = []
        for rank in range(8):
            with get_context().override_server_args(
                tp_size=8, attn_cp_size=1, ep_size=8
            ):
                self.assertEqual(
                    (get_parallel().attn_tp_size, get_parallel().moe_ep_size), (8, 8)
                )
                destination, destination_draft = _hybrid_pool(heads=1), _dsa_pool(1)
                dst = _register(destination, destination_draft)
                decode_manager = _manager(dst)
                decode_manager.attn_tp_size = get_parallel().attn_tp_size
                decode_manager.state_tp_size = get_parallel().attn_tp_size
                decode_manager.attn_cp_size = 1
                decode_manager.pp_rank = 0
                decode_manager.enable_all_cp_ranks_for_transfer = True
                decode_manager.kv_args.engine_rank = rank
                info = PrefillServerInfo(1, 8, 1, 1, 64, "bfloat16", False)
                CommonKVManager._resolve_rank_mapping(decode_manager, info)
                self.assertEqual(info.target_cp_ranks, list(range(8)))
                self.assertEqual(info.required_prefill_response_num, 8)
                self.assertEqual(info.required_dst_info_num, 8)
            destinations.append((destination, destination_draft, dst))
            decode_infos.append(_decode_info(dst, dst_attn_tp_size=8, dst_tp_rank=rank))
        manager = _manager(src, peer_state=destinations[0][2], peer_session="d0")
        for rank in range(1, 8):
            _import_peer(manager, f"d{rank}", destinations[rank][2])
        for cp_rank in range(8):
            with self.subTest(cp_rank=cp_rank):
                manager.attn_cp_rank = cp_rank
                for rank in range(8):
                    skip_kv, skip_state = manager._get_dsa_cache_transfer_skip_flags(
                        decode_infos[rank]
                    )
                    self.assertFalse(skip_kv)
                    self.assertEqual(skip_state, cp_rank != 0)
                    if skip_state:
                        continue
                    self.assertEqual(
                        _send(
                            manager,
                            f"d{rank}",
                            [[1], [1]],
                            [[2], [3]],
                            decode_infos[rank],
                        ),
                        0,
                    )
        for rank, (destination, destination_draft, _dst) in enumerate(destinations):
            for src_pool, dst_pool in (
                (source.full_kv_pool, destination.full_kv_pool),
                (draft, destination_draft),
            ):
                for src_buf, dst_buf in zip(
                    src_pool.index_k_with_scale_buffer,
                    dst_pool.index_k_with_scale_buffer,
                ):
                    self.assertTrue(torch.equal(src_buf[1], dst_buf[3]))
            self.assertTrue(
                torch.equal(
                    destination.mamba_pool.conv[2],
                    source.mamba_pool.conv[1, :, rank : rank + 1],
                )
            )
            self.assertTrue(
                torch.equal(
                    destination.mamba_pool.ssm[2],
                    source.mamba_pool.ssm[1, rank : rank + 1],
                )
            )

    def test_glm5_cp8_kda_shards_reach_matching_decode_ranks(self):
        destinations = [_hybrid_pool(heads=1) for _ in range(8)]
        registrations = [_register(pool, None) for pool in destinations]
        for cp_rank in range(8):
            source = _hybrid_pool(heads=1, state_shard_on_attn_cp=True)
            source.mamba_pool.conv[1].fill_(100 + cp_rank)
            source.mamba_pool.ssm[1].fill_(200 + cp_rank)
            manager = _manager(
                _register(source, None),
                peer_state=registrations[0],
                peer_session="d0",
            )
            for rank in range(1, 8):
                _import_peer(manager, f"d{rank}", registrations[rank])
            manager.attn_cp_rank = cp_rank
            self.assertFalse(
                manager._get_dsa_cache_transfer_skip_flags(
                    _decode_info(registrations[0], dst_attn_tp_size=8)
                )[1]
            )
            for rank, args in enumerate(registrations):
                self.assertEqual(
                    _send(
                        manager,
                        f"d{rank}",
                        [[1], None],
                        [[2], None],
                        _decode_info(args, dst_attn_tp_size=8, dst_tp_rank=rank),
                    ),
                    0,
                )
        for rank, pool in enumerate(destinations):
            self.assertTrue(torch.all(pool.mamba_pool.conv[2] == 100 + rank))
            self.assertTrue(torch.all(pool.mamba_pool.ssm[2] == 200 + rank))

    def test_glm5_shared_cp_sends_replicated_state_once_per_destination(self):
        # Shared CP registers as TP. Decode rank r does not generally pull
        # from CP rank zero, even though every CP rank holds the same index.
        source = _hybrid_pool(compress=True, state_shard_on_attn_cp=True)
        draft = _dsa_pool(1, compress=True)
        args = _register(source, draft)
        manager = _manager(args)
        manager.attn_tp_rank = 0
        manager.kv_shard_state_peer_only = False
        manager._send_kvcache_generic = Mock(return_value=0)
        manager._send_slot_state = Mock(return_value=0)
        receiver = _manager(_register(_hybrid_pool(), None))
        receiver.attn_cp_size = 1
        receiver.pp_rank = 0
        with get_parallel().override(enable_cp_tp_group_sharing=True):
            for src_size, dst_size in ((8, 8), (8, 4), (4, 8), (8, 1)):
                manager.attn_cp_size = manager.state_tp_size = src_size
                receiver.attn_tp_size = dst_size
                for rank in range(dst_size):
                    with self.subTest(src=src_size, dst=dst_size, rank=rank):
                        receiver.kv_args.engine_rank = rank
                        info = PrefillServerInfo(
                            src_size, 1, 1, 1, 64, "bfloat16", False
                        )
                        receiver._resolve_rank_mapping(info)
                        peer = _decode_info(
                            args, dst_attn_tp_size=dst_size, dst_tp_rank=rank
                        )
                        writers = []
                        for cp_rank in info.target_tp_ranks:
                            manager.attn_cp_rank = manager.kv_args.engine_rank = cp_rank
                            manager.aux_writer_tp = manager._resolve_aux_writer_tp()
                            manager._send_kvcache_generic.reset_mock()
                            manager._send_slot_state.reset_mock()
                            self.assertEqual(
                                manager.maybe_send_extra(
                                    _req("session", [None, [2], [2]]),
                                    [None, [1], [1]],
                                    None,
                                    peer,
                                ),
                                0,
                            )
                            if manager._send_kvcache_generic.called:
                                manager._send_kvcache_generic.assert_called_once()
                                manager._send_slot_state.assert_called_once()
                                writers.append(cp_rank)
                            else:
                                manager._send_slot_state.assert_not_called()
                        self.assertEqual(writers, info.target_tp_ranks[:1])

    def test_cache_params_declare_state_group_and_physical_head_count(self):
        from sglang.srt.configs.glm5_next import Glm5NextTextConfig
        from sglang.srt.mem_cache.memory_pool import MambaPool

        config = Glm5NextTextConfig(
            num_hidden_layers=2,
            linear_attn_config={
                "num_heads": 8,
                "head_dim": 2,
                "short_conv_kernel_size": 3,
                "kda_layers": [0],
            },
        )
        for cp, local_heads in [(True, 1), (False, 8)]:
            with (
                self.subTest(cp=cp),
                get_parallel().override(enable_cp_tp_group_sharing=cp),
            ):
                params = config.mamba2_cache_params
                self.assertIs(params.state_shard_on_attn_cp, cp)
                self.assertEqual(params.shape.temporal[0], local_heads)
                pool = MambaPool(
                    size=4,
                    spec_state_size=0,
                    cache_params=params,
                    mamba_layer_ids=[0],
                    device="cpu",
                )
                self.assertIs(pool.state_shard_on_attn_cp, cp)

    def test_registration_uses_declared_group_and_preserves_tp_default(self):
        for shard_on_cp in [False, True]:
            with self.subTest(shard_on_cp=shard_on_cp):
                pool = _hybrid_pool(state_shard_on_attn_cp=shard_on_cp)
                args = _register(pool, None)
                self.assertIs(args.mamba_state_shard_on_attn_cp, shard_on_cp)
                self.assertIs(_manager(args)._mamba_state_cp_sharded, shard_on_cp)

    def test_request_pool_layout_metadata_is_optional(self):
        for shard_on_cp in [None, True]:
            with self.subTest(shard_on_cp=shard_on_cp):
                req_pool = SimpleNamespace(get_state_buf_infos=lambda: ([1], [4], [4]))
                if shard_on_cp is not None:
                    req_pool.state_shard_on_attn_cp = shard_on_cp
                req_pool.get_contiguous_buf_infos = req_pool.get_state_buf_infos
                req_pool.get_state_dim_per_tensor = lambda: []
                req_pool.get_state_conv_shard_groups = lambda: []
                req_pool.get_state_slice_outer_counts = lambda: []
                args = KVArgs()
                setup_state_kv_args(
                    args,
                    _static_storage(_dsa_pool(1), state_pool=req_pool),
                    None,
                    total_kv_layers=45,
                )
                self.assertIs(args.mamba_state_shard_on_attn_cp, shard_on_cp is True)

    def test_gdn_keeps_attention_tp_layout_when_cp_is_configured(self):
        from sglang.srt.configs.qwen3_next import Qwen3NextConfig

        config = Qwen3NextConfig(
            num_hidden_layers=2,
            linear_num_value_heads=8,
            linear_num_key_heads=8,
            linear_value_head_dim=2,
            linear_key_head_dim=2,
            linear_conv_kernel_dim=3,
            full_attention_interval=4,
        )
        params = config.mamba2_cache_params
        self.assertEqual(get_parallel().attn_cp_size, 8)
        self.assertEqual(get_parallel().attn_tp_size, 1)
        self.assertFalse(params.state_shard_on_attn_cp)
        self.assertEqual(params.shape.temporal[0], 8)


if __name__ == "__main__":
    unittest.main()
