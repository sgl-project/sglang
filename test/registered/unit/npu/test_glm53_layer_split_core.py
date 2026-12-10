"""GLM-5.3-Flash NPU DSA cache layer split: the core regression points."""

import contextlib
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.arg_groups import cp_tp_group_sharing_hook as hook_mod
from sglang.srt.disaggregation import decode as decode_mod
from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.common import conn as common_conn
from sglang.srt.disaggregation.common.conn import CommonKVManager
from sglang.srt.disaggregation.mooncake import conn as mooncake_conn
from sglang.srt.disaggregation.mooncake.conn import MooncakeKVManager
from sglang.srt.hardware_backend.npu import dsa_cache_layer_split as split_mod
from sglang.srt.hardware_backend.npu import memory_pool_npu as npu_pools
from sglang.srt.hardware_backend.npu.attention import ascend_dsa_backend as backend_mod
from sglang.srt.layers.attention.dsa import utils as dsa_utils
from sglang.srt.mem_cache import kv_cache_configurator as configurator_mod
from sglang.srt.mem_cache.memory_pool import HybridLinearKVPool
from sglang.srt.mem_cache.pool_host import mla as host_mla_mod
from sglang.srt.models import glm5_next
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=10, suite="extra-a-test-npu")

TOKEN_TABLE = torch.tensor([[0, 5, 1, 0], [0, 1, 9, 0]], dtype=torch.int64)


def _recording_pool():
    pool = SimpleNamespace(bounds=[])
    pool.set_forward_row_bound = pool.bounds.append
    return pool


def _dsa_backend(pool):
    backend = object.__new__(backend_mod.AscendDSAAttnBackend)
    backend.forward_metadata = backend_mod.AscendDSAForwardMetadata()
    backend.req_to_token_pool = SimpleNamespace(req_to_token=TOKEN_TABLE)
    backend.token_to_kv_pool = pool
    backend.page_size, backend.max_kv_len, backend.dsa_index_kpool = 1, 16, 1
    backend._cache_lens_device = lambda fb: torch.tensor([4, 4], dtype=torch.int32)
    backend._query_lens_device = lambda fb: torch.tensor([2, 2], dtype=torch.int32)
    backend._batch_max_kv_len = lambda fb: 4
    return backend


def _initialize_metadata(pool, capture=False):
    backend = _dsa_backend(pool)
    batch = SimpleNamespace(batch_size=2, req_pool_indices=torch.arange(2))
    with patch.object(backend_mod, "is_interleave_extend", lambda fb: False):
        backend._initialize_dsa_metadata(batch, capture=capture)
    return backend


class TestDsaBackendForwardRowBound(CustomTestCase):
    """The owner broadcast is bounded to the rows of the current chunk."""

    def test_eager_metadata_bounds_the_broadcast_to_the_chunk(self):
        leaf = _recording_pool()
        _initialize_metadata(leaf)
        # A hybrid root forwards the same bound to its full-attention leaf.
        _initialize_metadata(SimpleNamespace(full_kv_pool=leaf))
        self.assertEqual(leaf.bounds, [int(TOKEN_TABLE.amax()) + 1] * 2)

    def test_graph_capture_does_not_touch_the_bound(self):
        pool = _recording_pool()
        _initialize_metadata(pool, capture=True)
        self.assertEqual(pool.bounds, [])

    def test_replay_keeps_the_bound_in_step_with_the_batch(self):
        pool = _recording_pool()
        backend = _initialize_metadata(pool, capture=True)
        with patch.object(backend_mod, "is_interleave_extend", lambda fb: False):
            backend._replay_dsa_metadata(
                SimpleNamespace(batch_size=2, req_pool_indices=torch.arange(2))
            )
        self.assertEqual(pool.bounds, [10])


class TestHybridFullAttentionPoolClass(CustomTestCase):
    """The split pool is only selected when prefill CP is actually on."""

    class _Sentinel:
        pass

    @classmethod
    def _resolve(cls, *, npu=True, split=True, cp=2, rank=0, kpool=1, draft=False):
        cfg = object.__new__(configurator_mod.KVCacheConfigurator)
        cfg.use_mla_backend, cfg.is_draft_worker = True, draft
        cfg.model_config = SimpleNamespace(hf_config=SimpleNamespace())
        parallel = SimpleNamespace(
            enable_dsa_cache_layer_split=split, attn_cp_size=cp, attn_cp_rank=rank
        )
        with patch.multiple(
            configurator_mod,
            _is_npu=npu,
            is_deepseek_dsa=lambda hf_config: True,
            get_parallel=lambda: parallel,
            get_dsa_index_kpool=lambda hf_config: kpool,
        ):
            return cfg._hybrid_full_attention_pool_class(
                mha_pool_class=cls._Sentinel,
                mla_pool_class=cls._Sentinel,
                dsa_pool_class=cls._Sentinel,
            )

    def test_layer_split_with_prefill_cp_selects_the_split_pool(self):
        for rank, cp in ((0, 2), (3, 4)):
            with self.subTest(rank=rank, cp=cp):
                pool_class = self._resolve(rank=rank, cp=cp)
                self.assertIsInstance(pool_class, partial)
                self.assertIs(pool_class.func, split_mod.LayerSplitNPUDSATokenToKVPool)
                self.assertEqual(
                    pool_class.keywords,
                    {"layer_shard_rank": rank, "layer_shard_size": cp},
                )

    def test_other_topologies_never_get_the_split_pool(self):
        for kwargs, expected in (
            (dict(cp=1, kpool=1), npu_pools.NPUDSATokenToKVPool),
            (dict(cp=1, kpool=4), npu_pools.NPUMLATokenToKVPool),
            (dict(draft=True, kpool=4), npu_pools.NPUMLATokenToKVPool),
            (dict(npu=False), self._Sentinel),
        ):
            with self.subTest(**kwargs):
                self.assertIs(self._resolve(**kwargs), expected)


class TestCpTpGroupSharingLayerSplitAdmission(CustomTestCase):
    """Layer split rides on CP-TP group sharing: only NPU + GLM is admitted."""

    GLM_ARCH = "Glm5NextForConditionalGeneration"
    QWEN_ARCH = "Qwen4ExpForConditionalGeneration"
    LINEAR_CONFIG = SimpleNamespace(linear_num_key_heads=4, linear_num_value_heads=8)

    def _resolve(self, arch, *, npu=True):
        cfg = SimpleNamespace(
            enable_prefill_cp=True, tp_size=2,
            cp_strategy="interleave" if arch == self.GLM_ARCH else "zigzag",
            speculative_algorithm=None, enable_dsa_cache_layer_split=True,
            dcp_size=1, enable_mixed_chunk=False, moe_dp_size=1,
            disaggregation_mode="null", enable_waterfill=False, pp_size=1,
        )
        view = SimpleNamespace(attn_cp_size=2, ep_size=1, moe_a2a_backend="none")
        model = SimpleNamespace(hf_config=SimpleNamespace(architectures=[arch]))
        with patch.multiple(
            hook_mod,
            resolving_view=lambda sa: cfg,
            resolved_view=lambda sa: view,
            get_platform=lambda: SimpleNamespace(is_npu=npu),
            mambaish_config=lambda m: self.LINEAR_CONFIG,
            declare_resolution=lambda *args, **kwargs: None,
        ):
            return hook_mod.resolve_cp_tp_group_sharing(SimpleNamespace(), model)

    def test_only_npu_glm_is_admitted(self):
        self.assertIsNone(self._resolve(self.GLM_ARCH))
        for arch, npu in ((self.GLM_ARCH, False), (self.QWEN_ARCH, True)):
            with self.subTest(arch=arch, npu=npu):
                with self.assertRaises(ValueError) as ctx:
                    self._resolve(arch, npu=npu)
                self.assertIn(
                    "--enable-dsa-cache-layer-split is not supported with "
                    "CP-TP group sharing.",
                    str(ctx.exception),
                )


class TestHostPoolZeroNumelIndexBuffers(CustomTestCase):
    """A rank owning no indexer layer keeps zero-element index buffers."""

    BASE_DIMS, NO_INDEXER_DIMS = (2, 4), (0, 4)

    @staticmethod
    def _native(**index):
        return SimpleNamespace(
            k=torch.zeros(2, 4, dtype=torch.bfloat16),
            v=torch.zeros(2, 4, dtype=torch.bfloat16),
            k_width=576, v_width=512, index_width=128,
            **index,
        )

    @classmethod
    def _init(cls, native, indexer_dims):
        host = object.__new__(host_mla_mod.MLATokenToKVPoolHost)
        host._native_buffers = native
        host._transfer_device = SimpleNamespace(type="cpu")
        host.dsa_kv_cache_store_fp8 = False
        host.kv_lora_rank, host.dtype = 512, torch.bfloat16
        host.page_num, host.page_size, host.layer_num = 4, 64, 2
        host.device, host.pin_memory, host.allocator = torch.device("cpu"), False, None
        host._draft_indexer_page_bytes = ()
        allocs = []

        def fake_alloc(shape, *, dtype, device, pin_memory, allocator):
            allocs.append(tuple(shape))
            return torch.empty(tuple(shape), dtype=dtype, device=device)

        with patch.multiple(
            host_mla_mod,
            ALLOC_MEMORY_FUNCS={"cpu": fake_alloc},
            reserve_mla_split_host_memory=lambda **kwargs: None,
        ):
            host._init_kv_split_buffer(cls.BASE_DIMS, indexer_dims)
        return host, allocs

    def test_empty_index_buffers_stay_off_the_allocator(self):
        native = self._native(index_k=torch.empty(0), index_scales=torch.empty(0))
        host, allocs = self._init(native, self.NO_INDEXER_DIMS)
        self.assertEqual(host.index_k_buffer.shape, torch.Size((0, 4, 128)))
        self.assertEqual(host.index_k_scale_buffer.shape, torch.Size((0, 4, 1)))
        self.assertEqual(host.index_k_buffer.numel(), 0)
        self.assertEqual(host.index_k_scale_buffer.numel(), 0)
        # Only k and v reach the allocator.
        self.assertEqual(len(allocs), 2)


class TestHybridPoolShardPlanDelegation(CustomTestCase):
    """PD transfer reads the shard plan through the hybrid root."""

    @staticmethod
    def _hybrid(leaf):
        pool = object.__new__(HybridLinearKVPool)
        pool.full_kv_pool = leaf
        pool.start_layer = 8
        return pool

    def test_transfer_span_is_delegated_to_the_leaf(self):
        seen = []
        leaf = SimpleNamespace(get_kv_transfer_layer_span=lambda n: seen.append(n) or n // 2)
        self.assertEqual(self._hybrid(leaf).get_kv_transfer_layer_span(11), 5)
        self.assertEqual(seen, [11])
        # Without a leaf method the span is the entry count itself.
        self.assertEqual(self._hybrid(SimpleNamespace()).get_kv_transfer_layer_span(11), 11)


class _HybridPool:
    def __init__(self, full, events):
        self.full_kv_pool = full
        self._wait_for_layer = lambda i: events.append(f"wait:{i}")
        self._transfer_full_attention_id = lambda i: events.append(f"translate:{i}") or 3


def _full_pool(shard=True):
    full = SimpleNamespace(layer_shard_enabled=shard, calls=[])
    full.prefetch_kv_buffer = lambda i, **kw: full.calls.append(("kv", i, kw))
    full.prefetch_index_k_buffer = lambda i, **kw: full.calls.append(("index", i, kw))
    return full


def _forward_batch(prefix_lens=(2, 3)):
    return SimpleNamespace(extend_prefix_lens_cpu=list(prefix_lens), req_pool_indices=torch.arange(len(prefix_lens)))


def _run(pool, *, next_id=11, prefix_lens=(2, 3), prefill_cp=True, req_to_token=TOKEN_TABLE):
    with patch.multiple(
        dsa_utils,
        is_npu=Mock(return_value=True),
        dsa_use_prefill_cp=Mock(return_value=prefill_cp),
        get_memory=Mock(return_value=SimpleNamespace(disable_radix_cache=True)),
        get_token_to_kv_pool=Mock(return_value=pool),
        get_req_to_token_pool=Mock(return_value=SimpleNamespace(req_to_token=req_to_token)),
    ):
        dsa_utils.maybe_prefetch_next_full_attention_kv(_forward_batch(prefix_lens), next_id)


class TestPrefetchKick(CustomTestCase):
    def test_all_gates_open_kicks_both_buffers_once(self):
        events, full = [], _full_pool()
        _run(_HybridPool(full, events))
        self.assertEqual(events, ["wait:11", "translate:11"])
        self.assertEqual(full.calls, [("kv", 3, {"used_bound": 10}), ("index", 3, {"used_bound": 10})])

    def test_each_closed_gate_blocks_the_kick(self):
        for kwargs, shard in (
            (dict(next_id=None), True),
            (dict(prefill_cp=False), True),
            (dict(prefix_lens=(0, 0)), True),
            (dict(), False),
        ):
            with self.subTest(**kwargs):
                full = _full_pool(shard)
                _run(_HybridPool(full, []), **kwargs)
                self.assertEqual(full.calls, [])


class TestSplitRowBound(CustomTestCase):
    def test_bound_covers_the_max_prefix_row(self):
        # (prefix_lens, req_to_token, bound): max on the first / last / single request, or none.
        for prefix_lens, table, expected in (
            ((2, 3), [[0, 5, 1, 0], [0, 1, 2, 0]], 6),
            ((2, 3), [[0, 1, 2, 0], [0, 1, 9, 0]], 10),
            ((3,), [[0, 4, 7, 0]], 8),
            ((0, 0), TOKEN_TABLE, None),
        ):
            with self.subTest(prefix_lens=prefix_lens, expected=expected):
                pool = SimpleNamespace(req_to_token=torch.tensor(table))
                with patch.object(dsa_utils, "get_req_to_token_pool", return_value=pool):
                    bound = dsa_utils._dsa_split_row_bound(_forward_batch(prefix_lens))
                self.assertEqual(bound, expected)


class TestGlm5NextPrefetch(CustomTestCase):
    """Linear-attention layers kick the prefetch before their own attention."""

    @staticmethod
    def _backbone(full_layers, start, end):
        layers = {i: SimpleNamespace(next_full_attention_layer_id=None) for i in range(start, end)}
        pp = SimpleNamespace(pp_group=SimpleNamespace(is_first_rank=False, is_last_rank=False))
        with patch.multiple(
            glm5_next,
            get_parallel=Mock(return_value=pp),
            _is_cuda=False,
            cp_moe_fp8_transport_supported=Mock(return_value=False),
            make_pp_layers=Mock(return_value=(layers, start, end)),
            is_moe_input_scattered_across_dp_ranks=Mock(return_value=False),
        ):
            return glm5_next.Glm5NextModel(SimpleNamespace(
                num_hidden_layers=20, full_attention_layer_ids=full_layers,
                pad_token_id=0, vocab_size=128, first_k_dense_replace=0, n_routed_experts=8,
            ))

    def test_backbone_schedules_only_local_kda_layers(self):
        # (full_attention_layer_ids, start_layer, end_layer, next id per local layer)
        for full_layers, start, end, expected in (
            ([3, 7, 11, 15, 19], 8, 20, [11, 11, 11, None, 15, 15, 15, None, 19, 19, 19, None]),
            ([0, 1, 2], 0, 3, [None, None, None]),
        ):
            with self.subTest(full_layers=full_layers, start=start):
                model = self._backbone(full_layers, start, end)
                self.assertEqual(
                    [model.layers[i].next_full_attention_layer_id for i in range(start, end)],
                    expected,
                )

    def test_linear_attention_layer_prefetches_before_attention(self):
        events = []
        output = torch.ones(2, 8)
        batch = SimpleNamespace()
        layer = SimpleNamespace(
            self_attn=lambda **kw: events.append("attention") or output,
            is_linear_attn=True, next_full_attention_layer_id=11,
        )
        with patch.object(
            glm5_next, "maybe_prefetch_next_full_attention_kv",
            side_effect=lambda *args: events.append("prefetch"),
        ) as prefetch:
            result = glm5_next.Glm5NextDecoderLayer._run_attn(layer, forward_batch=batch)
        prefetch.assert_called_once_with(batch, 11)
        self.assertEqual(events, ["prefetch", "attention"])
        self.assertIs(result[0], output)

    def test_full_attention_layer_never_prefetches(self):
        layer = SimpleNamespace(
            self_attn=Mock(return_value=torch.ones(2, 8)),
            is_linear_attn=False, next_full_attention_layer_id=11,
        )
        with patch.object(glm5_next, "maybe_prefetch_next_full_attention_kv") as prefetch:
            glm5_next.Glm5NextDecoderLayer._run_attn(layer, forward_batch=SimpleNamespace())
        prefetch.assert_not_called()
        layer.self_attn.assert_called_once()


@contextlib.contextmanager
def _parallel_config(sharing, layer_split):
    parallel = SimpleNamespace(
        enable_cp_tp_group_sharing=sharing, enable_dsa_cache_layer_split=layer_split,
        enable_kv_cache_sharding=False, load_balance_method="follow_bootstrap_room",
    )
    with patch.object(common_conn, "get_parallel", return_value=parallel), patch.object(
        mooncake_conn, "get_parallel", return_value=parallel
    ):
        yield


class TestRegisteredAttnTpCpUnderLayerSplit(CustomTestCase):
    def test_layer_split_reports_the_real_cp_dims(self):
        manager = object.__new__(CommonKVManager)
        manager.attn_tp_size, manager.attn_tp_rank = 2, 1
        manager.attn_cp_size, manager.attn_cp_rank = 4, 3
        for sharing, layer_split, expected in (
            (True, True, ((4, 3), (4, 3))),
            (True, False, ((4, 3), (1, 0))),
            (False, False, ((2, 1), (4, 3))),
        ):
            with self.subTest(sharing=sharing, layer_split=layer_split):
                with _parallel_config(sharing, layer_split):
                    self.assertEqual(manager._registered_attn_tp_cp(), expected)


def _kpool_tail_case(engine_rank, dst_width):
    sender = object.__new__(MooncakeKVManager)
    sender.state_tp_size = sender.attn_tp_size = 4
    sender.kv_args = SimpleNamespace(
        engine_rank=engine_rank, state_types=[StateType.DSA_TAIL],
        state_item_lens=[8], state_dim_per_tensor=[], state_layer_ids=[[]],
    )
    sender._local_keys = SimpleNamespace(state=[("kpool-tail-src",)])
    sender._peers = {"decode:0": SimpleNamespace(keys=SimpleNamespace(state=[("kpool-tail-dst",)]))}
    sender._send_slot_state = Mock(return_value=0)
    request = SimpleNamespace(mooncake_session_id="decode:0", dst_state_indices=[[5]])
    peer = SimpleNamespace(
        dst_attn_tp_size=dst_width, dst_tp_rank=0, requires_dcp_relayout=False,
        dst_state_item_lens=[[8]], dst_state_dim_per_tensor=[[]], dst_state_layer_ids=[[]],
    )
    return sender, request, peer


class TestMooncakeKpoolTailWriterElection(CustomTestCase):
    """One prefill rank per decode rank writes the replicated kpool tail."""

    def test_one_writer_per_decode_rank_under_layer_split(self):
        for layer_split, dst_width, writers in (
            (True, 2, (0, 2)),
            (False, 2, (0, 1, 2, 3)),
        ):
            with self.subTest(layer_split=layer_split, dst_width=dst_width):
                for engine_rank in range(4):
                    sender, request, peer = _kpool_tail_case(engine_rank, dst_width)
                    with _parallel_config(True, layer_split):
                        sender.maybe_send_extra(request, [[2]], None, peer)
                    if engine_rank in writers:
                        sender._send_slot_state.assert_called_once()
                    else:
                        sender._send_slot_state.assert_not_called()


class TestStatePeerOnlyUnderLayerSplit(CustomTestCase):
    """Every CP rank sends its own state, and only to the covering decode rank."""

    @staticmethod
    def _manager(engine_rank):
        manager = object.__new__(CommonKVManager)
        manager.state_tp_size = 4
        manager.attn_cp_size, manager.attn_cp_rank = 2, 1
        manager.kv_args = SimpleNamespace(engine_rank=engine_rank)
        return manager

    def test_layer_split_lifts_the_cp_replicated_state_skip(self):
        for sharing, layer_split, expected in (
            (False, False, True), (True, False, False), (False, True, False),
        ):
            with self.subTest(sharing=sharing, layer_split=layer_split):
                with _parallel_config(sharing, layer_split):
                    skip = self._manager(1)._should_skip_cp_replicated_state_transfer()
                self.assertEqual(skip, expected)

    def test_linear_state_pairs_with_the_covering_decode_rank(self):
        for engine_rank in range(4):
            with self.subTest(engine_rank=engine_rank):
                manager = self._manager(engine_rank)
                peers = [dst for dst in range(2) if manager._is_request_peer(dst, 2)]
                self.assertEqual(peers, [engine_rank // 2])
                self.assertTrue(manager._is_request_peer(engine_rank, 4))


class TestDecodeStagingGateUnderLayerSplit(CustomTestCase):
    """Decode staging is MLA-incompatible unless layer split is on."""

    @staticmethod
    def _staging_setup(is_mla, layer_split):
        queue = Mock()
        pool = SimpleNamespace(page_size=64, layer_router=Mock())
        pool.layer_router.view.return_value = SimpleNamespace(head_num=0)
        queue.token_to_kv_pool = pool
        queue.draft_token_to_kv_pool = None
        queue.scheduler.enable_hisparse = False
        queue.metadata_buffers.get_buf_infos.return_value = ([], [], [])
        queue.transfer_backend, queue.tp_rank = "mooncake", 0
        queue.is_mla_backend, queue.enable_staging = is_mla, True
        with patch.multiple(
            decode_mod,
            **dict.fromkeys(
                ("get_pd_kv_layout", "kv_storage_of", "build_kv_layer_ids",
                 "setup_page_row_kv_args", "setup_state_kv_args", "get_spec", "get_device"),
                Mock(),
            ),
            get_kv_transfer_buf_infos=Mock(return_value=([], [], [])),
            get_kv_class=lambda backend, kind: (lambda *args: SimpleNamespace()),
            get_parallel=lambda: SimpleNamespace(
                attn_tp_size=1, dp_rank=0, enable_dsa_cache_layer_split=layer_split
            ),
            get_disagg=lambda: SimpleNamespace(
                disaggregation_decode_host_receive_threshold=1,
                disaggregation_ib_device="",
            ),
        ):
            decode_mod.DecodePreallocQueue._init_kv_manager(queue)
        return pool.layer_router.view.called

    def test_staging_is_gated_on_mla_and_layer_split(self):
        for is_mla, layer_split, allowed in ((True, True, True), (True, False, False), (False, False, True)):
            with self.subTest(is_mla=is_mla, layer_split=layer_split):
                self.assertEqual(self._staging_setup(is_mla, layer_split), allowed)
