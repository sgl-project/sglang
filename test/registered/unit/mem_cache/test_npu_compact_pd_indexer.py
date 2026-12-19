"""CPU allocation and geometry checks for opt-in NPU PD indexer elision."""

import threading
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.disaggregation.ascend.conn import AscendKVManager
from sglang.srt.disaggregation.base.conn import KVArgs, StateType
from sglang.srt.disaggregation.mooncake.wire import legacy
from sglang.srt.disaggregation.utils import (
    build_kv_layer_ids,
    build_transfer_entry_pairs,
    setup_state_kv_args,
)
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.disaggregation import register_npu_indexer_state
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMLATokenToKVPool
from sglang.srt.mem_cache import kv_cache_configurator as config
from sglang.srt.mem_cache.pool_host import mla
from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage
from sglang.srt.model_executor import pool_configurator
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class _RegistrationManager(AscendKVManager):
    """Run the Ascend REGISTER path without starting a transfer engine or workers."""

    def __init__(self, pool):
        self.pool = pool
        allocator = SimpleNamespace(storage=None, state=None, get_kvcache=lambda: pool)
        self.kv_args = args = KVArgs()
        args.engine_rank = 0
        args.aux_data_ptrs = []
        args.kv_data_ptrs, args.kv_data_lens, args.kv_item_lens = (
            pool.get_contiguous_buf_infos()
        )
        args.kv_layer_ids = pool.get_kv_layer_ids()
        setup_state_kv_args(args, StaticKVStorage(None, allocator), total_kv_layers=8)
        self.local_ip, self.rank_port = "127.0.0.1", 1234
        self.pp_size = get_parallel().pp_size
        self.attn_tp_size = self.dcp_size = 1
        self.dcp_rank = 0
        self.is_mla_backend = True
        self.is_hybrid_mla_backend = self.enable_staging = False
        self.exchange_aux_item_lens = self.decode_enable_radix_cache = False
        self.transport = Mock(session_id="decode")
        self.session_lock = threading.Lock()
        self.failed_sessions = set()
        self.session_failures = {}
        self.failed_session_probes = {}
        self.state_layout_rejections = {}
        self.state_strides_validated = set()
        self.decode_kv_args_table = {}
        self._peers = {}

    def register_decode(self, receiver):
        frames = receiver.build_receiver_registration_message()
        self._on_register(legacy.parse_register(frames))


class TestNPUCompactPDIndexer(CustomTestCase):
    def setUp(self):
        super().setUp()
        override = get_context().override_server_args(
            page_size=128,
            enable_hierarchical_cache=True,
            disaggregation_mode="prefill",
        )
        override.install()
        self.addCleanup(override.restore)
        self.enterContext(get_parallel().override(attn_dcp_rank=0))
        self.enterContext(patch.object(config, "_is_npu", True))
        self.enterContext(patch.object(pool_configurator, "_is_npu", True))
        self.enterContext(
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=False,
            )
        )

    def configurator(self, dtype=torch.bfloat16):
        return SimpleNamespace(
            modelslim_cache_layout=None,
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(
                    architectures=["GlmMoeDsaForCausalLM"],
                    index_topk=2048,
                    index_head_dim=128,
                    indexer_types=[
                        "full",
                        "shared",
                        "shared",
                        "full",
                        "shared",
                        "shared",
                        "full",
                        "shared",
                    ],
                ),
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                index_head_dim=128,
            ),
            layer_info=SimpleNamespace(
                start_layer=0, end_layer=8, num_effective_layers=8
            ),
            server_args=SimpleNamespace(
                enable_hisparse=False, indexer_kv_cache_dtype=None
            ),
            use_combined_kv_buffer=False,
            mambaish_config=None,
            is_draft_worker=False,
            kv_cache_dtype=dtype,
            device="cpu",
        )

    def build_pool(self, compact=True, dtype=torch.bfloat16, *, start_layer=0):
        kvc = self.configurator(dtype)
        kvc.layer_info.start_layer = start_layer
        kvc.layer_info.num_effective_layers = kvc.layer_info.end_layer - start_layer
        with envs.SGLANG_NPU_COMPACT_DSA_INDEXER.override(compact):
            return config.KVCacheConfigurator._build_ascend_mla_kv_pool(
                kvc,
                max_total_num_tokens=256,
                max_running_requests=8,
                is_dsa_model=True,
            )

    def enabled(
        self,
        *,
        flag=True,
        role="prefill",
        dtype=torch.bfloat16,
        backend="mooncake",
        hicache=True,
        arch35=False,
        draft=False,
        pp=1,
        cp=1,
        dcp=1,
        hisparse=False,
        external=False,
    ):
        with (
            patch.object(config, "_is_npu", True),
            patch.object(envs.SGLANG_NPU_COMPACT_DSA_INDEXER, "get", return_value=flag),
            patch.object(
                config,
                "get_parallel",
                return_value=SimpleNamespace(
                    pp_size=pp, attn_cp_size=cp, attn_dcp_size=dcp
                ),
            ),
            patch.object(
                config,
                "get_disagg",
                return_value=SimpleNamespace(
                    disaggregation_mode=role, disaggregation_transfer_backend=backend
                ),
            ),
            patch.object(
                config,
                "get_memory",
                return_value=SimpleNamespace(
                    enable_hierarchical_cache=hicache,
                    enable_hisparse=hisparse,
                    enable_unified_cache_external_linker=external,
                ),
            ),
            patch(
                "sglang.srt.hardware_backend.npu.utils.is_npu_arch35",
                return_value=arch35,
            ),
        ):
            return config._should_elide_dsa_index_k(
                is_draft_worker=draft, kv_cache_dtype=dtype
            )

    def test_arch35_fp8_keeps_upstream_pd_layout_with_either_flag(self):
        for flag in (False, True):
            with self.subTest(flag=flag):
                args = dict(
                    flag=flag, arch35=True, dtype=torch.float8_e4m3fn, hicache=False
                )
                self.assertTrue(self.enabled(**args, role="decode"))
                self.assertTrue(self.enabled(**args, role="prefill", pp=2))
                self.assertFalse(self.enabled(**args, role="decode", pp=2))
                self.assertFalse(
                    self.enabled(**args, role="prefill", pp=2, backend="ascend")
                )
                self.assertFalse(self.enabled(**args, dcp=2))
                self.assertFalse(self.enabled(**{**args, "hicache": True}))

    def test_opt_in_enables_both_pd_roles(self):
        for role in ("prefill", "decode"):
            with self.subTest(role=role):
                self.assertFalse(self.enabled(flag=False, role=role))
                self.assertTrue(self.enabled(role=role))

    def test_unsupported_layouts_keep_dense_indices(self):
        for args in (
            {"pp": 2},
            {"cp": 2},
            {"dcp": 2},
            {"arch35": True},
            {"draft": True},
            {"hisparse": True},
            {"external": True},
        ):
            with self.subTest(args=args):
                self.assertFalse(self.enabled(**args))

    def test_monolithic_elision_remains_available(self):
        self.assertTrue(self.enabled(flag=False, role="null", hicache=False))

    def test_physical_pd_entries_and_host_mapping_match_producers(self):
        override = get_context().override_server_args(page_size=128)
        override.install()
        self.addCleanup(override.restore)
        with get_parallel().override(attn_dcp_rank=0):
            pool = NPUMLATokenToKVPool(
                size=128,
                page_size=128,
                dtype=torch.bfloat16,
                kv_lora_rank=512,
                qk_rope_head_dim=64,
                layer_num=8,
                device="cpu",
                enable_memory_saver=False,
                index_head_dim=128,
                indexer_layer_ids=(0, 3, 6),
            )
        pointers, lengths, row_bytes = pool.get_contiguous_buf_infos()
        layers = pool.get_kv_layer_ids()
        state_ptrs, state_lengths, state_row_bytes = pool.get_state_buf_infos()
        self.assertEqual(len(pointers), 16)
        self.assertEqual(len(state_ptrs), 3)
        self.assertEqual(len(state_lengths), len(state_ptrs))
        self.assertEqual(pool.get_state_layer_ids(), [0, 3, 6])
        self.assertEqual(len(lengths), len(layers))
        self.assertEqual(layers, list(range(8)) * 2)
        self.assertEqual(pool.index_k_buffer.shape[0], 3)
        self.assertEqual(pool._mla_buffer_info().buffers.index_layer_indices, (0, 3, 6))
        self.assertEqual(
            sum(row_bytes) + sum(state_row_bytes),
            128 * (8 * (512 + 64) * 2 + 3 * 128 * 2),
        )
        for layer, slot in ((0, 0), (3, 1), (6, 2)):
            self.assertEqual(
                pool.get_index_k_buffer(layer).data_ptr(),
                pool.index_k_buffer[slot].data_ptr(),
            )

    def test_allocation_and_budget_share_the_opt_in(self):
        for dtype in (torch.bfloat16, torch.int8):
            for compact, indexer_layers in ((False, 8), (True, 3)):
                with self.subTest(dtype=dtype, compact=compact):
                    pool = self.build_pool(compact, dtype)
                    with envs.SGLANG_NPU_COMPACT_DSA_INDEXER.override(compact):
                        indexer_bytes = pool_configurator.DefaultPoolConfigurator._compute_dsa_indexer_cell_size(
                            None, kvc=self.configurator(dtype), num_layers=8
                        )
                    self.assertEqual(pool.num_indexer_layers, indexer_layers)
                    scales = pool.index_k_scale_buffer
                    scale_bytes = scales.element_size() if scales is not None else 0
                    self.assertEqual(
                        indexer_bytes,
                        (128 * pool.index_k_buffer.element_size() + scale_bytes)
                        * indexer_layers,
                    )
                    self.assertEqual(
                        pool.index_k_buffer.nbytes
                        + (scales.nbytes if scales is not None else 0),
                        (pool.size + pool.page_size) * indexer_bytes,
                    )

    def test_static_storage_publishes_compact_target_and_dense_draft_ids(self):
        target = self.build_pool()
        draft = self.build_pool(False)
        allocator = SimpleNamespace(
            storage=None, state=None, get_kvcache=lambda: target
        )
        storage = StaticKVStorage(
            None, allocator, draft_token_to_kv_pool=draft, num_hidden_layers=8
        )
        self.assertEqual(
            list(storage.regions(storage.owner).layer_ids), target.get_kv_layer_ids()
        )
        ids = build_kv_layer_ids(
            token_to_kv_pool=target,
            draft_token_to_kv_pool=draft,
            num_draft_entries=len(draft.get_kv_layer_ids()),
            num_hidden_layers=8,
            storage=storage,
        )
        self.assertEqual(ids, list(range(8)) * 2 + list(range(8, 16)) * 2)
        self.assertEqual(
            build_transfer_entry_pairs(ids, ids, len(ids), len(ids)),
            list(enumerate(range(len(ids)))),
        )
        # NPU index-K is replicated DSA state, independent of token KV.
        add = Mock()
        register_npu_indexer_state(add, target, draft, total_kv_layers=8)
        add.assert_called_once()
        state, ptrs, lengths, strides = add.call_args.args
        self.assertEqual(state, StateType.DSA)
        expected = [0, 3, 6] + list(range(8, 16))
        self.assertEqual(add.call_args.kwargs["layer_ids"], expected)
        for field, target_part, draft_part in zip(
            (ptrs, lengths, strides),
            target.get_state_buf_infos(),
            draft.get_state_buf_infos(),
        ):
            self.assertEqual(field, target_part + draft_part)
        dense = draft.get_state_layer_ids()
        compact = target.get_state_layer_ids()
        with self.assertRaisesRegex(RuntimeError, "missing a transfer entry"):
            build_transfer_entry_pairs(dense, compact, len(dense), len(compact))

    def _pd_manager(self, role, cp, dtype):
        with (
            get_context().override_server_args(
                page_size=128, disaggregation_mode=role, enable_hierarchical_cache=False
            ),
            get_parallel().override(tp_size=cp, moe_tp_size=cp, attn_cp_size=cp),
        ):
            pool = self.build_pool(compact=True, dtype=dtype)
            self.assertEqual(
                list(pool.indexer_layer_ids), [0, 3, 6] if cp == 1 else list(range(8))
            )
            return _RegistrationManager(pool)

    def test_pd_registration_checks_indexer_layout_in_both_directions(self):
        for dtype in (torch.bfloat16, torch.int8):
            for prefill_cp in (1, 2):
                sender = self._pd_manager("prefill", prefill_cp, dtype)
                for decode_cp in (1, 2):
                    with self.subTest(
                        dtype=dtype, prefill_cp=prefill_cp, decode_cp=decode_cp
                    ):
                        receiver = self._pd_manager("decode", decode_cp, dtype)
                        sender.register_decode(receiver)
                        if prefill_cp == decode_cp:
                            self.assertFalse(sender.state_layout_rejections)
                            self.assertIn("decode", sender.state_strides_validated)
                        else:
                            self.assertIn("decode", sender.state_layout_rejections)
                            self.assertIn(
                                "DSA indexer layout mismatch",
                                sender.state_layout_rejections["decode"],
                            )
                            self.assertNotIn("decode", sender.state_strides_validated)

    def test_pd_registration_checks_repeated_scale_layer_ids(self):
        sender = self._pd_manager("prefill", 1, torch.int8)
        receiver = self._pd_manager("decode", 1, torch.int8)
        # Same entry count and set of layers, one scale assigned to the wrong layer.
        receiver.kv_args.state_layer_ids[0][-1] = 3
        sender.register_decode(receiver)
        self.assertIn("decode", sender.state_layout_rejections)

    def test_pd_registration_checks_only_the_prefill_stage_layers(self):
        with get_parallel().override(pp_size=2, pp_rank=1):
            sender = _RegistrationManager(self.build_pool(start_layer=4))
        self.assertEqual(sender.kv_args.state_layer_ids[0], [4, 5, 6, 7])
        sender.register_decode(self._pd_manager("decode", 2, torch.bfloat16))
        self.assertIn("decode", sender.state_strides_validated)
        sender.register_decode(self._pd_manager("decode", 1, torch.bfloat16))
        self.assertIn("decode", sender.state_layout_rejections)
        self.assertNotIn("decode", sender.state_strides_validated)

    def test_packed_registration_has_no_empty_value_entries(self):
        pool = self.build_pool(dtype=torch.int8)
        self.assertEqual(pool.get_kv_layer_ids(), list(range(8)))
        self.assertEqual(pool.get_state_layer_ids(), [0, 3, 6] * 2)
        for infos, count in (
            (pool.get_contiguous_buf_infos(), 8),
            (pool.get_state_buf_infos(), 6),
        ):
            for field in infos:
                self.assertEqual(len(field), count)
                self.assertTrue(all(field))

    def test_l2_backup_and_restore_preserve_compact_rows(self):
        def exchange(backup, **kwargs):
            for name in ("k", "v", "index_k", "index_k_scale"):
                device, host = kwargs["device_" + name], kwargs["host_" + name]
                if device is None or host is None or not device.numel():
                    continue
                self.assertEqual(device.shape[0], host.shape[1])
                for dev, src in zip(
                    kwargs["device_indices"][::128], kwargs["host_indices"][::128]
                ):
                    dev, src = int(dev) // 128, int(src) // 128
                    device_page, host_page = device[:, dev], host[src]
                    # The kernel copies the same page bytes across layouts. The
                    # host scale view has an extra singleton head dimension.
                    self.assertEqual(device_page.numel(), host_page.numel())
                    if backup:
                        host_page.copy_(device_page.reshape_as(host_page))
                    else:
                        device_page.copy_(host_page.reshape_as(device_page))

        for dtype in (torch.bfloat16, torch.int8):
            with self.subTest(dtype=dtype):
                pool = self.build_pool(dtype=dtype)
                tensors = [pool.k_buffer, pool.v_buffer, pool.index_k_buffer]
                if pool.index_k_scale_buffer is not None:
                    tensors.append(pool.index_k_scale_buffer)
                for tensor in tensors:
                    tensor.copy_(
                        (torch.arange(tensor.numel()).reshape(tensor.shape) % 63).to(
                            tensor.dtype
                        )
                    )
                expected = [tensor.clone() for tensor in tensors]
                with (
                    patch.object(mla, "make_kernel_ptr_table", return_value=None),
                    patch.object(
                        mla,
                        "transfer_kv_all_layer_kv_split_lf_pf",
                        side_effect=lambda **kwargs: exchange(True, **kwargs),
                        create=True,
                    ) as backup,
                    patch.object(
                        mla,
                        "transfer_kv_per_layer_kv_split_pf_lf",
                        side_effect=lambda **kwargs: exchange(False, **kwargs),
                        create=True,
                    ) as restore,
                    patch.dict(
                        mla.ALLOC_MEMORY_FUNCS,
                        {
                            "cpu": lambda dims, dtype, **kwargs: torch.empty(
                                dims, dtype=dtype
                            )
                        },
                    ),
                    patch(
                        "sglang.srt.mem_cache.pool_host.base.host_memory_preflight",
                        return_value=(1 << 20, 1 << 40),
                    ),
                ):
                    host = mla.MLATokenToKVPoolHost(
                        pool._mla_buffer_info(),
                        host_to_device_ratio=2,
                        host_size=0,
                        page_size=128,
                        layout="page_first_kv_split",
                        pin_memory=False,
                        device="cpu",
                        device_capacity_tokens=pool.size,
                        start_layer=0,
                        end_layer=8,
                        target_layer_num=8,
                    )
                    host._init_npu_transfer_bindings()
                    self.assertEqual(host.index_k_buffer.shape[1], 3)
                    device_ids = torch.arange(256)
                    host_ids = torch.cat((torch.arange(256, 384), torch.arange(128)))
                    host.backup_from_device_all_layer(
                        pool, host_ids, device_ids, "kernel_ascend"
                    )
                    for tensor in tensors:
                        tensor[:, :2].fill_(-1)
                    for layer in range(8):
                        host.load_to_device_per_layer(
                            pool, host_ids, device_ids, layer, "kernel_ascend"
                        )
                    self.assertEqual(backup.call_count, 1)
                    self.assertEqual(restore.call_count, 8)
                    for actual, original in zip(tensors, expected, strict=True):
                        torch.testing.assert_close(actual, original, rtol=0, atol=0)
                    for layer in range(8):
                        bound = host._npu_layer_bindings[layer]["device_index_k"]
                        if layer in pool.indexer_layer_ids:
                            slot = pool.indexer_layer_ids.index(layer)
                            self.assertEqual(
                                bound.data_ptr(), pool.index_k_buffer[slot].data_ptr()
                            )
                        else:
                            self.assertIsNone(bound)


if __name__ == "__main__":
    unittest.main()
