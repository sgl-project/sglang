"""Unit tests for composing L1 INT8 MambaCheckpointPool with HiCache L2/L3."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.managers.scheduler_components.prefill_admission import PrefillAdder
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    InsertParams,
    InsertResult,
)
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_auto_size import _estimate_hicache_bytes
from sglang.srt.mem_cache.hicache_storage import PoolName, PoolTransfer
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import (
    _evict_mamba_for_device_alloc,
    _mamba_entry,
    _split_hicache_size,
)
from sglang.srt.mem_cache.kv.plan import TREE_STATE, TreeSlot
from sglang.srt.mem_cache.mamba_checkpoint_pool import MambaCheckpointPool
from sglang.srt.mem_cache.pool_host import mamba as mamba_host_mod
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.mem_cache.unified_cache.components.base import (
    PrepareLoadBackResult,
)
from sglang.srt.mem_cache.unified_cache.components.mamba import MambaComponent
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _make_active_and_ckpt_pools(
    *,
    num_layers: int = 4,
    active_slots: int = 4,
    ckpt_slots: int = 8,
    H: int = 8,
    d_v: int = 32,
    d_k: int = 32,
    conv_shape: tuple[int, int] = (3, 64),
    temporal_dtype: torch.dtype = torch.float32,
    conv_dtype: torch.dtype = torch.bfloat16,
    device: str = "cpu",
):
    temporal = torch.randn(
        (num_layers, active_slots + 1, H, d_v, d_k),
        dtype=temporal_dtype,
        device=device,
    )
    conv = [
        torch.randn(
            (num_layers, active_slots + 1) + conv_shape,
            dtype=conv_dtype,
            device=device,
        )
    ]
    active_pool = SimpleNamespace(
        mamba_cache=SimpleNamespace(temporal=temporal, conv=conv),
        size=active_slots,
    )
    buffer_info = MambaStateBufferInfo(conv=conv, temporal=temporal)
    ckpt_pool = MambaCheckpointPool(
        num_layers=num_layers,
        num_slots=ckpt_slots,
        num_heads=H,
        head_v_dim=d_v,
        head_k_dim=d_k,
        conv_shapes=[conv_shape],
        conv_dtype=conv_dtype,
        temporal_dtype=temporal_dtype,
        device=device,
    )
    return active_pool, buffer_info, ckpt_pool


def _cpu_copy_all_layers(
    src_layers, dst, src_indices, dst_indices, num_layers, **_kwargs
):
    for i in range(int(src_indices.numel())):
        s = int(src_indices[i].item())
        d = int(dst_indices[i].item())
        for layer_id in range(num_layers):
            dst[d, layer_id, 0].copy_(src_layers[layer_id][s])


def _cpu_copy_per_layer(
    src, dst, src_indices, dst_indices, layer_id, num_layers, **_kwargs
):
    for i in range(int(src_indices.numel())):
        s = int(src_indices[i].item())
        d = int(dst_indices[i].item())
        dst[d].copy_(src[s, layer_id, 0])


class TestInt8MambaCheckpointHiCacheHostPool(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        super().setUp()

    def test_bit_exact_l1_l2_l3_roundtrip_and_55896_byte_parity_cpu(self):
        """L1 MambaCheckpointPool <-> L2 MambaPoolHost round-trip is bit-exact
        (zero requantization) and byte-identical to #55896's packed L2/L3 layout."""
        for temporal_dtype in (torch.float32, torch.bfloat16):
            with self.subTest(temporal_dtype=temporal_dtype):
                torch.manual_seed(42)
                active_pool, buf_info, ckpt_pool = _make_active_and_ckpt_pools(
                    temporal_dtype=temporal_dtype, device="cpu"
                )
                active_slots = torch.tensor([1, 2, 3], dtype=torch.int64)
                src_ckpt_slots = torch.tensor([2, 5, 7], dtype=torch.int64)
                dst_ckpt_slots = torch.tensor([1, 4, 6], dtype=torch.int64)
                host_slots = torch.tensor([0, 3, 5], dtype=torch.int64)

                ckpt_pool.store_from_active(active_pool, active_slots, src_ckpt_slots)

                ckpt_host = MambaPoolHost(
                    buf_info,
                    host_to_device_ratio=2.0,
                    host_size=0,
                    device_capacity=ckpt_pool.num_slots,
                    pin_memory=False,
                    layout="page_first_direct",
                    temporal_quant="int8",
                    checkpoint_pool=ckpt_pool,
                )
                # Reference #55896 host pool backing up directly from active_pool.
                ref_host = MambaPoolHost(
                    buf_info,
                    host_to_device_ratio=2.0,
                    host_size=0,
                    device_capacity=ckpt_pool.num_slots,
                    pin_memory=False,
                    layout="page_first_direct",
                    temporal_quant="int8",
                )

                with (
                    mock.patch.object(
                        MambaPoolHost,
                        "_copy_tensor_all_layers_lf_pf",
                        staticmethod(_cpu_copy_all_layers),
                    ),
                    mock.patch.object(
                        MambaPoolHost,
                        "_copy_tensor_pf_lf",
                        staticmethod(_cpu_copy_per_layer),
                    ),
                ):
                    ckpt_host.backup_from_device_all_layer(
                        None, host_slots, src_ckpt_slots, io_backend="direct"
                    )
                    ref_host.backup_from_device_all_layer(
                        None, host_slots, active_slots, io_backend="direct"
                    )

                    # L2/L3 packed pages must match #55896 byte-for-byte.
                    for h in host_slots.tolist():
                        p_ckpt = ckpt_host.get_data_page(h, flat=True)
                        p_ref = ref_host.get_data_page(h, flat=True)
                        self.assertTrue(torch.equal(p_ckpt, p_ref))

                    # Round-trip through L3 flat page serialization.
                    l3_slot = 7
                    l3_bytes = ckpt_host.get_data_page(
                        int(host_slots[1].item()), flat=True
                    ).clone()
                    ckpt_host.set_from_flat_data_page(l3_slot, l3_bytes)
                    self.assertTrue(
                        torch.equal(
                            ckpt_host.get_data_page(l3_slot, flat=True), l3_bytes
                        )
                    )

                    # Restore into fresh checkpoint slots and assert bit-exactness.
                    ckpt_pool.temporal.qdata[:, dst_ckpt_slots].zero_()
                    ckpt_pool.temporal.scale[:, dst_ckpt_slots].zero_()
                    ckpt_pool.conv[0][:, dst_ckpt_slots].zero_()
                    for layer_id in range(ckpt_host.num_mamba_layers):
                        ckpt_host.load_to_device_per_layer(
                            None,
                            host_slots,
                            dst_ckpt_slots,
                            layer_id,
                            io_backend="direct",
                        )

                self.assertTrue(
                    torch.equal(
                        ckpt_pool.temporal.qdata[:, dst_ckpt_slots],
                        ckpt_pool.temporal.qdata[:, src_ckpt_slots],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        ckpt_pool.temporal.scale[:, dst_ckpt_slots],
                        ckpt_pool.temporal.scale[:, src_ckpt_slots],
                    )
                )
                self.assertTrue(
                    torch.equal(
                        ckpt_pool.conv[0][:, dst_ckpt_slots],
                        ckpt_pool.conv[0][:, src_ckpt_slots],
                    )
                )

    def test_uncompressed_host_fallback_roundtrip_cpu(self):
        """Checkpoint pool also interoperates cleanly when host is uncompressed."""
        torch.manual_seed(7)
        active_pool, buf_info, ckpt_pool = _make_active_and_ckpt_pools(
            temporal_dtype=torch.float32, device="cpu"
        )
        src_active = torch.tensor([1, 2], dtype=torch.int64)
        src_ckpt = torch.tensor([1, 3], dtype=torch.int64)
        dst_ckpt = torch.tensor([2, 4], dtype=torch.int64)
        host_slots = torch.tensor([0, 1], dtype=torch.int64)
        ckpt_pool.store_from_active(active_pool, src_active, src_ckpt)

        host = MambaPoolHost(
            buf_info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=ckpt_pool.num_slots,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant=None,
            checkpoint_pool=ckpt_pool,
        )
        self.assertFalse(host._use_int8_temporal)
        with (
            mock.patch.object(
                MambaPoolHost,
                "_copy_tensor_all_layers_lf_pf",
                staticmethod(_cpu_copy_all_layers),
            ),
            mock.patch.object(
                MambaPoolHost,
                "_copy_tensor_pf_lf",
                staticmethod(_cpu_copy_per_layer),
            ),
        ):
            host.backup_from_device_all_layer(
                None, host_slots, src_ckpt, io_backend="direct"
            )
            for layer_id in range(host.num_mamba_layers):
                host.load_to_device_per_layer(
                    None, host_slots, dst_ckpt, layer_id, io_backend="direct"
                )
        # Single-quantized values survive dequant->requant cleanly.
        orig = ckpt_pool.temporal.load(src_ckpt, torch.float32)
        restored = ckpt_pool.temporal.load(dst_ckpt, torch.float32)
        self.assertTrue(torch.allclose(orig, restored, atol=1e-4, rtol=1e-3))

    def test_rejects_mtp_draft_and_side_states(self):
        _, buf_info, ckpt_pool = _make_active_and_ckpt_pools(device="cpu")
        with self.assertRaisesRegex(ValueError, "MTP draft"):
            MambaPoolHost(
                buf_info,
                host_to_device_ratio=2.0,
                host_size=0,
                device_capacity=ckpt_pool.num_slots,
                pin_memory=False,
                layout="page_first_direct",
                temporal_quant="int8",
                mtp_draft_buffer_infos=(buf_info,),
                checkpoint_pool=ckpt_pool,
            )
        side_buf = torch.zeros((buf_info.temporal.shape[1], 8), dtype=torch.bfloat16)
        side_info = MambaStateBufferInfo(
            conv=buf_info.conv,
            temporal=buf_info.temporal,
            extra_checkpoint_buffers=(side_buf,),
        )
        with self.assertRaisesRegex(ValueError, "side states"):
            MambaPoolHost(
                side_info,
                host_to_device_ratio=2.0,
                host_size=0,
                device_capacity=ckpt_pool.num_slots,
                pin_memory=False,
                layout="page_first_direct",
                temporal_quant="int8",
                checkpoint_pool=ckpt_pool,
            )

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_cuda_triton_pack_unpack_bit_exact_and_vmm_strided(self):
        """CUDA fused Triton pack/unpack is bit-exact with eager and handles
        non-contiguous VMM-style layer/slot strides across direct and kernel IO."""
        for temporal_dtype in (torch.float32, torch.bfloat16):
            for io_backend in ("direct", "kernel"):
                with self.subTest(temporal_dtype=temporal_dtype, io_backend=io_backend):
                    torch.manual_seed(123)
                    active_pool, buf_info, ckpt_pool = _make_active_and_ckpt_pools(
                        num_layers=4,
                        active_slots=6,
                        ckpt_slots=12,
                        H=8,
                        d_v=64,
                        d_k=64,
                        temporal_dtype=temporal_dtype,
                        device="cuda",
                    )
                    # Simulate VMM post-capture live_view (dim-1 slice with larger dim-0 stride).
                    ckpt_pool.temporal.qdata = ckpt_pool.temporal.qdata[:, :9]
                    ckpt_pool.temporal.scale = ckpt_pool.temporal.scale[:, :9]
                    ckpt_pool.conv = [c[:, :9] for c in ckpt_pool.conv]
                    ckpt_pool.num_slots = 8

                    src_active = torch.tensor(
                        [1, 3, 5], dtype=torch.int64, device="cuda"
                    )
                    src_ckpt = torch.tensor([2, 6, 8], dtype=torch.int64, device="cuda")
                    dst_ckpt = torch.tensor([1, 4, 7], dtype=torch.int64, device="cuda")
                    host_slots = torch.tensor([0, 2, 5], dtype=torch.int64)

                    ckpt_pool.store_from_active(active_pool, src_active, src_ckpt)
                    layout = (
                        "page_first_direct" if io_backend == "direct" else "page_first"
                    )
                    host = MambaPoolHost(
                        buf_info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        device_capacity=ckpt_pool.num_slots,
                        layout=layout,
                        temporal_quant="int8",
                        checkpoint_pool=ckpt_pool,
                    )
                    self.addCleanup(host.destroy)
                    ref_host = MambaPoolHost(
                        buf_info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        device_capacity=ckpt_pool.num_slots,
                        layout=layout,
                        temporal_quant="int8",
                    )
                    self.addCleanup(ref_host.destroy)

                    # Run direct/kernel IO on a dedicated stream, matching
                    # HiCacheController (CUDA 13+ cudaMemcpyBatchAsync with
                    # cudaMemcpySrcAccessOrderStream requires a non-default stream).
                    io_stream = torch.cuda.Stream()
                    io_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(io_stream):
                        # Force 1-slot chunks to exercise multi-chunk backup & packed_ptrs.
                        with mock.patch.object(
                            mamba_host_mod, "_INT8_BACKUP_CHUNK_BYTES", 1
                        ):
                            host.backup_from_device_all_layer(
                                None, host_slots, src_ckpt, io_backend=io_backend
                            )
                        ref_host.backup_from_device_all_layer(
                            None, host_slots, src_active, io_backend=io_backend
                        )
                    io_stream.synchronize()

                    # Exact byte parity with #55896's triton_quant_pack_int8 output.
                    for h in host_slots.tolist():
                        self.assertTrue(
                            torch.equal(
                                host.get_data_page(h, flat=True),
                                ref_host.get_data_page(h, flat=True),
                            )
                        )

                    ckpt_pool.temporal.qdata[:, dst_ckpt].zero_()
                    ckpt_pool.temporal.scale[:, dst_ckpt].zero_()
                    ckpt_pool.conv[0][:, dst_ckpt].zero_()
                    io_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(io_stream):
                        for layer_id in range(host.num_mamba_layers):
                            host.load_to_device_per_layer(
                                None,
                                host_slots,
                                dst_ckpt,
                                layer_id,
                                io_backend=io_backend,
                            )
                    io_stream.synchronize()

                    self.assertTrue(
                        torch.equal(
                            ckpt_pool.temporal.qdata[:, dst_ckpt],
                            ckpt_pool.temporal.qdata[:, src_ckpt],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            ckpt_pool.temporal.scale[:, dst_ckpt],
                            ckpt_pool.temporal.scale[:, src_ckpt],
                        )
                    )
                    self.assertTrue(
                        torch.equal(
                            ckpt_pool.conv[0][:, dst_ckpt],
                            ckpt_pool.conv[0][:, src_ckpt],
                        )
                    )


class TestInt8MambaCheckpointAssemblerAndLifecycle(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        super().setUp()

    def test_assembler_wires_ckpt_allocator_evict_and_budget(self):
        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                enable_hierarchical_cache=True,
                enable_int8_mamba_checkpoint=True,
                hicache_ratio=2.0,
                hicache_mem_layout="page_first_direct",
            )
        )
        _, buf_info, ckpt_pool = _make_active_and_ckpt_pools(
            active_slots=4, ckpt_slots=10, device="cpu"
        )
        info = DevicePoolInfo(
            pool_name=PoolName.MAMBA,
            indices_from_pool=PoolName.MAMBA,
            layer_ids=(0, 1, 2, 3),
            buffer_info=buf_info,
        )
        fake_mamba_pool = SimpleNamespace(
            size=4,
            host_capacity_tokens=4,
            host_capacity_bytes=None,
            get_kv_size_bytes=lambda: 100_000_000,
            get_device_pool_infos=lambda: (info,),
        )
        fake_kv_pool = SimpleNamespace(
            host_capacity_bytes=100_000_000,
            get_kv_size_bytes=lambda: (50_000_000, 50_000_000),
            get_device_pool_infos=lambda: (),
        )
        active_slots = SimpleNamespace(
            alloc=mock.Mock(), free=mock.Mock(), available_size=lambda: 4
        )
        params = SimpleNamespace(
            mtp_draft_mamba_pools=(),
            token_to_kv_pool_allocator=SimpleNamespace(
                state=SimpleNamespace(pool=fake_mamba_pool, ckpt_pool=ckpt_pool),
                state_slots=active_slots,
                get_kvcache=lambda: fake_kv_pool,
            ),
            req_to_token_pool=SimpleNamespace(holds_state_slots=True),
            mtp_draft_device_pools=(),
        )

        # 1. _split_hicache_size uses ckpt_pool.mem_usage_bytes().
        kv_share, mamba_share = _split_hicache_size(
            100,
            (fake_kv_pool, fake_mamba_pool),
            mamba_dtype="auto",
            mamba_ckpt_pool=ckpt_pool,
        )
        ckpt_bytes = ckpt_pool.mem_usage_bytes()
        expected_mamba_share = 100 * ckpt_bytes / (100_000_000 + ckpt_bytes)
        self.assertAlmostEqual(mamba_share, expected_mamba_share, places=6)
        self.assertGreater(kv_share, 90.0)

        # 2. _mamba_entry binds ckpt_pool.alloc/free and passes checkpoint_pool.
        with mock.patch(
            "sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler.MambaPoolHost"
        ) as mock_host_cls:
            entry = _mamba_entry(
                params=params,
                mamba_pool=fake_mamba_pool,
                info=info,
                layer_mapping={0: 0, 1: 1, 2: 2, 3: 3},
                transfer_layer_id_max=4,
                host_size=0,
                host_evict_fn=None,
                device_evict_fn=None,
            )
            self.assertEqual(entry.device_alloc_fn, ckpt_pool.alloc)
            self.assertEqual(entry.device_free_fn, ckpt_pool.free)
            _, kwargs = mock_host_cls.call_args
            self.assertIs(kwargs["checkpoint_pool"], ckpt_pool)
            self.assertEqual(kwargs["temporal_quant"], "int8")
            self.assertEqual(kwargs["device_capacity"], ckpt_pool.num_slots)

        # 3. _evict_mamba_for_device_alloc checks ckpt_pool.available_size().
        ckpt_pool.alloc(9)  # leaves 1 free out of 10
        fake_cache = SimpleNamespace(
            token_to_kv_pool_allocator=params.token_to_kv_pool_allocator,
            evict=mock.Mock(),
            evict_for_alloc=mock.Mock(),
        )
        _evict_mamba_for_device_alloc(fake_cache, required_size=3)
        fake_cache.evict.assert_called_once_with(EvictParams(mamba_num=2))
        fake_cache.evict_for_alloc.assert_not_called()

        # 4. _estimate_hicache_bytes uses ckpt_pool.mem_usage_bytes().
        with (
            mock.patch(
                "sglang.srt.mem_cache.hicache_auto_size._SIZEABLE_POOLS",
                (type(fake_kv_pool),),
            ),
            mock.patch(
                "sglang.srt.mem_cache.hicache_auto_size._pool_bytes",
                return_value=100_000_000,
            ),
        ):
            est = _estimate_hicache_bytes(params, draft_plan=None, mamba_dtype="auto")
            self.assertEqual(est, 100_000_000 + ckpt_bytes)

    def test_mamba_component_load_back_and_exhaustion_contracts(self):
        """Verify deferred CoW handoff in prepare/finalize_load_back, buffer_only
        mode, and graceful skip/rollback when all INT8 checkpoint slots are pinned."""
        storage = SimpleNamespace(
            tree_sub_pool=lambda *_a, **_kw: "mamba",
            quantizes_checkpoints=lambda _sp: True,
            take_checkpoint_slot=mock.Mock(return_value=None),
            store_checkpoint=mock.Mock(),
            free_checkpoints=mock.Mock(),
            free_state_slots=mock.Mock(),
            donate_tracking_slot=mock.Mock(),
            restart_replay=mock.Mock(),
        )
        tree_core = SimpleNamespace(
            component_has_host_value_only=lambda _nid, _ct: True,
            get_component_device_value=lambda _nid, _ct: torch.tensor([5]),
        )
        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                enable_hierarchical_cache=True,
                enable_int8_mamba_checkpoint=True,
            )
        )
        req_to_token_pool = SimpleNamespace(
            holds_state_slots=True,
            get_mamba_ping_pong_keep_idx=lambda _req: 0,
        )
        cache = SimpleNamespace(
            kv_storage=lambda: storage,
            evict=mock.Mock(),
            enable_mamba_extra_buffer=True,
            req_to_token_pool=req_to_token_pool,
        )
        slot = TreeSlot(component="MAMBA", family=TREE_STATE, checkpoint_interval=16)
        init_params = SimpleNamespace(
            req_to_token_pool=req_to_token_pool,
            enable_mamba_extra_buffer=True,
            disable=False,
            page_size=1,
            tree_slots=(slot,),
            eviction_policy="lru",
            eviction_policy_config=None,
        )
        comp = MambaComponent(cache, init_params, slot)
        comp.tree_core = tree_core

        # 1. prepare_load_back + finalize_load_back wires mamba_cow_src_index
        #    without pre-allocating an active slot or wiping it via _adopt_loaded_state.
        req = SimpleNamespace(
            kv=SimpleNamespace(
                holds_mamba=False,
                mamba_pool_idx=None,
                mamba_cow_src_index=None,
                mamba_needs_clear=True,
            ),
            mamba_host_hit_length=128,
            last_node=0,
        )
        prep = comp.prepare_load_back(42, req=req)
        self.assertIsNone(prep.allocated_mamba_slot)
        self.assertEqual(prep.node_id, 42)
        self.assertIsNone(req.kv.mamba_pool_idx)

        comp.finalize_load_back(req, prep, success=True)
        self.assertTrue(torch.equal(req.kv.mamba_cow_src_index, torch.tensor([5])))
        self.assertFalse(req.kv.mamba_needs_clear)
        storage.restart_replay.assert_not_called()

        # When req already holds an active slot, restart_replay also runs.
        req_held = SimpleNamespace(
            kv=SimpleNamespace(
                holds_mamba=True,
                mamba_pool_idx=torch.tensor(3),
                mamba_cow_src_index=None,
                mamba_needs_clear=True,
            ),
            mamba_host_hit_length=128,
            last_node=0,
        )
        comp.finalize_load_back(req_held, PrepareLoadBackResult(node_id=42), True)
        self.assertTrue(torch.equal(req_held.kv.mamba_cow_src_index, torch.tensor([5])))
        self.assertFalse(req_held.kv.mamba_needs_clear)
        storage.restart_replay.assert_called_once()

        # 2. buffer_only mode: no direct active-slot H2D transfer, deferred CoW wired.
        staged_copy = PoolTransfer(
            name=PoolName.MAMBA,
            host_indices=torch.tensor([2]),
            device_indices=torch.tensor([7]),
        )
        req_buf = SimpleNamespace(
            kv=SimpleNamespace(
                holds_mamba=False,
                mamba_pool_idx=None,
                mamba_cow_src_index=None,
                mamba_needs_clear=True,
            ),
        )
        ctx = comp.prepare_buffer_load_back(req_buf, [staged_copy])
        self.assertEqual(ctx.load_xfers, ())
        ctx.finalize_allocation(success=True)
        self.assertTrue(torch.equal(req_buf.kv.mamba_cow_src_index, torch.tensor([7])))
        self.assertFalse(req_buf.kv.mamba_needs_clear)
        # If insert kept an existing checkpoint on the node, repoint deferred CoW
        # before scheduling the redundant checkpoint slot for release.
        redundant = ctx.get_redundant_device_slots(
            InsertResult(prefix_len=64, last_device_node=42, mamba_exist=True)
        )
        self.assertEqual(len(redundant), 1)
        self.assertEqual(redundant[0][0], PoolName.MAMBA)
        self.assertTrue(torch.equal(redundant[0][1], torch.tensor([7])))
        self.assertTrue(torch.equal(req_buf.kv.mamba_cow_src_index, torch.tensor([5])))

        # 2b. PrefillAdder does not charge active state slots for INT8 checkpoint host hits.
        fake_tree = mock.MagicMock(spec=UnifiedRadixCache)
        fake_tree.supports_mamba.return_value = True
        fake_tree.kv_storage.return_value = storage
        fake_tree.linker = None
        fake_adder = SimpleNamespace(
            tree_cache=fake_tree,
            memory_budget=SimpleNamespace(
                has_state_slots=True,
                request_state_slots=lambda _r: 3,
            ),
        )
        self.assertEqual(
            PrefillAdder._state_slots_for_req(fake_adder, req, include_host_hit=True),
            3,
        )

        # 3. Exhausted checkpoint pool: _alloc_int8_ckpt_slot returns None instead of asserting.
        self.assertIsNone(comp._alloc_int8_ckpt_slot())
        cache.evict.assert_called_once_with(EvictParams(mamba_num=1))

        # 4. Mid-encode failure in extra_buffer mode rolls back ckpt + new active slot
        #    before donating the request's tracking slot.
        ckpt_slot = torch.tensor([9])
        new_active_slot = torch.tensor([4])
        storage.take_checkpoint_slot = mock.Mock(return_value=ckpt_slot)
        storage.store_checkpoint = mock.Mock(side_effect=RuntimeError("encode boom"))
        comp._try_alloc_mamba_slot = mock.Mock(return_value=new_active_slot)
        comp._defers_checkpoint = mock.Mock(return_value=False)
        comp._mamba_host_only_checkpoint = mock.Mock(return_value=False)
        req_unfin = SimpleNamespace(
            kv=SimpleNamespace(
                mamba_last_track_seqlen=64,
                mamba_ping_pong_track_buffer=torch.tensor([2, 3]),
            ),
            bidir_prefix_len=-1,
        )
        insert_params = InsertParams(key=[1, 2, 3], value=torch.tensor([1, 2, 3]))
        with self.assertRaisesRegex(RuntimeError, "encode boom"):
            comp.prepare_for_caching_req(
                req_unfin, insert_params, token_ids_len=64, is_finished=False
            )
        storage.donate_tracking_slot.assert_not_called()
        storage.free_checkpoints.assert_called_once_with("mamba", ckpt_slot)
        storage.free_state_slots.assert_called_once_with("mamba", new_active_slot)

    def test_checkpoint_admission_skip_and_rollback_invariants(self):
        """Ported from #48558: pinned checkpoints skip unfinished/finished without
        donating tracking slots; active-slot exhaustion returns the reserved
        checkpoint; and eviction allows checkpoint admission to succeed."""
        from sglang.srt.mem_cache.allocator.mamba import MambaSlotAllocator
        from sglang.srt.mem_cache.mamba_checkpoint_pool import Int8CheckpointStore
        from sglang.srt.mem_cache.static_kv_storage import StaticKVStorage

        set_global_server_args_for_scheduler(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                enable_hierarchical_cache=True,
                enable_int8_mamba_checkpoint=True,
            )
        )

        def make_env():
            checkpoints = MambaCheckpointPool(
                num_layers=2,
                num_slots=2,
                num_heads=2,
                head_v_dim=16,
                head_k_dim=16,
                conv_shapes=[(3, 8)],
                conv_dtype=torch.bfloat16,
                temporal_dtype=torch.bfloat16,
                device="cpu",
            )
            active = SimpleNamespace(
                mamba_cache=SimpleNamespace(
                    temporal=torch.randn(2, 6, 2, 16, 16).bfloat16(),
                    conv=[torch.randn(2, 6, 3, 8).bfloat16()],
                )
            )
            slots = MambaSlotAllocator(5, "cpu")
            slots.alloc(3)  # leaves 2 free slots: 4, 5
            mapping = torch.tensor([[2, 3]])

            def donate_slot(r, new_slot):
                donate_idx = r.kv.mamba_last_track_idx
                donated = (
                    r.kv.mamba_ping_pong_track_buffer[donate_idx].unsqueeze(-1).clone()
                )
                r.kv.mamba_ping_pong_track_buffer[donate_idx] = new_slot[0]
                mapping[r.kv.req_pool_idx, donate_idx] = new_slot[0]
                return donated

            requests = SimpleNamespace(
                holds_state_slots=True,
                mamba_ping_pong_track_buffer_size=2,
                req_index_to_mamba_ping_pong_track_buffer_mapping=mapping,
                get_mamba_ping_pong_keep_idx=lambda r: r.kv.mamba_last_track_idx,
                get_mamba_ping_pong_other_idx=lambda idx: 1 - idx,
                donate_mamba_ping_pong_slot=donate_slot,
            )
            storage = StaticKVStorage(
                requests,
                SimpleNamespace(
                    state_slots=slots,
                    state=SimpleNamespace(pool=active, ckpt_pool=checkpoints),
                ),
            )
            req = SimpleNamespace(
                kv=SimpleNamespace(
                    mamba_pool_idx=torch.tensor(1),
                    mamba_ping_pong_track_buffer=torch.tensor([2, 3]),
                    mamba_ping_pong_empty=[False, False],
                    mamba_last_track_idx=0,
                    mamba_last_track_seqlen=64,
                    mamba_prev_track_seqlen=None,
                    req_pool_idx=0,
                ),
                bidir_prefix_len=-1,
                shares_history=False,
            )
            slot_cfg = TreeSlot(
                component="MAMBA", family=TREE_STATE, checkpoint_interval=16
            )
            cache = SimpleNamespace(
                kv_storage=lambda: storage,
                req_to_token_pool=requests,
                enable_mamba_extra_buffer=True,
                is_swa_enabled=False,
                evict=lambda _: None,
                evict_for_alloc=lambda _: None,
            )
            init_params = SimpleNamespace(
                req_to_token_pool=requests,
                enable_mamba_extra_buffer=True,
                disable=False,
                page_size=1,
                tree_slots=(slot_cfg,),
                eviction_policy="lru",
                eviction_policy_config=None,
            )
            comp = MambaComponent(cache, init_params, slot_cfg)
            comp.checkpoints_level = 3
            params = InsertParams(key=[1] * 64, value=torch.arange(64))
            return checkpoints, active, slots, requests, req, comp, params

        # 1. Pinned checkpoints skip unfinished request without donating tracking slot.
        ckpts, _, slots, reqs, req, comp, params = make_env()
        ckpts.alloc(2)
        self.assertEqual(comp.prepare_for_caching_req(req, params, 64, False), 0)
        self.assertIsNone(params.mamba_value)
        self.assertEqual(slots.available_size(), 2)
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(), [2, 3])
        self.assertEqual(
            reqs.req_index_to_mamba_ping_pong_track_buffer_mapping.tolist(), [[2, 3]]
        )

        # 2. Pinned checkpoints skip finished request without donating tracking slot.
        ckpts, _, slots, reqs, req, comp, params = make_env()
        ckpts.alloc(2)
        self.assertEqual(comp.prepare_for_caching_req(req, params, 64, True), 0)
        self.assertIsNone(params.mamba_value)
        self.assertEqual(slots.available_size(), 2)
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(), [2, 3])

        # 3. Active-slot exhaustion returns the reserved checkpoint slot cleanly.
        ckpts, _, slots, _, req, comp, params = make_env()
        slots.alloc(2)
        self.assertEqual(comp.prepare_for_caching_req(req, params, 64, False), 0)
        self.assertEqual(ckpts.available_size(), 2)
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(), [2, 3])

        # 4. Eviction frees a checkpoint slot and allows admission to succeed.
        ckpts, active, slots, _, req, comp, params = make_env()
        held = ckpts.alloc(2)
        comp.cache.evict = lambda _: ckpts.free(held[:1])
        source = active.mamba_cache.temporal[:, 2].clone()
        self.assertEqual(comp.prepare_for_caching_req(req, params, 64, False), 64)
        self.assertEqual(params.mamba_value.tolist(), [1])
        self.assertEqual(req.kv.mamba_ping_pong_track_buffer.tolist(), [4, 3])
        self.assertEqual(slots.available_size(), 2)
        expected_q, expected_scale = Int8CheckpointStore.quantize(source.unsqueeze(1))
        self.assertTrue(torch.equal(ckpts.temporal.qdata[:, [1]], expected_q))
        self.assertTrue(
            torch.equal(ckpts.temporal.scale[:, [1]], expected_scale.bfloat16())
        )


if __name__ == "__main__":
    unittest.main()
