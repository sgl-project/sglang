"""Unit tests for HiCache uniform int8 Mamba/GDN host & L3 checkpoint storage."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.kernels.ops.mamba.mamba_int8_hicache import can_use_triton_mamba_int8
from sglang.srt.mem_cache.device_pool_info import (
    DevicePoolInfo,
    MambaStateBufferInfo,
)
from sglang.srt.mem_cache.hicache_storage import PoolName
from sglang.srt.mem_cache.hybrid_cache.hybrid_pool_assembler import _split_hicache_size
from sglang.srt.mem_cache.kv.layout.base import HostPoolOptions
from sglang.srt.mem_cache.kv.layout.state import StateHostLayout
from sglang.srt.mem_cache.mamba_checkpoint_pool import (
    Int8CheckpointStore,
    MambaCheckpointPool,
)
from sglang.srt.mem_cache.pool_host.mamba import MambaPoolHost
from sglang.srt.runtime_context import get_memory, reset_context
from sglang.srt.server_args import ServerArgs, set_global_server_args_for_scheduler
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")


def _make_mamba_buffers(
    *,
    num_layers: int = 4,
    num_slots: int = 8,
    H: int = 8,
    d_v: int = 32,
    d_k: int = 32,
    conv_shape: tuple[int, int] = (3, 64),
    temporal_dtype: torch.dtype = torch.float32,
    conv_dtype: torch.dtype = torch.bfloat16,
    device: str = "cuda",
):
    temporal = torch.zeros(
        (num_layers, num_slots, H, d_v, d_k), dtype=temporal_dtype, device=device
    )
    conv = [
        torch.zeros(
            (num_layers, num_slots) + conv_shape, dtype=conv_dtype, device=device
        )
    ]
    return MambaStateBufferInfo(conv=conv, temporal=temporal)


class TestHiCacheMambaInt8(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        super().setUp()

    def test_footprint_and_page_alignment_matches_qwen36_geometry(self):
        """Qwen3.6 geometry (30 layers, 32x128x128 FP32 + 3x8192 BF16) shrinks
        3.64x and keeps 4 KiB page-stride alignment for O_DIRECT / fast_file."""
        qdata_b, scale_off, scale_b, packed_layer_b = (
            MambaPoolHost.packed_int8_temporal_layout((32, 128, 128), torch.float32)
        )
        self.assertEqual(qdata_b, 524_288)
        self.assertEqual(scale_off, 524_288)
        self.assertEqual(scale_b, 16_384)
        self.assertEqual(packed_layer_b, 540_672)
        # 30 layers x 540,672 B = 16,220,160 B -> exact multiple of 4096 B.
        self.assertEqual((30 * packed_layer_b) % 4096, 0)

        info = _make_mamba_buffers(
            num_layers=8,
            num_slots=4,
            H=8,
            d_v=64,
            d_k=64,
            conv_shape=(3, 256),
            temporal_dtype=torch.float32,
            device="cuda",
        )
        raw_pool = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            layout="page_first",
            temporal_quant=None,
        )
        int8_pool = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            layout="page_first",
            temporal_quant="int8",
        )
        self.addCleanup(raw_pool.destroy)
        self.addCleanup(int8_pool.destroy)

        expected_ratio = MambaPoolHost.int8_host_size_ratio(info)
        self.assertAlmostEqual(
            int8_pool.size_per_token / raw_pool.size_per_token,
            expected_ratio,
            places=6,
        )
        self.assertLess(int8_pool.size_per_token, raw_pool.size_per_token / 3.0)
        self.assertEqual(int8_pool.temporal_buffer.dtype, torch.uint8)
        self.assertTrue(int8_pool.is_stride_page_aligned(4096))

    def test_cuda_d2h_and_h2d_round_trip_matches_int8_reference(self):
        """Backup (D2H quantize) and load (H2D dequantize) match
        `Int8CheckpointStore` bit-for-bit on the CUDA `kernel` IO backend
        and preserve conv1d state bit-exact across fp32/bf16 (Triton) and
        fp16 (`Int8CheckpointStore` fallback)."""
        for temporal_dtype, expect_triton in (
            (torch.float32, True),
            (torch.bfloat16, True),
            (torch.float16, False),
        ):
            with self.subTest(temporal_dtype=temporal_dtype):
                info = _make_mamba_buffers(
                    num_layers=4,
                    num_slots=6,
                    H=8,
                    d_v=32,
                    d_k=32,
                    temporal_dtype=temporal_dtype,
                    device="cuda",
                )
                self.assertEqual(
                    can_use_triton_mamba_int8(info.temporal.device, temporal_dtype, 32),
                    expect_triton,
                )
                torch.manual_seed(123)
                # Varying per-(head, k-channel) scale matching realistic GDN decay
                col_scale = torch.exp(
                    torch.randn((4, 2, 8, 1, 32), device="cuda") * 1.1
                )
                src_temporal = (
                    torch.randn((4, 2, 8, 32, 32), device="cuda", dtype=torch.float32)
                    * col_scale
                ).to(temporal_dtype)
                src_conv = torch.randn(
                    (4, 2, 3, 64), device="cuda", dtype=torch.bfloat16
                )
                src_slots = torch.tensor([1, 4], device="cuda", dtype=torch.int64)
                dst_slots = torch.tensor([2, 5], device="cuda", dtype=torch.int64)
                info.temporal[:, src_slots] = src_temporal
                info.conv[0][:, src_slots] = src_conv

                host_pool = MambaPoolHost(
                    info,
                    host_to_device_ratio=2.0,
                    host_size=0,
                    device_capacity=6,
                    layout="page_first",
                    temporal_quant="int8",
                )
                try:
                    host_slots = torch.tensor([0, 3], device="cuda", dtype=torch.int64)
                    host_pool.backup_from_device_all_layer(
                        None,
                        host_slots,
                        src_slots,
                        io_backend="kernel",
                    )
                    for layer_id in range(4):
                        host_pool.load_to_device_per_layer(
                            None,
                            host_slots,
                            dst_slots,
                            layer_id,
                            io_backend="kernel",
                        )
                    torch.cuda.synchronize()
                finally:
                    host_pool.destroy()

                q_ref, s_ref = Int8CheckpointStore.quantize(src_temporal)
                ref_temporal = Int8CheckpointStore.dequantize(
                    q_ref, s_ref, temporal_dtype
                )
                got_temporal = info.temporal[:, dst_slots]
                got_conv = info.conv[0][:, dst_slots]
                self.assertTrue(torch.equal(got_temporal, ref_temporal))
                self.assertTrue(torch.equal(got_conv, src_conv))
                cos = torch.nn.functional.cosine_similarity(
                    src_temporal.float().flatten(),
                    got_temporal.float().flatten(),
                    dim=0,
                ).item()
                self.assertGreater(cos, 0.9999)

    def test_flat_l3_page_and_zero_copy_meta_round_trip(self):
        """Whole-page serialization (`file` L3) and zero-copy pointers
        (`fast_file` / `mooncake` L3) preserve int8 slots and reject size
        mismatches from uncompressed pages."""
        info = _make_mamba_buffers(
            num_layers=3,
            num_slots=4,
            H=4,
            d_v=16,
            d_k=16,
            temporal_dtype=torch.float32,
            device="cuda",
        )
        torch.manual_seed(7)
        info.temporal[:, 1] = torch.randn((3, 4, 16, 16), device="cuda")
        info.conv[0][:, 1] = torch.randn(
            (3, 3, 64), device="cuda", dtype=torch.bfloat16
        )

        host_pool = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            layout="page_first",
            temporal_quant="int8",
        )
        self.addCleanup(host_pool.destroy)

        host_pool.backup_from_device_all_layer(
            None,
            torch.tensor([1], device="cuda", dtype=torch.int64),
            torch.tensor([1], device="cuda", dtype=torch.int64),
            io_backend="kernel",
        )
        torch.cuda.synchronize()

        # Whole-page L3 round trip (slot 1 -> flat bytes -> slot 2 -> device slot 3)
        page = host_pool.get_data_page(1, flat=True)
        self.assertEqual(page.numel(), host_pool.size_per_token)
        host_pool.set_from_flat_data_page(2, page)

        for layer_id in range(3):
            host_pool.load_to_device_per_layer(
                None,
                torch.tensor([2], device="cuda", dtype=torch.int64),
                torch.tensor([3], device="cuda", dtype=torch.int64),
                layer_id,
                io_backend="kernel",
            )
        torch.cuda.synchronize()

        q_ref, s_ref = Int8CheckpointStore.quantize(info.temporal[:, 1:2])
        ref = Int8CheckpointStore.dequantize(q_ref, s_ref, torch.float32)[:, 0]
        self.assertTrue(torch.equal(info.temporal[:, 3], ref))
        self.assertTrue(torch.equal(info.conv[0][:, 3], info.conv[0][:, 1]))

        # Mismatched uncompressed page size must fail loudly.
        wrong_page = torch.zeros(host_pool.size_per_token * 3, dtype=torch.uint8)
        with self.assertRaisesRegex(ValueError, "temporal_quant=int8"):
            host_pool.set_from_flat_data_page(2, wrong_page)

        # Zero-copy buffer meta returns flat [temporal_ptr, conv_ptr] per slot.
        ptrs, sizes = host_pool.get_page_buffer_meta(torch.tensor([1, 2]))
        self.assertEqual(len(ptrs), 4)
        self.assertEqual(sizes[0], 3 * host_pool._temporal_layer_bytes)
        self.assertEqual(sizes[2], sizes[0])
        self.assertEqual(ptrs[2] - ptrs[0], sizes[0])

    def test_split_hicache_size_and_state_host_layout_use_int8_weight(self):
        """`--hicache-mamba-dtype int8` shifts freed Mamba budget to KV in
        `_split_hicache_size` and flows through `StateHostLayout.build`."""
        info = _make_mamba_buffers(
            num_layers=4,
            num_slots=8,
            H=8,
            d_v=64,
            d_k=64,
            conv_shape=(3, 128),
            temporal_dtype=torch.float32,
            device="cuda",
        )
        mamba_bytes = (
            info.temporal.numel() * info.temporal.element_size()
            + info.conv[0].numel() * info.conv[0].element_size()
        )
        kv_bytes = mamba_bytes  # 50/50 split on device

        kv_stub = SimpleNamespace(
            host_capacity_bytes=kv_bytes,
            get_kv_size_bytes=lambda: kv_bytes,
            get_device_pool_infos=lambda: (),
        )
        mamba_stub = SimpleNamespace(
            host_capacity_bytes=mamba_bytes,
            get_kv_size_bytes=lambda: mamba_bytes,
            get_device_pool_infos=lambda: (
                DevicePoolInfo(
                    pool_name=PoolName.MAMBA,
                    layer_ids=tuple(range(4)),
                    buffer_info=info,
                    indices_from_pool=None,
                ),
            ),
        )

        # `_split_hicache_size` is pure and works without a published runtime context.
        kv_auto, mamba_auto = _split_hicache_size(16, (kv_stub, mamba_stub))
        self.assertAlmostEqual(kv_auto, 8.0, places=5)
        self.assertAlmostEqual(mamba_auto, 8.0, places=5)

        set_global_server_args_for_scheduler(ServerArgs(model_path="dummy"))
        self.assertEqual(get_memory().hicache_mamba_dtype, "auto")

        reset_context()
        set_global_server_args_for_scheduler(
            ServerArgs(model_path="dummy", hicache_mamba_dtype="int8")
        )
        self.assertEqual(get_memory().hicache_mamba_dtype, "int8")
        kv_int8, mamba_int8 = _split_hicache_size(
            16, (kv_stub, mamba_stub), mamba_dtype=get_memory().hicache_mamba_dtype
        )
        ratio = MambaPoolHost.int8_host_size_ratio(info)
        self.assertAlmostEqual(kv_int8, 16.0 / (1.0 + ratio), places=5)
        self.assertAlmostEqual(mamba_int8, 16.0 * ratio / (1.0 + ratio), places=5)
        self.assertGreater(kv_int8, kv_auto + 4.0)

        # Unified layout path builds an int8 MambaPoolHost via HostPoolOptions.
        layout = StateHostLayout(
            buffer_info=info, capacity=8, layer_ids=tuple(range(4))
        )
        host_pool = layout.build(
            HostPoolOptions(
                ratio=2.0,
                size=0,
                page_size=1,
                layout="page_first",
                allocator_type="default",
                pool_label="mamba",
                mamba_host_dtype="int8",
            )
        )
        self.addCleanup(host_pool.destroy)
        self.assertTrue(host_pool._use_int8_temporal)
        self.assertEqual(host_pool.temporal_quant, "int8")

    def test_mamba1_dv1_skips_non_shrinking_int8_storage(self):
        """Shapes with d_v=1 expand under per-(H, d_k) scales and stay raw."""
        info = _make_mamba_buffers(
            num_layers=2,
            num_slots=4,
            H=64,
            d_v=1,
            d_k=16,
            conv_shape=(3, 64),
            temporal_dtype=torch.float32,
            device="cuda",
        )
        self.assertEqual(MambaPoolHost.int8_host_size_ratio(info), 1.0)
        host_pool = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=4,
            layout="page_first",
            temporal_quant="int8",
        )
        self.addCleanup(host_pool.destroy)
        self.assertFalse(host_pool._use_int8_temporal)
        self.assertIsNone(host_pool.temporal_quant)

    def test_chunked_int8_backup_matches_single_pass_across_slots(self):
        """Chunking _backup_temporal_int8 bounds peak gather VRAM with exact parity."""
        from sglang.srt.mem_cache.pool_host import mamba as mamba_mod

        info = _make_mamba_buffers(
            num_layers=3,
            num_slots=8,
            H=8,
            d_v=32,
            d_k=32,
            temporal_dtype=torch.float32,
            device="cuda",
        )
        torch.manual_seed(19)
        info.temporal.normal_(0.0, 2.0)
        info.conv[0].normal_(0.0, 1.0)

        host_pool = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=8,
            layout="page_first",
            temporal_quant="int8",
        )
        self.addCleanup(host_pool.destroy)

        slots = torch.tensor([1, 2, 4, 5, 7], dtype=torch.int64, device="cuda")
        host_slots = torch.tensor([0, 1, 2, 3, 4], dtype=torch.int64, device="cuda")
        # Force 1-slot chunks to exercise multi-chunk loop + device packed_ptrs.
        with mock.patch.object(mamba_mod, "_INT8_BACKUP_CHUNK_BYTES", 1):
            host_pool.backup_from_device_all_layer(
                None, host_slots, slots, io_backend="kernel"
            )
        torch.cuda.synchronize()

        expected_q, expected_s = Int8CheckpointStore.quantize(
            info.temporal.index_select(1, slots)
        )
        expected_deq = Int8CheckpointStore.dequantize(
            expected_q, expected_s, torch.float32
        )

        dst_slots = torch.tensor([0, 3, 6, 1, 2], dtype=torch.int64, device="cuda")
        for lid in range(3):
            info.temporal[lid].zero_()
            host_pool.load_to_device_per_layer(
                None, host_slots, dst_slots, lid, io_backend="kernel"
            )
            torch.cuda.synchronize()
            torch.testing.assert_close(
                info.temporal[lid].index_select(0, dst_slots),
                expected_deq[lid],
                atol=0.0,
                rtol=0.0,
            )

    def test_checkpoint_pool_triton_round_trip_and_byte_parity(self):
        """L1 MambaCheckpointPool <-> L2/L3 MambaPoolHost round-trip is bit-exact
        and byte-identical to direct active-pool int8 backup across VMM strides."""
        from sglang.srt.mem_cache.pool_host import mamba as mamba_mod

        for temporal_dtype in (torch.float32, torch.bfloat16):
            for io_backend in ("direct", "kernel"):
                with self.subTest(temporal_dtype=temporal_dtype, io_backend=io_backend):
                    torch.manual_seed(123)
                    info = _make_mamba_buffers(
                        num_layers=4,
                        num_slots=7,
                        H=8,
                        d_v=64,
                        d_k=64,
                        temporal_dtype=temporal_dtype,
                        device="cuda",
                    )
                    info.temporal.normal_(0.0, 1.5)
                    info.conv[0].normal_(0.0, 1.0)
                    active_pool = SimpleNamespace(
                        mamba_cache=SimpleNamespace(
                            temporal=info.temporal, conv=list(info.conv)
                        ),
                        size=6,
                    )
                    ckpt_pool = MambaCheckpointPool(
                        num_layers=4,
                        num_slots=12,
                        num_heads=8,
                        head_v_dim=64,
                        head_k_dim=64,
                        conv_shapes=[(3, 64)],
                        conv_dtype=torch.bfloat16,
                        temporal_dtype=temporal_dtype,
                        device="cuda",
                    )
                    # Non-contiguous dim-0 stride matching post-capture VMM live_view.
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
                        info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        device_capacity=ckpt_pool.num_slots,
                        layout=layout,
                        temporal_quant="int8",
                        checkpoint_pool=ckpt_pool,
                    )
                    self.addCleanup(host.destroy)
                    self.assertEqual(host.temporal_device_layers, [])
                    self.assertIsNone(host.temporal_device_ptrs)
                    ref_host = MambaPoolHost(
                        info,
                        host_to_device_ratio=2.0,
                        host_size=0,
                        device_capacity=ckpt_pool.num_slots,
                        layout=layout,
                        temporal_quant="int8",
                    )
                    self.addCleanup(ref_host.destroy)

                    # CUDA 13+ cudaMemcpyBatchAsync requires a non-default stream.
                    io_stream = torch.cuda.Stream()
                    io_stream.wait_stream(torch.cuda.current_stream())
                    with torch.cuda.stream(io_stream):
                        with mock.patch.object(
                            mamba_mod, "_INT8_BACKUP_CHUNK_BYTES", 1
                        ):
                            host.backup_from_device_all_layer(
                                None, host_slots, src_ckpt, io_backend=io_backend
                            )
                        ref_host.backup_from_device_all_layer(
                            None, host_slots, src_active, io_backend=io_backend
                        )
                    io_stream.synchronize()

                    for h in host_slots.tolist():
                        self.assertTrue(
                            torch.equal(
                                host.get_data_page(h, flat=True),
                                ref_host.get_data_page(h, flat=True),
                            )
                        )

                    # Round-trip one slot through L3 flat page serialization.
                    l3_bytes = host.get_data_page(2, flat=True).clone()
                    host.set_from_flat_data_page(6, l3_bytes)
                    self.assertTrue(
                        torch.equal(host.get_data_page(6, flat=True), l3_bytes)
                    )

                    orig_q = ckpt_pool.temporal.qdata[:, src_ckpt].clone()
                    orig_s = ckpt_pool.temporal.scale[:, src_ckpt].clone()
                    orig_c = ckpt_pool.conv[0][:, src_ckpt].clone()
                    ckpt_pool.temporal.qdata[:, dst_ckpt].zero_()
                    ckpt_pool.temporal.scale[:, dst_ckpt].zero_()
                    ckpt_pool.conv[0][:, dst_ckpt].zero_()

                    io_stream.wait_stream(torch.cuda.current_stream())
                    loader = host.make_host_to_device_layer_loader()
                    with torch.cuda.stream(io_stream):
                        for layer_id in range(host.num_mamba_layers):
                            loader(
                                None,
                                host_slots,
                                dst_ckpt,
                                layer_id,
                                io_backend=io_backend,
                            )
                    io_stream.synchronize()

                    self.assertTrue(
                        torch.equal(ckpt_pool.temporal.qdata[:, dst_ckpt], orig_q)
                    )
                    self.assertTrue(
                        torch.equal(ckpt_pool.temporal.scale[:, dst_ckpt], orig_s)
                    )
                    self.assertTrue(torch.equal(ckpt_pool.conv[0][:, dst_ckpt], orig_c))

    def test_checkpoint_pool_rejects_mtp_draft(self):
        info = _make_mamba_buffers(num_layers=2, num_slots=4, device="cuda")
        ckpt_pool = MambaCheckpointPool(
            num_layers=2,
            num_slots=4,
            num_heads=8,
            head_v_dim=32,
            head_k_dim=32,
            conv_shapes=[(3, 64)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.float32,
            device="cuda",
        )
        with self.assertRaisesRegex(ValueError, "MTP draft"):
            MambaPoolHost(
                info,
                host_to_device_ratio=2.0,
                host_size=0,
                device_capacity=ckpt_pool.num_slots,
                layout="page_first",
                temporal_quant="int8",
                mtp_draft_buffer_infos=(info,),
                checkpoint_pool=ckpt_pool,
            )

    def test_per_transfer_loader_reuses_prepared_indices_across_layers(self):
        info = _make_mamba_buffers(
            num_layers=3, num_slots=5, H=4, d_v=16, d_k=16, device="cpu"
        )
        ckpt_pool = MambaCheckpointPool(
            num_layers=3,
            num_slots=5,
            num_heads=4,
            head_v_dim=16,
            head_k_dim=16,
            conv_shapes=[(3, 64)],
            conv_dtype=torch.bfloat16,
            temporal_dtype=torch.float32,
            device="cpu",
        )
        torch.manual_seed(42)
        src_state = torch.randn((3, 2, 4, 16, 16), dtype=torch.float32)
        ckpt_pool.temporal.store(torch.tensor([1, 4]), src_state)
        ckpt_pool.conv[0][:, [1, 4]] = torch.randn((3, 2, 3, 64), dtype=torch.bfloat16)

        host = MambaPoolHost(
            info,
            host_to_device_ratio=2.0,
            host_size=0,
            device_capacity=ckpt_pool.num_slots,
            pin_memory=False,
            layout="page_first_direct",
            temporal_quant="int8",
            checkpoint_pool=ckpt_pool,
        )
        self.addCleanup(host.destroy)

        # Populate packed INT8 host slots directly on CPU.
        host_slots = torch.tensor([0, 2], dtype=torch.int64)
        for slot_pos, ckpt_slot in enumerate((1, 4)):
            h_slot = int(host_slots[slot_pos].item())
            for lid in range(3):
                row = host.temporal_buffer[h_slot, lid, 0]
                row[: host._qdata_bytes] = (
                    ckpt_pool.temporal.qdata[lid, ckpt_slot]
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(-1)
                )
                row[host._scale_offset : host._scale_offset + host._scale_bytes] = (
                    ckpt_pool.temporal.scale[lid, ckpt_slot]
                    .contiguous()
                    .view(torch.uint8)
                    .reshape(-1)
                )
                host.conv_buffer[0][h_slot, lid, 0].copy_(
                    ckpt_pool.conv[0][lid, ckpt_slot]
                )

        orig_q = ckpt_pool.temporal.qdata[:, [1, 4]].clone()
        orig_s = ckpt_pool.temporal.scale[:, [1, 4]].clone()
        orig_c = ckpt_pool.conv[0][:, [1, 4]].clone()
        dst_slots = torch.tensor([2, 3], dtype=torch.int32)
        ckpt_pool.temporal.qdata[:, [2, 3]].zero_()
        ckpt_pool.temporal.scale[:, [2, 3]].zero_()
        ckpt_pool.conv[0][:, [2, 3]].zero_()

        seen_contig_ptrs: list[int] = []
        orig_arange = torch.arange
        arange_calls = 0

        def counting_arange(*args, **kwargs):
            nonlocal arange_calls
            arange_calls += 1
            return orig_arange(*args, **kwargs)

        def cpu_copy_pf_lf(
            *,
            src,
            dst,
            src_indices,
            dst_indices,
            layer_id,
            num_layers,
            io_backend,
        ):
            if dst.dtype == torch.uint8:
                seen_contig_ptrs.append(dst_indices.data_ptr())
            dst.index_copy_(
                0,
                dst_indices.to(dtype=torch.long),
                src.index_select(0, src_indices.to(dtype=torch.long))[:, layer_id, 0],
            )

        loader = host.make_host_to_device_layer_loader()
        with (
            mock.patch.object(host, "_copy_tensor_pf_lf", side_effect=cpu_copy_pf_lf),
            mock.patch("torch.arange", side_effect=counting_arange),
        ):
            for lid in range(3):
                loader(None, host_slots, dst_slots, lid, io_backend="direct")

        self.assertEqual(arange_calls, 1)
        self.assertEqual(len(seen_contig_ptrs), 3)
        self.assertEqual(len(set(seen_contig_ptrs)), 1)
        self.assertTrue(torch.equal(ckpt_pool.temporal.qdata[:, [2, 3]], orig_q))
        self.assertTrue(torch.equal(ckpt_pool.temporal.scale[:, [2, 3]], orig_s))
        self.assertTrue(torch.equal(ckpt_pool.conv[0][:, [2, 3]], orig_c))


if __name__ == "__main__":
    unittest.main()
