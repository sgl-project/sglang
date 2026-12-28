"""Ascend HiCache byte-level restore and write-back checks."""

import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.hardware_backend.npu.attention.selective_kv_restore import (
    SelectiveKVRestore,
    restore_selected_main_kv,
)
from sglang.srt.managers.cache_controller import HiCacheController
from sglang.srt.mem_cache.device_pool_info import MLABufferInfo, MLASplitBuffers
from sglang.srt.mem_cache.l2_transfer import L2Transfer, L2TransferEngine
from sglang.srt.mem_cache.pool_host import mla
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")


class SelectiveKVDataFixture:
    page_size = 128
    layers = 4
    row_bytes = 656  # 512 8-bit latent + 64 BF16 rope + four FP32 scales.
    host_pages = 6
    device_pages = 10

    def __init__(self):
        from sglang.srt.hardware_backend.npu.utils import is_npu_arch22, is_npu_arch35

        if is_npu_arch35():
            kv_dtype, scale_dtype = torch.float8_e4m3fn, torch.float32
        elif is_npu_arch22():
            kv_dtype, scale_dtype = torch.int8, torch.float16
        else:
            raise unittest.SkipTest("Requires Ascend arch22 or arch35")
        self.device = torch.device("npu")
        self.groups = {0: range(2), 2: range(2, 4)}
        self.states = []

        def host_bytes(shape, salt, dtype):
            data = torch.empty(shape, dtype=dtype, pin_memory=True)
            byte_view = data.view(torch.uint8)
            # A seeded byte sequence distinguishes rows, columns and layers.
            generator = torch.Generator().manual_seed(salt)
            byte_view.copy_(
                torch.randint(
                    0, 256, byte_view.shape, generator=generator, dtype=torch.uint8
                )
            )
            return data

        ps, layers = self.page_size, self.layers
        device_k = torch.full(
            (layers, self.device_pages, ps, 1, self.row_bytes),
            0xA5,
            dtype=torch.uint8,
            device=self.device,
        ).view(kv_dtype)
        device_index = torch.zeros(
            (len(self.groups), self.device_pages, ps, 1, 128),
            dtype=torch.uint8,
            device=self.device,
        ).view(kv_dtype)
        # The device pool uses 4D scales and the host pool uses 5D scales.
        device_scales = torch.zeros(
            (len(self.groups), self.device_pages, ps, 1),
            dtype=scale_dtype,
            device=self.device,
        )
        native = MLASplitBuffers(
            k=device_k,
            v=torch.empty(
                (layers, self.device_pages, ps, 1, 0),
                device=self.device,
                dtype=torch.bfloat16,
            ),
            index_k=device_index,
            index_scales=device_scales,
            index_layer_indices=tuple(self.groups),
            k_width=self.row_bytes,
            v_width=0,
            index_width=128,
        )
        info = MLABufferInfo(
            buffers=native,
            data_ptrs=None,
            layer_indices=tuple(range(layers)),
            device_layer_num=layers,
            page_size=ps,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
            kv_cache_dim=self.row_bytes,
            dtype=kv_dtype,
            device=self.device,
            packed_fp8=True,
            native_buffers=lambda: native,
        )
        pool = mla.MLATokenToKVPoolHost(
            buffer_info=info,
            host_to_device_ratio=0,
            host_size=0,
            page_size=ps,
            layout="page_first_kv_split",
            pin_memory=True,
            device="cpu",
            device_capacity_tokens=self.device_pages * ps,
            start_layer=0,
            end_layer=layers,
            target_layer_num=layers,
            host_token_capacity=self.host_pages * ps,
            io_backend="kernel_ascend",
        )
        pool.enable_selective_restore(self.groups)
        self.pool, self.native = pool, native
        host_k = host_bytes(pool.k_buffer.shape, 71, kv_dtype)
        host_index = host_bytes(pool.index_k_buffer.shape, 83, kv_dtype)
        pool.k_buffer.copy_(host_k)
        pool.index_k_buffer.copy_(host_index)
        pool.index_k_scale_buffer.copy_(
            torch.arange(pool.index_k_scale_buffer.numel()).reshape(
                pool.index_k_scale_buffer.shape
            )
            / 1024
            + 0.5
        )
        self.host_rows = torch.tensor([*range(128, 256), *range(512, 640)])
        self.slots = torch.tensor([*range(640, 768), *range(256, 384)])
        self.before = device_k.view(torch.uint8).cpu().clone()

        self.controller = SimpleNamespace(
            mem_pool_host=SimpleNamespace(
                anchor_entry=SimpleNamespace(host_pool=pool, device_pool=None)
            ),
            l2_transfer_engine=L2TransferEngine("kernel_ascend"),
        )

    def state(self, *, prefix_start=64):
        state = SelectiveKVRestore(
            self.controller,
            self.groups,
            prefix_start,
            self.host_rows,
            self.slots.to(self.device),
            lambda: None,
        )
        self.states.append(state)
        state.wait_for_index()
        return state

    def restore(self, state, anchor, indices):
        topk = torch.tensor(indices, dtype=torch.int32, device=self.device)
        restore_selected_main_kv(
            anchor,
            topk,
            SimpleNamespace(
                selective_kv_restores=[state], extend_seq_lens_cpu=[len(indices)]
            ),
        )

    def expected(self, loaded):
        """Build the whole-device oracle without staging's flattened address math."""
        expected = self.before.clone()
        for layer, offsets, slots in loaded:
            for offset in offsets:
                hp, ho = divmod(self.host_rows[offset].item(), self.page_size)
                dp, do = divmod(slots[offset].item(), self.page_size)
                expected[layer, dp, do].copy_(
                    self.pool.k_buffer[hp, layer, ho].view(torch.uint8)
                )
        return expected

    def assert_device(self, testcase, expected):
        actual = self.native.k.view(torch.uint8).cpu()
        testcase.assertTrue(
            torch.equal(actual, expected), "Main KV bytes or untouched slots differ"
        )

    def assert_index(self, testcase, slots):
        index = self.native.index_k.view(torch.uint8).cpu()
        scales = self.native.index_scales.view(torch.uint8).cpu()
        host_scales = self.pool.index_k_scale_buffer.view(torch.uint8)
        for offset, row in enumerate(self.host_rows.tolist()):
            hp, ho = divmod(row, self.page_size)
            dp, do = divmod(slots[offset].item(), self.page_size)
            for layer in range(len(self.groups)):
                testcase.assertTrue(
                    torch.equal(
                        index[layer, dp, do],
                        self.pool.index_k_buffer[hp, layer, ho].view(torch.uint8),
                    )
                )
                testcase.assertTrue(
                    torch.equal(scales[layer, dp, do], host_scales[hp, layer, ho, 0])
                )

    def close(self):
        for state in self.states:
            state.release()
        self.pool.destroy()


@unittest.skipUnless(is_npu(), "Requires a real Ascend NPU")
class TestSelectiveKVDataNPU(CustomTestCase):
    def test_prefill_and_decode_match_host_bytes(self):
        f = SelectiveKVDataFixture()
        self.addCleanup(f.close)
        state = f.state()
        f.assert_index(self, f.slots)
        f.assert_device(self, f.before)
        # Two non-contiguous pages, two independently selected layer groups.
        f.restore(state, 0, [[-1, 15, 64, 191, 320], [64, 193, 319, 320, -1]])
        state.wait_for_layer(0)
        # The worker may already be writing layer 1. Only read the fenced layer.
        first = f.expected([(0, [0, 127, 129, 255], f.slots)])[0]
        self.assertTrue(torch.equal(f.native.k[0].view(torch.uint8).cpu(), first))
        state.wait_for_layer(1)
        f.restore(state, 2, [[65, 64], [319, 65]])
        state.wait_for_layer(2)
        state.wait_for_layer(3)
        selected = [(layer, [0, 127, 129, 255], f.slots) for layer in (0, 1)]
        selected.extend((layer, [0, 1, 255], f.slots) for layer in (2, 3))
        f.assert_device(self, f.expected(selected))
        state.materialize()
        f.assert_device(
            self,
            f.expected(
                [(layer, range(len(f.slots)), f.slots) for layer in range(f.layers)]
            ),
        )

    def test_host_writeback_matches_device_bytes(self):
        f = SelectiveKVDataFixture()
        self.addCleanup(f.close)
        pool = f.pool
        components = [
            (pool.k_buffer, f.native.k),
            (pool.index_k_buffer, f.native.index_k),
            (pool.index_k_scale_buffer, f.native.index_scales.unsqueeze(-1)),
        ]
        # The two page pairs appear in different orders on host and device.
        hp = f.host_rows[:: f.page_size] // f.page_size
        dp = f.slots[:: f.page_size] // f.page_size
        expected = []
        generator = torch.Generator().manual_seed(421)
        for host, device in components:
            src = torch.randint(
                256,
                device.view(torch.uint8).shape,
                generator=generator,
                dtype=torch.uint8,
            )
            device.view(torch.uint8).copy_(src)
            host_ref = host.view(torch.uint8).clone()
            host_ref[hp] = src.transpose(0, 1)[dp]
            device_ref = torch.zeros_like(src)
            device_ref[:, dp] = src[:, dp]
            expected.append((host_ref, device_ref))

        controller = SimpleNamespace(io_backend="kernel_ascend", device=f.device)
        with patch.dict(os.environ, {"SGLANG_HICACHE_HOST_MEM_BACKEND": "none"}):
            h, d = HiCacheController.move_indices(
                controller, f.host_rows, f.slots.to(f.device)
            )
            transfers = [L2Transfer(pool, None, h, d)]
            engine = f.controller.l2_transfer_engine
            engine.submit_device_to_host(transfers).finish_event.synchronize()
            for (host, device), (host_ref, _) in zip(components, expected):
                self.assertTrue(torch.equal(host.view(torch.uint8), host_ref))
                device.view(torch.uint8).zero_()
            engine.submit_host_to_device(
                transfers, transfer_layer_id_max=f.layers
            ).finish_event.synchronize()
            for (_, device), (_, device_ref) in zip(components, expected):
                self.assertTrue(torch.equal(device.view(torch.uint8).cpu(), device_ref))


if __name__ == "__main__":
    unittest.main()
