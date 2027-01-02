"""Test MLU MHA and MLA KV-pool reads, writes, and configuration validation."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.hardware_backend.mlu.memory_pool import (
    MLUMHATokenToKVPool,
    MLUMLATokenToKVPool,
)
from sglang.srt.mem_cache.device_pool_info import KVBufferLayout, KVScaleLayout
from sglang.srt.mem_cache.kv_cache_configurator import create_memory_pool_configurator
from sglang.srt.mem_cache.memory_pool import KVWriteLoc
from sglang.srt.mem_cache.static_kv_storage import has_per_token_kv_scales
from sglang.srt.platforms.mlu import MluSRTPlatform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.test.ci.ci_register import register_mlu_ci
from sglang.test.pool_configurator_fixtures import (
    configure_dsa_model,
    make_draft_runner,
    make_model_runner,
)
from sglang.test.test_utils import CustomTestCase

register_mlu_ci(est_time=60, suite="extra-test-1-mlu")


def _assert_packed_page(test, *segments):
    """Each head's data and scales must be adjacent, with no padding between pages."""
    test.assertEqual(len({s.untyped_storage().data_ptr() for s in segments}), 1)
    head_bytes = sum(s[0, 0].nbytes for s in segments)
    page_bytes = segments[0].shape[1] * head_bytes
    ptr = segments[0].data_ptr()
    for segment in segments:
        test.assertEqual(segment.data_ptr(), ptr)
        test.assertEqual(segment.stride(0) * segment.element_size(), page_bytes)
        if segment.shape[1] > 1:
            test.assertEqual(segment.stride(1) * segment.element_size(), head_bytes)
        ptr += segment[0, 0].nbytes


class TestMLUMHATokenToKVPool(CustomTestCase):
    def setUp(self):
        super().setUp()
        stack = ExitStack()
        self.addCleanup(stack.close)
        # These tests construct MHA pools without platform configuration.
        stack.enter_context(envs.SGLANG_USE_HND_KVCACHE.override(None))
        envs.SGLANG_USE_HND_KVCACHE.clear()
        torch.manual_seed(0)

    def _create_pool(
        self,
        *,
        dtype=torch.bfloat16,
        start=0,
        layout=None,
        v_head_dim=None,
    ):
        pool = MLUMHATokenToKVPool(
            size=128,
            page_size=16,
            dtype=dtype,
            head_num=2,
            head_dim=128,
            v_head_dim=v_head_dim,
            layer_num=2,
            start_layer=start,
            end_layer=start + 1,
            device="mlu",
            enable_memory_saver=False,
            kv_cache_layout=layout,
        )
        for buf in pool.k_buffer + pool.v_buffer:
            buf.zero_()
        return pool

    def test_backend_selects_mha_pool(self):
        """Only the MLU backend should select the HND-specific pool."""
        for backend, expected in (("mlu", MLUMHATokenToKVPool), ("triton", None)):
            with (
                self.subTest(backend=backend),
                get_context().override_server_args(
                    attention_backend="mlu",
                    prefill_attention_backend=backend,
                    decode_attention_backend=backend,
                ),
            ):
                self.assertIs(MluSRTPlatform().get_kv_pool_cls(kind="mha"), expected)

    @staticmethod
    def _snapshot_cache_in_token_order(pool):
        """Snapshot all K/V slots on CPU in [layer, physical_slot, head, dim] order.

        Convert each HND buffer from [page, head, offset_in_page, dim] to
        [physical_slot, head, dim], where physical_slot = page * page_size
        + offset_in_page. This reads the entire cache without selecting slots.
        """
        return tuple(
            torch.stack(
                [
                    buf.cpu()
                    .permute(0, 2, 1, 3)
                    .reshape(-1, pool.head_num, buf.shape[-1])
                    for buf in buffers
                ]
            )
            for buffers in (pool.k_buffer, pool.v_buffer)
        )

    def test_write_overwrite_and_layer_override(self):
        """Writes cross pages, preserve other slots and honor scales/layer offsets."""
        # Create the pool and input tensors.
        pool = self._create_pool(start=5)
        loc = torch.tensor([143, 16, 31, 0, 32, 15])
        k = torch.randn(loc.numel(), pool.head_num, 128).to(pool.dtype)
        v = -k
        overwrite_loc = loc[::2].contiguous().int()
        overwrite_k = torch.randn(overwrite_loc.numel(), pool.head_num, 128)
        overwrite_v = -overwrite_k

        # Compute the expected cache contents on CPU.
        expected = self._snapshot_cache_in_token_order(pool)
        expected[0][1, loc] = k
        expected[1][1, loc] = v
        expected_overwrite = tuple(buffer.clone() for buffer in expected)
        expected_overwrite[0][1, overwrite_loc.long()] = (overwrite_k / 2).to(
            pool.dtype
        )
        expected_overwrite[1][1, overwrite_loc.long()] = (overwrite_v / 4).to(
            pool.dtype
        )

        # Write and overwrite the cache on MLU.
        pool.set_kv_buffer(
            SimpleNamespace(layer_id=6), loc.to("mlu"), k.to("mlu"), v.to("mlu")
        )
        for actual, reference in zip(
            self._snapshot_cache_in_token_order(pool), expected
        ):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

        pool.set_kv_buffer(
            SimpleNamespace(layer_id=5),
            KVWriteLoc(loc=overwrite_loc.to("mlu")),
            overwrite_k.to("mlu"),
            overwrite_v.to("mlu"),
            k_scale=2,
            v_scale=4,
            layer_id_override=6,
        )

        for actual, reference in zip(
            self._snapshot_cache_in_token_order(pool), expected_overwrite
        ):
            torch.testing.assert_close(actual, reference, rtol=0, atol=0)

    def test_int8_kv_cache_storage_and_movement(self):
        for input_dtype in (torch.bfloat16, torch.float16):
            with self.subTest(input_dtype=input_dtype):
                # Check the per-layer scales and the workspace shared by both layers.
                pool = self._create_pool(dtype=torch.int8, start=5)
                workspace = 128 * 2 * 128 * 2
                expected_bytes = 2 * (128 + 16) * 2 * (128 + 4) + workspace
                self.assertEqual(
                    pool.get_kv_size_bytes(), (expected_bytes, expected_bytes)
                )

                # Verify per-token, per-head quantization scales for K and V.
                layer = SimpleNamespace(layer_id=6)
                loc = torch.tensor([0, 19, 37], device="mlu")
                k = torch.randn(3, 2, 128, device="mlu", dtype=input_dtype)
                v = 3 * torch.randn_like(k)
                pool.set_kv_buffer(layer, loc, k, v)
                scales = pool.get_kv_scale_buffer(6)
                buffers = (pool.k_buffer[1], pool.v_buffer[1], *scales)
                _assert_packed_page(self, *buffers)
                slots = loc[1:].cpu()
                pages, offsets = slots // pool.page_size, slots % pool.page_size
                snapshots = [buf.cpu()[pages, :, offsets] for buf in buffers]
                for snapshot in snapshots[:2]:
                    self.assertGreater(snapshot.abs().sum().item(), 0)
                for data, scale in zip((k, v), snapshots[2:]):
                    expected = data[1:].float().cpu().abs().amax(dim=-1) / 127
                    torch.testing.assert_close(scale, expected)

                # Check that swapping KV slots also swaps their scales.
                pool.move_kv_cache(loc[1:].flip(0), loc[1:])
                for buf, before in zip(buffers, snapshots):
                    torch.testing.assert_close(
                        buf.cpu()[pages, :, offsets], before.flip(0), rtol=0, atol=0
                    )

    def test_int8_kv_scale_buffer_info(self):
        pool = self._create_pool(dtype=torch.int8, start=5)
        (device_info,) = pool.get_device_pool_infos()
        info = device_info.buffer_info

        # Check the KV cache and scale layouts.
        info.validate(layer_ids=device_info.layer_ids)
        self.assertEqual(info.buffers.layout, KVBufferLayout.HND)
        self.assertIsNotNone(info.scales)
        self.assertEqual(info.scales.layout, KVScaleLayout.PAGED_PER_TOKEN_HEAD)
        self.assertTrue(has_per_token_kv_scales(pool))
        with self.assertRaises(NotImplementedError):
            pool.get_kv_scale_buf_infos()

        # Verify the scale tensors exposed for each layer.
        for i, layer_id in enumerate(device_info.layer_ids):
            k_scale, v_scale = pool.get_kv_scale_buffer(layer_id)
            self.assertIs(info.scales.k[i], k_scale)
            self.assertIs(info.scales.v[i], v_scale)
            for scale in (k_scale, v_scale):
                self.assertEqual(scale.dtype, torch.float32)
                self.assertEqual(scale.shape, info.buffers.k[i].shape[:-1])

    def test_invalid_configuration_is_rejected(self):
        with envs.SGLANG_USE_HND_KVCACHE.override(True):
            with self.assertRaises(NotImplementedError):
                self._create_pool(layout="nhd")

        with envs.SGLANG_USE_HND_KVCACHE.override(False):
            with self.assertRaises(NotImplementedError):
                self._create_pool()

        with self.assertRaises(NotImplementedError):
            self._create_pool(dtype=torch.float32)

        # Verify that the int8 pool rejects unequal K and V head dimensions.
        with self.assertRaises(NotImplementedError):
            self._create_pool(dtype=torch.int8, v_head_dim=64)


class TestMLUMLATokenToKVPool(CustomTestCase):
    def setUp(self):
        super().setUp()
        torch.manual_seed(0)
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(get_parallel().override(dcp_enabled=False))

    @staticmethod
    def _create_pool(rope_dim=64, dtype=torch.bfloat16, use_dsa=False):
        pool = MLUMLATokenToKVPool(
            size=32,
            page_size=16,
            dtype=dtype,
            kv_lora_rank=512,
            qk_rope_head_dim=rope_dim,
            layer_num=2,
            start_layer=5,
            end_layer=6,
            device="mlu",
            enable_memory_saver=False,
            use_dsa=use_dsa,
        )
        for buf in pool.kv_buffer:
            buf.zero_()
        return pool

    def test_write_and_gather_preserve_slots_and_layers(self):
        """Paged writes and latent gathers agree across overwrites and layer offsets."""
        # Create the pool and input tensors.
        pool = self._create_pool()
        layer = SimpleNamespace(layer_id=5)
        # Out-of-order slots span a page boundary and the last allocated slot.
        loc = torch.tensor([47, 16, 0, 15])
        values = torch.randn(4, 1, 576).to(torch.bfloat16)
        replacement = torch.randn(2, 1, 576)
        overwrite_loc = loc[:2]

        # Compute the expected cache contents on CPU.
        expected = torch.zeros(2, 48, 1, 576, dtype=torch.bfloat16)
        expected[0, loc] = values
        expected[0, overwrite_loc] = replacement.to(torch.bfloat16)
        expected[1, loc] = -values

        # Write and overwrite the cache on MLU.
        mlu_loc = loc.to("mlu")
        pool.set_kv_buffer(layer, mlu_loc, values.to("mlu"), None)
        pool.set_kv_buffer(
            layer, KVWriteLoc(loc=overwrite_loc.to("mlu")), replacement.to("mlu"), None
        )
        pool.set_kv_buffer(
            layer, mlu_loc, (-values).to("mlu"), None, layer_id_override=6
        )

        # Check the full cache and gathered rows against the CPU reference.
        for layer_id in (5, 6):
            torch.testing.assert_close(
                pool.get_key_buffer(layer_id).cpu(),
                expected[layer_id - 5],
                rtol=0,
                atol=0,
            )
            nope, rope = pool.get_mla_kv_buffer(
                layer, mlu_loc, layer_id_override=layer_id
            )
            torch.testing.assert_close(
                torch.cat((nope, rope), dim=-1).cpu(),
                expected[layer_id - 5, loc],
                rtol=0,
                atol=0,
            )

    def test_gather_dtype_and_optional_rope(self):
        """The pool preserves latent/RoPE components when selecting output dtype."""
        layer = SimpleNamespace(layer_id=5)
        loc = torch.tensor([16, 5, 1], device="mlu")[::2]

        for rope_dim in (64, 0):
            with self.subTest(rope_dim=rope_dim):
                # Create the pool and input tensor.
                pool = self._create_pool(rope_dim=rope_dim)
                values = torch.randn(2, 1, 512 + rope_dim).to(torch.bfloat16)

                # Convert the reference values to FP32 on CPU.
                expected = values.float()

                # Gather FP32 outputs using strided slot indices.
                pool.set_kv_buffer(layer, loc.contiguous(), values.to("mlu"), None)
                nope, rope = pool.get_mla_kv_buffer(layer, loc, dst_dtype=torch.float32)

                # Check the latent values and optional RoPE output.
                torch.testing.assert_close(
                    nope.cpu(), expected[..., :512], rtol=0, atol=0
                )
                if rope_dim:
                    torch.testing.assert_close(
                        rope.cpu(), expected[..., 512:], rtol=0, atol=0
                    )
                else:
                    self.assertIsNone(rope)

    def test_int8_gather_reuses_workspace(self):
        layer = SimpleNamespace(layer_id=5)
        loc = torch.tensor([16, 5, 31, 6, 47], device="mlu")[::2]
        slots = loc.contiguous()
        for rope_dim in (0, 64):
            pool = self._create_pool(rope_dim=rope_dim, dtype=torch.int8)
            rows = torch.randn(3, 1, 512 + rope_dim, dtype=torch.bfloat16, device="mlu")
            pool.set_kv_buffer(layer, slots, rows, None)
            workspace, _ = pool.get_dequant_workspace()
            ref_nope, ref_rope = pool.get_mla_kv_buffer(
                layer, slots, dst_dtype=torch.float32
            )
            for dtype in (torch.float16, torch.bfloat16):
                with self.subTest(rope_dim=rope_dim, dtype=dtype):
                    nope, rope = pool.get_mla_kv_buffer(layer, loc, dst_dtype=dtype)

                    # Verify both outputs are contiguous views of the same workspace.
                    self.assertTrue(nope.is_contiguous())
                    self.assertEqual(nope.data_ptr(), workspace.data_ptr())
                    torch.testing.assert_close(nope, ref_nope.to(dtype), rtol=0, atol=0)
                    if rope_dim:
                        self.assertTrue(rope.is_contiguous())
                        self.assertEqual(rope.data_ptr(), nope.data_ptr() + nope.nbytes)
                        torch.testing.assert_close(
                            rope, ref_rope.to(dtype), rtol=0, atol=0
                        )
                    else:
                        self.assertIsNone(rope)

    def test_int8_latent_scale_and_slot_movement(self):
        torch.manual_seed(42)
        layer = SimpleNamespace(layer_id=5)
        for rope_dim in (0, 64):
            with self.subTest(rope_dim=rope_dim):
                pool = self._create_pool(rope_dim=rope_dim, dtype=torch.int8)
                rows = torch.randn(
                    5, 1, 512 + rope_dim, device="mlu", dtype=torch.bfloat16
                )
                loc = torch.tensor([0, 47, 15, 16, 31], device="mlu")
                pool.set_mla_kv_buffer(
                    layer,
                    KVWriteLoc(loc=loc),
                    rows[..., :512],
                    rows[..., 512:] if rope_dim else None,
                    layer_id_override=6,
                )

                # Check that overlapping slot moves preserve KV rows and their scales.
                src_loc, dst_loc = loc[1:4], loc[2:]
                src = (src_loc // pool.page_size, 0, src_loc % pool.page_size)
                dst = (dst_loc // pool.page_size, 0, dst_loc % pool.page_size)
                scale_buffer = pool.get_kv_scale_buffer(6)
                _assert_packed_page(self, pool.kv_buffer[1], scale_buffer)
                expected_scales = scale_buffer[src].cpu()
                pool.move_kv_cache(dst_loc, src_loc)
                scales = scale_buffer[dst].cpu()
                torch.testing.assert_close(scales, expected_scales, rtol=0, atol=0)

                # Verify that the layer override leaves layer 5's scales untouched.
                self.assertEqual(pool.get_kv_scale_buffer(5).count_nonzero().item(), 0)

                latent, rope = pool.get_mla_kv_buffer(
                    layer, dst_loc, dst_dtype=torch.float32, layer_id_override=6
                )
                if rope_dim:
                    latent = torch.cat((latent, rope), dim=-1)
                else:
                    self.assertIsNone(rope)
                expected = rows[1:4].float().cpu()
                stored = pool.kv_buffer[1][dst].cpu().unsqueeze(1)
                dequantized = stored.float() * scales[:, None, None]
                actual = latent.cpu()

                # Verify that dequantization matches the FP32 reference exactly.
                torch.testing.assert_close(actual, dequantized, rtol=0, atol=0)

                # Check that the quantization error stays within tolerance.
                torch.testing.assert_close(actual, expected, atol=2e-2, rtol=1e-3)

                workspace = 32 * (512 + rope_dim) * 2
                self.assertEqual(
                    pool.get_kv_size_bytes(), 2 * 48 * (512 + rope_dim + 4) + workspace
                )

    def test_unsupported_cache_formats_rejected(self):
        """Reject layouts and dtypes the dense BF16 cache writer cannot represent."""
        for dtype, use_dsa in ((torch.float16, False), (torch.bfloat16, True)):
            with self.subTest(dtype=dtype, use_dsa=use_dsa):
                with self.assertRaises(NotImplementedError):
                    self._create_pool(dtype=dtype, use_dsa=use_dsa)


class TestMLUDSAPoolConfigurator(CustomTestCase):
    def test_dense_draft_kv_size(self):
        """Dense drafts have their own KV layout and no DSA indexer."""
        mr = make_model_runner(self, num_layers=4, use_mla_backend=True)
        configure_dsa_model(mr)
        mr.kv_cache_dtype = torch.bfloat16
        mr.kv_cache_dtype_str = "auto"
        mha = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            attention_arch=AttentionArch.MHA,
            get_num_kv_heads=lambda tp: 8 // tp,
            head_dim=128,
            v_head_dim=128,
        )
        mla = SimpleNamespace(
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["DeepseekV2ForCausalLM"]),
            attention_arch=AttentionArch.MLA,
            kv_lora_rank=512,
            qk_rope_head_dim=64,
        )
        with get_parallel().override(attn_tp_size=1, attn_cp_size=1):
            target_bytes = create_memory_pool_configurator(mr)._cell_size
            mr.spec_algorithm.is_eagle.return_value = True
            mr.spec_algorithm.is_none.return_value = False
            mr.draft_attn_tp_size = 2
            for draft, elements_per_layer in (
                (mha, 4 * (128 + 128)),
                (mla, 512 + 64),
            ):
                with self.subTest(arch=draft.attention_arch):
                    mr.draft_runners = (
                        make_draft_runner(mr, num_layers=2, model_config=draft),
                    )
                    self.assertEqual(
                        create_memory_pool_configurator(mr)._cell_size - target_bytes,
                        2 * elements_per_layer * torch.bfloat16.itemsize,
                    )


class TestMLUInt8PoolConfigurator(CustomTestCase):
    def setUp(self):
        super().setUp()
        self.enterContext(get_parallel().override(attn_tp_size=1, attn_cp_size=1))

    def _make_int8_runner(self, **kwargs):
        mr = make_model_runner(self, **kwargs)
        mr.kv_cache_dtype = torch.int8
        mr.kv_cache_dtype_str = "int8"
        return mr

    def test_int8_mha_cell_includes_scales_and_shared_workspace(self):
        mr = self._make_int8_runner(
            num_kv_heads=2, head_dim=128, v_head_dim=128, num_layers=3
        )
        cfg = create_memory_pool_configurator(mr)

        workspace = 2 * (128 + 128) * 2
        self.assertEqual(cfg._cell_size, 3 * 2 * (128 + 128 + 4 + 4) + workspace)

    def test_int8_mla_cell_includes_scales_and_shared_workspace(self):
        mr = self._make_int8_runner(use_mla_backend=True, num_layers=3)
        cfg = create_memory_pool_configurator(mr)

        # One FP32 scale covers both the 512 latent and 64 RoPE elements.
        workspace = (512 + 64) * 2
        self.assertEqual(cfg._cell_size, 3 * (512 + 64 + 4) + workspace)

    def test_int8_target_with_standalone_draft(self):
        """Check uncapped capacity with the draft's own dtype and KV geometry."""
        mr = self._make_int8_runner(
            num_layers=28, num_kv_heads=8, head_dim=128, v_head_dim=128
        )
        mr.spec_algorithm.is_standalone.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_attn_tp_size = 2
        draft_mc = SimpleNamespace(
            attention_arch=AttentionArch.MHA,
            dtype=torch.bfloat16,
            hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"]),
            get_num_kv_heads=lambda tp: 12 // tp,
            head_dim=128,
            v_head_dim=128,
        )

        available = 8 << 30
        target = 28 * 8 * 2 * (128 + 4) + 8 * 2 * 128 * 2
        for dtype, dtype_str, draft in (
            (torch.bfloat16, "bfloat16", 12 * 6 * 2 * 128 * 2),
            (torch.int8, "int8", 12 * 6 * 2 * (128 + 4) + 6 * 2 * 128 * 2),
        ):
            with self.subTest(draft_dtype=dtype_str):
                mr.draft_runners = (
                    make_draft_runner(
                        mr,
                        num_layers=12,
                        model_config=draft_mc,
                        kv_cache_dtype=dtype,
                        kv_cache_dtype_str=dtype_str,
                        use_mla_backend=False,
                    ),
                )
                cfg = create_memory_pool_configurator(mr)
                config = cfg.calculate_pool_sizes(available, page_size=16)
                self.assertEqual(
                    config.max_total_num_tokens,
                    available // (target + draft) // 16 * 16,
                )

    def test_int8_mla_draft_has_its_own_workspace(self):
        """Verify that the one-layer draft gets a full dequantization workspace."""
        mr = self._make_int8_runner(use_mla_backend=True, num_layers=28)
        mr.model_dtype = torch.float16
        mr.spec_algorithm.is_eagle.return_value = True
        mr.spec_algorithm.is_none.return_value = False
        mr.draft_runners = (
            make_draft_runner(
                mr,
                num_layers=1,
                kv_cache_dtype=torch.int8,
                kv_cache_dtype_str="int8",
                use_mla_backend=True,
            ),
        )

        cfg = create_memory_pool_configurator(mr)

        self.assertEqual(cfg._cell_size, (28 + 1) * (576 + 4) + 2 * 576 * 2)


if __name__ == "__main__":
    unittest.main()
