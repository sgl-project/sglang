"""SWA ring and MXFP8 layout checks for the DSpark commit integration."""

import sys
import unittest
from functools import partial
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.hf_transformers  # noqa: F401
from sglang.test.ascend.test_ascend_utils import maybe_stub_modules
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import CustomTestCase

register_npu_ci(est_time=3, suite="extra-a-test-npu")

maybe_stub_modules("torch_npu", "sgl_kernel_npu")

# Initialize quantization before importing the concrete NPU methods.
import sglang.srt.layers.quantization  # noqa: E402, F401
from sglang.srt.hardware_backend.npu.dsv4 import (  # noqa: E402
    dsv4_memory_pool as commit_mod,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_kv_layout import (  # noqa: E402
    NPUDSV4KVLayout,
)
from sglang.srt.hardware_backend.npu.dsv4.dsv4_rope import Dsv4NpuRoPE  # noqa: E402
from sglang.srt.hardware_backend.npu.quantization.linear_method_npu import (  # noqa: E402
    NPUMXFP8LinearMethod,
    npu_w8a8_mxfp8_linear,
)


def _attention_inputs(width=128):
    attentions, weights, scales, gammas = [], [], [], []
    theta = torch.arange(8 * 32, dtype=torch.float32).reshape(8, 32) / 31
    freqs = torch.polar(torch.ones_like(theta), theta)
    for stage in range(3):
        weight = torch.zeros(512, width)
        rows = torch.arange(512)
        weight[rows, (rows * 7 + stage) % width] = 1
        weight = weight.to(torch.float8_e4m3fn)
        scale = torch.full((512, width // 64, 2), 127 + stage, dtype=torch.uint8)
        gamma = torch.ones(512, dtype=torch.bfloat16)
        gamma[stage * 64 : (stage + 1) * 64] = 0
        attentions.append(
            SimpleNamespace(
                layer_id=stage + 3,
                head_dim=512,
                rope_head_dim=64,
                eps=1e-6,
                freqs_cis=freqs,
                wkv=SimpleNamespace(
                    weight=weight.t(),
                    weight_scale_inv=scale.transpose(0, 1),
                    bias=None,
                    quant_method=NPUMXFP8LinearMethod(),
                ),
                kv_norm=SimpleNamespace(weight=gamma),
            )
        )
        weights.append(weight)
        scales.append(scale)
        gammas.append(gamma)
    return attentions, weights, scales, gammas


def _pool(device, row_bytes=608, size=16, pages=2):
    buffers = [
        torch.full(
            (pages, 16, 1, row_bytes), 0x55, dtype=torch.uint8, device=device
        ).view(torch.float8_e4m3fn)
        for _ in range(3)
    ]
    pool = SimpleNamespace(
        swa_req_ring_size=16,
        request_window=None,
        swa_kv_pool=SimpleNamespace(size=size, layout=NPUDSV4KVLayout.V4_FP8),
        qk_nope_head_dim=448,
        qk_rope_head_dim=64,
        get_swa_raw_buffer=lambda layer_id: buffers[layer_id - 3],
    )
    return pool, buffers


class TestNPUDSparkCommitKV(CustomTestCase):
    def test_uses_npu_mxfp8_requires_block_quant_for_fp8_dispatch(self):
        """Per-tensor FP8 must not enable a model-wide derived-weight guard."""
        linear = SimpleNamespace(bias=None, quant_method=NPUMXFP8LinearMethod())
        self.assertTrue(commit_mod._uses_npu_mxfp8(linear))
        linear.quant_method = SimpleNamespace(
            w8a8_block_fp8_linear=npu_w8a8_mxfp8_linear
        )
        self.assertFalse(commit_mod._uses_npu_mxfp8(linear))
        linear.quant_method.block_quant = False
        self.assertFalse(commit_mod._uses_npu_mxfp8(linear))
        linear.quant_method.block_quant = True
        self.assertTrue(commit_mod._uses_npu_mxfp8(linear))
        linear.quant_method = SimpleNamespace()
        self.assertFalse(commit_mod._uses_npu_mxfp8(linear))
        linear.scheme = SimpleNamespace(kernel=NPUMXFP8LinearMethod())
        self.assertTrue(commit_mod._uses_npu_mxfp8(linear))
        linear.bias = torch.zeros(512)
        self.assertFalse(commit_mod._uses_npu_mxfp8(linear))

    def test_old_wheel_and_other_architectures_fall_back(self):
        attns, *_ = _attention_inputs()
        with patch.object(commit_mod, "is_npu_arch35", return_value=False):
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))
        with (
            patch.object(commit_mod, "is_npu_arch35", return_value=True),
            patch.dict(sys.modules, {"sgl_kernel_npu.operators.speculative": None}),
        ):
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))

    def test_maybe_create_requires_608_byte_mxfp8_commit(self):
        """Unsupported operators, CANN layouts and stage parameters stay unfused."""
        from sgl_kernel_npu.operators import mem_cache

        attns, *_ = _attention_inputs()
        row_bytes = 608
        operator = Mock()
        speculative = SimpleNamespace(dspark_commit_kv=operator)
        with (
            patch.object(commit_mod, "is_npu_arch35", return_value=True),
            patch.object(
                commit_mod, "is_npu_op_supported", return_value=True
            ) as supported,
            patch.dict(
                sys.modules, {"sgl_kernel_npu.operators.speculative": speculative}
            ),
            patch.object(
                mem_cache,
                "get_npu_kv_quant_path",
                return_value=SimpleNamespace(packed_dim=lambda *_: row_bytes),
            ),
        ):
            helper = commit_mod.NPUDSparkCommitKV.maybe_create(attns)
            self.assertIsInstance(helper, commit_mod.NPUDSparkCommitKV)
            self.assertIsNone(helper.packed_weights)
            supported.return_value = False
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))
            supported.return_value = True
            row_bytes = 640
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))
            row_bytes = 608
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns[:2]))
            attns[1].eps *= 2
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))
            attns[1].eps = attns[0].eps
            attns[1].wkv.quant_method = SimpleNamespace(
                block_quant=False, w8a8_block_fp8_linear=npu_w8a8_mxfp8_linear
            )
            self.assertIsNone(commit_mod.NPUDSparkCommitKV.maybe_create(attns))

    def test_stack_preserves_checkpoint_bytes_and_stage_order(self):
        attns, weights, scales, gammas = _attention_inputs()
        helper = commit_mod.NPUDSparkCommitKV(attns, Mock())
        weight, scale, gamma = helper._stack_weights(128, torch.device("cpu"))
        self.assertTrue(weight.is_contiguous())
        self.assertTrue(scale.is_contiguous())
        self.assertTrue(
            torch.equal(
                weight.view(torch.uint8),
                torch.cat([w.view(torch.uint8) for w in weights]),
            )
        )
        self.assertTrue(torch.equal(scale, torch.cat(scales)))
        self.assertTrue(torch.equal(gamma, torch.stack(gammas)))
        attns[1].wkv.weight_scale_inv = torch.ones(2, 512, dtype=torch.float32)
        self.assertIsNone(helper._stack_weights(128, torch.device("cpu")))

    def test_ring_views_use_first_padding_row_without_copying(self):
        attns, *_ = _attention_inputs()
        helper = commit_mod.NPUDSparkCommitKV(attns, Mock())
        pool, buffers = _pool("cpu")
        views = helper._ring_views(pool, torch.device("cpu"))
        for view, original in zip(views, buffers):
            self.assertEqual(view.shape, (17, 608))
            self.assertEqual(view.data_ptr(), original.data_ptr())
            view[16, 0] = 0
            physical = original.view(torch.uint8).view(-1, 608)
            self.assertEqual(physical[16, 0].item(), 0)
            self.assertEqual(physical[17, 0].item(), 0x55)
        pool.layer_shard_enabled = True
        self.assertIsNone(helper._ring_views(pool, torch.device("cpu")))
        pool.layer_shard_enabled = False
        pool.swa_req_ring_size = None
        self.assertIsNone(helper._ring_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu", row_bytes=640)
        self.assertIsNone(helper._ring_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu", pages=1)
        self.assertIsNone(helper._ring_views(pool, torch.device("cpu")))
        pool, _ = _pool("cpu")
        pool.swa_kv_pool.layout = NPUDSV4KVLayout.V41_SWA_FP8
        self.assertIsNone(helper._ring_views(pool, torch.device("cpu")))

    def test_try_commit_reuses_weights_and_warmed_bf16_rope(self):
        """Graph capture must use initialized static tables and the current positions."""
        attns, weights, scales, gammas = _attention_inputs()
        shared = attns[0].freqs_cis
        attns[2].freqs_cis = shared.conj().clone()
        pool, buffers = _pool("cpu")
        x = torch.ones(2, 128, dtype=torch.bfloat16)
        slots = torch.tensor([2, 5])
        capturing = False

        # Probe the public operator boundary by writing the gathered coefficients
        # into the actual ring views. The kernel's math is tested in sgl-kernel-npu.
        def write_coefficients(
            x, weight, weight_scale, gamma, cos, sin, slots, *, caches, eps
        ):
            for stage, cache in enumerate(caches):
                cache[slots, :128] = cos[stage].view(torch.uint8)
                cache[slots, 128:256] = sin[stage].view(torch.uint8)

        helper = commit_mod.NPUDSparkCommitKV(attns, write_coefficients)
        # CPU tensors still perform every pack, gather and ring update; only the
        # device boundary reports NPU and the stream state is simulated.
        with (
            patch.object(torch.Tensor, "is_npu", True, create=True),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: capturing),
                create=True,
            ),
            patch.object(
                Dsv4NpuRoPE,
                "get_cos_sin",
                autospec=True,
                side_effect=Dsv4NpuRoPE.get_cos_sin,
            ) as gather,
        ):
            for step, positions in enumerate(
                (torch.tensor([1, 4]), torch.tensor([3, 6]))
            ):
                capturing = step == 1
                self.assertTrue(helper.try_commit(x, slots, positions, pool))
                if step == 0:
                    packed = helper.packed_weights
                    weight, weight_scale, gamma = packed
                    self.assertTrue(
                        torch.equal(
                            weight.view(torch.uint8),
                            torch.cat([w.view(torch.uint8) for w in weights]),
                        )
                    )
                    self.assertTrue(torch.equal(weight_scale, torch.cat(scales)))
                    self.assertTrue(torch.equal(gamma, torch.stack(gammas)))
                    for freqs in (shared, attns[2].freqs_cis):
                        Dsv4NpuRoPE.for_freqs(freqs).ensure_tables(
                            torch.bfloat16, allow_build=False
                        )
                else:
                    self.assertIs(helper.packed_weights, packed)
                self.assertEqual(gather.call_count, 2 * (step + 1))
                for attn, buf in zip(attns, buffers):
                    rows = buf.view(torch.uint8).view(-1, 608)
                    coeffs = attn.freqs_cis.index_select(0, positions)
                    cos = coeffs.real.repeat_interleave(2, dim=-1).bfloat16()
                    sin = coeffs.imag.repeat_interleave(2, dim=-1).bfloat16()
                    self.assertTrue(
                        torch.equal(rows[slots, :128], cos.view(torch.uint8))
                    )
                    self.assertTrue(
                        torch.equal(rows[slots, 128:256], sin.view(torch.uint8))
                    )
                    self.assertTrue(torch.all(rows[slots, 256:] == 0x55))
                    self.assertTrue(torch.all(rows[0] == 0x55))

            attns[2].freqs_cis = torch.ones_like(shared)
            # The new table cannot be built during capture.
            self.assertFalse(helper.try_commit(x, slots, positions, pool))
            capturing = False
            self.assertTrue(helper.try_commit(x, slots, positions, pool))
            self.assertIs(helper.packed_weights, packed)
            rows = buffers[2].view(torch.uint8).view(-1, 608)
            self.assertTrue(torch.all(rows[slots, 128:256] == 0))

    def test_empty_and_unwarmed_commit_after_invalidation(self):
        """Empty commits do not allocate, and invalidated weights must repack outside capture."""
        attns, *_ = _attention_inputs()
        pool, buffers = _pool("cpu")
        operator = Mock()
        helper = commit_mod.NPUDSparkCommitKV(attns, operator)
        x = torch.ones(1, 128, dtype=torch.bfloat16)
        indices = torch.tensor([0])
        capturing = True
        with (
            patch.object(torch.Tensor, "is_npu", True, create=True),
            patch.object(
                torch,
                "npu",
                SimpleNamespace(is_current_stream_capturing=lambda: capturing),
                create=True,
            ),
        ):
            self.assertTrue(helper.try_commit(x[:0], indices[:0], indices[:0], pool))
            self.assertFalse(helper.try_commit(x, indices, indices, pool))
            self.assertIsNone(helper.packed_weights)
            operator.assert_not_called()
            self.assertTrue(
                all(torch.all(buf.view(torch.uint8) == 0x55) for buf in buffers)
            )

            capturing = False
            self.assertTrue(helper.try_commit(x, indices, indices, pool))
            old_weights = helper.packed_weights[0]
            helper.invalidate_weights()
            attns[0].wkv.weight = torch.zeros((512, 128), dtype=torch.float8_e4m3fn).t()
            capturing = True
            self.assertFalse(helper.try_commit(x, indices, indices, pool))
            self.assertIsNone(helper.packed_weights)
            capturing = False
            self.assertTrue(helper.try_commit(x, indices, indices, pool))
            weight = helper.packed_weights[0]
            self.assertIsNot(weight, old_weights)
            self.assertTrue(torch.all(weight[:512].view(torch.uint8) == 0))
            self.assertTrue(
                torch.equal(
                    weight[512:].view(torch.uint8), old_weights[512:].view(torch.uint8)
                )
            )

    def test_model_entrypoint_commits_selected_rows(self):
        """Only ring commits may bypass the existing projection and store path."""
        from sglang.srt.models import deepseek_v4_dspark as model_mod

        x = torch.tensor([[1.0], [2.0]])
        slots = torch.tensor([0, 2])
        positions = torch.tensor([4, 5])
        linears = [0, 1, 2]
        expected = torch.tensor([[6.0, 0, 9, 0], [7, 0, 10, 0], [8, 0, 11, 0]])

        # CPU stand-ins for the shared projection, stage projections and cache
        # writes make both paths observable without the optional NPU operator.
        def prepare(main_hidden):
            return main_hidden * 2, linears, False

        def project(main_x, wkv_linears, pool, use_low_latency):
            return torch.stack([main_x[:, 0] + stage for stage in wkv_linears])

        def store(*, kvs, swa_loc, positions, pool):
            pool.cache[:, swa_loc] = kvs + positions

        for ring_size, fused in ((16, True), (16, False), (None, True)):
            with self.subTest(ring_size=ring_size, fused=fused):
                pool = SimpleNamespace(
                    swa_req_ring_size=ring_size, cache=torch.zeros(3, 4)
                )

                def try_commit(main_x, swa_loc, positions, pool):
                    if pool.swa_req_ring_size is None:
                        raise AssertionError("Fused commit received paged SWA")
                    if fused:
                        store(
                            kvs=project(main_x, linears, pool, False),
                            swa_loc=swa_loc,
                            positions=positions,
                            pool=pool,
                        )
                    return fused

                model = SimpleNamespace(
                    _npu_fused_commit_kv=SimpleNamespace(
                        try_commit=Mock(side_effect=try_commit)
                    ),
                    _prepare_commit_kv_input=Mock(side_effect=prepare),
                    _project_prepared_commit_kv=Mock(side_effect=project),
                    store_commit_kv=Mock(side_effect=store),
                )
                model.project_commit_kv = partial(
                    model_mod.DeepseekV4ForCausalLMDSpark.project_commit_kv, model
                )
                with patch.object(
                    model_mod, "is_unified_kv_triton", return_value=False
                ):
                    model_mod.DeepseekV4ForCausalLMDSpark.write_target_hidden_kv(
                        model,
                        main_hidden=x,
                        swa_loc=slots,
                        positions=positions,
                        pool=pool,
                    )
                self.assertTrue(torch.equal(pool.cache, expected))
                model._prepare_commit_kv_input.assert_called_once_with(x)
                if ring_size is None:
                    model._npu_fused_commit_kv.try_commit.assert_not_called()
                else:
                    model._npu_fused_commit_kv.try_commit.assert_called_once()
                if ring_size is not None and fused:
                    model._project_prepared_commit_kv.assert_not_called()
                    model.store_commit_kv.assert_not_called()
                else:
                    model._project_prepared_commit_kv.assert_called_once()
                    model.store_commit_kv.assert_called_once()


if __name__ == "__main__":
    unittest.main()
