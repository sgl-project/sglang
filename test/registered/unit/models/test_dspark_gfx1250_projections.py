import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, Mock, patch

import torch

from sglang.kernels.ops.quantization import fp8_kernel
from sglang.srt.models.deepseek_common.amd import (
    dspark_output,
    dspark_projections,
    dspark_shared,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _batch(bs=2, verify=True, dspark=True):
    return SimpleNamespace(
        batch_size=bs,
        forward_mode=SimpleNamespace(is_target_verify=lambda: verify),
        spec_algorithm=SimpleNamespace(is_dspark=lambda: dspark),
    )


def _flags(sp=False, scattered=False):
    return SimpleNamespace(sp_active=sp, attn_input_scattered=scattered)


class TestDSparkGfx1250Projections(unittest.TestCase):
    def test_gfx1250_stock_block32_quantizer_keeps_fp32_scales(self):
        x = torch.empty(10, 64, dtype=torch.bfloat16)
        q = torch.empty_like(x, dtype=fp8_kernel.fp8_dtype)
        s = torch.empty(10, 2, dtype=torch.float32)
        jit = Mock()
        triton_kernel = MagicMock()
        with (
            patch.object(fp8_kernel, "_is_musa", False),
            patch.object(fp8_kernel, "_is_hip", True),
            patch.object(fp8_kernel, "is_gfx1250_supported", return_value=True) as gfx,
            patch.object(fp8_kernel, "per_token_group_quant", jit, create=True),
            patch.object(fp8_kernel, "_per_token_group_quant_8bit", triton_kernel),
        ):
            kwargs = dict(scale_ue8m0=True, fuse_silu_and_mul=False, masked_m=None)
            fp8_kernel._run_per_token_group_quant_8bit_kernel(
                x, q, s, 32, 1e-10, **kwargs
            )
            jit.assert_not_called()
            triton_kernel.__getitem__.assert_called_once_with((20,))
            launch = triton_kernel.__getitem__.return_value.call_args
            self.assertIs(launch.args[2], s)
            self.assertTrue(launch.kwargs["SCALE_UE8M0"])
            gfx.return_value = False
            fp8_kernel._run_per_token_group_quant_8bit_kernel(
                x, q, s, 32, 1e-10, **kwargs
            )
            jit.assert_called_once_with(x, q, s, 32, **kwargs)
            self.assertEqual(triton_kernel.__getitem__.call_count, 1)

    def test_batch_rows_and_scope(self):
        rows = dspark_projections.eligible_rows
        with patch.object(dspark_projections, "get_forward", return_value=_flags()):
            self.assertTrue(rows(_batch(), 10))
            self.assertFalse(rows(_batch(), 9))
            self.assertFalse(rows(_batch(verify=False), 10))
            self.assertFalse(rows(_batch(dspark=False), 10))
            self.assertFalse(rows(_batch(bs=0), 0))
            self.assertFalse(rows(_batch(bs=65), 325))
        for flags in (_flags(sp=True), _flags(scattered=True)):
            with patch.object(dspark_projections, "get_forward", return_value=flags):
                self.assertFalse(rows(_batch(), 10))

    def test_exact_scale_encoding(self):
        scale = torch.tensor([2.0**-126, 0.125, 1, 2, 2.0**127])
        self.assertEqual(
            dspark_projections.encode_scale(scale).tolist(), [1, 124, 127, 128, 254]
        )
        for value in (0.0, -2.0, 0.75, float("inf"), float("nan")):
            with self.subTest(value=value):
                self.assertIsNone(
                    dspark_projections.encode_scale(torch.tensor([value]))
                )

    def test_rejects_non_native_and_invalid_tiles(self):
        bad_backend = {"libtype": "ck", "kernelId": 0}
        tuned = {"libtype": "flydsl", "kernelId": "bmm", "kernelName": "tuned"}
        tile = dict(
            split_k=1, cluster_m=1, cluster_n=1, tile_n=64, tile_k=128, num_buffers=2
        )
        lookups = {5: tuned, 10: bad_backend, 15: tuned}
        pick = Mock(return_value="heuristic")
        parse = Mock(
            side_effect=[tile, dict(tile, split_k=2), tile, dict(tile, num_buffers=5)]
        )
        rows = dspark_projections.supported_rows(
            128, 512, lambda m, *_: lookups.get(m), pick, parse, max_batch=5
        )
        self.assertEqual(rows, {5, 20})
        self.assertEqual(pick.call_count, 2)

    def test_qkv_wrong_input_has_no_launch(self):
        ops = Mock()
        attn = SimpleNamespace(
            _draft_wqkv_a_weight=SimpleNamespace(device=torch.device("cpu")),
            n_local_heads=16,
            attn_tp_size=4,
        )
        dispatch = dspark_projections.DraftQkv(ops, frozenset({10}))
        with patch.object(dspark_projections, "get_forward", return_value=_flags()):
            self.assertIsNone(
                dispatch.project(
                    attn, torch.empty(10, 5120), torch.arange(10), _batch()
                )
            )
        ops.run.assert_not_called()

    def test_qkv_projects_bf16_and_passes_through_raw_kv(self):
        x = torch.empty(10, 5120, dtype=torch.bfloat16)
        qkv = torch.empty(10, 1792, dtype=torch.bfloat16)
        q = torch.empty(10, 8192, dtype=torch.bfloat16)
        attn = SimpleNamespace(
            _draft_wqkv_a_weight=x,
            _draft_wqkv_a_scale=object(),
            _draft_wq_b_weight=object(),
            _draft_wq_b_scale=object(),
            n_local_heads=16,
            attn_tp_size=4,
            q_norm=SimpleNamespace(weight=object(), variance_epsilon=1e-6),
        )
        ops = Mock()
        ops.run.side_effect = [qkv, q]
        kernel = MagicMock()
        dispatch = dspark_projections.DraftQkv(ops, frozenset({10}))
        with (
            patch.object(dspark_projections, "get_forward", return_value=_flags()),
            patch.object(dspark_projections, "matrix_is", return_value=True),
            patch.object(dspark_projections, "_norm_quant_q_copy_kv", kernel),
            patch.object(
                dspark_projections, "quantize_bf16", return_value=("input_fp8", "scale")
            ) as quant,
        ):
            new_q, raw_kv = dispatch.project(attn, x, torch.arange(10), _batch())
        quant.assert_called_once_with(x)
        self.assertIs(new_q, q)
        self.assertIs(kernel.__getitem__.return_value.call_args.args[4], raw_kv)
        self.assertEqual(raw_kv.shape, (10, 512))
        self.assertEqual(raw_kv.dtype, torch.bfloat16)

    def test_missing_aiter_does_not_prepare(self):
        resolve = dspark_projections.resolve_native_group32
        resolve.cache_clear()
        try:
            with patch.dict(sys.modules, {"aiter": None}):
                self.assertIsNone(resolve())
        finally:
            resolve.cache_clear()

    def test_wo_a_keeps_local_copy_and_original_stream(self):
        layer = SimpleNamespace(
            is_dsv41=True,
            attn_tp_size=4,
            attn_tp_rank=2,
            n_local_groups=2,
            n_local_heads=16,
            head_dim=512,
            rope_head_dim=64,
            o_lora_rank=1024,
            compress_ratio=0,
        )
        # Scale shard only. The already-loaded BF16 weight stays on the stock path.
        original = (
            torch.arange(256, dtype=torch.uint8)
            .reshape(256, 1)
            .expand(256, 128)
            .clone()
        )
        key = "mtp.0.attn.wo_a.scale"
        pieces = {}
        untouched = list(
            dspark_output.retain_wo_a(
                [SimpleNamespace(self_attn=layer)], [(key, original)], pieces
            )
        )
        self.assertEqual(untouched[0][0], key)
        self.assertIs(untouched[0][1], original)
        torch.testing.assert_close(pieces[0, "scale"], original[128:192])
        original.zero_()
        self.assertEqual(pieces[0, "scale"][0, 0].item(), 128)

    def test_wo_b_keeps_stock_operand_path(self):
        layer = SimpleNamespace(_draft_wo_b_weight=object(), _draft_wo_b_scale=object())
        fallback, ops = Mock(), Mock()
        bf16 = torch.empty(10, 2048, dtype=torch.bfloat16)
        self.assertIs(
            dspark_output._apply_wo_b(layer, bf16, fallback=fallback, ops=ops),
            fallback.return_value,
        )
        fallback.assert_called_once_with(layer, bf16, bias=None)
        ops.run.assert_not_called()
        wrapped = dspark_output._DraftWoBInput(bf16)
        with patch.object(dspark_output, "quantize_bf16", return_value=("q", "scale")):
            self.assertIs(
                dspark_output._apply_wo_b(layer, wrapped, fallback=fallback, ops=ops),
                ops.run.return_value,
            )
        ops.run.assert_called_once_with(
            "q", "scale", layer._draft_wo_b_weight, layer._draft_wo_b_scale
        )

    def test_shared_local_matmul_scope_restores_fallback(self):
        x = torch.empty(10, 576, dtype=torch.bfloat16)
        layer = SimpleNamespace(_draft_shared_weight=x, _draft_shared_scale=object())
        fallback, ops = Mock(), Mock()

        def apply(value):
            return dspark_shared._apply(
                layer, value, fallback=fallback, ops=ops, k=576, allowed={10}
            )

        self.assertIs(apply(x), fallback.return_value)
        with (
            patch.object(dspark_projections, "get_forward", return_value=_flags()),
            patch.object(dspark_shared, "get_forward", return_value=_flags()),
            patch.object(dspark_shared, "matrix_is", side_effect=lambda t, *_: t is x),
            patch.object(dspark_shared, "quantize_bf16", return_value=("q", "scale")),
        ):
            with self.assertRaisesRegex(RuntimeError, "test scope"):
                with dspark_shared.shared_scope(x, _batch()):
                    self.assertIs(apply(x), ops.run.return_value)
                    self.assertIs(apply((x, None)), fallback.return_value)
                    with dspark_shared.shared_scope(x, _batch(verify=False)):
                        self.assertIs(apply(x), fallback.return_value)
                    self.assertIs(apply(x), ops.run.return_value)
                    raise RuntimeError("test scope")
            self.assertIs(apply(x), fallback.return_value)
        self.assertEqual(ops.run.call_count, 2)


if __name__ == "__main__":
    unittest.main()
