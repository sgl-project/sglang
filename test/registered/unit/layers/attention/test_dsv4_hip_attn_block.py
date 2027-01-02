"""gfx950 DeepSeek-V4 attention block (SGLANG_HIP_DSV4_ATTN_BLOCK) on CPU: which fast paths a
call arms (and the measured cases it must leave stock), how the armed GEMM override reaches
aiter_w8a8_block_fp8_linear, the q_norm hand-off and the compressor's bf16 kv_score dispatch.
The kernels are stubbed; their bit-exactness is test_dsv4_attn_block_hip.py on MI35x."""

import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

import sglang.srt.layers.attention.dsv4.compressor as compressor_mod
import sglang.srt.layers.attention.dsv4.compressor_v2 as compressor_v2
import sglang.srt.layers.attention.dsv4.hip_attn_block as hab
import sglang.srt.layers.quantization.fp8_utils as fp8_utils
from sglang.kernels.ops.gemm import dsv4_attn_blockscale_hip as gemms
from sglang.srt.environ import envs
from sglang.srt.layers.attention.dsv4.compressor import Compressor
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

VERIFY, EXTEND, DECODE = (
    ForwardMode.TARGET_VERIFY,
    ForwardMode.EXTEND,
    ForwardMode.DECODE,
)


def _compressor(ratio, dtype=torch.bfloat16):
    """A real (tiny) Compressor: hidden 4, wkv_gate weight [8, 4] in ``dtype``."""
    coff = 2 if ratio == 4 else 1
    config = SimpleNamespace(hidden_size=4, rms_norm_eps=1e-6, qk_rope_head_dim=2)
    c = Compressor(
        config,
        layer_id=0,
        is_in_indexer=False,
        freqs_cis=None,
        compress_ratio=ratio,
        head_dim=4 // coff,
    )
    c.wkv_gate.weight.data = torch.zeros(8, 4, dtype=dtype)
    return c


def _attn(*, c4=True, local_heads=8, heads=64, fuse=True, e8m0=False):
    comp = _compressor(4 if c4 else 128)
    indexer = SimpleNamespace(compressor=_compressor(4)) if c4 else None
    return SimpleNamespace(
        is_dsv41=False,
        compressor=comp,
        indexer=indexer,
        n_local_heads=local_heads,
        n_heads=heads,
        fuse_wqa_wkv=fuse,
        q_lora_rank=1536,
        _q_lora_quant_e8m0=lambda with_indexer: e8m0,
        wqkv_a=SimpleNamespace(weight=torch.zeros(2048, 16)),
        q_norm=SimpleNamespace(
            weight=torch.ones(1536, dtype=torch.bfloat16), variance_epsilon=1e-6
        ),
    )


def _batch(mode, batch_size=4):
    return SimpleNamespace(forward_mode=mode, batch_size=batch_size)


def _x(rows):
    return torch.zeros(rows, 16, dtype=torch.bfloat16)


class _Gfx950(CustomTestCase):
    def setUp(self):
        self._stack = ExitStack()
        for ctx in (
            patch.object(hab, "_is_gfx950", True),
            patch.object(fp8_utils, "_use_aiter_bpreshuffle_gfx95", True),
            patch.object(compressor_mod, "_use_aiter", True),
            envs.SGLANG_HIP_DSV4_ATTN_BLOCK.override(True),
        ):
            self._stack.enter_context(ctx)
        self.cp = False
        self._stack.enter_context(
            patch("sglang.srt.layers.cp.utils.is_cp_active", lambda fb: self.cp)
        )
        self.addCleanup(self._stack.close)

    def plan(self, attn, rows, mode, batch_size=4, capturing=False):
        with patch.object(torch.cuda, "is_current_stream_capturing", lambda: capturing):
            return hab._make_plan(attn, _x(rows), _batch(mode, batch_size))


class TestPlan(_Gfx950):
    def test_flag_off_or_other_arch_is_a_noop(self):
        attn = _attn()
        with envs.SGLANG_HIP_DSV4_ATTN_BLOCK.override(False):
            with hab.attn_block_scope(attn, _x(28), _batch(VERIFY)):
                self.assertIsNone(hab._ACTIVE)
        with patch.object(hab, "_is_gfx950", False):
            with hab.attn_block_scope(attn, _x(28), _batch(VERIFY)):
                self.assertIsNone(hab._ACTIVE)

    def test_verify_envelope(self):
        tp8_c4, tp8_c128 = _attn(), _attn(c4=False)
        p = self.plan(tp8_c4, 28, VERIFY)
        self.assertIsNotNone(p.q_front)
        self.assertEqual(p.bf16_kv_score, ())
        # q front gap (81-112 rows) and above 256 rows: nothing to arm on a C4 layer
        self.assertIsNone(self.plan(tp8_c4, 96, VERIFY))
        self.assertIsNone(self.plan(tp8_c4, 257, VERIFY))
        # TP8 C4 verify at padded batch 9 / 10 measured slower: stock
        self.assertIsNone(self.plan(tp8_c4, 63, VERIFY, batch_size=9))
        self.assertIsNone(self.plan(tp8_c4, 70, VERIFY, batch_size=10))
        # ... but not under DP attention or on C128 layers
        dep8_c4 = _attn(local_heads=64)
        self.assertIsNotNone(self.plan(dep8_c4, 63, VERIFY, batch_size=9))
        self.assertIsNotNone(self.plan(tp8_c128, 63, VERIFY, batch_size=9))
        # C128: bf16 kv_score up to 160 rows only
        p = self.plan(tp8_c128, 154, VERIFY)
        self.assertEqual(p.bf16_kv_score, (tp8_c128.compressor,))
        self.assertEqual(self.plan(tp8_c128, 200, VERIFY).bf16_kv_score, ())
        # e8m0 q_lora quant (mxscale wq_b) keeps the stock q front
        self.assertIsNone(self.plan(_attn(e8m0=True), 28, VERIFY))
        self.assertIsNone(self.plan(tp8_c4, 28, DECODE))

    def test_prefill_envelope(self):
        c4, c128, dep8_c4 = _attn(), _attn(c4=False), _attn(local_heads=64)
        # wo_b tiles: C128 or CP layers in the two row buckets, eager only
        self.assertTrue(self.plan(c128, 1100, EXTEND).wo_b_tiles)
        self.assertIsNone(self.plan(c128, 1100, EXTEND, capturing=True))
        self.assertIsNone(self.plan(c128, 1500, EXTEND))
        self.assertIsNone(self.plan(c4, 1100, EXTEND))
        # wq_b 16k: DP attention, no CP, 15360-16384 rows
        self.assertTrue(self.plan(dep8_c4, 16384, EXTEND).wq_b_16k)
        self.assertIsNone(self.plan(c4, 16384, EXTEND))
        self.assertIsNone(self.plan(dep8_c4, 15000, EXTEND))
        # CP prefill: bf16 kv_score on both C4 compressors from 2048 rows
        self.cp = True
        p = self.plan(c4, 2048, EXTEND)
        self.assertTrue(p.wo_b_tiles)
        self.assertEqual(p.bf16_kv_score, (c4.compressor, c4.indexer.compressor))
        self.assertIsNone(self.plan(c4, 1600, EXTEND))
        self.assertFalse(self.plan(dep8_c4, 16384, EXTEND).wq_b_16k)
        # a non-bf16 wkv_gate keeps fp32
        c4.indexer.compressor.wkv_gate.weight.data = torch.zeros(8, 4)
        p = self.plan(c4, 4096, EXTEND)
        self.assertEqual(p.bf16_kv_score, (c4.compressor,))


class TestGemmAndQNorm(_Gfx950):
    def test_linear_takes_override_and_falls_back(self):
        stock = Mock(return_value=torch.ones(3, 2048, dtype=torch.bfloat16))
        weight = torch.zeros(2048, 7168)
        x = torch.zeros(3, 7168)
        x_scale = torch.ones(3, 56)
        with (
            patch.object(
                fp8_utils, "gemm_a8w8_blockscale_bpreshuffle", stock, create=True
            ),
            patch.object(fp8_utils, "triton_gemm_a8w8_blockscale", Mock(), create=True),
            patch.object(fp8_utils, "ck_gemm_a8w8_blockscale", Mock(), create=True),
        ):
            mine = torch.full((3, 2048), 2.0, dtype=torch.bfloat16)
            with fp8_utils.bpreshuffle_gemm_override(
                lambda *a: mine, claims=lambda w, r: False
            ):
                out = fp8_utils.aiter_w8a8_block_fp8_linear(
                    x,
                    weight,
                    [128, 128],
                    torch.ones(16, 56),
                    input_scale=x_scale,
                    bpreshuffled=True,
                )
            self.assertTrue(torch.equal(out, mine))
            stock.assert_not_called()
            with fp8_utils.bpreshuffle_gemm_override(
                lambda *a: None, claims=lambda w, r: False
            ):
                out = fp8_utils.aiter_w8a8_block_fp8_linear(
                    x,
                    weight,
                    [128, 128],
                    torch.ones(16, 56),
                    input_scale=x_scale,
                    bpreshuffled=True,
                )
            stock.assert_called_once()
            self.assertIsNone(fp8_utils._bpreshuffle_gemm_override)
            self.assertIsNone(fp8_utils._bpreshuffle_gemm_claims)

    def test_scope_disarms_when_the_body_raises(self):
        """The override and plan are module state: an exception inside the attention
        call must not leave them armed for a later linear outside the block."""
        stock = Mock(return_value=torch.ones(3, 2048, dtype=torch.bfloat16))
        override = Mock(return_value=None)
        claims = Mock(return_value=False)
        attn = _attn()

        def linear():
            return fp8_utils.aiter_w8a8_block_fp8_linear(
                torch.zeros(3, 7168),
                torch.zeros(2048, 7168),
                [128, 128],
                torch.ones(16, 56),
                input_scale=torch.ones(3, 56),
                bpreshuffled=True,
            )

        with (
            patch.object(
                fp8_utils, "gemm_a8w8_blockscale_bpreshuffle", stock, create=True
            ),
            patch.object(fp8_utils, "triton_gemm_a8w8_blockscale", Mock(), create=True),
            patch.object(fp8_utils, "ck_gemm_a8w8_blockscale", Mock(), create=True),
            patch.object(hab, "_gemm_override", override),
            patch.object(hab, "_claims_gemm", claims),
        ):
            with self.assertRaises(RuntimeError):
                with hab.attn_block_scope(attn, _x(28), _batch(VERIFY)):
                    linear()
                    self.assertEqual(override.call_count, 1)
                    raise RuntimeError("attention failed")
            self.assertIsNone(hab._ACTIVE)
            self.assertIsNone(fp8_utils._bpreshuffle_gemm_override)
            self.assertIsNone(fp8_utils._bpreshuffle_gemm_claims)
            stock.reset_mock()
            linear()
        self.assertEqual(override.call_count, 1)
        stock.assert_called_once()

    def test_claims_cover_q_front_and_prefill_tiles_only(self):
        wqkv_a = torch.zeros(2048, 7168)
        qf = hab._QFront(
            weight_ptr=wqkv_a.data_ptr(),
            norm_weight=torch.ones(1536),
            eps=1e-6,
            transpose_scale=True,
        )
        other = torch.zeros(2048, 7168)
        wo_b = torch.zeros(7168, 16384)
        prev = hab._ACTIVE
        try:
            hab._ACTIVE = hab._Plan(rows=64, q_front=qf)
            self.assertTrue(hab._claims_gemm(wqkv_a, 64))
            self.assertFalse(hab._claims_gemm(wqkv_a, 65))
            self.assertFalse(hab._claims_gemm(other, 64))
            hab._ACTIVE = hab._Plan(rows=1100, wo_b_tiles=True)
            self.assertTrue(hab._claims_gemm(wo_b, 1100))
            hab._ACTIVE = hab._Plan(rows=1300, wo_b_tiles=True)
            self.assertFalse(hab._claims_gemm(wo_b, 1300))
            hab._ACTIVE = None
            self.assertFalse(hab._claims_gemm(wqkv_a, 64))
        finally:
            hab._ACTIVE = prev

    def test_q_front_hands_q_norm_only_its_own_q_lora(self):
        attn = _attn()
        rows = 28
        qkv = torch.zeros(rows, 2048, dtype=torch.bfloat16)
        normed = torch.ones(rows, 1536, dtype=torch.bfloat16)
        q8, scales = torch.zeros(rows, 1536), torch.ones(rows, 12)
        partials = torch.zeros(4, rows, 2048)
        xq = torch.zeros(rows, 7168)
        f32 = torch.ones(1)
        with (
            patch.object(gemms, "wqkv_a_split_k_partials", return_value=partials),
            patch(
                "sglang.kernels.ops.attention.dsv4.q_front_fused_hip."
                "fused_qkv_a_reduce_q_norm_quant",
                return_value=(qkv, normed, q8, scales),
            ),
            patch.object(
                fp8_utils, "view_aiter_fused_rms_transposed_fp8_scale", lambda s: s
            ),
            hab.attn_block_scope(attn, _x(rows), _batch(VERIFY)),
        ):
            # another weight / row count / dtype: stock GEMM
            self.assertIsNone(
                hab._gemm_override(
                    xq, torch.zeros(2048, 7168), f32, f32, torch.bfloat16
                )
            )
            self.assertIsNone(
                hab._gemm_override(xq, attn.wqkv_a.weight, f32, f32, torch.float16)
            )
            out = hab._gemm_override(xq, attn.wqkv_a.weight, f32, f32, torch.bfloat16)
            self.assertIs(out, qkv)
            weight, eps = attn.q_norm.weight, attn.q_norm.variance_epsilon
            # a different tensor than the qkv_a q_lora view gets nothing (and drops the stash)
            self.assertIsNone(hab.take_q_norm_quant(normed, weight, eps))
            self.assertIsNone(hab.take_q_norm_quant(qkv[:, :1536], weight, eps))
            hab._gemm_override(xq, attn.wqkv_a.weight, f32, f32, torch.bfloat16)
            self.assertIsNone(hab.take_q_norm_quant(qkv[:, :1536], normed[0], eps))
            hab._gemm_override(xq, attn.wqkv_a.weight, f32, f32, torch.bfloat16)
            (got8, got_s), got_normed = hab.take_q_norm_quant(
                qkv[:, :1536], weight, eps
            )
            self.assertIs(got8, q8)
            self.assertIs(got_s, scales)
            self.assertIs(got_normed, normed)
        self.assertIsNone(hab._ACTIVE)
        self.assertIsNone(hab.take_q_norm_quant(qkv[:, :1536], weight, eps))

    def test_q_front_non_pow2_split_falls_back(self):
        attn = _attn()
        xq, f32 = torch.zeros(28, 7168), torch.ones(1)
        with (
            patch.object(
                gemms, "wqkv_a_split_k_partials", return_value=torch.zeros(3, 28, 2048)
            ),
            hab.attn_block_scope(attn, _x(28), _batch(VERIFY)),
        ):
            self.assertIsNone(
                hab._gemm_override(xq, attn.wqkv_a.weight, f32, f32, torch.bfloat16)
            )


class TestCompressorBf16KvScore(_Gfx950):
    def test_wkv_gate_keeps_bf16_only_when_asked(self):
        c = _compressor(128)
        mm = Mock(return_value=torch.ones(2, 8, dtype=torch.bfloat16))
        with patch.object(compressor_mod, "tgemm", SimpleNamespace(mm=mm), create=True):
            x = torch.zeros(2, 4, dtype=torch.bfloat16)
            self.assertEqual(c._compute_wkv_gate(x).dtype, torch.float32)
            self.assertEqual(
                c._compute_wkv_gate(x, keep_bf16=True).dtype, torch.bfloat16
            )

    def test_compress_dispatch(self):
        backend = SimpleNamespace(_get_paged_compress_metadata=lambda r: "plan")
        stock = Mock(return_value=torch.zeros(1, 512))
        bf16in = Mock(return_value=torch.zeros(1, 512))

        def run(kv_dtype, flag, buffer_dtype=torch.float32):
            stock.reset_mock()
            bf16in.reset_mock()
            compressor_v2.CompressorBackendMixin._forward_compress_all_in_one(
                backend,
                kv_score_buffer=torch.zeros(2, 128, 1024, dtype=buffer_dtype),
                kv_score_input=torch.zeros(3, 1024, dtype=kv_dtype),
                ape=torch.zeros(128, 512),
                head_dim=512,
                norm=SimpleNamespace(weight=None, variance_epsilon=1e-6),
                freqs_cis_cache=None,
                kv_cache=None,
                is_indexer=False,
                rotate=False,
                compress_ratio=128,
                page_size=1,
                out_loc=None,
                bf16_kv_score=flag,
            )
            return stock.call_args, bf16in.call_args

        with (
            patch.object(compressor_v2, "compress_forward", stock),
            patch.object(compressor_v2, "compress_forward_bf16in", bf16in),
            patch.object(compressor_v2, "compress_norm_rope_store", Mock()),
            patch.object(compressor_v2, "_use_online_compress", lambda r: False),
        ):
            s, b = run(torch.bfloat16, True)
            self.assertIsNone(s)
            self.assertEqual(b.kwargs["kv_score_input"].dtype, torch.bfloat16)
            # a consumer the bf16 kernel does not serve gets the stock fp32 input
            s, b = run(torch.bfloat16, True, buffer_dtype=torch.bfloat16)
            self.assertIsNone(b)
            self.assertEqual(s.kwargs["kv_score_input"].dtype, torch.float32)
            # the GEMM kept fp32 although bf16 was asked for (no aiter): stock
            for flag in (True, False):
                s, b = run(torch.float32, flag)
                self.assertIsNone(b)
                self.assertEqual(s.kwargs["kv_score_input"].dtype, torch.float32)


if __name__ == "__main__":
    unittest.main()
