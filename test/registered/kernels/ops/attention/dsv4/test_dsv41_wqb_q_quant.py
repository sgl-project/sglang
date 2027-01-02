"""DeepSeek-V4.1 decode: wq_b's GEMM epilogue ropes and MXFP8-quantizes the query
(SGLANG_HIP_DSV41_WQB_Q_QUANT, deepseek_v4_hip.wq_b_q_quant), on gfx950.

* wq_b_q_quant's (q8, q_scale) is bit for bit the stock chain it replaces (the bf16
  wq_b GEMM, the in-place query RoPE of the K store launch, the per-32 ue8m0 fp8
  quantization of the attention), and so are the SWA cache rows the K store then writes
  without q. Row counts cover the three tile choices (<= 64, <= 96, above) and the
  MIN/MAX token bounds; outside them, and for any other mode, operand, dtype or switch
  value, it returns None and the old chain runs.
* With an AITER that lacks gemm_a8w8_mxfp8_rope_quant_gfx950, wq_b_q_quant and
  compute_q_b keep the old chain.
* _dense_to_csr_kernel (a row that fits one block issues its index loads with its length
  loads) gives the CSR of its definition at several widths and row counts, and
  _zero_indptr is an all-zero indptr that the window-only layers share.

Skipped off gfx950; the epilogue cases are skipped where AITER has no
gemm_a8w8_mxfp8_rope_quant_gfx950.

Run with ``python test_dsv41_wqb_q_quant.py``.
"""

import builtins
import contextlib
import types
import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=180, stage="base-b", runner_config="1-gpu-small-amd-mi35x")

_GFX95 = is_hip() and is_gfx95_supported()
_OP_MODULE = "aiter.ops.flydsl.mxscale_preshuffle_kernels"
_OP_NAME = "gemm_a8w8_mxfp8_rope_quant_gfx950"


def _aiter_has_epilogue() -> bool:
    if not _GFX95:
        return False
    try:
        from aiter.ops.flydsl.mxscale_preshuffle_kernels import (  # noqa: F401
            gemm_a8w8_mxfp8_rope_quant_gfx950,
        )

        return True
    except ImportError:
        return False


_HAS_OP = _aiter_has_epilogue()

DEVICE = "cuda"
SEED = 20261213
PAGE, REC = (
    256,
    528,
)  # the V4.1 interleaved SWA cache: 256 slots a page, 528 bytes a slot
HEAD_DIM = 512
HEADS = 64
N_WQ_B, K_WQ_B = HEADS * HEAD_DIM, 1280  # wq_b: [32768, 1280]
MAX_POS = 163840
CACHE_SLOTS = 4096


class _Fixture:
    """A stub attention layer whose wq_b is aiter's preshuffled MXFP8 [32768, 1280]
    layer (random weights: both arms read the same bytes as one preshuffled layout),
    and the stock chain the epilogue replaces."""

    def __init__(self):
        from sglang.kernels.ops.attention.dsv4.kv_layout import KVLayout
        from sglang.kernels.ops.attention.dsv4.norm_rope import (
            fused_k_norm_rope_flashmla,
        )
        from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
            Mxfp8Activation,
            fp8_grid_quantize,
        )
        from sglang.srt.model_executor.forward_mode import ForwardMode

        self.layout = KVLayout.V41_NEW
        self.k_store = fused_k_norm_rope_flashmla
        self.quantize = fp8_grid_quantize
        self.act = Mxfp8Activation
        self.mode = ForwardMode
        self.g = torch.Generator(device=DEVICE)
        self.g.manual_seed(SEED)
        ang = torch.rand((MAX_POS, 32), generator=self.g, device=DEVICE) * 6.28
        self.freqs = torch.polar(torch.ones_like(ang), ang)  # complex64 [max_pos, 32]
        self.weight = self.fp8((N_WQ_B, K_WQ_B))
        self.weight_scale = self.u8((N_WQ_B // 32, K_WQ_B // 32))
        self.kv_weight = (
            1.0 + 0.1 * torch.randn((HEAD_DIM,), generator=self.g, device=DEVICE)
        ).to(torch.bfloat16)
        self.cache = self.u8((CACHE_SLOTS // PAGE + 1, PAGE * REC), 0, 255)
        self.attn = types.SimpleNamespace(
            wq_b=self.wq_b_layer(),
            freqs_cis=self.freqs,
            n_local_heads=HEADS,
            head_dim=HEAD_DIM,
            q_head_norm=False,
            use_mega_attention=False,
        )

    def fp8(self, shape):
        return torch.randn(shape, generator=self.g, device=DEVICE).to(
            torch.float8_e4m3fn
        )

    def u8(self, shape, lo=120, hi=128):
        return torch.randint(
            lo, hi, shape, generator=self.g, device=DEVICE, dtype=torch.int32
        ).to(torch.uint8)

    def wq_b_layer(self):
        import aiter

        fixture = self

        class WqB:
            weight = fixture.weight
            weight_scale_mx_e8m0 = fixture.weight_scale
            mxfp8_aiter_preshuffled = True
            bias = None

            def __call__(self, x):  # the stock bf16 GEMM
                out = aiter.gemm_a8w8_blockscale(
                    x.q,
                    fixture.weight,
                    x.scale,
                    fixture.weight_scale,
                    dtype=torch.bfloat16,
                    isBpreshuffled=True,
                )
                return out, None

        return WqB()

    def batch(self, mode=None):
        return types.SimpleNamespace(forward_mode=mode or self.mode.DECODE)

    def inputs(self, m):
        x = self.act(self.fp8((m, K_WQ_B)), self.u8((m, K_WQ_B // 32)))
        pos = torch.randint(
            0, MAX_POS, (m,), generator=self.g, device=DEVICE, dtype=torch.int64
        )
        loc = torch.randperm(CACHE_SLOTS, device=DEVICE)[:m].to(torch.int32)
        kv = (torch.randn((m, 512), generator=self.g, device=DEVICE) * 2.0).to(
            torch.bfloat16
        )
        return x, pos, loc, kv

    def store(self, kv, pos, loc, cache, q=None):
        self.k_store(
            kv=kv,
            kv_weight=self.kv_weight,
            eps=1e-6,
            freqs_cis=self.freqs,
            positions=pos,
            out_loc=loc,
            kvcache=cache.view(-1, PAGE * REC),
            page_size=PAGE,
            layout=self.layout,
            q=q,
        )

    def stock(self, x, pos, loc, kv):
        """wq_b's bf16 GEMM, the K store launch's in-place query RoPE, the attention's
        per-32 ue8m0 fp8 quantization: (q8, q_scale, the cache the K store wrote)."""
        m = x.q.shape[0]
        q, _ = self.attn.wq_b(x)
        q = q.view(m, HEADS, HEAD_DIM)
        cache = self.cache.clone()
        self.store(kv, pos, loc, cache, q=q)
        q8, q_scale = self.quantize(q.reshape(m * HEADS, HEAD_DIM))
        return q8.view(m, HEADS, HEAD_DIM), q_scale.view(m, HEADS, 16), cache


def _same_bytes(a: torch.Tensor, b: torch.Tensor) -> bool:
    return a.shape == b.shape and bool(
        (a.contiguous().view(torch.uint8) == b.contiguous().view(torch.uint8)).all()
    )


class _WqBTestBase(CustomTestCase):
    """The V4.1 interleaved aiter_sparse route on gfx950, which the helper gates on
    (SGLANG_DSV4_KV_LAYOUT, the flash-MLA backend) and the fixture's stub wq_b."""

    @classmethod
    def setUpClass(cls):
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_gfx95_dense
        from sglang.srt.models.deepseek_common.amd import deepseek_v4_hip as hip

        cls.hip = hip
        cls.stack = contextlib.ExitStack()
        cls.addClassCleanup(cls.stack.close)
        cls.stack.enter_context(envs.SGLANG_DSV4_KV_LAYOUT.override("v41_new"))
        cls.stack.enter_context(envs.SGLANG_HACK_FLASHMLA_BACKEND.override("auto"))
        # the stub wq_b stands for aiter's preshuffled MXFP8 linear
        cls.stack.enter_context(
            mock.patch.object(
                deepseek_v4_gfx95_dense, "_mxfp8_consumer", return_value=True
            )
        )
        cls.fx = _Fixture()


@unittest.skipUnless(_GFX95, "requires gfx950 (MI350X / MI355X) with AITER")
@unittest.skipUnless(
    _HAS_OP,
    "needs an AITER with aiter.ops.flydsl.mxscale_preshuffle_kernels."
    "gemm_a8w8_mxfp8_rope_quant_gfx950 (the wq_b q-quant epilogue)",
)
class TestWqBQQuantMatchesStockChain(_WqBTestBase):
    # tile rows of the epilogue's three launches: M <= 64, M <= 96, above
    TILES = ((64, "64x128x128", 3), (96, "96x128x256", 2), (512, "128x128x128", 2))
    # decode, verify and draft row counts of one rank; both sides of each tile edge
    ROWS = (1, 2, 5, 8, 17, 36, 48, 63, 64, 65, 80, 95, 96, 97, 108, 127, 128, 129)
    ROWS += (192, 256, 384, 511, 512)

    def _spy(self):
        """The helper with the AITER op wrapped to record the tile it launches."""
        calls = []
        real = self.hip._wq_b_qquant_fn()

        def spy(*args, **kwargs):
            calls.append((args[8], kwargs.get("prefetch_depth_override")))
            return real(*args, **kwargs)

        return calls, mock.patch.object(self.hip, "_wq_b_qquant_fn", lambda: spy)

    def test_bitwise_over_decode_row_counts_and_tiles(self):
        fx = self.fx
        calls, patch = self._spy()
        with patch:
            for m in self.ROWS:
                with self.subTest(m=m):
                    x, pos, loc, kv = fx.inputs(m)
                    q8_ref, scale_ref, cache_ref = fx.stock(x, pos, loc, kv)
                    calls.clear()
                    got = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                    self.assertIsNotNone(got, f"declined at {m} rows")
                    q8, q_scale = got
                    # the tile of M rows and its prefetch depth
                    _, tile, depth = next(t for t in self.TILES if m <= t[0])
                    self.assertEqual(len(calls), 1)
                    self.assertIn(tile, calls[0][0])
                    self.assertEqual(calls[0][1], depth)
                    self.assertEqual(q8.dtype, torch.float8_e4m3fn)
                    self.assertEqual(q8.shape, (m, HEADS, HEAD_DIM))
                    self.assertEqual(q_scale.dtype, torch.uint8)
                    self.assertEqual(q_scale.shape, (m, HEADS, HEAD_DIM // 32))
                    self.assertTrue(_same_bytes(q8, q8_ref), "q8 differs")
                    self.assertTrue(_same_bytes(q_scale, scale_ref), "q_scale differs")
                    # the K store then runs without q: its cache rows are the same
                    cache = fx.cache.clone()
                    fx.store(kv, pos, loc, cache)
                    self.assertTrue(_same_bytes(cache, cache_ref), "SWA rows differ")
        self.assertEqual(
            {next(t[1] for t in self.TILES if m <= t[0]) for m in self.ROWS},
            {t[1] for t in self.TILES},
            "every tile is covered",
        )

    def test_every_row_count_in_a_tile_edge_window(self):
        fx = self.fx
        for m in list(range(1, 17)) + list(range(60, 70)) + list(range(92, 101)):
            with self.subTest(m=m):
                x, pos, loc, kv = fx.inputs(m)
                q8_ref, scale_ref, _ = fx.stock(x, pos, loc, kv)
                q8, q_scale = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                self.assertTrue(_same_bytes(q8, q8_ref))
                self.assertTrue(_same_bytes(q_scale, scale_ref))

    def test_token_bounds_fall_back_outside_them(self):
        fx = self.fx
        for m, expect in ((511, True), (512, True), (513, False), (1024, False)):
            with self.subTest(default_bounds=m):
                x, pos, _, _ = fx.inputs(m)
                got = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                self.assertEqual(got is not None, expect)
        with envs.SGLANG_HIP_DSV41_WQB_Q_QUANT_MAX_TOKENS.override(100):
            for m, expect in ((99, True), (100, True), (101, False), (128, False)):
                with self.subTest(max_tokens=100, m=m):
                    x, pos, _, _ = fx.inputs(m)
                    got = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                    self.assertEqual(got is not None, expect)
        with envs.SGLANG_HIP_DSV41_WQB_Q_QUANT_MIN_TOKENS.override(8):
            for m, expect in ((1, False), (7, False), (8, True), (9, True)):
                with self.subTest(min_tokens=8, m=m):
                    x, pos, _, _ = fx.inputs(m)
                    got = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                    self.assertEqual(got is not None, expect)
        # the stock chain's own result is what runs outside the bounds: compute_q_b
        for m in (513, 600):
            with self.subTest(compute_q_b_outside=m):
                x, pos, _, _ = fx.inputs(m)
                q_ref, _ = fx.attn.wq_b(x)
                q, q_lora, fuse_rope, freqs, q_quant = self.hip.compute_q_b(
                    fx.attn, x, x, pos, None, False, False, fx.batch()
                )
                self.assertIsNone(q_quant)
                self.assertIsNone(freqs)
                self.assertTrue(fuse_rope)  # the K store launch ropes q
                self.assertEqual(q.dtype, torch.bfloat16)
                self.assertTrue(_same_bytes(q, q_ref.view(m, HEADS, HEAD_DIM)))

    def test_compute_q_b_returns_the_pair_where_it_applies(self):
        fx = self.fx
        x, pos, loc, kv = fx.inputs(96)
        q8_ref, scale_ref, _ = fx.stock(x, pos, loc, kv)
        q, q_lora, fuse_rope, freqs, q_quant = self.hip.compute_q_b(
            fx.attn, x, x, pos, None, False, False, fx.batch()
        )
        self.assertIs(q_lora, x)
        self.assertFalse(fuse_rope)  # nothing left for the K store launch to rope
        self.assertIsNone(freqs)
        self.assertIs(q, q_quant[0])  # q is q8
        self.assertTrue(_same_bytes(q_quant[0], q8_ref))
        self.assertTrue(_same_bytes(q_quant[1], scale_ref))
        # the mega attention kernel reads q itself: the old chain
        mega = types.SimpleNamespace(**{**vars(fx.attn), "use_mega_attention": True})
        out = self.hip.compute_q_b(mega, x, x, pos, None, False, False, fx.batch())
        self.assertIsNone(out[4])
        self.assertEqual(out[0].dtype, torch.bfloat16)
        self.assertTrue(out[2])

    def test_declines_keep_the_old_chain(self):
        fx = self.fx
        x, pos, _, _ = fx.inputs(96)
        batch = fx.batch()
        wq_vars = {
            k: v for k, v in vars(type(fx.attn.wq_b)).items() if not k.startswith("__")
        }

        def attn_wq(**kw):
            wq = types.SimpleNamespace(**{**wq_vars, **kw})
            return types.SimpleNamespace(**{**vars(fx.attn), "wq_b": wq})

        small_w = fx.weight[: 64 * 256]
        cases = {
            "extend": (fx.attn, x, pos, fx.batch(fx.mode.EXTEND)),
            "idle": (fx.attn, x, pos, fx.batch(fx.mode.IDLE)),
            "int32 positions": (fx.attn, x, pos.to(torch.int32), batch),
            "strided positions": (fx.attn, x, pos.repeat_interleave(2)[::2], batch),
            "bf16 operand": (fx.attn, x.q.to(torch.bfloat16), pos, batch),
            "uint8 operand": (
                fx.attn,
                fx.act(x.q.view(torch.uint8), x.scale),
                pos,
                batch,
            ),
            "other weight shape": (attn_wq(weight=small_w), x, pos, batch),
            "bias": (attn_wq(bias=torch.zeros(N_WQ_B, device=DEVICE)), x, pos, batch),
            "not preshuffled": (attn_wq(mxfp8_aiter_preshuffled=False), x, pos, batch),
            "no weight scale": (attn_wq(weight_scale_mx_e8m0=None), x, pos, batch),
            "real freqs": (
                types.SimpleNamespace(
                    **{**vars(fx.attn), "freqs_cis": torch.view_as_real(fx.freqs)}
                ),
                x,
                pos,
                batch,
            ),
        }
        for name, args in cases.items():
            with self.subTest(name):
                self.assertIsNone(self.hip.wq_b_q_quant(*args))
        with envs.SGLANG_HIP_DSV41_WQB_Q_QUANT.override(False):
            self.assertIsNone(self.hip.wq_b_q_quant(fx.attn, x, pos, batch))
        with envs.SGLANG_DSV4_KV_LAYOUT.override("v4"):  # not the interleaved layouts
            self.assertIsNone(self.hip.wq_b_q_quant(fx.attn, x, pos, batch))
        # and the same call applies when none of these is in the way
        self.assertIsNotNone(self.hip.wq_b_q_quant(fx.attn, x, pos, batch))

    def test_verify_and_draft_extend_steps_apply(self):
        fx = self.fx
        x, pos, loc, kv = fx.inputs(60)
        q8_ref, scale_ref, _ = fx.stock(x, pos, loc, kv)
        for mode in (fx.mode.TARGET_VERIFY, fx.mode.DRAFT_EXTEND_V2):
            with self.subTest(mode=mode.name):
                got = self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch(mode))
                self.assertIsNotNone(got)
                self.assertTrue(_same_bytes(got[0], q8_ref))
                self.assertTrue(_same_bytes(got[1], scale_ref))


@unittest.skipUnless(_GFX95, "requires gfx950 (MI350X / MI355X) with AITER")
class TestWqBQQuantWithoutAiterOp(_WqBTestBase):
    """An AITER without the epilogue: the helper finds no op and the old chain runs."""

    @contextlib.contextmanager
    def _no_op(self):
        """aiter without gemm_a8w8_mxfp8_rope_quant_gfx950, as an older AITER ships
        mxscale_preshuffle_kernels: only the import of that name fails (the stock GEMM's
        tuned FlyDSL rows import the same module for their own kernels)."""
        real_import = builtins.__import__

        def fake_import(name, globals=None, locals=None, fromlist=(), level=0):
            if name == _OP_MODULE and _OP_NAME in (fromlist or ()):
                raise ImportError(f"cannot import name '{_OP_NAME}' from '{name}'")
            return real_import(name, globals, locals, fromlist, level)

        with mock.patch.object(builtins, "__import__", fake_import):
            yield

    def test_the_op_is_looked_up_without_it(self):
        if _HAS_OP:
            self.assertIsNotNone(self.hip._wq_b_qquant_fn())
        with self._no_op():
            self.assertIsNone(self.hip._wq_b_qquant_fn())

    def test_old_chain_runs_for_every_row_count(self):
        fx = self.fx
        for m in (1, 36, 64, 96, 128, 512):
            with self.subTest(m=m):
                x, pos, loc, kv = fx.inputs(m)
                q_ref, _ = fx.attn.wq_b(x)  # the stock bf16 GEMM
                with self._no_op():
                    self.assertIsNone(
                        self.hip.wq_b_q_quant(fx.attn, x, pos, fx.batch())
                    )
                    q, q_lora, fuse_rope, freqs, q_quant = self.hip.compute_q_b(
                        fx.attn, x, x, pos, None, False, False, fx.batch()
                    )
                self.assertIsNone(q_quant)
                self.assertIsNone(freqs)
                self.assertTrue(fuse_rope)  # the K store launch ropes q
                self.assertIs(q_lora, x)
                self.assertEqual(q.dtype, torch.bfloat16)
                self.assertTrue(_same_bytes(q, q_ref.view(m, HEADS, HEAD_DIM)))


def _csr_reference(indices: torch.Tensor, lengths: torch.Tensor):
    """Row t's first min(lengths[t], WIDTH) entries in a row-major list, negative entries
    (pad rows) clamped to row 0; indptr[t + 1] = indptr[t] + that count."""
    n, width = indices.shape
    count = lengths.to(torch.int64).clamp(0, width)
    take = torch.arange(width, device=indices.device)[None, :] < count[:, None]
    flat = indices.clamp(min=0)[take]
    indptr = torch.zeros(n + 1, dtype=torch.int32, device=indices.device)
    indptr[1:] = count.cumsum(0).to(torch.int32)
    return flat, indptr


@unittest.skipUnless(_GFX95, "requires gfx950 (MI350X / MI355X) with AITER")
class TestDenseToCsr(CustomTestCase):
    """The attention's dense top-k lists as CSR. A row of at most one block (WIDTH <= 512,
    the served 512-wide top-k and narrower, also non power-of-two widths) loads its
    indices together with its length; wider rows loop over blocks."""

    WIDTHS = (100, 128, 512, 640, 1024)
    ROWS = (1, 6, 36, 60, 84, 96, 108, 300, 1500, 4096, 4097)

    def _check(self, n, width, stride_pad=0, seed=0):
        from sglang.kernels.ops.attention.dsv4.opus_v41_attention_hip import (
            dense_to_csr,
        )

        g = torch.Generator(device=DEVICE)
        g.manual_seed(SEED + 1000 * width + n + seed)
        wide = torch.randint(
            -3,
            33_000_000,
            (n, width + stride_pad),
            generator=g,
            device=DEVICE,
            dtype=torch.int32,
        )
        indices = wide[:, :width]
        lengths = torch.randint(
            -2, width + 20, (n,), generator=g, device=DEVICE, dtype=torch.int32
        )
        if n > 2:
            lengths[0], lengths[1], lengths[-1] = 0, width, width - 1
        out_indices, indptr = dense_to_csr(indices, lengths)
        flat, indptr_ref = _csr_reference(indices, lengths)
        torch.cuda.synchronize()
        total = int(indptr_ref[-1])
        self.assertEqual(out_indices.dtype, torch.int32)
        self.assertEqual(indptr.dtype, torch.int32)
        self.assertEqual(indptr.shape, (n + 1,))
        self.assertTrue(torch.equal(indptr, indptr_ref), "indptr differs")
        self.assertTrue(torch.equal(out_indices[:total], flat), "row lists differ")

    def test_widths_and_row_counts(self):
        for width in self.WIDTHS:
            for n in self.ROWS:
                with self.subTest(width=width, n=n):
                    self._check(n, width)

    def test_rows_of_a_wider_index_tensor(self):
        # the indices of a row are a prefix of a longer row (INDEX_STRIDE > WIDTH)
        for width in (512, 640):
            for n in (6, 96, 4097):
                with self.subTest(width=width, n=n):
                    self._check(n, width, stride_pad=64)

    def test_no_rows(self):
        from sglang.kernels.ops.attention.dsv4.opus_v41_attention_hip import (
            dense_to_csr,
        )

        _, indptr = dense_to_csr(
            torch.zeros((0, 512), dtype=torch.int32, device=DEVICE),
            torch.zeros(0, dtype=torch.int32, device=DEVICE),
        )
        self.assertEqual(indptr.tolist(), [0])


@unittest.skipUnless(_GFX95, "requires gfx950 (MI350X / MI355X) with AITER")
class TestZeroIndptr(CustomTestCase):
    """The empty prefix indptr of a window-only layer: slices of one cached zero buffer."""

    def setUp(self):
        from sglang.kernels.ops.attention.dsv4 import opus_v41_attention_hip as opus

        self.opus = opus
        # a private cache, so what a test builds does not outlive it
        patcher = mock.patch.object(opus, "_ZERO_INDPTR", {})
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_zeros_shared_buffer(self):
        opus = self.opus
        a = opus._zero_indptr(36, DEVICE)
        b = opus._zero_indptr(108, DEVICE)
        self.assertEqual(a.dtype, torch.int32)
        self.assertEqual(a.shape, (37,))
        self.assertEqual(b.shape, (109,))
        self.assertEqual(a.data_ptr(), b.data_ptr())  # one buffer, no memset a call
        self.assertEqual(int(a.abs().sum()), 0)
        self.assertEqual(int(b.abs().sum()), 0)
        self.assertEqual(len(opus._ZERO_INDPTR), 1)

    def test_larger_than_the_buffer_is_a_fresh_zeros(self):
        opus = self.opus
        n = opus._ZERO_INDPTR_ROWS + 5
        big = opus._zero_indptr(n, DEVICE)
        self.assertEqual(big.shape, (n + 1,))
        self.assertEqual(int(big.abs().sum()), 0)
        small = opus._zero_indptr(4, DEVICE)
        self.assertNotEqual(big.data_ptr(), small.data_ptr())

    def test_not_made_inside_a_graph_capture(self):
        opus = self.opus
        torch.zeros(1, device=DEVICE)  # initialize the device before capturing
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            captured = opus._zero_indptr(36, DEVICE)
        # what a capture allocates is not zero until replay, so it must not be cached
        self.assertEqual(len(opus._ZERO_INDPTR), 0)
        captured.fill_(7)
        graph.replay()
        torch.cuda.synchronize()
        self.assertEqual(captured.shape, (37,))
        self.assertEqual(int(captured.abs().sum()), 0)
        # outside a capture it is made once, and kept
        first = opus._zero_indptr(36, DEVICE)
        self.assertEqual(len(opus._ZERO_INDPTR), 1)
        self.assertEqual(first.data_ptr(), opus._zero_indptr(10, DEVICE).data_ptr())
        # a capture that follows reads that buffer
        graph2 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph2):
            again = opus._zero_indptr(36, DEVICE)
        self.assertEqual(again.data_ptr(), first.data_ptr())


if __name__ == "__main__":
    unittest.main(verbosity=2)
