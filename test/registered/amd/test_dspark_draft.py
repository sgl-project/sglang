"""gfx950 DSpark MiniMax draft: stacked context K/V projection and the fused K-norm + RoPE + KV write
(SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV).

On one GPU, at the TP4 draft's shapes (5 layers, one KV head of 128, rotary dim 64, hidden 6144) and 1-64 requests of 8
rows: (1) the fused K-norm + RoPE + KV write in its bf16-rotary mode against the per-layer chain the draft ran before
(Gemma RMSNorm then sgl_kernel rotary_embedding): the K and V rows written equal it bit for bit on every committed row,
uncommitted rows untouched (this is the write, not the stacked GEMM, which is only within 2 bf16 ulps); (2) the stacked
projection of the draft model itself: ``_build_block_fp8_ctx_kv`` on layers holding block-fp8 qkv weights
(Fp8LinearMethod, 128 x 128 scales, the rowwise copy), applied through the same ``method.apply`` the draft uses,
against the per-layer apply of each layer's K/V columns (2 bf16 ulps), with a negative control; (3) every branch of the build that returns None (a bias,
another block size, a mixed rowwise copy, a CPU weight, the e8m0 copy, no layers), the capture and reload rules of the
stack and of the fused write bundle holding it (refreshed when any layer's weight is replaced or written in place: in
place when the shapes are unchanged, so captured graphs read the new weights and the new bundle tensors at the same
data_ptr), the default path (switch off)
deferring to the base bundle cache, the bf16-rotary mode rejecting untested layouts, and the gating of
SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM (TP size, prerequisite switch, arch, and qkv_proj input quant only where the fusion applies).

Also: both switches default off and reject garbage (CPU), and a negative control that the fp32 rotary mode does not
reproduce the bf16 rotary chain (so the bf16 mode is what the equality above checks).
The draft all-reduce boundaries (fused input norm and fused final norm) against the unfused draft are the four-GPU
test_dspark_draft_ar_norm.py.
"""

import unittest
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=120, suite="base-b-test-1-gpu-small-amd-mi35x")

L, NH, D, ROT, EPS, HIDDEN = 5, 1, 128, 64, 1e-6, 6144
KV = NH * D
WIDTH = 8


def _rope_cache(dev):
    inv_freq = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float) / ROT))
    freqs = torch.einsum("i,j->ij", torch.arange(1 << 16, dtype=torch.float), inv_freq)
    return torch.cat((freqs.cos(), freqs.sin()), dim=-1).to(dev)


def _kv_buffers(rows, dev):
    from sglang.kernels.ops.memory.ptr_table import make_ptr_table

    kb = [torch.zeros(rows, NH, D, dtype=torch.bfloat16, device=dev) for _ in range(L)]
    vb = [torch.zeros_like(kb[0]) for _ in range(L)]
    meta = make_ptr_table(
        [
            [k.data_ptr(), v.data_ptr(), k.stride(0), v.stride(0)]
            for k, v in zip(kb, vb)
        ],
        device=torch.device(dev),
    )
    return kb, vb, meta


class TestDraftSwitches(CustomTestCase):
    def test_rope_bf16_ops_rejects_untested_layouts(self):
        from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
            fused_kv_norm_rope_write,
        )

        empty = torch.empty(0, L * 2 * KV)
        for neox, rot, head in ((False, 64, 128), (True, 32, 128), (True, 64, 64)):
            with self.subTest(neox=neox, rot=rot, head=head):
                with self.assertRaises(ValueError):
                    fused_kv_norm_rope_write(
                        empty, None, None, None, None, None, L, KV, head, EPS,
                        is_neox_style=neox, rotary_dim=rot, rope_bf16_ops=True,
                    )  # fmt: skip
        # the tested layout and the default fp32 mode pass the check (nothing to write)
        fused_kv_norm_rope_write(
            empty, None, None, None, None, None, L, KV, D, EPS,
            is_neox_style=True, rotary_dim=ROT, rope_bf16_ops=True,
        )  # fmt: skip
        fused_kv_norm_rope_write(
            empty, None, None, None, None, None, L, KV, D, EPS,
            is_neox_style=False, rotary_dim=32, rope_bf16_ops=False,
        )  # fmt: skip

    def test_off_by_default_and_garbage_rejected(self):
        from sglang.srt.environ import envs

        for name in (
            "SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV",
            "SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM",
        ):
            if not getattr(envs, name).is_set():
                self.assertIs(getattr(envs, name).get(), False, name)
            with getattr(envs, name).override("maybe"):
                with self.assertRaises(ValueError, msg=name):
                    getattr(envs, name).get()


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestDsparkDraftCtxKv(CustomTestCase):
    def test_fused_kv_write_matches_per_layer_chain(self):
        from sgl_kernel import rotary_embedding

        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm
        from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
            fused_kv_norm_rope_write,
        )

        dev = "cuda"
        torch.manual_seed(0)
        cache = _rope_cache(dev)
        for bs in (1, 2, 4, 8, 16, 32, 64):
            with self.subTest(bs=bs):
                T = bs * WIDTH
                kv = (torch.randn(T, L * 2 * KV, device=dev) * 3).to(torch.bfloat16)
                w = (torch.randn(L, D, device=dev) * 0.1).to(torch.bfloat16)
                pos = torch.randint(0, 60000, (T,), device=dev, dtype=torch.int64)
                commit = torch.randint(
                    0, WIDTH + 1, (bs,), device=dev, dtype=torch.int32
                )
                size = 4 * T
                locs = torch.randperm(size, device=dev)[:T].to(torch.int64)
                kb, vb, meta = _kv_buffers(size, dev)
                fused_kv_norm_rope_write(
                    kv, meta, 1.0 + w.float(), cache, pos, locs, L, KV, D, EPS,
                    commit_lens=commit, locs_row_width=WIDTH, is_neox_style=True,
                    rotary_dim=ROT, rope_bf16_ops=True,
                )  # fmt: skip
                col = torch.arange(WIDTH, device=dev).view(1, -1)
                live = (col < commit.view(-1, 1)).reshape(-1)
                for l in range(L):
                    k = kv[:, l * 2 * KV : l * 2 * KV + KV].reshape(-1, D)
                    kn = gemma_rmsnorm(k, w[l], EPS)
                    q = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
                    rotary_embedding(pos, q, kn, D, cache.to(torch.bfloat16), True)
                    ref_k = kn.view(T, NH, D)[live]
                    ref_v = kv[:, l * 2 * KV + KV : (l + 1) * 2 * KV].view(T, NH, D)[
                        live
                    ]
                    self.assertTrue(
                        torch.equal(kb[l][locs[live]], ref_k), f"K layer {l}"
                    )
                    self.assertTrue(
                        torch.equal(vb[l][locs[live]], ref_v), f"V layer {l}"
                    )
                    self.assertTrue(torch.all(kb[l][locs[~live]] == 0))

    def test_fp32_rope_mode_differs_from_hip_rotary(self):
        # negative control: without rope_bf16_ops the write must not equal the bf16 rotary chain
        from sgl_kernel import rotary_embedding

        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_rmsnorm
        from sglang.kernels.ops.speculative.dspark.fused_kv_write import (
            fused_kv_norm_rope_write,
        )

        dev, bs = "cuda", 16
        torch.manual_seed(3)
        cache = _rope_cache(dev)
        T = bs * WIDTH
        kv = (torch.randn(T, L * 2 * KV, device=dev) * 3).to(torch.bfloat16)
        w = (torch.randn(L, D, device=dev) * 0.1).to(torch.bfloat16)
        pos = torch.randint(0, 60000, (T,), device=dev, dtype=torch.int64)
        commit = torch.full((bs,), WIDTH, device=dev, dtype=torch.int32)
        locs = torch.arange(T, device=dev, dtype=torch.int64)
        kb, vb, meta = _kv_buffers(T, dev)
        fused_kv_norm_rope_write(
            kv, meta, 1.0 + w.float(), cache, pos, locs, L, KV, D, EPS,
            commit_lens=commit, locs_row_width=WIDTH, is_neox_style=True,
            rotary_dim=ROT, rope_bf16_ops=False,
        )  # fmt: skip
        k = kv[:, 0:KV].reshape(-1, D)
        kn = gemma_rmsnorm(k, w[0], EPS)
        q = torch.empty((T, D), dtype=torch.bfloat16, device=dev)
        rotary_embedding(pos, q, kn, D, cache.to(torch.bfloat16), True)
        self.assertFalse(torch.equal(kb[0], kn.view(T, NH, D)))


def _fake_layer(
    *,
    rows,
    k,
    block=(128, 128),
    bias=None,
    device="cuda",
    q_size=256,
    kv_size=128,
    shuffled=False,
    ptpc=True,
):
    """A draft layer holding a block-fp8 qkv_proj the way Fp8LinearMethod leaves it."""
    import types

    from sglang.srt.layers.quantization.fp8 import Fp8LinearMethod
    from sglang.srt.layers.quantization.fp8_utils import aiter_w8a8_block_fp8_linear

    method = Fp8LinearMethod.__new__(Fp8LinearMethod)
    method.block_quant = True
    method.use_mxfp8 = False
    method.use_marlin = False
    method.block_fp8_as_mxfp8 = False
    method.use_npu_block_fp8 = False  # read by Fp8LinearMethod.apply on every block-fp8 call; __new__ skips __init__
    method.weight_block_size = list(block)
    method.w8a8_block_fp8_linear = aiter_w8a8_block_fp8_linear
    weight = (torch.randn(rows, k, device=device) * 0.05).to(torch.float8_e4m3fn)
    if ptpc:
        weight._ptpc_weight = (torch.randn(rows, k, device=device) * 0.05).to(
            torch.float8_e4m3fn
        )
        weight._ptpc_scale = torch.rand(rows, 1, device=device) * 0.01 + 1e-3
    proj = types.SimpleNamespace(
        quant_method=method,
        weight=weight,
        bias=bias,
        aiter_bpreshuffled=shuffled,
        weight_scale_inv=torch.rand(rows // block[0], k // block[1], device=device)
        * 0.01
        + 1e-3,
        small_m_w8a16=False,  # set by process_weights_after_loading (SM10x kernel only)
    )
    attn = types.SimpleNamespace(qkv_proj=proj, q_size=q_size, kv_size=kv_size)
    return types.SimpleNamespace(self_attn=attn)


def _fake_model(layers):
    from sglang.srt.models.dspark_minimax import DSparkMiniMaxDraftModel

    model = DSparkMiniMaxDraftModel.__new__(DSparkMiniMaxDraftModel)
    # nn.Module state (mock.patch.object sets and deletes attributes through it), without building the model
    torch.nn.Module.__init__(model)
    object.__setattr__(model, "layers", layers)
    return model


class TestStackedBuildDeclines(CustomTestCase):
    """_build_block_fp8_ctx_kv returns None, never a wrong stack, wherever the layers cannot be stacked."""

    @classmethod
    def setUpClass(cls):
        import sglang.srt.models.dspark_minimax  # noqa: F401

    def _layers(self, n=3, **kw):
        return [
            _fake_layer(
                rows=256 + 2 * 128,
                k=512,
                device="cuda" if torch.cuda.is_available() else "cpu",
                **kw,
            )
            for _ in range(n)
        ]

    def test_cpu_weight_is_declined(self):
        self.assertIsNone(
            _fake_model(
                [_fake_layer(rows=512, k=512, device="cpu")]
            )._build_block_fp8_ctx_kv()
        )

    @unittest.skipUnless(torch.cuda.is_available(), "needs a GPU tensor for the build")
    def test_each_decline_branch(self):
        cases = {
            "bias": dict(bias=torch.zeros(1)),
            "block size": dict(block=(64, 64)),
        }
        for name, kw in cases.items():
            with self.subTest(name):
                self.assertIsNone(
                    _fake_model(self._layers(**kw))._build_block_fp8_ctx_kv(), name
                )
        mixed = self._layers()
        mixed[1] = _fake_layer(rows=512, k=512, ptpc=False)
        self.assertIsNone(
            _fake_model(mixed)._build_block_fp8_ctx_kv(), "mixed rowwise copy"
        )
        mx = self._layers()
        mx[0].self_attn.qkv_proj.weight._mxscale_w_scale = torch.ones(1)
        self.assertIsNone(_fake_model(mx)._build_block_fp8_ctx_kv(), "e8m0 copy")
        self.assertIsNone(_fake_model([])._build_block_fp8_ctx_kv(), "no layers")

    def test_cache_is_not_built_under_capture_and_follows_the_weight(self):
        from sglang.srt.models import dspark_minimax as m

        layers = self._layers(2)
        model = _fake_model(layers)
        built = []
        # device-agnostic: the capture state is mocked, and the mocked stacks are not copied in place
        with (
            mock.patch.object(
                model,
                "_build_block_fp8_ctx_kv",
                side_effect=lambda: built.append(1) or {"x": 1},
            ),
            mock.patch.object(m, "is_gfx95_supported", return_value=True),
            mock.patch.object(m, "_copy_stack_in_place", return_value=False),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            with mock.patch(
                "torch.cuda.is_current_stream_capturing", return_value=True
            ):
                self.assertIsNone(model._stacked_block_fp8_ctx_kv_params())
                self.assertEqual(built, [], "a stack was built inside graph capture")
                self.assertIs(
                    model._block_fp8_ctx_kv_cache,
                    False,
                    "a capture-time decline was cached",
                )
            self.assertEqual(model._stacked_block_fp8_ctx_kv_params(), {"x": 1})
            self.assertEqual(model._stacked_block_fp8_ctx_kv_params(), {"x": 1})
            self.assertEqual(len(built), 1, "the stack was rebuilt without a reason")
            layers[0].self_attn.qkv_proj.weight = layers[
                0
            ].self_attn.qkv_proj.weight.clone()  # a reload
            model._stacked_block_fp8_ctx_kv_params()
            self.assertEqual(
                len(built), 2, "the stack did not follow a replaced weight"
            )
            layers[1].self_attn.qkv_proj.weight = layers[
                1
            ].self_attn.qkv_proj.weight.clone()  # a later layer replaced
            model._stacked_block_fp8_ctx_kv_params()
            self.assertEqual(
                len(built), 3, "the stack did not follow a later layer's weight"
            )

    def test_fused_write_bundle_follows_capture_and_weights(self):
        """The fused K/V-write bundle holds the stack: a per-layer decision made under capture is not kept, and
        a replaced or in-place written layer weight rebuilds it (with the stack under it)."""
        from sglang.srt.models import dspark_minimax as m

        layers = self._layers(2)
        model = _fake_model(layers)
        model._fused_kv_write_cache = None
        pool = object()
        built = []

        def build_bundle(pool):
            stacked = model._stacked_block_fp8_ctx_kv_params()
            return None if stacked is None else ("bundle", stacked["n"])

        with (
            mock.patch.object(
                model,
                "_build_block_fp8_ctx_kv",
                side_effect=lambda: built.append(1) or {"n": len(built)},
            ),
            mock.patch.object(
                model, "_build_fused_kv_write_bundle", side_effect=build_bundle
            ),
            mock.patch.object(m, "is_gfx95_supported", return_value=True),
            mock.patch.object(m, "_copy_stack_in_place", return_value=False),
            mock.patch.object(m, "_copy_bundle_in_place", return_value=False),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.override(True),
        ):
            with mock.patch(
                "torch.cuda.is_current_stream_capturing", return_value=True
            ):
                self.assertIsNone(model._fused_kv_write_bundle(pool))
                self.assertIsNone(
                    model._fused_kv_write_cache, "a capture-time decline was cached"
                )
            self.assertEqual(model._fused_kv_write_bundle(pool), ("bundle", 1))
            self.assertEqual(model._fused_kv_write_bundle(pool), ("bundle", 1))
            self.assertEqual(len(built), 1, "the stack was rebuilt without a reason")
            proj = layers[1].self_attn.qkv_proj
            proj.weight = proj.weight.clone()  # a replaced weight
            self.assertEqual(
                model._fused_kv_write_bundle(pool),
                ("bundle", 2),
                "the bundle kept the stack of a replaced weight",
            )
            layers[0].self_attn.qkv_proj.weight.view(torch.uint8).add_(0)  # in place
            self.assertEqual(
                model._fused_kv_write_bundle(pool),
                ("bundle", 3),
                "the bundle kept the stack of a weight written in place",
            )
            self.assertEqual(model._fused_kv_write_bundle(pool), ("bundle", 3))

    def test_default_path_defers_to_the_base_bundle(self):
        """With SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV off the bundle cache is the base class's: keyed on the pool only."""
        from sglang.srt.models.dspark import DSparkDraftMixin

        model = _fake_model(self._layers(1))
        model._fused_kv_write_cache = None
        pool = object()
        with (
            envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.override(False),
            mock.patch.object(
                DSparkDraftMixin, "_fused_kv_write_bundle", return_value="base"
            ) as base,
            mock.patch.object(model, "_ctx_kv_weight_key") as key,
        ):
            self.assertEqual(model._fused_kv_write_bundle(pool), "base")
            base.assert_called_once_with(pool)
            key.assert_not_called()

    def test_stack_is_refreshed_in_place(self):
        """A weight update copies the rebuilt stack into the tensors graphs captured (same data_ptr, new values);
        a stack of another shape is reallocated with a warning that captured graphs must be re-captured."""
        import types

        from sglang.srt.models import dspark_minimax as m

        def stack(fill, rows=256):
            weight = torch.full((rows, 512), fill, dtype=torch.float32).to(
                torch.float8_e4m3fn
            )
            weight._ptpc_weight = weight.clone()
            weight._ptpc_scale = torch.full((rows, 1), fill)
            return {
                "method": None,
                "projection": types.SimpleNamespace(
                    weight=weight, weight_scale_inv=torch.full((rows // 128, 4), fill)
                ),
                "widths": [rows],
            }

        layers = self._layers(1)
        model = _fake_model(layers)
        builds = iter([stack(1.0), stack(2.0), stack(3.0, rows=384)])
        with (
            mock.patch.object(
                model, "_build_block_fp8_ctx_kv", side_effect=lambda: next(builds)
            ),
            mock.patch.object(m, "is_gfx95_supported", return_value=True),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
        ):
            first = model._stacked_block_fp8_ctx_kv_params()
            ptrs = [t.data_ptr() for t in m._stack_tensors(first)]
            proj = layers[0].self_attn.qkv_proj
            proj.weight = proj.weight.clone()  # a weight update
            second = model._stacked_block_fp8_ctx_kv_params()
            self.assertIs(second, first, "the stack was reallocated")
            self.assertEqual([t.data_ptr() for t in m._stack_tensors(second)], ptrs)
            for t in m._stack_tensors(second):
                self.assertTrue(bool((t.float() == 2.0).all()), "stale stacked values")
            self.assertIs(
                model._stacked_block_fp8_ctx_kv_params(), first, "rebuilt again"
            )
            model._block_fp8_ctx_kv_key = None  # as load_weights leaves it
            m._warn_once.cache_clear()
            with self.assertLogs(m.logger, level="WARNING"):
                third = model._stacked_block_fp8_ctx_kv_params()
            self.assertIsNot(third, first)
            self.assertEqual(third["projection"].weight.shape[0], 384)

    def test_bundle_tensors_keep_data_ptr_across_weight_update(self):
        """A weight update (or load_weights) rebuilds the fused write bundle into the tensors graphs captured:
        pointer table, K-norm multipliers and cos/sin keep their data_ptr and take the new values; a bundle
        of another shape is reallocated with a warning that captured graphs must be re-captured."""
        from sglang.srt.models import dspark_minimax as m
        from sglang.srt.models.dspark import FusedKvWriteBundle

        def bundle(fill, layers=2):
            return FusedKvWriteBundle(
                project=lambda x: x,
                meta=torch.full((layers, 4), int(fill), dtype=torch.int64),
                k_norm_weights=torch.full((layers, D), fill),
                cos_sin=torch.full((16, ROT), fill),
                eps=EPS,
                num_layers=layers,
                kv_size=KV,
                head_dim=D,
                rotary_dim=ROT,
                is_neox_style=True,
                rope_bf16_ops=True,
            )

        def tensors(b):
            return [b.meta, b.k_norm_weights, b.cos_sin]

        layers = self._layers(2)
        model = _fake_model(layers)
        model._fused_kv_write_cache = None
        pool = object()
        builds = iter([bundle(1.0), bundle(2.0), bundle(3.0), bundle(4.0, layers=3)])
        with (
            mock.patch.object(
                model,
                "_build_fused_kv_write_bundle",
                side_effect=lambda pool: next(builds),
            ),
            mock.patch("torch.cuda.is_current_stream_capturing", return_value=False),
            envs.SGLANG_OPT_DSPARK_MINIMAX_BLOCK_FP8_CTX_KV.override(True),
        ):
            first = model._fused_kv_write_bundle(pool)
            ptrs = [t.data_ptr() for t in tensors(first)]
            proj = layers[0].self_attn.qkv_proj
            proj.weight = proj.weight.clone()  # a weight update
            second = model._fused_kv_write_bundle(pool)
            self.assertEqual([t.data_ptr() for t in tensors(second)], ptrs)
            for t in tensors(second):
                self.assertTrue(bool((t == 2).all()), "stale bundle values")
            self.assertIs(model._fused_kv_write_bundle(pool), second, "rebuilt again")
            model._fused_kv_write_cache = None  # as load_weights leaves it
            third = model._fused_kv_write_bundle(pool)
            self.assertEqual([t.data_ptr() for t in tensors(third)], ptrs)
            for t in tensors(first):
                self.assertTrue(
                    bool((t == 3).all()), "the captured tensors were not updated"
                )
            model._fused_kv_write_cache = None
            m._warn_once.cache_clear()
            with self.assertLogs(m.logger, level="WARNING"):
                fourth = model._fused_kv_write_bundle(pool)
            self.assertEqual(fourth.num_layers, 3)
            self.assertNotEqual(fourth.meta.data_ptr(), ptrs[0])

    def test_ar_norm_gating(self):
        from sglang.srt.models import dspark_minimax as m

        with (
            envs.SGLANG_OPT_DSPARK_MINIMAX_DRAFT_AR_NORM.override(True),
            mock.patch.object(m, "is_hip", return_value=True),
            mock.patch.object(m, "is_gfx95_supported", return_value=True),
        ):
            for tp, quant, want in (
                (4, True, True),
                (2, True, False),
                (8, True, False),
                (4, False, False),
            ):
                with (
                    self.subTest(tp=tp, quant=quant),
                    envs.SGLANG_OPT_MINIMAX_AR_NORM_QUANT.override(quant),
                    mock.patch.object(
                        m, "get_parallel", return_value=mock.Mock(tp_size=tp)
                    ),
                ):
                    self.assertIs(m._draft_ar_norm(), want)
            with mock.patch.object(m, "is_gfx95_supported", return_value=False):
                self.assertFalse(m._draft_ar_norm())

    def test_qkv_input_quant_follows_the_fusion(self):
        """The draft input norm quantizes for qkv_proj only where the boundary fusion applies."""
        import sys
        import types

        from sglang.srt.models import dspark_minimax as m

        for draft, fuses, want in (
            (True, True, True),
            (True, False, False),
            (False, True, False),
        ):
            hip = types.ModuleType("minimax_m3_hip")
            hip._fuses_ar_norm = mock.Mock(return_value=fuses)
            with (
                self.subTest(draft=draft, fuses=fuses),
                mock.patch.object(m, "_draft_ar_norm", return_value=draft),
                mock.patch.dict(
                    sys.modules,
                    {"sglang.srt.models.minimax_common.amd.minimax_m3_hip": hip},
                ),
            ):
                self.assertIs(m._quantizes_qkv_input(6144), want)
                if draft:
                    hip._fuses_ar_norm.assert_called_once_with(6144)


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
class TestStackedApplyMatchesPerLayer(CustomTestCase):
    """The draft model's own stack, through the draft's own method.apply, against the per-layer apply."""

    def test_stacked_apply_matches_per_layer_kv_columns(self):
        if not envs.SGLANG_USE_AITER.is_set():
            self.enterContext(envs.SGLANG_USE_AITER.override(True))
        torch.manual_seed(2)

        n, q_size, kv_size, k = 5, 256, 128, HIDDEN
        # the layers carry the layout the build under test expects: whether the GEMM preshuffles the stacked
        # shape depends on the AITER / ROCm build, which the module reads at import
        from sglang.srt.layers.quantization.fp8_utils import (
            aiter_block_fp8_preshuffles,
        )

        shuffled = aiter_block_fp8_preshuffles(n * 2 * kv_size, k)
        layers = [
            _fake_layer(
                rows=q_size + 2 * kv_size,
                k=k,
                q_size=q_size,
                kv_size=kv_size,
                shuffled=shuffled,
            )
            for _ in range(n)
        ]
        model = _fake_model(layers)
        stacked = model._build_block_fp8_ctx_kv()
        self.assertIsNotNone(
            stacked, "the AITER build must take the stacked block-fp8 layout"
        )
        self.assertEqual(stacked["widths"], [2 * kv_size] * n)
        method = stacked["method"]
        for m in (8, 16, 64, 128, 256, 512):
            with self.subTest(m=m):
                x = torch.randn(m, k, device="cuda", dtype=torch.bfloat16)
                got = (
                    method.apply(stacked["projection"], x)
                    .float()
                    .split(stacked["widths"], dim=-1)
                )
                for layer, g in zip(layers, got):
                    proj = layer.self_attn.qkv_proj
                    ref = method.apply(proj, x).float()[
                        :, q_size : q_size + 2 * kv_size
                    ]
                    ulp = torch.exp2(torch.floor(torch.log2(ref.abs() + 1e-30)) - 6)
                    self.assertTrue(
                        ((g - ref).abs() <= 2 * ulp + 1e-5 * ref.abs().max()).all()
                    )
        # negative control: another layer's rows must not match
        x = torch.randn(16, k, device="cuda", dtype=torch.bfloat16)
        got = (
            method.apply(stacked["projection"], x)
            .float()
            .split(stacked["widths"], dim=-1)[0]
        )
        other = method.apply(layers[1].self_attn.qkv_proj, x).float()[
            :, q_size : q_size + 2 * kv_size
        ]
        self.assertFalse(torch.allclose(got, other, atol=1e-2, rtol=1e-2))


if __name__ == "__main__":
    unittest.main()
