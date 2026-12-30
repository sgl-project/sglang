"""gfx942 tile table for the Quark MXFP4 W4A16 MoE grouped GEMMs.

The table only changes which tiles triton_kernels picks, so the existing W4A16
tests (8 experts, hidden 512) never reach it. These tests pin the lookup for the
MiniMax-M3.1-Flash and Qwen3.8-Flash-Next shapes, check which constraints each
GEMM call sees, check that a caller's own triton_kernels flags or constraints
take precedence, and on gfx942 compare tuned and default outputs: one size in every
bucket for the Qwen3.8 shapes, 512 and 513 tokens for the MiniMax ones.
"""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType
from unittest import mock

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, stage="base-b", runner_config="1-gpu-small-amd")

try:
    import triton_kernels  # noqa: F401
    from triton_kernels.matmul_details import opt_flags as tk_opt_flags

    _has_triton_kernels = True
except ImportError:
    _has_triton_kernels = False

if is_hip():
    from sglang.srt.layers.moe import MoeRunnerConfig
    from sglang.srt.layers.moe.token_dispatcher import StandardDispatchOutput
    from sglang.srt.layers.moe.topk import StandardTopKOutput
    from sglang.srt.layers.quantization.quark.schemes import quark_w4a4_mxfp4_moe
    from sglang.srt.layers.quantization.quark.schemes.quark_w4a4_mxfp4_moe import (
        _GFX942_W4A16_OPT_FLAGS,
        QuarkW4A4MXFp4MoE,
        _w4a16_opt_flags,
        _w4a16_opt_flags_table,
        _w4a16_tuned_matmuls,
    )

NUM_EXPERTS, HIDDEN, TOP_K = 128, 6144, 4
TP2_INTERMEDIATE, TP4_INTERMEDIATE = 1536, 768
SHAPES = {
    "tp2": (NUM_EXPERTS, HIDDEN, TP2_INTERMEDIATE),
    "tp4": (NUM_EXPERTS, HIDDEN, TP4_INTERMEDIATE),
    # Qwen3.8-Flash-Next: 512 routed experts plus the fused shared expert, hidden
    # 2560, intermediate 640 before TP.
    "qwen38_tp2": (513, 2560, 320),
    "qwen38_tp4": (513, 2560, 160),
}
# MiniMax-M3.1's clamped SwiGLU-OAI; the Qwen3.8 shapes use plain SiLU.
CLAMPED_SHAPES = ("tp2", "tp4")
# Qwen3.8 routes each token to 10 of the 512 routed experts plus the shared one.
QWEN38_ROUTED, QWEN38_TOP_K = 512, 10
GEMMS = ("w13", "w2")

# (num_tokens, bucket): both sides of every cutoff, then the open-ended last bucket.
BUCKET_CASES = (
    (1, 1),
    (4, 1),
    (5, 8),
    (16, 8),
    (17, 32),
    (64, 32),
    (65, 128),
    (256, 128),
    (257, 512),
    (512, 512),
    (513, 1024),
    (1536, 1024),
    (1537, 2048),
    (3072, 2048),
    (3073, 4096),
    (6144, 4096),
    (6145, 8192),
    (12288, 8192),
    (12289, 16384),
    (1 << 20, 16384),
)
# On the device, one size a bucket. The last bucket has no upper limit, so its size is
# past 16384.
DEVICE_TOKENS = (1, 8, 32, 128, 512, 513, 2048, 4096, 8192, 24576)

# Buckets where the table keeps the defaults on purpose.
EMPTY_ENTRIES = (
    ("tp2", "w2", 1),
    ("tp2", "w2", 8),
    ("tp4", "w2", 1),
    ("tp4", "w2", 8),
    ("tp4", "w2", 32),
)

_needs_hip_triton_kernels = unittest.skipUnless(
    is_hip() and _has_triton_kernels, "needs a ROCm build and triton_kernels"
)


def _gfx942_table(shape: str):
    with mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", "gfx942"):
        return _w4a16_opt_flags_table(*SHAPES[shape])


def _current_triton_state():
    return tk_opt_flags._opt_flags.get(), dict(
        tk_opt_flags._get_opt_flags_constraints()
    )


@contextmanager
def _outer_constraints(constraints):
    with tk_opt_flags.scoped_opt_flags_constraints(constraints):
        yield


class _RecordingMatmul:
    """Stands in for triton_kernels.matmul.matmul and records the triton_kernels
    flags and constraints active at each call."""

    def __init__(self, hidden: int, intermediate: int, fail_on=None):
        self.hidden = hidden
        self.intermediate = intermediate
        self.fail_on = fail_on
        self.calls = []

    def __call__(self, a, b, bias, **kwargs):
        flags, constraints = _current_triton_state()
        self.calls.append((b, flags, constraints))
        if b == self.fail_on:
            raise RuntimeError(f"{b} failed")
        if b == "w13":
            rows = kwargs["gather_indx"].numel()
            return torch.zeros(
                rows, 2 * self.intermediate, dtype=a.dtype, device=a.device
            )
        return torch.zeros(
            a.shape[0], self.hidden, dtype=torch.float32, device=a.device
        )


def _stub_scheme(shape: str):
    num_experts, hidden, intermediate = SHAPES[shape]
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    scheme.num_experts = num_experts
    scheme.intermediate_size = intermediate
    scheme._w4a16_clamp_limit = 0.0
    scheme._w4a16_alpha = None
    scheme.w13_triton_weight = "w13"
    scheme.w2_triton_weight = "w2"
    scheme.w13_precision_config = None
    scheme.w2_precision_config = None
    scheme._w4a16_tile_table = _gfx942_table(shape)
    return scheme, hidden, intermediate


def _dispatch(num_tokens: int, hidden: int, num_experts: int, seed: int = 0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (
        torch.randn(
            num_tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.1
    )
    if num_experts == QWEN38_ROUTED + 1:
        logits = torch.randn(num_tokens, QWEN38_ROUTED, device="cuda", generator=g)
        topk_weights, topk_ids = torch.topk(logits.softmax(-1), QWEN38_TOP_K, dim=-1)
        shared_weight = torch.rand(num_tokens, 1, device="cuda", generator=g)
        topk_weights = torch.cat((topk_weights, shared_weight), dim=-1)
        topk_ids = torch.cat(
            (topk_ids, torch.full_like(topk_ids[:, :1], QWEN38_ROUTED)), -1
        )
    else:
        logits = torch.randn(num_tokens, num_experts, device="cuda", generator=g)
        topk_weights, topk_ids = torch.topk(logits.softmax(-1), TOP_K, dim=-1)
    return StandardDispatchOutput(
        hidden_states=x,
        hidden_states_scale=None,
        topk_output=StandardTopKOutput(
            topk_weights=topk_weights,
            topk_ids=topk_ids.to(torch.int32),
            router_logits=None,
        ),
    )


def _apply_with_stub(scheme, hidden, intermediate, num_tokens, fail_on=None):
    recorder = _RecordingMatmul(hidden, intermediate, fail_on=fail_on)
    dispatch_output = _dispatch(num_tokens, hidden, scheme.num_experts)
    with mock.patch("triton_kernels.matmul.matmul", recorder):
        scheme._apply_triton_w4a16(dispatch_output)
    return recorder.calls


@_needs_hip_triton_kernels
class TestGfx942TileTableLookup(unittest.TestCase):
    def test_every_bucket_of_every_shape_and_gemm(self):
        for shape in SHAPES:
            table = _gfx942_table(shape)
            self.assertIs(table, _GFX942_W4A16_OPT_FLAGS[SHAPES[shape]])
            for gemm in GEMMS:
                for num_tokens, bucket in BUCKET_CASES:
                    with self.subTest(shape=shape, gemm=gemm, num_tokens=num_tokens):
                        self.assertIs(
                            _w4a16_opt_flags(table, gemm, num_tokens),
                            _GFX942_W4A16_OPT_FLAGS[SHAPES[shape]][gemm][bucket],
                        )

    def test_512_and_513_tokens_use_different_tiles(self):
        # 512 is the last decode bucket (block_k=256); 513 is the first prefill
        # bucket, which must not use block_k=256 at the default block_m=128.
        for shape in SHAPES:
            table = _gfx942_table(shape)
            with self.subTest(shape=shape):
                self.assertEqual(
                    _w4a16_opt_flags(table, "w13", 512).get("block_k"), 256
                )
                self.assertNotEqual(
                    _w4a16_opt_flags(table, "w13", 513).get("block_k"), 256
                )

    def test_prefill_buckets_keep_block_k_within_lds(self):
        for shape in SHAPES:
            table = _gfx942_table(shape)
            for gemm in GEMMS:
                for num_tokens, _ in BUCKET_CASES:
                    if num_tokens <= 512:
                        continue
                    flags = _w4a16_opt_flags(table, gemm, num_tokens)
                    with self.subTest(shape=shape, gemm=gemm, num_tokens=num_tokens):
                        self.assertLessEqual(flags.get("block_k", 128), 128)

    def test_intentionally_empty_entries_keep_the_defaults(self):
        for shape, gemm, num_tokens in EMPTY_ENTRIES:
            table = _gfx942_table(shape)
            with self.subTest(shape=shape, gemm=gemm, num_tokens=num_tokens):
                self.assertEqual(_w4a16_opt_flags(table, gemm, num_tokens), {})
                matmul = object()
                tuned = _w4a16_tuned_matmuls(matmul, table, num_tokens)
                self.assertIs(tuned[GEMMS.index(gemm)], matmul)

    def test_other_archs_and_unknown_shapes_have_no_table(self):
        for arch in ("gfx950", "gfx1151", "gfx1201", "gfx1250", ""):
            with (
                self.subTest(arch=arch),
                mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", arch),
            ):
                self.assertIsNone(_w4a16_opt_flags_table(*SHAPES["tp2"]))
        with mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", "gfx942"):
            # The existing W4A16 fixture, its EP shard, both models at TP8, Qwen3.8
            # at TP1, and Qwen3.8 at TP2 / TP4 with the shared expert unfused.
            for shape in (
                (8, 512, 256),
                (4, 512, 256),
                (128, 6144, 384),
                (513, 2560, 80),
                (513, 2560, 640),
                (512, 2560, 320),
                (512, 2560, 160),
            ):
                with self.subTest(shape=shape):
                    self.assertIsNone(_w4a16_opt_flags_table(*shape))
        self.assertEqual(_w4a16_opt_flags(None, "w13", 32), {})

    def test_missing_triton_kernels_api_keeps_the_defaults(self):
        table = _gfx942_table("tp2")
        module = "triton_kernels.matmul_details.opt_flags"
        without_scope = ModuleType(module)
        for replacement in (None, without_scope):
            with (
                self.subTest(replacement=replacement),
                mock.patch.dict(sys.modules, {module: replacement}),
                mock.patch.object(
                    sys.modules["triton_kernels.matmul_details"],
                    "opt_flags",
                    replacement,
                ),
            ):
                matmul = object()
                self.assertEqual(
                    _w4a16_tuned_matmuls(matmul, table, 32), (matmul, matmul)
                )


@_needs_hip_triton_kernels
class TestGfx942TileTableCalls(unittest.TestCase):
    def test_each_gemm_sees_its_own_entry(self):
        for shape in SHAPES:
            scheme, hidden, intermediate = _stub_scheme(shape)
            table = scheme._w4a16_tile_table
            for num_tokens in (1, 5, 32, 512, 513, 2048):
                with self.subTest(shape=shape, num_tokens=num_tokens):
                    calls = _apply_with_stub(scheme, hidden, intermediate, num_tokens)
                    self.assertEqual(
                        calls,
                        [
                            ("w13", None, _w4a16_opt_flags(table, "w13", num_tokens)),
                            ("w2", None, _w4a16_opt_flags(table, "w2", num_tokens)),
                        ],
                    )
                    self.assertEqual(_current_triton_state(), (None, {}))

    def test_no_table_means_no_constraints(self):
        scheme, hidden, intermediate = _stub_scheme("tp2")
        scheme._w4a16_tile_table = None
        with mock.patch.object(quark_w4a4_mxfp4_moe, "_w4a16_tuned_matmuls") as tuned:
            calls = _apply_with_stub(scheme, hidden, intermediate, 512)
        tuned.assert_not_called()
        self.assertEqual(calls, [("w13", None, {}), ("w2", None, {})])

    def test_caller_state_is_read_once_per_forward(self):
        table = _gfx942_table("tp2")
        with mock.patch.object(
            tk_opt_flags,
            "_get_opt_flags_constraints",
            wraps=tk_opt_flags._get_opt_flags_constraints,
        ) as read:
            w13_matmul, w2_matmul = _w4a16_tuned_matmuls(
                lambda: tk_opt_flags._opt_flags_constraints.get(), table, 512
            )
            read.assert_called_once_with()
        self.assertEqual(w13_matmul(), _w4a16_opt_flags(table, "w13", 512))
        self.assertEqual(w2_matmul(), _w4a16_opt_flags(table, "w2", 512))

    def test_outer_explicit_flags_take_precedence(self):
        # triton_kernels asserts that no constraints are active under explicit flags.
        scheme, hidden, intermediate = _stub_scheme("tp2")
        flags = object()
        with tk_opt_flags.scoped_opt_flags(flags):
            calls = _apply_with_stub(scheme, hidden, intermediate, 512)
            self.assertEqual(_current_triton_state(), (flags, {}))
        self.assertEqual(calls, [("w13", flags, {}), ("w2", flags, {})])
        self.assertEqual(_current_triton_state(), (None, {}))

    def test_outer_partial_constraints_take_precedence(self):
        # Merging block_m=128 with the 512-token entry (block_k=256) would pick a
        # tile that overflows gfx942's LDS; the caller's constraints must win.
        scheme, hidden, intermediate = _stub_scheme("tp2")
        outer = {"block_m": 128}
        with _outer_constraints(outer):
            calls = _apply_with_stub(scheme, hidden, intermediate, 512)
            self.assertEqual(_current_triton_state(), (None, outer))
        self.assertEqual(calls, [("w13", None, outer), ("w2", None, outer)])
        self.assertEqual(_current_triton_state(), (None, {}))

    def test_outer_state_survives_an_exception(self):
        scheme, hidden, intermediate = _stub_scheme("tp2")
        for fail_on in GEMMS:
            with self.subTest(fail_on=fail_on, outer="none"):
                with self.assertRaises(RuntimeError):
                    _apply_with_stub(scheme, hidden, intermediate, 512, fail_on)
                self.assertEqual(_current_triton_state(), (None, {}))
            with self.subTest(fail_on=fail_on, outer="flags"):
                flags = object()
                with tk_opt_flags.scoped_opt_flags(flags):
                    with self.assertRaises(RuntimeError):
                        _apply_with_stub(scheme, hidden, intermediate, 512, fail_on)
                    self.assertEqual(_current_triton_state(), (flags, {}))
            with self.subTest(fail_on=fail_on, outer="constraints"):
                with _outer_constraints({"block_m": 128}):
                    with self.assertRaises(RuntimeError):
                        _apply_with_stub(scheme, hidden, intermediate, 512, fail_on)
                    self.assertEqual(_current_triton_state(), (None, {"block_m": 128}))
            self.assertEqual(_current_triton_state(), (None, {}))


def _is_gfx942() -> bool:
    if not (is_hip() and torch.cuda.is_available()):
        return False
    return torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx942"


def _random_weights(shape: str, seed: int) -> dict:
    num_experts, hidden, intermediate = SHAPES[shape]
    g = torch.Generator(device="cuda").manual_seed(seed)

    def u8(shape, low=0, high=256):
        return torch.randint(
            low, high, shape, dtype=torch.uint8, device="cuda", generator=g
        )

    # Scales stay near e8m0 bias 127 so outputs remain finite.
    return {
        "w13_weight": u8((num_experts, 2 * intermediate, hidden // 2)),
        "w2_weight": u8((num_experts, hidden, intermediate // 2)),
        "w13_weight_scale": u8((num_experts, 2 * intermediate, hidden // 32), 118, 124),
        "w2_weight_scale": u8((num_experts, hidden, intermediate // 32), 118, 124),
    }


def _build_layer(shape: str):
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in _random_weights(shape, seed=0).items():
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    if shape in CLAMPED_SHAPES:
        config = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
    else:
        config = MoeRunnerConfig(activation="silu")
    scheme.create_moe_runner(layer, config)
    scheme.process_weights_after_loading(layer)
    return scheme, layer


class _OptFlagsSpy:
    """Wraps triton_kernels' make_opt_flags to record the tiles it picks."""

    def __init__(self):
        self.tiles = []
        self.flags = []
        self._real = None

    def __enter__(self):
        import triton_kernels.matmul as tk_matmul

        self._real = tk_matmul.make_opt_flags

        def spy(*args, **kwargs):
            flags = self._real(*args, **kwargs)
            self.flags.append(flags)
            self.tiles.append((flags.block_m, flags.block_n, flags.block_k))
            return flags

        self._patch = mock.patch.object(tk_matmul, "make_opt_flags", spy)
        self._patch.start()
        return self

    def __exit__(self, *exc):
        self._patch.stop()


@unittest.skipUnless(
    _has_triton_kernels and _is_gfx942(), "needs a gfx942 GPU and triton_kernels"
)
class TestGfx942TunedTilesOnDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = {shape: _build_layer(shape) for shape in SHAPES}

    def _run(self, shape, num_tokens, tuned: bool):
        scheme, layer = self.layers[shape]
        num_experts, hidden, _ = SHAPES[shape]
        table = scheme._w4a16_tile_table
        if not tuned:
            scheme._w4a16_tile_table = None
        try:
            dispatch_output = _dispatch(num_tokens, hidden, num_experts, seed=1)
            with _OptFlagsSpy() as spy:
                out = scheme.apply_weights(layer, dispatch_output).hidden_states
            torch.cuda.synchronize()
        finally:
            scheme._w4a16_tile_table = table
        return out, spy

    def test_layers_resolve_the_tuned_table(self):
        for shape in SHAPES:
            with self.subTest(shape=shape):
                scheme, _ = self.layers[shape]
                self.assertIs(
                    scheme._w4a16_tile_table, _GFX942_W4A16_OPT_FLAGS[SHAPES[shape]]
                )

    def test_tuned_matches_default(self):
        # Plain SiLU never takes moe.w4a16_experts_gfx942, so the Qwen3.8 decode
        # buckets run in triton_kernels too.
        for shape in SHAPES:
            table = self.layers[shape][0]._w4a16_tile_table
            sizes = (512, 513) if shape in CLAMPED_SHAPES else DEVICE_TOKENS
            for num_tokens in sizes:
                with self.subTest(shape=shape, num_tokens=num_tokens):
                    default, default_spy = self._run(shape, num_tokens, tuned=False)
                    tuned, tuned_spy = self._run(shape, num_tokens, tuned=True)
                    self.assertTrue(torch.isfinite(default).all())
                    # Both GEMMs ran in triton_kernels, with every flag of the entry.
                    self.assertEqual(len(default_spy.flags), len(GEMMS))
                    self.assertEqual(len(tuned_spy.flags), len(GEMMS))
                    for gemm, flags in zip(GEMMS, tuned_spy.flags):
                        entry = _w4a16_opt_flags(table, gemm, num_tokens)
                        picked = {key: getattr(flags, key) for key in entry}
                        self.assertEqual(picked, entry, gemm)
                    scale = default.float().abs().max().item()
                    torch.testing.assert_close(
                        tuned.float(),
                        default.float(),
                        rtol=2e-2,
                        atol=2e-2 * scale,
                    )
                    if num_tokens == 512:
                        self.assertEqual(default_spy.tiles[0][2], 128)
                        self.assertEqual(tuned_spy.tiles[0][2], 256)
                    elif num_tokens == 513:
                        self.assertEqual(default_spy.tiles[0][2], 128)
                        self.assertNotEqual(tuned_spy.tiles[0][2], 256)

    def test_last_bucket_repeats_bit_for_bit(self):
        # At 20480 tokens the default block_m is still 64. A tile that is wrong only
        # in some runs passes one comparison with a tolerance.
        for shape in SHAPES:
            if shape in CLAMPED_SHAPES:
                continue
            with self.subTest(shape=shape):
                first, _ = self._run(shape, 20480, tuned=True)
                for _ in range(20):
                    again, _ = self._run(shape, 20480, tuned=True)
                    self.assertTrue(torch.equal(again, first))

    def test_outer_explicit_flags_run_unchanged(self):
        # Before the fix, the inner table scope made make_opt_flags assert here.
        _, default_spy = self._run("tp2", 512, tuned=False)
        w13_flags = default_spy.flags[0]
        scheme, layer = self.layers["tp2"]
        dispatch_output = _dispatch(512, HIDDEN, NUM_EXPERTS, seed=1)
        with _OptFlagsSpy() as spy, tk_opt_flags.scoped_opt_flags(w13_flags):
            out = scheme.apply_weights(layer, dispatch_output).hidden_states
            torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out).all())
        self.assertEqual(spy.flags, [w13_flags, w13_flags])

    def test_outer_block_m_keeps_the_default_block_k(self):
        # block_m=128 merged with the 512-token entry would select block_k=256.
        _, default_spy = self._run("tp2", 512, tuned=False)
        scheme, layer = self.layers["tp2"]
        dispatch_output = _dispatch(512, HIDDEN, NUM_EXPERTS, seed=1)
        with _OptFlagsSpy() as spy, _outer_constraints({"block_m": 128}):
            out = scheme.apply_weights(layer, dispatch_output).hidden_states
            torch.cuda.synchronize()
        self.assertTrue(torch.isfinite(out).all())
        for tile in spy.tiles:
            self.assertEqual(tile[0], 128)
            self.assertNotEqual(tile[2], 256)


if __name__ == "__main__":
    unittest.main()
