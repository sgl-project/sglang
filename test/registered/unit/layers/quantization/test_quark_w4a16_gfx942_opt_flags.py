"""gfx942 tile table for the Quark MXFP4 W4A16 MoE grouped GEMMs.

The table only changes which tiles triton_kernels picks, so the existing W4A16
tests (8 experts, hidden 512) never reach it. These tests pin the lookup for the
two MiniMax-M3.1-Flash and three Qwen4-35B-A3B shapes, check which constraints
each GEMM call sees, check that a caller's own triton_kernels flags or constraints
take precedence, and on gfx942 compare tuned and default outputs: across MiniMax's
512 / 513 token cutoff, where the tile size changes, and in every Qwen4 bucket.
"""

import sys
import unittest
from contextlib import contextmanager
from types import ModuleType
from unittest import mock

import torch

from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=80, stage="base-b", runner_config="1-gpu-small-amd")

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
}
# Qwen4-35B-A3B: 256 experts, hidden 2048, top-8, intermediate 512 split over TP.
QWEN4_EXPERTS, QWEN4_HIDDEN, QWEN4_TOP_K = 256, 2048, 8
QWEN4_SHAPES = {
    f"qwen4_tp{tp}": (QWEN4_EXPERTS, QWEN4_HIDDEN, 512 // tp) for tp in (1, 2, 4)
}
TABLE_SHAPES = {**SHAPES, **QWEN4_SHAPES}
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

# Buckets where the table keeps the defaults on purpose.
EMPTY_ENTRIES = (
    ("tp2", "w2", 1),
    ("tp2", "w2", 8),
    ("tp4", "w2", 1),
    ("tp4", "w2", 8),
    ("tp4", "w2", 32),
    ("qwen4_tp1", "w13", 2048),
    ("qwen4_tp4", "w13", 1),
    ("qwen4_tp4", "w13", 512),
    ("qwen4_tp4", "w2", 1),
)

_needs_hip_triton_kernels = unittest.skipUnless(
    is_hip() and _has_triton_kernels, "needs a ROCm build and triton_kernels"
)


def _gfx942_table(shape: str):
    with mock.patch.object(quark_w4a4_mxfp4_moe, "_arch", "gfx942"):
        return _w4a16_opt_flags_table(*TABLE_SHAPES[shape])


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
    num_experts, hidden, intermediate = TABLE_SHAPES[shape]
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


def _dispatch(
    num_tokens: int, hidden: int, num_experts: int, seed: int = 0, top_k: int = TOP_K
):
    g = torch.Generator(device="cuda").manual_seed(seed)
    x = (
        torch.randn(
            num_tokens, hidden, dtype=torch.bfloat16, device="cuda", generator=g
        )
        * 0.1
    )
    logits = torch.randn(num_tokens, num_experts, device="cuda", generator=g)
    topk_weights, topk_ids = torch.topk(logits.softmax(-1), top_k, dim=-1)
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
        for shape in TABLE_SHAPES:
            table = _gfx942_table(shape)
            self.assertIs(table, _GFX942_W4A16_OPT_FLAGS[TABLE_SHAPES[shape]])
            for gemm in GEMMS:
                for num_tokens, bucket in BUCKET_CASES:
                    with self.subTest(shape=shape, gemm=gemm, num_tokens=num_tokens):
                        self.assertIs(
                            _w4a16_opt_flags(table, gemm, num_tokens),
                            _GFX942_W4A16_OPT_FLAGS[TABLE_SHAPES[shape]][gemm][bucket],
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
        for shape in TABLE_SHAPES:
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
            # The existing W4A16 fixture and its EP shard, MiniMax-M3.1 at TP8, and
            # Qwen4 at TP8 and at EP2.
            for shape in (
                (8, 512, 256),
                (4, 512, 256),
                (128, 6144, 384),
                (256, 2048, 64),
                (128, 2048, 512),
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
        for shape in TABLE_SHAPES:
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


def _random_weights(
    intermediate: int, seed: int, num_experts: int = NUM_EXPERTS, hidden: int = HIDDEN
) -> dict:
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


def _build_layer(
    intermediate: int,
    num_experts: int = NUM_EXPERTS,
    hidden: int = HIDDEN,
    config: "MoeRunnerConfig | None" = None,
):
    scheme = QuarkW4A4MXFp4MoE(
        weight_config={"qscheme": "per_group"},
        input_config={"qscheme": "per_group", "is_dynamic": True},
    )
    layer = torch.nn.Module()
    for name, tensor in _random_weights(intermediate, 0, num_experts, hidden).items():
        layer.register_parameter(name, torch.nn.Parameter(tensor, requires_grad=False))
    if config is None:
        # MiniMax-M3.1's clamped SwiGLU-OAI.
        config = MoeRunnerConfig(
            activation="silu", gemm1_alpha=1.702, gemm1_clamp_limit=7.0
        )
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


# One forward with the layer's own table, or with triton_kernels' default tiles.
def _run_layer(scheme, layer, dispatch_output, tuned: bool):
    table = scheme._w4a16_tile_table
    if not tuned:
        scheme._w4a16_tile_table = None
    try:
        with _OptFlagsSpy() as spy:
            out = scheme.apply_weights(layer, dispatch_output).hidden_states
        torch.cuda.synchronize()
    finally:
        scheme._w4a16_tile_table = table
    return out, spy


@unittest.skipUnless(
    _has_triton_kernels and _is_gfx942(), "needs a gfx942 GPU and triton_kernels"
)
class TestGfx942TunedTilesOnDevice(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.layers = {
            shape: _build_layer(intermediate)
            for shape, (_, _, intermediate) in SHAPES.items()
        }

    def _run(self, shape, num_tokens, tuned: bool):
        scheme, layer = self.layers[shape]
        dispatch_output = _dispatch(num_tokens, HIDDEN, NUM_EXPERTS, seed=1)
        return _run_layer(scheme, layer, dispatch_output, tuned)

    def test_layers_resolve_the_tuned_table(self):
        for shape in SHAPES:
            with self.subTest(shape=shape):
                scheme, _ = self.layers[shape]
                self.assertIs(
                    scheme._w4a16_tile_table, _GFX942_W4A16_OPT_FLAGS[SHAPES[shape]]
                )

    def test_tuned_matches_default_across_the_512_cutoff(self):
        for shape in SHAPES:
            table = self.layers[shape][0]._w4a16_tile_table
            for num_tokens in (512, 513):
                with self.subTest(shape=shape, num_tokens=num_tokens):
                    default, default_spy = self._run(shape, num_tokens, tuned=False)
                    tuned, tuned_spy = self._run(shape, num_tokens, tuned=True)
                    self.assertTrue(torch.isfinite(default).all())
                    for gemm, tile in zip(GEMMS, tuned_spy.tiles):
                        for key, dim in zip(("block_m", "block_n", "block_k"), tile):
                            want = _w4a16_opt_flags(table, gemm, num_tokens).get(key)
                            if want is not None:
                                self.assertEqual(dim, want, (gemm, key))
                    scale = default.float().abs().max().item()
                    torch.testing.assert_close(
                        tuned.float(),
                        default.float(),
                        rtol=2e-2,
                        atol=2e-2 * scale,
                    )
                    self.assertEqual(default_spy.tiles[0][2], 128)
                    if num_tokens == 512:
                        self.assertEqual(tuned_spy.tiles[0][2], 256)
                    else:
                        self.assertNotEqual(tuned_spy.tiles[0][2], 256)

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


@unittest.skipUnless(
    _has_triton_kernels and _is_gfx942(), "needs a gfx942 GPU and triton_kernels"
)
class TestGfx942Qwen4TilesOnDevice(unittest.TestCase):
    """Tuned and default tiles give the same Qwen4-35B-A3B layer output, and the
    tuned run uses the table's tiles, from a decode step to a prefill chunk."""

    @classmethod
    def setUpClass(cls):
        cls.layers = {
            shape: _build_layer(
                intermediate,
                num_experts,
                hidden,
                MoeRunnerConfig(activation="silu"),
            )
            for shape, (num_experts, hidden, intermediate) in QWEN4_SHAPES.items()
        }

    def test_tuned_matches_default(self):
        for shape in QWEN4_SHAPES:
            scheme, layer = self.layers[shape]
            table = scheme._w4a16_tile_table
            self.assertIs(table, _GFX942_W4A16_OPT_FLAGS[QWEN4_SHAPES[shape]])
            # The last bucket is open-ended: 32768 is a common prefill chunk.
            for num_tokens in (1, 8, 32, 128, 512, 513, 2048, 4096, 8192, 16384, 32768):
                with self.subTest(shape=shape, num_tokens=num_tokens):
                    dispatch_output = _dispatch(
                        num_tokens,
                        QWEN4_HIDDEN,
                        QWEN4_EXPERTS,
                        seed=1,
                        top_k=QWEN4_TOP_K,
                    )
                    default, default_spy = _run_layer(
                        scheme, layer, dispatch_output, tuned=False
                    )
                    tuned, tuned_spy = _run_layer(
                        scheme, layer, dispatch_output, tuned=True
                    )
                    self.assertEqual(len(default_spy.flags), len(GEMMS))
                    self.assertEqual(len(tuned_spy.flags), len(GEMMS))
                    for gemm, default_flags, flags in zip(
                        GEMMS, default_spy.flags, tuned_spy.flags
                    ):
                        entry = _w4a16_opt_flags(table, gemm, num_tokens)
                        if not entry:
                            self.assertEqual(flags, default_flags, gemm)
                        for key, want in entry.items():
                            self.assertEqual(getattr(flags, key), want, (gemm, key))
                    self.assertTrue(torch.isfinite(default).all())
                    scale = default.float().abs().max().item()
                    torch.testing.assert_close(
                        tuned.float(), default.float(), rtol=2e-2, atol=2e-2 * scale
                    )


if __name__ == "__main__":
    unittest.main()
