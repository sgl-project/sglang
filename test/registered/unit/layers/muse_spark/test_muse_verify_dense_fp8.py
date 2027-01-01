"""CPU checks for Muse Spark's FP8 target-verify GEMMs (``SGLANG_ROCM_MUSE_VERIFY_DENSE_FP8``).

With the switch, target-verify QKV / O / unpooler calls at each projection's rows run fp8w_verify_dense_gemm; other
rows, modes and the switch off keep their routes, O's reductions are unchanged (also with the fused QKV cache and the
verify reduce-norm-gate deferral on), the unpooler gets the verify flag only in target verify without sequence
parallelism, the unpooler folded into the FFN boundary routes as the unpooler does, the O projection keeps its FP8
copy whenever either switch that reads it is on, a weight reload or a direct tensor update rewrites the FP8 copies the
verify GEMMs read in place, the load step refuses LoRA on the routed projections (unless LoRA is disabled), and an
aiter that cannot parse the unpooler's launch names leaves the unpooler on its route.
"""

import contextlib
import itertools
import sys
import types
import unittest
from unittest import mock

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=25, stage="base-a", runner_config="cpu")

F8 = torch.float8_e4m3fn


def _raw(t: torch.Tensor) -> torch.Tensor:
    """The bytes of ``t`` (bitwise comparison, also for FP8)."""
    return t.contiguous().view(torch.uint8)


# The real __init__ builds the TP4 layer (process groups, attention backend, weights) and needs GPUs.
def _bare(cls):
    class _Bare(cls):
        def __init__(self):
            torch.nn.Module.__init__(self)

    return _Bare()


class _Linear:
    """A TP4 projection with its FP8 copies (meta tensors: only shapes and dtypes are read); direct calls are the
    routes the switch replaces."""

    def __init__(self, n, k, **flags):
        self.n = n
        self.bias = None
        self.small_m_fp8_weight = (
            torch.empty(n, k, dtype=F8, device="meta"),
            torch.empty(n, dtype=torch.float32, device="meta"),
        )
        self.verify_dense_weight = (
            torch.empty(n, k, dtype=F8, device="meta"),
            torch.empty(n, dtype=torch.float32, device="meta"),
        )
        self.use_dp_attention_reduce = flags.get("dp_attention_reduce", False)
        self.use_decode_attn_tp = flags.get("decode_attn_tp", False)
        self.reduce_results = not flags.get("no_reduce_results", False)
        self.direct = 0
        self.skips = []

    def __call__(self, x, skip_all_reduce=False):
        self.direct += 1
        self.skips.append(skip_all_reduce)
        return torch.zeros(x.shape[0], self.n, dtype=torch.bfloat16), None


class TestMuseVerifyDenseFp8CallSites(CustomTestCase):
    """Which of the QKV, O and unpooler calls run fp8w_verify_dense_gemm."""

    # TP4 per-rank shapes: QKV [4608, 8192] = q 2048 + k / v 1280 each, O [8192, 2048], unpooler [8192, 4096].
    HIDDEN, Q, KV, POOLED = 8192, 2048, 1280, 4096

    def _run(
        self,
        *,
        on,
        mode,
        m,
        x_fp8=True,
        reduce=True,
        tp_size=4,
        fused_qkv=False,
        fused_projects=False,
        defer=False,
        **flags,
    ):
        """(dense calls, all-reduces, attention, MoE) of one attention + unpool forward. ``fused_qkv``: the fused
        QKV-cache kernels on (the fused projection serves <= 32 rows, or every row with ``fused_projects``);
        ``defer``: the verify reduce-norm-gate deferral on. self.paths counts the fused and deferred calls."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.model_executor.forward_mode import ForwardMode
        from sglang.srt.rocm_muse_spark import model

        calls, reduces = [], []
        paths = self.paths = {"fused_projection": 0, "fused_qk_kv": 0, "partials": 0}

        def fake(name):
            def run(x, weight):
                rows = x[0].shape[0] if isinstance(x, tuple) else x.shape[0]
                self.assertEqual(rows, m)
                calls.append(name)
                return torch.zeros(rows, weight[0].shape[0], dtype=torch.bfloat16)

            return run

        def all_reduce(x):
            reduces.append(x.shape)
            return x

        attn = _bare(model.MuseSpark1xAttention)
        attn.qkv_proj = _Linear(self.Q + 2 * self.KV, self.HIDDEN)
        attn.o_proj = _Linear(self.HIDDEN, self.Q, **flags)
        attn.q_size, attn.kv_size, attn.use_o_gate, attn.tp_size = (
            self.Q,
            self.KV,
            False,
            tp_size,
        )
        attn.qk_norm_rope = lambda positions, q, k: (q, k)

        def attention(q, k, v, forward_batch, save_kv_cache):
            # The backend leaves its unmerged partials when the model asks for them.
            self.assertEqual(save_kv_cache, not fused_qkv)
            if model.VERIFY_REDUCE_DEFERRAL.requested:
                model.VERIFY_REDUCE_DEFERRAL.state = ("partials", q)
            return q

        def partials(state, o, g):
            paths["partials"] += 1
            return state[1]

        def fused_projection(attention_, positions, x, forward_batch):
            paths["fused_projection"] += 1
            if fused_projects or x.shape[0] <= 32:
                q = torch.zeros(x.shape[0], self.Q, dtype=torch.bfloat16)
                kv = torch.zeros(x.shape[0], self.KV, dtype=torch.bfloat16)
                return q, kv, kv, None
            return None

        def fused_qk_kv(attention_, positions, q, k, v, forward_batch):
            paths["fused_qk_kv"] += 1
            return q, k

        attn.attn = attention
        attn._fused_o_norm_gate = types.SimpleNamespace(
            forward=lambda o, g: o,
            # the deferral runs wherever the norm-gate kernel merges the partials
            merges_verify_partials=lambda: defer,
            forward_verify_partials=partials,
        )
        moe = _bare(model.MuseSpark1xMoE)
        moe.post_expert_proj = _Linear(self.HIDDEN, self.POOLED)
        forward_flags = types.SimpleNamespace(
            sp_active=flags.get("sp_active", False),
            mlp_reduce_scatter=flags.get("mlp_reduce_scatter", False),
        )
        x = torch.zeros(m, self.HIDDEN, dtype=torch.bfloat16)
        rows_fp8 = (x.to(F8), torch.ones(m, dtype=torch.float32)) if x_fp8 else None
        with (
            mock.patch.object(model, "_VERIFY_DENSE_FP8", on),
            mock.patch.object(dense, "verify_qkv", fake("qkv")),
            mock.patch.object(dense, "verify_o", fake("o")),
            mock.patch.object(dense, "verify_unpool", fake("unpool")),
            mock.patch.object(dense, "_flydsl_bpreshuffle", return_value=object()),
            # The fused QKV-cache kernels run wherever ROCm is (their switches are gone from main).
            mock.patch.object(model, "_IS_ROCM", fused_qkv),
            mock.patch.object(
                model, "qkv_proj_norm_rope_kv_write", side_effect=fused_projection
            ),
            mock.patch.object(model, "qk_norm_rope_kv_write", side_effect=fused_qk_kv),
            mock.patch.object(model, "_prefill_fp8_rows", return_value=False),
            mock.patch.object(model, "fp8_gemm_applies", return_value=False),
            mock.patch.object(model, "tensor_model_parallel_all_reduce", all_reduce),
            mock.patch.object(model, "get_forward", return_value=forward_flags),
            mock.patch.object(
                model, "_dense_linear", side_effect=lambda t, lin, **kw: lin(t)[0]
            ),
        ):
            batch = types.SimpleNamespace(forward_mode=mode)
            out = attn.forward(torch.arange(m), x, batch, reduce=reduce, x_fp8=rows_fp8)
            self.assertEqual(tuple(out.shape), (m, self.HIDDEN))
            moe.unpool(
                torch.zeros(m, self.POOLED, dtype=torch.bfloat16),
                verify=mode == ForwardMode.TARGET_VERIFY,
            )
        return calls, len(reduces), attn, moe

    def test_each_projection_takes_only_its_rows(self):
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.model_executor.forward_mode import ForwardMode

        rows = {"qkv": dense.QKV_ROWS, "o": dense.O_ROWS, "unpool": dense.UNPOOL_ROWS}
        for m in sorted(set().union(*rows.values())):
            with self.subTest(m=m):
                calls, reduces, attn, moe = self._run(
                    on=True, mode=ForwardMode.TARGET_VERIFY, m=m
                )
                want = [p for p in ("qkv", "o", "unpool") if m in rows[p]]
                self.assertEqual(calls, want)
                linears = {
                    "qkv": attn.qkv_proj,
                    "o": attn.o_proj,
                    "unpool": moe.post_expert_proj,
                }
                for p, linear in linears.items():
                    self.assertEqual(linear.direct, 0 if p in want else 1, p)
                # O is all-reduced once, explicitly on its FP8 route or inside RowParallelLinear on its own
                self.assertEqual(reduces, 1 if "o" in want else 0)

    def test_other_rows_modes_and_switch_off_keep_their_routes(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        cases = {
            "row_32": dict(on=True, mode=ForwardMode.TARGET_VERIFY, m=32),
            "row_72": dict(on=True, mode=ForwardMode.TARGET_VERIFY, m=72),
            "row_112": dict(on=True, mode=ForwardMode.TARGET_VERIFY, m=112),
            "decode": dict(on=True, mode=ForwardMode.DECODE, m=56),
            "extend": dict(on=True, mode=ForwardMode.EXTEND, m=56),
            "switch_off": dict(on=False, mode=ForwardMode.TARGET_VERIFY, m=56),
        }
        for label, kw in cases.items():
            with self.subTest(case=label):
                calls, _, attn, moe = self._run(**kw)
                self.assertEqual(calls, [])
                self.assertEqual(
                    (
                        attn.qkv_proj.direct,
                        attn.o_proj.direct,
                        moe.post_expert_proj.direct,
                    ),
                    (1, 1, 1),
                )

    def test_qkv_needs_the_boundary_fp8_rows(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        calls, _, attn, _ = self._run(
            on=True, mode=ForwardMode.TARGET_VERIFY, m=56, x_fp8=False
        )
        self.assertEqual(calls, ["o", "unpool"])
        self.assertEqual(attn.qkv_proj.direct, 1)

    def test_o_stays_on_row_parallel_linear_where_its_reduction_differs(self):
        from sglang.srt.model_executor.forward_mode import ForwardMode

        for flag in (
            "dp_attention_reduce",
            "decode_attn_tp",
            "sp_active",
            "mlp_reduce_scatter",
            "no_reduce_results",
        ):
            with self.subTest(flag=flag):
                calls, reduces, attn, _ = self._run(
                    on=True, mode=ForwardMode.TARGET_VERIFY, m=56, **{flag: True}
                )
                self.assertEqual(calls, ["qkv", "unpool"])
                self.assertEqual(attn.o_proj.direct, 1)
                self.assertEqual(reduces, 0)

    def test_reductions_are_the_same_with_the_switch_on_and_off(self):
        """The switch changes GEMM kernels only: O's output is reduced the same number of times (explicit TP
        all-reduce, or inside RowParallelLinear, which also picks its reduce-scatter form), at every row, flag, reduce
        and TP size; where the caller reduces later (reduce=False) both return unreduced partials."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.model_executor.forward_mode import ForwardMode

        flags = (
            {},
            {"dp_attention_reduce": True},
            {"decode_attn_tp": True},
            {"sp_active": True},
            {"mlp_reduce_scatter": True},
        )
        rows = sorted(set(dense.QKV_ROWS) | set(dense.O_ROWS) | set(dense.UNPOOL_ROWS))
        for m in rows + [112]:
            for flag in flags:
                for reduce in (True, False):
                    for tp_size in (1, 4):
                        got = {}
                        for on in (False, True):
                            _, explicit, attn, _ = self._run(
                                on=on,
                                mode=ForwardMode.TARGET_VERIFY,
                                m=m,
                                reduce=reduce,
                                tp_size=tp_size,
                                **flag,
                            )
                            # RowParallelLinear calls that reduce (all-reduce or reduce-scatter) inside
                            inside = sum(not s for s in attn.o_proj.skips)
                            got[on] = (
                                explicit + (inside if tp_size > 1 else 0),
                                inside,
                            )
                        with self.subTest(m=m, flag=flag, reduce=reduce, tp=tp_size):
                            self.assertEqual(got[True][0], got[False][0])
                            if flag.get("sp_active") or flag.get("mlp_reduce_scatter"):
                                self.assertEqual(got[True][1], got[False][1])

    def _reductions(self, attn, explicit, tp_size):
        # explicit TP all-reduces + RowParallelLinear calls that reduce inside (only at TP > 1)
        inside = sum(not s for s in attn.o_proj.skips)
        return explicit + (inside if tp_size > 1 else 0)

    def _check_paths_on_and_off(self, **kw):
        """At every verify row: the switch routes the same projections as with these paths off, the paths still run
        (fused / deferred calls the same with the switch on and off), and O is reduced the same number of times."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.model_executor.forward_mode import ForwardMode

        rows = {"qkv": dense.QKV_ROWS, "o": dense.O_ROWS, "unpool": dense.UNPOOL_ROWS}
        for m in sorted(set().union(*rows.values())) + [32, 112]:
            for tp_size in (1, 4):
                got = {}
                for on in (False, True):
                    calls, explicit, attn, _ = self._run(
                        on=on,
                        mode=ForwardMode.TARGET_VERIFY,
                        m=m,
                        tp_size=tp_size,
                        **kw,
                    )
                    got[on] = (
                        calls,
                        dict(self.paths),
                        self._reductions(attn, explicit, tp_size),
                        explicit,
                    )
                with self.subTest(m=m, tp=tp_size, **kw):
                    want = [p for p in ("qkv", "o", "unpool") if m in rows[p]]
                    if kw.get("fused_projects") or (kw.get("fused_qkv") and m <= 32):
                        # the fused QKV-cache projection serves these rows ahead of the verify route
                        want = [p for p in want if p != "qkv"]
                    self.assertEqual(got[True][0], want)
                    self.assertEqual(got[False][0], [])
                    self.assertEqual(got[True][1], got[False][1])
                    self.assertEqual(got[True][2], got[False][2])
                    self.assertEqual(
                        got[True][3], 1 if "o" in want and tp_size > 1 else 0
                    )
        return got

    def test_fused_qkv_cache_on(self):
        """The fused QKV-cache projection takes <= 32 rows (where QKV has no verify route), so at 40-64 rows QKV still
        routes and its K/V go to the cache through the fused QK-norm / RoPE kernel; O and the unpooler route as
        without it. Where the fused projection serves the rows, QKV keeps it."""
        got = self._check_paths_on_and_off(fused_qkv=True)
        self.assertEqual(got[True][1]["fused_projection"], 1)
        self.assertEqual(got[True][1]["fused_qk_kv"], 1)
        got = self._check_paths_on_and_off(fused_qkv=True, fused_projects=True)
        self.assertEqual(got[True][1]["fused_qk_kv"], 0)

    def test_verify_reduce_norm_gate_deferral_on(self):
        """With the deferral, the attention partials are merged by the O norm-gate kernel once per call and O's input
        then routes as without it; reductions are unchanged."""
        got = self._check_paths_on_and_off(defer=True)
        self.assertEqual(got[True][1]["partials"], 1)
        got = self._check_paths_on_and_off(defer=True, fused_qkv=True)
        self.assertEqual(got[True][1]["partials"], 1)

    def test_folded_unpooler_takes_the_same_route(self):
        """Where the FFN boundary folds the unpooler (unpool_partials), the verify rows run the same GEMM as unpool;
        other rows, modes and the switch off keep the split-K partials route."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.rocm_muse_spark import model

        moe = _bare(model.MuseSpark1xMoE)
        moe.post_expert_proj = _Linear(self.HIDDEN, self.POOLED)
        for m in sorted(set(dense.UNPOOL_ROWS) | {32, 72, 112}):
            for on, verify in ((True, True), (True, False), (False, True)):
                routed, partials = [], []
                with (
                    mock.patch.object(model, "_VERIFY_DENSE_FP8", on),
                    mock.patch.object(
                        dense, "_flydsl_bpreshuffle", return_value=object()
                    ),
                    mock.patch.object(
                        dense,
                        "verify_unpool",
                        side_effect=lambda x, w: routed.append(x.shape[0]) or x,
                    ),
                    mock.patch.object(
                        model,
                        "_unpool_partials",
                        side_effect=lambda x, proj: partials.append(x.shape[0]) or x,
                    ),
                ):
                    moe.unpool_partials(
                        torch.zeros(m, self.POOLED, dtype=torch.bfloat16), verify=verify
                    )
                with self.subTest(m=m, on=on, verify=verify):
                    want = on and verify and m in dense.UNPOOL_ROWS
                    self.assertEqual(
                        (routed, partials), ([m], []) if want else ([], [m])
                    )


class TestMuseVerifyDenseFp8MoEForward(CustomTestCase):
    """MuseSpark1xMoE.forward hands the unpooler the verify flag only in target verify without SP, at both returns."""

    HIDDEN, POOLED, M = 8192, 4096, 56

    def _run(self, *, on, target_verify, sp, finalize):
        """(dense unpooler calls, direct unpooler calls) of one MoE forward."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.rocm_muse_spark import model

        calls = []

        def unpool(x, weight):
            calls.append(x.shape[0])
            return torch.zeros(x.shape[0], weight[0].shape[0], dtype=torch.bfloat16)

        moe = _bare(model.MuseSpark1xMoE)
        moe.post_expert_proj = _Linear(self.HIDDEN, self.POOLED)
        moe.pre_expert_norm = None
        moe.post_expert_norm = types.SimpleNamespace(eps=1e-6)
        moe.experts = types.SimpleNamespace()
        moe.expert_load = moe.expert_load_verify = None
        moe.local_expert_start, moe.num_local_experts, moe.tp_size = 0, 4, 1
        moe._finalize_ar = (
            types.SimpleNamespace(applies=lambda rows: True) if finalize else None
        )
        moe.uses_compact_a4 = lambda rows, verify: finalize
        moe.uses_a4w4 = lambda rows, verify: False
        pooled = torch.zeros(self.M, self.POOLED, dtype=torch.bfloat16)
        ids = torch.zeros(self.M, 2, dtype=torch.int32)
        moe.route = lambda hs, **kw: (torch.ones(self.M, 2), ids, pooled, None)
        moe.run_experts = lambda *a: pooled
        with (
            mock.patch.object(model, "_VERIFY_DENSE_FP8", on),
            mock.patch.object(dense, "verify_unpool", unpool),
            mock.patch.object(dense, "_flydsl_bpreshuffle", return_value=object()),
            mock.patch.object(
                model, "_dense_linear", side_effect=lambda t, lin, **kw: lin(t)[0]
            ),
            mock.patch.object(
                model, "_post_expert_norm_args", return_value=(None, None, None)
            ),
            mock.patch.object(
                model,
                "finalize_allreduce",
                types.SimpleNamespace(run_compact_a4_allreduce=lambda *a, **k: pooled),
            ),
            mock.patch.object(
                model, "sp_gather_routed", side_effect=lambda x, i, s, rows: (x, i, s)
            ),
            mock.patch.object(
                model, "sp_reduce_scatter", side_effect=lambda x, padded, push: x
            ),
        ):
            out = moe.forward(
                torch.zeros(self.M, self.HIDDEN), target_verify=target_verify, sp=sp
            )
        self.assertEqual(tuple(out.shape), (self.M, self.HIDDEN))
        return len(calls), moe.post_expert_proj.direct

    def test_unpool_verify_routing_at_both_returns(self):
        sp = types.SimpleNamespace(verify=True, padded=self.M)
        cases = (
            # (switch, target_verify, sp, finalize) -> routed
            ((True, True, None, False), True),
            ((True, True, None, True), True),
            ((True, True, sp, False), False),
            ((True, False, None, False), False),
            ((True, False, None, True), False),
            ((False, True, None, False), False),
            ((False, True, None, True), False),
        )
        for (on, target_verify, sp_, finalize), routed in cases:
            with self.subTest(
                on=on,
                target_verify=target_verify,
                sp=sp_ is not None,
                finalize=finalize,
            ):
                dense_calls, direct = self._run(
                    on=on, target_verify=target_verify, sp=sp_, finalize=finalize
                )
                self.assertEqual((dense_calls, direct), (1, 0) if routed else (0, 1))


class TestMuseVerifyDenseFp8UnpoolCopy(CustomTestCase):
    """The unpooler's preshuffled FP8 copy: made for the TP4 shape only, rewritten in place on a weight reload (CUDA
    graphs captured before the reload keep reading these addresses)."""

    def test_copy_shape_gate_and_in_place_reload(self):
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )
        from sglang.srt.rocm_muse_spark import model

        shuffle = types.ModuleType("aiter.ops.shuffle")
        shuffle.shuffle_weight = lambda w, layout: w.clone()
        linear = torch.nn.Linear(4096, 8192, bias=False, dtype=torch.bfloat16)
        linear.verify_dense_weight = None
        other = torch.nn.Linear(2048, 8192, bias=False, dtype=torch.bfloat16)
        other.verify_dense_weight = None
        with mock.patch.dict(sys.modules, {"aiter.ops.shuffle": shuffle}):
            self.assertEqual(model._prepare_verify_dense_unpool(None), 0)
            self.assertEqual(model._prepare_verify_dense_unpool(other), 0)
            self.assertIsNone(other.verify_dense_weight)
            # FP8 copy + FP32 channel scales
            self.assertEqual(
                model._prepare_verify_dense_unpool(linear), 8192 * 4096 + 8192 * 4
            )
            wsh, ws = linear.verify_dense_weight
            self.assertEqual((wsh.dtype, tuple(wsh.shape)), (F8, (8192, 4096)))
            first = ws.clone()
            with torch.no_grad():
                linear.weight.mul_(2)
            # a reload allocates nothing
            self.assertEqual(model._prepare_verify_dense_unpool(linear), 0)
            self.assertIs(linear.verify_dense_weight[0], wsh)
            self.assertIs(linear.verify_dense_weight[1], ws)
            torch.testing.assert_close(ws, 2 * first)
            # a direct tensor update (no post_load_weights) leaves the copy equal to a fresh load's, in place
            holder = torch.nn.Module()
            holder.unpool = linear
            new = torch.randn(8192, 4096, dtype=torch.bfloat16)
            _model_load_weights_direct(holder, [("unpool.weight", new)])
            fresh = torch.nn.Linear(4096, 8192, bias=False, dtype=torch.bfloat16)
            fresh.verify_dense_weight = None
            with torch.no_grad():
                fresh.weight.copy_(new)
            model._prepare_verify_dense_unpool(fresh)
        self.assertIs(linear.verify_dense_weight[0], wsh)
        self.assertIs(linear.verify_dense_weight[1], ws)
        for copy, expected in zip(
            linear.verify_dense_weight, fresh.verify_dense_weight
        ):
            self.assertTrue(torch.equal(_raw(copy), _raw(expected)))


class TestMuseDenseFp8WeightCopies(CustomTestCase):
    """Which linear layers keep an FP8 copy under each switch, and a reload rewriting a copy in place."""

    def test_o_copy_whenever_prefill_or_verify_reads_it(self):
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.rocm_muse_spark import model

        rows = torch.empty(56, dense.O_SHAPE[1], dtype=torch.bfloat16, device="meta")
        o_copy = (
            torch.empty(dense.O_SHAPE, dtype=F8, device="meta"),
            torch.empty(dense.O_SHAPE[0], dtype=torch.float32, device="meta"),
        )
        for prefill, verify in itertools.product((False, True), repeat=2):
            with self.subTest(prefill=prefill, verify=verify):
                shapes = model._dense_fp8_weight_shapes(prefill=prefill, verify=verify)
                self.assertIn(dense.QKV_SHAPE, shapes)
                copy = o_copy if dense.O_SHAPE in shapes else None
                # the verify O GEMM can serve 56 rows exactly when the TP4 O copy is made
                self.assertEqual(dense.o_applies(rows, copy), prefill or verify)

    def test_reload_writes_the_fp8_copy_in_place(self):
        """A reload's post-processing writes the new (codes, scales) into the previous load's row-major buffers, so
        CUDA graphs captured before it read the new values; any other previous copy is replaced."""
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_weight
        from sglang.srt.layers.quantization import unquant

        weight = torch.randn(64, 32, dtype=torch.bfloat16)
        layer = torch.nn.Module()
        layer.small_m_fp8_weight = before = quantize_weight(weight)
        new = quantize_weight(2 * weight + 1)
        self.assertTrue(unquant._copy_fp8_weight_in_place(layer, new))
        self.assertIs(layer.small_m_fp8_weight, before)
        for copy, expected in zip(before, new):
            self.assertTrue(torch.equal(_raw(copy), _raw(expected)))
        replaced = {
            "first_load": (torch.nn.Module(), new),
            "no_copy_now": (layer, None),
            "preshuffled": (_with_copy((*before, {})), new),
            "other_shape": (_with_copy(quantize_weight(weight[:32])), new),
        }
        for label, (target, fp8) in replaced.items():
            with self.subTest(replaced=label):
                self.assertFalse(unquant._copy_fp8_weight_in_place(target, fp8))


def _with_copy(fp8):
    layer = torch.nn.Module()
    layer.small_m_fp8_weight = fp8
    return layer


class TestMuseVerifyDenseFp8LoadStep(CustomTestCase):
    """The load step refuses deterministic inference and LoRA on the routed projections, keeps the unpooler copies at
    TP4 only, and loads with the unpooler on its route when aiter cannot run the tuned launches."""

    def _run(
        self, *, deterministic=False, tp_size=4, flydsl=True, lora=None, layers=()
    ):
        """(unpooler copies, warm calls); ``flydsl=None`` asks the installed (or patched) aiter."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense
        from sglang.srt.rocm_muse_spark import model

        lm = _bare(model.MuseSparkTextForCausalLM)
        lm.model = types.SimpleNamespace(layers=layers)
        moe_layers = [
            types.SimpleNamespace(post_expert_proj=object()) for _ in range(3)
        ]
        exec_ctx = types.SimpleNamespace(
            deterministic=types.SimpleNamespace(
                enable_deterministic_inference=deterministic
            )
        )
        context = types.SimpleNamespace(is_config_namespace_published=lambda n: True)
        lora = lora or types.SimpleNamespace(
            enable_lora=False, lora_paths=None, lora_target_modules=None
        )
        flydsl_patch = (
            mock.patch.object(dense, "flydsl_available", return_value=flydsl)
            if flydsl is not None
            else contextlib.nullcontext()
        )
        with (
            mock.patch.object(model, "get_context", return_value=context),
            mock.patch.object(model, "get_exec", return_value=exec_ctx),
            mock.patch.object(model, "get_lora", return_value=lora),
            mock.patch.object(
                model,
                "get_parallel",
                return_value=types.SimpleNamespace(tp_size=tp_size),
            ),
            flydsl_patch,
            mock.patch.object(dense, "warm") as warm,
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(
                model, "_prepare_verify_dense_unpool", return_value=1
            ) as copy,
        ):
            lm._prepare_verify_dense_fp8(moe_layers)
        return copy.call_count, warm.call_count

    def test_refuses_deterministic_inference(self):
        with self.assertRaises(ValueError):
            self._run(deterministic=True)

    def test_unpooler_copies_only_at_tp4_with_flydsl(self):
        self.assertEqual(self._run(), (3, 1))
        self.assertEqual(self._run(tp_size=8), (0, 1))
        self.assertEqual(self._run(flydsl=False), (0, 1))

    def test_refuses_lora_on_routed_projections(self):
        def lora(targets, enable=True, paths=None):
            return types.SimpleNamespace(
                enable_lora=enable, lora_paths=paths, lora_target_modules=targets
            )

        refused = {
            "qkv": lora({"qkv_proj"}),
            "q_proj": lora({"self_attn.q_proj", "gate_up_proj"}),
            "o": lora({"o_proj"}),
            "unpooler": lora({"post_expert_proj"}),
            "all": lora({"all"}),
            "all_linear": lora("all-linear"),
            "targets_unset": lora(None, enable=None, paths=["adapter=/a"]),
        }
        allowed = {
            "lora_off": lora(None, enable=False),
            # --enable-lora false wins over --lora-paths (the paths are ignored)
            "lora_disabled_with_paths": lora(None, enable=False, paths=["adapter=/a"]),
            "other_modules": lora({"gate_up_proj", "down_proj"}),
        }
        for label, cfg in refused.items():
            with self.subTest(refused=label):
                with self.assertRaisesRegex(ValueError, "LoRA"):
                    self._run(lora=cfg)
        for label, cfg in allowed.items():
            with self.subTest(allowed=label):
                self.assertEqual(self._run(lora=cfg), (3, 1))

    def test_online_updates_refresh_qkv_and_o_copies(self):
        """After an online update that skips the loader's post-processing (through load_weights, which runs the load
        step, or a direct tensor update, which runs only the refresh hooks), the FP8 copies the verify QKV / O GEMMs
        read equal a fresh quantization of the new weights, in the buffers they had (graphs hold them)."""
        from sglang.kernels.ops.gemm.fp8w_small_m_gemm import quantize_weight
        from sglang.srt.model_executor.model_runner_components.weight_updater import (
            _model_load_weights_direct,
        )

        attn = torch.nn.Module()
        attn.qkv_proj = torch.nn.Linear(64, 96, bias=False, dtype=torch.bfloat16)
        attn.o_proj = torch.nn.Linear(32, 64, bias=False, dtype=torch.bfloat16)
        projs = (attn.qkv_proj, attn.o_proj)
        for linear in projs:
            linear.small_m_fp8_weight = quantize_weight(linear.weight.data)
        layer = torch.nn.Module()
        layer.self_attn = attn
        layers = torch.nn.ModuleList([layer])
        buffers = [linear.small_m_fp8_weight for linear in projs]

        def load_weights():
            with torch.no_grad():
                for p in layers.parameters():
                    p.copy_(torch.randn_like(p))
            self._run(layers=layers)

        def direct():
            _model_load_weights_direct(
                layers,
                [(name, torch.randn_like(p)) for name, p in layers.named_parameters()],
            )

        self._run(layers=layers)
        for route, update in (("load_weights", load_weights), ("direct", direct)):
            update()
            for linear, before in zip(projs, buffers):
                with self.subTest(route=route, shape=tuple(linear.weight.shape)):
                    self.assertIs(linear.small_m_fp8_weight, before)
                    for copy, fresh in zip(before, quantize_weight(linear.weight.data)):
                        self.assertTrue(torch.equal(_raw(copy), _raw(fresh)))

    def test_old_aiter_falls_back_at_load(self):
        """An aiter whose FlyDSL kernel-name parser raises, rejects a tuned name or is missing: the load finishes with
        a warning and no unpooler copies, and the unpooler keeps its route."""
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense

        def raises(name):
            raise ValueError(f"unknown token in {name}")

        def rejects_scheduler(name):
            return None if name.endswith("_off") else (name,)

        gemm = object()
        aiters = {
            "parser_raises": dict(
                _parse_flydsl_kernel_name=raises, gemm_a8w8_bpreshuffle_flydsl=gemm
            ),
            "parser_rejects": dict(
                _parse_flydsl_kernel_name=rejects_scheduler,
                gemm_a8w8_bpreshuffle_flydsl=gemm,
            ),
            "no_flydsl_gemm": dict(_parse_flydsl_kernel_name=lambda n: (n,)),
        }
        self.addCleanup(dense._flydsl_bpreshuffle.cache_clear)
        unpool_x = torch.empty(
            56, dense.UNPOOL_SHAPE[1], dtype=torch.bfloat16, device="meta"
        )
        unpool_w = (
            torch.empty(dense.UNPOOL_SHAPE, dtype=F8, device="meta"),
            torch.empty(dense.UNPOOL_SHAPE[0], dtype=torch.float32, device="meta"),
        )
        for label, attrs in aiters.items():
            gemm_op = types.ModuleType("aiter.ops.gemm_op_a8w8")
            for k, v in attrs.items():
                setattr(gemm_op, k, v)
            with self.subTest(aiter=label):
                dense._flydsl_bpreshuffle.cache_clear()
                with (
                    mock.patch.dict(sys.modules, {"aiter.ops.gemm_op_a8w8": gemm_op}),
                    self.assertLogs(dense.logger, "WARNING"),
                ):
                    self.assertEqual(self._run(flydsl=None), (0, 1))
                    self.assertFalse(dense.unpool_applies(unpool_x, unpool_w))
        # an aiter that parses every tuned name keeps the route
        gemm_op = types.ModuleType("aiter.ops.gemm_op_a8w8")
        gemm_op._parse_flydsl_kernel_name = lambda n: (n,)
        gemm_op.gemm_a8w8_bpreshuffle_flydsl = gemm
        dense._flydsl_bpreshuffle.cache_clear()
        with mock.patch.dict(sys.modules, {"aiter.ops.gemm_op_a8w8": gemm_op}):
            self.assertIs(dense._flydsl_bpreshuffle(), gemm)
            self.assertEqual(self._run(flydsl=None), (3, 1))
            self.assertTrue(dense.unpool_applies(unpool_x, unpool_w))


class TestMuseVerifyDenseFp8Applies(CustomTestCase):
    """fp8w_verify_dense_gemm serves only its rows, shapes and dtypes; anything else keeps the caller's route."""

    def test_operands_outside_the_contract_are_refused(self):
        from sglang.kernels.ops.gemm import fp8w_verify_dense_gemm as dense

        bf16, f32 = torch.bfloat16, torch.float32

        def weight(shape, dtype=F8):
            return (
                torch.empty(shape, dtype=dtype, device="meta"),
                torch.empty(shape[0], dtype=f32, device="meta"),
            )

        def rows(m, k, dtype=bf16):
            return torch.empty(m, k, dtype=dtype, device="meta")

        def fp8_rows(m):
            return (
                rows(m, dense.QKV_SHAPE[1], F8),
                torch.empty(m, dtype=f32, device="meta"),
            )

        qkv_w, o_w, unpool_w = (
            weight(dense.QKV_SHAPE),
            weight(dense.O_SHAPE),
            weight(dense.UNPOOL_SHAPE),
        )
        k_o, k_unpool = dense.O_SHAPE[1], dense.UNPOOL_SHAPE[1]
        for m in dense.QKV_ROWS:
            with self.subTest(proj="qkv", m=m):
                self.assertTrue(dense.qkv_applies(fp8_rows(m), qkv_w, m))
        for m in dense.O_ROWS:
            with self.subTest(proj="o", m=m):
                self.assertTrue(dense.o_applies(rows(m, k_o), o_w))
                self.assertIn(m, dense.O_TRITON)
        with mock.patch.object(dense, "_flydsl_bpreshuffle", return_value=object()):
            for m in dense.UNPOOL_ROWS:
                with self.subTest(proj="unpool", m=m):
                    self.assertTrue(dense.unpool_applies(rows(m, k_unpool), unpool_w))
                    self.assertIn(m, dense.UNPOOL_FLYDSL)
            unpool_refused = {
                "unpool_rows_112": dense.unpool_applies(rows(112, k_unpool), unpool_w),
                "unpool_no_copy": dense.unpool_applies(rows(56, k_unpool), None),
                "unpool_wrong_shape": dense.unpool_applies(rows(56, k_unpool), o_w),
                "unpool_bf16_scales": dense.unpool_applies(
                    rows(56, k_unpool), (unpool_w[0], unpool_w[1].to(bf16))
                ),
            }
        # an aiter without the FlyDSL GEMM or the tuned names: the unpooler keeps its route
        with mock.patch.object(dense, "_flydsl_bpreshuffle", return_value=None):
            unpool_refused["unpool_no_flydsl"] = dense.unpool_applies(
                rows(56, k_unpool), unpool_w
            )
        refused = {
            "qkv_rows_80": dense.qkv_applies(fp8_rows(80), qkv_w, 80),
            "qkv_rows_72": dense.qkv_applies(fp8_rows(72), qkv_w, 72),
            "qkv_no_fp8_rows": dense.qkv_applies(None, qkv_w, 56),
            "qkv_no_fp8_copy": dense.qkv_applies(fp8_rows(56), None, 56),
            "qkv_bf16_copy": dense.qkv_applies(
                fp8_rows(56), weight(dense.QKV_SHAPE, bf16), 56
            ),
            "qkv_tp8_shape": dense.qkv_applies(fp8_rows(56), weight((2304, 8192)), 56),
            "o_rows_32": dense.o_applies(rows(32, k_o), o_w),
            "o_rows_64": dense.o_applies(rows(64, k_o), o_w),
            "o_rows_112": dense.o_applies(rows(112, k_o), o_w),
            "o_fp32_rows": dense.o_applies(rows(56, k_o, f32), o_w),
            "o_wrong_k": dense.o_applies(rows(56, k_unpool), o_w),
            **unpool_refused,
        }
        self.assertEqual([k for k, v in refused.items() if v], [])


if __name__ == "__main__":
    unittest.main()
