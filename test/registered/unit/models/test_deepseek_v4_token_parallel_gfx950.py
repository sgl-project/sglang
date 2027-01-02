"""Row layout and collectives of DeepSeek-V4 token-parallel prefill on gfx950.

Four gloo ranks run the module's layout and collective helpers. Every gathered,
reduce-scattered or selected row must equal the full-row reference bit for bit:
the feature's accuracy rests on all gathers being exact, and on the exit gather
returning exactly the tail rows the rest of the forward reads. Summed values are
small integers, so fp32 / bf16 reductions are exact in any order.

A fake AITER engine checks the start-up path: the reduce-scatter engine is built
with the mesh algorithm and preflighted, and a failed preflight fails the start.
"""

import socket
import sys
import traceback
import unittest
from types import ModuleType, SimpleNamespace
from unittest import mock

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.srt.environ import envs
from sglang.srt.models.deepseek_common.amd import deepseek_v4_token_parallel as tp
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=30, suite="base-a-test-cpu")

WORLD = 4


def _same(a: torch.Tensor, b: torch.Tensor) -> bool:
    """Bitwise equality, any dtype."""
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(
        a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8)
    )


class _GlooCollectives(tp.Collectives):
    """Exact all-gather of raw bytes; reduce-scatter as an fp32 all-reduce and a
    slice (gloo has no reduce-scatter)."""

    name = "gloo"

    def __init__(self):
        self.world = dist.get_world_size()
        self.rank = dist.get_rank()

    def all_gather(self, out, inp):
        o, i = tp.gather_view(out), tp.gather_view(inp.contiguous())
        o = o.view(o.shape[0], -1).view(torch.uint8)
        i = i.view(i.shape[0], -1).view(torch.uint8)
        parts = list(o.chunk(self.world, 0))
        dist.all_gather(parts, i)
        for k, p in enumerate(parts):
            o[k * i.shape[0] : (k + 1) * i.shape[0]].copy_(p)

    def reduce_scatter(self, out, inp):
        full = inp.float().clone()
        dist.all_reduce(full)
        out.copy_(full.chunk(self.world, 0)[self.rank].to(out.dtype))


class _AuxPacker:
    def __init__(self):
        self.buf = None

    def slot(self, like):
        self.buf = torch.empty_like(like)
        return self.buf


def _full(seed, shape, dtype, ints=False):
    g = torch.Generator().manual_seed(seed)
    if ints:
        return torch.randint(-8, 9, shape, generator=g).to(dtype)
    if dtype == torch.uint8:
        return torch.randint(0, 256, shape, generator=g, dtype=torch.int64).to(dtype)
    if dtype == torch.int32:
        return torch.randint(-(2**30), 2**30, shape, generator=g, dtype=torch.int64).to(
            dtype
        )
    if dtype == torch.float8_e4m3fn:
        return (torch.randn(shape, generator=g) * 4).to(dtype)
    return torch.randn(shape, generator=g).to(dtype)


def _state(comm, num_rows):
    return tp.TokenParallelState(num_rows, None, comm, end_layer=20)


def _check_layout(rank, res):
    for T in (2048, 2049, 4095, 12345, 16384, 65, 1):
        lay = tp.RowLayout(T, WORLD, rank)
        spans = [tp.RowLayout(T, WORLD, r).rank_range(r) for r in range(WORLD)]
        covered = [i for lo, hi in spans for i in range(lo, hi)]
        res.append((f"layout T={T} partitions the rows", covered == list(range(T))))
        res.append(
            (
                f"layout T={T} alignment",
                lay.padded % (WORLD * tp.ROW_ALIGN) == 0
                and lay.local % tp.ROW_ALIGN == 0,
            )
        )
        if T >= 2048:
            res.append(
                (f"layout T={T} rows on every rank", all(hi > lo for lo, hi in spans))
            )


def _check_gathers(comm, res):
    for T, dtype, tail in (
        (2049, torch.bfloat16, (4, 8)),
        (2050, torch.float32, (16,)),
        (2051, torch.float8_e4m3fn, (64,)),
        (2052, torch.uint8, (10,)),
        (2053, torch.int32, (7,)),
    ):
        x = _full(T, (T, *tail), dtype)
        st = _state(comm, T)
        got = st.gather(st.scatter(x))
        res.append((f"gather {dtype} T={T}", _same(got[:T], x)))
        res.append(
            (
                f"gather {dtype} T={T} zero padding",
                bool((got[T:].view(torch.uint8) == 0).all()),
            )
        )

    # The attention latent: fp8 q codes, a strided bf16 kv slice and ue8m0 scales.
    T = 3001
    qkv = _full(1, (T, 96), torch.bfloat16)
    q8 = _full(2, (T, 64), torch.float8_e4m3fn)
    sc = _full(3, (T, 2), torch.uint8)
    st = _state(comm, T)
    packer = tp.RowPacker(
        [("q", (64,), q8.dtype), ("kv", (32,), qkv.dtype), ("scale", (2,), sc.dtype)]
    )
    got = st.gather_packed(
        packer,
        {"q": st.scatter(q8), "kv": st.scatter(qkv)[:, 64:], "scale": st.scatter(sc)},
    )
    res.append(("packed row is 16-byte aligned", packer.row_bytes % 16 == 0))
    res.append(("packed q", _same(got["q"][:T].contiguous(), q8)))
    res.append(
        (
            "packed strided kv",
            _same(got["kv"][:T].contiguous(), qkv[:, 64:].contiguous()),
        )
    )
    res.append(("packed scale", _same(got["scale"][:T].contiguous(), sc)))


def _check_reduce_scatter(comm, rank, res):
    for T in (2048, 2051):
        partials = [
            _full(100 + r + T, (T, 24), torch.bfloat16, ints=True) for r in range(WORLD)
        ]
        total = torch.stack([p.float() for p in partials]).sum(0).to(torch.bfloat16)
        st = _state(comm, T)
        out = st.reduce_scatter(partials[rank])
        real = st.hi - st.lo
        res.append((f"reduce_scatter T={T}", _same(out[:real], total[st.lo : st.hi])))
        res.append(
            (f"reduce_scatter T={T} zero padding", bool((out[real:] == 0).all()))
        )


def _check_tail_exit(comm, res):
    ext = [700, 5, 1300, 129, 1, 2000]
    tails = [128, 5, 128, 128, 1, 128]
    rows = tp.tail_global_rows(ext, tails)
    starts = [sum(ext[:b]) for b in range(len(ext))]
    ref_rows = [s + n - t + j for s, n, t in zip(starts, ext, tails) for j in range(t)]
    res.append(("tail_global_rows", rows == ref_rows))

    T, H = sum(ext), 16
    pieces = {
        "residual": _full(7, (T, 4, H), torch.bfloat16),
        "pre": _full(8, (T, 4), torch.float32),
        "input": _full(9, (T, H), torch.bfloat16),
    }
    st = _state(comm, T)
    got = st.gather_selected({k: st.scatter(v) for k, v in pieces.items()}, rows)
    idx = torch.tensor(rows)
    for k, v in pieces.items():
        res.append((f"exit gather {k}", _same(got[k], v.index_select(0, idx))))
    per_rank, cmax = st.layout.selection(rows)
    res.append(("tail rows straddle ranks", sum(1 for p in per_rank if p) >= 2))
    res.append(("exit gather moves only the tail rows", WORLD * cmax < T // 4))
    try:
        st.layout.selection([5, 3])
        res.append(("unsorted rows rejected", False))
    except ValueError:
        res.append(("unsorted rows rejected", True))

    # DSpark capture: the stream mean on local rows, gathered for the draft's rows.
    def mean_fn(x, out):
        out.copy_(x.float().mean(1).to(out.dtype))

    ref = torch.empty((T, H), dtype=torch.bfloat16)
    mean_fn(pieces["residual"], ref)
    hc = SimpleNamespace(residual=st.scatter(pieces["residual"]))
    fb = SimpleNamespace(extend_seq_lens_cpu=ext)
    for name, tail, want in (
        (
            "aux mean, tail rows",
            SimpleNamespace(extend_seq_lens_cpu=tails),
            ref.index_select(0, idx),
        ),
        ("aux mean, all rows", None, ref),
    ):
        packer = _AuxPacker()
        tp.capture_dspark_aux(st, hc, tail, fb, packer, mean_fn=mean_fn)
        res.append((name, _same(packer.buf, want)))


def _check_toy_layer(comm, rank, res):
    """Local projection, exact gather, a row-mixing op on all rows, a TP-sharded
    output projection with reduce-scatter and the tail-row exit equal the
    replicated layer with an all-reduce."""
    T, H, K = 2051, 32, 8
    x = _full(20, (T, H), torch.float32, ints=True)
    w_in = _full(21, (H, K), torch.float32, ints=True)
    w_out = [_full(30 + r, (K, H), torch.float32, ints=True) for r in range(WORLD)]
    ref = torch.cumsum(x @ w_in, 0) @ torch.stack(w_out).sum(0) + x

    st = _state(comm, T)
    x_loc = st.scatter(x)
    lat = st.gather(x_loc @ w_in)[:T]
    out_loc = st.reduce_scatter(torch.cumsum(lat, 0) @ w_out[rank]) + x_loc
    sel = tp.tail_global_rows([1000, 1051], [128, 1051])
    out = st.gather_selected({"h": out_loc}, sel)["h"]
    res.append(
        ("toy layer == replicated", _same(out, ref.index_select(0, torch.tensor(sel))))
    )


def _worker(rank, port, queue):
    try:
        dist.init_process_group(
            "gloo",
            init_method=f"tcp://127.0.0.1:{port}",
            rank=rank,
            world_size=WORLD,
        )
        comm = _GlooCollectives()
        res = []
        _check_layout(rank, res)
        _check_gathers(comm, res)
        _check_reduce_scatter(comm, rank, res)
        _check_tail_exit(comm, res)
        _check_toy_layer(comm, rank, res)
        dist.barrier()
        dist.destroy_process_group()
        queue.put((rank, res, None))
    except Exception:
        queue.put((rank, None, traceback.format_exc()))


class TestTokenParallelLayout(unittest.TestCase):
    def test_rows_and_collectives_are_exact(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        ctx = mp.get_context("spawn")
        queue = ctx.Queue()
        procs = [
            ctx.Process(target=_worker, args=(r, port, queue)) for r in range(WORLD)
        ]
        for p in procs:
            p.start()
        out = [queue.get(timeout=300) for _ in procs]
        for p in procs:
            p.join(60)
        errors = [e for _, _, e in out if e]
        self.assertFalse(errors, errors[0] if errors else "")
        for rank, res, _ in out:
            for name, ok in res:
                with self.subTest(rank=rank, check=name):
                    self.assertTrue(ok)


class _FakeFlyQuickAllReduce:
    """ROCm/aiter#7444's FlyQuickAllReduce on CPU: algorithm is keyword-only and
    required, and compile_sp checks reduce_scatter's size rules."""

    preflight_error = None

    def __init__(
        self, *, group, device, rank, world_size, inbox_memory="auto", algorithm
    ):
        if algorithm != "mesh":
            raise ValueError(f"reduce_scatter needs the mesh algorithm: {algorithm}")
        self.device = torch.device("cpu")
        self.world_size = world_size
        self.preflighted = False

    def compile_sp(self, full, shard):
        full_bytes = full.numel() * full.element_size()
        shard_bytes = shard.numel() * shard.element_size()
        if full_bytes != self.world_size * shard_bytes or full_bytes % (32 << 10):
            raise ValueError(f"sizes {tuple(full.shape)} / {tuple(shard.shape)}")
        if self.preflight_error is not None:
            raise self.preflight_error
        self.preflighted = True


def _model(
    *, local_layers, late_layer_start, num_layers, start_layer=0, end_layer=None
):
    """What the start-up check reads of a model: its decoder layers (the slots of
    other pipeline stages are placeholders without an mlp) and the region's end."""
    end_layer = num_layers if end_layer is None else end_layer
    layers = [
        (
            SimpleNamespace(
                mlp=SimpleNamespace(
                    experts_local=object() if i in local_layers else None
                )
            )
            if start_layer <= i < end_layer
            else SimpleNamespace()
        )
        for i in range(num_layers)
    ]
    return SimpleNamespace(
        config=SimpleNamespace(hidden_size=4096, model_type="deepseek_v41"),
        layers=layers,
        start_layer=start_layer,
        end_layer=end_layer,
        late_layer_start=late_layer_start,
    )


class TestReduceScatterStartUp(unittest.TestCase):
    def setUp(self):
        quick_allreduce = ModuleType("aiter.ops.flydsl.quick_allreduce")
        quick_allreduce.FlyQuickAllReduce = _FakeFlyQuickAllReduce
        self.group = SimpleNamespace(world_size=WORLD, rank_in_group=1, cpu_group=None)
        runtime_context = ModuleType("sglang.srt.runtime_context")
        runtime_context.get_parallel = lambda: SimpleNamespace(tp_group=self.group)
        modules = {
            "aiter": ModuleType("aiter"),
            "aiter.ops": ModuleType("aiter.ops"),
            "aiter.ops.flydsl": ModuleType("aiter.ops.flydsl"),
            "aiter.ops.flydsl.quick_allreduce": quick_allreduce,
            "sglang.srt.runtime_context": runtime_context,
        }
        for patcher in (
            mock.patch.dict(sys.modules, modules),
            mock.patch.object(torch.cuda, "current_device", return_value=0),
            mock.patch.object(tp, "_INT4_RS_ENGINE", None),
            mock.patch.object(tp, "_COMM", None),
            mock.patch.object(_FakeFlyQuickAllReduce, "preflight_error", None),
        ):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.model = _model(local_layers=(), late_layer_start=1, num_layers=2)

    def test_engine_builds_with_the_mesh_algorithm(self):
        """#7444's constructor requires algorithm: without it the build raised
        TypeError and the server ran without token-parallel prefill."""
        self.assertIsInstance(
            tp._int4_reduce_scatter_engine(self.group), _FakeFlyQuickAllReduce
        )

    def test_failed_preflight_fails_the_start(self):
        """A preflight that fails (JIT build, residency) must stop the start, not
        raise in the first reduce_scatter of a live prefill."""
        _FakeFlyQuickAllReduce.preflight_error = RuntimeError("residency check")
        with mock.patch.object(tp, "_static_ineligible", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "aiter#7444"):
                tp.check_at_start_up(self.model)
        self.assertIsNone(tp._COMM)

    def test_start_up_check_follows_the_static_check(self):
        """A model the static check refuses (V4-Flash, TP 1) builds nothing; an
        accepted one gets preflighted collectives for its prefills."""
        with mock.patch.object(tp, "_static_ineligible", return_value="tp 1"):
            tp.check_at_start_up(self.model)
        self.assertIsNone(tp._INT4_RS_ENGINE)
        self.assertIsNone(tp._COMM)
        with mock.patch.object(tp, "_static_ineligible", return_value=None):
            tp.check_at_start_up(self.model)
        self.assertTrue(tp._COMM._engine.preflighted)

    def test_a_local_expert_copy_at_the_region_end_stops_the_start(self):
        """Copies are placed from the config before the model exists; one at or after
        the built model's late_layer_start would never run."""
        with mock.patch.object(tp, "_static_ineligible", return_value=None):
            tp.check_at_start_up(
                _model(local_layers={3}, late_layer_start=4, num_layers=6)
            )
            with self.assertRaisesRegex(RuntimeError, r"layers \[4\]"):
                tp.check_at_start_up(
                    _model(local_layers={3, 4}, late_layer_start=4, num_layers=6)
                )

    def test_a_refused_pipeline_stage_declines_without_reading_other_stages(self):
        """A refused model must only decline: with pipeline parallelism the layer
        list holds placeholders for the other stages, with or without the
        local-experts switch."""
        stage = _model(local_layers=(), late_layer_start=4, num_layers=6, start_layer=3)
        for num_local in (0, 20):
            with (
                self.subTest(num_local=num_local),
                envs.SGLANG_DSV4_TOKEN_PARALLEL_LOCAL_MOE_LAYERS.override(num_local),
                mock.patch.object(tp, "_static_ineligible", return_value="tp 1"),
                mock.patch.object(tp, "local_experts_refusal", return_value="tp 1"),
            ):
                tp.check_at_start_up(stage)
        self.assertIsNone(tp._COMM)


class TestLocalExpertsPlacement(unittest.TestCase):
    """A copy costs a layer's experts on every rank: none may be built for a launch
    whose every prefill falls back."""

    CONFIG = SimpleNamespace(model_type="deepseek_v41", kv_source_layer_ids=[4, 12, 20])

    def _keeps(self, layer_id, *, num_local=20, **changes):
        launch = dict(
            prefill=True,
            gfx950=True,
            model_type="deepseek_v41",
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
            pp_size=1,
            a2a_none=True,
            bounded_replay=True,
            shared_expert_fusion=True,
            mega_mhc_prefill=True,
            moe_quant_once=False,
            dspark_spec=False,
            dspark_switch=False,
            unified_kv=False,
            bf16_kv_source=False,
            gluon_runner=False,
        )
        launch.update(changes)
        tp_size = WORLD
        attn_tp_size = tp_size // launch["attn_dp_size"] // launch["attn_cp_size"]
        runtime_context = ModuleType("sglang.srt.runtime_context")
        runtime_context.get_parallel = lambda: SimpleNamespace(
            tp_size=tp_size,
            attn_tp_size=attn_tp_size,
            attn_dp_size=launch["attn_dp_size"],
            attn_cp_size=launch["attn_cp_size"],
            moe_tp_size=tp_size // launch["moe_ep_size"],
            moe_ep_size=launch["moe_ep_size"],
            pp_group=SimpleNamespace(world_size=launch["pp_size"]),
        )
        runtime_context.get_exec = lambda: SimpleNamespace(
            features=SimpleNamespace(
                enable_decoder_swa_bounded_replay=launch["bounded_replay"]
            ),
            moe=SimpleNamespace(
                enforce_shared_experts_fusion=launch["shared_expert_fusion"]
            ),
        )
        moe = ModuleType("sglang.srt.layers.moe")
        moe.get_moe_a2a_backend = lambda: SimpleNamespace(
            is_none=lambda: launch["a2a_none"]
        )
        moe_utils = ModuleType("sglang.srt.layers.moe.utils")
        moe_utils.get_moe_runner_backend = lambda: SimpleNamespace(
            is_gluon=lambda: launch["gluon_runner"]
        )
        kv_gate = ModuleType("sglang.srt.layers.attention.dsv4.unified_kv_gate")
        kv_gate.is_unified_kv_triton = lambda: launch["unified_kv"]
        memory_pool = ModuleType("sglang.srt.mem_cache.deepseek_v4_memory_pool")
        memory_pool.is_dspark_spec = lambda: launch["dspark_spec"]
        utils = ModuleType("sglang.srt.utils")
        utils.is_hip = utils.is_gfx95_supported = lambda: launch["gfx950"]
        modules = {
            "sglang.srt.runtime_context": runtime_context,
            "sglang.srt.layers.moe": moe,
            "sglang.srt.layers.moe.utils": moe_utils,
            "sglang.srt.layers.attention.dsv4.unified_kv_gate": kv_gate,
            "sglang.srt.mem_cache.deepseek_v4_memory_pool": memory_pool,
            "sglang.srt.utils": utils,
        }
        config = SimpleNamespace(
            **vars(self.CONFIG) | {"model_type": launch["model_type"]}
        )
        with (
            mock.patch.dict(sys.modules, modules),
            envs.SGLANG_DSV4_TOKEN_PARALLEL_PREFILL.override(launch["prefill"]),
            envs.SGLANG_DSV4_TOKEN_PARALLEL_LOCAL_MOE_LAYERS.override(num_local),
            envs.SGLANG_DSV4_TOKEN_PARALLEL_DSPARK.override(launch["dspark_switch"]),
            envs.SGLANG_OPT_DSV41_MEGA_MHC_PREFILL.override(launch["mega_mhc_prefill"]),
            envs.SGLANG_OPT_MOE_QUANT_ONCE.override(launch["moe_quant_once"]),
            envs.SGLANG_DSV4_USE_BF16_KV_QUANT_SOURCE.override(
                launch["bf16_kv_source"]
            ),
        ):
            return tp.keeps_local_experts(config, layer_id)

    def test_copies_cover_the_requested_layers_of_the_region(self):
        self.assertTrue(self._keeps(0))
        self.assertTrue(self._keeps(19))
        self.assertFalse(self._keeps(20))
        self.assertTrue(self._keeps(5, num_local=6))
        self.assertFalse(self._keeps(6, num_local=6))
        self.assertFalse(self._keeps(0, num_local=0))
        # DSpark capture is fine once its own switch is on
        self.assertTrue(self._keeps(0, dspark_spec=True, dspark_switch=True))

    def test_no_copy_for_a_launch_that_always_falls_back(self):
        refusals = [
            dict(prefill=False),
            dict(gfx950=False),
            dict(model_type="deepseek_v4"),
            dict(attn_dp_size=WORLD),
            dict(attn_cp_size=2),
            dict(moe_ep_size=2),
            dict(pp_size=2),
            dict(a2a_none=False),
            dict(bounded_replay=False),
            dict(shared_expert_fusion=False),
            dict(mega_mhc_prefill=False),
            dict(moe_quant_once=True),
            dict(dspark_spec=True),
            dict(unified_kv=True),
            dict(bf16_kv_source=True),
            dict(gluon_runner=True),
        ]
        for refusal in refusals:
            with self.subTest(refusal=refusal):
                self.assertFalse(self._keeps(0, **refusal))


class TestStaticCheck(unittest.TestCase):
    def test_process_wide_refusals(self):
        """TP 1, DP / CP attention and a2a MoE must be refused by the static check:
        the start-up check builds the AITER engine for every model it accepts."""
        model = SimpleNamespace(
            config=SimpleNamespace(model_type="deepseek_v41"),
            hc_pre_from_prev_sublayer=False,
        )
        pure_tp = dict(
            tp_size=WORLD, attn_tp_size=WORLD, attn_dp_size=1, attn_cp_size=1
        )
        cases = [
            ("tp 1", dict(pure_tp, tp_size=1, attn_tp_size=1), True),
            (
                "DP / CP attention",
                dict(pure_tp, attn_tp_size=1, attn_dp_size=WORLD),
                True,
            ),
            ("DP / CP attention", dict(pure_tp, attn_cp_size=2), True),
            ("a2a MoE", pure_tp, False),
            ("needs the hc_pre_from_prev layer loop", pure_tp, True),
        ]
        utils = ModuleType("sglang.srt.utils")
        utils.is_hip = utils.is_gfx95_supported = lambda: True
        for want, parallel, a2a_none in cases:
            runtime_context = ModuleType("sglang.srt.runtime_context")
            runtime_context.get_parallel = lambda p=parallel: SimpleNamespace(**p)
            moe = ModuleType("sglang.srt.layers.moe")
            moe.get_moe_a2a_backend = lambda n=a2a_none: SimpleNamespace(
                is_none=lambda: n
            )
            modules = {
                "sglang.srt.runtime_context": runtime_context,
                "sglang.srt.layers.moe": moe,
                "sglang.srt.utils": utils,
            }
            with (
                self.subTest(want=want, parallel=parallel),
                mock.patch.dict(sys.modules, modules),
            ):
                self.assertEqual(tp._static_check(model), want)


class TestStateScope(unittest.TestCase):
    def test_state_is_per_batch_and_cleared_on_errors(self):
        """A layer that raises inside the region must not leave a state that a
        later batch's wo_b would reduce-scatter with."""
        batch, other = object(), object()
        with mock.patch.object(tp, "_ACTIVE", SimpleNamespace(forward_batch=batch)):
            self.assertIsNotNone(tp.token_parallel_state(batch))
            self.assertIsNone(tp.token_parallel_state(other))
            with self.assertRaises(ValueError):
                with tp.layer_loop_scope():
                    raise ValueError("layer failed")
            self.assertIsNone(tp.token_parallel_state(batch))


if __name__ == "__main__":
    unittest.main()
