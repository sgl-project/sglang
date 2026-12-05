"""gfx950 TP4 boundary kernel: all-reduce + residual add + Gemma RMSNorm + fp8 quant in one launch.

Switch part (no GPU work, but it imports the ROCm/AITER stack of the MI35x suite): the switches default off, reject garbage, and their row limits reject values outside the range the
kernel's inboxes allow; an AITER without IPCBufferPool.open_peer_buffers declines the fusion with a warning.

GPU part (four GPUs, TP4, one process per rank on AITER's custom all-reduce; skipped off gfx950):
* The one-shot (1-64 rows) and the two-shot (17-128 rows, which the default SGLANG_OPT_MINIMAX_AR_NORM_QUANT_ONE_SHOT_MAX_ROWS
  of 16 sends every batch of 17-128 rows to), each chosen explicitly, including row counts that are not a multiple of 4
  (the two-shot reduces row i on rank i % 4, so the ranks own unequal row counts): the fused kernel is compared with an
  exact reference, the four ranks' inputs summed in rank order in fp32 and rounded once to bf16, then
  gemma_add_rmsnorm_fp8. The residual output must match bit for bit; the bf16 norm within one bf16 ulp (the kernel's
  sum-of-squares reduction order differs from the norm kernel's), the fp8 codes within one code, the per-token scales
  within one bf16 step (2^-7 relative: the scale is the row's amax, and the amax element may be a norm value one ulp
  away). It is also compared with AITER's all-reduce followed by gemma_add_rmsnorm_fp8, which is what runs without the
  switch. A negative control (one rank's input changed after the reference was taken) must not match.
* Stress: for each row count, 5,000 replays of a captured graph while a matmul loop runs on a second stream and the
  ranks start skewed (a few microseconds every fifth replay, and one rank held for about 20 ms every 500 replays,
  rotating, so the others wait on its data), every output compared bitwise with the first replay's, which is
  compared with the reference.
* Stream hand-over: eager launches on a side stream (as graph_capture() runs its warm-up forwards), then on the default
  stream, then on the side stream again, then graph replays on the default stream followed by an eager launch on the
  side stream (a re-capture after replays): none raises and every launch gives the same bytes.
Not covered: how a rank skew larger than one round arises: the protocol does not allow it (a rank's round n + 1 needs every peer's
round n + 1 data), so the long hold above is the largest skew a test can produce.
"""

import os
import queue as queue_module
import time
import unittest
from contextlib import ExitStack, contextmanager
from unittest import mock

import torch
import torch.multiprocessing as mp

from sglang.srt.utils import is_gfx95_supported
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

# backend-specific: the kernel is gfx950 HIP IPC; the suite's MI35x box supplies 4 GPUs
register_amd_ci(est_time=120, suite="base-c-test-large-8-gpu-amd-mi35x")

TP, HIDDEN, EPS = 4, 6144, 1e-6
# (rows, two_shot): the one-shot up to its inbox's 64 rows; the two-shot from 17 rows (the default one-shot limit is
# 16) to 128, with 17, 18, 63, 65 and 127 rows not a multiple of 4 (unequal row ownership across the ranks).
CASES = (
    (1, False),
    (2, False),
    (4, False),
    (8, False),
    (16, False),
    (17, False),
    (64, False),
    (17, True),
    (18, True),
    (32, True),
    (63, True),
    (64, True),
    (65, True),
    (112, True),
    (127, True),
    (128, True),
)
STRESS_REPLAYS = 5000
STRESS_CASES = (
    (1, False),
    (8, False),
    (16, False),
    (17, True),
    (63, True),
    (65, True),
    (112, True),
    (127, True),
    (128, True),
)

SWITCHES = ("SGLANG_OPT_MINIMAX_AR_NORM_QUANT",)
LIMITS = (  # switch, values that must be rejected
    ("SGLANG_OPT_MINIMAX_AR_NORM_QUANT_ONE_SHOT_MAX_ROWS", ("0", "-1", "65")),
    ("SGLANG_OPT_MINIMAX_AR_NORM_QUANT_MAX_ROWS", ("0", "-5", "129", "15")),
)


@contextmanager
def env_values(values):
    """Set (value) or unset (None) each switch through envs.X.override() / clear(), restored on exit."""
    from sglang.srt.environ import envs

    with ExitStack() as stack:
        for name, value in values.items():
            field = getattr(envs, name)
            if value is None:
                old = os.environ.get(name)
                field.clear()
                if old is not None:
                    stack.callback(field.set, old)
            else:
                stack.enter_context(field.override(value))
        yield


class TestArNormQuantSwitches(CustomTestCase):
    def setUp(self):
        from sglang.srt.layers.layer_boundary.fusions import all_reduce_norm_quant as m

        self.m = m
        m.config.cache_clear()
        self.addCleanup(m.config.cache_clear)

    def test_defaults(self):
        from sglang.srt.environ import envs

        for name in SWITCHES:
            with env_values({name: None}):
                self.assertIs(getattr(envs, name).get(), False, name)
        cfg = self.m.config()
        self.assertEqual((cfg.one_shot_max_rows, cfg.max_rows), (16, 128))

    def test_garbage_is_rejected(self):
        from sglang.srt.environ import envs

        for name in SWITCHES:
            with env_values({name: "maybe"}):
                with self.assertRaises(ValueError, msg=name):
                    getattr(envs, name).get()
        with env_values({LIMITS[0][0]: "sixteen"}):
            with self.assertRaises(ValueError):
                self.m.config()

    def test_limits_are_rejected(self):
        for name, bad in LIMITS:
            for value in bad:
                self.m.config.cache_clear()
                with env_values({name: value}):
                    with self.assertRaises(ValueError, msg=f"{name}={value}") as cm:
                        self.m.config()
                    self.assertIn(name, str(cm.exception))

    def test_limits_accept_their_edges(self):
        edges = {
            "SGLANG_OPT_MINIMAX_AR_NORM_QUANT_ONE_SHOT_MAX_ROWS": ("1", "64"),
            "SGLANG_OPT_MINIMAX_AR_NORM_QUANT_MAX_ROWS": ("16", "128"),
        }
        for name, values in edges.items():
            for value in values:
                self.m.config.cache_clear()
                env = {name: value}
                if name.endswith("ONE_SHOT_MAX_ROWS") and value == "64":
                    env["SGLANG_OPT_MINIMAX_AR_NORM_QUANT_MAX_ROWS"] = "128"
                with env_values(env):
                    self.m.config()

    def test_old_aiter_declines(self):
        from aiter.dist.device_communicators.custom_all_reduce import IPCBufferPool

        k = self.m.pool_supports_lamport
        self.assertFalse(k(object()))
        self.assertTrue(k(mock.Mock(open_peer_buffers=lambda key: None)))
        comm = mock.Mock(_pool=mock.MagicMock(spec=IPCBufferPool))
        self.m._warn_old_aiter.cache_clear()
        with mock.patch.object(self.m, "pool_supports_lamport", return_value=False):
            with self.assertLogs(self.m.logger, level="WARNING"):
                self.assertFalse(self.m._registered_path_ok(comm))
        with mock.patch.object(self.m, "pool_supports_lamport", return_value=True):
            self.assertTrue(self.m._registered_path_ok(comm))


def _code_order(t):
    u = t.view(torch.uint8).to(torch.int32)
    mag = u & 0x7F
    return torch.where(u >= 128, -mag, mag)


def _exact_sum(group, x):
    """The four ranks' x summed in rank order in fp32, rounded once to bf16."""
    gathered = group.all_gather(x, dim=0).view(TP, *x.shape).float()
    acc = gathered[0]
    for r in range(1, TP):
        acc = acc + gathered[r]
    return acc.bfloat16()


def _unfused(group, x, res, weight):
    from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import gemma_add_rmsnorm_fp8

    summed = _exact_sum(group, x)
    return gemma_add_rmsnorm_fp8(summed, res, weight, EPS, keep_bf16=True)


def _fused(ca, x, res, weight, two_shot):
    from sglang.kernels.ops.communication import all_reduce_norm_quant_lamport_hip as k

    return k.all_reduce_gemma_norm_fp8_lamport(
        x, res, weight, EPS, ca, keep_bf16=True, two_shot=two_shot
    )


def _same(a, b):
    (qa, sa, na), ra = a
    (qb, sb, nb), rb = b
    return (
        torch.equal(ra, rb)
        and torch.equal(na, nb)
        and torch.equal(qa.view(torch.uint8), qb.view(torch.uint8))
        and torch.equal(sa, sb)
    )


def _differs(a, b):
    """_same as a device tensor (1 if any output differs), so a replay loop does not sync the host."""
    (qa, sa, na), ra = a
    (qb, sb, nb), rb = b
    return (
        (ra != rb).any()
        | (na != nb).any()
        | (qa.view(torch.uint8) != qb.view(torch.uint8)).any()
        | (sa != sb).any()
    ).long()


def _bf16_ulps(a, b):
    """Largest distance in bf16 ulps between two bf16 tensors (ordered bit patterns)."""

    def order(t):
        u = t.view(torch.int16).to(torch.int32)
        return torch.where(u < 0, -(u & 0x7FFF), u)

    return int((order(a) - order(b)).abs().max())


def _worker(rank, init_method, queue):
    try:
        torch.cuda.set_device(rank)
        from aiter.dist.communication_op import tensor_model_parallel_all_reduce
        from aiter.dist.parallel_state import (
            ensure_model_parallel_initialized,
            get_tp_group,
            init_distributed_environment,
            set_custom_all_reduce,
        )

        set_custom_all_reduce(True)
        init_distributed_environment(
            world_size=TP, rank=rank, distributed_init_method=init_method
        )
        ensure_model_parallel_initialized(TP, 1)
        group = get_tp_group()
        ca = group.device_communicator.ca_comm

        from sglang.kernels.ops.communication.all_reduce_norm_quant_lamport_hip import (
            lamport_state,
        )
        from sglang.kernels.ops.layernorm.minimax_m3_rmsnorm import (
            gemma_add_rmsnorm_fp8,
        )

        state = lamport_state(ca)
        max1, max2 = state.max_rows
        gen = torch.Generator(device="cuda").manual_seed(7)
        weight = (0.1 * torch.randn(HIDDEN, generator=gen, device="cuda")).bfloat16()
        out = {"max_rows": [max1, max2], "cases": [], "stress": []}

        def inputs(m, seed):
            g = torch.Generator(device="cuda").manual_seed(seed)
            xs = [
                torch.randn(
                    (m, HIDDEN), dtype=torch.bfloat16, device="cuda", generator=g
                )
                for _ in range(TP)
            ]
            res = torch.randn(
                (m, HIDDEN), dtype=torch.bfloat16, device="cuda", generator=g
            )
            return xs[rank].clone(), res

        for i, (m, two) in enumerate(CASES):
            x, res = inputs(m, 100 + i)
            ref = _unfused(group, x, res, weight)
            got = _fused(ca, x, res, weight, two)
            torch.cuda.synchronize()
            (qr, sr, nr), rr = ref
            (q, s, n), r = got
            case = {
                "m": m,
                "two_shot": two,
                "res_equal": bool(torch.equal(r, rr)),
                "norm_ulps": _bf16_ulps(n, nr),
                "q_maxdiff": int((_code_order(q) - _code_order(qr)).abs().max()),
                "scale_rel": float(((s - sr).abs() / sr.abs().clamp_min(1e-30)).max()),
            }
            # what runs without the switch: AITER's all-reduce, then the norm kernel
            (_, _, na), ra = gemma_add_rmsnorm_fp8(
                tensor_model_parallel_all_reduce(x),
                res,
                weight,
                EPS,
                keep_bf16=True,
            )
            case["vs_aiter_res_equal"] = bool(torch.equal(r, ra))
            case["vs_aiter_norm_ulps"] = _bf16_ulps(n, na)
            x2 = x.clone()
            if rank == 1:
                x2 += 1.0
            _, r2 = _fused(ca, x2, res, weight, two)
            torch.cuda.synchronize()
            case["control_differs"] = not torch.equal(r2, rr)
            out["cases"].append(case)

        # stream hand-over: side stream (graph_capture()'s warm-up), default stream, side stream again
        x, res = inputs(8, 5)
        warm = torch.cuda.Stream()
        warm.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(warm):
            first = _fused(ca, x, res, weight, False)
        second = _fused(ca, x, res, weight, False)
        with torch.cuda.stream(warm):
            third = _fused(ca, x, res, weight, False)
        # then replays of a captured launch on the default stream, and an eager launch on the side stream again
        # (a re-capture's warm-up): it must not overlap the replays, though its stream is the last eager one
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            fourth = _fused(ca, x, res, weight, False)
        for _ in range(64):
            graph.replay()
        with torch.cuda.stream(warm):
            fifth = _fused(ca, x, res, weight, False)
        torch.cuda.synchronize()
        out["stream_handover_same"] = all(
            _same(first, other) for other in (second, third, fourth, fifth)
        )

        # stress: graph replays under a competing kernel, ranks skewed, every replay bitwise
        side = torch.cuda.Stream()
        a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
        for i, (m, two) in enumerate(STRESS_CASES):
            x, res = inputs(m, 900 + i)
            ref = _fused(
                ca, x, res, weight, two
            )  # eager first: sets up nothing new, warms the kernel
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                got = _fused(ca, x, res, weight, two)
            group.barrier()
            mismatches = torch.zeros((), dtype=torch.int64, device="cuda")
            for it in range(STRESS_REPLAYS):
                if it % 16 == 0:
                    with torch.cuda.stream(side):
                        for _ in range(4):
                            a.matmul(a)
                if (it + rank) % 5 == 0:
                    torch.cuda._sleep(
                        20000 * (1 + (it * (rank + 1)) % 7)
                    )  # skew the ranks
                if it % 500 == 250 and rank == (it // 500) % TP:
                    torch.cuda._sleep(
                        40_000_000
                    )  # hold one rank for about 20 ms: the others wait on its data
                graph.replay()
                mismatches += _differs(ref, got)
            torch.cuda.synchronize()
            exact = _unfused(group, x, res, weight)
            out["stress"].append(
                {
                    "m": m,
                    "two_shot": two,
                    "replays": STRESS_REPLAYS,
                    "mismatches": int(mismatches.item()),
                    "first_equals_reference": bool(
                        torch.equal(ref[1], exact[1])
                        and _bf16_ulps(ref[0][2], exact[0][2]) <= 1
                    ),
                }
            )
        group.barrier()
        queue.put((rank, out, None))
    except Exception:  # noqa: BLE001
        import traceback

        queue.put((rank, None, traceback.format_exc()))


@unittest.skipUnless(is_gfx95_supported(), "gfx950 (MI35x) only")
@unittest.skipUnless(torch.cuda.device_count() >= TP, "needs 4 GPUs")
class TestArRmsnormQuantTp4(CustomTestCase):
    _results = None

    @classmethod
    def _run_ranks(cls):
        """One TP4 run of _worker shared by the tests below: {rank: (out, err)}."""
        if cls._results is None:
            from aiter.dist.utils import (
                get_distributed_init_method,
                get_ip,
                get_open_port,
            )

            ctx = mp.get_context("spawn")
            queue = ctx.Queue()
            init_method = get_distributed_init_method(get_ip(), get_open_port())
            procs = [
                ctx.Process(target=_worker, args=(r, init_method, queue))
                for r in range(TP)
            ]
            for p in procs:
                p.start()
            results = {}
            deadline = time.monotonic() + 900
            try:
                while len(results) < TP:
                    try:
                        rank, out, err = queue.get(
                            timeout=max(1.0, deadline - time.monotonic())
                        )
                    except queue_module.Empty:
                        break
                    results[rank] = (out, err)
            finally:
                for p in procs:
                    p.join(timeout=60)
                    # a rank stuck polling its inbox would keep its GPU busy
                    if p.is_alive():
                        p.kill()
            if len(results) < TP:
                errors = [
                    f"rank {r}: {e}" for r, (_, e) in sorted(results.items()) if e
                ]
                raise AssertionError(
                    f"ranks {sorted(results)} reported within 900 s, the others hung"
                    + "".join("\n" + e for e in errors)
                )
            cls._results = results
        return cls._results

    def _outputs(self):
        results = self._run_ranks()
        self.assertEqual(len(results), TP)
        for rank, (_, err) in results.items():
            self.assertIsNone(err, f"rank {rank}: {err}")
        return {rank: out for rank, (out, _) in results.items()}

    def test_fused_matches_unfused_and_is_stable(self):
        for rank, out in self._outputs().items():
            self.assertEqual(out["max_rows"], [64, 128])
            self.assertTrue(
                out["stream_handover_same"],
                f"rank {rank}: launches handed over between streams differ",
            )
            self.assertEqual(len(out["cases"]), len(CASES))
            for c in out["cases"]:
                with self.subTest(rank=rank, m=c["m"], two_shot=c["two_shot"]):
                    self.assertTrue(c["res_equal"])
                    self.assertLessEqual(c["norm_ulps"], 1)
                    self.assertLessEqual(c["q_maxdiff"], 1)
                    # The per-token scale is the row's amax / 448. The fused norm may differ from the unfused one by
                    # one bf16 ulp (asserted above), and a row whose amax element is such a value moves its scale by
                    # at most one bf16 step (2^-7, relative).
                    self.assertLessEqual(c["scale_rel"], 2.0**-7)
                    self.assertTrue(c["control_differs"])
                    self.assertTrue(c["vs_aiter_res_equal"])
                    self.assertLessEqual(c["vs_aiter_norm_ulps"], 1)
            self.assertEqual(len(out["stress"]), len(STRESS_CASES))
            for st in out["stress"]:
                with self.subTest(rank=rank, stress_m=st["m"], two_shot=st["two_shot"]):
                    self.assertEqual(st["replays"], STRESS_REPLAYS)
                    self.assertEqual(st["mismatches"], 0)
                    self.assertTrue(st["first_equals_reference"])


if __name__ == "__main__":
    unittest.main()
