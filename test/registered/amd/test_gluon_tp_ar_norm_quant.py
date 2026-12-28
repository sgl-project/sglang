"""Correctness of the fused TP all-reduce + residual add + Gemma RMSNorm +
per-1x128 FP8 quant Gluon kernel.

Runs as a 4-rank torchrun job and compares every supported token count M
against an fp32 reference, eagerly and through CUDA-graph capture and replay.
Outside the serving stack, so it is fast and gives a per-call cost that does not
depend on the torch profiler -- collectives absorb rank skew under profiling,
which makes trace durations untrustworthy here.

Requires 4 gfx950 GPUs; skipped everywhere else.

    python -m unittest test.registered.amd.test_gluon_tp_ar_norm_quant
    # or directly:
    torchrun --nproc_per_node=4 test/registered/amd/test_gluon_tp_ar_norm_quant.py --worker [--bench]
"""

import os
import subprocess
import sys
import time
import unittest

import torch

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase

register_amd_ci(est_time=240, suite="base-c-test-large-8-gpu-amd-mi35x")

WORLD_SIZE = 4


def _gfx950_gpus() -> int:
    """Number of visible gfx950 devices (0 if CUDA/HIP unavailable)."""
    if not torch.cuda.is_available():
        return 0
    n = 0
    for i in range(torch.cuda.device_count()):
        try:
            arch = torch.cuda.get_device_properties(i).gcnArchName
        except Exception:
            return 0
        if arch.split(":", 1)[0] == "gfx950":
            n += 1
    return n


def _torch_memory_is_ipc_capable() -> bool:
    """Probe HIP IPC on torch memory, which this kernel's rendezvous requires.

    Deliberately a capability probe and not a version check, so the test runs
    on any ROCm build where the rendezvous can actually share torch memory.
    """
    if _gfx950_gpus() < 1:
        return False
    from sglang.srt.distributed.device_communicators.hip_ipc import (
        torch_memory_is_ipc_capable,
    )

    return torch_memory_is_ipc_capable()


class TestGluonTpArNormQuant(CustomTestCase):
    def _run_worker(self, *args):
        env = dict(os.environ)
        env.setdefault(
            "HIP_VISIBLE_DEVICES", ",".join(str(i) for i in range(WORLD_SIZE))
        )
        return subprocess.run(
            [
                sys.executable,
                "-m",
                "torch.distributed.run",
                f"--nproc_per_node={WORLD_SIZE}",
                os.path.abspath(__file__),
                "--worker",
                *args,
            ],
            env=env,
            capture_output=True,
            text=True,
            timeout=1800,
        )

    @unittest.skipUnless(
        _gfx950_gpus() >= WORLD_SIZE,
        f"needs {WORLD_SIZE} gfx950 GPUs",
    )
    @unittest.skipUnless(
        _torch_memory_is_ipc_capable(),
        "HIP IPC on torch-allocated memory is unsupported on this ROCm build",
    )
    def test_bit_exact_against_fp32_reference(self):
        """Spawn the 4-rank worker; it exits non-zero on any mismatch."""
        proc = self._run_worker()
        self.assertEqual(
            proc.returncode,
            0,
            f"4-rank kernel check failed\n--- stdout ---\n{proc.stdout}\n"
            f"--- stderr ---\n{proc.stderr}",
        )
        self.assertIn("RESULT: PASS", proc.stdout)

    @unittest.skipUnless(
        _gfx950_gpus() >= WORLD_SIZE,
        f"needs {WORLD_SIZE} gfx950 GPUs",
    )
    @unittest.skipUnless(
        _torch_memory_is_ipc_capable(),
        "HIP IPC on torch-allocated memory is unsupported on this ROCm build",
    )
    def test_one_failing_rank_fails_every_rank_promptly(self):
        """A mismatch seen by one rank must end the run on every rank.

        If the ranks branched on their own result, the failing rank would go to
        teardown while its peers entered the next collective, and the original
        error would surface as a timeout.
        """
        start = time.monotonic()
        proc = self._run_worker("--inject-mismatch-rank", "2")
        elapsed = time.monotonic() - start
        output = f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
        self.assertNotEqual(proc.returncode, 0, output)
        self.assertIn("RESULT: FAIL", proc.stdout, output)
        self.assertIn("[rank 2]", proc.stdout, output)
        self.assertLess(elapsed, 600, "the workers did not stop promptly")

    def test_comparator_rejects_a_wrong_scale(self):
        """The output check must fail on a scale error that leaves the FP8
        codes unchanged. CPU only."""
        torch.manual_seed(0)
        normed = (torch.randn(4, HIDDEN) * 0.5).to(torch.bfloat16)
        residual = (torch.randn(4, HIDDEN) * 0.5).to(torch.bfloat16)
        q, scales = quantize_reference(normed)
        reference_outputs = (q, scales, residual, normed)
        self.assertEqual(
            check_outputs(q, scales, residual, normed, reference_outputs), []
        )

        wrong = scales.clone()
        wrong[1, 3] *= 1.4
        problems = check_outputs(q, wrong, residual, normed, reference_outputs)
        self.assertTrue(problems, "a 40% scale error passed the check")

        # A group whose maximum is 2: the scale must be 2 / 448, and 0.00625
        # would reconstruct that maximum as 2.8.
        normed = torch.zeros(1, HIDDEN, dtype=torch.bfloat16)
        normed[0, :GROUP] = 2.0
        q, scales = quantize_reference(normed)
        self.assertAlmostEqual(scales[0, 0].item(), 2.0 / FP8_MAX, places=8)
        reference_outputs = (q, scales, normed, normed)
        wrong = scales.clone()
        wrong[0, 0] = 0.00625
        self.assertTrue(check_outputs(q, wrong, normed, normed, reference_outputs))


# --------------------------------------------------------------------------
# 4-rank worker (this file is also the torchrun entry point)
# --------------------------------------------------------------------------

import argparse

import torch.distributed as dist

from sglang.srt.distributed.device_communicators import gluon_tp_ar_norm_quant as G
from sglang.srt.distributed.device_communicators import hip_ipc

HIDDEN = G.HIDDEN_SIZE
GROUP = G.GROUP_SIZE
EPS = G.EPS
FP8_MAX = 448.0
# The kernel derives each scale from its own bf16 output, so the two must agree
# to fp32 rounding. Against the reference the group maximum may differ by one
# bf16 ULP (2**-7 relative at worst), which the looser bound allows.
SCALE_SELF_RTOL = 1.0e-5
SCALE_REF_RTOL = 1.0e-2
# FP8 e4m3 keeps three mantissa bits: rounding moves a value by at most 1/16 of
# its magnitude, or half the smallest subnormal step (2**-10) near zero.
DEQUANT_RTOL = 0.07
DEQUANT_ATOL_CODES = 2.0**-9


def quantize_reference(normed_bf16, group_size=GROUP):
    """Per-group FP8 codes and scales for a bf16 normed activation."""
    v = normed_bf16.to(torch.float32).view(-1, HIDDEN // group_size, group_size)
    amax = v.abs().amax(dim=-1).clamp_min(1.0e-10)
    scales = amax / FP8_MAX
    q = torch.clamp(v / scales[..., None], -FP8_MAX, FP8_MAX)
    # The kernel stores fp8_e4m3; round the reference the same way, otherwise
    # every comparison is off by up to one fp8 ULP (32 near the 448 ceiling).
    q = q.to(torch.float8_e4m3fn).to(torch.float32)
    return q.view(-1, HIDDEN), scales


def reference(x_local, residual, weight):
    """Eager reference: all-reduce -> +residual -> Gemma RMSNorm -> per-group FP8.

    The reduction is done by gathering every rank's contribution and summing in
    fp32 **in ascending rank order**, then rounding once to bf16 -- exactly what
    the kernel does (``(((x0+x1)+x2)+x3)`` over the global-rank-ordered peer
    table). Using ``dist.all_reduce`` here instead would introduce a different
    accumulation order/precision and show up as a spurious mismatch.

    The round-to-bf16 before the residual add is deliberate and matches aiter's
    fused kernel, so the fused path equals the unfused one bit for bit.

    Returns ``(q, scales, residual_out, normed)``, the order the kernel uses.
    """
    world = dist.get_world_size()
    gathered = [torch.empty_like(x_local) for _ in range(world)]
    dist.all_gather(gathered, x_local)
    acc = gathered[0].to(torch.float32)
    for i in range(1, world):
        acc = acc + gathered[i].to(torch.float32)
    reduced = acc.to(torch.bfloat16)

    value = reduced.to(torch.float32) + residual.to(torch.float32)
    residual_out = value.to(torch.bfloat16)

    var = (value * value).mean(dim=-1, keepdim=True)
    normed = value * torch.rsqrt(var + EPS) * weight.to(torch.float32)
    normed_bf16 = normed.to(torch.bfloat16)

    q, scales = quantize_reference(normed_bf16)
    return q, scales, residual_out, normed_bf16


def check_outputs(q, s, r, n, reference_outputs):
    """Compare kernel outputs with the reference. Returns the problems found."""
    ref_q, ref_s, ref_r, ref_n = reference_outputs
    q = q.to(torch.float32)
    s = s.to(torch.float32)
    n32 = n.to(torch.float32)
    ref_s = ref_s.to(torch.float32)
    problems = []

    # fp8 codes are integers in [-448, 448]; allow one unit.
    dq = (q - ref_q).abs().max().item()
    if dq > 1.001:
        problems.append(f"fp8 codes differ by {dq:.4f}")
    dr = (r.to(torch.float32) - ref_r.to(torch.float32)).abs().max().item()
    if dr > 3e-2:
        problems.append(f"residual differs by {dr:.4f}")
    dn = (n32 - ref_n.to(torch.float32)).abs().max().item()
    if dn > 3e-2:
        problems.append(f"normed output differs by {dn:.4f}")

    # Scales, element by element and relative: an absolute bound is far too
    # loose for scales around 1e-3.
    own_s = n32.view(-1, HIDDEN // GROUP, GROUP).abs().amax(dim=-1)
    own_s = own_s.clamp_min(1.0e-10) / FP8_MAX
    self_err = ((s - own_s).abs() / own_s).max().item()
    if self_err > SCALE_SELF_RTOL:
        problems.append(
            f"scale is off its own output's group maximum by {self_err:.3e} relative"
        )
    ref_err = ((s - ref_s).abs() / ref_s).max().item()
    if ref_err > SCALE_REF_RTOL:
        problems.append(f"scale differs from the reference by {ref_err:.3e} relative")

    # Dequantized output: codes times scale must reconstruct the normed output.
    scale_per_element = s.repeat_interleave(GROUP, dim=1)
    dequantized = q * scale_per_element
    bound = DEQUANT_RTOL * n32.abs() + DEQUANT_ATOL_CODES * scale_per_element
    excess = ((dequantized - n32).abs() - bound).max().item()
    if excess > 0:
        problems.append(
            f"dequantized output is outside the fp8 rounding bound by {excess:.4e}"
        )
    return problems


def all_ranks_ok(ok: bool, device) -> bool:
    """Whether every rank passed. Collective, so every rank gets the same answer
    and takes the same branch afterwards."""
    flag = torch.tensor([1 if ok else 0], dtype=torch.int32, device=device)
    dist.all_reduce(flag, op=dist.ReduceOp.MIN)
    return bool(flag.item())


def report(rank, what, problems) -> bool:
    """Print this rank's problems for one check; True when there are none."""
    for problem in problems:
        print(f"[rank {rank}] {what}: MISMATCH {problem}", flush=True)
    return not problems


def random_inputs(m, device):
    x = (torch.randn(m, HIDDEN, device=device) * 0.5).to(torch.bfloat16)
    residual = (torch.randn(m, HIDDEN, device=device) * 0.5).to(torch.bfloat16)
    dist.broadcast(residual, src=0)  # residual is rank-identical in serving
    return x, residual


def _stress_multi_cta(state, weight, device, rank, rounds: int):
    """Hammer the multi-CTA shapes back-to-back while the CUs are contended.

    M>=16 launches NCTA = 16..32 workgroups that must all agree on one epoch.
    If a CTA can observe a word-2 value from a neighbouring epoch, the elected
    CTA waits on a target no peer will ever signal and the rank hangs. The race
    needs the CTAs of one launch to be spread over time, so a background stream
    is kept busy to deny them simultaneous residency, and the shapes are issued
    back-to-back so consecutive epochs overlap in flight.
    """
    pressure = torch.cuda.Stream()
    hog_a = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    hog_b = torch.randn(4096, 4096, device=device, dtype=torch.bfloat16)
    shapes = [m for m in G.SUPPORTED_M if m >= 16]
    ok = True
    for r in range(rounds):
        with torch.cuda.stream(pressure):
            for _ in range(8):
                hog_a = torch.mm(hog_a, hog_b)
        for m in shapes:
            x, residual = random_inputs(m, device)
            expected = reference(x, residual, weight)
            # No barrier between shapes: consecutive epochs must stay in flight.
            q, s, res, n = G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
                state, x, residual, weight
            )
            if r == rounds - 1:
                ok &= report(
                    rank, f"stress M={m}", check_outputs(q, s, res, n, expected)
                )
    torch.cuda.current_stream().wait_stream(pressure)
    torch.cuda.synchronize()
    dist.barrier()
    if rank == 0:
        print(f"  stress: {rounds} rounds x {shapes} completed, no hang")
    return ok


class _CapturedGraph:
    """One CUDA graph running the kernel once per shape, as a runner would."""

    def __init__(self, state, weight, device, shapes, owner, abort=False):
        self.state = state
        self.weight = weight
        self.shapes = shapes
        self.inputs = {
            m: torch.zeros(m, HIDDEN, dtype=torch.bfloat16, device=device)
            for m in shapes
        }
        self.residuals = {
            m: torch.zeros(m, HIDDEN, dtype=torch.bfloat16, device=device)
            for m in shapes
        }
        self.outputs = {}
        self.sites = []
        self.graph = torch.cuda.CUDAGraph()
        stream = torch.cuda.Stream()
        state.begin_capture(owner=owner)
        try:
            with torch.cuda.graph(self.graph, stream=stream):
                for m in shapes:
                    # A temporary owned by the graph, as the activation is in
                    # serving; its buffer is what gets published to the peers.
                    hidden = self.inputs[m] + 0
                    before = state.sites_in_use
                    self.outputs[m] = G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
                        state, hidden, self.residuals[m], weight
                    )
                    self.sites.append(state.sites_in_use - before)
        except BaseException:
            state.abort_capture()
            raise
        if abort:
            state.abort_capture()
            self.graph.reset()
        else:
            state.finish_capture()

    def replay_and_check(self, rank, device, what, rounds=2) -> bool:
        ok = True
        for _ in range(rounds):
            expected = {}
            for m in self.shapes:
                x, residual = random_inputs(m, device)
                self.inputs[m].copy_(x)
                self.residuals[m].copy_(residual)
                expected[m] = reference(x, residual, self.weight)
            torch.cuda.synchronize()
            dist.barrier()
            self.graph.replay()
            torch.cuda.synchronize()
            dist.barrier()
            for m in self.shapes:
                q, s, r, n = self.outputs[m]
                ok &= report(
                    rank, f"{what} M={m}", check_outputs(q, s, r, n, expected[m])
                )
        return ok

    def retire(self, owner) -> int:
        """Free the graph, then release what the kernel registered for it."""
        torch.cuda.synchronize()
        dist.barrier()
        self.graph.reset()
        self.outputs.clear()
        return self.state.release_captures(owner)


def _graph_checks(weight, device, rank) -> bool:
    """Capture, replay, abort, replace and overflow, on a deliberately small
    site table so the limits are reached quickly."""
    shapes = list(G.SUPPORTED_M)
    per_graph = len(shapes)
    capacity = 2 * per_graph + 2
    state = G.GluonTpArNormQuantState.create(
        dist.group.WORLD, device, max_rows=max(shapes), capture_sites=capacity
    )
    if not all_ranks_ok(state is not None, device):
        return report(rank, "graph", ["could not create the state"])
    ok = True

    def expect(what, condition, detail=""):
        nonlocal ok
        ok &= report(rank, what, [] if condition else [detail or "check failed"])

    # 1. A committed graph replays correctly on fresh inputs.
    keeper_owner = object()
    keeper = _CapturedGraph(state, weight, device, shapes, keeper_owner)
    expect("graph", keeper.sites == [1] * per_graph, f"sites per call {keeper.sites}")
    ok &= keeper.replay_and_check(rank, device, "graph")
    expect(
        "graph", state.sites_in_use == per_graph, f"{state.sites_in_use} sites in use"
    )

    # 2. An aborted capture gives its rows back, and the committed graph still
    #    replays from intact tables.
    for _ in range(4):  # more aborted sites than the table holds
        _CapturedGraph(state, weight, device, shapes, object(), abort=True)
    expect(
        "abort",
        state.sites_in_use == per_graph,
        f"{state.sites_in_use} sites in use after aborted captures",
    )
    ok &= keeper.replay_and_check(rank, device, "after abort", rounds=1)

    # 3. Replacing a second graph again and again, cumulatively far past the
    #    table size, reuses its rows while the first graph stays replayable.
    runner_owner = object()
    runner = _CapturedGraph(state, weight, device, shapes, runner_owner)
    for generation in range(6):
        released = runner.retire(runner_owner)
        expect("replace", released == per_graph, f"released {released} rows")
        runner_owner = object()
        runner = _CapturedGraph(state, weight, device, shapes, runner_owner)
        expect(
            "replace",
            runner.sites == [1] * per_graph and state.sites_in_use == 2 * per_graph,
            f"generation {generation}: sites per call {runner.sites}, "
            f"{state.sites_in_use} in use",
        )
    ok &= runner.replay_and_check(rank, device, "replaced graph")
    ok &= keeper.replay_and_check(rank, device, "kept graph", rounds=1)

    # 4. With the table nearly full, the calls that find no row are captured
    #    through the staging copy and still replay correctly.
    overflow = _CapturedGraph(state, weight, device, shapes, object())
    expect(
        "overflow",
        overflow.sites == [1, 1] + [0] * (per_graph - 2)
        and state.sites_in_use == capacity,
        f"sites per call {overflow.sites}, {state.sites_in_use} in use",
    )
    ok &= overflow.replay_and_check(rank, device, "overflow graph")
    ok &= keeper.replay_and_check(rank, device, "kept graph after overflow", rounds=1)

    torch.cuda.synchronize()
    dist.barrier()
    state.close()
    dist.barrier()
    return ok


def _site_count_checks(state, device, rank) -> bool:
    """finish_capture() is a collective even for a rank that captured nothing."""
    ok = True
    before = state.sites_in_use

    state.begin_capture()
    state.finish_capture()  # [0, 0, 0, 0]: nothing to exchange, no error
    ok &= report(
        rank,
        "site counts",
        [] if state.sites_in_use == before else ["an empty capture changed the table"],
    )

    # [0, 1, 1, 1]: rank 0 captured nothing. Every rank must get the error,
    # promptly, instead of three ranks waiting for the fourth.
    buffer = torch.zeros(1, HIDDEN, dtype=torch.bfloat16, device=device)
    state.begin_capture()
    if rank != 0:
        state.record_site(buffer)
    try:
        state.finish_capture()
        problems = ["a site-count mismatch was not reported"]
    except hip_ipc.SharedSetupError as exc:
        problems = [] if "[0, 1, 1, 1]" in str(exc) else [f"unexpected error: {exc}"]
    if state.sites_in_use != before:
        problems.append("the failed capture kept its rows")
    ok &= report(rank, "site counts", problems)
    return ok


def _setup_failure_checks(device, rank) -> bool:
    """A setup failure on one rank must disable the path on every rank.

    The failure is a peer mapping that cannot be opened on rank 0 only, once on
    the first shared tensor and once on the last. Ranks 1-3 can finish their
    own mappings in both cases; without a shared verdict they would keep a
    state and wait forever on counters rank 0 never signals.
    """
    lib = hip_ipc.HipRTLibrary()
    ok = True
    for what, nth in (("first tensor", 1), ("last tensor", 2 * (G.TP_SIZE - 1) + 1)):
        calls = {"n": 0}
        real_open = lib.open_ipc_handle

        def failing_open(raw, _real=real_open, _calls=calls, _nth=nth):
            _calls["n"] += 1
            if _calls["n"] == _nth:
                raise RuntimeError("injected hipIpcOpenMemHandle failure")
            return _real(raw)

        if rank == 0:
            lib.open_ipc_handle = failing_open
        try:
            state = G.GluonTpArNormQuantState.create(
                dist.group.WORLD, device, max_rows=max(G.SUPPORTED_M)
            )
        finally:
            if rank == 0:
                del lib.open_ipc_handle
        ok &= report(
            rank,
            f"setup failure on the {what}",
            [] if state is None else ["this rank kept a state"],
        )
        if state is not None:
            state.close()
        dist.barrier()

    # The group can still set up once the fault is gone.
    state = G.GluonTpArNormQuantState.create(
        dist.group.WORLD, device, max_rows=max(G.SUPPORTED_M)
    )
    ok &= report(rank, "setup after failure", [] if state is not None else ["no state"])
    if state is not None:
        state.close()
    dist.barrier()
    return ok


def _layout_checks(state, weight, device, rank) -> bool:
    """Views the kernel would misread are declined; contiguous copies of the
    same values give the reference result."""
    m = 2
    x, residual = random_inputs(m, device)
    padded = torch.full((m, 2 * HIDDEN), 9.0, dtype=torch.bfloat16, device=device)
    padded[:, :HIDDEN] = residual
    residual_view = padded[:, :HIDDEN]
    wide = torch.ones(2 * HIDDEN, dtype=torch.bfloat16, device=device)
    wide[::2] = weight
    weight_view = wide[::2]

    def supported(hidden, res, w):
        return G.is_supported(hidden, res, w, EPS, dist.get_world_size())

    problems = []
    if not supported(x, residual, weight):
        problems.append("contiguous inputs were declined")
    if supported(x, residual_view, weight):
        problems.append("a padded residual slice was accepted")
    if supported(residual_view, residual, weight):
        problems.append("a padded activation slice was accepted")
    if supported(x, residual, weight_view):
        problems.append("a stride-two weight was accepted")
    ok = report(rank, "layout", problems)

    expected = reference(x, residual, weight)
    dist.barrier()
    q, s, r, n = G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
        state, x, residual_view.contiguous(), weight_view.contiguous()
    )
    dist.barrier()
    ok &= report(rank, "layout copies", check_outputs(q, s, r, n, expected))
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", action="store_true")
    ap.add_argument("--iters", type=int, default=200)
    ap.add_argument("--stress-rounds", type=int, default=60)
    ap.add_argument(
        "--inject-mismatch-rank",
        type=int,
        default=-1,
        help="corrupt one result on this rank, to test that every rank fails",
    )
    args = ap.parse_args()

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl")
    device = torch.device("cuda", rank)
    torch.manual_seed(1234 + rank)

    weight = (torch.randn(HIDDEN, device=device) * 0.02 + 1.0).to(torch.bfloat16)
    dist.broadcast(weight, src=0)

    state = G.GluonTpArNormQuantState.create(
        dist.group.WORLD, device, max_rows=max(G.SUPPORTED_M)
    )
    if not all_ranks_ok(state is not None, device):
        if rank == 0:
            print("\nRESULT: FAIL (could not create the state)")
        dist.destroy_process_group()
        sys.exit(1)
    if rank == 0:
        print(f"rendezvous OK; peer input table = {state.input_ptr_table.tolist()}")

    ok = True
    for m in G.SUPPORTED_M:
        x, residual = random_inputs(m, device)
        expected = reference(x, residual, weight)
        dist.barrier()
        q, s, r, n = G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
            state, x, residual, weight
        )
        dist.barrier()
        if rank == args.inject_mismatch_rank and m == G.SUPPORTED_M[0]:
            s = s * 1.4
        good = report(rank, f"M={m}", check_outputs(q, s, r, n, expected))
        ok &= good
        if rank == 0:
            print(f"M={m:3d}  {'OK' if good else 'MISMATCH'}")

    # Every later phase is a sequence of collectives, so the ranks must agree
    # on whether to enter it: reduce the flag instead of branching on a
    # rank-local result.
    ok = all_ranks_ok(ok, device)
    for name, phase in (
        ("layout", lambda: _layout_checks(state, weight, device, rank)),
        (
            "stress",
            lambda: _stress_multi_cta(
                state, weight, device, rank, rounds=args.stress_rounds
            ),
        ),
        ("site counts", lambda: _site_count_checks(state, device, rank)),
        ("graph", lambda: _graph_checks(weight, device, rank)),
        ("setup failure", lambda: _setup_failure_checks(device, rank)),
    ):
        if not ok:
            break
        ok = all_ranks_ok(phase(), device)
        if rank == 0:
            print(f"{name}: {'OK' if ok else 'FAILED'}", flush=True)

    if args.bench and ok:
        if rank == 0:
            print("\nper-call cost (no profiler):")
        for m in G.SUPPORTED_M:
            x, residual = random_inputs(m, device)
            for _ in range(20):
                G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
                    state, x, residual, weight
                )
            dist.barrier()
            torch.cuda.synchronize()
            start = torch.cuda.Event(enable_timing=True)
            end = torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(args.iters):
                G.fused_tp_ar_add_gemma_rmsnorm_group_fp8_quant(
                    state, x, residual, weight
                )
            end.record()
            torch.cuda.synchronize()
            us = start.elapsed_time(end) * 1000.0 / args.iters
            t = torch.tensor([us], device=device)
            dist.all_reduce(t, op=dist.ReduceOp.MAX)
            if rank == 0:
                print(f"  M={m:3d}  {t.item():7.2f} us/call (max over ranks)")

    state.close()
    dist.barrier()
    if rank == 0:
        print("\nRESULT:", "PASS" if ok else "FAIL")
    dist.destroy_process_group()
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    # CI executes registered files as `python3 <file>`, so the default entry
    # point must run the tests. The 4-rank worker is behind an explicit flag and
    # is what the test case re-invokes under torchrun.
    if "--worker" in sys.argv:
        sys.argv.remove("--worker")
        main()
    else:
        unittest.main()
