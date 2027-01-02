"""DeepSeek-V4.1-Flash fused-communication routed experts (EP4 x SM90) against a float reference, on 4 GPUs.

Covers both kernel sets (decode, prefill), idle and uneven ranks, the largest single calls (decode 2048 rows, one rank holding
almost all; prefill 8192 in all and 4096 on one rank), calls split over several kernel calls, CUDA graph replay, call numbers
past 32 bits and flags that were never set. An exception on one rank, or a test past 240 s, prints every rank's done and epoch flags
(the rank out of step shows there), and an exception ends every rank's run at once instead of leaving the others in a call.

Usage::

    python test/registered/kernels/ops/communication/test_dsv41_fused_comm_moe.py
"""

from __future__ import annotations

import atexit
import os
import sys
import threading
import traceback
from types import SimpleNamespace

import pytest
import torch
import torch.distributed as dist

from sglang.kernels.jit.utils import cache_once
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kernels.utils import multigpu_pytest_main

register_cuda_ci(est_time=300, stage="extra-b", runner_config="4-gpu-h100")

E, H, I, TOPK, W = 96, 5120, 2304, 6, 4
_FP4 = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


@cache_once
def _env():
    from sglang.kernels.ops.communication import dsv41_fused_comm_moe as kernels
    from sglang.srt.layers.communication.dsv41_fused_comm_moe import Workspace

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(rank)
    dev = torch.device("cuda", rank)
    dist.init_process_group("nccl", device_id=dev)
    atexit.register(dist.destroy_process_group)
    g = torch.Generator(device=dev).manual_seed(1234 + rank)
    w = dict(
        w13=torch.randint(
            0, 256, (E, 2 * I, H // 2), generator=g, device=dev, dtype=torch.uint8
        ),
        w13_scale=torch.randint(
            117, 124, (E, 2 * I, H // 32), generator=g, device=dev, dtype=torch.uint8
        ),
        w2=torch.randint(
            0, 256, (E, H, I // 2), generator=g, device=dev, dtype=torch.uint8
        ),
        w2_scale=torch.randint(
            117, 124, (E, H, I // 32), generator=g, device=dev, dtype=torch.uint8
        ),
    )
    for name in ("w13", "w2"):
        # Expert 0: a block of zero codes with an exponent above every other block; it must not shrink the expert's range.
        w[name][0, 0, :16] = 0
        w[name + "_scale"][0, 0, 0] = 135
    modes = {
        False: (
            Workspace(dist.group.WORLD, rank, dev, kernels.DECODE_LAYOUT),
            kernels.prepare_decode_weights(**w),
        ),
        True: (
            Workspace(
                dist.group.WORLD, rank, dev, kernels.prefill_layout(PREFILL_ROWS)
            ),
            kernels.prepare_prefill_weights(**w, ep_rank=rank),
        ),
    }
    return SimpleNamespace(
        kernels=kernels,
        rank=rank,
        dev=dev,
        weights=w,
        modes=modes,
        cpu=dist.new_group(backend="gloo"),
    )


def _inputs(sizes, salt=0):
    """Every rank draws the same global rows; x is this rank's slice."""
    env = _env()
    M = sum(sizes)
    g = torch.Generator(device="cpu").manual_seed(7 * M + salt)
    ids = torch.rand(M, W * E, generator=g).topk(TOPK, dim=1).indices.to(torch.int32)
    if M > 3:
        ids[M // 3, 2:] = -1  # a row with fewer experts
    tw = torch.rand(M, TOPK, generator=g)
    x = (torch.randn(M, H, generator=g) * 0.5).to(torch.bfloat16)
    a = sum(sizes[: env.rank])
    return x.to(env.dev), ids.to(env.dev), tw.to(env.dev), a


def _dequant(codes, scales):
    lut = torch.tensor(_FP4, device=codes.device)
    c = torch.stack((codes & 15, codes >> 4), -1).flatten(-2).long()
    v = lut[c & 7] * (1 - 2 * (c >> 3)).float()
    return v * torch.exp2(scales.float() - 127).repeat_interleave(32, -1)


def _e4m3_rows(t):
    amax = t.abs().amax(-1, keepdim=True).clamp_min(1e-30)
    return (t * (448 / amax)).to(torch.float8_e4m3fn).float() * (amax / 448)


def _reference(x_all, ids, tw):
    """Routed sum of all rows in fp32 with the kernels' E4M3 rounding of the rows and activations; this rank's experts only,
    then summed over the ranks."""
    out = _guard("reference", _local_reference, x_all, ids, tw)
    dist.all_reduce(out)
    return out


def _local_reference(x_all, ids, tw):
    env = _env()
    w, lo = env.weights, env.rank * E
    xq = _e4m3_rows(x_all.float())
    out = torch.zeros(x_all.shape[0], H, device=env.dev)
    for e in torch.unique(ids[(ids >= lo) & (ids < lo + E)]).tolist():
        rows, k = torch.nonzero(ids == e, as_tuple=True)
        w13 = _dequant(w["w13"][e - lo], w["w13_scale"][e - lo])
        h = xq[rows] @ w13.T
        gate, up = h[:, :I].clamp(max=10), h[:, I:].clamp(-10, 10)  # w13 = [gate; up]
        act = _e4m3_rows(up * torch.nn.functional.silu(gate))
        y = act @ _dequant(w["w2"][e - lo], w["w2_scale"][e - lo]).T
        out.index_add_(0, rows, y * tw[rows, k, None])
    return out


def _guard(what, fn, *args, **kwargs):
    """fn on this rank; an exception on any rank ends every rank's session at once, with the exception printed. The check
    goes over gloo: the other ranks' GPU streams may hold kernels that wait for the failed rank and never finish, so
    neither an NCCL check nor a normal shutdown would return."""
    try:
        out, err = fn(*args, **kwargs), None
    except Exception as e:
        out, err = None, e
    bad = torch.tensor([int(err is not None)])
    dist.all_reduce(bad, group=_env().cpu)
    if int(bad):
        _say(
            "".join(traceback.format_exception(err))
            + f"FAILED {what} on rank {_env().rank}: {err!r}"
            if err is not None
            else f"{what} failed on {int(bad)} other rank(s)"
        )
        _dump_flags(f"after the failed {what}")
        os._exit(1)
    return out


def _dump_flags(why: str):
    """Print this rank's done and epoch flag words of both workspaces, read on a side stream (the main stream may be held by
    kernels that wait for another rank)."""
    env = _env()
    with torch.cuda.device(env.dev):
        side = torch.cuda.Stream()
        with torch.cuda.stream(side):
            words = {
                ("prefill" if p else "decode"): ws.flags[
                    ws.layout.f_done : ws.layout.f_ep + 5
                ].to("cpu", non_blocking=True)
                for p, (ws, _) in env.modes.items()
            }
        done = side.query
        for _ in range(500):  # at most ~5 s
            if done():
                break
            threading.Event().wait(0.01)
    text = " | ".join(
        f"{m} done {w[:4].tolist()} ep {w[8:13].tolist()}" if done() else f"{m} unread"
        for m, w in words.items()
    )
    _say(f"FLAGS rank {env.rank} {why}: {text}")


def _say(text: str):
    """Print past pytest's capture: a rank that hangs or exits here never gets to its report."""
    with _capture.global_and_fixture_disabled():
        print(text, file=sys.stderr, flush=True)


@pytest.fixture(autouse=True)
def _flags_on_timeout(request):
    """Before the harness dumps the stacks (300 s), print every rank's flags once."""
    global _capture
    _capture = request.config.pluginmanager.getplugin("capturemanager")
    timer = threading.Timer(240, _dump_flags, (f"240 s into {request.node.name}",))
    timer.daemon = True
    timer.start()
    yield
    timer.cancel()


def _assert_all(ok: bool, what: str):
    """Fail on every rank together: a rank that stops early would leave its peers waiting in the next call."""
    flags = torch.tensor([int(ok)], device=_env().dev)
    dist.all_reduce(flags, op=dist.ReduceOp.MIN)
    assert ok, what
    assert bool(flags.item()), f"another rank failed: {what}"


def _rel_err(out, ref, dim=None):
    """Of the whole output, or with dim=1 of its worst row."""
    ref = ref.to(torch.bfloat16).float()
    err = (out.float() - ref).norm(dim=dim) / ref.norm(dim=dim).clamp_min(1e-30)
    return float(err.max())


def _run(prefill, sizes, x_all, ids, tw, a):
    env = _env()
    ws, st = env.modes[prefill]
    own = lambda t: t[a : a + sizes[env.rank]].contiguous()
    x = own(x_all)
    if prefill:  # takes the routing of this rank's rows only
        ids, tw = own(ids), own(tw)
    return _guard("call", env.kernels.run_split, ws, st, x, ids, tw, sizes)


DECODE_SIZES = [
    [1, 1, 1, 1],
    [16, 0, 0, 0],
    [5, 100, 0, 37],
    [96, 96, 96, 96],
    [384, 384, 384, 384],
    [2000, 48, 0, 0],  # one call: 2048 rows, push and sum of one rank cover nearly all
    [600, 600, 600, 600],
    [4100, 10, 0, 0],  # split by the total: a solo rank fills each call
]
PREFILL_ROWS = 4096  # staging of the prefill workspace, rows per rank (a 4-way DP split of a 16384 chunk)
PREFILL_SIZES = [
    [1, 1, 1, 1],
    [32, 0, 0, 0],
    [100, 200, 300, 400],
    [1200, 1200, 1200, 1200],
    [2048, 2048, 2048, 2048],  # one call at the limit: 8192 rows
    [2100, 10, 0, 0],
    [4096, 0, 0, 0],  # a lone rank's whole step in one call
    [4096, 4096, 100, 0],  # split by the total: 4046 rows per rank, then 50
    [4097, 0, 0, 0],  # split by the rows per rank
]


@pytest.mark.parametrize(
    "prefill,sizes",
    [(False, s) for s in DECODE_SIZES] + [(True, s) for s in PREFILL_SIZES],
)
def test_matches_reference(prefill, sizes):
    x_all, ids, tw, a = _inputs(sizes)
    out = _run(prefill, sizes, x_all, ids, tw, a)
    torch.cuda.synchronize()
    n = sizes[_env().rank]
    ref = _reference(x_all, ids, tw)[a : a + n]  # collective: every rank
    err = _rel_err(out, ref) if n else 0.0
    # Measured 1.4-1.7 % (E4M3 activations); a lost or wrong expert row is O(1).
    # The worst row on its own: one bad row among thousands does not show in the norm of all.
    row = _rel_err(out, ref, dim=1) if n else 0.0
    _assert_all(
        out.shape == (n, H) and err < 4e-2 and row < 0.15,
        f"shape {tuple(out.shape)}, relative error {err:.3e}, worst row {row:.3e}",
    )
    again = _run(prefill, sizes, x_all, ids, tw, a)
    _assert_all(
        torch.equal(again, out), "a repeated call differs"
    )  # fixed summation order


@pytest.mark.parametrize(
    "prefill,sizes", [(False, [24, 24, 24, 0]), (True, [700, 0, 300, 5])]
)
def test_graph_replay_matches_eager(prefill, sizes):
    x_all, ids, tw, a = _inputs(sizes)
    x, gids, gtw = x_all.clone(), ids.clone(), tw.clone()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = _run(prefill, sizes, x, gids, gtw, a)
    for salt in (1, 2):
        nx, nids, ntw, _ = _inputs(sizes, salt)
        x.copy_(nx), gids.copy_(nids), gtw.copy_(ntw)
        graph.replay()
        torch.cuda.synchronize()
        _assert_all(
            torch.equal(out, _run(prefill, sizes, nx, nids, ntw, a)),
            f"replay {salt} differs from eager",
        )


def _set_counter(ws, last: int, rows: int | None = None):
    """The flags of a consistent state after call ``last`` on every rank; row and routing flags ``rows`` (default: of call
    ``last``)."""
    torch.cuda.synchronize()
    dist.barrier()
    ws.flags[: ws.layout.f_ints].fill_(last)
    if rows is not None:
        ws.flags[: ws.layout.f_done].fill_(rows)
        ws.flags[ws.layout.f_route :].fill_(rows)
    ws.flags[ws.layout.f_ep + 4] = 0  # prefill: moe_route's CTA count, 0 between calls
    torch.cuda.synchronize()
    dist.barrier()


@pytest.mark.parametrize("prefill", [False, True])
def test_call_counter_passes_32_bits(prefill):
    """Calls across 2^32 wait for their rows and peers like any other call."""
    env = _env()
    ws, _ = env.modes[prefill]
    sizes = [64, 64, 64, 64]
    data = [_inputs(sizes, salt) for salt in range(4)]
    want = [_run(prefill, sizes, *d) for d in data]
    last = 2**32 - 3
    _set_counter(ws, last)
    got = [_run(prefill, sizes, *d) for d in data]
    torch.cuda.synchronize()
    _assert_all(int(ws.flags[ws.layout.f_ep]) == last + 4, "calls were not counted")
    _assert_all(
        all(torch.equal(g, w) for g, w in zip(got, want)), "a call past 2^32 differs"
    )


@pytest.mark.parametrize("prefill", [False, True])
@pytest.mark.parametrize("last", [2**31 + 16, 2**32 - 3], ids=["2^31", "2^32"])
def test_unset_row_flags_wait_for_the_push(prefill, last):
    """However many calls have run, a row or routing flag that was never set is not this call's. Rank 1 starts late, so its peers reach
    its rows before it pushes them; they must wait, not read the rows of the call before."""
    env = _env()
    ws, _ = env.modes[prefill]
    sizes = [64, 64, 64, 64]
    data = _inputs(sizes, 8)
    want = _run(prefill, sizes, *data)
    _run(prefill, sizes, *_inputs(sizes, 9))  # the gathered rows are now another call's
    _set_counter(ws, last, rows=0)
    if env.rank == 1:
        torch.cuda._sleep(200_000_000)  # ~0.1 s
    got = _run(prefill, sizes, *data)
    torch.cuda.synchronize()
    _assert_all(torch.equal(got, want), "a call took an unset row flag for its own")


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4,))
