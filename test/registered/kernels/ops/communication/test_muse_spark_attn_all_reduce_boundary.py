"""The Muse Spark attention all-reduce fused with the attention boundary (gfx950, TP4 / TP8) against the pair it
replaces: the TP group's aiter all-reduce, then the Triton post-norm / gated residual / pre-FFN norm (+ FP8 row copy).

The all-reduce part is checked bitwise: with alpha 0, beta 1 and a post-norm eps of 2^40 the boundary's new stream is
the reduced row times 2^-20 exactly, so it exposes the sum. The norm part sums its squares in another FP32 order than
Triton, which moves rstd by a few FP32 ulps; a BF16 rounding of the post-norm row can then flip by one ulp, so the
bounds below allow one BF16 ulp of the post-norm row, carried through the gate and the pre-norm, plus one rounding of
each output.

The op shares its IPC inbox and per-row call counters with the MoE finalize all-reduce (finalize_allreduce); the
interleaved cases check both ops against their references when their calls alternate, eagerly and in one graph. The
finalize all-reduce is also checked bitwise against the path it replaces (the FlyDSL finalize, then the TP group's
aiter all-reduce), and an inbox created too small for this op must make it fall back, not fail."""

import os

import pytest
import torch

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.environ import envs
from sglang.srt.layers.communication.muse_spark_attn_all_reduce_boundary import (
    MuseSparkAttnAllReduceBoundary,
    boundary_supported,
)
from sglang.srt.runtime_context import get_parallel, reset_context
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=180, stage="base-c", runner_config="large-8-gpu-amd-mi35x")
pytestmark = pytest.mark.skipif(
    not is_hip() or "LOCAL_RANK" not in os.environ,
    reason="run through the multi-GPU entry point",
)

H = 8192
ROWS = [32, 64, 128, 160, 256, 512]
PROBE_EPS = 2.0**40
PROBE_SCALE = 2.0**-20


@pytest.fixture(scope="module")
def group():
    """The TP group the server builds (aiter custom all-reduce, inputs copied in under graph capture)."""
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if not is_gfx95_supported() or world not in (4, 8):
        pytest.skip("requires a gfx950 group of four or eight GPUs")
    torch.cuda.set_device(rank)
    torch.cuda.set_stream(torch.cuda.Stream())
    with envs.SGLANG_AITER_CAPTURE_COPY_IN.override(True):
        init_distributed_environment(
            world_size=world, rank=rank, local_rank=rank, backend="nccl"
        )
        publish_build_topology(
            tp_size=world, world_rank=rank, moe_runner_backend="aiter"
        )
        initialize_model_parallel()
        yield get_parallel().tp_group
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


@pytest.fixture(scope="module")
def op(group):
    return MuseSparkAttnAllReduceBoundary(
        group.cpu_group, torch.device("cuda", torch.cuda.current_device())
    )


@pytest.fixture(scope="module")
def fin(group, op):
    from sglang.srt.rocm_muse_spark.finalize_allreduce import MuseFinalizeAllreduce

    f = MuseFinalizeAllreduce(
        group.cpu_group, torch.device("cuda", torch.cuda.current_device())
    )
    assert f.inbox is op.inbox
    return f


def _boundary(probe: bool):
    """The decoder layer's attention boundary (weightless post-norm, channel-wise gate, weighted pre-norm)."""
    from sglang.srt.rocm_muse_spark.fused_norm_residual import (
        FusedPostNormResidualPreNorm,
    )
    from sglang.srt.rocm_muse_spark.layers import (
        MuseSpark1xNormPreservingResidualConnection,
        MuseSpark1xRMSNorm,
    )

    g = torch.Generator().manual_seed(1)
    post = MuseSpark1xRMSNorm(
        H,
        eps=PROBE_EPS if probe else 1e-8,
        has_weight=False,
        is_post_norm=True,
        zero_centered_gamma=True,
        post_norm_gain_center_type="one",
        residual_id=3,
    )
    pre = MuseSpark1xRMSNorm(H, eps=1e-5, has_weight=True, zero_centered_gamma=True)
    gate = MuseSpark1xNormPreservingResidualConnection(H, temperature=0.3)
    with torch.no_grad():
        pre.weight.copy_(torch.randn(H, generator=g) * 0.2)
        gate.gate.copy_(torch.randn(H, generator=g) * 0.5)
    for m in (post, pre, gate):
        m.cuda()
    gate.precompute_coefficients()
    b = FusedPostNormResidualPreNorm(post, gate, pre)
    if probe:
        _, alpha, beta, _, _ = b.kernel_operands(torch.bfloat16)
        alpha.zero_()
        beta.fill_(1.0)
    assert boundary_supported(b)
    return b


def _inputs(rows, seed):
    rank = get_parallel().tp_group.rank_in_group
    g = torch.Generator(device="cuda").manual_seed(seed * 1009 + rank)
    partial = torch.randn(rows, H, device="cuda", generator=g).to(torch.bfloat16)
    g.manual_seed(seed * 1009 + 4242)  # the residual stream is replicated
    stream = torch.randn(rows, H, device="cuda", generator=g) * 4.0
    return partial, stream


def _ulps(a, b):
    """BF16 ulp distance."""

    def ordered(t):
        i = t.contiguous().view(torch.int16).int()
        return torch.where(i < 0, -(i & 0x7FFF), i)

    return (ordered(a) - ordered(b)).abs()


def test_allreduce_sums_are_aiters(group, op):
    b = _boundary(probe=True)
    # Every row count four times in a row: the inbox slots rotate (call % 3) and the owners change between widths.
    for rows in ROWS + ROWS[::-1]:
        for seed in range(4):
            partial, stream = _inputs(rows, seed)
            ref = group.all_reduce(partial.clone()).float() * PROBE_SCALE
            _, new_stream, _, _ = op(partial, stream, b, fp8_out=False)
            torch.cuda.synchronize()
            # The fused sum writes +0.0 where aiter may write -0.0.
            assert torch.equal(new_stream + 0.0, ref + 0.0), (rows, seed)


def test_negative_zero_partials(group, op):
    """-0.0 in a partial is the inbox's empty-record pattern: the senders push it as +0.0, so a partial with single
    -0.0 lanes, whole 16-byte records of -0.0 (on every rank, or next to +0.0 on the others) or a whole row of -0.0
    still sums to aiter's row (with +0.0 for its -0.0)."""
    b = _boundary(probe=True)
    rank = get_parallel().tp_group.rank_in_group
    for rows in ROWS:
        for seed in range(3):
            partial, stream = _inputs(rows, seed)
            partial[:, rank::61] = -0.0
            partial[:, 64:72] = -0.0
            partial[:, 512:520] = -0.0 if rank % 2 else 0.0
            partial[rows // 2] = -0.0
            ref = group.all_reduce(partial.clone()).float() * PROBE_SCALE
            _, new_stream, _, _ = op(partial, stream, b, fp8_out=False)
            torch.cuda.synchronize()
            assert torch.equal(new_stream + 0.0, ref + 0.0), (rows, seed)


@pytest.mark.parametrize("rows", ROWS)
@pytest.mark.parametrize("fp8_out", [False, True])
def test_boundary_within_bounds_of_triton(group, op, rows, fp8_out):
    b = _boundary(probe=False)
    partial, stream = _inputs(rows, seed=rows + fp8_out)
    reduced = group.all_reduce(partial.clone())
    if fp8_out:
        ref_out, ref_stream, _, ref_q, ref_s = b.forward_fp8(
            stream, reduced, branch_dtype=torch.bfloat16
        )
    else:
        ref_out, ref_stream, _ = b.forward(stream, reduced, branch_dtype=torch.bfloat16)
    out, new_stream, q, s = op(partial, stream, b, fp8_out=fp8_out)
    torch.cuda.synchronize()
    pre_weight, _, beta, _, _ = b.kernel_operands(torch.bfloat16)

    # One BF16 ulp of the post-norm row, carried into the new stream (times beta) and on through the pre-norm.
    post = reduced.float() * torch.rsqrt(reduced.float().square().mean(-1, True))
    stream_err = beta.abs() * post.abs() * 2.0**-7
    # plus one FP32 rounding of the new stream on each side (where beta or the post-norm row is ~0)
    assert (
        (new_stream - ref_stream).abs()
        <= stream_err + torch.maximum(new_stream.abs(), ref_stream.abs()) * 2.0**-23
    ).all()
    rstd2 = torch.rsqrt(ref_stream.square().mean(-1, True) + 1e-5)
    pre_err = stream_err * rstd2 * pre_weight.float().abs()
    out_f, ref_f = out.float(), ref_out.float()
    # plus one BF16 rounding on each side
    assert (
        (out_f - ref_f).abs()
        <= pre_err + torch.maximum(out_f.abs(), ref_f.abs()) * 2.0**-7
    ).all()
    if fp8_out:
        assert ((s - ref_s).abs() <= ref_s * 2.0**-7).all()
        deq = q.float() * s[:, None]
        ref_deq = ref_q.float() * ref_s[:, None]
        # one E4M3 ulp (3 mantissa bits; the subnormal step is 2^-9 of the scale)
        fp8_ulp = torch.maximum(
            torch.maximum(deq.abs(), ref_deq.abs()) * 2.0**-3, ref_s[:, None] * 2.0**-9
        )
        assert ((deq - ref_deq).abs() <= pre_err + fp8_ulp).all()


def test_graph_replay(group, op):
    rows = 160
    b = _boundary(probe=False)
    partial, stream = _inputs(rows, seed=0)
    graph = torch.cuda.CUDAGraph()
    with group.graph_capture() as capture:
        with torch.cuda.graph(graph, stream=capture.stream):
            out, new_stream, q, s = op(partial, stream, b, fp8_out=True)
    for seed in range(1, 5):
        p, st = _inputs(rows, seed)
        partial.copy_(p)
        stream.copy_(st)
        graph.replay()
        eager = op(partial, stream, b, fp8_out=True)
        torch.cuda.synchronize()
        for got, want in zip((out, new_stream, q, s), eager):
            assert torch.equal(got.view(torch.uint8), want.view(torch.uint8)), seed


FIN_H = 4096
FIN_EXPERTS = 256
FIN_EPS = 1e-6
FIN_GAIN = 1.0
# Widths and boundary forms of the interleaved sequence: probe (bitwise sums), real without / with the FP8 copy.
INTERLEAVED = [
    (32, "probe"),
    (160, "real"),
    (512, "fp8"),
    (160, "probe"),
    (32, "fp8"),
    (512, "real"),
] * 3


def _finalize_inputs(rows, seed):
    """Per-rank expert rows; replicated routing (top-8 of 256 experts) and post-expert norm weight."""
    world = get_parallel().tp_group.world_size
    rank = get_parallel().tp_group.rank_in_group
    g = torch.Generator(device="cuda").manual_seed(seed * 7919 + rank)
    y = torch.randn(rows * 8, FIN_H, device="cuda", generator=g).to(torch.bfloat16)
    g.manual_seed(seed * 7919 + 5151)
    gamma = (torch.randn(FIN_H, device="cuda", generator=g) * 0.1).to(torch.bfloat16)
    scores = torch.rand(rows, 8, device="cuda", generator=g)
    ids = torch.rand(rows, FIN_EXPERTS, device="cuda", generator=g).argsort(-1)[:, :8]
    num_local = FIN_EXPERTS // world
    return (y, gamma, scores, ids.int().contiguous(), rank * num_local, num_local)


def _run_finalize(fin, inputs):
    return fin(*inputs, eps=FIN_EPS, gain=FIN_GAIN)


def _attn_reference(group, b, form, partial, stream):
    reduced = group.all_reduce(partial.clone())
    if form == "fp8":
        out, new_stream, _, q, s = b.forward_fp8(
            stream, reduced, branch_dtype=torch.bfloat16
        )
        return reduced, (out, new_stream, q, s)
    out, new_stream, _ = b.forward(stream, reduced, branch_dtype=torch.bfloat16)
    return reduced, (out, new_stream, None, None)


def _check_attn(b, form, reduced, got, want):
    """Bitwise sums for the probe boundary; the Triton bounds of test_boundary_within_bounds_of_triton otherwise."""
    out, new_stream, q, s = got
    if form == "probe":
        assert torch.equal(new_stream + 0.0, reduced.float() * PROBE_SCALE + 0.0)
        return
    ref_out, ref_stream, ref_q, ref_s = want
    pre_weight, _, beta, _, _ = b.kernel_operands(torch.bfloat16)
    post = reduced.float() * torch.rsqrt(reduced.float().square().mean(-1, True))
    stream_err = beta.abs() * post.abs() * 2.0**-7
    assert (
        (new_stream - ref_stream).abs()
        <= stream_err + torch.maximum(new_stream.abs(), ref_stream.abs()) * 2.0**-23
    ).all()
    rstd2 = torch.rsqrt(ref_stream.square().mean(-1, True) + 1e-5)
    pre_err = stream_err * rstd2 * pre_weight.float().abs()
    out_f, ref_f = out.float(), ref_out.float()
    assert (
        (out_f - ref_f).abs()
        <= pre_err + torch.maximum(out_f.abs(), ref_f.abs()) * 2.0**-7
    ).all()
    if form == "fp8":
        assert ((s - ref_s).abs() <= ref_s * 2.0**-7).all()
        deq, ref_deq = q.float() * s[:, None], ref_q.float() * ref_s[:, None]
        fp8_ulp = torch.maximum(
            torch.maximum(deq.abs(), ref_deq.abs()) * 2.0**-3, ref_s[:, None] * 2.0**-9
        )
        assert ((deq - ref_deq).abs() <= pre_err + fp8_ulp).all()


def _equal_bits(a, b):
    return torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_interleaved_with_finalize_allreduce(group, op, fin):
    """Attention all-reduce + boundary and the MoE finalize all-reduce alternating on the shared counters, at changing
    widths: each matches its reference (finalize: the same call run alone, bitwise)."""
    bounds = {"probe": _boundary(probe=True), "real": _boundary(probe=False)}
    bounds["fp8"] = bounds["real"]
    steps = []
    for i, (rows, form) in enumerate(INTERLEAVED):
        fin_inputs = _finalize_inputs(rows, seed=100 + i) if fin.applies(rows) else None
        fin_ref = _run_finalize(fin, fin_inputs) if fin_inputs else None
        steps.append((rows, form, _inputs(rows, seed=200 + i), fin_inputs, fin_ref))
    torch.cuda.synchronize()
    for rows, form, (partial, stream), fin_inputs, fin_ref in steps:
        b = bounds[form]
        reduced, want = _attn_reference(group, b, form, partial, stream)
        got = op(partial, stream, b, fp8_out=form == "fp8")
        fin_out = _run_finalize(fin, fin_inputs) if fin_inputs else None
        torch.cuda.synchronize()
        _check_attn(b, form, reduced, got, want)
        if fin_inputs:
            assert _equal_bits(fin_out, fin_ref), (rows, form)


def test_interleaved_graph_replay(group, op, fin):
    """One graph of attention / finalize calls alternating at 160 and 32 rows, replayed between eager calls."""
    b = _boundary(probe=True)
    widths = [160, 32, 160]
    attn_in = [_inputs(rows, seed=300 + j) for j, rows in enumerate(widths)]
    fin_in = [_finalize_inputs(rows, seed=400 + j) for j, rows in enumerate(widths)]
    graph = torch.cuda.CUDAGraph()
    outs = []
    with group.graph_capture() as capture:
        with torch.cuda.graph(graph, stream=capture.stream):
            for j, rows in enumerate(widths):
                a = op(*attn_in[j], b, fp8_out=False)
                f = _run_finalize(fin, fin_in[j]) if fin.applies(rows) else None
                outs.append((a, f))
    for seed in range(1, 5):
        for j, rows in enumerate(widths):
            p, st = _inputs(rows, seed=500 + 10 * seed + j)
            attn_in[j][0].copy_(p)
            attn_in[j][1].copy_(st)
            fin_in[j][0].copy_(_finalize_inputs(rows, seed=600 + 10 * seed + j)[0])
        graph.replay()
        torch.cuda.synchronize()
        for j, rows in enumerate(widths):
            (_, new_stream, _, _), f = outs[j]
            ref = group.all_reduce(attn_in[j][0].clone()).float() * PROBE_SCALE
            assert torch.equal(new_stream + 0.0, ref + 0.0), (seed, j)
            if f is not None:
                assert _equal_bits(f, _run_finalize(fin, fin_in[j])), (seed, j)
            op(*attn_in[j], b, fp8_out=False)
        torch.cuda.synchronize()


def _flydsl_finalize_all_reduce(group, inputs):
    """The path the fused finalize all-reduce replaces: this rank's FlyDSL finalize, then the TP all-reduce."""
    from sglang.srt.rocm_muse_spark.mxfp4_moe import _finalize_per_slot

    return group.all_reduce(_finalize_per_slot(*inputs, FIN_EPS, FIN_GAIN))


def _finalize_inputs_with_zeros(rows, seed):
    """_finalize_inputs with -0.0 lanes, a row whose slots are all -0.0, and a row routed to rank 0's experts only
    (a zero partial on the other ranks)."""
    y, gamma, scores, ids, local_start, num_local = _finalize_inputs(rows, seed)
    y[:, 3::97] = -0.0
    y[(rows // 2) * 8 : (rows // 2) * 8 + 8] = -0.0
    ids[rows - 1] = torch.arange(8, device=ids.device, dtype=ids.dtype)
    return y, gamma, scores, ids, local_start, num_local


def test_finalize_matches_flydsl_finalize_then_all_reduce(group, op, fin):
    """The finalize all-reduce on the shared inbox against the unfused pair at 4-512 rows, alternating with attention
    calls: bitwise, except that a -0.0 may come out +0.0."""
    b = _boundary(probe=True)
    world = group.world_size
    widths = [w for w in [4, 8, 16, 32, 96, 160, 256, 264, 512] if fin.applies(w)]
    for i, rows in enumerate(widths + widths[::-1]):
        if op.applies(rows):
            partial, stream = _inputs(rows, seed=800 + i)
            ref = group.all_reduce(partial.clone()).float() * PROBE_SCALE
            _, new_stream, _, _ = op(partial, stream, b, fp8_out=False)
        inputs = _finalize_inputs_with_zeros(rows, seed=900 + i)
        want = _flydsl_finalize_all_reduce(group, inputs)
        got = _run_finalize(fin, inputs)
        torch.cuda.synchronize()
        assert _equal_bits(got + 0.0, want + 0.0), (rows, world)
        if op.applies(rows):
            assert torch.equal(new_stream + 0.0, ref + 0.0), rows


def test_attention_falls_back_on_a_small_inbox(group, fin, monkeypatch):
    """The finalize all-reduce created the shared inbox with its own 8 KB records (as when the attention op was off at
    model construction); attaching the attention op afterwards keeps the all-reduce + Triton boundary on every rank
    with one warning, and the finalize all-reduce on that inbox gives the bits it gives on the full-size shared inbox
    (test_finalize_matches_flydsl_finalize_then_all_reduce checks those against the unfused pair)."""
    from sglang.srt.layers.communication import (
        muse_spark_attn_all_reduce_boundary as attn_ar,
    )
    from sglang.srt.layers.communication.muse_spark_ipc_inbox import MuseSparkIpcInbox
    from sglang.srt.rocm_muse_spark.finalize_allreduce import (
        ROW_BYTES,
        MuseFinalizeAllreduce,
    )

    device = torch.device("cuda", torch.cuda.current_device())
    monkeypatch.setattr(
        "sglang.srt.layers.communication.muse_spark_ipc_inbox._inbox", None
    )
    monkeypatch.setattr(attn_ar, "_instance", None)
    monkeypatch.setattr(attn_ar, "_unavailable", False)
    warnings = []
    monkeypatch.setattr(
        attn_ar.logger, "warning", lambda msg, *args: warnings.append(msg % args)
    )
    small = MuseFinalizeAllreduce(group.cpu_group, device, inbox_row_bytes=ROW_BYTES)
    assert small.inbox is not fin.inbox and small.inbox.row_bytes == ROW_BYTES

    assert attn_ar.ensure_attn_all_reduce_boundary(group.cpu_group, device) is None
    assert attn_ar.ensure_attn_all_reduce_boundary(group.cpu_group, device) is None
    assert len(warnings) == 1 and f"{ROW_BYTES} B records" in warnings[0], warnings
    assert MuseSparkIpcInbox.existing() is small.inbox

    b = _boundary(probe=False)
    for i, rows in enumerate([w for w in [32, 160, 512, 8] if small.applies(w)]):
        partial, stream = _inputs(rows, seed=1000 + i)
        b.forward(stream, group.all_reduce(partial), branch_dtype=torch.bfloat16)
        inputs = _finalize_inputs_with_zeros(rows, seed=1100 + i)
        want = _run_finalize(fin, inputs)
        got = small(*inputs, eps=FIN_EPS, gain=FIN_GAIN)
        torch.cuda.synchronize()
        assert _equal_bits(got + 0.0, want + 0.0), rows


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(4, 8))
