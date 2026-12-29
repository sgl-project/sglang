"""The 64-head FP8 sparse MLA prefill path on gfx950: the Gluon kernel, the Triton
h64 kernel it falls back to, and the gates that pick between them."""

import pytest
import torch

import sglang.kernels.ops.attention.dsa.triton_sparse_mla as tsm
from sglang.kernels.ops.attention.dsa.triton_sparse_mla import (
    _use_prefill_fp8_h64,
    triton_sparse_mla_fwd,
)
from sglang.srt.environ import envs
from sglang.srt.utils import is_gfx95_supported, is_hip
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=150, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not is_hip() or not is_gfx95_supported(),
    reason="the 64-head fp8 prefill kernels are gfx950-only",
)

_HEADS, _DV, _DR = 64, 512, 64
_ROWS = 256  # the fewest rows the h64 path takes (_PREFILL_FP8_H64_MIN_ROWS)
_VERIFY_ROWS = 320  # a 64-request target-verify batch at 5 draft tokens
_POOL = 1 << 14
_SM_SCALE = (_DV + _DR) ** -0.5
# Both kernels round P to e4m3 for PV, which alone caps the SNR against the fp32
# reference near 32 dB on these inputs; both measure 31-33 dB.
_MIN_SNR_DB = 28.0


def _gluon_module():
    """The Gluon kernel's module, or a skip on a Triton that cannot build it."""
    if not tsm._gluon_prefill_importable():
        pytest.skip("this Triton cannot build the Gluon sparse MLA prefill kernel")
    if tsm._GLUON_PREFILL_BUILD_ERRORS:
        # without this every later case only reports "took triton", which says
        # nothing about why the kernel turned itself off
        pytest.fail(
            f"the Gluon prefill turned itself off: {tsm._GLUON_PREFILL_BUILD_ERRORS}"
        )
    return pytest.importorskip(
        "sglang.kernels.ops.attention.dsa.gluon_sparse_mla_prefill"
    )


def _inputs(topk, q_dtype, seed=0):
    """GLM-5.x prefill rows over a raw fp8 KV pool of 576-byte rows, with a row that
    has no key, a row with a -1 tail and a row whose -1s sit between its keys."""
    torch.manual_seed(seed)

    def rand(*shape, dtype):
        return (torch.randn(*shape, device="cuda") * 0.5).clamp_(-4, 4).to(dtype)

    kv = rand(_POOL, 1, _DV + _DR, dtype=torch.float8_e4m3fn)
    q_nope = rand(_ROWS, _HEADS, _DV, dtype=q_dtype)
    q_rope = rand(_ROWS, _HEADS, _DR, dtype=q_dtype)
    idx = torch.randint(0, _POOL, (_ROWS, topk), device="cuda", dtype=torch.int32)
    idx[0] = -1
    idx[1, topk // 2 :] = -1
    idx[2, ::2] = -1
    return q_nope, q_rope, kv, idx


def _verify_inputs(topk, seed=0):
    """A target-verify batch, which the row-count routing sends to these kernels too:
    q is left in the head-major layout the draft gather produces, q is fp8 as the
    decode path quantizes it, and every row keeps a -1 tail of its own length."""
    torch.manual_seed(seed)

    def head_major(dim):
        q = (torch.randn(_HEADS, _VERIFY_ROWS, dim, device="cuda") * 0.5).clamp_(-4, 4)
        return q.to(torch.float8_e4m3fn).transpose(0, 1)

    kv = (torch.randn(_POOL, 1, _DV + _DR, device="cuda") * 0.5).clamp_(-4, 4)
    kv = kv.to(torch.float8_e4m3fn)
    q_nope, q_rope = head_major(_DV), head_major(_DR)
    idx = torch.randint(
        0, _POOL, (_VERIFY_ROWS, topk), device="cuda", dtype=torch.int32
    )
    # a verify row always sees its own prefix, so none of them come out empty
    lengths = torch.randint(64, topk + 1, (_VERIFY_ROWS,), device="cuda")
    idx = torch.where(torch.arange(topk, device="cuda") < lengths[:, None], idx, -1)
    return q_nope, q_rope, kv, idx.to(torch.int32).contiguous()


def _reference(q_nope, q_rope, kv, idx):
    """fp32 (out, natural-log lse) a row at a time, so the gather stays small. A row
    with no key gives 0 and -inf, which is what both kernels promise."""
    q = torch.cat([q_nope.float(), q_rope.float()], -1)
    out = torch.zeros(q.shape[0], _HEADS, _DV, device=q.device)
    lse = torch.full((q.shape[0], _HEADS), float("-inf"), device=q.device)
    for t in range(q.shape[0]):
        slots = idx[t][idx[t] >= 0].long()
        if slots.numel() == 0:
            continue
        keys = kv[slots, 0].float()
        scores = q[t] @ keys.T * _SM_SCALE
        out[t] = torch.softmax(scores, -1) @ keys[:, :_DV]
        lse[t] = torch.logsumexp(scores, -1)
    return out, lse


def _snr_db(ref, out):
    noise = (out.float() - ref).pow(2).mean()
    return float(10 * torch.log10(ref.pow(2).mean() / noise))


@pytest.fixture
def fresh_gluon(monkeypatch):
    """The Gluon module as if nothing had compiled yet. What has is module state, so it
    is put back afterwards and one test cannot disable the kernel for the rest."""
    gluon_mod = _gluon_module()
    monkeypatch.setattr(gluon_mod, "_BUILT", set())
    monkeypatch.setattr(tsm, "_GLUON_PREFILL_BUILD_ERRORS", {})
    return gluon_mod


@pytest.mark.parametrize("topk", [1024, 2048, 4096])
@pytest.mark.parametrize(
    "q_dtype", [torch.bfloat16, torch.float8_e4m3fn], ids=["bf16_q", "fp8_q"]
)
@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_prefill_fp8_h64_matches_reference(topk, q_dtype, gluon, monkeypatch):
    """Both 64-head kernels attend over the same keys as an fp32 reference and report
    the same natural-log LSE, at every top-k the Gluon kernel accepts."""
    if gluon:
        _gluon_module()
    q_nope, q_rope, kv, idx = _inputs(topk, q_dtype, seed=topk)
    took = []
    triton_h64 = tsm._triton_sparse_mla_fwd_prefill_fp8_h64
    run_gluon = tsm._run_gluon_sparse_mla_prefill

    def spy_triton(*args, **kwargs):
        took.append("triton")
        return triton_h64(*args, **kwargs)

    def spy_gluon(*args, **kwargs):
        took.append("gluon")
        return run_gluon(*args, **kwargs)

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_prefill_fp8_h64", spy_triton)
    monkeypatch.setattr(tsm, "_run_gluon_sparse_mla_prefill", spy_gluon)

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
        out, lse = triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE, _DV, return_lse=True
        )

    assert took == (["gluon"] if gluon else ["triton"])
    assert out.shape == (1, _ROWS, _HEADS, _DV) and lse.shape == (_ROWS, _HEADS)
    # the fully masked row reads nothing at all
    assert torch.all(out[0, 0] == 0) and torch.all(torch.isneginf(lse[0]))
    ref, ref_lse = _reference(q_nope, q_rope, kv, idx)
    keep = torch.arange(_ROWS, device=out.device) != 0
    assert _snr_db(ref[keep], out[0][keep]) > _MIN_SNR_DB
    torch.testing.assert_close(lse[keep], ref_lse[keep], rtol=0, atol=2e-2)


@pytest.mark.parametrize("topk", [1024, 2048, 4096])
@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_constant_value_does_not_depend_on_key_order(topk, gluon):
    """64 keys score low and the rest score 4.75 * _SM_SCALE nats higher, and every key
    holds the same value, so the weighted average is that value in either key order. The
    high scores all round the same way in fp8: only normalizing by the rounded P that PV
    multiplies cancels an error so many keys share."""
    if gluon:
        _gluon_module()
    q_nope = torch.zeros(_ROWS, _HEADS, _DV, device="cuda", dtype=torch.bfloat16)
    q_rope = torch.zeros(_ROWS, _HEADS, _DR, device="cuda", dtype=torch.bfloat16)
    q_rope[..., :2] = 1
    kv = torch.zeros(topk, 1, _DV + _DR, device="cuda")
    kv[..., :_DV] = 0.5
    kv[64:, 0, _DV : _DV + 2] = torch.tensor([2.5, 2.25], device="cuda")
    kv = kv.to(torch.float8_e4m3fn)
    low_first = torch.arange(topk, device="cuda", dtype=torch.int32).repeat(_ROWS, 1)

    for idx in (low_first, low_first.flip(1)):
        with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
            out, lse = triton_sparse_mla_fwd(
                q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE, _DV, return_lse=True
            )
        ref, ref_lse = _reference(q_nope, q_rope, kv, idx)
        # the Triton kernel still normalizes by the unrounded P: 0.4% off at top-k 1024
        atol = 0.0 if gluon else 2.5e-3
        torch.testing.assert_close(
            out[0].float(), torch.full_like(ref, 0.5), rtol=0, atol=atol
        )
        torch.testing.assert_close(lse, ref_lse, rtol=0, atol=1e-4)


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_masked_slots_ignore_nans_in_an_unselected_row(gluon):
    """KV row 0 is what a -1 slot used to read. Filled with NaNs and selected by no
    query, it must not change any output: not the fully masked row 0, nor rows 1 and 2,
    which mix -1s with keys and came out as zeros."""
    if gluon:
        _gluon_module()
    q_nope, q_rope, kv, idx = _inputs(1024, torch.bfloat16, seed=3)
    idx[idx == 0] = 1
    kv.view(torch.uint8)[0] = 0x7F
    assert kv[0].isnan().all()

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
        out, lse = triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE, _DV, return_lse=True
        )

    assert torch.all(out[0, 0] == 0) and torch.all(torch.isneginf(lse[0]))
    ref, ref_lse = _reference(q_nope, q_rope, kv, idx)
    for row in (1, 2):
        assert _snr_db(ref[row], out[0, row]) > _MIN_SNR_DB
    assert _snr_db(ref[1:], out[0, 1:]) > _MIN_SNR_DB
    torch.testing.assert_close(lse[1:], ref_lse[1:], rtol=0, atol=2e-2)


class _UnbuildableKernel:
    """The Gluon kernel, except that one (top-k, q dtype, return_lse) cannot compile."""

    def __init__(self, kernel, broken):
        self.kernel, self.broken, self.attempts = kernel, broken, 0

    def _compile(self, args, kwargs):
        if (kwargs["TILES"] * 64, args[0].dtype, kwargs["STORE_LSE"]) == self.broken:
            self.attempts += 1
            raise AttributeError("injected build failure")

    def warmup(self, *args, grid, **kwargs):
        self._compile(args, kwargs)
        return self.kernel.warmup(*args, grid=grid, **kwargs)

    def __getitem__(self, grid):
        def launch(*args, **kwargs):
            self._compile(args, kwargs)
            return self.kernel[grid](*args, **kwargs)

        return launch


def test_gluon_failure_falls_back_to_triton(fresh_gluon, monkeypatch):
    """A Triton whose Gluon cannot build this kernel only finds out when it compiles,
    so the first failure has to land on the Triton h64 kernel and stay there."""
    variant = (1024, torch.bfloat16, False)
    kernel = _UnbuildableKernel(fresh_gluon._sparse_mla_prefill_kernel, variant)
    monkeypatch.setattr(fresh_gluon, "_sparse_mla_prefill_kernel", kernel)
    q_nope, q_rope, kv, idx = _inputs(1024, torch.bfloat16, seed=1)

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(True):
        first = triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE)
        second = triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE)

    assert kernel.attempts == 1  # the second call does not try Gluon again
    assert list(tsm._GLUON_PREFILL_BUILD_ERRORS) == [variant]
    # the reason survives
    assert "injected build failure" in tsm._GLUON_PREFILL_BUILD_ERRORS[variant]
    ref, _ = _reference(q_nope, q_rope, kv, idx)
    keep = torch.arange(_ROWS, device=first.device) != 0
    assert _snr_db(ref[keep], first[0][keep]) > _MIN_SNR_DB
    torch.testing.assert_close(first, second, rtol=0, atol=0)


@pytest.mark.parametrize("broken_first", [True, False])
@pytest.mark.parametrize(
    "broken",
    [
        (1024, torch.float8_e4m3fn, False),
        (1024, torch.bfloat16, True),
        (2048, torch.bfloat16, False),
    ],
    ids=["q_dtype", "return_lse", "topk"],
)
def test_build_failure_is_scoped_to_its_specialization(
    broken, broken_first, fresh_gluon, monkeypatch
):
    """Each of these differs from the healthy variant in one thing the JIT specializes
    on. Whichever is called first, the broken one goes to Triton, once and for good, and
    the healthy one stays on Gluon."""
    kernel = _UnbuildableKernel(fresh_gluon._sparse_mla_prefill_kernel, broken)
    monkeypatch.setattr(fresh_gluon, "_sparse_mla_prefill_kernel", kernel)
    triton_h64 = tsm._triton_sparse_mla_fwd_prefill_fp8_h64
    fell_back = []

    def spy_triton(*args, **kwargs):
        fell_back.append(True)
        return triton_h64(*args, **kwargs)

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_prefill_fp8_h64", spy_triton)

    healthy = (1024, torch.bfloat16, False)
    order = [broken, healthy] if broken_first else [healthy, broken]
    for topk, q_dtype, return_lse in order * 2:
        fell_back.clear()
        q_nope, q_rope, kv, idx = _inputs(topk, q_dtype, seed=1)
        with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(True):
            triton_sparse_mla_fwd(
                q_nope,
                q_rope,
                kv,
                idx.unsqueeze(1),
                _SM_SCALE,
                return_lse=return_lse,
            )
        assert bool(fell_back) == ((topk, q_dtype, return_lse) == broken)
    assert kernel.attempts == 1
    assert list(tsm._GLUON_PREFILL_BUILD_ERRORS) == [broken]


def test_first_call_allocation_failure_is_not_a_build_failure(fresh_gluon, monkeypatch):
    """Running out of memory on the first call says nothing about whether the kernel
    compiles: it has to reach the caller, and the next call still runs Gluon."""
    q_nope, q_rope, kv, idx = _inputs(1024, torch.bfloat16, seed=1)

    def triton_h64(*args, **kwargs):
        pytest.fail("took the Triton fallback")

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_prefill_fp8_h64", triton_h64)

    def no_memory(*args, **kwargs):
        raise torch.OutOfMemoryError("injected allocation failure")

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(True):
        with monkeypatch.context() as m:
            m.setattr(torch, "empty", no_memory)
            with pytest.raises(torch.OutOfMemoryError, match="injected"):
                triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE)
        assert not tsm._GLUON_PREFILL_BUILD_ERRORS and not fresh_gluon._BUILT
        triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE)
    assert fresh_gluon._BUILT == {(1024, torch.bfloat16, False)}


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_verify_shaped_batch_takes_the_same_kernels(gluon, monkeypatch):
    """The routing is keyed on row count, not on prefill, so a target-verify batch of
    at least 256 rows lands on these kernels as well. It arrives with a head-major q
    and a per-row -1 tail, and has to come out matching the same fp32 reference."""
    if gluon:
        _gluon_module()
    q_nope, q_rope, kv, idx = _verify_inputs(2048, seed=4)
    assert q_nope.stride(0) == _DV  # head-major, not a packed [T, H, D] buffer
    took = []
    triton_h64 = tsm._triton_sparse_mla_fwd_prefill_fp8_h64
    run_gluon = tsm._run_gluon_sparse_mla_prefill

    def spy_triton(*args, **kwargs):
        took.append("triton")
        return triton_h64(*args, **kwargs)

    def spy_gluon(*args, **kwargs):
        took.append("gluon")
        return run_gluon(*args, **kwargs)

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_prefill_fp8_h64", spy_triton)
    monkeypatch.setattr(tsm, "_run_gluon_sparse_mla_prefill", spy_gluon)

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
        out, lse = triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE, _DV, return_lse=True
        )

    assert took == (["gluon"] if gluon else ["triton"])
    ref, ref_lse = _reference(q_nope, q_rope, kv, idx)
    assert _snr_db(ref, out[0]) > _MIN_SNR_DB
    # a short verify row leaves fp8 q's error on the LSE instead of averaging it away
    torch.testing.assert_close(lse, ref_lse, rtol=0, atol=5e-2)


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
def test_verify_batch_replays_in_a_cuda_graph(gluon):
    """Those batches are captured, so replaying one has to keep reading the current
    index rows. The warm-up is what makes the capture safe: compiling the kernel, or
    discovering inside the capture that it has to fall back, would poison it."""
    if gluon:
        _gluon_module()
    q_nope, q_rope, kv, idx = _verify_inputs(2048, seed=5)
    # the replay only sees new rows because both kernels take this tensor as it is;
    # any dtype or layout fix-up would copy it and freeze the captured values
    assert idx.dtype == torch.int32 and idx.is_contiguous()

    def run():
        return triton_sparse_mla_fwd(
            q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE, _DV
        )

    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
        stream = torch.cuda.Stream()
        with torch.cuda.stream(stream):
            run()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = run()

        for seed in (6, 7):
            idx.copy_(_verify_inputs(2048, seed=seed)[3])
            graph.replay()
            torch.cuda.synchronize()
            ref, _ = _reference(q_nope, q_rope, kv, idx)
            assert _snr_db(ref, out[0]) > _MIN_SNR_DB


def test_h64_gates_reject_a_strided_kv_pool():
    """Both h64 kernels read a KV row at ``row * kv.shape[-1]``, so a view whose rows
    are further apart than they are wide must take neither of them."""
    gluon_mod = _gluon_module()
    q_nope, q_rope, kv, idx = _inputs(1024, torch.bfloat16, seed=2)
    wide = torch.empty(_POOL, 1, 2 * (_DV + _DR), device="cuda", dtype=kv.dtype)
    strided = wide[:, :, : _DV + _DR]
    assert strided.shape == kv.shape and strided.stride(0) != strided.shape[-1]

    assert _use_prefill_fp8_h64(q_nope, q_rope, kv, idx, _DV, False)
    assert not _use_prefill_fp8_h64(q_nope, q_rope, strided, idx, _DV, False)
    assert not gluon_mod.supports_gluon_sparse_mla_prefill(
        q_nope, q_rope, strided, idx.unsqueeze(1)
    )


@pytest.mark.parametrize("gluon", [True, False], ids=["gluon", "triton"])
@pytest.mark.parametrize("bad", ["q_nope_width", "q_rope_heads", "q_rope_rows"])
def test_h64_rejects_inconsistent_query_shapes(bad, gluon, monkeypatch):
    """The Gluon gate declines a q_nope narrower than d_v, but the Triton kernel would
    read 512 columns of it anyway, and neither checks that q_rope has q_nope's rows. No
    kernel may be launched on such a query."""
    q_nope, q_rope, kv, idx = _inputs(1024, torch.bfloat16, seed=2)
    if bad == "q_nope_width":
        q_nope = q_nope[..., :256].contiguous()
    elif bad == "q_rope_heads":
        q_rope = q_rope[:, :32].contiguous()
    else:
        q_rope = q_rope[:128].contiguous()

    def launched(*args, **kwargs):
        pytest.fail("launched a kernel on an inconsistent query")

    monkeypatch.setattr(tsm, "_triton_sparse_mla_fwd_prefill_fp8_h64", launched)
    monkeypatch.setattr(tsm, "_run_gluon_sparse_mla_prefill", launched)
    with envs.SGLANG_USE_GLUON_SPARSE_MLA_PREFILL.override(gluon):
        with pytest.raises(ValueError, match="q_nope"):
            triton_sparse_mla_fwd(q_nope, q_rope, kv, idx.unsqueeze(1), _SM_SCALE)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v"]))
