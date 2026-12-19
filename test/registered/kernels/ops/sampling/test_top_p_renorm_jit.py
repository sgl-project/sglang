import pytest
import torch

from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")

top_p_renorm_jit = pytest.importorskip("sglang.kernels.ops.sampling.top_p_renorm_jit")


def _reference(probs: torch.Tensor, top_p: torch.Tensor):
    """fp64 top-p renorm, and the rows whose boundary sits within fp32 rounding of the target."""
    pos = probs.double().nan_to_num(nan=0.0).clamp(min=0.0)
    total = pos.sum(1, keepdim=True)
    s = pos.sort(1, descending=True).values
    cs = s.cumsum(1)
    need = top_p.double()[:, None] * total
    npos = (pos > 0).sum(1, keepdim=True)
    k = torch.minimum((cs < need).sum(1, keepdim=True), (npos - 1).clamp(min=0))
    keep = (pos >= s.gather(1, k)) & (pos > 0)
    keep |= (top_p[:, None] >= 1) & (pos > 0)
    kept = (pos * keep).sum(1, keepdim=True)
    out = torch.where(keep, pos / torch.where(kept > 1e-8, kept, 1.0), 0.0)
    before = cs.gather(1, (k - 1).clamp(min=0)) * (k > 0)
    tol = 1e-5 * total
    ambiguous = ((before - need).abs() < tol) | ((cs.gather(1, k) - need).abs() < tol)
    return out, ambiguous.squeeze(1)


def _zipf(rows: int, vocab: int, alpha: float) -> torch.Tensor:
    rank = torch.arange(1, vocab + 1, device="cuda", dtype=torch.float32)
    perm = torch.argsort(torch.rand(rows, vocab, device="cuda"), dim=1)
    logits = torch.gather((-alpha * rank.log()).expand(rows, vocab), 1, perm)
    return torch.softmax(logits + 0.3 * torch.randn(rows, vocab, device="cuda"), -1)


def _check(probs: torch.Tensor, top_p: torch.Tensor):
    out = top_p_renorm_jit.top_p_renorm_probs(probs, top_p).double()
    ref, ambiguous = _reference(probs, top_p)
    differ = ((out > 0) != (ref > 0)).any(1)
    assert not (differ & ~ambiguous).any(), (
        f"rows {torch.nonzero(differ & ~ambiguous).flatten().tolist()}"
    )
    same = ~differ
    torch.testing.assert_close(out[same], ref[same], rtol=1e-5, atol=1e-7)


def _rows(case: str, rows: int, vocab: int) -> torch.Tensor:
    if case == "sharp":  # nucleus of a few entries: the candidate path
        return _zipf(rows, vocab, 2.0)
    if case == "peaked":
        return _zipf(rows, vocab, 1.3)
    if case == "flat":  # nucleus over most of the row: the radix path
        return _zipf(rows, vocab, 0.4)
    if case == "level1":  # one top-level bin holds the whole row
        return (1 + 0.01 * torch.rand(rows, vocab, device="cuda")) / vocab
    if case == "level2":  # one second-level bin holds the whole row
        return (1 + 1e-4 * torch.rand(rows, vocab, device="cuda")) / vocab
    if case == "light":  # row mass 0.3
        return _zipf(rows, vocab, 1.3) * 0.3
    if case == "heavy":  # row mass 3
        return _zipf(rows, vocab, 1.3) * 3.0
    raise AssertionError(case)


@pytest.mark.parametrize(
    "case", ["sharp", "peaked", "flat", "level1", "level2", "light", "heavy"]
)
@pytest.mark.parametrize("vocab", [50, 1001, 129280])
@pytest.mark.parametrize("p", [0.5, 0.95])
def test_matches_reference(case, vocab, p):
    torch.manual_seed(0)
    probs = _rows(case, 16, vocab)
    _check(probs, torch.full((16,), p, device="cuda"))


def test_per_row_top_p_and_edges():
    torch.manual_seed(0)
    vocab = 129280
    probs = _zipf(64, vocab, 1.3)
    top_p = torch.rand(64, device="cuda") * 0.95 + 0.05
    top_p[:4] = torch.tensor([1.0, 1e-6, 0.999999, 1.5], device="cuda")
    _check(probs, top_p)

    edges = torch.zeros(5, vocab, device="cuda")
    edges[0, 7] = 1.0  # one-hot
    edges[1] = 1.0 / vocab  # every entry tied
    edges[2, :1000] = 1e-3  # 1000 tied entries; p = 0.5 needs 500 of them
    edges[3] = _zipf(1, vocab, 1.3)[0]
    edges[3, torch.randint(0, vocab, (10,))] = float("nan")  # NaN is never kept
    # edges[4]: all zero stays all zero
    _check(edges, torch.tensor([0.95, 0.95, 0.5, 0.95, 0.95], device="cuda"))


@pytest.mark.parametrize("threads", [512, 1024])
def test_same_input_gives_same_bits(threads):
    """Identical rows in one launch and repeated launches agree bit for bit."""
    torch.manual_seed(0)
    vocab = 129280
    # a flat row takes the histogram path, a peaked one the candidate sort
    rows = torch.cat([_rows("flat", 1, vocab), _rows("peaked", 1, vocab)])
    probs = rows.repeat_interleave(48, dim=0)
    top_p = torch.full((96,), 0.95, device="cuda")
    ref = top_p_renorm_jit.top_p_renorm_probs(probs, top_p, threads=threads)
    for copies in (ref[:48], ref[48:]):
        assert torch.equal(copies, copies[:1].expand_as(copies))
    for _ in range(20):
        out = top_p_renorm_jit.top_p_renorm_probs(probs, top_p, threads=threads)
        assert torch.equal(out, ref)


def test_histogram_capacity():
    probs = torch.empty((1, 2**20 + 1), device="cuda")
    top_p = torch.tensor([0.95], device="cuda")
    assert top_p_renorm_jit.can_top_p_renorm(probs[:, :-1], top_p)
    assert not top_p_renorm_jit.can_top_p_renorm(probs, top_p)


def test_deterministic_fallback_skips_radix(monkeypatch):
    from sglang.srt.layers import sampling_renorm

    monkeypatch.setattr(sampling_renorm, "_TOP_P_RENORM_RADIX", True)
    monkeypatch.setattr(sampling_renorm, "_FI_TOP_P_DETERMINISTIC", False)
    probs = torch.tensor([[0.25, 0.75]], device="cuda")
    top_p = torch.tensor([0.6], device="cuda")
    expected = torch.tensor([[0.0, 1.0]], device="cuda")
    monkeypatch.setattr(
        sampling_renorm._platform, "top_p_renorm_prob", lambda *_: expected
    )
    assert (
        sampling_renorm._top_p_renorm_prob(probs, top_p, deterministic=True) is expected
    )


def test_unaligned_rows_take_the_scalar_path():
    torch.manual_seed(0)
    base = _zipf(8, 4097, 1.3)
    probs = base[:, 1:]  # 4-byte offset rows: no 16-byte loads
    _check(probs, torch.full((8,), 0.9, device="cuda"))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
