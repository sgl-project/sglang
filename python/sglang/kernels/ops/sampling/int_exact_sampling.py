"""Device-independent sampling and log-softmax of the int_exact recipe
(quantization="int_exact"), in plain torch ops so a CPU replay gives the same results.

Every operation is elementwise IEEE arithmetic, a sort, a fixed-tree sum or exact integer
arithmetic, so the results depend only on the fp32 logits and per-request settings, never
on the batch, the device or the library.

- int_exact_log_softmax: (x - max) - log(sum exp(x - max)) in fp64, a polynomial exp and
  log and a fixed pairwise tree over the vocabulary; rounded once to fp32.
- int_exact_sample: temperature by true division, a stable descending sort, weights
  exp(x - max) as integers (floor(e * 2^32), int64), top-k / top-p / min-p on those
  integers (top-p against the whole distribution, as the default sampler), and
  inverse-CDF sampling with exact int64 prefix sums and a counter-based
  uniform keyed by (seed, position): SplitMix64, 24 random bits. A row with top_k = 1, or
  with nothing left to draw from (every logit -inf or NaN), takes int_exact_argmax of its
  unscaled logits, so its token does not depend on the other rows of the batch.
- int_exact_argmax: the lowest index among the maxima (greedy).
"""

import torch

F64 = torch.float64
_LN2 = 0.6931471805599453


def _exp_portable(v):
    """2^(v log2 e) with a fixed polynomial; elementwise IEEE operations only (the reference's exp)."""
    t = v * 1.4426950408889634
    n = torch.round(t)
    f = t - n
    c = [
        1.0,
        0.6931471805599453,
        0.2402265069591007,
        0.05550410866482158,
        0.009618129107628477,
        0.0013333558146428443,
        0.00015403530393381606,
        1.525273380405984e-05,
    ]
    p = torch.full_like(f, c[7])
    for ci in reversed(c[:7]):
        p = p * f + ci
    return torch.ldexp(p, n.to(torch.int32))


def _log_portable(x):
    """Natural log of positive fp64 values: frexp, then 2 atanh(z) with z = (m - 1) / (m + 1), |z| <= 0.172."""
    m, e = torch.frexp(x)
    small = m < 0.7071067811865476
    m = torch.where(small, m * 2.0, m)
    e = torch.where(small, e - 1, e).to(F64)
    z = torch.div(m - 1.0, m + 1.0)
    z2 = z * z
    s = torch.full_like(z, 2.0 / 25.0)
    for k in range(23, 0, -2):
        s = s * z2 + 2.0 / k
    return e * _LN2 + z * s


def _tree_sum(x):
    """Sum over the last dim with a fixed pairwise tree of elementwise adds."""
    n = x.shape[-1]
    p = 1 << (n - 1).bit_length()
    if p != n:
        x = torch.cat([x, x.new_zeros(*x.shape[:-1], p - n)], dim=-1)
    while x.shape[-1] > 1:
        h = x.shape[-1] // 2
        x = x[..., :h] + x[..., h:]
    return x[..., 0]


def _scale(logits, temperatures):
    """logits / temperature by true IEEE division in fp32 (a python-scalar divide may be a reciprocal multiply)."""
    x = logits.to(torch.float32)
    if temperatures is None:
        return x
    t = temperatures.to(torch.float32).reshape(-1, 1).expand_as(x)
    return torch.div(x, t)


def int_exact_log_softmax(logits, temperatures=None):
    """[B, V] fp32 logits -> [B, V] fp32 log-probabilities of logits / temperature."""
    y = _scale(logits, temperatures).to(F64)
    m = y.amax(-1, keepdim=True)
    d = y - m
    e = _exp_portable(torch.clamp(d, min=-700.0))
    e = torch.where(d < -700.0, torch.zeros_like(e), e)  # also -inf (masked) logits
    return (d - _log_portable(_tree_sum(e)).unsqueeze(-1)).to(torch.float32)


def int_exact_argmax(logits):
    """[B, V] -> [B] int64: the lowest index among the maxima (NaN counts as the largest
    value, so a row with NaN still returns an in-vocabulary id)."""
    logits = torch.where(torch.isnan(logits), torch.inf, logits)
    m = logits.amax(-1, keepdim=True)
    idx = torch.arange(logits.shape[-1], device=logits.device).expand_as(logits)
    return torch.where(logits == m, idx, logits.shape[-1]).amin(-1)


def _i64(c):
    return c - (1 << 64) if c >= 1 << 63 else c


def _srl(x, n):
    return (x >> n) & ((1 << (64 - n)) - 1)


def _splitmix64(x):
    x = x + _i64(0x9E3779B97F4A7C15)
    x = (x ^ _srl(x, 30)) * _i64(0xBF58476D1CE4E5B9)
    x = (x ^ _srl(x, 27)) * _i64(0x94D049BB133111EB)
    return x ^ _srl(x, 31)


def _uniform24(seeds, positions):
    """24 random bits (int64 in [0, 2^24)) per (seed, position)."""
    k = _splitmix64(_splitmix64(seeds.to(torch.int64)) + positions.to(torch.int64))
    return _srl(k, 40)


def greedy_rows(top_ks):
    """[B] bool: the rows that int_exact_sample answers with int_exact_argmax."""
    return top_ks.to(torch.int64) == 1


def int_exact_sample(logits, temperatures, top_ks, top_ps, min_ps, seeds, positions):
    """[B, V] fp32 logits and per-row settings -> [B] int64 token ids."""
    B, V = logits.shape
    dev = logits.device
    y = _scale(logits, temperatures)
    v, idx = torch.sort(y, dim=-1, descending=True, stable=True)
    v = v.to(F64)
    d = v - v[:, :1]
    e = _exp_portable(torch.clamp(d, min=-700.0))
    w = torch.floor(e * 4294967296.0).to(
        torch.int64
    )  # e <= 1: weights <= 2^32, sums < 2^50
    w = torch.where(torch.isfinite(d), w, torch.zeros_like(w))
    j = torch.arange(V, device=dev).unsqueeze(0)
    # top-p against the whole distribution, as the default sampler: a token is kept while
    # the mass before it is at most top_p (top-k drops only the tail, so the prefix sums
    # of the kept tokens do not change).
    total = w.sum(-1, keepdim=True)
    keep = j < top_ks.to(torch.int64).reshape(-1, 1)
    w = torch.where(keep, w, torch.zeros_like(w))
    wprev = torch.cumsum(w, -1) - w
    thr = torch.floor(
        top_ps.to(torch.float32).to(F64).reshape(-1, 1) * total.to(F64)
    ).to(torch.int64)
    keep = (wprev <= thr) | (j == 0)
    mp = min_ps.to(torch.float32).to(F64).reshape(-1, 1)
    keep = keep & ((mp <= 0) | (w.to(F64) >= torch.ceil(mp * w[:, :1].to(F64))))
    w = torch.where(keep, w, torch.zeros_like(w))
    total = w.sum(-1, keepdim=True)
    u = _uniform24(seeds, positions).reshape(-1, 1)
    r = u * (total >> 24) + (
        (u * (total & 0xFFFFFF)) >> 24
    )  # floor(u * total / 2^24), exact in int64
    # A row without support would pick column V; it takes the greedy answer instead.
    pick = torch.clamp((torch.cumsum(w, -1) <= r).sum(-1, keepdim=True), max=V - 1)
    sampled = torch.gather(idx, -1, pick)[:, 0]
    argmax = greedy_rows(top_ks) | (total[:, 0] == 0)
    return torch.where(argmax, int_exact_argmax(logits), sampled)
