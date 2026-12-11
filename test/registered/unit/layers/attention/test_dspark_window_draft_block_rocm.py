"""The ROCm DSpark draft block on a sliding-window layer: the split-KV verify kernel
(rel_verify_attention with a window, up to 8 requests) and the grouped-head verify
kernel (verify_shared_kv_fwd with a causal window, from 9 requests) against the extend
kernel, at the Ergo draft's per-rank shape under TP 4 (16 query heads, 2 KV heads,
head_dim 128, BF16 cache), causal within the block: 8 block rows under window 32767,
and the served 6 rows under window 8191."""

import pytest
import torch

from sglang.srt.utils import is_hip

pytestmark = pytest.mark.skipif(not is_hip(), reason="ROCm draft-block kernel")

HEADS, KV_HEADS, D = 16, 2, 128
SHAPES = {"rows8_w32767": (8, 32767), "rows6_w8191": (6, 8191)}


def _case(prefixes, rows, seed=0):
    g = torch.Generator(device="cuda").manual_seed(seed)
    dev, dt = "cuda", torch.bfloat16
    bs = len(prefixes)
    pool = sum(prefixes) + 64
    kb = torch.randn((pool, KV_HEADS, D), generator=g, device=dev, dtype=dt)
    vb = torch.randn((pool, KV_HEADS, D), generator=g, device=dev, dtype=dt)
    q = torch.randn((bs * rows, HEADS, D), generator=g, device=dev, dtype=dt)
    ke = torch.randn((bs * rows, KV_HEADS, D), generator=g, device=dev, dtype=dt)
    ve = torch.randn((bs * rows, KV_HEADS, D), generator=g, device=dev, dtype=dt)
    kv_indptr = torch.zeros(bs + 1, dtype=torch.int32, device=dev)
    kv_indptr[1:] = torch.cumsum(torch.tensor(prefixes, device=dev), 0)
    kv_indices = torch.randperm(pool, generator=g, device=dev)[: sum(prefixes)].to(
        torch.int64
    )
    qo_indptr = torch.arange(0, (bs + 1) * rows, rows, dtype=torch.int32, device=dev)
    return q, ke, ve, kb, vb, qo_indptr, kv_indptr, kv_indices


def _extend(c, o, rows, window):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

    q, ke, ve, kb, vb, qo, kvp, kvi = c
    extend_attention_fwd(
        q, ke, ve, o, kb, vb, qo, kvp, kvi, None, True, None, rows, 1.0, 1.0,
        sm_scale=D**-0.5, sliding_window_size=window, bf16_dot=True,
    )  # fmt: skip


def _split(c, o, rows, window):
    from sglang.kernels.ops.attention.inkling2_attn_hip import rel_verify_attention

    q, ke, ve, kb, vb, qo, kvp, kvi = c
    lse = q.new_empty((q.shape[0], HEADS), dtype=torch.float32)
    rel_verify_attention(
        q, ke, ve, kb, vb, q.new_zeros((1, 1, 1))[:, :, :0], o, lse, qo, kvp, kvi,
        rows, D**-0.5, window=window, causal=True,
    )  # fmt: skip


def _grouped(c, o, rows, window):
    from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd

    q, ke, ve, kb, vb, qo, kvp, kvi = c
    ran = verify_shared_kv_fwd(
        q, ke, ve, o, kb, vb, qo, kvp, kvi, None, True, None, rows, None, None,
        D**-0.5, sliding_window_size=window, max_bs=qo.shape[0] - 1,
        allow_causal_window=True,
    )  # fmt: skip
    assert ran


@pytest.mark.parametrize("kernel", [_grouped, _split])
@pytest.mark.parametrize("shape", list(SHAPES))
@pytest.mark.parametrize(
    "prefixes",
    [
        [100], [30000], [32760], [86000], [86000] * 8,
        [100, 5000, 32767, 40000, 86000, 135000, 7, 1],
        [20000] * 16, [100, 8191, 8197, 9000, 20000, 3, 50000, 8000, 1, 40000],
    ],
)  # fmt: skip
def test_window_draft_block_matches_extend(prefixes, shape, kernel):
    rows, window = SHAPES[shape]
    c = _case(prefixes, rows)
    ref, out = torch.empty_like(c[0]), torch.empty_like(c[0])
    _extend(c, ref, rows, window)
    kernel(c, out, rows, window)
    err = (out.float() - ref.float()).abs().max().item()
    assert err < 2e-2, f"max abs err {err} at prefixes {prefixes}"


if __name__ == "__main__":
    import triton

    rows, window = SHAPES["rows6_w8191"]
    for prefixes in ([86000], [86000] * 8, [86000] * 16, [86000] * 32, [86000] * 64):
        c = _case(prefixes, rows)
        o = torch.empty_like(c[0])
        times = {
            f.__name__: triton.testing.do_bench(
                lambda: f(c, o, rows, window), warmup=5, rep=50
            )
            for f in (_extend, _split, _grouped)
        }
        print(
            f"B={len(prefixes)} prefix={prefixes[0]}: "
            + ", ".join(f"{k} {t * 1e3:.1f} us" for k, t in times.items())
        )
