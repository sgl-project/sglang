"""aiter flash-attention extend over a gathered prefix vs the Triton extend kernel (ROCm GPU)."""

import pytest
import torch

from sglang.srt.utils import is_hip

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip()), reason="ROCm GPU only"
)

HQ, HKV, D = 16, 2, 128


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens",
    [
        ([0, 300, 20000], [5, 2048, 17]),  # split prefixes (< 4096 new tokens)
        ([40000, 0], [4096, 600]),  # whole prefixes
        ([0], [1000]),  # no prefix
    ],
)
def test_matches_triton_extend(kv_dtype, prefix_lens, extend_lens):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd
    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _Plan,
        extend_attention_prefix_split,
    )

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    T, P = sum(extend_lens), sum(prefix_lens)
    pool = P + 64
    k_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    v_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    kv_indices = (torch.randperm(pool - 1, generator=g, device=dev)[:P] + 1).to(
        torch.int64
    )
    q = torch.randn(T, HQ, D, generator=g, device=dev).to(torch.bfloat16)
    k = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    v = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    qo_indptr = torch.tensor(
        [0] + list(torch.tensor(extend_lens).cumsum(0)), dtype=torch.int32, device=dev
    )
    kv_indptr = torch.tensor(
        [0] + list(torch.tensor(prefix_lens).cumsum(0)), dtype=torch.int32, device=dev
    )
    scale = D**-0.5

    ref = torch.empty_like(q)
    # The Triton kernel in BF16 dots (an FP8 cache upcast), the same products as aiter's.
    extend_attention_fwd(
        q,
        k,
        v,
        ref,
        k_buf,
        v_buf,
        qo_indptr,
        kv_indptr,
        kv_indices,
        None,
        True,
        None,
        max(extend_lens),
        1.0,
        1.0,
        sm_scale=scale,
        bf16_dot=True,
    )
    out = torch.empty_like(q)
    extend_attention_prefix_split(
        q,
        k,
        v,
        out,
        k_buf,
        v_buf,
        kv_indices,
        _Plan(prefix_lens, extend_lens, dev),
        1.0,
        1.0,
        scale,
    )
    rel = (out.float() - ref.float()).norm() / ref.float().norm()
    assert rel < 5e-3, rel


def _inputs(prefix_lens, extend_lens, kv_dtype, seed=0):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(seed)
    T, P = sum(extend_lens), sum(prefix_lens)
    pool = P + 64
    k_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    v_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    kv_indices = (torch.randperm(pool - 1, generator=g, device=dev)[:P] + 1).to(
        torch.int64
    )
    q = torch.randn(T, HQ, D, generator=g, device=dev).to(torch.bfloat16)
    k = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    v = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    return q, k, v, k_buf, v_buf, kv_indices


@pytest.mark.parametrize(
    "prefix_lens,extend_lens",
    [
        ([0, 300, 70000], [5, 2048, 17]),  # split prefixes: query rows repeat per chunk
        ([40000, 0], [4096, 600]),  # whole prefixes
    ],
)
def test_same_bits_every_run(prefix_lens, extend_lens):
    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _Plan,
        extend_attention_prefix_split,
    )

    q, k, v, k_buf, v_buf, kv_indices = _inputs(
        prefix_lens, extend_lens, torch.float8_e4m3fn
    )
    outs = []
    for _ in range(5):
        out = torch.empty_like(q)
        extend_attention_prefix_split(
            q,
            k,
            v,
            out,
            k_buf,
            v_buf,
            kv_indices,
            _Plan(prefix_lens, extend_lens, "cuda"),
            1.0,
            1.0,
            D**-0.5,
        )
        outs.append(out)
    for out in outs[1:]:
        assert torch.equal(out, outs[0])


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_build_compiles_every_kernel(kv_dtype):
    """Built on a server-sized cache (2 GiB or more, so its pointers take no 32-bit
    offset range), extends of 777, 3001 and 5003 new tokens over a 1024-token cached
    prefix and the other plan shapes compile no merge or gather variant."""
    from sglang.kernels.ops.attention import prefix_split_flash_attention as ps

    def num_compiled():
        kernels = (ps._merge_kernel, ps._gather_prefix_kernel)
        return sum(len(c[0]) for k in kernels for c in k.device_caches.values())

    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(3)
    slots = (1 << 31) // (HKV * D * kv_dtype.itemsize) + 64
    k_buf = torch.empty(slots, HKV, D, dtype=kv_dtype, device=dev)
    v_buf = torch.empty_like(k_buf)
    used = 70000
    k_buf[:used] = (torch.randn(used, HKV, D, generator=g, device=dev) * 0.5).to(
        kv_dtype
    )
    v_buf[:used] = (torch.randn(used, HKV, D, generator=g, device=dev) * 0.5).to(
        kv_dtype
    )
    ps.build(HQ, D, [(k_buf, v_buf)])
    built = num_compiled()
    cases = [([1024], [n]) for n in (777, 3001, 5003)]
    cases += [([0, 300, 20000], [5, 2048, 17]), ([40000], [4096]), ([16384], [1])]
    for prefix_lens, extend_lens in cases:
        T, P = sum(extend_lens), sum(prefix_lens)
        kv_indices = (torch.randperm(used - 1, generator=g, device=dev)[:P] + 1).to(
            torch.int64
        )
        q = torch.randn(T, HQ, D, generator=g, device=dev).to(torch.bfloat16)
        k = torch.randn(T, HKV, D, generator=g, device=dev).to(torch.bfloat16)
        v = torch.randn(T, HKV, D, generator=g, device=dev).to(torch.bfloat16)
        ps.extend_attention_prefix_split(
            q,
            k,
            v,
            torch.empty_like(q),
            k_buf,
            v_buf,
            kv_indices,
            ps._Plan(prefix_lens, extend_lens, dev),
            1.0,
            1.0,
            D**-0.5,
        )
        assert num_compiled() == built, (prefix_lens, extend_lens)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("scale", [1.0, 0.37])
@pytest.mark.parametrize("head", [0, 300])
def test_gather_prefix_bits(kv_dtype, scale, head):
    """The one-launch gather equals indexing, the BF16 upcast and the in-place
    scale multiply, over every FP8 bit pattern but NaN."""
    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _gather_prefix,
        _Plan,
    )

    dev = "cuda"
    prefix_lens, extend_lens = [1000 + head, 700], [64, 32]
    P = sum(prefix_lens)
    g = torch.Generator(device=dev).manual_seed(1)
    if kv_dtype == torch.float8_e4m3fn:
        codes = torch.arange(256, dtype=torch.uint8, device=dev)
        codes = codes[(codes & 0x7F) != 0x7F]
        pick = torch.randint(
            0, codes.numel(), (P + 64, HKV, D), generator=g, device=dev
        )
        k_buf = codes[pick].view(kv_dtype)
        v_buf = codes[pick.flip(0)].view(kv_dtype)
    else:
        k_buf = torch.randn(P + 64, HKV, D, generator=g, device=dev).to(kv_dtype)
        v_buf = torch.randn(P + 64, HKV, D, generator=g, device=dev).to(kv_dtype)
    kv_indices = (torch.randperm(P + 63, generator=g, device=dev)[:P] + 1).to(
        torch.int64
    )
    plan = _Plan(prefix_lens, extend_lens, dev, head)
    rows = torch.cat(
        [torch.arange(prefix_lens[0] - head), torch.arange(prefix_lens[0], P)]
    ).to(dev)
    k, v = _gather_prefix(k_buf, v_buf, kv_indices, plan, scale, scale)
    for got, buf in ((k, k_buf), (v, v_buf)):
        want = buf[kv_indices[rows]].to(torch.bfloat16)
        if scale != 1.0:
            want.mul_(scale)
        assert torch.equal(got.view(torch.int16), want.view(torch.int16))
