"""Hopper expert GEMMs and decode attention, and the MTP verify commit."""

import functools
import sys
import types

import pytest
import torch

from sglang.kernels.ops.attention import inkling2_decode_attention_sm90 as sm90_attn
from sglang.kernels.ops.kvcache.mxfp8_quant_store_kv import quant_store_kv_mxfp8
from sglang.srt.models.inkling2_mtp import Inkling2ForConditionalGenerationMTP
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=180, stage="base-b-kernel-unit", runner_config="1-gpu-large")


EXPERTS, LOCAL, TOP_K = 64, 8, 8


def _fake_model(req_pool_size, hidden):
    model = types.SimpleNamespace(
        _f_rnn_buf=torch.full((req_pool_size + 1, hidden), -1.0, device="cuda")
    )

    def store_f_rnn(req_pool_indices, rows):
        model._f_rnn_buf.index_copy_(0, req_pool_indices.view(-1).long(), rows)

    model.store_f_rnn = store_f_rnn
    return model


@pytest.mark.parametrize("valid_mask", [None, "gated"])
def test_store_verify_commit_routes_invalid_rows_to_sink(valid_mask):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    req_pool_size, hidden, stride, bs, real_bs = 16, 8, 4, 6, 3
    model = _fake_model(req_pool_size, hidden)
    verify_hidden = torch.arange(
        bs * stride * hidden, dtype=torch.float32, device="cuda"
    ).view(bs * stride, hidden)
    req_pool_indices = torch.tensor([5, 2, 9, 0, 0, 0], device="cuda")
    commit_lens = torch.tensor([1, 4, 2, 0, 1, 3], dtype=torch.int32, device="cuda")
    valid = torch.arange(bs, device="cuda") < real_bs if valid_mask == "gated" else None
    num_rows = bs if valid is not None else real_bs

    Inkling2ForConditionalGenerationMTP.store_verify_commit(
        model,
        req_pool_indices=req_pool_indices[:num_rows],
        verify_hidden=verify_hidden[: num_rows * stride],
        commit_lens=commit_lens[:num_rows],
        stride=stride,
        valid=valid,
    )

    expected = torch.full((req_pool_size + 1, hidden), -1.0, device="cuda")
    rows = verify_hidden.view(bs, stride, hidden)
    for i in range(real_bs):
        expected[req_pool_indices[i]] = rows[i, commit_lens[i] - 1]
    buf = model._f_rnn_buf
    assert torch.equal(buf[:req_pool_size], expected[:req_pool_size])
    if valid is None:
        assert torch.equal(buf[req_pool_size], expected[req_pool_size])


# A global layer at a TP4 rank of Inkling 2 Small: 2 KV heads, 6 query heads each.
HEADS_K, GROUP, HEAD_DIM, REL_EXTENT, PAGE = 2, 6, 128, 1024, 128


def _random_kv(slots):
    # A random power-of-two magnitude per 32-element block varies every scale byte.
    x = torch.randn(slots, HEADS_K, HEAD_DIM // 32, 32, device="cuda")
    x *= 2.0 ** torch.randint(-2, 3, (*x.shape[:3], 1), device="cuda")
    return x.view(slots, HEADS_K, HEAD_DIM).bfloat16()


def _dequant_mxfp8(data, scale):
    # The pool stores the UE8M0 byte of slot t, elements 32j..32j+31,
    # at scale[page, head, t % 32, t // 32, j].
    pages, page, heads, dim = data.shape
    exp = scale.view(torch.uint8).permute(0, 3, 2, 1, 4)
    exp = exp.reshape(pages, page, heads, dim // 32, 1).float()
    out = data.float().view(pages, page, heads, dim // 32, 32) * torch.exp2(exp - 127)
    return out.view(data.shape).bfloat16()


@pytest.mark.parametrize("qlen", [1, 8])
def test_decode_partials_reads_mxfp8_cache_as_its_bf16_dequant(qlen, monkeypatch):
    """The MXFP8 cache reads the same values as the BF16 cache it dequantizes to."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    # A BF16 verify of 16 to 64 rows splits its keys into unmasked interior tiles,
    # so its partials differ from the MXFP8 cache's; keep both on the masked tiles.
    monkeypatch.setattr(sm90_attn, "_verify_path", lambda *_: (0, False))
    torch.manual_seed(0)
    seq_lens = torch.tensor([2900, 1537, 130], dtype=torch.int32, device="cuda")
    seq_pages = [-(-n // PAGE) for n in seq_lens.tolist()]
    num_pages = 1 + sum(seq_pages)
    # Page 0 is the pool's reserved padding page. 64 columns (8192 keys) put
    # decode on 128-key tiles and verify on 32-key tiles.
    page_table = torch.zeros((len(seq_pages), 64), dtype=torch.int32, device="cuda")
    shuffled = (torch.randperm(num_pages - 1, device="cuda") + 1).int()
    for row, ids in zip(page_table, shuffled.split(seq_pages)):
        row[: len(ids)] = ids
    k8 = torch.zeros(
        (num_pages, PAGE, HEADS_K, HEAD_DIM), dtype=torch.float8_e4m3fn, device="cuda"
    )
    v8 = torch.zeros_like(k8)
    k_scale = torch.zeros(
        (num_pages, HEADS_K, 32, PAGE // 32, HEAD_DIM // 32),
        dtype=torch.float8_e8m0fnu,
        device="cuda",
    )
    v_scale = torch.zeros_like(k_scale)
    quant_store_kv_mxfp8(
        k=_random_kv(num_pages * PAGE),
        v=_random_kv(num_pages * PAGE),
        loc=torch.arange(num_pages * PAGE, device="cuda"),
        k_cache=k8.flatten(0, 1),
        v_cache=v8.flatten(0, 1),
        sfk=k_scale,
        sfv=v_scale,
        page_size=PAGE,
    )
    q = torch.randn(len(seq_pages) * qlen, HEADS_K * GROUP, HEAD_DIM, device="cuda")
    attend = functools.partial(
        sm90_attn.decode_partials,
        q=q.bfloat16(),
        page_table=page_table,
        seqused_k=seq_lens,
        rel_bias=torch.randn(*q.shape[:2], REL_EXTENT, device="cuda").bfloat16(),
        softmax_scale=HEAD_DIM**-0.5,
    )
    mxfp8 = attend(k_cache=k8, v_cache=v8, k_scale=k_scale, v_scale=v_scale)
    bf16 = attend(
        k_cache=_dequant_mxfp8(k8, k_scale), v_cache=_dequant_mxfp8(v8, v_scale)
    )
    torch.testing.assert_close(mxfp8, bf16, rtol=0, atol=0)


_E2M1_TABLE = [
    0.0,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    4.0,
    6.0,
    -0.0,
    -0.5,
    -1.0,
    -1.5,
    -2.0,
    -3.0,
    -4.0,
    -6.0,
]


def _make_nvfp4_weights(num_experts, n, k, device):
    nibbles = torch.randint(
        0, 16, (num_experts, n, k), dtype=torch.uint8, device=device
    )
    packed = nibbles[..., 0::2] | (nibbles[..., 1::2] << 4)
    scale_raw = torch.randint(
        0, 127, (num_experts, n, k // 16), dtype=torch.uint8, device=device
    )
    # Force explicit zero scales to verify zero-guarding in nvfp4_scale.
    scale_raw[:, 0, 0] = 0
    scales = scale_raw.view(torch.float8_e4m3fn)
    lut = torch.tensor(_E2M1_TABLE, dtype=torch.float32, device=device)
    vals = lut[nibbles.long()].view(num_experts, n, k // 16, 16)
    ref = (vals * scales.float().unsqueeze(-1)).view(num_experts, n, k).bfloat16()
    return packed, scales, ref


def _make_mxfp8_weights(num_experts, n, k, device):
    w = (torch.randn((num_experts, n, k), device=device) * 1.5).to(torch.float8_e4m3fn)
    exp = torch.randint(
        120, 134, (num_experts, n, k // 32), dtype=torch.uint8, device=device
    )
    ref = (
        (
            w.float().view(num_experts, n, k // 32, 32)
            * torch.exp2(exp.float() - 127.0)[..., None]
        )
        .view(num_experts, n, k)
        .bfloat16()
    )
    return w, exp, ref


def _ordered_bf16_bits(x):
    """BF16 bit patterns mapped monotonically to signed integers so 1 ULP == diff of 1."""
    bits = x.contiguous().view(torch.int16).int()
    return torch.where(bits < 0, -(bits & 0x7FFF), bits)


def _assert_quantized_moe_close(got, ref, nvfp4: bool):
    """Check 2-stage MoE parity allowing rare (<1.5% NVFP4, <0.1% MXFP8) quantization-boundary
    bin flips caused by 1-ULP accumulator differences between Marlin and WGMMA/MMA kernels."""
    assert torch.isfinite(got).all() and torch.isfinite(ref).all()
    got_f, ref_f = got.float(), ref.float()
    cos = torch.nn.functional.cosine_similarity(
        got_f.flatten(), ref_f.flatten(), dim=0
    ).item()
    rel_l2 = torch.linalg.vector_norm(got_f - ref_f).item() / max(
        float(torch.linalg.vector_norm(ref_f).item()), 1e-12
    )
    within = (got_f - ref_f).abs() <= (0.02 + 0.02 * ref_f.abs())
    within_frac = float(within.sum().item()) / within.numel()
    assert cos >= (0.9995 if nvfp4 else 0.9999), cos
    assert rel_l2 <= (2e-2 if nvfp4 else 2e-3), rel_l2
    assert within_frac >= (0.985 if nvfp4 else 0.999), within_frac


@pytest.mark.parametrize("shape", [(4, 128, 80), (4, 256, 128)])
def test_marlin_dequant_nvfp4_exact(shape):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(0)
    packed, scales, ref = _make_nvfp4_weights(*shape, device="cuda")
    marlin = marlin_sm90.repack(packed, scales)
    out = marlin_sm90.dequant(marlin, shape[1], shape[2])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("shape", [(4, 128, 96), (4, 256, 128)])
def test_marlin_dequant_mxfp8_exact(shape):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(1)
    w, exp, ref = _make_mxfp8_weights(*shape, device="cuda")
    marlin = marlin_sm90.repack_mxfp8(w, exp)
    out = marlin_sm90.dequant(marlin, shape[1], shape[2])
    torch.testing.assert_close(out, ref, rtol=0, atol=0)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("inter", [1152, 2304])
def test_swiglu_fake_quantize_sorted_parity(nvfp4, inter):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("needs SM80+")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    torch.manual_seed(2)
    tokens, top_k, num_global, num_local, start = 64, 8, 32, 8, 8
    n = tokens * top_k
    ids = torch.randint(
        0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
    )
    weights = torch.rand((tokens, top_k), dtype=torch.float32, device="cuda")
    flat = ids.flatten()
    gammas = weights.flatten()
    sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
    _, offsets_all, _, _ = compute_grouped_gemm_metadata(
        sorted_ids, num_global, block_size_m=128
    )
    offsets = offsets_all[start : start + num_local + 1]
    dst2src = perm.to(torch.int32)
    base = int(offsets[0].item())
    local_rows = int((offsets[-1] - offsets[0]).item())

    acc_src = torch.randn((n, 2 * inter), dtype=torch.bfloat16, device="cuda")
    acc_sorted = torch.empty_like(acc_src)
    acc_sorted[:local_rows] = acc_src[dst2src[base : base + local_rows].long()]
    caps = (4.0, 25.0)
    if nvfp4:
        x_amax = torch.rand(tokens, dtype=torch.float32, device="cuda") + 0.5
        w_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        ref_y, ref_amax = marlin_sm90.swiglu_fake_quantize(
            acc_src,
            flat,
            gammas,
            (x_amax, w_amax, w_denom),
            start,
            num_local,
            top_k,
            caps,
        )
        got_y, got_amax = marlin_sm90.swiglu_fake_quantize_sorted(
            acc_sorted,
            flat,
            dst2src,
            gammas,
            offsets,
            (x_amax, w_amax, w_denom),
            start,
            num_local,
            top_k,
            caps,
        )
        idx = dst2src[base : base + local_rows].long()
        torch.testing.assert_close(got_y[:local_rows], ref_y[idx], rtol=0, atol=0)
        torch.testing.assert_close(got_amax[:local_rows], ref_amax[idx], rtol=0, atol=0)
    else:
        ref_y = marlin_sm90.swiglu_fake_quantize_mxfp8(
            acc_src, flat, gammas, start, num_local, caps
        )
        got_y = marlin_sm90.swiglu_fake_quantize_sorted_mxfp8(
            acc_sorted, dst2src, gammas, offsets, num_local, caps
        )
        idx = dst2src[base : base + local_rows].long()
        torch.testing.assert_close(got_y[:local_rows], ref_y[idx], rtol=0, atol=0)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("routing_mode", ["balanced", "skewed", "empty_rank"])
def test_grouped_source_parity_and_cuda_graph(nvfp4, routing_mode):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("needs SM90 with torch._grouped_mm")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    torch.manual_seed(3)
    tokens, top_k, num_global, num_local, start = 128, 8, 32, 8, 8
    hidden, inter = 256, 128
    caps = (4.0, 25.0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    )

    if nvfp4:
        w13_p, w13_s, _ = _make_nvfp4_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_nvfp4_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack(w2_p, w2_s)
        w13_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w2_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w13_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
    else:
        w13_p, w13_s, _ = _make_mxfp8_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_mxfp8_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack_mxfp8(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack_mxfp8(w2_p, w2_s)
        w13_amax = w2_amax = w13_denom = w2_denom = None

    def make_ids(mode):
        if mode == "balanced":
            return torch.randint(
                0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
            )
        if mode == "skewed":
            # Only 2 local experts receive tokens; mimics single-token dummy capture.
            ids = torch.full((tokens, top_k), start, dtype=torch.int32, device="cuda")
            ids[:, 1] = start + 3
            ids[:, 2:] = 0
            return ids
        return torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

    def run_baseline(x_in, ids_in, w_in):
        flat = ids_in.flatten()
        sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
        counts_all, offsets_all, _, _ = compute_grouped_gemm_metadata(
            sorted_ids, num_global, block_size_m=128
        )
        counts = counts_all[start : start + num_local]
        offsets = offsets_all[start : start + num_local + 1]
        dst2src = perm.to(torch.int32)
        routing = marlin_sm90.route(counts, offsets, flat.numel(), tokens, dst2src)
        if nvfp4:
            xq, x_amax = experts_sm90.fake_quantize(x_in.contiguous())
        else:
            xq = experts_sm90.fake_quantize_mxfp8(x_in.contiguous())
        acc = marlin_sm90.gemm(xq, marlin_w13, 2 * inter, routing, top_k)
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize(
                acc,
                flat,
                w_in.flatten(),
                (x_amax, w13_amax, w13_denom),
                start,
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_mxfp8(
                acc, flat, w_in.flatten(), start, num_local, caps
            )
            scales = (None, None, None)
        down = marlin_sm90.gemm(h, marlin_w2, hidden, routing, 1)
        return marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)

    def run_grouped(x_in, ids_in, w_in):
        flat = ids_in.flatten()
        sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
        _, offsets_all, _, _ = compute_grouped_gemm_metadata(
            sorted_ids, num_global, block_size_m=128
        )
        offsets = offsets_all[start : start + num_local + 1]
        dst2src = perm.to(torch.int32)
        local_offs = (offsets[1:] - offsets[0]).to(torch.int32)
        if nvfp4:
            xq, x_amax = experts_sm90.fake_quantize(x_in.contiguous())
        else:
            xq = experts_sm90.fake_quantize_mxfp8(x_in.contiguous())
        x_sorted, local_src2dst = marlin_sm90.gather_local_rows(
            xq, dst2src, offsets, top_k
        )
        w13_bf16 = marlin_sm90.dequant(marlin_w13, 2 * inter, hidden)
        acc = torch._grouped_mm(
            x_sorted,
            w13_bf16.transpose(1, 2),
            offs=local_offs,
            out_dtype=torch.bfloat16,
        )
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize_sorted(
                acc,
                flat,
                dst2src,
                w_in.flatten(),
                offsets,
                (x_amax, w13_amax, w13_denom),
                start,
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_sorted_mxfp8(
                acc, dst2src, w_in.flatten(), offsets, num_local, caps
            )
            scales = (None, None, None)
        w2_bf16 = marlin_sm90.dequant(marlin_w2, hidden, inter)
        down = torch._grouped_mm(
            h, w2_bf16.transpose(1, 2), offs=local_offs, out_dtype=torch.bfloat16
        )
        return marlin_sm90.sorted_partial(
            down, flat, local_src2dst, scales, start, num_local, top_k
        )

    # Capture with skewed dummy routing, replay with target routing_mode.
    static_x = x.clone()
    static_ids = make_ids("skewed")
    static_w = weights.clone()
    # Warmup outside capture so JIT kernels compile cleanly.
    _ = run_grouped(static_x, static_ids, static_w)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run_grouped(static_x, static_ids, static_w)

    live_ids = make_ids(routing_mode)
    static_ids.copy_(live_ids)
    graph.replay()
    torch.cuda.synchronize()

    ref = run_baseline(x, live_ids, weights)
    if routing_mode == "empty_rank":
        torch.testing.assert_close(static_out, ref, rtol=0, atol=0)
    else:
        _assert_quantized_moe_close(static_out, ref, nvfp4)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("width", [256, 2304])
def test_fake_quantize_sm90_bit_exact(nvfp4, width):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90

    torch.manual_seed(4)
    x = torch.randn((65, width), dtype=torch.bfloat16, device="cuda") * 2.0
    # Include an explicit all-zero row to test zero-amax handling.
    x[0].zero_()
    if nvfp4:
        ref_y, ref_amax = experts_sm90.fake_quantize(x)
        got_y, got_amax = marlin_sm90.fake_quantize_sm90(x, nvfp4=True)
        torch.testing.assert_close(got_y, ref_y, rtol=0, atol=0)
        torch.testing.assert_close(got_amax, ref_amax, rtol=0, atol=0)
    else:
        ref_y = experts_sm90.fake_quantize_mxfp8(x)
        got_y = marlin_sm90.fake_quantize_sm90(x, nvfp4=False)
        torch.testing.assert_close(got_y, ref_y, rtol=0, atol=0)


@pytest.mark.parametrize("n", [72, 512, 2048, 4096])
@pytest.mark.parametrize("mode", ["balanced", "single_expert", "empty_rank"])
def test_decode_route_sm90_exact(n, mode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(5)
    num_global, num_local, start = 128, 32, 32
    weights = torch.rand(n, dtype=torch.float32, device="cuda")
    if mode == "balanced":
        ids = torch.randint(0, num_global, (n,), dtype=torch.int32, device="cuda")
    elif mode == "single_expert":
        ids = torch.full((n,), start + 5, dtype=torch.int32, device="cuda")
    else:
        ids = torch.zeros((n,), dtype=torch.int32, device="cuda")

    (
        local_offsets,
        local_dst2src,
        local_src2dst,
        local_expert,
        local_gamma,
        m_block_expert,
        m_block_row0,
        m_block_rows,
        num_m_blocks,
        max_m_blocks,
    ) = marlin_sm90.decode_route(ids, weights, start, num_local)

    ids_cpu = ids.cpu().tolist()
    w_cpu = weights.cpu().tolist()
    ref = sorted(
        [
            (e - start, p, w)
            for p, (e, w) in enumerate(zip(ids_cpu, w_cpu))
            if start <= e < start + num_local
        ],
        key=lambda t: t[0],
    )
    local_rows = len(ref)
    assert int(local_offsets[-1].item()) == local_rows
    if local_rows:
        ref_dst2src = torch.tensor([t[1] for t in ref], dtype=torch.int32)
        ref_exp = torch.tensor([t[0] for t in ref], dtype=torch.int32)
        ref_gam = torch.tensor([t[2] for t in ref], dtype=torch.float32)
        assert torch.equal(local_dst2src[:local_rows].cpu(), ref_dst2src)
        assert torch.equal(local_expert[:local_rows].cpu(), ref_exp)
        torch.testing.assert_close(
            local_gamma[:local_rows].cpu(), ref_gam, rtol=0, atol=0
        )
        assert torch.equal(
            local_src2dst[ref_dst2src.long().cuda()].cpu(),
            torch.arange(local_rows, dtype=torch.int32),
        )
    total_blocks = int(num_m_blocks.item())
    assert 0 <= total_blocks <= max_m_blocks
    covered = 0
    for b in range(total_blocks):
        mr = int(m_block_rows[b].item())
        assert 1 <= mr <= 16
        covered += mr
    assert covered == local_rows


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize(
    "routing_mode", ["balanced", "skewed", "single_expert", "empty_rank"]
)
def test_decode_compact_parity_and_cuda_graph(nvfp4, routing_mode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe import inkling2_experts_sm90 as experts_sm90
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    torch.manual_seed(6)
    tokens, top_k, num_global, num_local, start = 64, 8, 32, 8, 8
    hidden, inter = 256, 128
    caps = (4.0, 25.0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    )

    if nvfp4:
        w13_p, w13_s, _ = _make_nvfp4_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_nvfp4_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack(w2_p, w2_s)
        w13_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w2_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w13_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
    else:
        w13_p, w13_s, _ = _make_mxfp8_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_mxfp8_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack_mxfp8(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack_mxfp8(w2_p, w2_s)
        w13_amax = w2_amax = w13_denom = w2_denom = None

    assert marlin_sm90.uses_decode_compact(
        marlin_w13, marlin_w2, tokens, num_local, top_k, hidden, 2 * inter, hidden
    )

    def make_ids(mode):
        if mode == "balanced":
            return torch.randint(
                0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
            )
        if mode == "skewed":
            ids = torch.full((tokens, top_k), start, dtype=torch.int32, device="cuda")
            ids[:, 1] = start + 3
            ids[:, 2:] = 0
            return ids
        if mode == "single_expert":
            return torch.full(
                (tokens, top_k), start + 2, dtype=torch.int32, device="cuda"
            )
        return torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

    def run_baseline(x_in, ids_in, w_in):
        flat = ids_in.flatten()
        sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
        counts_all, offsets_all, _, _ = compute_grouped_gemm_metadata(
            sorted_ids, num_global, block_size_m=128
        )
        counts = counts_all[start : start + num_local]
        offsets = offsets_all[start : start + num_local + 1]
        dst2src = perm.to(torch.int32)
        routing = marlin_sm90.route(counts, offsets, flat.numel(), tokens, dst2src)
        if nvfp4:
            xq, x_amax = experts_sm90.fake_quantize(x_in.contiguous())
        else:
            xq = experts_sm90.fake_quantize_mxfp8(x_in.contiguous())
        acc = marlin_sm90.gemm(xq, marlin_w13, 2 * inter, routing, top_k)
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize(
                acc,
                flat,
                w_in.flatten(),
                (x_amax, w13_amax, w13_denom),
                start,
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_mxfp8(
                acc, flat, w_in.flatten(), start, num_local, caps
            )
            scales = (None, None, None)
        down = marlin_sm90.gemm(h, marlin_w2, hidden, routing, 1)
        return marlin_sm90.source_partial(down, flat, scales, start, num_local, top_k)

    def run_decode_compact(x_in, ids_in, w_in):
        flat = ids_in.contiguous().flatten()
        gammas = w_in.contiguous().flatten()
        n = flat.numel()
        if nvfp4:
            xq, x_amax = marlin_sm90.fake_quantize_sm90(x_in.contiguous(), nvfp4=True)
        else:
            xq = marlin_sm90.fake_quantize_sm90(x_in.contiguous(), nvfp4=False)
        meta = marlin_sm90.decode_route(flat, gammas, start, num_local)
        local_offsets, local_dst2src, local_src2dst, local_expert, local_gamma, *_ = (
            meta
        )
        acc = marlin_sm90.decode_gemm(
            xq, marlin_w13, 2 * inter, meta, input_sorted=False, top_k=top_k, n_rows=n
        )
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize_compact(
                acc,
                local_dst2src,
                local_expert,
                local_gamma,
                local_offsets,
                (x_amax, w13_amax, w13_denom),
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_compact_mxfp8(
                acc, local_gamma, local_offsets, num_local, caps
            )
            scales = (None, None, None)
        down = marlin_sm90.decode_gemm(
            h, marlin_w2, hidden, meta, input_sorted=True, top_k=1, n_rows=n
        )
        return marlin_sm90.sorted_partial(
            down, flat, local_src2dst, scales, start, num_local, top_k
        )

    static_x = x.clone()
    static_ids = make_ids("skewed")
    static_w = weights.clone()
    _ = run_decode_compact(static_x, static_ids, static_w)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run_decode_compact(static_x, static_ids, static_w)

    live_ids = make_ids(routing_mode)
    static_ids.copy_(live_ids)
    graph.replay()
    torch.cuda.synchronize()

    ref = run_baseline(x, live_ids, weights)
    if routing_mode == "empty_rank":
        torch.testing.assert_close(static_out, ref, rtol=0, atol=0)
    else:
        _assert_quantized_moe_close(static_out, ref, nvfp4)


@pytest.mark.parametrize("nvfp4", [True, False])
@pytest.mark.parametrize("routing_mode", ["balanced", "empty_rank"])
def test_prefill_route_gather_compact_cuda_graph(nvfp4, routing_mode):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("needs SM90 with torch._grouped_mm")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(7)
    tokens, top_k, num_global, num_local, start = 128, 8, 32, 8, 8
    hidden, inter = 256, 128
    caps = (4.0, 25.0)
    x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    )
    if nvfp4:
        w13_p, w13_s, _ = _make_nvfp4_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_nvfp4_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack(w2_p, w2_s)
        w13_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w2_amax = torch.rand(num_local, dtype=torch.float32, device="cuda") + 0.5
        w13_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([2688.0], dtype=torch.float32, device="cuda")
    else:
        w13_p, w13_s, _ = _make_mxfp8_weights(num_local, 2 * inter, hidden, "cuda")
        w2_p, w2_s, _ = _make_mxfp8_weights(num_local, hidden, inter, "cuda")
        marlin_w13 = marlin_sm90.repack_mxfp8(w13_p, w13_s)
        marlin_w2 = marlin_sm90.repack_mxfp8(w2_p, w2_s)
        w13_amax = w2_amax = w13_denom = w2_denom = None

    def run_prefill_sm90(x_in, ids_in, w_in):
        flat = ids_in.contiguous().flatten()
        gammas = w_in.contiguous().flatten()
        if nvfp4:
            xq, x_amax = marlin_sm90.fake_quantize_sm90(x_in.contiguous(), nvfp4=True)
        else:
            xq = marlin_sm90.fake_quantize_sm90(x_in.contiguous(), nvfp4=False)
        (
            local_offs,
            local_offsets,
            local_dst2src,
            local_src2dst,
            local_expert,
            local_gamma,
            x_sorted,
        ) = marlin_sm90.prefill_route_gather(flat, gammas, xq, start, num_local, top_k)
        w13_bf16 = marlin_sm90.dequant(marlin_w13, 2 * inter, hidden)
        acc = torch._grouped_mm(
            x_sorted,
            w13_bf16.transpose(1, 2),
            offs=local_offs,
            out_dtype=torch.bfloat16,
        )
        if nvfp4:
            h, h_amax = marlin_sm90.swiglu_fake_quantize_compact(
                acc,
                local_dst2src,
                local_expert,
                local_gamma,
                local_offsets,
                (x_amax, w13_amax, w13_denom),
                num_local,
                top_k,
                caps,
            )
            scales = (h_amax, w2_amax, w2_denom)
        else:
            h = marlin_sm90.swiglu_fake_quantize_compact_mxfp8(
                acc, local_gamma, local_offsets, num_local, caps
            )
            scales = (None, None, None)
        w2_bf16 = marlin_sm90.dequant(marlin_w2, hidden, inter)
        down = torch._grouped_mm(
            h, w2_bf16.transpose(1, 2), offs=local_offs, out_dtype=torch.bfloat16
        )
        out_bf16 = torch.empty(
            (tokens, hidden), dtype=torch.bfloat16, device=x_in.device
        )
        return marlin_sm90.sorted_partial(
            down, flat, local_src2dst, scales, start, num_local, top_k, out=out_bf16
        )

    static_ids = torch.full((tokens, top_k), start, dtype=torch.int32, device="cuda")
    _ = run_prefill_sm90(x, static_ids, weights)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = run_prefill_sm90(x, static_ids, weights)

    if routing_mode == "balanced":
        live_ids = torch.randint(
            0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
        )
    else:
        live_ids = torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")
    static_ids.copy_(live_ids)
    graph.replay()
    torch.cuda.synchronize()

    eager = run_prefill_sm90(x, live_ids, weights)
    torch.testing.assert_close(static_out, eager, rtol=0, atol=0)
    if routing_mode == "empty_rank":
        assert torch.count_nonzero(static_out).item() == 0


@pytest.mark.parametrize("routing_mode", ["balanced", "skewed", "empty_rank"])
def test_prefill_route_gather_reference_parity(routing_mode):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    torch.manual_seed(9)
    tokens, top_k, num_global, num_local, start, hidden = 192, 8, 128, 32, 32, 256
    xq = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
    weights = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda"), dim=-1
    )
    if routing_mode == "balanced":
        ids = torch.randint(
            0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
        )
    elif routing_mode == "skewed":
        ids = torch.randint(
            start, start + 4, (tokens, top_k), dtype=torch.int32, device="cuda"
        )
    else:
        ids = torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

    flat = ids.contiguous().flatten()
    gammas = weights.contiguous().flatten()
    (
        local_offs,
        local_offsets,
        local_dst2src,
        local_src2dst,
        local_expert,
        local_gamma,
        x_sorted,
    ) = marlin_sm90.prefill_route_gather(flat, gammas, xq, start, num_local, top_k)

    ids_cpu = flat.cpu().tolist()
    gam_cpu = gammas.cpu().tolist()
    counts = [0] * num_local
    buckets: list[list[tuple[int, float]]] = [[] for _ in range(num_local)]
    for pos, (e, g) in enumerate(zip(ids_cpu, gam_cpu)):
        if start <= e < start + num_local:
            le = e - start
            counts[le] += 1
            buckets[le].append((pos, g))

    ref_offs = torch.tensor(counts, dtype=torch.int32).cumsum(0)
    ref_offsets = torch.cat([torch.zeros(1, dtype=torch.int32), ref_offs])
    assert torch.equal(local_offs.cpu(), ref_offs)
    assert torch.equal(local_offsets.cpu(), ref_offsets)

    local_rows = int(ref_offsets[-1].item())
    if local_rows:
        # Within each expert bucket, verify exact multiset & row gather correspondence.
        for le in range(num_local):
            lo, hi = int(ref_offsets[le].item()), int(ref_offsets[le + 1].item())
            assert torch.all(local_expert[lo:hi].cpu() == le)
            got_pos = sorted(local_dst2src[lo:hi].cpu().tolist())
            want_pos = sorted(pos for pos, _ in buckets[le])
            assert got_pos == want_pos
        dst2src_l = local_dst2src[:local_rows].long()
        assert torch.equal(
            local_src2dst[dst2src_l].cpu(),
            torch.arange(local_rows, dtype=torch.int32),
        )
        torch.testing.assert_close(
            local_gamma[:local_rows], gammas[dst2src_l], rtol=0, atol=0
        )
        torch.testing.assert_close(
            x_sorted[:local_rows], xq[dst2src_l // top_k], rtol=0, atol=0
        )


def _build_mini_ep4_experts(monkeypatch, precision, seed=11):
    """Real Inkling2Experts on SM90 at Mini's EP4 slice (32 of 128 experts, hidden 2304)."""
    from sglang.srt.layers.quantization.inkling2 import Inkling2QuantConfig
    from sglang.srt.model_loader.utils import set_default_torch_dtype
    from sglang.srt.models.inkling_common import inkling2_moe as moe
    from sglang.test.inkling2_test_utils import precision_group

    parallel = types.SimpleNamespace(
        moe_dp_size=1,
        moe_tp_size=1,
        moe_tp_rank=0,
        moe_ep_size=4,
        moe_ep_rank=1,
        moe_ep_group=types.SimpleNamespace(world_size=1, all_reduce=lambda x: x),
    )
    monkeypatch.setattr(moe, "get_parallel", lambda: parallel)
    prefix = "llm.layers.0.mlp"
    names = [f"model.{prefix}.experts.{name}_weight" for name in ("w13", "w2")]
    quant = Inkling2QuantConfig(
        {"model": {"parameter_groups": [precision_group(precision, names)]}}
    )
    config = types.SimpleNamespace(
        hidden_size=2304,
        intermediate_size=1152,
        mlp_gate_softcap=4.0,
        mlp_up_softcap=25.0,
        num_experts_per_tok=8,
        n_routed_experts=128,
        route_scale=8.0,
        use_gate_bias=True,
    )
    generator = torch.Generator(device="cuda").manual_seed(seed)
    with torch.device("cuda"), set_default_torch_dtype(torch.bfloat16):
        experts = moe.Inkling2Experts(
            config, config.n_routed_experts, f"model.{prefix}.experts.", quant
        )
        for name, param in experts.named_parameters():
            shape = tuple(param.shape)
            if name.endswith("outer_scale_denominator"):
                data = torch.full(shape, 2688.0)
            elif name.endswith("amax"):
                data = torch.rand(shape, generator=generator) + 0.5
            elif name.endswith("_scale") and param.dtype == torch.float8_e4m3fn:
                raw = torch.randint(
                    0, 127, shape, dtype=torch.uint8, generator=generator
                )
                data = raw.view(torch.float8_e4m3fn)
            elif param.dtype == torch.uint8:
                low, high = (121, 130) if name.endswith("_scale") else (0, 256)
                data = torch.randint(
                    low, high, shape, dtype=torch.uint8, generator=generator
                )
            else:
                data = torch.rand(shape, generator=generator) * 2 - 1
            param.data.copy_(data.to(param.dtype))
        experts.swizzle_nvfp4_scales()
    experts.multicast_combine = False
    assert experts._marlin
    return experts


def _combined_output(out, hidden):
    if isinstance(out, torch.Tensor):
        return out
    rows = out.rows[out.src2dst.long()].view(-1, out.top_k, hidden).float()
    return rows.sum(dim=1).to(out.rows.dtype)


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
def test_inkling2_experts_sm90_mini_parity(monkeypatch, precision):
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("needs SM90 with torch._grouped_mm")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.srt.models.inkling_common import inkling2_moe as moe

    experts = _build_mini_ep4_experts(monkeypatch, precision)
    num_global, num_local, top_k, hidden = 128, 32, 8, 2304
    start = experts.ep_rank * num_local

    # Track dispatch calls so a closed gate cannot pass as parity.
    counts = {"decode_route": 0, "decode_gemm": 0, "prefill_route": 0, "dequant": 0}
    orig_decode_route = marlin_sm90.decode_route
    orig_decode_gemm = marlin_sm90.decode_gemm
    orig_prefill_route = marlin_sm90.prefill_route_gather
    orig_dequant = marlin_sm90.dequant

    def _wrap(key, fn):
        def inner(*args, **kwargs):
            counts[key] += 1
            return fn(*args, **kwargs)

        return inner

    monkeypatch.setattr(
        marlin_sm90, "decode_route", _wrap("decode_route", orig_decode_route)
    )
    monkeypatch.setattr(
        marlin_sm90, "decode_gemm", _wrap("decode_gemm", orig_decode_gemm)
    )
    monkeypatch.setattr(
        marlin_sm90,
        "prefill_route_gather",
        _wrap("prefill_route", orig_prefill_route),
    )
    monkeypatch.setattr(marlin_sm90, "dequant", _wrap("dequant", orig_dequant))

    gen = torch.Generator(device="cuda").manual_seed(17)
    nvfp4 = precision == "nvfp4"
    sizes = (1, 4, 16, 64, 128, 256, 512, 1023, 1024, 2048)

    for tokens in sizes:
        x = (
            torch.randn(
                (tokens, hidden), dtype=torch.bfloat16, device="cuda", generator=gen
            )
            * 0.5
        )
        w = torch.softmax(
            torch.randn(
                (tokens, top_k), dtype=torch.float32, device="cuda", generator=gen
            ),
            dim=-1,
        )
        balanced = torch.randint(
            0,
            num_global,
            (tokens, top_k),
            dtype=torch.int32,
            device="cuda",
            generator=gen,
        )
        skewed = torch.arange(top_k, dtype=torch.int32, device="cuda") + start
        skewed = skewed.unsqueeze(0).expand(tokens, top_k).contiguous()
        empty = torch.zeros((tokens, top_k), dtype=torch.int32, device="cuda")

        modes = (
            ("balanced", balanced),
            ("skewed", skewed),
            ("empty_rank", empty),
        )
        for mode_name, ids in modes:
            combine_opts = (
                (True, False)
                if tokens in (64, 1024) and mode_name == "balanced"
                else (True,)
            )
            for combine in combine_opts:
                for k in counts:
                    counts[k] = 0
                got = _combined_output(experts(x, w, ids, combine=combine), hidden)

                if tokens >= 1024:
                    assert counts["prefill_route"] == 1
                    assert counts["dequant"] == 2
                    assert counts["decode_route"] == 0
                elif (
                    (nvfp4 and tokens > 8) or (not nvfp4 and tokens > 2)
                ) and tokens * top_k <= marlin_sm90.DECODE_COMPACT_MAX_IDS:
                    assert counts["decode_route"] == 1
                    assert counts["decode_gemm"] == 2
                    assert counts["prefill_route"] == 0
                else:
                    assert all(v == 0 for v in counts.values())

                with monkeypatch.context() as baseline:
                    baseline.setattr(
                        marlin_sm90, "uses_grouped_gemm", lambda *a, **k: False
                    )
                    baseline.setattr(
                        marlin_sm90, "uses_decode_compact", lambda *a, **k: False
                    )
                    want = _combined_output(experts(x, w, ids, combine=combine), hidden)

                if mode_name == "empty_rank":
                    torch.testing.assert_close(got, want, rtol=0, atol=0)
                    assert torch.count_nonzero(got).item() == 0
                else:
                    _assert_quantized_moe_close(got, want, nvfp4)

    # Batch-invariant mode keeps decode and prefill on upstream Marlin paths.
    monkeypatch.setattr(moe, "is_batch_invariant_mode_enabled", lambda: True)
    for tokens in (64, 1024):
        for k in counts:
            counts[k] = 0
        x = torch.randn((tokens, hidden), dtype=torch.bfloat16, device="cuda") * 0.5
        w = torch.full((tokens, top_k), 1.0 / top_k, dtype=torch.float32, device="cuda")
        ids = torch.randint(
            0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda"
        )
        _ = experts(x, w, ids, combine=True)
        assert all(v == 0 for v in counts.values())


def test_sm90_gates_exclude_inkling2_small_shapes(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90

    # Dummy marlin tuples matching Inkling-2-Small (TP8/EP8: 48 local of 384 experts,
    # hidden 4608, inter 2304) without allocating full 500B+ expert buffers.
    w = torch.empty((1, 1), dtype=torch.int32, device="cuda")
    s = torch.empty((1, 1), dtype=torch.bfloat16, device="cuda")
    g = torch.empty((1,), dtype=torch.float32, device="cuda")
    for marlin_w13, marlin_w2 in (((w, s, g), (w, s, g)), ((w, s, None), (w, s, None))):
        for tokens in (64, 512, 4096):
            assert not marlin_sm90.uses_grouped_gemm(
                marlin_w13, marlin_w2, tokens, 48, 8, 384, 4608, 4608, 4608
            )
            assert not marlin_sm90.uses_decode_compact(
                marlin_w13, marlin_w2, tokens, 48, 8, 4608, 4608, 4608
            )
    assert not marlin_sm90.can_use_prefill_route_sm90(48, 4608, w.device)

    called = {"triton": 0}

    def fake_triton(x):
        called["triton"] += 1
        return (x, torch.empty(x.shape[0], device=x.device))

    monkeypatch.setattr(marlin_sm90, "_triton_fake_quantize", fake_triton)
    monkeypatch.setattr(
        marlin_sm90,
        "_triton_fake_quantize_mxfp8",
        lambda x: called.__setitem__("triton", called["triton"] + 1) or x,
    )
    small_x = torch.randn((8, 4608), dtype=torch.bfloat16, device="cuda")
    _ = marlin_sm90.fake_quantize_sm90(small_x, nvfp4=True)
    _ = marlin_sm90.fake_quantize_sm90(small_x, nvfp4=False)
    assert called["triton"] == 2


@pytest.mark.parametrize("precision", ["nvfp4", "mxfp8"])
def test_decode_and_grouped_single_gemm_ulp_parity(monkeypatch, precision):
    """Individual w13 and w2 GEMMs at Mini shapes match Marlin within 1 BF16 ULP."""
    if (
        not torch.cuda.is_available()
        or torch.cuda.get_device_capability() != (9, 0)
        or not hasattr(torch, "_grouped_mm")
    ):
        pytest.skip("needs SM90 with torch._grouped_mm")
    from sglang.kernels.ops.gemm import inkling2_marlin_sm90 as marlin_sm90
    from sglang.kernels.ops.moe.inkling2_route import route_metadata
    from sglang.kernels.ops.moe.inkling_moe import compute_grouped_gemm_metadata

    experts = _build_mini_ep4_experts(monkeypatch, precision, seed=23)
    nvfp4 = precision == "nvfp4"
    num_global, num_local, start, top_k, hidden, inter = 128, 32, 32, 8, 2304, 1152
    gen = torch.Generator(device="cuda").manual_seed(29)

    def assert_ulp(got, ref):
        du = (_ordered_bf16_bits(got) - _ordered_bf16_bits(ref)).abs()
        within_1 = float((du <= 1).sum().item()) / du.numel()
        cos = torch.nn.functional.cosine_similarity(
            got.float().flatten(), ref.float().flatten(), dim=0
        ).item()
        assert within_1 >= (0.995 if nvfp4 else 0.9995), within_1
        assert cos >= 0.99999, cos

    # Decode compact single-GEMM parity (tokens=64).
    tokens = 64
    n = tokens * top_k
    x = (
        torch.randn(
            (tokens, hidden), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.5
    )
    h_in = (
        torch.randn((n, inter), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.5
    )
    w = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda", generator=gen),
        dim=-1,
    )
    ids = torch.randint(
        0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda", generator=gen
    )
    flat = ids.flatten()
    xq = marlin_sm90.fake_quantize_sm90(x, nvfp4=nvfp4)
    xq = xq[0] if nvfp4 else xq
    hq = marlin_sm90.fake_quantize_sm90(h_in, nvfp4=nvfp4)
    hq = hq[0] if nvfp4 else hq

    _, dst2src, _, counts, offsets, *_ = route_metadata(
        flat, w.flatten(), start, num_local, num_global
    )
    routing = marlin_sm90.route(counts, offsets, n, tokens, dst2src)
    ref_w13 = marlin_sm90.gemm(xq, experts._marlin["w13"], 2 * inter, routing, top_k)
    ref_w2 = marlin_sm90.gemm(hq, experts._marlin["w2"], hidden, routing, 1)

    meta = marlin_sm90.decode_route(flat, w.flatten(), start, num_local)
    local_offsets, local_dst2src, *_ = meta
    got_w13 = marlin_sm90.decode_gemm(
        xq,
        experts._marlin["w13"],
        2 * inter,
        meta,
        input_sorted=False,
        top_k=top_k,
        n_rows=n,
    )
    local_rows = int(local_offsets[-1].item())
    pos_l = local_dst2src[:local_rows].long()
    hq_sorted = torch.empty_like(hq)
    hq_sorted[:local_rows] = hq[pos_l]
    got_w2 = marlin_sm90.decode_gemm(
        hq_sorted,
        experts._marlin["w2"],
        hidden,
        meta,
        input_sorted=True,
        top_k=1,
        n_rows=n,
    )
    assert_ulp(got_w13[:local_rows], ref_w13[pos_l])
    assert_ulp(got_w2[:local_rows], ref_w2[pos_l])

    # Grouped MM single-GEMM parity (tokens=1024).
    tokens = 1024
    n = tokens * top_k
    x = (
        torch.randn(
            (tokens, hidden), dtype=torch.bfloat16, device="cuda", generator=gen
        )
        * 0.5
    )
    h_in = (
        torch.randn((n, inter), dtype=torch.bfloat16, device="cuda", generator=gen)
        * 0.5
    )
    w = torch.softmax(
        torch.randn((tokens, top_k), dtype=torch.float32, device="cuda", generator=gen),
        dim=-1,
    )
    ids = torch.randint(
        0, num_global, (tokens, top_k), dtype=torch.int32, device="cuda", generator=gen
    )
    flat = ids.flatten()
    xq = marlin_sm90.fake_quantize_sm90(x, nvfp4=nvfp4)
    xq = xq[0] if nvfp4 else xq
    hq = marlin_sm90.fake_quantize_sm90(h_in, nvfp4=nvfp4)
    hq = hq[0] if nvfp4 else hq

    sorted_ids, perm = torch.sort(flat.to(torch.int16), stable=True)
    counts_all, offsets_all, _, _ = compute_grouped_gemm_metadata(
        sorted_ids, num_global, block_size_m=128
    )
    routing = marlin_sm90.route(
        counts_all[start : start + num_local],
        offsets_all[start : start + num_local + 1],
        n,
        tokens,
        perm.to(torch.int32),
    )
    ref_w13 = marlin_sm90.gemm(xq, experts._marlin["w13"], 2 * inter, routing, top_k)
    ref_w2 = marlin_sm90.gemm(hq, experts._marlin["w2"], hidden, routing, 1)

    local_offs, local_offsets, local_dst2src, *_, x_sorted = (
        marlin_sm90.prefill_route_gather(flat, w.flatten(), xq, start, num_local, top_k)
    )
    w13_bf16 = marlin_sm90.dequant(experts._marlin["w13"], 2 * inter, hidden)
    got_w13 = torch._grouped_mm(
        x_sorted, w13_bf16.transpose(1, 2), offs=local_offs, out_dtype=torch.bfloat16
    )
    local_rows = int(local_offsets[-1].item())
    pos_l = local_dst2src[:local_rows].long()
    hq_sorted = torch.empty_like(hq)
    hq_sorted[:local_rows] = hq[pos_l]
    w2_bf16 = marlin_sm90.dequant(experts._marlin["w2"], hidden, inter)
    got_w2 = torch._grouped_mm(
        hq_sorted, w2_bf16.transpose(1, 2), offs=local_offs, out_dtype=torch.bfloat16
    )
    assert_ulp(got_w13[:local_rows], ref_w13[pos_l])
    assert_ulp(got_w2[:local_rows], ref_w2[pos_l])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
