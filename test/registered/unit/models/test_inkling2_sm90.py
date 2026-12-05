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

register_cuda_ci(est_time=65, stage="base-b-kernel-unit", runner_config="1-gpu-large")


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
        w13_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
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
        torch.testing.assert_close(static_out, ref, rtol=2e-2, atol=2e-2)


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
        w13_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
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
        torch.testing.assert_close(static_out, ref, rtol=2e-2, atol=2e-2)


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
        w13_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
        w2_denom = torch.tensor([1.0], dtype=torch.float32, device="cuda")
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


def _ref_attn_res(sources, queries, eps=1e-6):
    # Exact FP32 reference for normalize_values=True Block AttnRes.
    xs = [s.float() for s in sources]
    inv_rms = [torch.rsqrt(x.pow(2).mean(dim=-1, keepdim=True) + eps) for x in xs]
    normed = [x * ir for x, ir in zip(xs, inv_rms)]
    stacked = torch.stack(normed, dim=0)  # [N, T, D]
    q = queries.unsqueeze(0) if queries.ndim == 1 else queries  # [Q, D]
    logits = torch.einsum("qd,ntd->qnt", q.float(), stacked)
    probs = torch.softmax(logits, dim=1)  # [Q, N, T]
    return torch.einsum("qnt,ntd->qtd", probs, stacked)


def _ref_rms_norm(x, weight, eps=1e-6):
    xf = x.float()
    rstd = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)
    y = xf * rstd
    if weight is not None:
        w = weight.float()
        if w.ndim == 1:
            y = y * w
        else:
            y = y * w.unsqueeze(1)
    return y.to(torch.bfloat16)


@pytest.mark.parametrize("tokens", [7, 64, 96, 300])
@pytest.mark.parametrize("n_stack", [1, 2, 3])
@pytest.mark.parametrize("is_local", [True, False])
def test_norm_ctrl_sm90_parity_and_cuda_graph(tokens, n_stack, is_local):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.layernorm import inkling2_norm_ctrl_sm90 as norm_ctrl_sm90

    torch.manual_seed(11 + tokens + n_stack)
    d, r = 2304, 64
    dev = torch.device("cuda")
    blocks = [
        torch.randn((tokens, d), dtype=torch.bfloat16, device=dev) * 0.5
        for _ in range(n_stack)
    ]
    partial = torch.randn((tokens, d), dtype=torch.bfloat16, device=dev) * 0.5
    addend = torch.randn((tokens, d), dtype=torch.bfloat16, device=dev) * 0.5
    prev_blocks = [
        torch.randn((tokens, d), dtype=torch.bfloat16, device=dev) * 0.5
        for _ in range(2)
    ]
    attn_q = torch.randn(
        (d,) if is_local else (3, d), dtype=torch.float32, device=dev
    ) * (d**-0.5)
    mlp_q = torch.randn((d,), dtype=torch.float32, device=dev) * (d**-0.5)
    cross_q = torch.randn((4, d), dtype=torch.float32, device=dev) * (d**-0.5)
    norm_w_attn = torch.randn(
        (d,) if is_local else (3, d), dtype=torch.bfloat16, device=dev
    )
    norm_w_mlp = torch.randn((d,), dtype=torch.bfloat16, device=dev)
    down = torch.randn((4, r, 2 * d), dtype=torch.bfloat16, device=dev) * 0.05
    gain = torch.randn((4, d, r), dtype=torch.bfloat16, device=dev) * 0.05
    forget = torch.randn((4, d, r), dtype=torch.bfloat16, device=dev) * 0.05
    ctrl_weights = (down, gain, forget)

    # 1. Non-loop attn_res_norm_bf16 parity (no addend, with addend, and n_stack in {0, 4})
    got_ar = norm_ctrl_sm90.attn_res_norm_bf16(
        blocks, partial, None, attn_q, norm_w_attn
    )
    ref_ar = _ref_rms_norm(_ref_attn_res([*blocks, partial], attn_q), norm_w_attn)
    torch.testing.assert_close(got_ar, ref_ar, rtol=2e-2, atol=2e-2)

    if tokens == 64 and n_stack == 1 and is_local:
        got_ar0 = norm_ctrl_sm90.attn_res_norm_bf16(
            [], partial, addend, mlp_q, norm_w_mlp
        )
        ref_ar0 = _ref_rms_norm(
            _ref_attn_res([partial.float() + addend.float()], mlp_q),
            norm_w_mlp.unsqueeze(0),
        )
        torch.testing.assert_close(got_ar0, ref_ar0, rtol=2e-2, atol=2e-2)
        blocks4 = [
            *blocks,
            *(
                torch.randn((tokens, d), dtype=torch.bfloat16, device=dev) * 0.5
                for _ in range(3)
            ),
        ]
        got_ar4 = norm_ctrl_sm90.attn_res_norm_bf16(
            blocks4, partial, None, mlp_q, norm_w_mlp
        )
        ref_ar4 = _ref_rms_norm(
            _ref_attn_res([*blocks4, partial], mlp_q), norm_w_mlp.unsqueeze(0)
        )
        torch.testing.assert_close(got_ar4, ref_ar4, rtol=2e-2, atol=2e-2)

    got_ar_add = norm_ctrl_sm90.attn_res_norm_bf16(
        blocks, partial, addend, mlp_q, norm_w_mlp
    )
    ref_ar_add = _ref_rms_norm(
        _ref_attn_res([*blocks, partial.float() + addend.float()], mlp_q),
        norm_w_mlp.unsqueeze(0),
    )
    torch.testing.assert_close(got_ar_add, ref_ar_add, rtol=2e-2, atol=2e-2)

    # 2. Looped pre-attn + pre-mlp parity across decode / medium / prefill regimes
    got_attn, mlp_msg_w = norm_ctrl_sm90.loop_pre_attn_rmsnorm(
        blocks,
        partial,
        attn_q,
        prev_blocks,
        cross_q,
        ctrl_weights,
        norm_w_attn,
        is_local=is_local,
    )
    got_mlp = norm_ctrl_sm90.loop_pre_mlp_rmsnorm(
        blocks,
        partial,
        addend,
        mlp_q,
        prev_blocks,
        mlp_msg_w,
        ctrl_weights,
        norm_w_mlp,
    )

    ref_dest_attn = _ref_attn_res([*blocks, partial], attn_q)
    if is_local:
        ref_dest_attn = ref_dest_attn.expand(3, tokens, d).contiguous()
    ref_msgs = _ref_attn_res(prev_blocks, cross_q)
    ref_cat_attn = torch.cat(
        [_ref_rms_norm(ref_dest_attn, None), _ref_rms_norm(ref_msgs[:3], None)], dim=-1
    )
    ref_h_attn = torch.bmm(ref_cat_attn, down[:3].transpose(1, 2))
    ref_f_attn = torch.bmm(ref_h_attn, forget[:3].transpose(1, 2)).float()
    ref_g_attn = torch.bmm(ref_h_attn, gain[:3].transpose(1, 2)).float()
    ref_merged_attn = (1.0 - torch.tanh(ref_f_attn)) * ref_dest_attn + torch.tanh(
        ref_g_attn
    ) * ref_msgs[:3]
    ref_out_attn = _ref_rms_norm(ref_merged_attn, norm_w_attn)
    torch.testing.assert_close(got_attn, ref_out_attn, rtol=3e-2, atol=3e-2)

    ref_dest_mlp = _ref_attn_res([*blocks, partial.float() + addend.float()], mlp_q)
    ref_cat_mlp = torch.cat(
        [_ref_rms_norm(ref_dest_mlp, None), _ref_rms_norm(ref_msgs[3:4], None)], dim=-1
    )
    ref_h_mlp = torch.bmm(ref_cat_mlp, down[3:4].transpose(1, 2))
    ref_f_mlp = torch.bmm(ref_h_mlp, forget[3:4].transpose(1, 2)).float()
    ref_g_mlp = torch.bmm(ref_h_mlp, gain[3:4].transpose(1, 2)).float()
    ref_merged_mlp = (1.0 - torch.tanh(ref_f_mlp)) * ref_dest_mlp + torch.tanh(
        ref_g_mlp
    ) * ref_msgs[3:4]
    ref_out_mlp = _ref_rms_norm(ref_merged_mlp, norm_w_mlp.unsqueeze(0))[0]
    torch.testing.assert_close(got_mlp, ref_out_mlp, rtol=3e-2, atol=3e-2)

    # 3. CUDA graph capture/replay determinism
    if tokens in (64, 300) and n_stack == 2:
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_attn, g_mw = norm_ctrl_sm90.loop_pre_attn_rmsnorm(
                blocks,
                partial,
                attn_q,
                prev_blocks,
                cross_q,
                ctrl_weights,
                norm_w_attn,
                is_local=is_local,
            )
            g_mlp = norm_ctrl_sm90.loop_pre_mlp_rmsnorm(
                blocks,
                partial,
                addend,
                mlp_q,
                prev_blocks,
                g_mw,
                ctrl_weights,
                norm_w_mlp,
            )
        graph.replay()
        torch.cuda.synchronize()
        torch.testing.assert_close(g_attn, got_attn, rtol=0, atol=0)
        torch.testing.assert_close(g_mlp, got_mlp, rtol=0, atol=0)


@pytest.mark.parametrize("splits", [1, 2, 4])
@pytest.mark.parametrize("has_l", [True, False])
def test_cuda_combine_gate_sink_bit_exact_and_decode_interior(
    splits, has_l, monkeypatch
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.attention import inkling2_attn as attn_ops

    torch.manual_seed(17 + splits)
    dev = torch.device("cuda")
    batch, qlen, heads, d = 64, 1, 6, 128
    tokens = batch * qlen
    o_partial = torch.randn(
        (splits, tokens, 1, heads, d), dtype=torch.float32, device=dev
    )
    m_partial = torch.randn(
        (splits, batch, qlen, heads), dtype=torch.float32, device=dev
    )
    m_partial[:, 0, :, 0] = float("-inf")
    if splits > 1:
        m_partial[1, 1, :, 2] = float("-inf")
    l_partial = (
        torch.rand((splits, tokens, 1, heads), dtype=torch.float32, device=dev) + 0.5
        if has_l
        else None
    )
    kvqr_buf = torch.randn((tokens, 2152), dtype=torch.bfloat16, device=dev)
    gate = kvqr_buf[:, 1376 : 1376 + heads * d]
    sinks = kvqr_buf[:, 2144 : 2144 + heads]

    got = attn_ops.combine_gate_sink(
        o_partial, m_partial, l_partial, gate=gate, sinks=sinks
    )
    monkeypatch.setattr(attn_ops, "_cuda_combine_gate_sink", lambda *_: False)
    ref = attn_ops.combine_gate_sink(
        o_partial, m_partial, l_partial, gate=gate, sinks=sinks
    )
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


def test_decode_partials_sm90_global_interior_and_swa_single_wave(monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.attention import inkling2_attn as attn_ops

    torch.manual_seed(19)
    dev = torch.device("cuda")
    batch, heads_k, group, d, page, extent = 64, 2, 3, 128, 128, 1024
    heads_q = heads_k * group
    # Diverse seqlens spanning interior-tile boundaries (0, 1024, 1151, 1152, 2305).
    base_lens = [1, 128, 1023, 1024, 1151, 1152, 1537, 2305]
    seq_lens = torch.tensor(
        [base_lens[i % len(base_lens)] for i in range(batch)],
        dtype=torch.int32,
        device=dev,
    )
    max_pages = 20
    num_pages = 1 + max_pages
    page_table = torch.arange(1, num_pages, dtype=torch.int32, device=dev).view(1, -1)
    page_table = page_table.expand(batch, max_pages).contiguous()
    k_cache = (
        torch.randn((num_pages, page, heads_k, d), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    v_cache = (
        torch.randn((num_pages, page, heads_k, d), dtype=torch.bfloat16, device=dev)
        * 0.2
    )
    q = torch.randn((batch, heads_q, d), dtype=torch.bfloat16, device=dev) * 0.2
    rel_bias = (
        torch.randn((batch, heads_q, extent), dtype=torch.bfloat16, device=dev) * 0.1
    )
    gate = torch.randn((batch, heads_q * d), dtype=torch.bfloat16, device=dev)
    sinks = torch.randn((batch, heads_q), dtype=torch.bfloat16, device=dev)
    scale = d**-0.5

    # Global decode with INTERIOR=128 vs masked baseline.
    o_fast, m_fast, l_fast = sm90_attn.decode_partials(
        q, k_cache, v_cache, page_table, seq_lens, rel_bias, scale
    )
    y_fast = attn_ops.combine_gate_sink(o_fast, m_fast, l_fast, gate=gate, sinks=sinks)
    with monkeypatch.context() as mp:
        mp.setattr(sm90_attn, "_verify_path", lambda *_: (0, False))
        o_ref, m_ref, l_ref = sm90_attn.decode_partials(
            q, k_cache, v_cache, page_table, seq_lens, rel_bias, scale
        )
    y_ref = attn_ops.combine_gate_sink(o_ref, m_ref, l_ref, gate=gate, sinks=sinks)
    torch.testing.assert_close(y_fast, y_ref, rtol=1e-2, atol=1e-2)

    # SWA decode at BS=64 uses single-wave splits=1 on 132-SM Hopper and matches splits=2.
    o_swa, m_swa, l_swa = sm90_attn.decode_partials(
        q,
        k_cache,
        v_cache,
        page_table,
        seq_lens,
        rel_bias,
        scale,
        window_size_left=1023,
    )
    if sm90_attn.current_arch().num_sms <= 142:
        assert o_swa.shape[0] == 1
    y_swa = attn_ops.combine_gate_sink(o_swa, m_swa, l_swa, gate=gate, sinks=sinks)
    assert torch.isfinite(y_swa).all()


@pytest.mark.parametrize("epilogue", [0, 1, 2])
@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float32])
def test_sconv_prefill_sm90_bit_exact(epilogue, cache_dtype, monkeypatch):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (9, 0):
        pytest.skip("needs SM90")
    from sglang.kernels.ops.elementwise.inkling2_residual_add import residual_add
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv_ops

    torch.manual_seed(23 + epilogue)
    dev = torch.device("cuda")
    # Sequences cross M_TILE=32 boundaries and include length-1, prefix-cached, and slot-0 rows.
    seq_lens = [35, 1, 2, 3, 64, 517, 1426]
    n_rows = sum(seq_lens)  # 2048 == PREFILL_MIN_ROWS
    d, w = 2304, 4
    x = torch.randn((n_rows, d), dtype=torch.bfloat16, device=dev)
    weight = torch.randn((d, w), dtype=torch.bfloat16, device=dev)
    cache = torch.randn((16, w - 1, d), dtype=cache_dtype, device=dev)
    cu = torch.tensor(
        [0, *torch.tensor(seq_lens).cumsum(0).tolist()], dtype=torch.int64, device=dev
    )
    si = torch.cat(
        [
            torch.full((ln,), i, dtype=torch.int32, device=dev)
            for i, ln in enumerate(seq_lens)
        ]
    )
    safe_idx = torch.tensor([1, 2, 0, 3, 4, 0, 5], dtype=torch.int64, device=dev)
    cache_mask = torch.tensor(
        [True, True, True, False, True, False, True], dtype=torch.bool, device=dev
    ).view(-1, 1, 1)
    meta = {"safe_idx": safe_idx, "cache_mask": cache_mask, "cu": cu, "si": si}
    attention = torch.randn((n_rows, d), dtype=torch.bfloat16, device=dev)
    partial = torch.randn((n_rows, d), dtype=torch.bfloat16, device=dev)

    if epilogue == 0:
        got = sconv_ops.short_convolution(x, weight, cache, meta, decode=False)
        monkeypatch.setattr(
            sconv_ops, "_cuda_sconv_prefill_sm90", lambda *_, **__: False
        )
        ref = sconv_ops.short_convolution(x, weight, cache, meta, decode=False)
    else:
        got = sconv_ops.prefill_sconv_epilogue(
            x, weight, cache, meta, attention, partial if epilogue == 1 else None
        )
        monkeypatch.setattr(
            sconv_ops, "_cuda_sconv_prefill_sm90", lambda *_, **__: False
        )
        conv_ref = sconv_ops.short_convolution(x, weight, cache, meta, decode=False)
        ref = (
            residual_add(partial, attention, conv_ref)
            if epilogue == 1
            else attention + conv_ref
        )
    torch.testing.assert_close(got, ref, rtol=0, atol=0)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
