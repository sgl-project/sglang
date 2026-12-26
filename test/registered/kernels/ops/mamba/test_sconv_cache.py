import pytest
import torch

from sglang.kernels.ops.mamba.inkling_sconv_triton import (
    HIS_PREFIX,
    HIS_ZEROS,
    PAD_SLOT_ID,
    causal_conv1d,
    fused_causal_conv1d_update_decode,
    fused_decode_sconv_metadata,
    fused_extend_sconv_metadata,
    update_sconv_cache,
)
from sglang.srt.utils import is_cuda
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=35, stage="base-a-jit-kernel-unit", runner_config="amd")

requires_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA only")
requires_nvidia_cuda = pytest.mark.skipif(not is_cuda(), reason="NVIDIA CUDA only")


@requires_cuda
def test_update_sconv_cache_matches_reference():
    torch.manual_seed(0)
    dtype = torch.bfloat16
    dim, width = 128, 4
    query_lens = torch.tensor([0, 1, 2, 3, 4, 5, 7], device="cuda")
    query_start_loc = torch.cat(
        [
            torch.zeros(1, dtype=torch.int32, device="cuda"),
            query_lens.cumsum(0).to(torch.int32),
        ]
    )
    cache_indices = torch.tensor(
        [0, 1, PAD_SLOT_ID, 3, 4, 5, 6], dtype=torch.int32, device="cuda"
    )
    has_initial_state = torch.tensor(
        [True, False, True, True, False, True, False],
        dtype=torch.bool,
        device="cuda",
    )
    hidden_states = torch.randn(int(query_lens.sum()), dim, dtype=dtype, device="cuda")
    initial_cache = torch.randn(8, width - 1, dim, dtype=dtype, device="cuda")
    cache = initial_cache.clone()

    update_sconv_cache(
        x=hidden_states,
        sconv_cache=cache,
        cache_indices=cache_indices,
        has_initial_state=has_initial_state,
        query_start_loc=query_start_loc,
    )

    expected = initial_cache.clone()
    for batch_idx, slot in enumerate(cache_indices.tolist()):
        start = int(query_start_loc[batch_idx])
        end = int(query_start_loc[batch_idx + 1])
        if slot == PAD_SLOT_ID or start == end:
            continue
        prior = (
            initial_cache[slot]
            if has_initial_state[batch_idx]
            else torch.zeros_like(initial_cache[slot])
        )
        expected[slot] = torch.cat([prior, hidden_states[start:end]])[-(width - 1) :]

    torch.testing.assert_close(cache, expected, rtol=0, atol=0)


def _extend_metadata(
    cache_indices: torch.Tensor,
    length: int,
    *,
    has_prefix: bool,
):
    lens = torch.tensor([length], dtype=torch.int64, device="cuda")
    result = fused_extend_sconv_metadata(
        B=1,
        T=length,
        cache_indices=cache_indices,
        his_mode=HIS_PREFIX if has_prefix else HIS_ZEROS,
        extend_seq_lens=lens,
        his_src=lens if has_prefix else None,
    )
    assert result is not None
    return result


@requires_cuda
def test_cached_continuations_match_full_prefill():
    torch.manual_seed(1)
    dtype = torch.bfloat16
    length, prefix_len, dim, width = 24, 10, 128, 4
    hidden_states = torch.randn(length, dim, dtype=dtype, device="cuda")
    weight = torch.randn(dim, width, dtype=dtype, device="cuda")
    cache_indices = torch.zeros(1, dtype=torch.int32, device="cuda")

    full_cache = torch.zeros(8, width - 1, dim, dtype=dtype, device="cuda")
    _, _, full_meta = _extend_metadata(cache_indices, length, has_prefix=False)
    full_output = causal_conv1d(
        x=hidden_states,
        weight=weight,
        sconv_cache=full_cache,
        activation="silu",
        use_residual=True,
        **full_meta,
    )

    decode_cache = torch.zeros_like(full_cache)
    query_start_loc, has_initial_state, decode_meta = fused_decode_sconv_metadata(
        B=1, cache_indices=cache_indices
    )
    decode_outputs = []
    for token in hidden_states.split(1):
        decode_outputs.append(
            causal_conv1d(
                x=token,
                weight=weight,
                sconv_cache=decode_cache,
                activation="silu",
                use_residual=True,
                is_decode=True,
                **decode_meta,
            )
        )
        update_sconv_cache(
            x=token,
            sconv_cache=decode_cache,
            cache_indices=cache_indices,
            has_initial_state=has_initial_state,
            query_start_loc=query_start_loc,
        )
    decode_output = torch.cat(decode_outputs)

    extend_cache = torch.zeros_like(full_cache)
    prefix = hidden_states[:prefix_len]
    prefix_qsl, prefix_his, prefix_meta = _extend_metadata(
        cache_indices, prefix_len, has_prefix=False
    )
    causal_conv1d(
        x=prefix,
        weight=weight,
        sconv_cache=extend_cache,
        activation="silu",
        use_residual=True,
        **prefix_meta,
    )
    update_sconv_cache(
        x=prefix,
        sconv_cache=extend_cache,
        cache_indices=cache_indices,
        has_initial_state=prefix_his,
        query_start_loc=prefix_qsl,
    )
    suffix = hidden_states[prefix_len:]
    _, _, suffix_meta = _extend_metadata(cache_indices, len(suffix), has_prefix=True)
    suffix_output = causal_conv1d(
        x=suffix,
        weight=weight,
        sconv_cache=extend_cache,
        activation="silu",
        use_residual=True,
        **suffix_meta,
    )

    torch.testing.assert_close(decode_output, full_output, rtol=2e-2, atol=2e-2)
    torch.testing.assert_close(
        suffix_output, full_output[prefix_len:], rtol=2e-2, atol=2e-2
    )


_STRIDE_VARIANTS = (
    "aligned_strided",
    "x_odd_offset",
    "x_odd_stride",
    "cache_odd_offset",
    "cache_odd_stride",
    "both_unaligned",
)


def _make_strided_x(x_ref: torch.Tensor, variant: str) -> torch.Tensor:
    rows, dim = x_ref.shape
    if variant in ("x_odd_offset", "both_unaligned"):
        buf = torch.empty(rows, dim + 2, dtype=x_ref.dtype, device=x_ref.device)
        view = buf[:, 1 : dim + 1]
    elif variant == "x_odd_stride":
        buf = torch.empty(rows, dim + 1, dtype=x_ref.dtype, device=x_ref.device)
        view = buf[:, :dim]
    elif variant == "aligned_strided":
        buf = torch.empty(rows, dim + 2, dtype=x_ref.dtype, device=x_ref.device)
        view = buf[:, :dim]
    else:
        return x_ref.clone()
    view.copy_(x_ref)
    return view


def _make_strided_cache(cache_ref: torch.Tensor, variant: str) -> torch.Tensor:
    pool, w1, dim = cache_ref.shape
    if variant == "cache_odd_offset":
        buf = torch.empty(
            pool, w1, dim + 2, dtype=cache_ref.dtype, device=cache_ref.device
        )
        view = buf[:, :, 1 : dim + 1]
    elif variant in ("cache_odd_stride", "both_unaligned"):
        buf = torch.empty(
            pool, w1, dim + 1, dtype=cache_ref.dtype, device=cache_ref.device
        )
        view = buf[:, :, :dim]
    elif variant == "aligned_strided":
        buf = torch.empty(
            pool, w1, dim + 2, dtype=cache_ref.dtype, device=cache_ref.device
        )
        view = buf[:, :, :dim]
    else:
        return cache_ref.clone()
    view.copy_(cache_ref)
    return view


@requires_cuda
@pytest.mark.parametrize("variant", _STRIDE_VARIANTS)
@pytest.mark.parametrize("do_track", [False, True])
def test_fused_decode_update_strided_views_match_contiguous(variant, do_track):
    torch.manual_seed(2)
    T, D, W, pool = 8, 128, 4, 20
    x_ref = torch.randn(T, D, dtype=torch.bfloat16, device="cuda")
    cache_init = torch.randn(pool, W - 1, D, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(D, W, dtype=torch.bfloat16, device="cuda")
    cache_indices = torch.tensor(
        [0, 1, PAD_SLOT_ID, 3, 4, 5, PAD_SLOT_ID, 7], dtype=torch.int32, device="cuda"
    )
    cache_mask = torch.tensor(
        [True, False, False, True, True, False, False, True],
        dtype=torch.bool,
        device="cuda",
    )
    track_mask = (
        torch.tensor(
            [True, False, True, True, False, True, False, True],
            dtype=torch.bool,
            device="cuda",
        )
        if do_track
        else None
    )
    track_indices = (
        torch.arange(10, 10 + T, dtype=torch.int64, device="cuda") if do_track else None
    )

    cache_ref = cache_init.clone()
    y_ref = fused_causal_conv1d_update_decode(
        x_ref,
        weight,
        cache_ref,
        cache_indices,
        cache_mask,
        activation="silu",
        use_residual=True,
        track_mask=track_mask,
        track_indices=track_indices,
    )

    x_view = _make_strided_x(x_ref, variant)
    cache_view = _make_strided_cache(cache_init, variant)
    y_view = fused_causal_conv1d_update_decode(
        x_view,
        weight,
        cache_view,
        cache_indices,
        cache_mask,
        activation="silu",
        use_residual=True,
        track_mask=track_mask,
        track_indices=track_indices,
    )

    torch.testing.assert_close(y_view, y_ref, rtol=0, atol=0)
    torch.testing.assert_close(cache_view, cache_ref, rtol=0, atol=0)


@requires_nvidia_cuda
@pytest.mark.parametrize("variant", _STRIDE_VARIANTS)
def test_inkling_sconv_cuda_kernels_strided_views(variant):
    from sglang.kernels.ops.mamba.inkling_sconv import (
        causal_conv1d as cuda_causal_conv1d,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_causal_conv1d_update_decode as cuda_fused_decode,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_draft_extend_sconv_cache as cuda_draft_extend,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_gather_scatter_to_sconv_cache as cuda_gather_scatter,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        update_sconv_cache as cuda_update_cache,
    )

    torch.manual_seed(3)
    T, D, W, pool = 8, 128, 4, 16
    W1 = W - 1
    x_ref = torch.randn(T, D, dtype=torch.bfloat16, device="cuda")
    cache_init = torch.randn(pool, W1, D, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(D, W, dtype=torch.bfloat16, device="cuda")

    # 1. causal_conv1d (extend)
    safe_idx = torch.tensor([0, 1], dtype=torch.int64, device="cuda")
    cache_mask = torch.tensor([[[True]], [[False]]], dtype=torch.bool, device="cuda")
    cu = torch.tensor([0, 4, 8], dtype=torch.int64, device="cuda")
    si = torch.tensor([0, 0, 0, 0, 1, 1, 1, 1], dtype=torch.int32, device="cuda")
    y_ref = cuda_causal_conv1d(
        x_ref, weight, cache_init, cache_mask, safe_idx, cu, si, activation="silu"
    )
    y_view = cuda_causal_conv1d(
        _make_strided_x(x_ref, variant),
        weight,
        _make_strided_cache(cache_init, variant),
        cache_mask,
        safe_idx,
        cu,
        si,
        activation="silu",
    )
    torch.testing.assert_close(y_view, y_ref, rtol=0, atol=0)

    # 2. update_sconv_cache
    ci_upd = torch.tensor([0, 1, PAD_SLOT_ID], dtype=torch.int32, device="cuda")
    hs_upd = torch.tensor([True, False, True], dtype=torch.bool, device="cuda")
    qsl = torch.tensor([0, 2, 8, 8], dtype=torch.int32, device="cuda")
    cache_ref = cache_init.clone()
    cache_view = _make_strided_cache(cache_init, variant)
    cuda_update_cache(x_ref, cache_ref, ci_upd, hs_upd, qsl)
    cuda_update_cache(_make_strided_x(x_ref, variant), cache_view, ci_upd, hs_upd, qsl)
    torch.testing.assert_close(cache_view, cache_ref, rtol=0, atol=0)

    # 3. fused_gather_scatter_to_sconv_cache
    track_idx = torch.tensor(
        [[0, 1, 2], [3, 4, 5], [5, 6, 7]], dtype=torch.int32, device="cuda"
    )
    gs_mask = torch.tensor([True, False, True], dtype=torch.bool, device="cuda")
    dst = torch.tensor([2, 3, 4], dtype=torch.int64, device="cuda")
    cache_ref = cache_init.clone()
    cache_view = _make_strided_cache(cache_init, variant)
    cuda_gather_scatter(x_ref, cache_ref, track_idx, gs_mask, dst)
    cuda_gather_scatter(
        _make_strided_x(x_ref, variant), cache_view, track_idx, gs_mask, dst
    )
    torch.testing.assert_close(cache_view, cache_ref, rtol=0, atol=0)

    # 4. fused_draft_extend_sconv_cache
    ci_de = torch.tensor([0, 1], dtype=torch.int32, device="cuda")
    n_acc = torch.tensor([1, 3], dtype=torch.int32, device="cuda")
    crossed = torch.tensor([True, False], dtype=torch.bool, device="cuda")
    tstep = torch.tensor([2, 0], dtype=torch.int32, device="cuda")
    mti = torch.tensor([6, 7], dtype=torch.int64, device="cuda")
    cache_ref = cache_init.clone()
    cache_view = _make_strided_cache(cache_init, variant)
    cuda_draft_extend(
        x_ref,
        cache_ref,
        ci_de,
        n_acc,
        4,
        do_tracking=True,
        crossed=crossed,
        track_step=tstep,
        mamba_track_indices=mti,
    )
    cuda_draft_extend(
        _make_strided_x(x_ref, variant),
        cache_view,
        ci_de,
        n_acc,
        4,
        do_tracking=True,
        crossed=crossed,
        track_step=tstep,
        mamba_track_indices=mti,
    )
    torch.testing.assert_close(cache_view, cache_ref, rtol=0, atol=0)

    # 5. fused_causal_conv1d_update_decode with T=1 and odd row stride
    x1_ref = x_ref[:1].contiguous()
    x1_view = _make_strided_x(x1_ref, variant)
    ci1 = torch.tensor([2], dtype=torch.int32, device="cuda")
    cm1 = torch.tensor([True], dtype=torch.bool, device="cuda")
    cache_ref = cache_init.clone()
    cache_view = _make_strided_cache(cache_init, variant)
    y1_ref = cuda_fused_decode(
        x1_ref, weight, cache_ref, ci1, cm1, activation=None, use_residual=False
    )
    y1_view = cuda_fused_decode(
        x1_view, weight, cache_view, ci1, cm1, activation=None, use_residual=False
    )
    torch.testing.assert_close(y1_view, y1_ref, rtol=0, atol=0)
    torch.testing.assert_close(cache_view, cache_ref, rtol=0, atol=0)


@requires_nvidia_cuda
def test_inkling_sconv_cuda_empty_and_graph_replay():
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_causal_conv1d_update_decode as cuda_fused_decode,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_draft_extend_sconv_cache as cuda_draft_extend,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        fused_gather_scatter_to_sconv_cache as cuda_gather_scatter,
    )
    from sglang.kernels.ops.mamba.inkling_sconv import (
        update_sconv_cache as cuda_update_cache,
    )

    D, W, pool = 128, 4, 8
    W1 = W - 1
    cache = torch.zeros(pool, W1, D, dtype=torch.bfloat16, device="cuda")
    weight = torch.randn(D, W, dtype=torch.bfloat16, device="cuda")

    # Empty batch (T=0 / B=0) should be a clean no-op without CUDA launch errors.
    x_empty = torch.empty(0, D, dtype=torch.bfloat16, device="cuda")
    ci_empty = torch.empty(0, dtype=torch.int32, device="cuda")
    cm_empty = torch.empty(0, dtype=torch.bool, device="cuda")
    y_empty = cuda_fused_decode(x_empty, weight, cache, ci_empty, cm_empty)
    assert y_empty.shape == (0, D)
    cuda_update_cache(
        x_empty,
        cache,
        ci_empty,
        cm_empty,
        torch.zeros(1, dtype=torch.int32, device="cuda"),
    )
    cuda_gather_scatter(
        x_empty,
        cache,
        torch.empty(0, W1, dtype=torch.int32, device="cuda"),
        cm_empty,
        torch.empty(0, dtype=torch.int64, device="cuda"),
    )
    cuda_draft_extend(x_empty, cache, ci_empty, ci_empty, 4)

    # CUDA graph capture and replay on an unaligned strided view.
    torch.manual_seed(4)
    T = 4
    buf = torch.randn(T, D + 2, dtype=torch.bfloat16, device="cuda")
    x_unaligned = buf[:, 1 : D + 1]
    assert x_unaligned.data_ptr() % 4 == 2
    ci = torch.arange(T, dtype=torch.int32, device="cuda")
    cm = torch.ones(T, dtype=torch.bool, device="cuda")
    cache_init = torch.randn(pool, W1, D, dtype=torch.bfloat16, device="cuda")
    cache_eager = cache_init.clone()
    y_eager = cuda_fused_decode(
        x_unaligned, weight, cache_eager, ci, cm, activation="silu", use_residual=True
    )

    cache_graph = cache_init.clone()
    # Warm up JIT module before capture.
    cuda_fused_decode(
        x_unaligned,
        weight,
        cache_init.clone(),
        ci,
        cm,
        activation="silu",
        use_residual=True,
    )
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        y_graph = cuda_fused_decode(
            x_unaligned,
            weight,
            cache_graph,
            ci,
            cm,
            activation="silu",
            use_residual=True,
        )
    cache_graph.copy_(cache_init)
    g.replay()
    torch.cuda.synchronize()
    torch.testing.assert_close(y_graph, y_eager, rtol=0, atol=0)
    torch.testing.assert_close(cache_graph, cache_eager, rtol=0, atol=0)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-x"]))
