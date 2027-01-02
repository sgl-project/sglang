"""Inkling2's extend short convolution on ROCm: the ROCm tiles of
_sconv_prefill_kernel and the row kernel, which ROCm extend picks between by batch
size, bitwise, with the residual epilogue, and Inkling2DecoderLayer's use of that
epilogue. CUDA's tiles: test_inkling2_sconv_tiled.py."""

from types import SimpleNamespace

import pytest
import torch
import triton

from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.inkling2_sconv import (
    LENS,
    WIDTHS,
    W,
    bits_equal,
    check_against_row_kernel,
    check_residual_update,
    convolutions,
    problem,
    row_kernel,
)

# backend-specific: ROCm extend's kernel choice and the layer's fused residual update
register_amd_ci(est_time=20, suite="base-b-test-1-gpu-small-amd-mi35x")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is None,
    reason="Requires a ROCm GPU",
)

# Above any extend batch: short_convolution's ROCm extend then runs the row kernel.
ROW_KERNEL = 1 << 62


@pytest.fixture(autouse=True)
def _no_grad():
    with torch.no_grad():
        yield


@pytest.mark.parametrize("lens", LENS)
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
@pytest.mark.parametrize("d, dynamic", WIDTHS)
def test_rocm_tiles_match_row_kernel(monkeypatch, lens, dtype, d, dynamic):
    """short_convolution's extend path on the ROCm tiles (16-row, cache reads skipped
    per tile) is bitwise the row kernel, with and without cached states, and its
    residual epilogue bitwise residual_add and attention + conv; forced onto the row
    kernel, it gives the same bits (ROCm extend picks either by batch size)."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    if dynamic and dtype == torch.float32:
        pytest.skip("dynamic convolutions take BF16 inputs")
    monkeypatch.setattr(sconv, "ROCM_PREFILL_MIN_PROGRAMS", 0)
    tiled, inputs = check_against_row_kernel(sconv, lens, dtype, d, dynamic)
    monkeypatch.setattr(sconv, "ROCM_PREFILL_MIN_PROGRAMS", ROW_KERNEL)
    assert all(map(bits_equal, convolutions(sconv, *inputs), tiled))


@pytest.mark.parametrize(
    "d, rows, tiled",
    # Row-kernel programs: rows x ceil(d / 256), against ROCM_PREFILL_MIN_PROGRAMS.
    [(128, 4095, False), (128, 4096, True), (4608, 227, False), (4608, 228, True)],
)
def test_rocm_default_dispatch(monkeypatch, d, rows, tiled):
    """ROCm extend's own dispatch runs the tiled kernel from 4096 row-kernel programs
    (the measured crossover) and the row kernel below, with the same results."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    assert sconv.ROCM_PREFILL_MIN_PROGRAMS == 4096
    assert (rows * triton.cdiv(d, 256) >= 4096) == tiled
    launches = []
    prefill = sconv._sconv_prefill
    monkeypatch.setattr(
        sconv,
        "_sconv_prefill",
        lambda *args, **kwargs: launches.append(1) or prefill(*args, **kwargs),
    )
    check_against_row_kernel(sconv, (rows,), torch.bfloat16, d, False)
    assert len(launches) == (3 if tiled else 0)


@pytest.mark.parametrize("min_programs", [0, ROW_KERNEL], ids=["tiled", "row"])
@pytest.mark.parametrize("dynamic", [False, True], ids=["static", "dynamic"])
def test_signed_zero_residual_update(monkeypatch, dynamic, min_programs):
    """-0.0 through the residual epilogue, with -0.0 attention and partial on one
    channel, is bitwise residual_add and attention + conv on either kernel. The static
    channel has zero weights (its conv is its scaled input); the dynamic one has
    -0.0 inputs and conv state and positive weights, so its conv is -0.0 and
    attention + conv must stay -0.0, which a sum started from +0.0 would lose."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv

    monkeypatch.setattr(sconv, "ROCM_PREFILL_MIN_PROGRAMS", min_programs)
    d, channel = (128, 5) if dynamic else (4608, 1000)
    x, weight, dyn, cache, meta = problem((40, 7, 30), d, torch.bfloat16, dynamic)
    attention = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    partial = torch.randn(x.shape, device="cuda")
    attention[:, channel] = partial[:, channel] = -0.0
    if dynamic:
        weight.abs_().add_(1)
        dyn.abs_()
        x[:, channel] = cache[:, :, channel] = -0.0
    else:
        weight[channel] = 0
    got, fused, boundary = convolutions(
        sconv, x, weight, cache, meta, dyn, attention, partial
    )
    want = row_kernel(x, weight, cache, meta, dyn)
    assert bits_equal(got, want)
    check_residual_update(fused, boundary, attention, partial, want)
    if dynamic:
        assert torch.signbit(boundary[:, channel].float()).any()


@pytest.mark.parametrize("min_programs", [0, ROW_KERNEL], ids=["tiled", "row"])
@pytest.mark.parametrize("layer", [2, 3], ids=["block_boundary", "inside_block"])
def test_sconv_residual_finalizes_like_finalize_layer(monkeypatch, layer, min_programs):
    """Inkling2AttnResState.finalize_layer_with over short_convolution's residual
    epilogue (given the partial it passes, or None) leaves the state bitwise where
    finalize_layer over the plain convolution does, at a block boundary and inside one,
    on either ROCm extend kernel."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv
    from sglang.srt.models.inkling_common.inkling2_attn_res import (
        Inkling2AttnRes,
        Inkling2AttnResState,
    )

    monkeypatch.setattr(sconv, "ROCM_PREFILL_MIN_PROGRAMS", min_programs)
    d = 256
    x, weight, _, cache, meta = problem((5, 3000, 40), d, torch.bfloat16, False)
    attention = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    attn_res = Inkling2AttnRes(4, d, 2, local_layer_ids=list(range(4))).cuda()
    assert attn_res.is_block_boundary(layer) == (layer == 2)
    start = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    states = [
        Inkling2AttnResState(attn_res=attn_res, partial=start.clone(), blocks=[])
        for _ in range(2)
    ]
    states[0].finalize_layer(
        layer, attention, sconv.short_convolution(x, weight, cache, meta)
    )
    states[1].finalize_layer_with(
        layer,
        lambda partial: sconv.short_convolution(
            x, weight, cache, meta, attention=attention, partial=partial
        ),
    )
    want, got = states
    assert len(got.blocks) == len(want.blocks)
    assert all(map(bits_equal, got.blocks, want.blocks))
    assert bits_equal(got.partial, want.partial)


class _AllRowsMoE:
    """Inkling2MoE as Inkling2DecoderLayer._forward calls it, every row local: returns
    out, the MLP convolution's input."""

    def __init__(self, out):
        self.out = out

    def local_input_rows(self, tokens, combine):
        return None

    def __call__(self, mlp_input, forward_batch, combine, total_tokens):
        return self.out


def _mlp_sconv(layer_id, weight, cache, meta, window):
    """Inkling2's ShortConvolution, its conv state (attention backend) stubbed with
    the backend's own metadata: no tracking, and verify windows at batch positions
    (verify_scratch_rows None), which is how window is laid out."""
    from sglang.srt.layers.attention.linear.inkling_sconv_backend import (
        InklingShortConvMetadata,
    )
    from sglang.srt.models.inkling_common.inkling2_sconv import ShortConvolution
    from sglang.srt.models.inkling_common.sconv import SconvType

    d = weight.shape[0]
    conv = ShortConvolution(
        d, W, SconvType.MLP, layer_id=layer_id, tp_rank=0, tp_size=1
    )
    conv.weight.data = weight.view(d, 1, W)
    conv._conv_state = lambda forward_batch: InklingShortConvMetadata(
        precomputed=meta,
        cache_indices=meta["safe_idx"],
        has_initial_state=meta["cache_mask"].view(-1),
        query_start_loc=meta["cu"],
        track_conv_indices=None,
        track_cache_indices=None,
        verify_scratch_rows=None,
    )
    conv._sconv_cache = lambda: cache
    conv._intermediate_window = lambda: window
    return conv


def _decoder_layer(
    monkeypatch, layer_id, attention, conv_input, mlp_sconv, sconv_residual
):
    """Inkling2DecoderLayer built by its constructor with all but mlp_sconv stubbed:
    the attention (and its convolution) returns attention and the MoE conv_input. No
    routed epilogue (ROCm deterministic inference), so MTP verify reaches the MLP
    convolution too."""
    from sglang.srt.configs.inkling2 import Inkling2ModelConfig
    from sglang.srt.models import inkling2
    from sglang.srt.models.inkling_common.sconv import SconvType

    convs = {
        SconvType.ATTN: lambda hidden, positions, forward_batch: hidden,
        SconvType.MLP: mlp_sconv,
    }
    monkeypatch.setattr(
        inkling2, "ShortConvolution", lambda d, w, sconv_type, **_: convs[sconv_type]
    )
    monkeypatch.setattr(
        inkling2,
        "Inkling2Attention",
        lambda *_, **__: (
            lambda attn_input, positions, forward_batch, pass_idx: attn_input
        ),
    )
    monkeypatch.setattr(
        inkling2, "Inkling2MoE", lambda *_, **__: _AllRowsMoE(conv_input)
    )
    deterministic = SimpleNamespace(enable_deterministic_inference=True)
    monkeypatch.setattr(
        inkling2, "get_exec", lambda: SimpleNamespace(deterministic=deterministic)
    )
    config = Inkling2ModelConfig(
        hidden_size=mlp_sconv.weight.shape[0],
        num_hidden_layers=4,
        n_layers_per_attn_res_block=2,
        sconv_kernel_size=W,
    )
    layer = inkling2.Inkling2DecoderLayer(config, layer_id, None, prefix="")
    assert layer.fused_norms and not layer.routed_epilogue and layer.sconv_residual
    # The norms are stubbed out below rather than run through the fused ROCm ones.
    layer.fused_norms = False
    layer.sconv_residual = sconv_residual
    layer._attention_input_sm120 = lambda state, messages: (attention, None)
    layer._mlp_input_sm120 = lambda state, attention, messages, mlp_msg: conv_input
    return layer


@pytest.mark.parametrize("min_programs", [0, ROW_KERNEL], ids=["tiled", "row"])
@pytest.mark.parametrize("mode", ["EXTEND", "TARGET_VERIFY"])
@pytest.mark.parametrize("layer", [2, 3], ids=["block_boundary", "inside_block"])
def test_decoder_layer_sconv_residual(monkeypatch, layer, mode, min_programs):
    """Inkling2DecoderLayer._forward with sconv_residual (ROCm), through
    ShortConvolution.forward, leaves the attention-residual state and the conv state
    bitwise where the unfused layer does: on extend the MLP convolution applies the
    residual update on either kernel, at a block boundary (no partial) and inside a
    block; MTP verify (window, no epilogue) keeps the plain convolution."""
    from sglang.kernels.ops.mamba import inkling2_sconv as sconv
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.models.inkling_common.inkling2_attn_res import (
        Inkling2AttnRes,
        Inkling2AttnResState,
    )

    monkeypatch.setattr(sconv, "ROCM_PREFILL_MIN_PROGRAMS", min_programs)
    d, verify = 256, mode == "TARGET_VERIFY"
    lens = (4, 4, 4) if verify else (5, 3000, 40)
    x, weight, _, cache, meta = problem(lens, d, torch.bfloat16, False)
    window = torch.randn(len(lens), lens[0], W - 1, d, device="cuda").bfloat16()
    attention = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    start = torch.randn(x.shape, device="cuda", dtype=torch.bfloat16)
    attn_res = Inkling2AttnRes(4, d, 2, local_layer_ids=list(range(4))).cuda()
    forward_batch = SimpleNamespace(
        forward_mode=ForwardMode[mode], mamba_track_mask=None
    )
    runs = []
    for sconv_residual in (False, True):
        conv_state = (cache.clone(), window.clone())
        conv = _mlp_sconv(layer, weight.bfloat16(), conv_state[0], meta, conv_state[1])
        assert conv.extend_residual
        state = Inkling2AttnResState(
            attn_res=attn_res, partial=start.clone(), blocks=[]
        )
        layer_module = _decoder_layer(
            monkeypatch, layer, attention, x, conv, sconv_residual
        )
        layer_module._forward(state, None, forward_batch, 0, None)
        runs.append((state, conv_state))
    (want, want_conv_state), (got, got_conv_state) = runs
    assert len(got.blocks) == len(want.blocks) == (layer == 2)
    assert all(map(bits_equal, got.blocks, want.blocks))
    assert bits_equal(got.partial, want.partial)
    assert all(map(bits_equal, got_conv_state, want_conv_state))


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v", "-s"]))
