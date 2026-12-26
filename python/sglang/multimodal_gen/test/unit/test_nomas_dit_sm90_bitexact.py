# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Nomas DiT bit-exact QKV norm+RoPE+pack, Hopper FA3 BCG, and SP>=2 QKV packing."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.kernels.ops.diffusion import (
    can_use_nomas_img_qk_norm_rope_bitexact,
    can_use_nomas_qkv_norm_rope_pack_bitexact,
    can_use_nomas_txt_qk_norm_bitexact,
    nomas_img_qk_norm_rope_bitexact,
    nomas_qkv_norm_rope_pack_bitexact,
    nomas_txt_qk_norm_bitexact,
)
from sglang.multimodal_gen.configs.models.dits.nomas import (
    NomasArchConfig,
    NomasConfig,
)
from sglang.multimodal_gen.runtime.models.dits.nomas import NomasTransformer3DModel
from sglang.multimodal_gen.runtime.models.dits.nomas_layers import (
    ParallelInfo,
    RMSNorm,
    get_nd_rotary_pos_embed,
    rms_norm_rotate,
    ulysses_input_qkv,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.denoise_loop import (
    NomasSegmentCondition,
)
from sglang.multimodal_gen.runtime.pipelines_core.stages.model_specific_stages.nomas.stages import (
    NomasDenoisingStage,
)
from sglang.multimodal_gen.runtime.platforms import current_platform


@pytest.mark.skipif(
    not torch.cuda.is_available() or torch.version.hip is not None,
    reason="Requires NVIDIA CUDA",
)
@pytest.mark.parametrize("heads", [1, 2, 4, 8, 16])
@pytest.mark.parametrize("v_tok,t_tok", [(32, 32), (110, 64), (2200, 256)])
@torch.inference_mode()
def test_nomas_qkv_norm_rope_pack_bitexact(heads, v_tok, t_tok):
    device = torch.device("cuda")
    torch.manual_seed(17 + heads + v_tok)
    qi = torch.randn(1, v_tok, heads, 128, device=device, dtype=torch.bfloat16)
    ki = torch.randn(1, v_tok, heads, 128, device=device, dtype=torch.bfloat16)
    vi = torch.randn(1, v_tok, heads, 128, device=device, dtype=torch.bfloat16)
    qt = torch.randn(1, t_tok, heads, 128, device=device, dtype=torch.bfloat16)
    kt = torch.randn(1, t_tok, heads, 128, device=device, dtype=torch.bfloat16)
    vt = torch.randn(1, t_tok, heads, 128, device=device, dtype=torch.bfloat16)
    qni, kni, qnt, knt = [
        RMSNorm(128).to(device=device, dtype=torch.bfloat16) for _ in range(4)
    ]
    for m in (qni, kni, qnt, knt):
        m.weight.data.normal_(1.0, 0.25)
    rope = get_nd_rotary_pos_embed(
        (16, 56, 56), (0, 0, 0), (1, 1, v_tok), 256.0, device=device
    )
    cos, sin = rope

    assert can_use_nomas_qkv_norm_rope_pack_bitexact(
        qi, ki, vi, qt, kt, vt, qni.weight, kni.weight, qnt.weight, knt.weight, cos, sin
    )
    with torch.autocast("cuda", dtype=torch.bfloat16):
        q1_ref = rms_norm_rotate(qni, qi, rope, vi.dtype)
        k1_ref = rms_norm_rotate(kni, ki, rope, vi.dtype)
        q2_ref = qnt(qt).to(vt)
        k2_ref = knt(kt).to(vt)
        q_ref = torch.cat((q1_ref, q2_ref), 1)
        k_ref = torch.cat((k1_ref, k2_ref), 1)
        v_ref = torch.cat((vi, vt), 1)

    q_out, k_out, v_out = nomas_qkv_norm_rope_pack_bitexact(
        qi, ki, vi, qt, kt, vt, qni.weight, kni.weight, qnt.weight, knt.weight, cos, sin
    )
    assert torch.equal(q_out, q_ref)
    assert torch.equal(k_out, k_ref)
    assert torch.equal(v_out, v_ref)

    # Also verify SP>1 split helpers are bit-exact
    assert can_use_nomas_img_qk_norm_rope_bitexact(
        qi, ki, qni.weight, kni.weight, cos, sin
    )
    assert can_use_nomas_txt_qk_norm_bitexact(qt, kt, qnt.weight, knt.weight)
    qi_out, ki_out = nomas_img_qk_norm_rope_bitexact(
        qi, ki, qni.weight, kni.weight, cos, sin
    )
    qt_out, kt_out = nomas_txt_qk_norm_bitexact(qt, kt, qnt.weight, knt.weight)
    assert torch.equal(qi_out, q1_ref)
    assert torch.equal(ki_out, k1_ref)
    assert torch.equal(qt_out, q2_ref)
    assert torch.equal(kt_out, k2_ref)


def test_nomas_qkv_pack_guards_reject_invalid():
    q = torch.randn(1, 32, 4, 64, dtype=torch.bfloat16)
    w = torch.ones(64, dtype=torch.bfloat16)
    c = torch.ones(32, 64, dtype=torch.float32)
    assert not can_use_nomas_qkv_norm_rope_pack_bitexact(
        q, q, q, q, q, q, w, w, w, w, c, c
    )
    assert not can_use_nomas_img_qk_norm_rope_bitexact(q, q, w, w, c, c)
    assert not can_use_nomas_txt_qk_norm_bitexact(q, q, w, w)


@torch.inference_mode()
def test_ulysses_input_qkv_uses_packed_exchange_for_sp4():
    info = ParallelInfo(tp_size=1, sp_size=4, sp_rank=0)
    q = torch.zeros(1, 8, 16, 128)
    k = torch.zeros_like(q)
    v = torch.zeros_like(q)
    sentinel = (object(), object(), object())
    with patch(
        "sglang.multimodal_gen.runtime.models.dits.nomas_layers._usp_input_all_to_all_qkv",
        return_value=sentinel,
    ) as packed_mock:
        out = ulysses_input_qkv(q, k, v, info)
    assert out is sentinel
    packed_mock.assert_called_once_with(q, k, v)


def test_offline_graph_predict_accepts_fa3_backend():
    captured_calls = []

    class _FakeRunner:
        def predict(self, *args, **kwargs):
            captured_calls.append((args, kwargs))

    runner = _FakeRunner()
    model = SimpleNamespace(
        quant_config=None,
        attention_backend="fa3",
        offline_graph=lambda warmup: runner,
    )
    server_args = SimpleNamespace(
        enable_breakable_cuda_graph=True,
        warmup_mode="server",
        enable_torch_compile=False,
        lora_path=None,
        num_gpus=1,
        explicit_residency_mode=lambda name: "resident",
    )
    batch = SimpleNamespace(
        sampling_params=SimpleNamespace(enable_cache_dit=False, quality="lossless"),
        latents=SimpleNamespace(is_cuda=True, dtype=torch.bfloat16),
        norm_extrinsics=None,
        is_warmup=True,
    )
    cache = SimpleNamespace(capacity=0)

    with patch("torch.version.hip", None):
        fn = NomasDenoisingStage._offline_graph_predict(
            batch, server_args, model, cache
        )
    assert fn is not None

    # Unsupported backend (e.g., sdpa) stays rejected.
    model.attention_backend = "sdpa"
    with patch("torch.version.hip", None):
        assert (
            NomasDenoisingStage._offline_graph_predict(batch, server_args, model, cache)
            is None
        )


@pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.version.hip is not None
    or not current_platform.is_hopper(),
    reason="Requires Hopper SM90 CUDA for FA3 BCG capture",
)
@pytest.mark.usefixtures("single_process_model_parallel")
@torch.inference_mode()
def test_nomas_fa3_offline_graph_bitexact_with_and_without_history():
    device = torch.device("cuda")
    torch.manual_seed(7)
    cfg = NomasConfig(
        arch_config=NomasArchConfig(
            hidden_size=512,
            num_attention_heads=4,
            num_layers=2,
            text_states_dim=128,
        )
    )
    model = (
        NomasTransformer3DModel(cfg, attention_backend="fa3")
        .to(device=device, dtype=torch.bfloat16)
        .eval()
        .requires_grad_(False)
    )
    for param in model.parameters():
        param.normal_(0.0, 0.02)
    model.post_load_weights()

    lat = torch.randn(1, 32, 2, 4, 4, device=device, dtype=torch.bfloat16)
    ts = torch.tensor([500.0], device=device, dtype=torch.float32)
    enc = torch.randn(1, 32, 128, device=device, dtype=torch.bfloat16)
    tmask = torch.zeros(1, 32, device=device, dtype=torch.bool)
    tmask[0, :16] = True
    cond = NomasSegmentCondition(enc, tmask)

    cache0 = model.allocate_cache(64)
    ctx0 = model.prepare_segment_context(lat, tmask, cache=cache0)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref0, entries0 = model.predict(
            lat, ts, enc, tmask, cache=cache0, _context=ctx0, collect_cache=True
        )
        runner = model.offline_graph(warmup=True)
        warm0 = runner.predict(lat, ts, cond, ctx0, warmup=True, cache=cache0)
        rep0 = runner.predict(lat, ts, cond, ctx0, warmup=False, cache=cache0)
    assert torch.equal(warm0, ref0)
    assert torch.equal(rep0, ref0)

    # Populate KV history and verify the SAME captured graph replays bit-exactly with history!
    cache1 = model.allocate_cache(128)
    for layer_dst, entry in zip(cache1.layers, entries0, strict=True):
        n = entry["k"].shape[1]
        layer_dst["k"][:, :n].copy_(entry["k"])
        layer_dst["v"][:, :n].copy_(entry["v"])
    cache1.visible[:, :n] = True
    cache1.valid_length = n
    cache1.frame_offset = 2
    ctx1 = model.prepare_segment_context(lat, tmask, cache=cache1)

    with torch.autocast("cuda", dtype=torch.bfloat16):
        ref1, _ = model.predict(lat, ts, enc, tmask, cache=cache1, _context=ctx1)
        rep1 = runner.predict(lat, ts, cond, ctx1, warmup=False, cache=cache1)
    assert torch.equal(rep1, ref1)
    assert not torch.equal(rep1, rep0)
    model.release_cuda_graphs()
