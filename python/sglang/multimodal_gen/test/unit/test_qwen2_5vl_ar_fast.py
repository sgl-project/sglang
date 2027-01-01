# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Hopper SM90 CUDA-graphed Qwen2.5-VL single-token AR decode."""

from __future__ import annotations

import socket

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen2_5_VLConfig as HFQwen2_5VLConfig

from sglang.kernels.arch import current_arch
from sglang.multimodal_gen.configs.models.encoders.qwen_image import Qwen2_5VLConfig
from sglang.multimodal_gen.runtime.distributed import (
    init_distributed_environment,
    initialize_model_parallel,
    model_parallel_is_initialized,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl import (
    Qwen2_5_VLForConditionalGeneration,
    _apply_repetition_penalty,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen2_5vl_ar_fast import (
    _RUNNER_CACHE,
    _can_use_fast_ar,
    _get_cuda_ext,
)
from sglang.multimodal_gen.runtime.models.encoders.qwen_vl_rope import (
    apply_qwen_vl_text_rope,
)
from sglang.multimodal_gen.runtime.platforms import current_platform
from sglang.multimodal_gen.runtime.server_args import (
    ServerArgs,
    get_global_server_args,
    set_global_server_args,
)
from sglang.srt.layers.layernorm import RMSNorm


def _requires_sm90_fa3() -> bool:
    if not current_platform.is_cuda() or not current_arch().is_sm(9, 0):
        return False
    try:
        import sgl_fa3

        return bool(sgl_fa3.is_fa3_supported())
    except Exception:
        return False


skip_no_sm90 = pytest.mark.skipif(
    not _requires_sm90_fa3(), reason="Requires Hopper SM90 CUDA GPU with sgl_fa3"
)


def _ensure_single_gpu_env() -> None:
    if not model_parallel_is_initialized():
        sock = socket.socket()
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
        sock.close()
        init_distributed_environment(
            world_size=1,
            rank=0,
            distributed_init_method=f"tcp://127.0.0.1:{port}",
            local_rank=0,
        )
        initialize_model_parallel(sequence_parallel_degree=1)
    try:
        get_global_server_args()
    except Exception:
        set_global_server_args(ServerArgs(model_path="dummy"))


def _build_mini_qwen2_5vl(
    *,
    num_layers: int = 2,
    hidden_size: int = 128,
    intermediate_size: int = 256,
    num_heads: int = 4,
    num_kv_heads: int = 2,
    vocab_size: int = 256,
    max_position_embeddings: int = 256,
    seed: int = 42,
) -> Qwen2_5_VLForConditionalGeneration:
    _ensure_single_gpu_env()
    hf_cfg = HFQwen2_5VLConfig(
        text_config={
            "vocab_size": vocab_size,
            "hidden_size": hidden_size,
            "intermediate_size": intermediate_size,
            "num_hidden_layers": num_layers,
            "num_attention_heads": num_heads,
            "num_key_value_heads": num_kv_heads,
            "hidden_act": "silu",
            "max_position_embeddings": max_position_embeddings,
            "rms_norm_eps": 1e-6,
            "use_sliding_window": False,
            "rope_theta": 1000000.0,
            "rope_scaling": {"type": "mrope", "mrope_section": [4, 6, 6]},
        },
    )
    hf_cfg.eos_token_id = [2, 3]
    hf_cfg.pad_token_id = 0
    hf_cfg._fsdp_shard_conditions = []
    cfg = Qwen2_5VLConfig()
    cfg.arch_config = hf_cfg
    cfg.enable_image_understanding = False
    cfg.honor_cache_free_padding_mask = True
    cfg.generation_config = {
        "do_sample": True,
        "temperature": 0.1,
        "top_k": 1,
        "top_p": 0.001,
        "repetition_penalty": 1.05,
        "eos_token_id": [2, 3],
        "pad_token_id": 0,
    }
    gen = torch.Generator(device="cuda").manual_seed(seed)
    prev_dtype = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.bfloat16)
        with torch.device("cuda"):
            model = Qwen2_5_VLForConditionalGeneration(cfg).eval()
    finally:
        torch.set_default_dtype(prev_dtype)

    with torch.no_grad():
        for name, param in model.named_parameters():
            if "norm" in name:
                param.fill_(1.0)
                param.add_(
                    torch.randn(
                        param.shape,
                        generator=gen,
                        device=param.device,
                        dtype=param.dtype,
                    )
                    * 0.05
                )
            else:
                param.copy_(
                    torch.randn(
                        param.shape,
                        generator=gen,
                        device=param.device,
                        dtype=param.dtype,
                    )
                    * 0.04
                )
    return model


@skip_no_sm90
def test_cuda_kernels_accuracy_and_tie_breaking():
    device = torch.device("cuda")
    ext = _get_cuda_ext(device)
    assert ext is not None

    torch.manual_seed(0)
    H, inter_dim, Hq, Hkv, D, V = 3584, 512, 4, 2, 128, 1024
    x = torch.randn(H, device=device, dtype=torch.bfloat16)
    W = torch.randn(256, H, device=device, dtype=torch.bfloat16) * 0.02
    b = torch.randn(256, device=device, dtype=torch.bfloat16) * 0.02
    y = torch.empty(256, device=device, dtype=torch.bfloat16)
    ext.bf16_gemv_out(x, W, b, y)
    ref = (x.float() @ W.float().t() + b.float()).to(torch.bfloat16)
    assert (y.float() - ref.float()).abs().max().item() <= 0.02

    # FP32 output GEMV (lm_head)
    y_f32 = torch.empty(256, device=device, dtype=torch.float32)
    ext.bf16_gemv_f32out(x, W, None, y_f32)
    ref_f32 = x.float() @ W.float().t()
    assert (y_f32 - ref_f32).abs().max().item() < 1e-4

    # Zero-copy 3-pointer QKV GEMV with bias
    Wq = torch.randn(Hq * D, H, device=device, dtype=torch.bfloat16) * 0.02
    bq = torch.randn(Hq * D, device=device, dtype=torch.bfloat16) * 0.02
    Wk = torch.randn(Hkv * D, H, device=device, dtype=torch.bfloat16) * 0.02
    bk = torch.randn(Hkv * D, device=device, dtype=torch.bfloat16) * 0.02
    Wv = torch.randn(Hkv * D, H, device=device, dtype=torch.bfloat16) * 0.02
    bv = torch.randn(Hkv * D, device=device, dtype=torch.bfloat16) * 0.02
    qkv = torch.empty((Hq + 2 * Hkv) * D, device=device, dtype=torch.bfloat16)
    ext.bf16_qkv_gemv_out(x, Wq, bq, Wk, bk, Wv, bv, qkv)
    qkv_ref = torch.cat(
        [
            x.float() @ Wq.float().t() + bq.float(),
            x.float() @ Wk.float().t() + bk.float(),
            x.float() @ Wv.float().t() + bv.float(),
        ]
    ).to(torch.bfloat16)
    assert (qkv.float() - qkv_ref.float()).abs().max().item() <= 0.02

    # Zero-copy 2-pointer dual gate/up + SwiGLU
    Wg = torch.randn(inter_dim, H, device=device, dtype=torch.bfloat16) * 0.02
    Wu = torch.randn(inter_dim, H, device=device, dtype=torch.bfloat16) * 0.02
    act = torch.empty(inter_dim, device=device, dtype=torch.bfloat16)
    ext.bf16_dual_gate_up_swiglu_out(x, Wg, Wu, act)
    act_ref = (F.silu(x.float() @ Wg.float().t()) * (x.float() @ Wu.float().t())).to(
        torch.bfloat16
    )
    assert (act.float() - act_ref.float()).abs().max().item() <= 0.02

    # Fused embed + RMSNorm and fused add + RMSNorm vs RMSNorm(cast_x_before_out_mul=True)
    emb_w = torch.randn(32, H, device=device, dtype=torch.bfloat16)
    norm = RMSNorm(H, eps=1e-6, cast_x_before_out_mul=True, force_native=True).to(
        device=device, dtype=torch.bfloat16
    )
    norm.weight.data.uniform_(0.5, 1.5)
    tok = torch.tensor([7], device=device, dtype=torch.int64)
    res_out = torch.empty(H, device=device, dtype=torch.bfloat16)
    x_out = torch.empty(H, device=device, dtype=torch.bfloat16)
    ext.fused_embed_rmsnorm(tok, emb_w, norm.weight, res_out, x_out, 1e-6)
    assert torch.equal(res_out, emb_w[7])
    ref_norm = norm(emb_w[7:8]).squeeze(0)
    assert (x_out.float() - ref_norm.float()).abs().max().item() <= 0.02

    delta = torch.randn(H, device=device, dtype=torch.bfloat16) * 0.1
    res_copy = res_out.clone()
    ext.fused_add_rmsnorm(delta, res_out, norm.weight, x_out, 1e-6)
    ref_res = (res_copy + delta).to(torch.bfloat16)
    assert torch.equal(res_out, ref_res)
    ref_norm2 = norm(ref_res.unsqueeze(0)).squeeze(0)
    assert (x_out.float() - ref_norm2.float()).abs().max().item() <= 0.02

    # Fused NeoX RoPE + KV write vs apply_qwen_vl_text_rope
    model = _build_mini_qwen2_5vl(hidden_size=128, num_heads=4, num_kv_heads=2)
    rot = model.model.language_model.layers[0].self_attn.rotary_emb
    cs_f32 = rot.cos_sin_cache.to(device=device, dtype=torch.float32).contiguous()
    h_dim = 32
    qkv_s = torch.randn((4 + 4) * h_dim, device=device, dtype=torch.bfloat16)
    q_o = torch.empty((1, 1, 4, h_dim), device=device, dtype=torch.bfloat16)
    kc = torch.zeros((1, 16, 2, h_dim), device=device, dtype=torch.bfloat16)
    vc = torch.zeros((1, 16, 2, h_dim), device=device, dtype=torch.bfloat16)
    rpos = torch.tensor([11], device=device, dtype=torch.int32)
    cpos = torch.tensor([5], device=device, dtype=torch.int32)
    ext.fused_neox_rope_kv_write(qkv_s, cs_f32, rpos, cpos, q_o, kc, vc, 4, 2, h_dim)
    pos_3d = torch.full((3, 1, 1), 11, device=device, dtype=torch.long)
    q_ref_in = qkv_s[: 4 * h_dim].view(1, 1, 4, h_dim).transpose(1, 2)
    k_ref_in = qkv_s[4 * h_dim : 6 * h_dim].view(1, 1, 2, h_dim).transpose(1, 2)
    v_ref_in = qkv_s[6 * h_dim :].view(1, 1, 2, h_dim)
    q_ref, k_ref = apply_qwen_vl_text_rope(rot, pos_3d, q_ref_in, k_ref_in)
    assert (q_o.float() - q_ref.transpose(1, 2).float()).abs().max().item() <= 0.02
    assert (
        kc[:, 5:6].float() - k_ref.transpose(1, 2).float()
    ).abs().max().item() <= 0.02
    assert torch.equal(vc[:, 5:6], v_ref_in)

    # Fused repetition penalty + exact tie-breaking argmax + duplicate prompt tokens
    logits = torch.full((V,), -5.0, device=device, dtype=torch.float32)
    logits[100] = 3.0
    logits[200] = 2.95
    logits[300] = 2.95  # tie with 200 -> 200 must win!
    prompt = torch.tensor([[100, 100, 100]], device=device, dtype=torch.long)
    seen = torch.zeros(V, device=device, dtype=torch.uint8)
    seen.scatter_(0, prompt[0], 1)
    pen = torch.tensor([1.05], device=device, dtype=torch.float32)
    bvals = torch.empty(256, device=device, dtype=torch.float32)
    bidxs = torch.empty(256, device=device, dtype=torch.int32)
    cur_tok = torch.zeros(1, device=device, dtype=torch.int64)
    out_ids = torch.zeros(8, device=device, dtype=torch.int64)
    step = torch.zeros(1, device=device, dtype=torch.int32)
    cp = torch.tensor([2], device=device, dtype=torch.int32)
    rp = torch.tensor([2], device=device, dtype=torch.int32)
    sl = torch.tensor([3], device=device, dtype=torch.int32)
    eos_t = torch.tensor([200, 0], device=device, dtype=torch.int32)
    n_eos = torch.tensor([1], device=device, dtype=torch.int32)
    eos_step = torch.tensor([-1], device=device, dtype=torch.int32)
    ext.fused_rep_penalty_argmax_advance(
        logits,
        seen,
        pen,
        bvals,
        bidxs,
        cur_tok,
        out_ids,
        step,
        cp,
        rp,
        sl,
        eos_t,
        n_eos,
        eos_step,
    )
    ref_pen = _apply_repetition_penalty(logits.unsqueeze(0), prompt, 1.05)
    expected_tok = int(torch.argmax(ref_pen, dim=-1).item())
    assert expected_tok == 200
    assert int(cur_tok.item()) == 200
    assert int(out_ids[0].item()) == 200
    assert int(seen[200].item()) == 1
    assert int(step.item()) == 1
    assert int(cp.item()) == 3
    assert int(rp.item()) == 3
    assert int(sl.item()) == 4
    assert int(eos_step.item()) == 0


@skip_no_sm90
def test_mini_qwen2_5vl_fast_ar_matches_eager_and_respects_guards():
    model = _build_mini_qwen2_5vl()
    input_ids = torch.tensor(
        [[10, 20, 30, 40, 20, 50]], device="cuda", dtype=torch.long
    )

    # Exact baseline
    model._active_request_quality = "exact"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_exact = model.generate(input_ids, max_new_tokens=16)

    # Fast lossless path
    model._active_request_quality = "lossless"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_fast1 = model.generate(input_ids, max_new_tokens=16)
        out_fast2 = model.generate(input_ids, max_new_tokens=16)

    assert model in _RUNNER_CACHE
    assert torch.equal(out_fast1, out_exact)
    assert torch.equal(out_fast1, out_fast2)

    # max_new_tokens == 1
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_one_fast = model.generate(input_ids, max_new_tokens=1)
    model._active_request_quality = "exact"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_one_exact = model.generate(input_ids, max_new_tokens=1)
    assert torch.equal(out_one_fast, out_one_exact)

    # Request-order determinism across different prompts
    input_b = torch.tensor([[5, 15, 25, 35]], device="cuda", dtype=torch.long)
    model._active_request_quality = "lossless"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_b1 = model.generate(input_b, max_new_tokens=12)
        out_a_again = model.generate(input_ids, max_new_tokens=16)
        out_b2 = model.generate(input_b, max_new_tokens=12)
    assert torch.equal(out_a_again, out_fast1)
    assert torch.equal(out_b1, out_b2)

    # Weight mutation invalidates graph and stays accurate
    with torch.no_grad():
        model.lm_head.weight[77].fill_(5.0)
    model._active_request_quality = "exact"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_mut_exact = model.generate(input_ids, max_new_tokens=4)
    model._active_request_quality = "lossless"
    with set_forward_context(current_timestep=0, attn_metadata=None):
        out_mut_fast = model.generate(input_ids, max_new_tokens=4)
    assert torch.equal(out_mut_fast, out_mut_exact)

    # Guard checks: quality="exact", non-greedy sampling, B>1, padding, hooks, training
    assert not _can_use_fast_ar(
        model, input_ids, None, 8, False, 0, [2], quality="exact"
    )
    assert not _can_use_fast_ar(
        model, input_ids, None, 8, True, 50, [2], quality="lossless"
    )
    assert not _can_use_fast_ar(
        model, input_ids.repeat(2, 1), None, 8, False, 0, [2], quality="lossless"
    )
    pad_mask = torch.tensor([[0, 1, 1, 1, 1, 1]], device="cuda", dtype=torch.long)
    assert not _can_use_fast_ar(
        model, input_ids, pad_mask, 8, False, 0, [2], quality="lossless"
    )

    hook_called = []
    handle = model.model.language_model.layers[
        0
    ].self_attn.q_proj.register_forward_hook(lambda *_a: hook_called.append(True))
    try:
        assert not _can_use_fast_ar(
            model, input_ids, None, 8, False, 0, [2], quality="lossless"
        )
        with set_forward_context(current_timestep=0, attn_metadata=None):
            model.generate(input_ids, max_new_tokens=2)
        assert len(hook_called) > 0
    finally:
        handle.remove()

    model.train()
    try:
        assert not _can_use_fast_ar(
            model, input_ids, None, 8, False, 0, [2], quality="lossless"
        )
    finally:
        model.eval()
