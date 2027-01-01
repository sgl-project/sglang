# SPDX-License-Identifier: Apache-2.0
"""Unit tests for Ministral-3 PE SM90 FA3 + CUDA Graph decode acceleration."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
from transformers import Ministral3Config

import sglang.multimodal_gen.runtime.layers.attention.selector as attn_selector
from sglang.multimodal_gen.runtime.loader.component_loaders.pe_loader import (
    PEModelWrapper,
    _can_use_ministral3_cuda_graph,
    _Ministral3CUDAGraphDecoder,
    _sample_next_token,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context
from sglang.multimodal_gen.runtime.models.encoders.mistral_3 import (
    Ministral3ForCausalLM,
)

requires_sm90 = pytest.mark.skipif(
    torch.version.hip is not None
    or not torch.cuda.is_available()
    or torch.cuda.get_device_capability()[0] != 9,
    reason="Requires Hopper SM90 CUDA GPU (sgl_fa3)",
)


def _mock_server_args():
    return SimpleNamespace(
        attention_backend=None,
        enable_attention_backend_autotune=False,
        attention_backend_config={},
        component_attention_backends={},
        component_attention_backend_roles={},
    )


def _build_tiny_ministral3(device: torch.device) -> Ministral3ForCausalLM:
    cfg = Ministral3Config(
        vocab_size=256,
        hidden_size=256,
        intermediate_size=512,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
        max_position_embeddings=512,
        sliding_window=None,
        rms_norm_eps=1e-5,
        tie_word_embeddings=True,
    )
    with patch.object(
        attn_selector, "get_global_server_args", return_value=_mock_server_args()
    ):
        model = Ministral3ForCausalLM(cfg).to(device=device, dtype=torch.bfloat16)
    torch.manual_seed(0)
    for p in model.parameters():
        torch.nn.init.normal_(p, std=0.05)
    model.eval()
    return model


@requires_sm90
def test_ministral3_cuda_graph_step_logits_match_eager():
    """Verify every CUDA Graph decode step matches eager forward logits tightly."""
    device = torch.device("cuda", torch.cuda.current_device())
    model = _build_tiny_ministral3(device)
    assert _can_use_ministral3_cuda_graph(model, device)

    input_ids = torch.tensor([[1, 12, 34, 56, 78, 90]], device=device, dtype=torch.long)
    dec = _Ministral3CUDAGraphDecoder(model, device, max_cache_len=128)

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        # Prefill both paths identically
        out_p = model(input_ids=input_ids, use_cache=True)
        pkv = out_p.past_key_values
        p_len = input_ids.shape[1]
        for i in range(dec.num_layers):
            dec.k_caches[i][:, :p_len].copy_(pkv.layers[i].keys.transpose(1, 2))
            dec.v_caches[i][:, :p_len].copy_(pkv.layers[i].values.transpose(1, 2))

        dec.static_pos.fill_(p_len)
        dec.static_seqlens.fill_(p_len + 1)

        # Feed 16 decode tokens through both eager DynamicCache and CUDA Graph
        next_tok = out_p.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        for _ in range(16):
            ref_out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
            pkv = ref_out.past_key_values
            ref_logits = ref_out.logits[:, -1, :]

            dec.static_tok.copy_(next_tok)
            dec.graph.replay()
            cg_logits = dec.static_logits

            cos_sim = torch.nn.functional.cosine_similarity(
                cg_logits.float(), ref_logits.float(), dim=-1
            ).item()
            max_diff = (cg_logits.float() - ref_logits.float()).abs().max().item()
            assert cos_sim > 0.9995, f"cos_sim={cos_sim}"
            assert max_diff < 5e-2, f"max_diff={max_diff}"

            next_tok = ref_logits.argmax(dim=-1, keepdim=True)
            dec.static_pos.add_(1)
            dec.static_seqlens.add_(1)


@requires_sm90
def test_ministral3_cuda_graph_generate_and_kv_overwrite():
    """Verify end-to-end generate() matches greedy eager across back-to-back variable prompts."""
    device = torch.device("cuda", torch.cuda.current_device())
    model = _build_tiny_ministral3(device)
    dec = _Ministral3CUDAGraphDecoder(model, device, max_cache_len=128)

    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        for prompt_ids, max_new in (
            ([1, 12, 34, 56, 78, 90], 16),
            ([1, 5, 7], 12),
            ([1, 200, 100, 50, 25], 10),
        ):
            ids = torch.tensor([prompt_ids], device=device, dtype=torch.long)
            ref_ids = model.generate(
                input_ids=ids,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_id=2,
            )[0, ids.shape[1] :].tolist()
            cg_ids = dec.generate(
                ids,
                max_new_tokens=max_new,
                do_sample=False,
                eos_token_ids={2},
            )
            assert cg_ids == ref_ids


@pytest.mark.skipif(not torch.cuda.is_available(), reason="Requires a GPU")
def test_sample_next_token_greedy_temperature_top_p():
    device = torch.device("cuda")
    logits = torch.tensor([[1.0, 5.0, 2.0, -3.0]], device=device, dtype=torch.bfloat16)

    assert (
        _sample_next_token(logits, do_sample=False, temperature=None, top_p=None).item()
        == 1
    )
    assert (
        _sample_next_token(logits, do_sample=True, temperature=0.0, top_p=0.9).item()
        == 1
    )

    torch.manual_seed(0)
    for _ in range(10):
        tok = _sample_next_token(
            logits, do_sample=True, temperature=1.0, top_p=0.01
        ).item()
        assert tok == 1


@requires_sm90
def test_pe_wrapper_device_move_invalidates_decoder():
    device = torch.device("cuda", torch.cuda.current_device())
    model = _build_tiny_ministral3(device)
    dummy_tok = SimpleNamespace(eos_token_id=2)
    wrapper = PEModelWrapper(model, dummy_tok, torch.device("cuda"), 64)
    with torch.no_grad(), set_forward_context(current_timestep=0, attn_metadata=None):
        dec = wrapper._get_or_init_cg_decoder(64)
        assert dec is not None
        assert wrapper._get_or_init_cg_decoder(64) is dec
    wrapper.to("cpu")
    assert wrapper._cg_decoder is None
    assert not _can_use_ministral3_cuda_graph(wrapper.model, torch.device("cpu"))
