import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from sglang.kernels.ops.sampling.topk import radix_topk
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models import dflash
from sglang.srt.models.xpress import Qwen3XPressModel, XPressRefinerHead
from sglang.srt.speculative.dflash_worker_v2 import (
    _validate_xpress_lm_head,
    _XPressDraftSampler,
)
from sglang.srt.speculative.draft_worker_common import make_draft_sampler_capture_hook
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b", runner_config="1-gpu-small")


def _head(device, topc=0):
    torch.manual_seed(17)
    head = XPressRefinerHead(61, 32, 8, rank=32, mlp_hidden=64, topc=topc)
    return head.to(
        device=device, dtype=torch.bfloat16 if device == "cuda" else torch.float32
    )


def test_xpress_mixer_folds_training_residual():
    head = _head("cpu")
    raw = torch.randn_like(head.mix_L)
    h = torch.randn(2, 8, 32)
    prev = torch.randint(0, 61, (2, 8))
    cache = head.hidden_cache(h)
    x = head.in_proj(torch.cat([cache, head.w1(prev)], dim=-1))
    causal = raw.tril()
    mixed = x + torch.bmm(causal, x.permute(2, 1, 0)).permute(2, 1, 0)
    expected = head.w2(
        mixed
        + head.mlp_down(
            torch.nn.functional.silu(head.mlp_gate(mixed)) * head.mlp_up(mixed)
        )
    )
    head.fold_from_raw_(raw)
    torch.testing.assert_close(head.refine_bias(prev, cache), expected)


def test_xpress_mixer_is_causal():
    head = _head("cpu")
    head.fold_from_raw_(torch.randn_like(head.mix_L) * 0.3)
    hidden = torch.randn(2, 8, 32)
    prev = torch.randint(0, 61, (2, 8))
    hcache = head.hidden_cache(hidden)
    bias = head.refine_bias(prev, hcache)
    changed = prev.clone()
    changed[:, 5] = (changed[:, 5] + 1) % 61
    changed_bias = head.refine_bias(changed, hcache)
    torch.testing.assert_close(changed_bias[:, :5], bias[:, :5])
    assert not torch.allclose(changed_bias[:, 5:], bias[:, 5:])


def test_xpress_target_head_validation():
    head = _head("cpu")
    target_head = nn.Linear(32, 64, bias=False)  # A padded vocabulary is valid.
    config = SimpleNamespace(hidden_size=32)
    _validate_xpress_lm_head(target_head, head, config)

    class QuantizedMethod:
        def apply(self, layer, x, bias):
            return x

    target_head.quant_method = QuantizedMethod()
    with pytest.raises(ValueError, match="unquantized"):
        _validate_xpress_lm_head(target_head, head, config)

    target_head.quant_method = None
    with pytest.raises(ValueError, match="shape"):
        _validate_xpress_lm_head(nn.Linear(31, 64, bias=False), head, config)


def test_xpress_draft_sampler_capture_hook():
    head = _head("cpu")
    expected = torch.arange(14).view(2, 7)
    head.jacobi_refine_greedy = Mock(return_value=expected)
    lm_head = nn.Linear(32, 64, bias=False)
    draft_model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=61, hidden_size=32),
        xpress_head=head,
        num_jacobi_passes=6,
    )
    sampler = _XPressDraftSampler(
        draft_model=draft_model, lm_head=lm_head, block_size=8, max_bs=3, device="cpu"
    )
    input_ids = torch.arange(16)
    hidden = torch.randn(16, 32)
    out = LogitsProcessorOutput(next_token_logits=None, hidden_states=hidden)
    batch = SimpleNamespace(input_ids=input_ids, req_pool_indices=torch.tensor([1, 5]))

    sampler.prepare_step(bs=2, sampling_info=None)
    make_draft_sampler_capture_hook(sampler)(None, out, batch, input_ids.numel())

    base, _, anchor, passes = head.jacobi_refine_greedy.call_args.args
    assert base.shape == (2, 8, 61)
    torch.testing.assert_close(anchor, input_ids[::8])
    assert passes == 6
    torch.testing.assert_close(sampler.out[:14], expected.flatten())
    sampler(hidden, input_ids)
    torch.testing.assert_close(sampler.out[:14], expected.flatten())


def test_xpress_checkpoint_load_folds_mixer(monkeypatch):
    model = Qwen3XPressModel.__new__(Qwen3XPressModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList()
    model.projector_type = None
    model.xpress_head = _head("cpu")
    head = model.xpress_head
    raw = torch.randn_like(head.mix_L)
    weights = [
        ("xpress_head.w1.weight", torch.randn_like(head.w1.weight)),
        ("xpress_head.down_h.weight", torch.randn_like(head.down_h.weight)),
        ("xpress_head.down_g.weight", torch.randn_like(head.down_g.weight)),
        ("xpress_head.in_proj.weight", torch.randn_like(head.in_proj.weight)),
        ("xpress_head.mlp.gate_proj.weight", torch.randn_like(head.mlp_gate.weight)),
        ("xpress_head.mlp.up_proj.weight", torch.randn_like(head.mlp_up.weight)),
        ("xpress_head.mlp.down_proj.weight", torch.randn_like(head.mlp_down.weight)),
        ("xpress_head.w2.weight", torch.randn_like(head.w2.weight)),
        ("xpress_head.mix.L", raw),
    ]

    build_buffers = Mock(wraps=head.build_fused_buffers)
    monkeypatch.setattr(head, "build_fused_buffers", build_buffers)
    model.load_weights(weights)
    build_buffers.assert_called_once_with()
    torch.testing.assert_close(head.mix_L, raw.tril() + torch.eye(head.block_size))
    torch.testing.assert_close(head._fused_buf["mix_kjc"], head.mix_L.permute(1, 2, 0))
    torch.testing.assert_close(
        head._fused_buf["w2_t"], dict(weights)["xpress_head.w2.weight"].T
    )


def test_xpress_post_load_refreshes_fused_mixer():
    model = Qwen3XPressModel.__new__(Qwen3XPressModel)
    nn.Module.__init__(model)
    model.layers = nn.ModuleList()
    model.xpress_head = _head("cpu")
    model.post_load_weights()
    old_mixer = model.xpress_head._fused_buf["mix_kjc"].clone()
    model.xpress_head.fold_from_raw_(torch.randn_like(model.xpress_head.mix_L))
    model.post_load_weights()
    assert not torch.equal(model.xpress_head._fused_buf["mix_kjc"], old_mixer)


def test_xpress_post_load_runs_parent_before_refiner(monkeypatch):
    model = Qwen3XPressModel.__new__(Qwen3XPressModel)
    nn.Module.__init__(model)
    model.xpress_head = _head("cpu")
    events = []

    class FakeMLAAttention:
        def absorb_kv_b_proj(self):
            events.append("parent")

    # Exercise the real parent hook without constructing a GPU attention layer.
    monkeypatch.setattr(dflash, "DFlashMLAAttention", FakeMLAAttention)
    model.layers = [SimpleNamespace(self_attn=FakeMLAAttention())]
    build_fused_buffers = model.xpress_head.build_fused_buffers

    def build_after_parent():
        events.append("refiner")
        build_fused_buffers()

    monkeypatch.setattr(model.xpress_head, "build_fused_buffers", build_after_parent)
    model.post_load_weights()
    assert events == ["parent", "refiner"]
    old_mixer = model.xpress_head._fused_buf["mix_kjc"].clone()
    model.xpress_head.fold_from_raw_(torch.randn_like(model.xpress_head.mix_L))
    model.post_load_weights()
    assert events == ["parent", "refiner", "parent", "refiner"]
    assert not torch.equal(model.xpress_head._fused_buf["mix_kjc"], old_mixer)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
@pytest.mark.parametrize("topc", [0, 8])
def test_xpress_fused_jacobi_matches_reference(topc):
    head = _head("cuda", topc=topc)
    head.fold_from_raw_(torch.randn_like(head.mix_L) * 0.1)
    head.build_fused_buffers()
    base = torch.randn(2, 8, 61, device="cuda", dtype=torch.bfloat16)
    hidden = torch.randn(2, 8, 32, device="cuda", dtype=torch.bfloat16)
    anchor = torch.randint(0, 61, (2,), device="cuda")
    block = torch.cat([anchor[:, None], base[:, 1:].argmax(dim=-1)], dim=1)
    candidates = (
        radix_topk(base[:, 1:].reshape(-1, 61), topc)[1].view(2, 7, topc)
        if topc
        else None
    )
    cache = head.hidden_cache(hidden)
    for _ in range(4):
        prev = torch.cat([anchor[:, None], block[:, :-1]], dim=1)
        refined = base + head.refine_bias(prev, cache)
        if candidates is None:
            block[:, 1:] = refined[:, 1:].argmax(dim=-1)
        else:
            scores = refined[:, 1:].gather(-1, candidates)
            block[:, 1:] = candidates.gather(
                -1, scores.argmax(dim=-1, keepdim=True)
            ).squeeze(-1)
    actual = head.jacobi_refine_greedy(base, hidden, anchor, 4)
    torch.testing.assert_close(actual, block[:, 1:])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
