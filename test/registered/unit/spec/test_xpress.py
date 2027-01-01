import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
from torch import nn

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

register_cpu_ci(est_time=10, suite="base-a-test-cpu")
# The worker can import the optional accelerator extension during collection.
maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.models import dflash
from sglang.srt.models.xpress import Qwen3XPressModel, XPressRefinerHead
from sglang.srt.speculative.dflash_worker_v2 import (
    _validate_xpress_lm_head,
    _XPressDraftSampler,
)
from sglang.srt.speculative.draft_worker_common import make_draft_sampler_capture_hook


def _head():
    torch.manual_seed(17)
    return XPressRefinerHead(61, 32, 8, rank=32, mlp_hidden=64, topc=0)


def _bare_xpress_model():
    # The tests exercise the real loader without building attention layers.
    model = Qwen3XPressModel.__new__(Qwen3XPressModel)
    nn.Module.__init__(model)
    model.corrector = None
    model.own_lm_head = None
    model._checkpoint_loaded = False
    model.use_hc = False
    model._ora_precision = None
    model.mask_embedding = None
    return model


def test_xpress_mixer_folds_training_residual():
    head = _head()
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
    head = _head()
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
    head = _head()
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
    head = _head()
    expected = torch.arange(14).view(2, 7)
    head.jacobi_refine_greedy = Mock(return_value=expected)
    lm_head = nn.Linear(32, 64, bias=False)
    draft_model = SimpleNamespace(
        config=SimpleNamespace(vocab_size=61, hidden_size=32, logit_scale=0.5),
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
    expected_base = (lm_head(hidden)[:, :61] * 0.5).view(2, 8, 61)
    torch.testing.assert_close(base, expected_base, atol=1e-6, rtol=1e-5)
    torch.testing.assert_close(anchor, input_ids[::8])
    assert passes == 6
    torch.testing.assert_close(sampler.out[:14], expected.flatten())
    sampler.out.fill_(-1)
    sampler(hidden, input_ids)
    torch.testing.assert_close(sampler.out[:14], expected.flatten())


@pytest.mark.parametrize(
    "own_head, is_domino, expected_error",
    [(True, False, "separate LM head"), (False, True, "Domino draft head")],
)
def test_xpress_rejects_conflicting_dflash_heads(
    monkeypatch, own_head, is_domino, expected_error
):
    def init_dflash(model, config, **kwargs):
        nn.Module.__init__(model)
        model.own_lm_head = nn.Identity() if own_head else None
        model.draft_config = SimpleNamespace(is_domino=is_domino)

    monkeypatch.setattr(dflash.DFlashDraftModel, "__init__", init_dflash)
    with pytest.raises(ValueError, match=expected_error):
        Qwen3XPressModel(SimpleNamespace())


def test_xpress_checkpoint_load_folds_mixer(monkeypatch):
    model = _bare_xpress_model()
    model.layers = nn.ModuleList()
    model.projector_type = None
    model.xpress_head = _head()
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

    model.use_hc = True
    with pytest.raises(ValueError, match="mix_L"):
        model.load_weights(weights[:-1])

    build_buffers = Mock(wraps=head.build_fused_buffers)
    monkeypatch.setattr(head, "build_fused_buffers", build_buffers)
    model.load_weights(weights)
    build_buffers.assert_called_once_with()
    torch.testing.assert_close(head.mix_L, raw.tril() + torch.eye(head.block_size))
    torch.testing.assert_close(head._fused_buf["mix_kjc"], head.mix_L.permute(1, 2, 0))
    torch.testing.assert_close(
        head._fused_buf["w2_t"], dict(weights)["xpress_head.w2.weight"].T
    )

    model.validate_loaded_weights()
    mixer = head.mix_L.clone()
    updated = torch.randn_like(head.w2.weight)
    model.load_weights([("xpress_head.w2.weight", updated)])
    torch.testing.assert_close(head.mix_L, mixer)
    torch.testing.assert_close(head._fused_buf["w2_t"], updated.T)
    model.begin_full_weight_load()
    model.load_weights(weights[:-1])
    with pytest.raises(ValueError, match="mix_L"):
        model.validate_loaded_weights()


def test_xpress_post_load_refreshes_fused_mixer():
    model = _bare_xpress_model()
    model.layers = nn.ModuleList()
    model.xpress_head = _head()
    model.post_load_weights()
    buffers = model.xpress_head._fused_buf.copy()
    old_mixer = buffers["mix_kjc"].clone()
    model.xpress_head.fold_from_raw_(torch.randn_like(model.xpress_head.mix_L))
    model.post_load_weights()
    for name, buf in buffers.items():
        assert model.xpress_head._fused_buf[name] is buf
    assert not torch.equal(buffers["mix_kjc"], old_mixer)


def test_xpress_post_load_runs_parent_before_refiner(monkeypatch):
    model = _bare_xpress_model()
    model.xpress_head = _head()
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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
