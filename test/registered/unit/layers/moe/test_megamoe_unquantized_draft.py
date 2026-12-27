"""Unit tests for MegaMoE unquantized draft auto-fallback and fail-fast guard."""

import json
import sys
from types import SimpleNamespace as NS

import pytest
import torch

from sglang.srt.arg_groups import mega_moe_hook as hook
from sglang.srt.layers.moe import MoeA2ABackend as A2A
from sglang.srt.layers.moe import mega_moe
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
_NONE = {"speculative_moe_a2a_backend": "none"}


def _v(qcfg=None, **kw):
    hf = NS(model_type="glm_loop", num_hidden_layers=106, loop_prelude_layers=20)
    hf.loop_layers, hf.loop_cycles, hf.loop_coda_layers = 28, 2, 30
    hf.quantization_config = qcfg
    v = NS(model_path="/tmp/m", moe_a2a_backend="megamoe", ep_size=8)
    v._model_config = NS(hf_config=hf, hf_quant_config={})
    v.speculative_algorithm, v.speculative_moe_a2a_backend = "EAGLE", None
    v.quantization = "modelopt_mixed"
    v.__dict__.update(kw)
    return v


def test_draft_auto_fallback_and_overrides(tmp_path, monkeypatch):
    r, p = hook.resolve_mega_moe_speculative_draft, "model.language_model.layers"
    ql = {f"{p}.10.mlp.experts.0": {}, f"{p}.78.mlp.shared_experts.gate_proj": {}}
    side = {"quantization": {"quant_algo": "MIXED_PRECISION", "quantized_layers": ql}}
    qf = tmp_path / "hf_quant_config.json"
    iq = {"quant_method": "modelopt_mixed", "ignore": ["lm_head"]}
    for add, exp in ((False, _NONE), (True, {})):
        if add:
            ql[f"{p}.78.mlp.experts.0.gate_proj"] = {}
        qf.write_text(json.dumps(side))
        assert r(_v(iq, model_path=str(tmp_path))) == exp
    mx = {"quant_method": "mxfp8", "ignore": ["model.layers.78.mlp.gate"]}
    assert r(_v(mx, quantization="mxfp8")) == {}
    assert r(_v(speculative_moe_a2a_backend="megamoe")) == {} and r(_v(ep_size=1)) == {}
    monkeypatch.setenv("SGLANG_NVFP4_CKPT_FP8_NEXTN_MOE", "1")
    v = _v({"quant_method": "modelopt_fp4", "ignore": ["model.layers.78.*"]})
    v.quantization = "modelopt_fp4"
    for runner, exp in (("flashinfer_trtllm", _NONE), ("deep_gemm", {})):
        v.speculative_moe_runner_backend = runner
        assert r(v) == exp


def test_should_use_mega_moe_fail_fast_unbuilt_ep_gt_1():
    exp = NS(_mega_moe_weights_built=False, moe_ep_size=8, moe_ep_rank=3)
    moe = NS(layer_id=78, moe_a2a_backend=A2A.MEGAMOE, moe_ep_size=8, experts=exp)
    with pytest.raises(RuntimeError, match="ep_rank=3.*ep_size=8"):
        mega_moe.should_use_mega_moe(moe, torch.empty((2, 4)))
    moe.moe_ep_size = exp.moe_ep_size = 1
    assert mega_moe.should_use_mega_moe(moe, torch.empty((2, 4))) is False


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
