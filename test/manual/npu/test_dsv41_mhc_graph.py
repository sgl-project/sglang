"""Two-stage DSpark mHC replay on a 32-core Ascend 950 with DeepGEMM-Ascend."""

from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

pytest.importorskip("torch_npu")

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import deepseek_v4_mhc as mhc
from sglang.srt.models.deepseek_v4_dspark import DeepseekV4ForCausalLMDSpark
from sglang.srt.models.deepseek_v4_platform_stage import NonCudaDSparkMixin


class _Attention:
    attn_tp_size = 1

    def maybe_use_decode_attn_tp(self, batch):
        return nullcontext()

    def __call__(self, positions, x, batch):
        return x * 0.25


class _Norm:
    cast_x_before_out_mul = False
    variance_size_override = None

    def __init__(self, cfg, device):
        self.weight = torch.ones(cfg.hidden, device=device, dtype=torch.bfloat16)
        self.variance_epsilon = cfg.rms_eps

    def __call__(self, x):
        import torch_npu

        return torch_npu.npu_rms_norm(x, self.weight, epsilon=self.variance_epsilon)[0]


class _Stage(NonCudaDSparkMixin):
    # Only the attention and expert computations are replaced. All mHC ops run on NPU.
    hc_pre_from_prev_sublayer = True
    hc_stats_stream = None
    self_attn = _Attention()
    mlp = SimpleNamespace(tp_size=1)
    __call__ = NonCudaDSparkMixin.forward

    def __init__(self, cfg, device):
        self.hc_cfg = cfg

        def sublayer():
            return mhc.HcSubLayer(
                cfg,
                torch.randn(24, 4 * cfg.hidden, device=device) * 0.003,
                torch.tensor([0.3, 0.5, 0.8], device=device),
                torch.randn(24, device=device),
                _Norm(cfg, device),
            )

        self.attn_hc, self.ffn_hc = sublayer(), sublayer()
        self.input_layernorm = self.attn_hc.norm
        self.post_attention_layernorm = self.ffn_hc.norm

    def forward_with_mhc_state(
        self, positions, state, batch, next_attention, *, ffn_boundary=None
    ):
        result = super().forward_with_mhc_state(
            positions, state, batch, next_attention, ffn_boundary=ffn_boundary
        )
        if next_attention is not None:
            assert isinstance(result.input, mhc.HcNormed)
            assert result.stats is not None
        return result

    def _run_ffn(self, x, batch):
        return x * -0.125

    def hc_post(self, x, residual, post, comb):
        return mhc.post(self.hc_cfg, x, residual, post, comb)


class _Draft:
    hc_pre_from_prev_sublayer = True
    _entry_premix = DeepseekV4ForCausalLMDSpark._entry_premix
    _draft_mhc_boundaries = DeepseekV4ForCausalLMDSpark._draft_mhc_boundaries
    forward = DeepseekV4ForCausalLMDSpark._forward_impl

    def __init__(self, cfg, device):
        self.hc_mult = cfg.mult
        self.stages = [_Stage(cfg, device), _Stage(cfg, device)]
        self._draft_identity_seeds = {}


@torch.inference_mode()
def test_draft_mhc_replay_after_larger_bucket():
    if not torch.npu.is_available():
        pytest.skip("NPU is required")
    device = torch.device("npu", torch.npu.current_device())
    torch.npu.set_device(device)
    torch.ones(1, device=device)
    import cann_ops_transformer  # noqa: F401

    cfg = mhc.HcConfig(4, 20, 1e-6, 1e-20, 5120, True, False)
    if not mhc.can_use_mega_mhc(cfg, device):
        pytest.skip("Requires a compatible 32-core Mega-mHC provider")
    torch.manual_seed(156)
    draft = _Draft(cfg, device)
    batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)

    def inputs(rows):
        return torch.randn(
            rows, cfg.mult, cfg.hidden, device=device, dtype=torch.bfloat16
        )

    def run(x, fused):
        draft.use_npu_draft_mega_mhc = fused
        return draft.forward(None, None, batch, x).hidden_states

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        small = inputs(7)
        run(small, True)
        address = draft._entry_premix(7, device).data_ptr()
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            output = run(small, True)
        run(inputs(32), True)
        assert draft._entry_premix(7, device).data_ptr() == address
        for _ in range(2):
            small.copy_(inputs(7))
            graph.replay()
            eager = run(small, True)
            expected = run(small, False)
            torch.testing.assert_close(output, eager, atol=0, rtol=0)
            torch.testing.assert_close(output, expected, atol=0.0625, rtol=0.02)
    torch.npu.synchronize()
