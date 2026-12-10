import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest.mock import Mock

import torch
from torch import nn

from sglang.srt.layers.layer_boundary import layer_stack
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models import nemotron_h as model
from sglang.srt.runtime_context import get_context, get_flags, get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.communicator_patch import patch_communicator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=11, suite="base-a-test-cpu")


def _rms(x):
    return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-5)


class _Norm(nn.Module):
    def forward(self, x, residual=None, post_residual_addition=None):
        if residual is None:
            return _rms(x)
        residual.add_(x)
        return _rms(residual), residual


class _Mixer(nn.Module):
    """Row-parallel stand-in: a TP partial, whose sum the stage boundary completes."""

    def __init__(self, scale, tp=1):
        super().__init__()
        self.scale = scale
        self.tp = tp

    def forward(self, hidden_states, **kwargs):
        return hidden_states * (self.scale / self.tp)


def _build(pattern, tp, capture):
    config = SimpleNamespace(hybrid_override_pattern=pattern)
    instance = model.NemotronHModel.__new__(model.NemotronHModel)
    nn.Module.__init__(instance)
    instance.config = config
    instance.pp_group = SimpleNamespace(is_first_rank=True, is_last_rank=True)
    instance.start_layer, instance.end_layer = 0, len(pattern)
    instance.norm_f = _Norm()
    instance.layers_to_capture = set(range(len(pattern) + 1)) if capture else set()
    instance.aux_hidden_state_consumer = None
    layers = []
    with layer_stack():
        for i, kind in enumerate(pattern):
            cls = model.ALL_DECODER_LAYER_TYPES[kind]
            layer = cls.__new__(cls)
            nn.Module.__init__(layer)
            layer.norm = _Norm()
            layer._init_stage_boundary(config, i)
            layer.mixer = _Mixer(0.5 if kind in "M*" else 0.25, tp)
            if kind == "M":
                layer._forward_mamba = lambda h, batch, mixer=layer.mixer: mixer(h)
            layers.append(layer)
    instance.layers = nn.ModuleList(layers)
    return instance


class TestNemotronAuxCapture(CustomTestCase):
    def test_capture_reduces_only_its_snapshot(self):
        """Each auxiliary snapshot equals the full hidden state at its boundary,
        also under DP attention and after later norms update the residual in place."""
        for pattern in (
            "*-",
            "M-",
            "**-",
            "*",
            "*--",
            "-*",
            "MM",
            "-M",
            "M-M*E",
            "E*E-",
        ):
            for dp_enabled, tp in ((True, 2), (True, 1), (False, 2)):
                with self.subTest(pattern=pattern, dp_enabled=dp_enabled, tp=tp):
                    self._check(pattern, dp_enabled, tp)

    @contextmanager
    def _parallel_context(self, dp_enabled, tp):
        def reduce_in_place(x):
            return x.mul_(tp)

        group = SimpleNamespace(all_reduce=reduce_in_place)
        with (
            get_context().override_server_args(tp_size=tp),
            get_flags().dp.override(enabled=dp_enabled),
            get_parallel().override(
                attn_tp_group=group,
                tp_group=group,
                moe_tp_group=group,
                launch_world_rank=0,
                tp_rank=0,
                tp_size=tp,
                attn_tp_rank=0,
                attn_tp_size=tp,
                attn_dp_rank=0,
                attn_dp_size=1,
                attn_cp_rank=0,
                attn_cp_size=1,
                moe_tp_rank=0,
                moe_tp_size=tp,
                moe_ep_rank=0,
                moe_ep_size=1,
                moe_dp_rank=0,
                moe_dp_size=1,
            ),
            patch_communicator("get_moe_cp_size", return_value=1),
            patch_communicator("flashinfer_ar_fusion_applies", return_value=False),
            patch_communicator("aiter_ar_fusion_applies", return_value=False),
        ):
            yield

    def _check(self, pattern, dp_enabled, tp):
        batch = SimpleNamespace(
            input_ids=torch.zeros(2, dtype=torch.long),
            forward_mode=ForwardMode.DECODE,
            global_num_token_non_padded_cpu=2,
        )
        inputs = torch.tensor([[0.3, -0.5, 0.7, 1.1], [-0.4, 0.9, 0.2, -0.6]])
        with self._parallel_context(dp_enabled, tp):
            baseline = _build(pattern, tp, False)(
                batch.input_ids, torch.arange(2), batch, inputs_embeds=inputs.clone()
            )
            output, snapshots = _build(pattern, tp, True)(
                batch.input_ids, torch.arange(2), batch, inputs_embeds=inputs.clone()
            )
        torch.testing.assert_close(output, baseline)
        expected = [inputs.clone()]
        for kind in pattern:
            value = expected[-1]
            expected.append(value + _rms(value) * (0.5 if kind in "M*" else 0.25))
        for i in (*range(1, len(expected)), 0):
            torch.testing.assert_close(snapshots[i], expected[i], msg=f"Boundary {i}")

    def test_batched_prefill_probe_shares_draft_boundary(self):
        inputs = torch.arange(20, dtype=torch.float32).reshape(5, 4) - 8
        batch = SimpleNamespace(
            input_ids=torch.arange(5),
            forward_mode=ForwardMode.EXTEND,
            batch_size=2,
            extend_seq_lens=torch.tensor([2, 3]),
            global_num_token_non_padded_cpu=5,
            attn_cp_metadata=None,
        )
        scores = {}

        def capture(layer_id, hidden):
            prompt_ends = batch.extend_seq_lens.cumsum(0) - 1
            scores[layer_id] = hidden[prompt_ends, 0]

        probe = SimpleNamespace(capture_layers={1}, capture=capture, finish=Mock())
        with self._parallel_context(dp_enabled=False, tp=1):
            wrapper = model.NemotronHForCausalLM.__new__(model.NemotronHForCausalLM)
            nn.Module.__init__(wrapper)
            wrapper.model = _build("M-", 1, False)
            wrapper.pp_group = wrapper.model.pp_group
            positions = torch.tensor([0, 1, 0, 1, 2])
            baseline = wrapper.model(
                batch.input_ids, positions, batch, inputs_embeds=inputs.clone()
            )
            wrapper.set_dflash_layers_to_capture([0])
            wrapper.set_aux_hidden_state_consumer(probe)
            output, (draft,) = wrapper.model(
                batch.input_ids, positions, batch, inputs_embeds=inputs.clone()
            )

        layer_input = inputs + 0.5 * _rms(inputs)
        torch.testing.assert_close(output, baseline)
        torch.testing.assert_close(draft, layer_input)
        torch.testing.assert_close(scores[1], layer_input[[1, 4], 0])
        probe.finish.assert_called_once_with(5)


if __name__ == "__main__":
    unittest.main()
