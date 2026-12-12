"""Mistral-native Pixtral (Mistral Large 4's vision tower) with --mm-enable-dp-encoder.

Every vision layer is replicated, so attention-TP ranks that each encode a
size-balanced share of the images return the embeddings one rank encoding all of
them would, in image order.
"""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
from torch import nn

from sglang.srt.layers.linear import LinearBase
from sglang.srt.models import pixtral
from sglang.srt.runtime_context import get_exec, get_parallel, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.parallel_groups import publish
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

TP = 4
TEXT_HIDDEN = 48
# ML4's projector layout: pre-projector RMSNorm, then a 2 x 2 patch merger.
VISION_CONFIG = dict(
    hidden_size=64,
    num_channels=3,
    image_size=64,
    patch_size=4,
    intermediate_size=128,
    num_hidden_layers=2,
    num_attention_heads=4,
    rope_theta=10000.0,
    image_token_id=10,
    spatial_merge_size=2,
    add_pre_mm_projector_layer_norm=True,
    mm_projector_id="patch_merge",
)


class _SimulatedAttnTpGroup:
    """Plays each rank in turn: records every rank's collective input on the first
    pass, then returns what the real collective would on the replay."""

    def __init__(self, world_size):
        self.world_size = world_size
        self.rank_in_group = 0
        self.sent = {}
        self.replay = False

    def all_gather(self, input_, dim):
        if self.replay:
            return torch.cat([self.sent[r] for r in range(self.world_size)], dim=dim)
        self.sent[self.rank_in_group] = input_.clone()
        return torch.cat([input_] * self.world_size, dim=dim)

    def broadcast(self, tensor, src):
        if self.replay:
            tensor.copy_(self.sent[src])
        elif self.rank_in_group == src:
            self.sent[src] = tensor.clone()
        return tensor


class _TextModelStub(nn.Module):
    def __init__(self, config, quant_config=None):
        super().__init__()


def _as_rank(group, rank):
    group.rank_in_group = rank
    return get_parallel().override(
        tp_size=TP,
        tp_rank=rank,
        attn_tp_size=TP,
        attn_tp_rank=rank,
        attn_tp_group=group,
        tp_group=group,
        moe_tp_size=TP,
        moe_tp_rank=rank,
    )


class TestPixtralDpEncoder(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(
            ServerArgs(
                model_path="dummy",
                device="cpu",
                tp_size=1,
                mm_attention_backend="sdpa",
                mm_enable_dp_encoder=True,
            ),
            role="test",
        )
        self.group = _SimulatedAttnTpGroup(TP)
        config = SimpleNamespace(
            encoder_only=False,
            language_only=False,
            vision_config=SimpleNamespace(to_dict=lambda: dict(VISION_CONFIG)),
            text_config=SimpleNamespace(model_type="mistral", hidden_size=TEXT_HIDDEN),
        )
        torch.manual_seed(0)
        with (
            _as_rank(self.group, 1),
            # With a fusion backend set, a TP vision stack fuses its all-reduces.
            get_exec().comm.override(flashinfer_allreduce_fusion_backend="cutedsl"),
            mock.patch.object(
                pixtral, "MistralForCausalLMMistralFormat", _TextModelStub
            ),
        ):
            self.model = pixtral.PixtralForConditionalGeneration(config=config)
        with torch.no_grad():
            for param in self.model.parameters():
                param.normal_(std=0.2)

    def test_every_vision_layer_is_replicated(self):
        """A sharded vision layer or a fused all-reduce would mix the images of
        different ranks."""
        modules = [
            *self.model.vision_encoder.modules(),
            *self.model.vision_language_adapter.modules(),
        ]
        linears = [module for module in modules if isinstance(module, LinearBase)]
        self.assertTrue(linears)
        for linear in linears:
            self.assertIsNone(linear.tp_group, type(linear).__name__)
        for layer in self.model.vision_encoder.transformer.layers:
            self.assertFalse(layer._fuse_attn_ar)
            self.assertFalse(layer._fuse_prev_mlp_ar)
            self.assertFalse(layer._fuse_mlp_ar_out)
        self.assertFalse(self.model.vision_encoder.transformer._fuse_final_mlp_ar)

    @torch.no_grad()
    def test_ranks_return_every_image_in_order(self):
        """Uneven sizes (odd patch grids the merger crops), fewer images than ranks,
        one image, and a bundled item of two same-size images."""
        cases = {
            "uneven": [(24, 40), (36, 20), (16, 16), (28, 12), (8, 8)],
            "fewer_than_ranks": [(24, 40), (12, 20)],
            "one_image": [(36, 20)],
            "bundled": [(2, 16, 24), (20, 12)],
        }
        for name, shapes in cases.items():
            with self.subTest(case=name):
                torch.manual_seed(1)
                features = [
                    torch.randn(*shape[:-2] or (1,), 3, *shape[-2:]) for shape in shapes
                ]
                want = self.model._encode_images(features)
                want = want.reshape(-1, want.shape[-1])
                items = [SimpleNamespace(feature=feature) for feature in features]
                for got in self._on_every_rank(items):
                    torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)

    def _on_every_rank(self, items):
        results = []
        for replay in (False, True):
            self.group.replay = replay
            results = []
            for rank in range(TP):
                with _as_rank(self.group, rank):
                    results.append(self.model.get_image_feature(items))
        return results


if __name__ == "__main__":
    unittest.main()
