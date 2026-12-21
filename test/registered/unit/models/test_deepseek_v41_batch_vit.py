"""Tests for batched DeepSeek-V4.1 image encoding."""

import unittest
from types import SimpleNamespace
from unittest import mock

import torch
import torch.nn.functional as F

from sglang.srt.layers.attention.vision import (
    VisionSdpaAttention,
    prepare_vision_attention_metadata,
)
from sglang.srt.models import deepseek_v4
from sglang.srt.models.deepseek_v41_vit import ViT
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


class _RecordingBlock:
    """Row-wise block that records the attention metadata it was given."""

    def __init__(self):
        self.metadatas = []

    def __call__(self, x, cos, sin, metadata):
        self.metadatas.append(metadata)
        return (x + cos.squeeze(1)) * (1 + sin.squeeze(1))


def _stub_vit(hidden=8):
    torch.manual_seed(0)
    return SimpleNamespace(
        patch_embed=torch.nn.Linear(4, hidden, bias=False),
        blocks=[_RecordingBlock(), _RecordingBlock()],
        norm=torch.nn.Identity(),
        rope_dim=hidden,
        rope_theta=10000.0,
    )


class _StubVision:
    def __init__(self):
        self.single = []
        self.batched = []

    @staticmethod
    def _encode(patches, h, w):
        x = patches[: h * w].reshape(h, w, -1)
        return x.transpose(0, 1).reshape(h * w, -1) * 2.0

    def __call__(self, patches, h, w):
        self.single.append((h, w))
        return self._encode(patches, h, w)

    def forward_batch(self, patches, grids):
        self.batched.append(tuple(grids))
        return [self._encode(p, h, w) for p, (h, w) in zip(patches, grids)]


class _StubAligner:
    def __init__(self, ratio):
        self.ratio = ratio

    def __call__(self, x, h, w):
        lh = (h + self.ratio - 1) // self.ratio
        lw = (w + self.ratio - 1) // self.ratio
        return x[: lh * lw]


def _item(h, w, feature):
    return SimpleNamespace(
        n_vit_h=h,
        n_vit_w=w,
        feature=feature,
        model_specific_data={},
        reconstruct=lambda device_index: None,
    )


def _stub_model():
    torch.manual_seed(1)
    vision = _StubVision()
    model = SimpleNamespace(
        vision=vision,
        aligner=_StubAligner(2),
        config=SimpleNamespace(vision_downsample_ratio=2, hidden_size=4),
        image_start=torch.arange(4, dtype=torch.float32),
        image_newline=torch.full((4,), 100.0),
        image_end=torch.full((4,), 200.0),
    )
    return model, vision


class TestDeepseekV41BatchViT(CustomTestCase):
    def test_forward_batch_matches_per_image_forward(self):
        vit = _stub_vit()
        patches = [torch.randn(6, 4), torch.randn(12, 4), torch.randn(4, 4)]
        grids = [(2, 3), (3, 4), (2, 2)]

        batched = ViT.forward_batch(vit, patches, grids)
        single = [ViT.forward(vit, p, h, w) for p, (h, w) in zip(patches, grids)]

        self.assertEqual(len(batched), len(single))
        for got, want in zip(batched, single):
            self.assertTrue(torch.allclose(got, want, atol=1e-6))
        metadatas = vit.blocks[-1].metadatas
        self.assertEqual(
            [m.cu_seqlens.tolist() for m in metadatas],
            [[0, 6, 18, 22], [0, 6], [0, 12], [0, 4]],
        )
        self.assertEqual(
            [m.actual_seq_lengths_cpu for m in metadatas],
            [[6, 18, 22], [6], [12], [4]],
        )

    def test_forward_batch_rejects_bad_inputs(self):
        vit = _stub_vit()
        with self.assertRaises(ValueError):
            ViT.forward_batch(vit, [], [])
        with self.assertRaises(ValueError):
            ViT.forward_batch(vit, [torch.randn(4, 4)], [(2, 2), (2, 2)])
        with self.assertRaises(ValueError):
            ViT.forward_batch(vit, [torch.randn(5, 4)], [(2, 3)])

    def test_groups_images_within_patch_budget(self):
        model, vision = _stub_model()
        items = [
            _item(4, 4, torch.randn(16, 4)),
            _item(4, 6, torch.randn(24, 4)),
            _item(2, 2, torch.randn(4, 4)),
        ]

        spans = deepseek_v4.DeepseekV4ForCausalLM.get_image_feature(model, items)

        self.assertEqual(vision.batched, [((4, 4), (4, 6), (2, 2))])
        self.assertEqual(vision.single, [])
        self.assertEqual(len(spans), 3)

        reference_model, reference_vision = _stub_model()
        reference = [
            deepseek_v4.DeepseekV4ForCausalLM.get_image_feature(
                reference_model, [item]
            )[0]
            for item in items
        ]
        self.assertEqual(reference_vision.batched, [])
        self.assertEqual(reference_vision.single, [(4, 4), (4, 6), (2, 2)])
        for got, want in zip(spans, reference):
            self.assertTrue(torch.equal(got, want))

    def test_splits_groups_at_patch_budget(self):
        model, vision = _stub_model()
        items = [
            _item(2, 2, torch.randn(4, 4)),
            _item(2, 3, torch.randn(6, 4)),
            _item(2, 2, torch.randn(4, 4)),
        ]
        with mock.patch.object(deepseek_v4, "_VIT_BATCH_PATCH_BUDGET", 10):
            spans = deepseek_v4.DeepseekV4ForCausalLM.get_image_feature(model, items)

        self.assertEqual(vision.batched, [((2, 2), (2, 3))])
        self.assertEqual(vision.single, [(2, 2)])
        self.assertEqual(len(spans), 3)

    def test_single_image_uses_existing_path(self):
        model, vision = _stub_model()
        spans = deepseek_v4.DeepseekV4ForCausalLM.get_image_feature(
            model, [_item(4, 4, torch.randn(16, 4))]
        )
        self.assertEqual(vision.batched, [])
        self.assertEqual(vision.single, [(4, 4)])
        self.assertEqual(len(spans), 1)

    def test_empty_items_raise(self):
        model, _ = _stub_model()
        with self.assertRaises(ValueError):
            deepseek_v4.DeepseekV4ForCausalLM.get_image_feature(model, [])

    def test_sdpa_attends_within_each_image(self):
        torch.manual_seed(2)
        heads, head_dim = 2, 4
        offsets = [0, 3, 5]
        metadata = prepare_vision_attention_metadata(
            torch.tensor(offsets, dtype=torch.int32),
            torch.device("cpu"),
            max_seqlen=3,
            actual_seq_lengths_cpu=offsets[1:],
        )
        backend = VisionSdpaAttention(
            head_dim=head_dim,
            num_heads=heads,
            num_kv_heads=heads,
            flatten_batch=True,
        )
        q, k, v = (torch.randn(5, heads, head_dim) for _ in range(3))
        out = backend(
            q=q,
            k=k,
            v=v,
            bsz=1,
            cu_seqlens=metadata.cu_seqlens,
            forward_metadata=metadata,
        )

        k_changed, v_changed = k.clone(), v.clone()
        k_changed[3:] += 1.0
        v_changed[3:] -= 1.0
        out_changed = backend(
            q=q,
            k=k_changed,
            v=v_changed,
            bsz=1,
            cu_seqlens=metadata.cu_seqlens,
            forward_metadata=metadata,
        )

        self.assertTrue(torch.allclose(out[:3], out_changed[:3]))
        self.assertFalse(torch.allclose(out[3:], out_changed[3:]))
        reference = F.scaled_dot_product_attention(
            *(t[:3].transpose(0, 1).unsqueeze(0) for t in (q, k, v)),
            scale=backend.scale,
        )
        self.assertTrue(
            torch.allclose(out[:3], reference[0].transpose(0, 1), atol=1e-6)
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
