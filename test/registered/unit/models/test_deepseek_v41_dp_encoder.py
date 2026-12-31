"""V4.1 image encoding under --mm-enable-dp-encoder; the tower and collective are simulated on CPU."""

import itertools
import unittest
from types import SimpleNamespace as NS
from unittest.mock import patch

import torch

import sglang.srt.models.deepseek_v4 as dsv4
from sglang.srt.managers.req_types import MultimodalDataItem
from sglang.srt.models.deepseek_v41_vit import Aligner
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

PATCH_DIM, VISION_DIM, HIDDEN, RATIO = 12, 4, 8, 3


class _Model:
    """Stand-in for DeepseekV4ForCausalLM: the fields image encoding reads, plus a linear tower."""

    get_image_feature = dsv4.DeepseekV4ForCausalLM.get_image_feature
    _get_image_feature_dp = dsv4.DeepseekV4ForCausalLM._get_image_feature_dp
    _encode_spans = dsv4.DeepseekV4ForCausalLM._encode_spans
    _encode_image = dsv4.DeepseekV4ForCausalLM._encode_image
    vit_graph_runner = None

    def __init__(self):
        torch.manual_seed(0)
        self.use_data_parallel = True
        self.config = NS(vision_downsample_ratio=RATIO, hidden_size=HIDDEN)
        self.aligner = Aligner(
            NS(vision_dim=VISION_DIM, vision_downsample_ratio=RATIO, dim=HIDDEN)
        )
        self.proj = torch.nn.Linear(PATCH_DIM, VISION_DIM)
        self.image_start, self.image_end, self.image_newline = torch.randn(3, HIDDEN)
        self.encoded = []

    def vision(self, patches, n_h, n_w, inputs=None):
        self.encoded.append((n_h, n_w))
        return self.proj(patches)


def _items(grids):
    return [
        MultimodalDataItem(
            modality=Modality.IMAGE,
            feature=torch.randn(h * w, PATCH_DIM),
            model_specific_data={"n_vit_h": h, "n_vit_w": w},
        )
        for h, w in grids
    ]


def _encode(model, items, *, rank, world_size, gather):
    """One rank's spans and the grids it encoded."""
    model.encoded.clear()
    parallel = NS(
        attn_tp_rank=rank,
        attn_tp_size=world_size,
        attn_tp_group=NS(all_gather=gather),
    )
    with patch.object(dsv4, "get_parallel", return_value=parallel):
        spans = model.get_image_feature(items)
    return spans, list(model.encoded)


def _no_gather(local, dim):
    raise AssertionError("unexpected all-gather")


def _encode_on_every_rank(model, items, *, world_size):
    """A first pass records each rank's gather input; a second replays every rank on all of them."""
    buffers = []

    def record(local, dim):
        buffers.append(local.clone())
        return torch.cat([local] * world_size, dim=dim)

    def gather_all(local, dim):
        return torch.cat(buffers, dim=dim)

    for rank in range(world_size):
        _encode(model, items, rank=rank, world_size=world_size, gather=record)
    return [
        _encode(model, items, rank=rank, world_size=world_size, gather=gather_all)
        for rank in range(world_size)
    ]


class TestDeepseekV41DataParallelEncoder(CustomTestCase):
    def setUp(self):
        self.model = _Model()

    def test_every_rank_matches_the_replicated_encoder(self):
        # Grids not divisible by the downsample ratio exercise the rounded-up token count.
        for grids, idle_ranks in (
            ([(7, 10), (12, 12), (4, 5), (9, 14), (3, 3)], 0),
            ([(6, 9), (5, 4)], 2),
        ):
            with self.subTest(grids=grids):
                items = _items(grids)
                expected = self.model._encode_spans(items)
                results = _encode_on_every_rank(self.model, items, world_size=4)
                for spans, _ in results:
                    torch.testing.assert_close(spans, expected, rtol=0, atol=0)
                encoded = [rank_grids for _, rank_grids in results]
                self.assertEqual(
                    sorted(itertools.chain.from_iterable(encoded)), sorted(grids)
                )
                self.assertEqual(encoded.count([]), idle_ranks)

    def test_one_image_is_encoded_on_every_rank_without_a_gather(self):
        items = _items([(8, 11)])
        expected = self.model._encode_spans(items)
        for rank in range(4):
            spans, encoded = _encode(
                self.model, items, rank=rank, world_size=4, gather=_no_gather
            )
            torch.testing.assert_close(spans, expected, rtol=0, atol=0)
            self.assertEqual(encoded, [(8, 11)])

    def test_attention_tp_1_encodes_locally_without_a_gather(self):
        grids = [(7, 10), (4, 5), (9, 14)]
        items = _items(grids)
        expected = self.model._encode_spans(items)
        spans, encoded = _encode(
            self.model, items, rank=0, world_size=1, gather=_no_gather
        )
        torch.testing.assert_close(spans, expected, rtol=0, atol=0)
        self.assertEqual(encoded, grids)


if __name__ == "__main__":
    unittest.main()
