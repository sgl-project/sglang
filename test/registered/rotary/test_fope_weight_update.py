import copy
import unittest

import torch

from sglang.srt.layers.rotary_embedding.rope_variant import FourierRotaryEmbedding
from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import SpawnRanks, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=10, stage="nightly", runner_config="1-gpu-small")


def make_rope():
    with torch.device("cuda"):
        return FourierRotaryEmbedding(
            head_size=8,
            rotary_dim=8,
            max_position_embeddings=16,
            base=10000,
            is_neox_style=True,
            dtype=torch.float32,
            num_kv_heads=2,
            num_inv_freq=4,
            device="cuda",
        )


@unittest.skipUnless(torch.cuda.is_available(), "needs a GPU")
class TestFopeWeightUpdate(CustomTestCase):
    def setUp(self):
        self.addCleanup(reset_context)
        publish(
            ServerArgs(model_path="dummy", device="cuda"),
            role="test",
            ranks=SpawnRanks(world_rank=0),
        )

    @torch.inference_mode()
    def test_direct_update_reaches_eager_and_captured_forwards(self):
        """Updated FoPE coefficients reach forwards already captured as CUDA graphs."""
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                rope = make_rope()
                weights = {
                    name: torch.eye(4, device="cuda").repeat(2, 1, 1)
                    for name in ("cos_coef", "sin_coef")
                }
                rope.load_state_dict(weights)
                positions = torch.tensor([1, 3], device="cuda")
                query = torch.ones((2, 16), device="cuda", dtype=dtype)
                key = query.clone()
                rope(positions, query, key)
                cache = rope.cos_sin_cache

                weights = {name: weight * 2 for name, weight in weights.items()}
                reference = copy.deepcopy(rope)
                reference.load_state_dict(weights)
                expected = reference(positions, query, key)

                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    captured = rope(positions, query, key)

                updater = WeightUpdater(
                    tp_rank=0,
                    device="cuda",
                    gpu_id=0,
                    model_config=None,
                    custom_weight_loaders={},
                    get_model=lambda: rope,
                    update_model_fields=lambda **kwargs: None,
                    recapture_cuda_graph=lambda: None,
                    get_model_runner=lambda: None,
                )
                success, message = updater.update_weights_from_tensor(
                    list(weights.items()), load_format="direct"
                )
                self.assertTrue(success, message)
                graph.replay()
                eager = rope(positions, query, key)
                self.assertIs(rope.cos_sin_cache, cache)
                for outputs in (captured, eager):
                    for actual, wanted in zip(outputs, expected):
                        torch.testing.assert_close(actual, wanted, rtol=0, atol=0)


if __name__ == "__main__":
    unittest.main()
