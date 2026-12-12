import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.layers.moe import hash_topk
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestHashTopKCapture(unittest.TestCase):
    def test_capture_logical_routed_ids(self):
        logical = torch.tensor([[2, 3], [3, 1]], dtype=torch.int32)
        logits = torch.tensor([[0.0, 4.0, 2.0, 3.0], [1.0, 0.0, 3.0, 4.0]])
        tokens = torch.arange(2)
        router = SimpleNamespace(
            layer_id=1,
            is_draft=False,
            num_experts=4,
            num_shared_topk_slots=1,
            topk=3,
            tid2eid=logical,
            score_func="sigmoid",
            routed_scaling_factor=1.0,
            apply_routed_scaling_factor_on_output=False,
            _apply_waterfill=lambda output, rows: output,
        )
        router._forward_torch = lambda scores, ids: hash_topk.HashTopK._forward_torch(
            router, scores, ids
        )
        cap = Mock()
        rows = []
        cap.capture.side_effect = lambda layer_id, topk_indices: rows.append(
            (layer_id, topk_indices.clone())
        )
        with (
            patch.object(
                hash_topk, "resolve_routing_inputs", return_value=(None, None)
            ),
            patch.object(
                hash_topk.envs.SGLANG_OPT_USE_FUSED_HASH_TOPK, "get", return_value=False
            ),
            patch.object(
                hash_topk, "get_global_experts_capturer", return_value=cap
            ) as get_cap,
            patch.object(
                hash_topk, "has_per_rank_fused_shared_slots", return_value=False
            ),
            patch.object(
                hash_topk,
                "topk_ids_logical_to_physical",
                side_effect=lambda ids, *_: ids + 8,
            ),
            patch.object(hash_topk, "get_global_expert_distribution_recorder"),
        ):

            def run():
                return hash_topk.HashTopK.forward(router, logits, logits, tokens)

            target = run()
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0][0], 1)
            torch.testing.assert_close(rows[0][1], logical)
            torch.testing.assert_close(target.topk_ids[:, :2], logical + 8)
            router.is_draft = True
            run()
            get_cap.assert_called_once_with()
            router.is_draft = False
            get_cap.return_value = None
            disabled = run()
            self.assertEqual(len(rows), 1)
            torch.testing.assert_close(target.topk_ids, disabled.topk_ids)
            torch.testing.assert_close(target.topk_weights, disabled.topk_weights)
            get_cap.return_value = cap
            router.layer_id = None
            with self.assertRaisesRegex(RuntimeError, "layer_id"):
                run()


if __name__ == "__main__":
    unittest.main()
