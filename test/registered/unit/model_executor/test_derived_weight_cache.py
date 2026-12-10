"""Online updates must reject model-owned derived buffers before writing."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.model_executor.model_runner_components.weight_updater import (
    WeightUpdater,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=9, suite="base-a-test-cpu")


class TestDerivedWeightCache(unittest.TestCase):
    def test_nested_model_cache_rejects_updates(self):
        model = torch.nn.Sequential(
            torch.nn.Linear(2, 2, bias=False, device="cpu"),
            torch.nn.Sequential(torch.nn.Module()),
        )
        model[1][0]._derived_weight_cache_error = "derived scales require restart"
        original = model[0].weight.detach().clone()
        updater = WeightUpdater(
            tp_rank=0,
            device="cpu",
            gpu_id=0,
            model_config=None,
            custom_weight_loaders={},
            get_model=lambda: model,
            update_model_fields=lambda *args, **kwargs: None,
            recapture_cuda_graph=lambda: None,
            get_model_runner=lambda: None,
        )
        with patch(
            "sglang.srt.model_executor.model_runner_components.weight_updater.get_model",
            return_value=SimpleNamespace(weight_cache_mode="off"),
        ):
            self.assertEqual(
                updater.update_weights_from_tensor(
                    [("0.weight", torch.zeros_like(original))], load_format="direct"
                ),
                (False, "derived scales require restart"),
            )
        self.assertTrue(torch.equal(model[0].weight, original))

    def test_dflash_token_map_rejects_target_updates_on_every_stage(self):
        """Target runners reject on every stage (earlier pipeline stages host no
        draft); draft runners and drafts that ignore the map do not."""
        from sglang.srt.model_executor.model_runner_components import weight_updater

        model = torch.nn.Sequential(torch.nn.Linear(2, 2, bias=False, device="cpu"))
        original = model[0].weight.detach().clone()

        def make_updater(is_draft):
            return WeightUpdater(
                tp_rank=0,
                device="cpu",
                gpu_id=0,
                model_config=None,
                custom_weight_loaders={},
                get_model=lambda: model,
                update_model_fields=lambda *args, **kwargs: None,
                recapture_cuda_graph=lambda: None,
                get_model_runner=lambda: SimpleNamespace(is_draft_worker=is_draft),
            )

        context = SimpleNamespace(is_config_namespace_published=lambda name: True)
        for algorithm, token_map, copies_head, is_draft, rejected in (
            ("DFLASH", "map.pt", True, False, True),
            ("DFLASH", "map.pt", True, True, False),
            ("DFLASH", "map.pt", False, False, False),
            ("DFLASH", None, True, False, False),
            ("EAGLE", "map.pt", True, False, False),
        ):
            spec = SimpleNamespace(
                speculative_algorithm=algorithm,
                speculative_token_map=token_map,
                speculative_draft_model_path="draft",
                speculative_draft_model_revision=None,
            )
            updater = make_updater(is_draft)
            with (
                self.subTest(
                    algorithm=algorithm,
                    token_map=token_map,
                    copies_head=copies_head,
                    is_draft=is_draft,
                ),
                patch.object(weight_updater, "get_context", return_value=context),
                patch.object(weight_updater, "get_spec", return_value=spec),
                patch.object(
                    weight_updater,
                    "_dflash_draft_copies_target_head",
                    return_value=copies_head,
                ),
            ):
                error = weight_updater._derived_cache_rejection(updater)
                self.assertEqual(error is not None, rejected)
                if rejected:
                    with patch.object(
                        weight_updater,
                        "get_model",
                        return_value=SimpleNamespace(weight_cache_mode="off"),
                    ):
                        ok, message = updater.update_weights_from_tensor(
                            [("0.weight", torch.zeros_like(original))],
                            load_format="direct",
                        )
                    self.assertFalse(ok)
                    self.assertIn("--speculative-token-map", message)
        self.assertTrue(torch.equal(model[0].weight, original))

    def test_only_dflash2_drafts_copy_the_target_head(self):
        from sglang.srt.model_executor.model_runner_components import weight_updater

        for architectures, copies in (
            (["DFlash2DraftModel"], True),
            (["DFlash2BeamDraftModel"], True),
            (["DFlashDraftModel"], False),
            (None, False),
        ):
            weight_updater._dflash_draft_copies_target_head.cache_clear()
            with (
                self.subTest(architectures=architectures),
                patch(
                    "sglang.srt.hf_transformers.get_config",
                    return_value=SimpleNamespace(architectures=architectures),
                ),
                patch.object(
                    weight_updater,
                    "get_model",
                    return_value=SimpleNamespace(trust_remote_code=False),
                ),
            ):
                self.assertEqual(
                    weight_updater._dflash_draft_copies_target_head("draft", None),
                    copies,
                )
        weight_updater._dflash_draft_copies_target_head.cache_clear()

    def test_direct_update_error_only_blocks_the_direct_format(self):
        model = torch.nn.Sequential(torch.nn.Module())
        model[0]._direct_weight_update_error = "no direct"
        loaded = []
        model.load_weights = loaded.append
        stub = SimpleNamespace(
            get_model=lambda: model,
            device="cpu",
            custom_weight_loaders={},
            _assert_weight_cache_inactive=lambda _: None,
        )
        update = WeightUpdater.update_weights_from_tensor
        self.assertEqual(update(stub, [], load_format="direct"), (False, "no direct"))
        with get_parallel().override(tp_rank=0):
            self.assertTrue(update(stub, [], load_format=None)[0])
        self.assertEqual(loaded, [[]])


if __name__ == "__main__":
    unittest.main()
