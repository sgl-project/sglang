"""Draft workers share target embeddings/lm_head during __init__, before KV sizing."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest import mock

from sglang.srt.environ import envs
from sglang.srt.runtime_context import get_context
from sglang.srt.speculative import eagle_worker_v2 as eagle
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as multi_layer
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


class TestDraftEmbedShareTiming(CustomTestCase):
    def _override_spec_args(self, *, multi_layer_eagle: bool):
        override = get_context().override_server_args(
            speculative_algorithm="EAGLE",
            enable_multi_layer_eagle=multi_layer_eagle,
            speculative_num_steps=2,
            speculative_eagle_topk=1,
            speculative_num_draft_tokens=3,
        )
        override.install()
        self.addCleanup(override.restore)

    def test_eagle_draft_worker_shares_embed_and_head_in_init_not_alloc(self):
        self._override_spec_args(multi_layer_eagle=False)
        events = []

        fake_draft_runner = SimpleNamespace(token_to_kv_pool=object())
        target_worker = SimpleNamespace(
            random_seed=0,
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(context_len=128),
                spec_aux_config=SimpleNamespace(draft_model_config=SimpleNamespace()),
            ),
        )

        with (
            envs.SGLANG_ENABLE_EMBED_REPLICATION.override(False),
            mock.patch.object(
                eagle, "build_draft_model_runner", return_value=fake_draft_runner
            ),
            mock.patch.object(
                eagle,
                "alloc_draft_runner_memory_pool",
                side_effect=lambda *_, **__: events.append("alloc_memory_pool"),
            ),
            mock.patch.object(eagle, "model_draft_parallel_spec", return_value=None),
            mock.patch.object(
                eagle, "resolve_draft_parallel_layout", return_value=None
            ),
            mock.patch.object(eagle, "get_pp_stage_load_group", return_value=None),
            mock.patch.object(
                eagle, "draft_tp_context", lambda _layout: contextlib.nullcontext()
            ),
            mock.patch.object(eagle, "draft_pp_context", contextlib.nullcontext),
            mock.patch.object(eagle, "default_tree_mask_mode", return_value=None),
            mock.patch.object(
                eagle, "get_plan_stream", return_value=(None, contextlib.nullcontext())
            ),
            mock.patch.object(eagle, "check_draft_branch_tail_copy"),
            mock.patch.object(eagle.EagleDraftWorker, "_rebuild_topk1_chain_buffers"),
            mock.patch.object(eagle.EagleDraftWorker, "_init_dsa_index_share_state"),
            mock.patch.object(
                eagle.EagleDraftWorker,
                "_can_split_prefill_draft_extend",
                return_value=False,
            ),
            mock.patch.object(
                eagle.EagleDraftWorker, "_init_draft_probs_vocab_scatter"
            ),
            mock.patch.object(
                eagle.EagleDraftWorker,
                "init_token_map",
                side_effect=lambda: events.append("init_token_map"),
            ),
            mock.patch.object(
                eagle.EagleDraftWorker,
                "init_lm_head",
                side_effect=lambda: events.append("init_lm_head"),
            ),
        ):
            worker = eagle.EagleDraftWorker(
                server_args=None,
                gpu_id=0,
                nccl_port=0,
                target_worker=target_worker,
            )
            self.assertEqual(events, ["init_token_map", "init_lm_head"])

            worker.alloc_memory_pool()
            self.assertEqual(
                events, ["init_token_map", "init_lm_head", "alloc_memory_pool"]
            )

    def test_multi_layer_eagle_draft_worker_shares_embed_and_head_in_init_not_alloc(
        self,
    ):
        self._override_spec_args(multi_layer_eagle=True)
        events = []

        draft_model_config = SimpleNamespace(
            hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLMNextN"])
        )
        fake_draft_runners = [
            SimpleNamespace(
                token_to_kv_pool=object(),
                model=SimpleNamespace(),
                model_config=draft_model_config,
            ),
            SimpleNamespace(
                token_to_kv_pool=object(),
                model=SimpleNamespace(),
                model_config=draft_model_config,
            ),
        ]
        target_worker = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=32),
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(context_len=128),
            ),
        )

        with (
            mock.patch.object(
                multi_layer,
                "build_draft_model_runners",
                return_value=fake_draft_runners,
            ),
            mock.patch.object(
                multi_layer,
                "alloc_draft_runner_memory_pool",
                side_effect=lambda *_, **__: events.append("alloc_memory_pool"),
            ),
            mock.patch.object(
                multi_layer, "resolve_draft_parallel_layout", return_value=None
            ),
            mock.patch.object(
                multi_layer,
                "draft_tp_context",
                lambda _layout: contextlib.nullcontext(),
            ),
            mock.patch.object(multi_layer, "draft_pp_context", contextlib.nullcontext),
            mock.patch.object(multi_layer, "default_tree_mask_mode", return_value=None),
            mock.patch.object(
                multi_layer,
                "get_plan_stream",
                return_value=(None, contextlib.nullcontext()),
            ),
            mock.patch.object(multi_layer, "check_draft_branch_tail_copy"),
            mock.patch.object(
                multi_layer, "build_topk1_chain_buffers", return_value=(None, None)
            ),
            mock.patch.object(
                multi_layer.MultiLayerEagleDraftWorker, "_init_boundary_kv_fix_state"
            ),
            mock.patch.object(
                multi_layer.MultiLayerEagleDraftWorker,
                "init_lm_head",
                side_effect=lambda: events.append("init_lm_head"),
            ),
        ):
            worker = multi_layer.MultiLayerEagleDraftWorker(
                server_args=None,
                gpu_id=0,
                nccl_port=0,
                target_worker=target_worker,
            )
            self.assertEqual(events, ["init_lm_head"])

            worker.alloc_memory_pool()
            self.assertEqual(events, ["init_lm_head", "alloc_memory_pool"])


if __name__ == "__main__":
    unittest.main()
