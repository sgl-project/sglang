import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
maybe_stub_sgl_kernel()

from sglang.srt.environ import envs
from sglang.srt.speculative import multi_layer_eagle_worker_v2 as worker_module


class TestParallelMtpBoundaryKv(CustomTestCase):
    def test_mimo_v2_repairs_only_request_private_history(self):
        worker = object.__new__(worker_module.MultiLayerEagleDraftWorker)
        worker.device = "cpu"
        worker.topk = 1
        worker.speculative_num_steps = 3
        worker.req_to_token_pool = SimpleNamespace(
            holds_state_slots=False,
            req_to_token=torch.zeros((1, 16), dtype=torch.int32),
        )
        model_config = SimpleNamespace(
            hidden_size=8,
            hf_config=SimpleNamespace(architectures=["MiMoV2MTP"]),
        )
        worker.draft_runner = SimpleNamespace(
            model_config=model_config,
            dtype=torch.float32,
            draft_attention_backend="fa4",
            runner_ids=SimpleNamespace(is_fused_draft=False),
        )
        worker.draft_runner_list = [worker.draft_runner]
        worker.target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model_config=model_config)
        )
        memory = SimpleNamespace(disable_radix_cache=True)
        with (
            patch.multiple(
                worker_module,
                get_memory=Mock(return_value=memory),
                get_schedule=Mock(
                    return_value=SimpleNamespace(chunked_prefill_size=-1)
                ),
                get_serving=Mock(
                    return_value=SimpleNamespace(enable_streaming_session=False)
                ),
                get_disagg=Mock(
                    return_value=SimpleNamespace(disaggregation_mode="null")
                ),
                attention_backends=Mock(return_value=("fa4", "fa4")),
                create=True,
            ),
            envs.SGLANG_ENABLE_MTP_BOUNDARY_KV_FIX.override(True),
        ):
            worker._init_boundary_kv_fix_state()
            self.assertEqual(worker.draft_extend_num_front_tokens, 2)
            self.assertEqual(worker.draft_extend_num_warmup_tokens, 0)
            self.assertIsNotNone(worker.boundary_kv_stash_tokens)

            memory.disable_radix_cache = False
            worker._init_boundary_kv_fix_state()
            self.assertEqual(worker.draft_extend_num_front_tokens, 0)
            self.assertIsNone(worker.boundary_kv_stash_tokens)


if __name__ == "__main__":
    unittest.main()
