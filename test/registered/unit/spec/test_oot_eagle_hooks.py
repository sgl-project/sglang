import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.model_executor import graph_memory_usage
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_draft_extend, eagle_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
DEVICE_FLAGS = (
    "_is_cuda",
    "_is_hip",
    "_is_musa",
    "_is_cpu",
    "_is_npu",
    "_is_xpu",
    "_is_mlu",
)


def _platform(
    *,
    out_of_tree: bool = True,
    supported: bool = True,
    worker_cls=None,
    graph: bool = True,
) -> Mock:
    platform = Mock(spec=SRTPlatform)
    platform.capabilities = PlatformCapabilities(graph_capture=graph)
    platform.device_name = "custom"
    platform.is_out_of_tree.return_value = out_of_tree
    platform.supports_speculative_algorithm.return_value = supported
    platform.get_speculative_worker_cls.return_value = worker_cls
    return platform


class TestOOTEagleAlgorithmGate(CustomTestCase):
    def test_unsupported_algorithm_is_rejected_after_alias_resolution(self):
        for out_of_tree in (True, False):
            with self.subTest(out_of_tree=out_of_tree):
                platform = _platform(out_of_tree=out_of_tree, supported=False)
                args = ServerArgs(
                    model_path="dummy", device="cuda", speculative_algorithm="NEXTN"
                )
                with patch(f"{HOOK_MODULE}.current_platform", platform):
                    with self.assertRaisesRegex(
                        ValueError, "EAGLE speculative decoding"
                    ):
                        handle_speculative_decoding(args)
                platform.supports_speculative_algorithm.assert_called_once_with("EAGLE")


class TestOOTSpecGraphRunnerSelection(CustomTestCase):
    def test_out_of_tree_draft_graphs_come_from_the_platform(self):
        """An OOT device name used to index the device-keyed runner maps (KeyError)."""
        platform = _platform()
        runners = {
            phase: Mock(name=phase) for phase in ("draft_decode", "draft_extend")
        }
        platform.get_speculative_graph_runner_cls.side_effect = (
            lambda algorithm, phase: runners[phase]
        )
        worker = SimpleNamespace(
            speculative_algorithm=SpeculativeAlgorithm.EAGLE,
            speculative_num_steps=3,
            speculative_num_draft_tokens=4,
            topk=1,
            target_worker=SimpleNamespace(device="custom"),
            draft_runner=None,
            device="custom",
            gpu_id=0,
            draft_attn_backend=object(),
            draft_extend_attn_backend=object(),
            hot_token_id=None,
            draft_runtime=None,
            seed_dsa_topk_from_draft_extend=False,
            dsa_seed_topk_width=None,
            vocab_shard_draft=False,
        )
        decode_cfg = SimpleNamespace(backend="custom")
        exec_cfg = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode_cfg))
        )
        with contextlib.ExitStack() as stack:
            for mod in (eagle_worker_v2, eagle_draft_extend):
                for flag in DEVICE_FLAGS:
                    if hasattr(mod, flag):
                        stack.enter_context(patch.object(mod, flag, False))
                for name, value in (
                    ("current_platform", platform),
                    ("check_cuda_graph_backend", lambda *args: False),
                    ("get_model", lambda: SimpleNamespace(model_impl="auto")),
                    ("get_exec", lambda: exec_cfg),
                    ("get_batch_sizes_to_capture", lambda runner: ([1], None)),
                ):
                    if hasattr(mod, name):
                        stack.enter_context(patch.object(mod, name, value))
            stack.enter_context(
                patch.object(
                    graph_memory_usage,
                    "get_available_gpu_memory",
                    lambda *args, **kwargs: 0.0,
                )
            )
            eagle_worker_v2.EAGLEWorkerV2._capture_cuda_graphs(worker)
        runners["draft_decode"].assert_called_once_with(worker)
        runners["draft_extend"].assert_called_once_with(
            eagle_draft_extend.DraftExtendHost(
                draft_runner=worker.draft_runner,
                draft_extend_attn_backend=worker.draft_extend_attn_backend,
                speculative_algorithm=worker.speculative_algorithm,
                topk=worker.topk,
                hot_token_id=worker.hot_token_id,
                draft_runtime=worker.draft_runtime,
                seed_dsa_topk_from_draft_extend=worker.seed_dsa_topk_from_draft_extend,
                dsa_seed_topk_width=worker.dsa_seed_topk_width,
            )
        )
        self.assertIs(worker.cuda_graph_runner, runners["draft_decode"].return_value)
        self.assertIs(
            worker.cuda_graph_runner_for_draft_extend,
            runners["draft_extend"].return_value,
        )


if __name__ == "__main__":
    unittest.main()
