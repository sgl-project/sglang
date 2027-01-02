import unittest
from unittest.mock import Mock, patch

from sglang.srt.arg_groups.speculative_hook import handle_speculative_decoding
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_draft_extend, eagle_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"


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

        class FakeDecodeRunner:
            pass

        class FakeExtendRunner:
            pass

        platform = _platform()
        runners = {
            "draft_decode": FakeDecodeRunner,
            "draft_extend": FakeExtendRunner,
        }
        platform.get_speculative_graph_runner_cls.side_effect = (
            lambda algorithm, phase: runners[phase] if algorithm == "EAGLE" else None
        )
        with (
            patch.object(eagle_worker_v2, "current_platform", platform),
            patch.object(eagle_draft_extend, "current_platform", platform),
        ):
            decode_cls = eagle_worker_v2._select_draft_decode_graph_runner_cls(
                target_device="custom",
                speculative_algorithm=SpeculativeAlgorithm.EAGLE,
                speculative_num_steps=3,
            )
            extend_cls = eagle_draft_extend._select_draft_extend_graph_runner_cls(
                target_device="custom",
                speculative_algorithm=SpeculativeAlgorithm.EAGLE,
                draft_attn_backend=object(),
                draft_extend_attn_backend=object(),
            )
        self.assertIs(decode_cls, FakeDecodeRunner)
        self.assertIs(extend_cls, FakeExtendRunner)


if __name__ == "__main__":
    unittest.main()
