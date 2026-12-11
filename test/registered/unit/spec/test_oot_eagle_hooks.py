import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.arg_groups.speculative_hook import _check_oot_speculative_algorithm
from sglang.srt.platforms.interface import PlatformCapabilities, SRTPlatform
from sglang.srt.speculative import eagle_utils, eagle_worker_v2
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

HOOK_MODULE = "sglang.srt.arg_groups.speculative_hook"
WORKER_MODULE = "sglang.srt.speculative.eagle_worker_v2"
DEVICE_FLAGS = ("_is_cuda", "_is_hip", "_is_musa", "_is_cpu", "_is_npu", "_is_xpu")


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
    def test_unsupported_out_of_tree_platform_is_rejected(self):
        with patch(f"{HOOK_MODULE}.current_platform", _platform(supported=False)):
            with self.assertRaisesRegex(ValueError, "EAGLE speculative decoding"):
                _check_oot_speculative_algorithm(algorithm="EAGLE", device="custom")


class TestOOTSpecGraphRunnerSelection(CustomTestCase):
    def _select(self, platform: Mock, oot_runner_cls):
        def builtin():
            raise KeyError("custom")  # an OOT device is not a key of the maps

        with patch.object(eagle_worker_v2, "current_platform", platform):
            return eagle_worker_v2._select_spec_graph_runner_cls(
                builtin_runner_cls=builtin, oot_runner_cls=oot_runner_cls
            )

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
            _specialized_graph_memory_usage={},
            _specialized_graph_time_usage={},
        )
        decode_cfg = SimpleNamespace(backend="custom")
        exec_cfg = SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode_cfg))
        )
        with contextlib.ExitStack() as stack:
            for flag in DEVICE_FLAGS:
                stack.enter_context(patch.object(eagle_worker_v2, flag, False))
            for name, value in (
                ("current_platform", platform),
                ("check_cuda_graph_backend", lambda *args: False),
                ("get_model", lambda: SimpleNamespace(model_impl="auto")),
                ("get_exec", lambda: exec_cfg),
                ("get_batch_sizes_to_capture", lambda runner: ([1], None)),
                ("get_available_gpu_memory", lambda *args: 0.0),
            ):
                stack.enter_context(patch.object(eagle_worker_v2, name, value))
            eagle_worker_v2.EagleDraftWorker._capture_cuda_graphs(worker)
        for phase, runner in runners.items():
            runner.assert_called_once_with(worker)
        self.assertIs(worker.cuda_graph_runner, runners["draft_decode"].return_value)
        self.assertIs(
            worker.cuda_graph_runner_for_draft_extend,
            runners["draft_extend"].return_value,
        )


class TestPlatformVerifySampling(CustomTestCase):
    def setUp(self):
        self.stack = contextlib.ExitStack()
        self.addCleanup(self.stack.close)
        for name in ("_is_cpu", "_is_hip", "_is_xpu"):
            self.stack.enter_context(patch.object(eagle_utils, name, False))
        self.platform = Mock(spec=SRTPlatform)
        self.stack.enter_context(
            patch.object(eagle_utils, "current_platform", self.platform)
        )
        self.spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=0.7,
            speculative_accept_threshold_acc=0.8,
        )
        self.coins = (torch.tensor([[0.1, 0.2]]), torch.tensor([0.3]))
        for name, value in (
            ("get_spec", lambda: self.spec),
            ("_chain_accept_applies", lambda **kw: False),
            ("_can_use_sparse_uno_tree_target_sampling", lambda *a: False),
            ("_PACKED_VERIFY_BCAST", False),
            ("_verify_coins", lambda **kw: self.coins),
            ("sampling_softmax", lambda x, **kw: torch.softmax(x, dim=-1)),
        ):
            self.stack.enter_context(patch.object(eagle_utils, name, value))
        self.stack.enter_context(
            patch(
                "sglang.srt.runtime_context.get_parallel",
                return_value=SimpleNamespace(tp_group=SimpleNamespace(world_size=1)),
            )
        )
        self.stack.enter_context(
            patch(
                "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
                return_value=False,
            )
        )
        self.stack.enter_context(
            patch("sglang.srt.speculative.spec_utils.SIMULATE_ACC_LEN", 0)
        )
        self.info = SimpleNamespace(
            facts=SimpleNamespace(
                all_greedy=False, need_top_p=True, need_top_k=True, need_min_p=False
            ),
            temperatures=torch.ones(1, 1),
            top_ps=torch.tensor([0.8]),
            top_ks=torch.tensor([2]),
        )
        self.verify = SimpleNamespace(
            draft_token_num=2,
            max_tree_depth=2,
            retrieve_index=torch.tensor([[0, 1]]),
            retrieve_next_token=torch.tensor([[1, -1]]),
            retrieve_next_sibling=torch.tensor([[-1, -1]]),
            draft_probs=torch.full((1, 2, 3), 1 / 3),
        )
        self.events = []
        self.k = Mock(
            side_effect=lambda probs, cutoffs: self.renorm("k", probs, cutoffs)
        )
        self.p = Mock(
            side_effect=lambda probs, cutoffs: self.renorm("p", probs, cutoffs)
        )
        self.platform.get_eagle_verify_top_k_renorm_fn.return_value = self.k
        self.platform.get_eagle_verify_top_p_renorm_fn.return_value = self.p
        self.stack.enter_context(patch.object(eagle_utils, "top_k_renorm_prob", None))
        self.stack.enter_context(patch.object(eagle_utils, "top_p_renorm_prob", None))
        self.stack.enter_context(
            patch.object(eagle_utils, "tree_speculative_sampling_target_only", None)
        )
        self.kernel = Mock(side_effect=self.sample)
        self.platform.get_speculative_target_only_sampling_fn.return_value = self.kernel
        self.logits = torch.tensor([[1.0, 2.0, 3.0], [3.0, 2.0, 1.0]])
        self.candidates = torch.tensor([[0, 1]])

    def renorm(self, name, probs, cutoffs):
        self.events.append(name)
        torch.testing.assert_close(
            cutoffs,
            (self.info.top_ks if name == "k" else self.info.top_ps).repeat_interleave(
                2
            ),
        )
        return probs + (1 if name == "p" else 2)

    def sample(self, **kw):
        self.events.append("sample")
        self.assertIs(kw["candidates"], self.candidates)
        for name in ("index", "next_token", "next_sibling"):
            self.assertIs(
                kw["retrive_" + name], getattr(self.verify, "retrieve_" + name)
            )
        self.assertIs(kw["uniform_samples"], self.coins[0])
        self.assertIs(kw["uniform_samples_for_final_sampling"], self.coins[1])
        self.assertEqual(
            (kw["threshold_single"], kw["threshold_acc"], kw["deterministic"]),
            (0.7, 0.8, True),
        )
        torch.testing.assert_close(
            kw["target_probs"],
            (torch.softmax(self.logits, dim=-1) + 3).reshape(1, 2, 3),
        )
        kw["predicts"].fill_(2)
        kw["accept_index"].fill_(0)
        kw["accept_token_num"].fill_(1)

    def run_verify(self):
        return eagle_utils._tree_accept(
            verify_input=self.verify,
            batch=SimpleNamespace(device="cpu", seq_lens=torch.tensor([3])),
            logits_output=SimpleNamespace(),
            next_token_logits=self.logits,
            vocab_shard=None,
            sampling_info=self.info,
            candidates=self.candidates,
            uno_target_max_top_k=None,
            watermark=False,
            simulated_acc_len=None,
            simulated_acc_len_rng=None,
            sparse_bonus_argmax=False,
            local_keys=None,
        )

    def test_platform_sampling_owns_scratch_and_uses_renorm(self):
        predict, accept_lens, accept_index = self.run_verify()
        self.kernel.assert_called_once()
        self.assertIsNone(self.kernel.call_args.kwargs["draft_probs"])
        self.platform.get_eagle_verify_top_k_renorm_fn.assert_called_once_with()
        self.platform.get_eagle_verify_top_p_renorm_fn.assert_called_once_with()
        self.assertEqual(self.events, ["p", "k", "sample"])
        self.assertTrue(torch.all(predict == 2))
        self.assertTrue(torch.all(accept_lens == 2))
        self.assertTrue(torch.all(accept_index == 0))

    def test_in_tree_kernels_have_priority_and_keep_scratch(self):
        with (
            patch.object(
                eagle_utils, "tree_speculative_sampling_target_only", self.kernel
            ),
            patch.object(eagle_utils, "top_k_renorm_prob", self.k),
            patch.object(eagle_utils, "top_p_renorm_prob", self.p),
        ):
            self.run_verify()
        self.kernel.assert_called_once()
        torch.testing.assert_close(
            self.kernel.call_args.kwargs["draft_probs"], torch.zeros(1, 2, 3)
        )
        self.platform.get_speculative_target_only_sampling_fn.assert_not_called()
        self.platform.get_eagle_verify_top_k_renorm_fn.assert_not_called()
        self.platform.get_eagle_verify_top_p_renorm_fn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
