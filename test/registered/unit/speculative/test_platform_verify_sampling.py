"""CPU coverage of the EAGLE verify sampling platform boundary."""

from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from torch.overrides import TorchFunctionMode

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.platforms.interface import SRTPlatform
from sglang.srt.speculative import eagle_utils

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class CountDraftZeros(TorchFunctionMode):
    def __init__(self):
        self.calls = 0

    def __torch_function__(self, func, types, args=(), kwargs=None):
        if func is torch.zeros_like and tuple(args[0].shape) == (1, 2, 3):
            self.calls += 1
        return func(*args, **(kwargs or {}))


class TestPlatformVerifySampling(CustomTestCase):
    def setUp(self):
        self.stack = ExitStack()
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
        self.stack.enter_context(
            patch.object(eagle_utils, "get_spec", return_value=self.spec)
        )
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
            patch.object(eagle_utils, "_chain_accept_applies", return_value=False)
        )
        self.stack.enter_context(
            patch.object(
                eagle_utils,
                "_can_use_sparse_uno_tree_target_sampling",
                return_value=False,
            )
        )
        self.stack.enter_context(
            patch.object(eagle_utils, "_PACKED_VERIFY_BCAST", False)
        )
        self.stack.enter_context(
            patch("sglang.srt.speculative.spec_utils.SIMULATE_ACC_LEN", 0)
        )
        self.coins = (torch.tensor([[0.1, 0.2]]), torch.tensor([0.3]))
        self.stack.enter_context(
            patch.object(eagle_utils, "_verify_coins", return_value=self.coins)
        )
        self.stack.enter_context(
            patch.object(
                eagle_utils,
                "sampling_softmax",
                side_effect=lambda x, **kw: torch.softmax(x, dim=-1),
            )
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
        counter = CountDraftZeros()
        with counter:
            predict, accept_lens, accept_index = self.run_verify()
        self.kernel.assert_called_once()
        self.assertIsNone(self.kernel.call_args.kwargs["draft_probs"])
        self.assertEqual(counter.calls, 0)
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
            counter = CountDraftZeros()
            with counter:
                self.run_verify()
        self.kernel.assert_called_once()
        torch.testing.assert_close(
            self.kernel.call_args.kwargs["draft_probs"], torch.zeros(1, 2, 3)
        )
        self.assertEqual(counter.calls, 1)
        self.platform.get_speculative_target_only_sampling_fn.assert_not_called()
        self.platform.get_eagle_verify_top_k_renorm_fn.assert_not_called()
        self.platform.get_eagle_verify_top_p_renorm_fn.assert_not_called()

    def test_partial_renorm_fallback_keeps_in_tree_top_k(self):
        in_tree_k = Mock(
            side_effect=lambda probs, cutoffs: self.renorm("k", probs, cutoffs)
        )
        with patch.object(eagle_utils, "top_k_renorm_prob", in_tree_k):
            self.run_verify()
        in_tree_k.assert_called_once()
        self.k.assert_not_called()
        self.p.assert_called_once()
        self.platform.get_eagle_verify_top_k_renorm_fn.assert_not_called()
        self.platform.get_eagle_verify_top_p_renorm_fn.assert_called_once_with()
        self.assertEqual(self.events, ["p", "k", "sample"])

    def test_partial_renorm_fallback_keeps_in_tree_top_p(self):
        in_tree_p = Mock(
            side_effect=lambda probs, cutoffs: self.renorm("p", probs, cutoffs)
        )
        with patch.object(eagle_utils, "top_p_renorm_prob", in_tree_p):
            self.run_verify()
        in_tree_p.assert_called_once()
        self.p.assert_not_called()
        self.k.assert_called_once()
        self.platform.get_eagle_verify_top_p_renorm_fn.assert_not_called()
        self.platform.get_eagle_verify_top_k_renorm_fn.assert_called_once_with()
        self.assertEqual(self.events, ["p", "k", "sample"])

    def test_rejection_sampling_preserves_draft_distribution(self):
        self.spec.speculative_use_rejection_sampling = True
        self.spec.speculative_use_block_verification = True
        with patch.object(
            eagle_utils, "chain_speculative_sampling_triton", self.kernel
        ):
            counter = CountDraftZeros()
            with counter:
                self.run_verify()
        self.kernel.assert_called_once()
        self.assertIs(
            self.kernel.call_args.kwargs["draft_probs"], self.verify.draft_probs
        )
        self.assertTrue(self.kernel.call_args.kwargs["block_verification"])
        self.assertEqual(counter.calls, 0)
        self.platform.get_speculative_target_only_sampling_fn.assert_not_called()


if __name__ == "__main__":
    import unittest

    unittest.main()
