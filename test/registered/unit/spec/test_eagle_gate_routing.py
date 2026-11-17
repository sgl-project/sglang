"""Gate-routing tests for EAGLE verify: sampling vs. greedy (argmax).

Guards the correctness contract of the ROCm fix in
``eagle_utils._verify_uses_greedy``: on every non-HIP platform the gate must
reduce byte-for-byte to the pre-patch predicate
(``is_all_greedy or is_cpu or is_hip or is_xpu``), and HIP may take the
sampling path only when the batch isn't all-greedy and either rejection sampling
is on or the draft is a chain (target-only Triton sampler). A regression that
forced greedy on CUDA, or that let a HIP tree draft sample without rejection
sampling, would turn a case here red. Pure-boolean logic, so it runs on CPU CI.
"""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.arg_groups.speculative_hook import (
    _should_auto_enable_hip_rejection_sampling,
)
from sglang.srt.environ import envs
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_utils import _verify_uses_greedy
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")


def _pre_patch_gate(is_all_greedy, is_cpu, is_hip, is_xpu):
    # eagle_utils.py gate before this PR. Non-HIP behavior must match this exactly.
    return is_all_greedy or is_cpu or is_hip or is_xpu


# (name, is_cpu, is_npu, is_hip, is_xpu); CUDA == no platform flag set.
_PLATFORMS = {
    "cuda": (False, False, False, False),
    "hip": (False, False, True, False),
    "cpu": (True, False, False, False),
    "npu": (False, True, False, False),
    "xpu": (False, False, False, True),
}


class TestEagleGateRouting(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._flag = envs.SGLANG_ROCM_CHAIN_TARGET_SAMPLING.override(True)
        self._flag.__enter__()
        self.addCleanup(self._flag.__exit__, None, None, None)

    def _gate(self, is_all_greedy, platform, use_rej, is_chain=False):
        is_cpu, _, is_hip, is_xpu = _PLATFORMS[platform]
        return _verify_uses_greedy(
            is_all_greedy=is_all_greedy,
            is_cpu=is_cpu,
            is_hip=is_hip,
            is_xpu=is_xpu,
            use_rejection_sampling=use_rej,
            is_chain=is_chain,
        )

    def test_non_hip_is_byte_identical_to_pre_patch(self):
        for platform, is_all_greedy, use_rej, is_chain in itertools.product(
            _PLATFORMS, (False, True), (False, True), (False, True)
        ):
            is_cpu, _, is_hip, is_xpu = _PLATFORMS[platform]
            if is_hip:
                continue
            got = self._gate(is_all_greedy, platform, use_rej, is_chain)
            expected = _pre_patch_gate(is_all_greedy, is_cpu, is_hip, is_xpu)
            self.assertEqual(
                got,
                expected,
                f"{platform} greedy={is_all_greedy} rej={use_rej}: gate diverged "
                f"from pre-patch ({got} != {expected})",
            )

    def test_hip_samples_only_with_rejection_and_non_greedy(self):
        # HIP tree drafts: sampling needs rejection sampling + not all-greedy.
        self.assertFalse(self._gate(False, "hip", True))
        # Every other HIP tree combination still commits greedy (argmax).
        self.assertTrue(self._gate(True, "hip", True))
        self.assertTrue(self._gate(True, "hip", False))
        self.assertTrue(self._gate(False, "hip", False))

    def test_default_off_retains_hip_greedy_fallback(self):
        with envs.SGLANG_ROCM_CHAIN_TARGET_SAMPLING.override(False):
            self.assertTrue(self._gate(False, "hip", False, is_chain=True))
            self.assertFalse(self._gate(False, "hip", True, is_chain=True))

    def test_hip_chain_samples_without_rejection_sampling(self):
        # A HIP chain (topk=1) draft takes the target-only Triton sampler.
        self.assertFalse(self._gate(False, "hip", False, is_chain=True))
        self.assertFalse(self._gate(False, "hip", True, is_chain=True))
        self.assertTrue(self._gate(True, "hip", False, is_chain=True))
        self.assertTrue(self._gate(True, "hip", True, is_chain=True))

    def test_cuda_and_npu_keyed_on_all_greedy_only(self):
        # Both sample whenever the batch isn't all-greedy, regardless of the flag.
        for platform in ("cuda", "npu"):
            self.assertFalse(self._gate(False, platform, False))
            self.assertFalse(self._gate(False, platform, True))
            self.assertTrue(self._gate(True, platform, False))
            self.assertTrue(self._gate(True, platform, True))


def _hip_verify(*, tree_topk, greedy):
    """Run eagle_sample as on HIP with spies on both sampling kernels."""
    verify_input = SimpleNamespace(
        draft_token=torch.tensor([4, 0, 1, 4, 2, 3]),
        draft_probs=None,
        retrieve_index=torch.arange(6).view(2, 3),
        retrieve_next_token=torch.tensor([[1, 2, -1], [1, 2, -1]]),
        retrieve_next_sibling=torch.full((2, 3), -1),
        custom_mask=None,
        positions=None,
        draft_token_num=3,
        max_tree_depth=3,
        tree_topk=tree_topk,
    )
    sampling_info = SimpleNamespace(
        temperatures=torch.full((2, 1), 0.7),
        top_ks=torch.ones(2, dtype=torch.int32),
        top_ps=torch.ones(2),
        acc_additive_penalties=None,
        acc_scaling_penalties=None,
        logit_bias=None,
        sampling_seed=None,
        facts=SimpleNamespace(
            all_greedy=greedy,
            need_top_k=False,
            need_top_p=False,
            need_min_p=False,
        ),
    )
    batch = SimpleNamespace(
        device=torch.device("cpu"),
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([7, 11]),
        sampling_info=sampling_info,
        req_pool_indices=torch.tensor([3, 7]),
        return_logprob=False,
    )
    logits = SimpleNamespace(
        next_token_logits=torch.randn(6, 5), next_token_logits_vocab_shard=None
    )
    verify = SimpleNamespace(
        batch=batch,
        adjust=lambda next_logits, candidates, *, tree: (next_logits, sampling_info),
        watermark=None,
    )
    spec = SimpleNamespace(
        speculative_use_rejection_sampling=False,
        speculative_use_block_verification=False,
        speculative_accept_threshold_single=1.0,
        speculative_accept_threshold_acc=1.0,
    )
    calls = []

    def spy(name):
        def sample(**kwargs):
            calls.append((name, kwargs))
            kwargs["predicts"].zero_()
            kwargs["accept_index"].fill_(-1)
            kwargs["accept_token_num"].zero_()

        return sample

    group = SimpleNamespace(world_size=1)
    parallel = SimpleNamespace(tp_group=group, attn_tp_group=group)
    with (
        patch.object(eagle_utils, "_is_cuda", False),
        patch.object(eagle_utils, "_is_cpu", False),
        patch.object(eagle_utils, "_is_hip", True),
        patch.object(eagle_utils, "_is_xpu", False),
        patch.object(eagle_utils, "get_spec", return_value=spec),
        patch.object(
            eagle_utils,
            "chain_speculative_sampling_target_only_triton",
            side_effect=spy("chain_target_only"),
        ),
        patch.object(
            eagle_utils,
            "tree_speculative_sampling_target_only",
            side_effect=spy("tree_target_only"),
        ),
        patch.object(
            eagle_utils,
            "verify_tree_greedy_func",
            side_effect=lambda **kw: (
                kw["predicts"],
                kw["accept_index"],
                kw["accept_token_num"],
            ),
        ),
        patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
        patch(
            "sglang.srt.layers.dp_attention.is_dp_attention_enabled",
            return_value=False,
        ),
    ):
        eagle_utils.eagle_sample(verify_input, verify, logits)
    return calls


class TestHipVerifyDispatch(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._flag = envs.SGLANG_ROCM_CHAIN_TARGET_SAMPLING.override(True)
        self._flag.__enter__()
        self.addCleanup(self._flag.__exit__, None, None, None)

    def test_chain_samples_with_target_only_triton(self):
        calls = _hip_verify(tree_topk=1, greedy=False)
        self.assertEqual([name for name, _ in calls], ["chain_target_only"])
        kwargs = calls[0][1]
        self.assertIsNone(kwargs["draft_probs"])
        self.assertEqual(tuple(kwargs["target_probs"].shape), (2, 3, 5))
        torch.testing.assert_close(
            kwargs["target_probs"].sum(-1), torch.ones(2, 3), rtol=0, atol=1e-5
        )

    def test_greedy_batch_and_tree_draft_stay_greedy(self):
        self.assertEqual(_hip_verify(tree_topk=1, greedy=True), [])
        self.assertEqual(_hip_verify(tree_topk=2, greedy=False), [])


def _hip_auto_enable(**overrides):
    kwargs = dict(
        is_hip=True,
        use_rejection_sampling=False,
        algorithm="EAGLE",
        token_map=None,
        eagle_topk=1,
        accept_threshold_single=1.0,
        accept_threshold_acc=1.0,
        enable_deterministic_inference=False,
    )
    kwargs.update(overrides)
    return _should_auto_enable_hip_rejection_sampling(**kwargs)


class TestHipAutoEnableRejectionSampling(CustomTestCase):
    def test_same_vocab_eagle_on_hip(self):
        self.assertTrue(_hip_auto_enable())

    def test_eagle3_stays_off(self):
        # Reduced hot-token vocab; stage-a test_basic_sanity_eagle3.
        self.assertFalse(_hip_auto_enable(algorithm="EAGLE3"))

    def test_token_map_stays_off(self):
        self.assertFalse(_hip_auto_enable(token_map="d2t.pt"))

    def test_cuda_never_flips(self):
        self.assertFalse(_hip_auto_enable(is_hip=False))

    def test_already_on_is_a_no_op(self):
        self.assertFalse(_hip_auto_enable(use_rejection_sampling=True))

    def test_simulate_acc_len_stays_off(self):
        # AgentX throughput overwrites accept after real verify; skip the
        # Triton chain sampler so HIP stays on the greedy argmax path.
        self.assertFalse(_hip_auto_enable(simulate_acc_len=3.39))
        self.assertTrue(_hip_auto_enable(simulate_acc_len=-1.0))


if __name__ == "__main__":
    unittest.main()
