"""Speculative verify runs a custom logit processor on each row's own history."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.sampling.custom_logit_processor import (
    ROW_PREFIX_KEY,
    CustomLogitProcessor,
)
from sglang.srt.sampling.sampling_batch_info import (
    ProcessorEntry,
    SamplingBatchInfo,
    SamplingFacts,
)
from sglang.srt.sampling.sampling_pipeline import VerifyStep
from sglang.srt.sampling.verify_accept import ChainAccept
from sglang.srt.speculative import dfly_worker_v2, eagle_utils
from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2
from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
from sglang.srt.speculative.host_verify_tree import HostVerifyTree
from sglang.srt.speculative.ngram_info import NgramVerifyInput
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="base-b", runner_config="1-gpu-small")

VOCAB = 32
ROOT = 1


class _CountUp(CustomLogitProcessor):
    """Forces the token after the last one the row sees, its draft prefix included."""

    supports_row_prefix = True

    def __call__(self, logits, custom_param_list):
        for i, params in enumerate(custom_param_list):
            req = params["__req__"]
            last = [*req.output_ids, *params.get(ROW_PREFIX_KEY, ())][-1]
            logits[i, :] = -float("inf")
            logits[i, last + 1] = 0.0
        return logits


class _CountUpWithoutRowPrefix(_CountUp):
    supports_row_prefix = False


def _chain():
    # root -> 2 -> 3; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 3],
        next_token=[1, 2, -1],
        next_sibling=[-1, -1, -1],
        argmax=[2, 3, 4],
    )


def _tree():
    # root -> {2 -> 3, 5}; the target logits favor 2, 3, then the bonus 4
    return dict(
        tokens=[ROOT, 2, 5, 3],
        next_token=[1, 3, -1, -1],
        next_sibling=[-1, 2, -1, -1],
        argmax=[2, 3, 9, 4],
    )


def _host_tree(layout, bs):
    return HostVerifyTree.from_host(
        torch.tensor([layout["next_token"]] * bs),
        torch.tensor([layout["next_sibling"]] * bs),
        torch.tensor([layout["tokens"]] * bs),
    )


def _sampling_info(processor, *, greedy, device):
    # Request 0 runs the processor after its committed output; request 1 has none.
    req = SimpleNamespace(output_ids=[5, ROOT])
    return SamplingBatchInfo(
        temperatures=torch.ones((2, 1), device=device),
        top_ps=torch.ones(2, device=device),
        top_ks=torch.full((2,), VOCAB, dtype=torch.int32, device=device),
        min_ps=torch.zeros(2, device=device),
        vocab_size=VOCAB,
        facts=SamplingFacts(
            all_greedy=greedy, any_greedy=greedy, custom_logit_processor=True
        ),
        custom_params=[{"__req__": req}, None],
        custom_logit_processor={
            0: ProcessorEntry(
                processor=processor,
                rows=[0],
                indices=torch.tensor([0], device=device),
            )
        },
        device=device,
    )


def _batch(processor, *, greedy, device):
    return SimpleNamespace(
        device=device,
        forward_mode=SimpleNamespace(is_idle=lambda: False),
        seq_lens=torch.tensor([7, 11], device=device),
        sampling_info=_sampling_info(processor, greedy=greedy, device=device),
        req_pool_indices=torch.tensor([3, 5], device=device),
        return_logprob=False,
    )


def _verify(batch):
    return VerifyStep(
        batch=batch,
        facts=batch.sampling_info.facts,
        watermark=None,
        watermark_full_mask=True,
    )


class TestFirstRowOnlyAccept(CustomTestCase):
    def _verify(self, first_row_only):
        verify = VerifyStep(
            batch=None,
            facts=SamplingFacts(custom_logit_processor=True),
            watermark=None,
            watermark_full_mask=True,
        )
        verify.first_row_only_indices = torch.tensor(first_row_only)
        return verify

    def test_first_row_only_chain_commits_one_token_and_counts_the_uncut_accept(self):
        """Request 0 accepted 2 drafts and was cut to one token, request 1 accepted
        none, request 2 is not first-row-only."""
        accept = ChainAccept(
            correct_len=torch.tensor([2, 0, 2]),
            bonus=torch.tensor([23, 31, 43]),
            cap_trim_lens=torch.tensor([1, 0, 0], dtype=torch.int32),
            commit_lens=torch.tensor([3, 1, 3], dtype=torch.int32),
            new_seq_lens=torch.tensor([13, 21, 33]),
            out_tokens=torch.tensor([[21, 22, 23], [31, 0, 0], [41, 42, 43]]),
        )
        self._verify([0, 1]).restrict_chain_accept_to_first_row(
            accept, prefix_lens=torch.tensor([10, 20, 30])
        )
        self.assertEqual(accept.commit_lens.tolist(), [1, 1, 3])
        self.assertEqual(accept.commit_lens.dtype, torch.int32)
        self.assertEqual(accept.bonus.tolist(), [21, 31, 43])
        self.assertEqual(accept.new_seq_lens.tolist(), [11, 21, 33])
        block_accept_lens = DSparkWorkerV2._block_accept_lens(
            SimpleNamespace(_verify_epilogue=None),
            accept=accept,
            folded_accept=False,
            bs=3,
        )
        self.assertEqual(block_accept_lens.tolist(), [4, 1, 3])


def _verify_input(layout, *, kind, bs):
    n = len(layout["tokens"])
    tensors = dict(
        draft_token=torch.tensor(layout["tokens"] * bs, device="cuda"),
        retrieve_index=torch.arange(bs * n, device="cuda").view(bs, n),
        retrieve_next_token=torch.tensor([layout["next_token"]] * bs, device="cuda"),
        retrieve_next_sibling=torch.tensor(
            [layout["next_sibling"]] * bs, device="cuda"
        ),
        custom_mask=torch.ones(bs * n * n, dtype=torch.bool, device="cuda"),
        positions=None,
    )
    if kind == "ngram":
        return NgramVerifyInput(draft_token_num=n, **tensors)
    return SimpleNamespace(
        draft_token_num=n,
        max_tree_depth=3,
        tree_topk=1 if kind == "eagle-chain" else 2,
        draft_probs=None,
        **tensors,
    )


def _logits(layout, bs, *, peak):
    n = len(layout["tokens"])
    logits = torch.zeros((bs * n, VOCAB), device="cuda")
    for b in range(bs):
        for i, token in enumerate(layout["argmax"]):
            logits[b * n + i, token] = peak
    return logits


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTreeVerifyCustomLogitProcessor(CustomTestCase):
    def test_processor_sees_each_row_prefix_or_commits_one_token(self):
        group = SimpleNamespace(world_size=1)
        parallel = SimpleNamespace(tp_group=group, attn_tp_group=group)
        spec = SimpleNamespace(
            speculative_use_rejection_sampling=False,
            speculative_use_block_verification=False,
            speculative_accept_threshold_single=1.0,
            speculative_accept_threshold_acc=1.0,
        )
        cases = [
            ("eagle-chain", _chain()),
            ("eagle-tree", _tree()),
            ("ngram", _tree()),
        ]
        # A row-prefix processor accepts the whole path; without the declaration,
        # its request keeps the first token only.
        processors = [(_CountUp(), [2, 3, 4]), (_CountUpWithoutRowPrefix(), [2])]
        for (kind, layout), ((processor, accept), greedy) in itertools.product(
            cases, itertools.product(processors, (True, False))
        ):
            with (
                self.subTest(
                    kind=kind,
                    greedy=greedy,
                    processor=type(processor).__name__,
                ),
                patch.object(eagle_utils, "get_spec", return_value=spec),
                patch("sglang.srt.runtime_context.get_parallel", return_value=parallel),
            ):
                batch = _batch(processor, greedy=greedy, device="cuda")
                # peaked so that temperature sampling is deterministic
                logits_output = LogitsProcessorOutput(
                    next_token_logits=_logits(layout, 2, peak=50.0)
                )
                verify = _verify(batch)
                verify_input = _verify_input(layout, kind=kind, bs=2)
                result = verify.run(
                    logits_output,
                    tree=verify_input,
                    host_tree=_host_tree(layout, 2),
                    barrier=None,
                    accept_core=lambda logits, info: accept_draft_tree(
                        verify,
                        logits,
                        info,
                        verify_input=verify_input,
                        logits_output=logits_output,
                        speculative_runtime_hooks=None,
                    ),
                )
                tokens = result.accept_tokens()
                self.assertEqual(
                    [
                        tokens[b, : result.accept_lens[b]].tolist()
                        for b in range(len(result.accept_lens))
                    ],
                    [accept, [2, 3, 4]],
                )


class _PrefixRecorder(_CountUp):
    def __init__(self, supports_row_prefix):
        self.supports_row_prefix = supports_row_prefix
        self.seen_prefixes = []

    def __call__(self, logits, custom_param_list):
        for params in custom_param_list:
            if params is not None and "__req__" in params:
                self.seen_prefixes.append(params.get(ROW_PREFIX_KEY))
        return super().__call__(logits, custom_param_list)


class TestDFlyChainVerifyWithoutTree(unittest.TestCase):
    def test_missing_host_tree_uses_each_chain_row_history(self):
        draft_tokens = torch.tensor([[ROOT, 2, 3], [ROOT, 2, 3]])
        out_tokens = torch.tensor([[2, 3, 4], [2, 3, 4]])
        for supports_row_prefix in (True, False):
            with self.subTest(supports_row_prefix=supports_row_prefix):
                processor = _PrefixRecorder(supports_row_prefix)
                batch = _batch(processor, greedy=True, device="cpu")
                verify = VerifyStep(
                    batch=batch,
                    facts=batch.sampling_info.facts,
                    watermark=None,
                    watermark_full_mask=True,
                )
                # DFLY goes directly to adjust without building a host tree.
                verify.adjust(torch.zeros((6, VOCAB)), draft_tokens)

                expected_prefixes = (
                    [[], [2], [2, 3]] if supports_row_prefix else [None]
                )
                self.assertEqual(processor.seen_prefixes, expected_prefixes)
                if supports_row_prefix:
                    self.assertTrue(
                        verify.first_row_only_indices is None
                        or verify.first_row_only_indices.numel() == 0
                    )
                else:
                    self.assertEqual(verify.first_row_only_indices.tolist(), [0])

                accept = ChainAccept(
                    correct_len=torch.tensor([2, 2]),
                    bonus=torch.tensor([4, 4]),
                    commit_lens=torch.tensor([3, 3]),
                    out_tokens=out_tokens,
                    new_seq_lens=torch.tensor([5, 5]) + torch.tensor([3, 3]),
                )
                verify.restrict_chain_accept_to_first_row(
                    accept, prefix_lens=torch.tensor([5, 5])
                )
                self.assertEqual(
                    accept.commit_lens.tolist(),
                    [3, 3] if supports_row_prefix else [1, 3],
                )
                self.assertEqual(
                    accept.bonus.tolist(), [4, 4] if supports_row_prefix else [2, 4]
                )
                self.assertEqual(
                    accept.new_seq_lens.tolist(),
                    [8, 8] if supports_row_prefix else [6, 8],
                )


class _CpuSeqLens(torch.Tensor):
    def record_stream(self, _stream):
        pass


class _RecordingDFlyState:
    def write(self, *, req_pool_indices, hidden, topk):
        self.req_pool_indices = req_pool_indices.clone()
        self.hidden = hidden.clone()
        self.topk = topk.clone()


class TestDFlyForwardCommittedState(unittest.TestCase):
    def test_unrestricted_chain_keeps_the_original_hidden_row(self):
        self._check_forward_state(supports_row_prefix=True)

    def test_legacy_restriction_commits_the_same_hidden_row_and_length(self):
        self._check_forward_state(supports_row_prefix=False)

    def _check_forward_state(self, supports_row_prefix):
        # Both requests fully accept the candidate chain. Only request 0 has a
        # processor; its legacy variant must then restrict accept and state alike.
        processor = _CountUp() if supports_row_prefix else _CountUpWithoutRowPrefix()
        batch = _batch(processor, greedy=True, device="cpu")
        batch.seq_lens = torch.tensor([7, 11]).as_subclass(_CpuSeqLens)
        batch.spec_info = dfly_worker_v2.make_draft_input_v2(
            bonus_tokens=torch.tensor([ROOT, ROOT]),
            new_seq_lens=batch.seq_lens + 4,
        )
        candidates = torch.tensor([[ROOT, 2, 2, 2], [ROOT, 2, 2, 2]])
        verify = VerifyStep(
            batch=batch,
            facts=batch.sampling_info.facts,
            watermark=None,
            watermark_full_mask=False,
        )
        # Seed the real no-tree chain fallback decision before isolating the
        # target model and accept kernels from the forward-path state assertions.
        verify.adjust(torch.zeros((8, VOCAB)), candidates)
        if supports_row_prefix:
            self.assertTrue(
                verify.first_row_only_indices is None
                or verify.first_row_only_indices.numel() == 0
            )
        else:
            self.assertEqual(verify.first_row_only_indices.tolist(), [0])

        target_out = SimpleNamespace(
            logits_output=SimpleNamespace(
                next_token_logits=torch.zeros((8, VOCAB)),
                hidden_states=torch.arange(100, 108, dtype=torch.float32)[:, None],
            ),
            can_run_cuda_graph=False,
            routed_experts_output=None,
            indexer_topk_output=None,
            kv_weight_version_record=None,
        )
        worker = dfly_worker_v2.DFlyWorkerV2.__new__(dfly_worker_v2.DFlyWorkerV2)
        worker._target_worker = SimpleNamespace(
            forward_batch_generation=lambda **_kwargs: target_out
        )
        worker.model_runner = SimpleNamespace(
            sampling_pipeline=SimpleNamespace(
                plan_verify=lambda _batch, watermark_full_mask: verify
            ),
            model=SimpleNamespace(model=SimpleNamespace(engram_hasher=None)),
        )
        worker.device = "cpu"
        worker.block_size = 4
        worker.dfly = SimpleNamespace(candidates_out=candidates.reshape(-1).clone())
        worker.state = _RecordingDFlyState()
        worker._topk_capture = torch.arange(8, dtype=torch.int32)[None, :, None]

        raw_commit_lens = torch.tensor([4, 4], dtype=torch.int32)
        out_tokens = torch.tensor([[ROOT, 2, 2, 2, 20]]).repeat(2, 1)
        with (
            patch.object(worker, "_prepare_verify", return_value=object()),
            patch.object(
                worker,
                "_accept",
                return_value=(torch.tensor([3, 3]), torch.tensor([20, 20]), None),
            ),
            patch.object(
                dfly_worker_v2,
                "commit_accept",
                return_value=(out_tokens, raw_commit_lens),
            ),
            patch.object(dfly_worker_v2, "SIMULATE_ACC_LEN", 0),
            patch("torch.cuda.current_stream", return_value=None),
        ):
            result = worker._forward_decode(batch, on_publish=None)

        expected_lens = [4, 4] if supports_row_prefix else [1, 4]
        expected_hidden = (
            [[103.0], [107.0]] if supports_row_prefix else [[100.0], [107.0]]
        )
        expected_topk = [[3, 7]] if supports_row_prefix else [[0, 7]]
        expected_bonus = [20, 20] if supports_row_prefix else [ROOT, 20]
        self.assertEqual(result.accept_lens.tolist(), expected_lens)
        self.assertEqual(
            result.new_seq_lens.tolist(),
            [11, 15] if supports_row_prefix else [8, 15],
        )
        self.assertEqual(result.next_draft_input.bonus_tokens.tolist(), expected_bonus)
        self.assertEqual(
            result.next_draft_input.new_seq_lens.tolist(),
            result.new_seq_lens.tolist(),
        )
        self.assertEqual(worker.state.hidden.tolist(), expected_hidden)
        self.assertEqual(worker.state.topk[:, :, 0].tolist(), expected_topk)


if __name__ == "__main__":
    unittest.main()
