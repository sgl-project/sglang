"""Speculative verify runs a custom logit processor on each row's own history."""

import itertools
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.speculative import eagle_utils
from sglang.srt.speculative.eagle_worker_common import accept_draft_tree
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small-amd")
from sglang.test.verify_custom_logit_utils import (
    _batch,
    _chain,
    _CountUp,
    _CountUpWithoutUncommitted,
    _host_tree,
    _logits,
    _sampling_info,
    _tree,
    _verify,
    _verify_input,
)

VOCAB = 32
ROOT = 1


class TestCustomLogitProcessorSync(CustomTestCase):
    def test_sync_without_the_barrier_for_a_first_row_only_processor_or_mixed(self):
        for name, processor, mixed_chunk, want in [
            ("EAGLE", _CountUpWithoutUncommitted(), False, True),
            ("EAGLE", _CountUp(), True, True),
        ]:
            batch = SimpleNamespace(
                sampling_info=_sampling_info(processor, greedy=True, device="cpu"),
                spec_algorithm=SpeculativeAlgorithm.from_string(name),
            )
            with self.subTest(
                algorithm=name,
                processor=type(processor).__name__,
                mixed_chunk=mixed_chunk,
            ):
                self.assertEqual(
                    ScheduleBatch.custom_logit_processor_needs_sync(
                        batch, mixed_chunk=mixed_chunk
                    ),
                    want,
                )


@unittest.skipUnless(torch.cuda.is_available(), "needs CUDA")
class TestTreeVerifyCustomLogitProcessor(CustomTestCase):
    def test_processor_sees_each_rows_uncommitted_ids_or_commits_one_token(self):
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
        ]
        # A processor reading uncommitted output ids accepts the whole path;
        # without the declaration, its request keeps the first token only.
        processors = [(_CountUp(), [2, 3, 4]), (_CountUpWithoutUncommitted(), [2])]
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
                verify_input = _verify_input(layout, kind=kind, bs=2)
                verify = _verify(batch, verify_input)
                logits, info = verify.adjust(
                    logits_output, host_tree=_host_tree(layout, 2), barrier=None
                )
                result = verify.commit(
                    accept_draft_tree(
                        batch,
                        logits,
                        info,
                        watermark=False,
                        verify_input=verify_input,
                        logits_output=logits_output,
                        speculative_runtime_hooks=None,
                    ),
                    logits_output=logits_output,
                )
                tokens = result.accept_tokens()
                self.assertEqual(
                    [
                        tokens[b, : result.accept_lens[b]].tolist()
                        for b in range(len(result.accept_lens))
                    ],
                    [accept, [2, 3, 4]],
                )


if __name__ == "__main__":
    unittest.main()
