"""The k-pool split top-k verify graph: which runner captures it, which batch
replays it, and that only its capture asks the kernel to split."""

import contextlib
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.dsv4 import topk as topk_ops
from sglang.srt.environ import envs
from sglang.srt.layers.attention import graph_variants
from sglang.srt.layers.attention.dsa import kpool_fp8_index
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.graph_variants import (
    KPOOL_SPLIT_TOPK_MAX_ROWS,
    KPOOL_SPLIT_TOPK_MIN_POOL_LEN,
    KPOOL_TOPK_ONE_BLOCK,
    KPOOL_TOPK_SPLIT,
    KpoolSplitTopkGraphVariants,
    create_kpool_split_topk_graph_variants,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_utils.capture_mode import (
    _set_capture_attention_variant,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

KPOOL = 4
# The first token count whose pooled length exceeds the threshold.
MIN_SPLIT_SEQ_LEN = (KPOOL_SPLIT_TOPK_MIN_POOL_LEN + 1) * KPOOL
MAX_SEQ_LEN = 1 << 20


@contextlib.contextmanager
def _platform(*, gfx950=True, topk_v2=True, attn_dp=False, ragged_compact=False):
    with (
        patch("sglang.srt.utils.is_gfx95_supported", return_value=gfx950),
        patch(
            "sglang.srt.runtime_context.get_parallel",
            return_value=SimpleNamespace(attn_dp_enabled=attn_dp),
        ),
        patch(
            "sglang.srt.speculative.ragged_verify.ragged_verify_compact_enabled",
            return_value=ragged_compact,
        ),
        envs.SGLANG_OPT_USE_TOPK_V2.override(topk_v2),
    ):
        yield


def _create(**overrides):
    kwargs = dict(
        index_kpool=KPOOL,
        max_seq_len=MAX_SEQ_LEN,
        is_draft_runner=False,
        capture_forward_mode=ForwardMode.TARGET_VERIFY,
        captured_req_width=6,
    )
    kwargs.update(overrides)
    return create_kpool_split_topk_graph_variants(**kwargs)


class TestKpoolSplitTopkGraphVariants(CustomTestCase):
    def test_only_a_gfx950_target_verify_runner_captures_the_split_graph(self):
        """Any failed guard must leave the runner with main's single graph."""
        with _platform():
            variants = _create()
        self.assertEqual(
            variants, KpoolSplitTopkGraphVariants(min_split_seq_len=MIN_SPLIT_SEQ_LEN)
        )
        self.assertEqual(
            variants.capture_labels, (KPOOL_TOPK_ONE_BLOCK, KPOOL_TOPK_SPLIT)
        )
        # select() has a length for one-request batches only.
        self.assertEqual(variants.capture_batch_sizes, frozenset({1}))

        cases = {
            "not gfx950": (dict(gfx950=False), {}),
            "top-k v2 off": (dict(topk_v2=False), {}),
            "dp attention": (dict(attn_dp=True), {}),
            "compact ragged verify": (dict(ragged_compact=True), {}),
            "no k-pool": ({}, dict(index_kpool=1)),
            "draft runner": ({}, dict(is_draft_runner=True)),
            "decode": ({}, dict(capture_forward_mode=ForwardMode.DECODE)),
            "no verify rows": ({}, dict(captured_req_width=0)),
            "too many verify rows": (
                {},
                dict(captured_req_width=KPOOL_SPLIT_TOPK_MAX_ROWS + 1),
            ),
            # No request can reach a pooled length above the threshold.
            "short context": ({}, dict(max_seq_len=MIN_SPLIT_SEQ_LEN - 1)),
        }
        for name, (platform, overrides) in cases.items():
            with self.subTest(guard=name), _platform(**platform):
                self.assertIsNone(_create(**overrides))
        with _platform():
            self.assertIsNotNone(_create(max_seq_len=MIN_SPLIT_SEQ_LEN))

    def test_select_reads_only_the_one_request_host_bound(self):
        variants = KpoolSplitTopkGraphVariants(min_split_seq_len=MIN_SPLIT_SEQ_LEN)
        for bound, label in (
            (None, KPOOL_TOPK_ONE_BLOCK),  # several requests: no bound
            (MIN_SPLIT_SEQ_LEN - 1, KPOOL_TOPK_ONE_BLOCK),  # at the threshold
            (MIN_SPLIT_SEQ_LEN, KPOOL_TOPK_SPLIT),  # one pooled position above
            (MAX_SEQ_LEN, KPOOL_TOPK_SPLIT),
        ):
            with self.subTest(bound=bound):
                # Nothing else exists on the batch: a device read would raise.
                batch = SimpleNamespace(attention_kv_len_lower_bound=bound)
                self.assertEqual(variants.select(batch), label)

    def test_dsa_backend_offers_the_variants(self):
        backend = SimpleNamespace(
            dsa_index_kpool=KPOOL, max_kv_len=MAX_SEQ_LEN, _is_draft_runner=False
        )
        hook = DeepseekSparseAttnBackend.get_decode_graph_variants
        with _platform():
            self.assertEqual(
                hook(backend, ForwardMode.TARGET_VERIFY, 6),
                KpoolSplitTopkGraphVariants(min_split_seq_len=MIN_SPLIT_SEQ_LEN),
            )
            backend._is_draft_runner = True
            self.assertIsNone(hook(backend, ForwardMode.TARGET_VERIFY, 6))

    def test_only_the_split_graph_capture_requests_the_split(self):
        """The one line that turns the split on: the planned k-pool top-k passes
        the request under the split graph's capture label and never otherwise."""
        logits = torch.zeros(6, 8)
        try:
            for label, expected in (
                (KPOOL_TOPK_SPLIT, True),
                (KPOOL_TOPK_ONE_BLOCK, False),
                (graph_variants.DSA_SPARSE, False),
                (None, False),  # eager, and graphs without variants
            ):
                with (
                    self.subTest(label=label),
                    patch.object(topk_ops, "topk_transform_kpool_v2") as transform,
                ):
                    _set_capture_attention_variant(label)
                    kpool_fp8_index._kpool_topk_v2(
                        logits=logits,
                        group_lengths=torch.zeros(6, dtype=torch.int32),
                        pool_size=KPOOL,
                        topk=8,
                        page_table=None,
                        topk_offsets=None,
                        seq_lens=None,
                        out_rows=None,
                        topk_v2_plan=torch.zeros(7, 2, dtype=torch.int32),
                    )
                    self.assertIs(
                        transform.call_args.kwargs["split_long_rows"], expected
                    )
        finally:
            _set_capture_attention_variant(None)


if __name__ == "__main__":
    unittest.main()
