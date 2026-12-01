"""Runtime selection of uniform QSA verify widths."""

from types import SimpleNamespace as NS
from unittest.mock import patch

import pytest

from sglang.srt.layers.attention.qsa.qsa_indexer import _shared_verify_query_width
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


@pytest.mark.parametrize("width", [1, 2, 3, 4, 5, 6, 7, 8, 13, 17, 33, 128])
def test_mtp_width_is_selected_automatically(width):
    batch = NS(spec_info=NS(topk=1, draft_token_num=width), ragged_verify_layout=None)
    with patch(
        "sglang.srt.layers.attention.qsa.qsa_indexer.is_batch_invariant_mode_enabled",
        return_value=False,
    ):
        assert _shared_verify_query_width(batch, True, 4, 128) == (
            width if width in (3, 4) else 1
        )
        batch.spec_info.num_tokens_per_req = width + 1
        assert _shared_verify_query_width(batch, True, 4, 128) == (
            width + 1 if width + 1 in (3, 4) else 1
        )


def test_nonuniform_and_nonverify_layouts_keep_the_original_path():
    batch = NS(spec_info=NS(topk=1, draft_token_num=4), ragged_verify_layout=None)
    with patch(
        "sglang.srt.layers.attention.qsa.qsa_indexer.is_batch_invariant_mode_enabled",
        return_value=False,
    ):
        assert _shared_verify_query_width(batch, False, 4, 128) == 1
        assert _shared_verify_query_width(batch, True, 8, 128) == 1
        batch.ragged_verify_layout = object()
        assert _shared_verify_query_width(batch, True, 4, 128) == 1
        batch.ragged_verify_layout = None
        batch.spec_info.topk = 2
        assert _shared_verify_query_width(batch, True, 4, 128) == 1
    batch.spec_info.topk = 1
    batch.spec_info.tree_topk = -1
    with patch(
        "sglang.srt.layers.attention.qsa.qsa_indexer.is_batch_invariant_mode_enabled",
        return_value=False,
    ):
        assert _shared_verify_query_width(batch, True, 4, 128) == 1
    del batch.spec_info.tree_topk
    with patch(
        "sglang.srt.layers.attention.qsa.qsa_indexer.is_batch_invariant_mode_enabled",
        return_value=True,
    ):
        assert _shared_verify_query_width(batch, True, 4, 128) == 1


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
