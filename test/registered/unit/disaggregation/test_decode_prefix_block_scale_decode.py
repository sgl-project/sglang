"""PD decode publishes block-scale destinations only for the pages past its
cached prefix, page for page with what prefill sends
(test_decode_prefix_block_scale.py): a whole-prompt list would shift every
scale by the prefix."""

import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.decode import DecodePreallocQueue, DecodeRequest
from sglang.srt.managers.req import ReqKvInfo
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
# The request's pages in token order; their slots fill req_to_token row 0.
PROMPT_PAGES = [5, 2, 7, 3]


def _queue(sent: dict) -> DecodePreallocQueue:
    queue = object.__new__(DecodePreallocQueue)
    slots = [page * PAGE_SIZE + i for page in PROMPT_PAGES for i in range(PAGE_SIZE)]
    queue.req_to_token_pool = SimpleNamespace(req_to_token=torch.tensor([slots]))
    queue.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=PAGE_SIZE,
        translate_kv_indices_for_transfer=lambda indices: indices,
    )
    queue.token_to_kv_pool = SimpleNamespace(page_size=PAGE_SIZE)
    queue.draft_token_to_kv_pool = None
    queue.scheduler = SimpleNamespace(enable_hisparse=False, kv_checksum_computer=None)
    queue.transfer_queue = SimpleNamespace(enable_staging=False)
    queue.kv_manager = SimpleNamespace(
        kv_args=SimpleNamespace(
            state_types=[StateType.BLOCK_SCALE], state_sub_pools=[None]
        )
    )

    def _send_kv_metadata(decode_req, kv_indices, page_size, state_indices, **kwargs):
        sent.update(
            kv_indices=kv_indices,
            state_indices=state_indices,
            decode_prefix_len=kwargs["decode_prefix_len"],
        )

    queue._send_kv_metadata = _send_kv_metadata
    return queue


@pytest.mark.parametrize("cached_pages", [0, 2])
def test_block_scale_destinations_cover_only_the_pages_past_the_prefix(cached_pages):
    sent = {}
    queue = _queue(sent)
    prompt_len = len(PROMPT_PAGES) * PAGE_SIZE
    prefix_len = cached_pages * PAGE_SIZE
    req = SimpleNamespace(
        rid="block-scale",
        kv=ReqKvInfo(req_pool_idx=0, kv_allocated_len=prompt_len),
    )
    decode_req = object.__new__(DecodeRequest)
    decode_req.req = req

    queue._publish_destination(
        decode_req,
        dst_kv_indices=torch.empty(0),
        prefix_len=prefix_len,
        total_prefix_len=prefix_len,
        fill_len=prompt_len,
    )

    suffix = PROMPT_PAGES[cached_pages:]
    assert sent["decode_prefix_len"] == prefix_len
    np.testing.assert_array_equal(
        np.asarray(sent["kv_indices"]).reshape(-1)[::PAGE_SIZE] // PAGE_SIZE, suffix
    )
    assert len(sent["state_indices"]) == 1
    np.testing.assert_array_equal(sent["state_indices"][0], suffix)
    # /server_info's decode_prefix_reuse counts what the publish started from.
    assert queue.published_destinations == 1
    assert queue.prefix_destinations == int(cached_pages > 0)
    assert queue.prefix_destination_tokens == prefix_len


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
