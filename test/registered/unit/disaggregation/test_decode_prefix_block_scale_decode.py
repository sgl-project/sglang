"""PD decode publishes only uncached pages for block scales and compressed QSA."""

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
REQ_POOL_IDX = 3
PROMPT_PAGES = [5, 2, 7, 3]


def _queue(sent: dict) -> DecodePreallocQueue:
    queue = object.__new__(DecodePreallocQueue)
    slots = [page * PAGE_SIZE + i for page in PROMPT_PAGES for i in range(PAGE_SIZE)]
    req_to_token = torch.zeros((REQ_POOL_IDX + 1, len(slots)), dtype=torch.int32)
    req_to_token[REQ_POOL_IDX] = torch.tensor(slots)
    queue.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    queue.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=PAGE_SIZE,
        translate_kv_indices_for_transfer=lambda indices: indices,
    )
    queue.token_to_kv_pool = SimpleNamespace(page_size=PAGE_SIZE)
    queue.draft_token_to_kv_pool = None
    queue.scheduler = SimpleNamespace(enable_hisparse=False)
    queue.transfer_queue = SimpleNamespace(enable_staging=False)
    queue.kv_manager = SimpleNamespace(
        kv_args=SimpleNamespace(
            state_types=[
                StateType.BLOCK_SCALE,
                StateType.QSA_PENDING,
                StateType.QSA_COMPRESSED,
            ],
            state_sub_pools=[None] * 3,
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


@pytest.mark.parametrize(
    "prompt_len,cached_pages,l1_pages",
    [(16, 0, 0), (16, 2, 2), (16, 2, 1), (16, 4, 2), (13, 2, 1)],
)
def test_page_state_destinations_skip_the_decode_prefix(
    prompt_len, cached_pages, l1_pages
):
    sent = {}
    queue = _queue(sent)
    prefix_len = cached_pages * PAGE_SIZE
    req = SimpleNamespace(
        rid="block-scale",
        kv=ReqKvInfo(req_pool_idx=REQ_POOL_IDX, kv_allocated_len=prompt_len),
    )
    decode_req = object.__new__(DecodeRequest)
    decode_req.req = req

    # Rows awaiting HiCache restore can still point at an unrelated page.
    l1_len = l1_pages * PAGE_SIZE
    queue.req_to_token_pool.req_to_token[REQ_POOL_IDX, l1_len:prefix_len] = (
        99 * PAGE_SIZE
    )
    queue._publish_destination(
        decode_req,
        dst_kv_indices=torch.empty(0),
        prefix_len=l1_len,
        total_prefix_len=prefix_len,
        fill_len=prompt_len,
    )

    suffix = PROMPT_PAGES[cached_pages:]
    assert sent["decode_prefix_len"] == prefix_len
    np.testing.assert_array_equal(
        np.asarray(sent["kv_indices"]).reshape(-1)[::PAGE_SIZE] // PAGE_SIZE, suffix
    )
    scales, pending, compressed = sent["state_indices"]
    np.testing.assert_array_equal(scales, suffix)
    np.testing.assert_array_equal(pending, [req.kv.req_pool_idx])
    np.testing.assert_array_equal(compressed, suffix)
    # /server_info's decode_prefix_reuse counts what the publish started from.
    assert queue.published_destinations == 1
    assert queue.prefix_destinations == int(cached_pages > 0)
    assert queue.prefix_destination_tokens == prefix_len


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
