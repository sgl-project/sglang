"""PD prefill sends only uncached pages for block scales and compressed QSA."""

import sys
from array import array
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest
import torch

from sglang.srt.disaggregation.base.conn import StateType
from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.disaggregation.prefill import SchedulerDisaggregationPrefillMixin
from sglang.srt.disaggregation.utils import MetadataBuffers, TransferBackend
from sglang.srt.managers.req import Req, ReqKvInfo
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

PAGE_SIZE = 4
REQ_POOL_IDX = 1
PROMPT_PAGES = [5, 2, 7, 3]


def _scheduler() -> SchedulerDisaggregationPrefillMixin:
    scheduler = SchedulerDisaggregationPrefillMixin()
    scheduler.enable_staging = False
    scheduler.disaggregation_mode = DisaggregationMode.PREFILL
    scheduler.transfer_backend = TransferBackend.MOONCAKE
    scheduler.token_to_kv_pool_allocator = SimpleNamespace(
        page_size=PAGE_SIZE,
        translate_kv_indices_for_transfer=lambda indices: indices,
        storage=None,
    )
    slots = [page * PAGE_SIZE + i for page in PROMPT_PAGES for i in range(PAGE_SIZE)]
    req_to_token = torch.zeros((REQ_POOL_IDX + 1, len(slots)), dtype=torch.int32)
    req_to_token[REQ_POOL_IDX] = torch.tensor(slots)
    scheduler.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    scheduler.disagg_prefill_bootstrap_queue = SimpleNamespace(
        kv_manager=SimpleNamespace(
            kv_args=SimpleNamespace(
                state_types=[
                    StateType.BLOCK_SCALE,
                    StateType.QSA_PENDING,
                    StateType.QSA_COMPRESSED,
                ],
                state_sub_pools=[None] * 3,
            )
        )
    )
    scheduler.disagg_metadata_buffers = MetadataBuffers(
        size=1,
        hidden_size=1,
        hidden_states_dtype=torch.float32,
        max_sampling_mask_tokens=1,
    )
    return scheduler


@pytest.mark.parametrize("host_indices", [False, True])
@pytest.mark.parametrize(
    "prompt_len,cached_pages", [(16, 0), (16, 2), (16, 4), (13, 2)]
)
def test_page_state_send_skips_the_decode_prefix(
    prompt_len, cached_pages, host_indices
):
    scheduler = _scheduler()
    req = Req("block-scale", "", array("q", range(prompt_len)), SamplingParams())
    req.kv = ReqKvInfo(req_pool_idx=REQ_POOL_IDX, kv_allocated_len=prompt_len)
    req.metadata_buffer_index = 0
    # A decode bootstraps from this prefill, so the metadata row is written.
    req.bootstrap_host = "decode"
    req.extend_end = prompt_len
    req.output_ids.append(2)
    req.disagg_decode_prefix_len = cached_pages * PAGE_SIZE
    req.start_send_idx = req.disagg_decode_prefix_len
    req.disagg_kv_sender = Mock()
    req.disagg_kv_sender.supports_host_tensor_indices = host_indices
    if host_indices:
        scheduler.device_module = Mock()
        req.disagg_kv_sender.kv_mgr = SimpleNamespace(
            kv_shard_size=1, enable_all_cp_ranks_for_transfer=False
        )

    scheduler._send_kv(req, prompt_len)

    req.disagg_kv_sender.send.assert_called_once()
    call = req.disagg_kv_sender.send.call_args
    assert (call.kwargs.get("indices_event") is not None) == host_indices
    kv_pages, state_indices = call.args
    suffix = PROMPT_PAGES[cached_pages:]
    np.testing.assert_array_equal(kv_pages, suffix)
    scales, pending, compressed = state_indices
    np.testing.assert_array_equal(scales, suffix)
    np.testing.assert_array_equal(pending, [req.kv.req_pool_idx])
    np.testing.assert_array_equal(compressed, suffix)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
