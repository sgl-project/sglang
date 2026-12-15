from array import array

import pytest
import torch

from sglang.srt.hardware_backend.npu.allocator_npu import NPUPagedTokenToKVPoolAllocator
from sglang.srt.hardware_backend.npu.memory_pool_npu import NPUMHATokenToKVPool
from sglang.srt.managers.req import Req
from sglang.srt.managers.req_types import FINISH_LENGTH
from sglang.srt.mem_cache.base_prefix_cache import MatchPrefixParams
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
from sglang.srt.mem_cache.memory_pool import ReqToTokenPool
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache
from sglang.srt.runtime_context import get_context
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.srt.session.session_controller import Session
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")


@pytest.mark.parametrize("start", [127, 255])
def test_private_full_append_and_release(start):
    torch.npu.set_device(0)
    with get_context().override_server_args(
        device="npu",
        page_size=128,
        disable_radix_cache=True,
        disable_overlap_schedule=True,
        chunked_prefill_size=-1,
        prefill_max_requests=1,
    ):
        requests = ReqToTokenPool(
            size=4, row_width=1024, device="npu", enable_memory_saver=False
        )
        args = dict(size=1024, page_size=128, dtype=torch.float32, device="npu")
        pool = NPUMHATokenToKVPool(
            **args, head_num=1, head_dim=8, layer_num=1, enable_memory_saver=False
        )
        allocator = NPUPagedTokenToKVPoolAllocator(
            **args, kvcache=pool, need_sort=False
        )
        cache = UnifiedRadixCache(
            CacheInitParams(
                disable=True,
                req_to_token_pool=requests,
                token_to_kv_pool_allocator=allocator,
                page_size=128,
                tree_slots=(TreeSlot(component="FULL", family=TREE_TOKEN),),
                tree_core_backend="python",
            )
        )
        assert not cache.session.partial_page_append
        with get_context().override_server_args(prefill_max_requests=2):
            with pytest.raises(ValueError, match="serial prefill"):
                cache.enable_session_partial_page_append()
        assert not cache.session.partial_page_append
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(pool, "page_size", 64)
            with pytest.raises(ValueError, match="matching page size"):
                cache.enable_session_partial_page_append()
        assert not cache.session.partial_page_append
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(cache, "disable", False)
            with pytest.raises(ValueError, match="private Ascend"):
                cache.enable_session_partial_page_append()
        assert not cache.session.partial_page_append
        cache.enable_session_partial_page_append()
        initial_free = allocator.available_size()

        def allocate(prefix, length, last):
            prefix_cpu = torch.tensor([prefix], dtype=torch.int64, device="cpu")
            sequence_cpu = torch.tensor([length], dtype=torch.int64, device="cpu")
            return allocator.alloc_extend(
                prefix_cpu.npu(),
                prefix_cpu,
                sequence_cpu.npu(),
                sequence_cpu,
                torch.tensor([last], dtype=torch.int64, device="npu"),
                length - prefix,
            )

        other = allocate(0, 2, -1)

        session = Session(0, session_id=f"session-{start}", streaming=True)

        def make_request(length):
            request = Req(
                f"turn-{length}",
                "",
                array("q", range(length)),
                SamplingParams(max_new_tokens=1),
                session=session,
            )
            request.refresh_fill_ids()
            return request

        request = make_request(start)
        requests.alloc([request])
        row = request.kv.req_pool_idx
        full_slots = allocate(0, start, -1)
        requests.req_to_token[row, :start] = full_slots
        request.kv.kv_allocated_len = request.kv.kv_committed_len = start
        cache.session.take(request)
        request.output_ids.append(start)
        request.finished_reason = FINISH_LENGTH(1)
        assert cache.session.try_cache_finished_req(request)
        for prefix in range(start, start + 4):
            request = make_request(prefix + 1)
            matched = cache.session.try_match_prefix(
                MatchPrefixParams(key=list(range(prefix)), req=request)
            )
            assert matched is not None
            assert matched.device_prefix_len == prefix
            cache.session.take(request)
            old_full = requests.req_to_token[row, :prefix].long().clone()
            added = allocate(prefix, prefix + 1, int(old_full[-1].item()))
            assert added.numel() == 1
            assert int(added.item()) % 128 == prefix % 128
            if prefix % 128:
                assert added.item() == old_full[-1].item() + 1
            assert not torch.isin(added, torch.cat((other, old_full))).any()
            requests.req_to_token[row, prefix] = added[0]
            request.kv.kv_allocated_len = request.kv.kv_committed_len = prefix + 1
            request.output_ids.append(prefix + 1)
            request.finished_reason = FINISH_LENGTH(1)
            assert cache.session.try_cache_finished_req(request)
        cache.release_session(session.session_id)
        allocator.free(other)
        assert allocator.available_size() == initial_free
        assert requests.available_size() == 4


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
