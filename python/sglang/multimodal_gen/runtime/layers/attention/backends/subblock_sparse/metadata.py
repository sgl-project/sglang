# SPDX-License-Identifier: Apache-2.0

from functools import lru_cache, wraps

import torch

from .router import SubBlockRouter


def _stream_safe_tensor_cache(*, maxsize: int):
    def decorate(build):
        @lru_cache(maxsize=maxsize)
        def entry(*args, **kwargs):
            tensor = build(*args, **kwargs)
            ready = None
            if tensor.is_cuda:
                ready = torch.cuda.current_stream(tensor.device).record_event()
            return tensor, ready

        @wraps(build)
        def cached(*args, **kwargs):
            tensor, ready = entry(*args, **kwargs)
            if ready is not None:
                stream = torch.cuda.current_stream(tensor.device)
                # A hit may consume metadata on a different head-group stream.
                stream.wait_event(ready)
                # Eviction must not recycle storage still in use on that stream.
                tensor.record_stream(stream)
            return tensor

        cached.cache_clear = entry.cache_clear
        return cached

    return decorate


@_stream_safe_tensor_cache(maxsize=8)
def _cached_block_sizes(seq_len: int, device: torch.device) -> torch.Tensor:
    return SubBlockRouter.block_sizes(seq_len, device)


@_stream_safe_tensor_cache(maxsize=1)
def _cached_dense_indices(
    batch: int, heads: int, num_blocks: int, device: torch.device
) -> torch.Tensor:
    return (
        torch.arange(num_blocks, device=device, dtype=torch.int32)
        .view(1, 1, 1, -1)
        .expand(batch, heads, num_blocks, -1)
        .clone()
    )
