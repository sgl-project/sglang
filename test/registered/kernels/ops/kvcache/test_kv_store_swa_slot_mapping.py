"""The KV-store writers must drop padding rows before they resolve slot_mapping_swa.

Both launchers take an optional second-stage slot map for sliding-window pools
and both already skip a negative slot. The map has to be resolved *after* that
check: indexing it with the -1 of a padding row reads from before its start and
can turn the row into a write at an unrelated slot.
"""

from __future__ import annotations

import sys

import pytest
import torch

from sglang.kernels.ops.kvcache.cache_ops import launch_reshape_and_cache_flash
from sglang.kernels.ops.kvcache.shuffle_5d_cache import (
    launch_reshape_and_cache_shuffle_5d,
)
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="requires a CUDA device"
)

DEVICE = "cuda"
TOKENS, HEADS, HEAD_DIM, BLOCK_SIZE, BLOCKS = 4, 4, 128, 16, 16
SLOTS = BLOCK_SIZE * BLOCKS
X = 16 // torch.empty((), dtype=torch.bfloat16).element_size()


def _inputs(seed=0):
    torch.manual_seed(seed)
    key = torch.randn(TOKENS, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    value = torch.randn(TOKENS, HEADS, HEAD_DIM, device=DEVICE, dtype=torch.bfloat16)
    return key, value


def _flash_caches():
    shape = (BLOCKS, BLOCK_SIZE, HEADS, HEAD_DIM)
    dtype = torch.bfloat16
    return (
        torch.zeros(shape, device=DEVICE, dtype=dtype),
        torch.zeros(shape, device=DEVICE, dtype=dtype),
    )


def _shuffle_caches():
    key = torch.zeros(
        (BLOCKS, HEADS, HEAD_DIM // X, BLOCK_SIZE, X),
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    value = torch.zeros(
        (BLOCKS, HEADS, BLOCK_SIZE // X, HEAD_DIM, X),
        device=DEVICE,
        dtype=torch.bfloat16,
    )
    return key, value


def _run_flash(key, value, slot_mapping, swa_slot_mapping=None):
    key_cache, value_cache = _flash_caches()
    launch_reshape_and_cache_flash(
        key, value, key_cache, value_cache, slot_mapping, swa_slot_mapping
    )
    return key_cache, value_cache


def _run_shuffle(key, value, slot_mapping, swa_slot_mapping=None):
    key_cache, value_cache = _shuffle_caches()
    launch_reshape_and_cache_shuffle_5d(
        key, value, key_cache, value_cache, slot_mapping, swa_slot_mapping
    )
    return key_cache, value_cache


def _flash_k_row(cache, slot):
    return cache[slot // BLOCK_SIZE, slot % BLOCK_SIZE]


def _flash_v_row(cache, slot):
    return cache[slot // BLOCK_SIZE, slot % BLOCK_SIZE]


def _shuffle_k_row(cache, slot):
    block, offset = slot // BLOCK_SIZE, slot % BLOCK_SIZE
    return cache[block, :, :, offset, :].reshape(HEADS, HEAD_DIM)


def _shuffle_v_row(cache, slot):
    block, offset = slot // BLOCK_SIZE, slot % BLOCK_SIZE
    return cache[block, :, offset // X, :, offset % X]


KERNELS = [
    pytest.param(_run_flash, _flash_k_row, _flash_v_row, id="flash"),
    pytest.param(_run_shuffle, _shuffle_k_row, _shuffle_v_row, id="shuffle_5d"),
]


def _written_slots(key_cache, key_row):
    return sorted(
        slot for slot in range(SLOTS) if torch.count_nonzero(key_row(key_cache, slot))
    )


@pytest.mark.parametrize("run,k_row,v_row", KERNELS)
def test_padding_row_is_not_written(run, k_row, v_row):
    key, value = _inputs()
    slot_mapping = torch.tensor([0, 1, -1, 2], device=DEVICE, dtype=torch.int64)
    key_cache, value_cache = run(key, value, slot_mapping)

    assert _written_slots(key_cache, k_row) == [0, 1, 2]
    for token, slot in enumerate(slot_mapping.tolist()):
        if slot < 0:
            continue
        torch.testing.assert_close(k_row(key_cache, slot), key[token])
        torch.testing.assert_close(v_row(value_cache, slot), value[token])


@pytest.mark.parametrize("run,k_row,v_row", KERNELS)
def test_padding_row_does_not_leak_through_the_swa_map(run, k_row, v_row):
    """A -1 row must be dropped before the map is indexed, not after."""
    key, value = _inputs()
    slot_mapping = torch.tensor([0, 1, -1, 2], device=DEVICE, dtype=torch.int64)
    # The element before the view is slot 200, so indexing the map with the -1
    # padding row lands on exactly that slot.
    buffer = torch.cat(
        [torch.tensor([200], device=DEVICE), torch.arange(SLOTS, device=DEVICE)]
    ).to(torch.int64)
    swa_slot_mapping = buffer[1:]

    key_cache, _ = run(key, value, slot_mapping, swa_slot_mapping)

    assert _written_slots(key_cache, k_row) == [0, 1, 2], (
        "the -1 padding row was resolved through the SWA map"
    )
    assert torch.count_nonzero(k_row(key_cache, 200)) == 0


@pytest.mark.parametrize("run,k_row,v_row", KERNELS)
def test_swa_map_remaps_the_write(run, k_row, v_row):
    key, value = _inputs()
    slot_mapping = torch.tensor([0, 1, 2, 3], device=DEVICE, dtype=torch.int64)
    # Reverse map: token i must land on SLOTS - 1 - slot[i].
    swa_slot_mapping = torch.arange(SLOTS - 1, -1, -1, device=DEVICE, dtype=torch.int64)

    key_cache, _ = run(key, value, slot_mapping, swa_slot_mapping)

    expected = sorted(SLOTS - 1 - slot for slot in slot_mapping.tolist())
    assert _written_slots(key_cache, k_row) == expected
    for token, slot in enumerate(slot_mapping.tolist()):
        torch.testing.assert_close(k_row(key_cache, SLOTS - 1 - slot), key[token])


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
