from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, replace

import pytest
import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.verify import (
    CanaryLaunchTag,
    RealKvSource,
    VerifyPlan,
)
from sglang.kernels.ops.kv_canary.verify_ref import (
    _compute_real_kv_hash_scalar,
    materialize_real_kv_sources,
)
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci
from sglang.test.kernels.kv_canary._canary_helpers import (
    FakeViolationLog,
    make_canary_buf,
    make_verify_plan_pair,
    stamp_clean_chain,
)
from sglang.test.kernels.kv_canary._differential import _run_both_verify
from sglang.test.kernels.kv_canary._fixtures import (
    clone_real_kv_sources,
    make_real_kv_sources,
)
from sglang.test.kernels.kv_canary._fuzz_driver import (
    FUZZ_SEEDS_PR,
    run_fuzz_combo,
)
from sglang.test.kernels.kv_canary._invariants import VerifyInvariants

register_cuda_ci(est_time=30, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=30, stage="base-a-jit-kernel-unit", runner_config="amd")


_DEVICE = torch.device("cuda")

_FUZZ_ITER_PER_SEED = 30


@dataclass(frozen=True, slots=True, kw_only=True)
class VerifyFuzzInputs:
    cuda_canary_buf: torch.Tensor
    ref_canary_buf: torch.Tensor
    plan_cuda: VerifyPlan
    plan_ref: VerifyPlan
    kernel_kind: CanaryLaunchTag
    real_kv_sources: tuple[RealKvSource, ...]
    real_kv_hash_mode: consts.RealKvHashMode
    ring_capacity: int
    check_verify_expected_token: bool


def _draw_random_verify_inputs(
    rng: random.Random, *, clean_segmented_mode: consts.RealKvHashMode | None = None
) -> VerifyFuzzInputs:
    clean = clean_segmented_mode is not None
    hash_mode = (
        clean_segmented_mode if clean else rng.choice(list(consts.RealKvHashMode))
    )
    src_count = rng.choice([1, 2, 4])
    page_size = rng.choice([1, 16])
    bytes_per = rng.choice([16, 64, 128])
    # Some sources keep a slot's bytes in segments, as an HND page keeps one per head.
    num_segments = rng.choice([2, 3] if clean else [1, 1, 2, 3])
    segment_gap = 16 if clean else rng.choice([0, 16])
    kernel_kind = rng.choice(list(CanaryLaunchTag))
    plan_size = rng.randint(2, 16) if clean else rng.randint(0, 32)
    num_slots = max(plan_size + 8, 16)
    ring_capacity = rng.choice([16, 64, 256])

    sources = make_real_kv_sources(
        count=src_count,
        token_stride_bytes=bytes_per,
        page_size=page_size,
        num_slots=num_slots,
        device=_DEVICE,
        rng=rng,
        fill_strategy="random_bytes",
        num_segments=num_segments,
        segment_gap=segment_gap,
    )

    cuda_buf = make_canary_buf(
        num_slots=num_slots, slot_stride_bytes=32, device=_DEVICE
    )
    ref_buf = cuda_buf.clone()

    slot_universe = list(range(1, num_slots))
    rng.shuffle(slot_universe)
    slot_indices = slot_universe[:plan_size]
    tokens = [rng.randint(0, 0xFFFFFFFF) for _ in range(plan_size)]
    positions = list(range(plan_size))
    prev_slot_indices = [-1, *slot_indices[:-1]] if slot_indices else []

    # Keep the mixed fuzzer's zero-label cases. For the segmented checks, only
    # the edit under test should cause a violation.
    if clean or hash_mode == consts.RealKvHashMode.NONE:
        host_sources = materialize_real_kv_sources(
            real_kv_sources=sources,
            real_kv_hash_mode=hash_mode,
            slot_indices=slot_indices,
            work_device=torch.device("cpu"),
        )
        stamp_clean_chain(
            cuda_buf=cuda_buf,
            ref_buf=ref_buf,
            slot_indices=slot_indices,
            tokens=tokens,
            positions=positions,
            real_kv_hashes=[
                _compute_real_kv_hash_scalar(slot_idx=slot, host_sources=host_sources)
                for slot in slot_indices
            ],
        )

    expected_input_ids = tokens.copy()
    check_verify_expected_token = True
    if not clean:
        # A padded predecessor models an evicted SWA ancestor. Only the plan
        # changes, so the verifier has to skip that chain check.
        for i in range(plan_size):
            if rng.random() < 0.15:
                prev_slot_indices[i] = consts.TOKEN_TO_KV_SLOT_PADDING

        check_verify_expected_token = rng.random() < 0.5
        for i in range(plan_size):
            if rng.random() < 0.3:
                expected_input_ids[i] = -1
            elif rng.random() >= 0.5:
                expected_input_ids[i] ^= 1

    plan_cuda, plan_ref = make_verify_plan_pair(
        slot_indices=slot_indices,
        positions=positions,
        prev_slot_indices=prev_slot_indices,
        expected_input_ids=expected_input_ids if plan_size > 0 else None,
        capacity=max(plan_size, 1),
        device=_DEVICE,
    )

    return VerifyFuzzInputs(
        cuda_canary_buf=cuda_buf,
        ref_canary_buf=ref_buf,
        plan_cuda=plan_cuda,
        plan_ref=plan_ref,
        kernel_kind=kernel_kind,
        real_kv_sources=sources,
        real_kv_hash_mode=hash_mode,
        ring_capacity=ring_capacity,
        check_verify_expected_token=check_verify_expected_token,
    )


def _failures(log: FakeViolationLog, count: int) -> Counter[tuple[int, int]]:
    return Counter(
        (
            row[consts.VIOLATION_FIELD_SLOT_IDX],
            row[consts.VIOLATION_FIELD_FAIL_REASON_BITS],
        )
        for row in log.ring[:count].tolist()
    )


def _run_one(inputs: VerifyFuzzInputs) -> Counter[tuple[int, int]]:
    cuda_buf_before = inputs.cuda_canary_buf.clone()
    cuda_log = FakeViolationLog.allocate(capacity=inputs.ring_capacity, device=_DEVICE)
    # Keep every reference failure even when the GPU ring fills up.
    ref_log = FakeViolationLog.allocate(
        capacity=inputs.plan_ref.verify_slot_indices.numel(), device=_DEVICE
    )
    log_before = FakeViolationLog.allocate(
        capacity=inputs.ring_capacity, device=_DEVICE
    )
    _run_both_verify(
        cuda_canary_buf=inputs.cuda_canary_buf,
        ref_canary_buf=inputs.ref_canary_buf,
        plan_cuda=inputs.plan_cuda,
        plan_ref=inputs.plan_ref,
        cuda_log=cuda_log,
        ref_log=ref_log,
        real_kv_sources_cuda=inputs.real_kv_sources,
        real_kv_sources_ref=clone_real_kv_sources(inputs.real_kv_sources),
        real_kv_hash_mode=inputs.real_kv_hash_mode,
        kernel_kind=inputs.kernel_kind,
        assert_equal=False,
        check_verify_expected_token=inputs.check_verify_expected_token,
    )
    assert int(cuda_log.kernel_run_counter[0].item()) == int(
        ref_log.kernel_run_counter[0].item()
    )
    assert int(cuda_log.slot_run_counter[0].item()) == int(
        ref_log.slot_run_counter[0].item()
    )
    count = int(cuda_log.write_index[0].item())
    assert count == int(ref_log.write_index[0].item())
    VerifyInvariants.assert_all(
        canary_buf_before=cuda_buf_before,
        canary_buf_after=inputs.cuda_canary_buf,
        log_before=log_before,
        log_after=cuda_log,
        plan=inputs.plan_cuda,
        kernel_kind=inputs.kernel_kind,
    )
    actual = _failures(cuda_log, count)
    expected = _failures(ref_log, count)
    # GPU atomics can reorder records and, on overflow, retain a different subset.
    if count > inputs.ring_capacity:
        assert actual <= expected
    else:
        assert actual == expected
    return actual


def _summarize(inputs: VerifyFuzzInputs) -> str:
    n_active = int(inputs.plan_cuda.verify_num_valid[0].item())
    return (
        f"plan_size={n_active} kind={inputs.kernel_kind.name} "
        f"hash_mode={inputs.real_kv_hash_mode.name} "
        f"sources={len(inputs.real_kv_sources)} "
        f"segments={inputs.real_kv_sources[0].num_segments} "
        f"ring={inputs.ring_capacity} "
        f"check_token={inputs.check_verify_expected_token}"
    )


@pytest.mark.parametrize("seed", FUZZ_SEEDS_PR)
def test_verify_fuzz_full_combo(seed: int) -> None:
    """Compare counters and unordered (slot, reason bits) records across random layouts."""
    run_fuzz_combo(
        seed,
        draw_fn=_draw_random_verify_inputs,
        run_one_fn=_run_one,
        summarize_fn=_summarize,
        n_iter=_FUZZ_ITER_PER_SEED,
    )


# Cover both page sizes and all source counts and token widths in every mode.
@pytest.mark.parametrize("seed", (0, 1, 5, 8))
@pytest.mark.parametrize(
    "mode", list(consts.RealKvHashMode), ids=lambda mode: mode.name
)
def test_verify_segmented_fingerprints(seed: int, mode: consts.RealKvHashMode) -> None:
    rng = random.Random(seed)
    inputs = _draw_random_verify_inputs(rng, clean_segmented_mode=mode)
    assert not _run_one(inputs)

    slots = inputs.plan_cuda.verify_slot_indices.tolist()
    slot = rng.choice(slots)
    source = inputs.real_kv_sources[0]
    row, offset = divmod(slot, source.page_size)
    token_start = offset * source.token_stride_bytes
    segment_bytes = source.page_size * source.token_stride_bytes
    mismatch = int(consts.FailReason.VERIFY_REAL_KV_HASH_MISMATCH)

    def verify_with(edit: RealKvSource) -> Counter[tuple[int, int]]:
        sources = (edit, *inputs.real_kv_sources[1:])
        return _run_one(replace(inputs, real_kv_sources=sources))

    def flip(column: int) -> Counter[tuple[int, int]]:
        data = source.tensor.clone()
        data[row, column] ^= 1
        return verify_with(replace(source, tensor=data))

    # Each edit starts from the same clean page. PARTIAL reads only the first
    # 16 bytes of segment zero, and no mode reads the gap between segments.
    assert not flip(rng.randrange(segment_bytes, source.segment_stride_bytes))
    one = Counter([(slot, mismatch)])
    first = flip(token_start + rng.randrange(16))
    assert first == (Counter() if mode == consts.RealKvHashMode.NONE else one)
    later = rng.randrange(1, source.num_segments) * source.segment_stride_bytes
    later_flip = flip(
        later + token_start + rng.randrange(source.read_bytes_per_segment)
    )
    assert later_flip == (one if mode == consts.RealKvHashMode.ALL else Counter())

    # Only the verifier loses the gap. The original labels must expose the error.
    packed = verify_with(replace(source, segment_stride_bytes=segment_bytes))
    expected = Counter((s, mismatch) for s in slots)
    assert packed == (expected if mode == consts.RealKvHashMode.ALL else Counter())


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__, "-v"]))
