"""Sampling metadata built on the host and copied to the device in one transfer."""

import random
import unittest
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils._python_dispatch import TorchDispatchMode

from sglang.srt.sampling.logit_bias import LogitBiasStore, apply_logit_bias
from sglang.srt.sampling.penalties import (
    PenaltyRows,
    PenaltyStatePool,
    apply_scaling_penalties,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cpu_ci,
    register_cuda_ci,
)
from sglang.test.sampling_test_utils import build_penalty_rows, make_sampling_req
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")
register_cuda_ci(est_time=20, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=15, stage="base-a-jit-kernel-unit", runner_config="amd")

VOCAB_SIZE = 32


class _H2DCopies(TorchDispatchMode):
    """Record the element count of every host-to-device copy."""

    def __init__(self):
        super().__init__()
        self.numels = []

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        kwargs = kwargs or {}
        if func == torch.ops.aten._to_copy.default:
            source = args[0]
            target = kwargs.get("device")
            if source.device.type == "cpu" and target and target.type == "cuda":
                self.numels.append(source.numel())
        return func(*args, **kwargs)


def _admitted_pool(reqs, device):
    pool = PenaltyStatePool(VOCAB_SIZE, device)
    pool.alloc(reqs)
    pool.reset_history(reqs)
    return pool


def _penalty_rows(reqs, device):
    return build_penalty_rows(reqs, _admitted_pool(reqs, device))


def _write_logit_bias(reqs, store):
    """Write each request to the slot of its index; returns the gather's inputs: the
    slots, and their offsets and counts as the table holds them."""
    slots = np.arange(len(reqs))
    store.write(slots.tolist(), [r.logit_bias_entries for r in reqs])
    device = store.buffer.device
    return (
        slots,
        torch.tensor(store.offsets_host[slots], dtype=torch.int32, device=device),
        torch.tensor(store.counts_host[slots], dtype=torch.int32, device=device),
    )


def _applied_logit_bias(store, slots, offsets, counts):
    """The gathered entries added to zero logits."""
    rows = store.gather(slots, offsets, counts)
    logits = torch.zeros(len(counts), VOCAB_SIZE, device=counts.device)
    apply_logit_bias(
        logits,
        SamplingBatchInfo(vocab_size=VOCAB_SIZE, device=counts.device, logit_bias=rows),
    )
    return logits


def _logit_bias(reqs, device, store=None):
    store = store or LogitBiasStore(len(reqs), device)
    return _applied_logit_bias(store, *_write_logit_bias(reqs, store))


class _SamplingMetadataTestBase(CustomTestCase):
    device = "cpu"

    def assert_device_tensor(self, actual, expected, dtype=None):
        self.assertEqual(actual.device, torch.device(self.device))
        if dtype is not None:
            self.assertEqual(actual.dtype, dtype)
        torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)


class TestSamplingMetadataCPU(_SamplingMetadataTestBase):
    def test_min_tokens_pads_ragged_stop_sets(self):
        reqs = [
            make_sampling_req(min_new_tokens=2, stop_token_ids=[3]),
            make_sampling_req(min_new_tokens=0, stop_token_ids=[5]),
            make_sampling_req(min_new_tokens=1),
        ]
        # Row 0 unions four stop sources and must drop the None entries.
        reqs[0].sampling_params.stop_token_ids.add(None)
        reqs[0].eos_token_ids = {2}
        reqs[0].tokenizer = SimpleNamespace(
            eos_token_id=1, additional_stop_token_ids={4, None}
        )
        pool = _admitted_pool(reqs, self.device)
        penalty_indices = build_penalty_rows(reqs, pool).penalty_indices
        self.assert_device_tensor(
            pool.live_tables().min_new_tokens[penalty_indices],
            torch.tensor([2, 1], dtype=torch.int32),
            torch.int32,
        )
        for step in range(3):
            penalties = build_penalty_rows(reqs, pool)
            additive, scaling = penalties.logit_penalties()
            self.assertIsNone(scaling)
            expected = torch.zeros(3, VOCAB_SIZE)
            if step < 2:
                expected[0, [1, 2, 3, 4]] = -torch.inf
            self.assert_device_tensor(additive, expected)
            penalties.commit(torch.ones(3, dtype=torch.long, device=self.device))

    def test_min_tokens_without_any_stop_tokens(self):
        penalties = _penalty_rows([make_sampling_req(min_new_tokens=1)], self.device)
        additive, _ = penalties.logit_penalties()
        self.assert_device_tensor(additive, torch.zeros(1, VOCAB_SIZE))

    def test_sparse_logit_bias_keeps_last_value_for_colliding_keys(self):
        reqs = [
            make_sampling_req(logit_bias={"0": -100, "31": 100, "1": 2, "01": 3}),
            make_sampling_req(),
            make_sampling_req(logit_bias={}),
            make_sampling_req(logit_bias={"0": 0, "2": -1.25}),
        ]
        logit_bias = _logit_bias(reqs, self.device)
        expected = torch.zeros(len(reqs), VOCAB_SIZE)
        expected[0, 0], expected[0, 31], expected[0, 1] = -100, 100, 3
        expected[3, 2] = -1.25
        self.assert_device_tensor(logit_bias, expected, torch.float32)

    def test_logit_bias_matches_a_dense_build(self):
        rng = random.Random(0)
        # One store across the batches, so slots are rewritten and runs compacted.
        store = LogitBiasStore(8, self.device)
        for _ in range(100):
            reqs = []
            expected = torch.zeros(rng.randint(1, 8), VOCAB_SIZE)
            for row in range(len(expected)):
                if rng.random() < 0.3:
                    reqs.append(make_sampling_req())
                    continue
                # Distinct ids, so no two keys scatter to one element; negative keys wrap.
                bias = {
                    rng.choice([str(key), f"0{key}", str(key - VOCAB_SIZE)]): (
                        rng.uniform(-100, 100)
                    )
                    for key in rng.sample(range(VOCAB_SIZE), rng.randint(0, 6))
                }
                reqs.append(make_sampling_req(logit_bias=bias))
                for key, value in bias.items():
                    expected[row, int(key)] = value
            logit_bias = _logit_bias(reqs, self.device, store)
            self.assert_device_tensor(logit_bias, expected, torch.float32)
        with self.assertRaises(IndexError):
            _logit_bias(
                [make_sampling_req(logit_bias={str(VOCAB_SIZE): 1.0})], self.device
            )


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestSamplingMetadataCUDA(_SamplingMetadataTestBase):
    device = "cuda:0"

    def test_stop_token_copy_count_does_not_grow_with_batch_size(self):
        copy_counts = {}
        for batch_size in (1, 16):
            reqs = [
                make_sampling_req(min_new_tokens=2, stop_token_ids=[2, 3])
                for _ in range(batch_size)
            ]
            with _H2DCopies() as copies:
                additive, _ = _penalty_rows(reqs, self.device).logit_penalties()
            torch.cuda.synchronize()
            copy_counts[batch_size] = len(copies.numels)
            self.assertTrue(torch.isneginf(additive[:, 2:4]).all().item())
        self.assertEqual(copy_counts[16], copy_counts[1])

    def test_step_build_copies_nothing(self):
        """The step reads its penalty indices from the pool's gathered field."""
        reqs = [
            make_sampling_req(
                min_new_tokens=2, stop_token_ids=[2, 3], frequency_penalty=0.5
            ),
            make_sampling_req(),
            make_sampling_req(repetition_penalty=1.2),
        ]
        pool = _admitted_pool(reqs, self.device)
        pool.live_tables()
        host = np.array([0, -1, 1], dtype=np.int64)
        indices = torch.tensor(host, dtype=torch.int32, device=self.device)
        with _H2DCopies() as copies:
            step = PenaltyRows.build(pool, indices, host)
        torch.cuda.synchronize()
        self.assertEqual(copies.numels, [])
        self.assertEqual(step.rows.tolist(), [0, 2])

    def test_logit_bias_admission_copies_only_the_entries(self):
        reqs = [
            make_sampling_req(logit_bias={"1": 2, "31": -1}),
            make_sampling_req(),
            make_sampling_req(logit_bias={}),
        ]
        store = LogitBiasStore(len(reqs), self.device)
        with _H2DCopies() as copies:
            store.write([0, 1, 2], [r.logit_bias_entries for r in reqs])
        torch.cuda.synchronize()
        # The first write compacts the empty store: no live run to move.
        self.assertEqual(copies.numels, [4])

    def test_logit_bias_step_copies_nothing(self):
        reqs = [
            make_sampling_req(logit_bias={"1": 2, "31": -1}),
            make_sampling_req(),
            make_sampling_req(logit_bias={}),
        ]
        store = LogitBiasStore(len(reqs), self.device)
        gather_inputs = _write_logit_bias(reqs, store)
        with _H2DCopies() as copies:
            logit_bias = _applied_logit_bias(store, *gather_inputs)
        torch.cuda.synchronize()
        self.assertEqual(copies.numels, [])
        expected = torch.zeros(len(reqs), VOCAB_SIZE)
        expected[0, 1], expected[0, 31] = 2, -1
        self.assert_device_tensor(logit_bias, expected, torch.float32)

    def test_penalty_apply_parity_and_no_sync_cuda(self):
        reqs = [
            make_sampling_req(
                frequency_penalty=0.5,
                presence_penalty=0.25,
                repetition_penalty=1.2,
                min_new_tokens=2,
                stop_token_ids=[2, 3],
            )
            for _ in range(16)
        ]
        pool = _admitted_pool(reqs, self.device)
        pool.live_tables()
        host = np.full(16, -1, dtype=np.int64)
        host[:8] = np.arange(8)
        indices = torch.tensor(host, dtype=torch.int32, device=self.device)
        additive, scaling = PenaltyRows.build(pool, indices, host).logit_penalties()
        logits = torch.randn(16, VOCAB_SIZE, device=self.device)
        expected = logits.clone()
        if additive is not None:
            expected.add_(additive)
        if scaling is not None:
            apply_scaling_penalties(expected, scaling)
        step = PenaltyRows.build(pool, indices, host)
        previous = torch.cuda.get_sync_debug_mode()
        torch.cuda.set_sync_debug_mode("error")
        try:
            step.apply(logits)
            torch.cuda.synchronize()
        finally:
            try:
                torch.cuda.set_sync_debug_mode(previous)
            except (TypeError, ValueError):
                torch.cuda.set_sync_debug_mode("warn")
        self.assertIsNone(step._logit_penalties)
        torch.testing.assert_close(logits, expected, atol=1e-5, rtol=1e-5)

    def test_penalty_apply_sparse_allocates_no_working_tensor(self):
        reqs = [
            make_sampling_req(
                frequency_penalty=0.5, min_new_tokens=2, stop_token_ids=[2, 3]
            )
            for _ in range(8)
        ]
        big_vocab = 1 << 20
        pool = PenaltyStatePool(big_vocab, self.device)
        pool.alloc(reqs)
        pool.reset_history(reqs)
        pool.live_tables()
        host = np.arange(8, dtype=np.int64)
        indices = torch.tensor(host, dtype=torch.int32, device=self.device)
        step = PenaltyRows.build(pool, indices, host)
        logits = torch.randn(8, big_vocab, device=self.device)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        base = torch.cuda.memory_allocated()
        step.apply(logits)
        torch.cuda.synchronize()
        peak = torch.cuda.max_memory_allocated() - base
        # Only the [m, V] counts gather (32 MiB) may be allocated transiently,
        # not a [B, V] additive + a [B, V+1] stop-token buffer.
        self.assertLess(peak, 64 << 20)
        self.assertIsNone(step._logit_penalties)


if __name__ == "__main__":
    unittest.main()
