"""Fake PD transfers preserve cached labels and stamp only retained prompt rows."""

import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.kernels.ops.kv_canary import consts
from sglang.kernels.ops.kv_canary.consts import RealKvHashMode
from sglang.kernels.ops.kv_canary.label_rows import label_rows_on_host
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
    VerifyPlan,
)
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.runner import canary_manager as canary_manager_module
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.kv_canary.runner_test_base import slot_counts
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")


_FULL_SLOTS = 512
_WINDOW_SLOTS = 32
_KV_BYTES = 16
_CHAIN_FIELDS = [
    consts.CANARY_FIELD_TOKEN,
    consts.CANARY_FIELD_POSITION,
    consts.CANARY_FIELD_PREV_HASH,
]


class _FakeTransferStampCases:
    device: torch.device

    def setUp(self):
        super().setUp()
        if self.device.type == "cpu":
            # CPU reference calls are synchronous.
            self.enterContext(
                patch.object(
                    canary_manager_module,
                    "create_device_stream",
                    return_value=torch.cpu.Stream(),
                )
            )
            self.enterContext(patch.object(torch.cpu, "current_stream"))
        self._use_prompt()

    def _use_prompt(self, *, num_tokens=15, window=8, prefix=8):
        self.tokens = list(range(100, 100 + num_tokens))
        self.prefix = prefix
        self.window_size = window
        # Round the retained tail down to a four-token page boundary.
        self.kept_from = (num_tokens - window) // 4 * 4
        self.retained = {BaseSWAKVPool.WINDOW_SUB_POOL: self.kept_from}
        device = self.device
        self.req_pool = SimpleNamespace(
            req_to_token=torch.zeros(2, num_tokens, dtype=torch.int32, device=device),
            size=2,
            row_width=num_tokens,
        )
        self.slots = torch.arange(1, num_tokens + 1, device=device)
        self.req_pool.req_to_token[1] = self.slots
        self.table = torch.zeros(_FULL_SLOTS, dtype=torch.int64, device=device)
        kept = self.slots[self.kept_from :]
        self.table[kept] = torch.arange(1, len(kept) + 1, device=device)
        self.kv = (
            torch.arange(_FULL_SLOTS * _KV_BYTES, device=device)
            .remainder(251)
            .to(torch.uint8)
            .view(_FULL_SLOTS, _KV_BYTES)
        )
        source = RealKvSource(
            tensor=self.kv,
            page_size=1,
            token_stride_bytes=_KV_BYTES,
            read_bytes_per_segment=_KV_BYTES,
        )
        self.full = self._band(PoolKind.FULL, sources=(source,))
        self.window = self._band(PoolKind.SWA)

    def _band(self, kind, *, sources=(), offset=0):
        window = kind is PoolKind.SWA
        return CanaryBand(
            kind=kind,
            labels=torch.zeros(
                _WINDOW_SLOTS if window else _FULL_SLOTS,
                CANARY_SLOT_BYTES,
                dtype=torch.uint8,
                device=self.device,
            ),
            real_kv_sources=sources,
            swa_index_lut=self.table if window else None,
            kv_token_id_vs_position_offset=offset,
            sub_pool=IdSpaceKind.SLIDING_WINDOW if window else IdSpaceKind.FULL,
        )

    def _manager(self, *bands, is_draft=False):
        return CanaryManager(
            config=CanaryConfig(
                mode=CanaryMode.RAISE,
                ring_capacity=64,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.ALL,
                enable_write_input_assert=False,
                enable_verify_token_assert=True,
                stats_print_every_n_steps=0,
            ),
            perturb_config=PerturbConfig(
                req_to_token_prob=0.0,
                real_kv_used_prob=0.0,
                real_kv_unused_cache_prob=0.0,
                real_kv_post_forward_prob=0.0,
                target_group_kind=None,
                warmup_steps=0,
            ),
            bands=bands,
            is_eagle_draft_decode=is_draft,
            device=self.device,
            req_to_token_pool=self.req_pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=len(self.tokens),
                per_forward_write_req_capacity=2,
                per_forward_write_entry_capacity=len(self.tokens),
            ),
            swa_window_size=self.window_size,
        )

    def _stamp(self, manager, *, num_tokens=None, committed_prefix=0):
        manager.stamp_prompt_rows(
            input_ids=self.tokens[:num_tokens],
            first_output_id=999,
            slots=self.slots[:num_tokens],
            committed_prefix=committed_prefix,
            retained_from=self.retained,
        )

    @staticmethod
    def _violations(manager):
        log = manager._device_state.violation_log
        count = int(log.violation_write_index[0])
        return log.violation_ring[:count].tolist()

    def _sweep_prefix(self, manager):
        (sweep,) = [
            endpoint
            for endpoint in manager._endpoints
            if endpoint.kernel_kind is CanaryLaunchTag.SWEEP_FULL
        ]
        device = self.device
        prefix = self.prefix
        rows = self.slots[:prefix]
        sweep.launch_sweep(
            verify_plan=VerifyPlan(
                verify_slot_indices=rows.clone(),
                verify_expected_tokens=torch.tensor(
                    self.tokens[:prefix], device=device
                ),
                verify_expected_positions=torch.arange(prefix, device=device),
                verify_prev_slot_indices=torch.cat(
                    [torch.tensor([-1], device=device), rows[:-1]]
                ),
                verify_num_valid=torch.tensor(
                    [prefix], dtype=torch.int32, device=device
                ),
                enable=torch.ones(1, dtype=torch.int32, device=device),
            ),
            violation_log=manager._device_state.violation_log,
            real_kv_hash_mode=RealKvHashMode.ALL,
        )

    def _assert_stamped_rows(self, prefix=0):
        # Compute the expected chain without stamping a second copy of the prompt.
        digest = consts.canary_chain_initial_hash()
        expected = []
        for pos, token in enumerate(self.tokens):
            expected.append([token, pos, consts.to_signed_int64(digest)])
            digest = consts.canary_chain_extend_hash(digest, token, pos)
        expected = torch.tensor(expected, dtype=torch.int64)
        full = label_rows_on_host(self.full.labels)
        window = label_rows_on_host(self.window.labels)
        slots = self.slots[prefix:].cpu()
        torch.testing.assert_close(full[slots][:, _CHAIN_FIELDS], expected[prefix:])
        start = max(prefix, self.kept_from)
        rows = self.table[self.slots[start:]].cpu()
        torch.testing.assert_close(window[rows][:, _CHAIN_FIELDS], expected[start:])

    def test_the_window_band_stamps_its_kept_tail_with_a_prefills_chain(self):
        manager = self._manager(self.full, self.window)
        self._stamp(manager)
        self.assertEqual(self._violations(manager), [])
        self._assert_stamped_rows()
        # Window slots 1..N hold the retained tail. Row 0 seeds its chain.
        count = len(self.tokens) - self.kept_from
        # Only SWA TAIL skips the evicted prefix. The other three passes cover every token.
        self.assertEqual(slot_counts(manager), (0, 3 * len(self.tokens) + count))
        self.assertFalse(bool(self.window.labels[count + 1 :].any()))

    def test_a_row_missing_inside_the_kept_tail_is_still_reported(self):
        missing = self.kept_from + 5
        self.table[self.slots[missing]] = 0
        manager = self._manager(self.full, self.window)
        self._stamp(manager)
        violations = self._violations(manager)
        self.assertEqual(len(violations), 1, violations)
        (violation,) = violations
        self.assertEqual(
            violation[consts.VIOLATION_FIELD_KERNEL_KIND], CanaryLaunchTag.HEAD_SWA
        )
        self.assertEqual(violation[consts.VIOLATION_FIELD_POSITION], missing)
        self.assertEqual(violation[consts.VIOLATION_FIELD_SLOT_IDX], consts.UNBOUND_ROW)
        self.assertEqual(
            violation[consts.VIOLATION_FIELD_FAIL_REASON_BITS],
            consts.FailReason.WRITE_ROW_UNBOUND,
        )

    def _check_a_decode_prefix(self):
        """A handoff must leave pre-existing KV corruption detectable."""
        manager = self._manager(self.full, self.window)
        # The earlier request labelled the prefix, fingerprints included.
        self._stamp(manager, num_tokens=self.prefix)
        self._sweep_prefix(manager)
        self.assertEqual(self._violations(manager), [])
        prefix_slots = self.slots[: self.prefix]
        before = self.full.labels[prefix_slots].clone()
        changed = int(prefix_slots[-1])
        self.kv[changed, 5] ^= 0xFF

        self._stamp(manager, committed_prefix=self.prefix)
        self.assertEqual(self._violations(manager), [])
        self.assertTrue(torch.equal(self.full.labels[prefix_slots], before))
        self._sweep_prefix(manager)
        violations = self._violations(manager)
        self.assertEqual(len(violations), 1, violations)
        (violation,) = violations
        self.assertEqual(violation[consts.VIOLATION_FIELD_SLOT_IDX], changed)
        self.assertEqual(
            violation[consts.VIOLATION_FIELD_FAIL_REASON_BITS],
            consts.FailReason.VERIFY_REAL_KV_HASH_MISMATCH,
        )

        self._assert_stamped_rows(self.prefix)

    def test_a_decode_prefix_keeps_its_labels_and_their_evidence(self):
        self._check_a_decode_prefix()

    def test_a_decode_prefix_past_one_write_tile_keeps_its_labels(self):
        # The cached prefix spans three 128-row write tiles and ends before the window.
        self._use_prompt(num_tokens=340, window=16, prefix=300)
        self._check_a_decode_prefix()

    def test_a_band_with_nothing_past_the_prefix_launches_nothing(self):
        manager = self._manager(self.full, self.window)
        self._stamp(manager, committed_prefix=len(self.tokens))
        self.assertEqual(self._violations(manager), [])
        self.assertFalse(bool(manager._device_state.kernel_run_counters.any()))
        self.assertFalse(bool(self.full.labels.any()))
        self.assertFalse(bool(self.window.labels.any()))


class TestFakeTransferStampTorchReference(_FakeTransferStampCases, CustomTestCase):
    device = torch.device("cpu")

    def test_decode_queue_handoff_preserves_prefix_and_shifts_draft_tokens(self):
        from sglang.srt.disaggregation.decode import DecodeTransferQueue
        from sglang.srt.speculative.base_spec_worker import BaseSpecWorker

        prefix = 2  # The window starts later, so both boundaries matter.
        cached, received = self.slots[:prefix], self.slots[prefix:]
        req = SimpleNamespace(
            origin_input_ids=self.tokens,
            kv=SimpleNamespace(req_pool_idx=1, evicted_seqlens=lambda: self.retained),
        )
        target = self._manager(self.full, self.window)
        draft = Mock(spec=BaseSpecWorker)
        queue = SimpleNamespace()
        queue.tree_cache = SimpleNamespace(
            req_to_token_pool=self.req_pool,
            token_to_kv_pool_allocator=SimpleNamespace(storage=None),
        )
        queue.scheduler = SimpleNamespace(
            tp_worker=SimpleNamespace(
                model_runner=SimpleNamespace(canary_manager=target)
            ),
            spec_worker=draft,
        )
        self.full.labels[cached] = 0x5A
        first_output = 999
        # Check that the runner uses its registered offset.
        for offset in (0, 1):
            with self.subTest(offset=offset):
                band = self._band(PoolKind.FULL, offset=offset)
                band.labels[cached] = 0x6B
                manager = self._manager(band, is_draft=True)
                draft.draft_model_runners.return_value = [
                    SimpleNamespace(canary_manager=manager)
                ]
                DecodeTransferQueue._stamp_canary_labels(
                    queue, req, first_output_id=first_output, committed_prefix=prefix
                )

                self.assertEqual(self._violations(target), [])
                self.assertEqual(self._violations(manager), [])
                self.assertTrue(torch.all(self.full.labels[cached] == 0x5A))
                self.assertTrue(torch.all(band.labels[cached] == 0x6B))
                self._assert_stamped_rows(prefix)
                draft_rows = label_rows_on_host(band.labels)
                expected = self.tokens[1:] + [first_output] if offset else self.tokens
                self.assertEqual(
                    draft_rows[received, consts.CANARY_FIELD_TOKEN].tolist(),
                    expected[prefix:],
                )


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestFakeTransferStampCuda(_FakeTransferStampCases, CustomTestCase):
    device = torch.device("cuda")


if __name__ == "__main__":
    unittest.main()
