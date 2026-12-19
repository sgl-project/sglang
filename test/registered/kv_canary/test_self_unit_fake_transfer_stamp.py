"""A PD decode's fake-transfer stamp (`CanaryManager.stamp_prompt_rows`) on a
static window band, whose decode keeps only the window's tail, and beside a
prefix the decode already held.

A fake transfer writes no KV and no labels, so the decode stamps what a
prefill would have left. With tail preallocation the window keeps only the
pages from its cursor (``Req.kv.evicted_seqlens``) on; the positions before it
have no window row. A prefix the decode matched keeps the labels its rows
already hold. The stamp writes only the rows this handoff gave, at their
absolute positions, with the chain a prefill leaves at the first of them.

Every case runs on the CPU, where the kernels are their torch references, and
on CUDA when a GPU is present.
"""

import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import patch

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
from sglang.kernels.ops.kvcache.physical_ids import AddressSource
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryConfig, CanaryMode
from sglang.srt.kv_canary.perturb.config import PerturbConfig
from sglang.srt.kv_canary.runner import canary_manager as canary_manager_module
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.mem_cache.base_swa_memory_pool import BaseSWAKVPool
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")
register_cuda_ci(est_time=15, stage="extra-a", runner_config="1-gpu-small")


@dataclasses.dataclass(frozen=True)
class _Prompt:
    """A prompt in full slots ``1..num_tokens``, a static window of ``window``
    tokens in pages of ``page``, and a prefix of ``prefix`` tokens the decode
    matched."""

    num_tokens: int
    window: int
    page: int
    prefix: int

    @property
    def kept_from(self) -> int:
        """The decode's window cursor: the window's first position, down to a
        page."""
        return (self.num_tokens - self.window) // self.page * self.page

    @property
    def tokens(self) -> list[int]:
        return list(range(100, 100 + self.num_tokens))


# One page past the window, and three tokens more; the prefix, two pages, ends
# past the window's cursor.
_SHORT = _Prompt(num_tokens=15, window=8, page=4, prefix=8)
# A prefix longer than one 128-row tile of the write kernel, so the pass that
# chains over it spans three tiles; the window's cursor is later still.
_LONG = _Prompt(num_tokens=340, window=16, page=4, prefix=300)
_FULL_SLOTS = 512
_WINDOW_SLOTS = 32
_KV_BYTES = 16
_CHAIN_FIELDS = [
    consts.CANARY_FIELD_TOKEN,
    consts.CANARY_FIELD_POSITION,
    consts.CANARY_FIELD_PREFIX_HASH,
]


class _FakeTransferStampCases:
    """The cases, on ``device``."""

    device: torch.device

    def setUp(self):
        super().setUp()
        if self.device.type == "cpu":
            # The manager's streams are a device's; a CPU stamp needs none.
            for target, name, value in (
                (
                    canary_manager_module,
                    "create_device_stream",
                    lambda device: torch.cpu.Stream(),
                ),
                (
                    torch.cpu,
                    "current_stream",
                    lambda device=None: SimpleNamespace(synchronize=lambda: None),
                ),
            ):
                patcher = patch.object(target, name, value)
                patcher.start()
                self.addCleanup(patcher.stop)
        self._use(_SHORT)

    def _use(self, prompt):
        """The request's full slots are 1..n; the decode binds window rows to
        the kept tail only, as tail preallocation does."""
        self.prompt = prompt
        device = self.device
        self.slots = torch.arange(
            1, prompt.num_tokens + 1, dtype=torch.int64, device=device
        )
        self.table = torch.zeros(_FULL_SLOTS, dtype=torch.int64, device=device)
        kept = torch.arange(
            prompt.kept_from, prompt.num_tokens, dtype=torch.int64, device=device
        )
        self.table[self.slots[kept]] = 1 + kept - prompt.kept_from
        # The KV bytes the full band's labels fingerprint, one row per slot.
        self.kv = (
            torch.arange(_FULL_SLOTS * _KV_BYTES, dtype=torch.int64, device=device)
            .remainder(251)
            .to(torch.uint8)
            .view(_FULL_SLOTS, _KV_BYTES)
        )
        self.full, self.window = self._bands()

    def _band(self, kind, *, sub_pool, num_slots, table=None, sources=()):
        return CanaryBand(
            kind=kind,
            labels=torch.zeros(
                num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=self.device
            ),
            real_kv_sources=sources,
            addresses=AddressSource.for_slots(num_slots, table),
            kv_token_id_vs_position_offset=0,
            sub_pool=sub_pool,
        )

    def _bands(self):
        source = RealKvSource(
            tensor=self.kv,
            page_size=1,
            token_stride_bytes=_KV_BYTES,
            read_bytes_per_segment=_KV_BYTES,
        )
        full = self._band(
            PoolKind.FULL,
            sub_pool=IdSpaceKind.FULL,
            num_slots=_FULL_SLOTS,
            sources=(source,),
        )
        window = self._band(
            PoolKind.SWA,
            sub_pool=IdSpaceKind.SLIDING_WINDOW,
            num_slots=_WINDOW_SLOTS,
            table=self.table,
        )
        return full, window

    def _manager(self, full, window):
        return CanaryManager(
            config=CanaryConfig(
                mode=CanaryMode.RAISE,
                ring_capacity=64,
                sweep_interval=0,
                real_kv_hash_mode=RealKvHashMode.ALL,
                enable_write_input_assert=False,
                enable_verify_token_assert=True,
                enable_info=False,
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
            bands=(full, window),
            device=self.device,
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.zeros(2, 64, dtype=torch.int32, device=self.device),
                size=2,
                row_width=64,
            ),
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=64,
                sweep_chunk_rows=16,
                per_forward_write_req_capacity=2,
                per_forward_write_entry_capacity=64,
            ),
            swa_window_size=self.prompt.window,
        )

    def _stamp(self, manager, *, num_tokens=None, committed_prefix=0):
        """Stamps the prompt's first ``num_tokens``, all of it by default, as
        the decode does."""
        if num_tokens is None:
            num_tokens = self.prompt.num_tokens
        manager.stamp_prompt_rows(
            input_ids=self.prompt.tokens[:num_tokens],
            slots=self.slots[:num_tokens],
            committed_prefix=committed_prefix,
            retained_from={BaseSWAKVPool.WINDOW_SUB_POOL: self.prompt.kept_from},
        )

    @staticmethod
    def _violations(manager):
        log = manager._device_state.violation_log
        count = int(log.violation_write_index[0])
        return log.violation_ring[:count].tolist()

    def _sweep_prefix(self, manager):
        """Verifies the full band's prefix rows, fingerprints included, as a
        later forward or the sweep reads them."""
        (sweep,) = [
            endpoint
            for endpoint in manager._endpoints
            if endpoint.kernel_kind is CanaryLaunchTag.SWEEP_FULL
        ]
        device = self.device
        prefix = self.prompt.prefix
        rows = self.slots[:prefix]
        sweep.launch_sweep(
            verify_plan=VerifyPlan(
                verify_slot_indices=rows.clone(),
                verify_expected_tokens=torch.tensor(
                    self.prompt.tokens[:prefix], device=device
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

    def test_the_window_band_stamps_its_kept_tail_with_a_prefills_chain(self):
        """No row before the window's cursor is reported. The kept rows hold
        what a prefill leaves there, the full band's token, position and
        chain at each position; no other row of the window band is
        written."""
        manager = self._manager(self.full, self.window)
        self._stamp(manager)
        self.assertEqual(self._violations(manager), [])
        full = label_rows_on_host(self.full.labels)
        window = label_rows_on_host(self.window.labels)
        for position in range(self.prompt.num_tokens):
            slot = int(self.slots[position])
            self.assertEqual(int(full[slot, consts.CANARY_FIELD_POSITION]), position)
        kept = set()
        for position in range(self.prompt.kept_from, self.prompt.num_tokens):
            slot = int(self.slots[position])
            row = int(self.table[slot])
            kept.add(row)
            with self.subTest(position=position):
                self.assertEqual(
                    window[row, _CHAIN_FIELDS].tolist(),
                    full[slot, _CHAIN_FIELDS].tolist(),
                )
        for row in range(1, _WINDOW_SLOTS):
            if row not in kept:
                self.assertFalse(bool(window[row].any()), f"window row {row}")

    def test_a_row_missing_inside_the_kept_tail_is_still_reported(self):
        """A position inside the kept interval with no window row is the
        decode's error, reported as the stamp's own writes report it."""
        missing = self.prompt.kept_from + 5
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
        """The decode already held a prefix, its rows labelled by an earlier
        request. A byte under its last row changes before the fake handoff.
        The stamp leaves the prefix's labels byte for byte, so verifying them
        still finds the changed byte, and the rows after them carry the chain
        a stamp of the whole prompt gives them."""
        prompt = self.prompt
        manager = self._manager(self.full, self.window)
        # The earlier request labelled the prefix, fingerprints included.
        self._stamp(manager, num_tokens=prompt.prefix)
        self._sweep_prefix(manager)
        self.assertEqual(self._violations(manager), [])
        prefix_slots = self.slots[: prompt.prefix]
        before = self.full.labels[prefix_slots].clone()
        changed = int(prefix_slots[-1])
        self.kv[changed, 5] ^= 0xFF

        self._stamp(manager, committed_prefix=prompt.prefix)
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

        # The rows after the prefix, in either band, against the full band of
        # a stamp of the whole prompt: the chain a prefill leaves there.
        full_ref, window_ref = self._bands()
        self._stamp(self._manager(full_ref, window_ref))
        full = label_rows_on_host(self.full.labels)
        window = label_rows_on_host(self.window.labels)
        ref = label_rows_on_host(full_ref.labels)
        for position in range(prompt.prefix, prompt.num_tokens):
            slot = int(self.slots[position])
            with self.subTest(band="full", position=position):
                self.assertEqual(
                    full[slot, _CHAIN_FIELDS].tolist(),
                    ref[slot, _CHAIN_FIELDS].tolist(),
                )
        for position in range(max(prompt.prefix, prompt.kept_from), prompt.num_tokens):
            slot = int(self.slots[position])
            row = int(self.table[slot])
            with self.subTest(band="window", position=position):
                self.assertEqual(
                    window[row, _CHAIN_FIELDS].tolist(),
                    ref[slot, _CHAIN_FIELDS].tolist(),
                )

    def test_a_decode_prefix_keeps_its_labels_and_their_evidence(self):
        self._check_a_decode_prefix()

    def test_a_decode_prefix_past_one_write_tile_keeps_its_labels(self):
        """As above, with a prefix of 300 rows: the pass that chains over the
        prefix, and over the window's evicted positions, spans three tiles of
        the write kernel, and the rows after it still chain from the last."""
        self._use(_LONG)
        self._check_a_decode_prefix()

    def test_a_band_with_nothing_past_the_prefix_launches_nothing(self):
        """A handoff whose committed prefix covers the whole prompt gives no
        row: no pass runs, the padding row included."""
        manager = self._manager(self.full, self.window)
        self._stamp(manager, committed_prefix=self.prompt.num_tokens)
        self.assertEqual(self._violations(manager), [])
        self.assertFalse(bool(manager._device_state.kernel_run_counters.any()))
        self.assertFalse(bool(self.full.labels.any()))
        self.assertFalse(bool(self.window.labels.any()))


class TestFakeTransferStampTorchReference(_FakeTransferStampCases, CustomTestCase):
    device = torch.device("cpu")


@unittest.skipUnless(torch.cuda.is_available(), "needs a CUDA device")
class TestFakeTransferStampCuda(_FakeTransferStampCases, CustomTestCase):
    device = torch.device("cuda")


if __name__ == "__main__":
    unittest.main()
