"""Live canary rows under padded prefill and decode graph replay."""

from __future__ import annotations

import unittest
from contextlib import nullcontext
from unittest.mock import patch

import torch

from sglang.kernels.ops.attention.metadata import normal_decode_set_metadata
from sglang.kernels.ops.kv_canary.consts import (
    CANARY_CHAIN_ANCHOR,
    CANARY_FIELD_TOKEN,
    OBS_INCOMPLETE,
    OBS_PADDING,
    VIOLATION_FIELD_FAIL_REASON_BITS,
    VIOLATION_FIELD_KERNEL_KIND,
    VIOLATION_FIELD_SLOT_IDX,
    FailReason,
    RealKvHashMode,
    canary_chain_extend_hash,
    splitmix64,
    to_signed_int64,
)
from sglang.kernels.ops.kv_canary.verify import (
    CANARY_SLOT_BYTES,
    CanaryLaunchTag,
    RealKvSource,
)
from sglang.kernels.ops.kv_canary.verify_ref import (
    _compute_real_kv_hash_scalar,
    materialize_real_kv_sources,
)
from sglang.kernels.ops.kvcache.physical_ids import PhysicalRows
from sglang.srt.kv_canary.capacities import CanaryLaunchCapacities
from sglang.srt.kv_canary.config import CanaryMode
from sglang.srt.kv_canary.runner.canary_manager import CanaryManager
from sglang.srt.kv_canary.storage.api import CanaryBand, PoolKind
from sglang.srt.kv_canary.token_oracle.oracle import HashOracle
from sglang.srt.kv_canary.token_oracle.oracle_manager import TokenOracleManager
from sglang.srt.mem_cache.kv.alloc.id_space import IdSpaceKind
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.kv_canary.fixtures import (
    make_band,
    make_forward_batch,
    make_req_to_token_pool,
)
from sglang.test.kv_canary.runner_test_base import (
    make_config,
    make_perturb_config,
    slot_counts,
)
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=20, stage="extra-a", runner_config="1-gpu-small")


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required for real canary kernels")
class TestPaddedForward(CustomTestCase):
    def _init_manager(self, *, check_inputs=False, mode=CanaryMode.LOG):
        self.device = torch.device("cuda")
        pool = make_req_to_token_pool(self.device, max_seq_len=512)
        self.table = pool.req_to_token
        self.bands = (
            make_band(device=self.device, num_slots=530, has_real_kv=True),
            make_band(
                device=self.device,
                num_slots=530,
                has_real_kv=True,
                kind=PoolKind.SWA,
                id_table=torch.arange(530, device=self.device),
            ),
        )

        class Attention:
            def physical_rows(self, batch, *, sub_pool):
                ids = pool.req_to_token.index_select(0, batch.req_pool_indices)
                stores = (
                    batch.swa_stores if sub_pool == IdSpaceKind.SLIDING_WINDOW else None
                )
                return PhysicalRows.table(ids, 1, stores)

        self.manager = CanaryManager(
            backend_provider=Attention,
            config=make_config(
                mode=mode,
                enable_write_input_assert=check_inputs,
                real_kv_hash_mode=RealKvHashMode.ALL,
                enable_verify_token_assert=False,
            ),
            token_oracle_manager=TokenOracleManager(oracle=HashOracle(vocab_size=32000))
            if check_inputs
            else None,
            perturb_config=make_perturb_config(),
            bands=self.bands,
            device=self.device,
            req_to_token_pool=pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=1024,
                per_forward_write_req_capacity=3,
                per_forward_write_entry_capacity=257,
            ),
            swa_window_size=4,
        )
        self.manager.mark_init_finished()
        self.log = self.manager._device_state.violation_log

    def _forward(self, batch, *, mutate_positions_in_place: bool = False):
        manager = self.manager
        with (
            manager.with_ops_outside_graph(
                single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
            ),
            manager.with_active_single_forward_manager(0),
        ):
            pre = manager.pre_ops_maybe_inside_graph(batch)
            if mutate_positions_in_place:
                # Gemma4's default model forward increments positions in place
                # between HEAD and TAIL; PlanInput.snapshot must isolate TAIL.
                batch.positions.add_(1)
            # Simulate distinct KV writes in full and sliding-window layers.
            slots = batch.out_cache_loc[: batch.global_num_token_non_padded_cpu]
            for i, band in enumerate(self.bands):
                values = (slots * (7 + i) % 251).byte()
                band.real_kv_sources[0].tensor[slots] = values[:, None]
            manager.post_ops_maybe_inside_graph(batch, pre)
        manager.drain()
        return manager._workspace.observations[:, : batch.batch_size, 0].tolist()

    def _prefill(self, live, width, *, dp_padded=False):
        rows = torch.arange(width, device=self.device)
        slots = rows + 10
        self.table[1, :live] = slots[:live]
        batch = make_forward_batch(
            self.device,
            bs=1,
            is_extend=True,
            req_pool_indices=torch.tensor([int(live > 0)], device=self.device),
            seq_lens_list=(live or width,),
            extend_prefix_lens=rows[:1],
            extend_seq_lens=torch.tensor([live or width], device=self.device),
            global_num_token_non_padded_cpu=live,
            input_ids=rows + 100,
            positions=rows,
            out_cache_loc=slots,
        )
        batch.extend_num_tokens = width if dp_padded else live
        batch.swa_stores = slots if dp_padded else slots[:live]
        return batch

    def test_padded_prefill_and_idle_rank(self):
        """A bucket can exceed workspace capacity while SWA exposes only live stores."""
        self._init_manager(check_inputs=True)
        for live in (1, 63, 64, 65, 123, 255, 256, 257):
            with self.subTest(live=live):
                width = 128 if live == 123 else (256 if live <= 256 else 512)
                batch = self._prefill(live, width)
                padded = batch.out_cache_loc[live:]
                for band in self.bands:
                    band.labels[padded] = 0x5E
                res = self._forward(batch)
                self.assertEqual(res, [[live]] * 2)
                for band in self.bands:
                    self.assertTrue(torch.all(band.labels[padded] == 0x5E))
        # A DP peer may have extra padding or a completely synthetic request.
        for live in (64, 0):
            batch = self._prefill(live, 128, dp_padded=True)
            res = self._forward(batch)
            self.assertEqual(res, [[live or OBS_PADDING]] * 2)
        self.assertEqual(self.log.violation_write_index.item(), 0)

    def test_oversized_prefill_resets_phase_before_forward(self):
        self._init_manager()
        with self.assertRaisesRegex(RuntimeError, "write_entry_capacity"):
            self._forward(self._prefill(258, 512))
        checker = self.manager._single_forward_managers[0].phase_checker
        self.assertEqual(checker._phase.item(), checker._initial_phase)

    def test_short_window_stores_are_rejected(self):
        for mode in (CanaryMode.LOG, CanaryMode.RAISE):
            with self.subTest(mode=mode):
                self._init_manager(mode=mode)
                batch = self._prefill(123, 128)
                batch.swa_stores = batch.swa_stores[:-1]
                with self.assertRaisesRegex(ValueError, "Invalid physical write slice"):
                    self._forward(batch)
                with self.assertRaisesRegex(RuntimeError, "failed closed"):
                    self._forward(self._prefill(123, 128))
        self._init_manager()
        res = self._forward(self._prefill(123, 128))
        self.assertEqual(res, [[123]] * 2)
        self.assertEqual(self.log.violation_write_index.item(), 0)

    def test_gemma4_in_place_position_update_stays_clean(self):
        """TAIL must use the positions saved before the model changed them."""
        self._init_manager()
        batch = self._prefill(16, 16)
        res = self._forward(batch, mutate_positions_in_place=True)
        self.assertEqual(res, [[16]] * 2)
        self.assertEqual(self.log.violation_write_index.item(), 0)

    def test_mixed_requires_exactly_the_live_writes(self):
        """Three prefill tokens and one decode token share an eight-row bucket."""
        self._init_manager(check_inputs=True)
        self._forward(self._prefill(5, 8))
        rows = torch.arange(8, device=self.device)
        slots = rows + 20
        self.table[2, :3] = slots[:3]
        self.table[1, 5] = slots[3]
        batch = make_forward_batch(
            self.device,
            req_pool_indices=torch.tensor([2, 1], device=self.device),
            seq_lens_list=(3, 6),
            extend_prefix_lens=torch.tensor([0, 5], device=self.device),
            extend_seq_lens=torch.tensor([3, 1], device=self.device),
            input_ids=rows + 100,
            positions=torch.tensor([0, 1, 2, 5, 0, 0, 0, 0], device=self.device),
            out_cache_loc=slots,
            global_num_token_non_padded_cpu=4,
        )
        batch.forward_mode = ForwardMode.MIXED
        batch.extend_num_tokens = 8
        batch.swa_stores = slots[:4]
        for n in (1, 0, 2):
            with self.subTest(decode_length=n):
                batch.extend_seq_lens[1] = n
                res = self._forward(batch)
                ends = [3, 6] if n == 1 else [OBS_INCOMPLETE] * 2
                self.assertEqual(res, [ends] * 2)
                for plan in self.manager._workspace.write_plans:
                    self.assertEqual(
                        plan.write_offsets.tolist(), [0, 3, 4, 4] if n == 1 else [0] * 4
                    )
        self.assertEqual(self.log.violation_write_index.item(), 0)

    def test_tail_checks_the_live_terminal_digest(self):
        self._init_manager()
        self._forward(self._prefill(2, 2))
        # Both copies have valid links and fingerprints. Only the full
        # band's copy ends in a different token.
        for band in self.bands:
            band.labels[21].copy_(band.labels[11])
            kv = band.real_kv_sources[0].tensor
            kv[21].copy_(kv[11])
        self.bands[0].labels.view(torch.int64)[21, CANARY_FIELD_TOKEN] = 99

        self.table[1, 2] = 12
        batch = make_forward_batch(
            self.device,
            bs=1,
            seq_lens_list=(3,),
            input_ids=torch.tensor([33], device=self.device),
            out_cache_loc=torch.tensor([12], device=self.device),
            global_num_token_non_padded_cpu=1,
        )
        batch.swa_stores = batch.out_cache_loc
        manager = self.manager
        for reference in (False, True):
            with (
                self.subTest(reference=reference),
                patch(
                    "sglang.kernels.ops.kv_canary.verify.use_torch_reference",
                    return_value=reference,
                ),
                manager.with_ops_outside_graph(
                    single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
                ),
                manager.with_active_single_forward_manager(0),
            ):
                pre = manager.pre_ops_maybe_inside_graph(batch)
                for plan in pre.verify_plans:
                    plan.verify_slot_indices[1] = 21
                manager.post_ops_maybe_inside_graph(batch, pre)
                self.assertEqual(
                    manager._workspace.observations[:, 0, 0].tolist(),
                    [OBS_INCOMPLETE, 3],
                )
                self.assertEqual(self.log.violation_write_index.item(), 0)

    def test_decode_checks_the_sealed_prefix_after_padded_prefill(self):
        """Two prompts share a padded batch. Decode keeps a third, inactive lane."""
        self._init_manager()
        device = self.device
        reqs = torch.tensor([1, 2, 0], device=device)
        self.table[1, :7] = torch.arange(4, 11, device=device)
        self.table[2, :4] = torch.arange(12, 16, device=device)
        batch = make_forward_batch(
            device,
            bs=3,
            req_pool_indices=reqs,
            seq_lens_list=(5, 3, 0),
            is_extend=True,
            extend_prefix_lens=torch.zeros_like(reqs),
            extend_seq_lens=torch.tensor([5, 3, 0], device=device),
            global_num_token_non_padded_cpu=8,
            input_ids=torch.tensor(
                [11, 12, 13, 14, 15, 21, 22, 23, 0, 0], device=device
            ),
            positions=torch.tensor([0, 1, 2, 3, 4, 0, 1, 2, 0, 0], device=device),
            out_cache_loc=torch.tensor(
                [4, 5, 6, 7, 8, 12, 13, 14, 0, 0], device=device
            ),
        )
        batch.extend_num_tokens = 10
        batch.swa_stores = batch.out_cache_loc[:8]
        res = self._forward(batch)
        self.assertEqual(res, [[5, 3, OBS_PADDING]] * 2)

        # Eight live tokens, two passes, two bands.
        self.assertEqual(slot_counts(self.manager), (0, 32))

        decode = make_forward_batch(
            device,
            bs=3,
            req_pool_indices=reqs,
            seq_lens_list=(6, 4, 1),
            input_ids=torch.tensor([16, 24, 0], device=device),
            out_cache_loc=torch.tensor([9, 15, 0], device=device),
            global_num_token_non_padded_cpu=2,
        )
        decode.swa_stores = decode.out_cache_loc
        res = self._forward(decode)
        self.assertEqual(res, [[6, 4, OBS_PADDING]] * 2)
        self.assertEqual(self.log.violation_write_index.item(), 0)

        # FULL sees 5+3 cached rows, SWA sees 4+3, both checked twice.
        self.assertEqual(slot_counts(self.manager), (30, 40))

        # Check the complete chain against CPU values, including the decode append.
        for band in self.bands:
            sources = materialize_real_kv_sources(
                real_kv_sources=band.real_kv_sources,
                real_kv_hash_mode=RealKvHashMode.ALL,
                slot_indices=[4, 5, 6, 7, 8, 9, 12, 13, 14, 15],
                work_device=torch.device("cpu"),
            )
            labels = band.labels.view(torch.int64).cpu()
            for first, tokens in ((4, range(11, 17)), (12, range(21, 25))):
                prev = to_signed_int64(splitmix64(CANARY_CHAIN_ANCHOR))
                for pos, token in enumerate(tokens):
                    slot = first + pos
                    kv = _compute_real_kv_hash_scalar(
                        slot_idx=slot, host_sources=sources
                    )
                    self.assertEqual(
                        labels[slot].tolist(), [token, pos, prev, to_signed_int64(kv)]
                    )
                    prev = to_signed_int64(canary_chain_extend_hash(prev, token, pos))

        # Corrupt a cached window slot and check that the next decode sees it.
        self.bands[1].real_kv_sources[0].tensor[8, 5] ^= 1
        next_batch = make_forward_batch(
            device,
            bs=1,
            seq_lens_list=(7,),
            global_num_token_non_padded_cpu=1,
            input_ids=torch.tensor([17], device=device),
            out_cache_loc=torch.tensor([10], device=device),
        )
        next_batch.swa_stores = next_batch.out_cache_loc
        self._forward(next_batch)
        self.assertGreater(self.log.violation_write_index.item(), 0)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA graph replay requires CUDA")
class TestPaddedDecodeReplay(CustomTestCase):
    def test_replay_follows_remapped_pages_when_the_batch_shrinks(self):
        """Replay must follow the new pages even when inactive columns still contain garbage."""
        device = torch.device("cuda")
        page_size, num_slots, shift = 4, 128, 16
        pool = make_req_to_token_pool(device)
        # Each request starts with two contiguous pages. SWA uses different slots.
        pool.req_to_token[1:5, :8] = torch.arange(8, 40, device=device).view(4, 8)
        lut = torch.zeros(num_slots, dtype=torch.int64, device=device)
        lut[page_size:-shift] = torch.arange(
            page_size + shift, num_slots, device=device
        )

        def band(kind):
            kv = torch.zeros(
                num_slots // page_size, page_size * 16, dtype=torch.uint8, device=device
            )
            return CanaryBand(
                kind=kind,
                labels=torch.zeros(
                    num_slots, CANARY_SLOT_BYTES, dtype=torch.uint8, device=device
                ),
                real_kv_sources=(
                    RealKvSource(
                        tensor=kv,
                        page_size=page_size,
                        token_stride_bytes=16,
                        read_bytes_per_segment=16,
                    ),
                ),
                first_slot=page_size,
                kv_token_id_vs_position_offset=0,
                swa_index_lut=lut if kind == PoolKind.SWA else None,
            )

        full, swa = band(PoolKind.FULL), band(PoolKind.SWA)
        full_kv, swa_kv = (
            b.real_kv_sources[0].tensor.view(-1, 16) for b in (full, swa)
        )

        class Attention:
            def physical_rows(self, batch, *, sub_pool):
                if sub_pool == IdSpaceKind.SLIDING_WINDOW:
                    return PhysicalRows.table(
                        batch.swa_pages, page_size, batch.swa_stores
                    )
                return PhysicalRows.table(batch.pages, page_size)

        manager = CanaryManager(
            backend_provider=Attention,
            config=make_config(
                mode=CanaryMode.LOG,
                real_kv_hash_mode=RealKvHashMode.ALL,
                enable_verify_token_assert=False,
            ),
            perturb_config=make_perturb_config(),
            bands=(full, swa),
            device=device,
            req_to_token_pool=pool,
            launch_capacities=CanaryLaunchCapacities(
                per_forward_verify_capacity=256,
                per_forward_write_req_capacity=4,
                per_forward_write_entry_capacity=4,
            ),
            swa_window_size=6,
        )
        poison = 999999

        def run(batch, *, capture=None, replay=None):
            with (
                manager.with_ops_outside_graph(
                    single_forward_indices=[0], maybe_inaccurate_forward_batch=batch
                ),
                manager.with_active_single_forward_manager(0),
            ):
                if replay is not None:
                    replay.replay()
                    return
                with (
                    torch.cuda.graph(capture) if capture is not None else nullcontext()
                ):
                    normal_decode_set_metadata(
                        batch.cache_lens,
                        batch.cu_lens,
                        batch.pages,
                        pool.req_to_token,
                        batch.req_pool_indices,
                        batch.pages.shape[1],
                        batch.seq_lens,
                        seq_len_delta=0,
                        page_size=page_size,
                        swa_page_table=batch.swa_pages,
                        full_to_swa_index_mapping=lut,
                        zero_tail=False,
                    )
                    pre = manager.pre_ops_maybe_inside_graph(batch)
                    values = batch.input_ids.byte()[:, None].expand(-1, 16)
                    full_kv.index_copy_(0, batch.out_cache_loc, values)
                    swa_kv.index_copy_(0, batch.swa_stores, values)
                    manager.post_ops_maybe_inside_graph(batch, pre)

        graphs = {}
        for bs in (1, 4):
            padding = torch.zeros(bs, dtype=torch.int64, device=device)
            batch = make_forward_batch(
                device,
                bs=bs,
                seq_lens_list=(1,) * bs,
                req_pool_indices=padding,
                positions=padding.clone(),
                out_cache_loc=torch.arange(bs, device=device),
            )
            batch.swa_stores = batch.out_cache_loc.clone()
            batch.pages = torch.full((bs, 8), poison, dtype=torch.int32, device=device)
            batch.swa_pages = batch.pages.clone()
            batch.cache_lens = torch.empty_like(batch.seq_lens)
            batch.cu_lens = torch.empty(bs + 1, dtype=torch.int32, device=device)
            run(batch)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            run(batch, capture=graph)
            graphs[bs] = graph, batch
        manager.mark_init_finished()
        lengths = [0] * 4

        def step(active, bucket):
            graph, batch = graphs[bucket]
            batch.pages.fill_(poison)
            batch.swa_pages.fill_(poison)
            for i in range(bucket):
                req = i + 1 if i < active else 0
                pos = lengths[i] if req else 0
                # Inactive lanes write to distinct scratch slots on the reserved page.
                slot = int(pool.req_to_token[req, pos]) if req else i
                batch.req_pool_indices[i] = req
                batch.seq_lens[i] = pos + 1
                batch.positions[i] = pos
                batch.input_ids[i] = req * 10 + pos
                batch.out_cache_loc[i] = slot
                batch.swa_stores[i] = slot + shift if req else i
                lengths[i] += int(req != 0)
            run(batch, replay=graph)

        for bs in (4, 1, 4, 1):
            step(bs, bs)
        step(2, 4)  # Request 1 crosses onto its second page in a padded batch.
        # Move the first sealed row of that page from slot 12 to slot 80.
        for b, kv, delta in ((full, full_kv, 0), (swa, swa_kv, shift)):
            kv[80 + delta].copy_(kv[12 + delta])
            b.labels[80 + delta].copy_(b.labels[12 + delta])
        pool.req_to_token[1, 4:8] = torch.arange(80, 84, device=device)
        step(1, 1)
        step(2, 4)
        manager.drain()
        log = manager._device_state.violation_log
        self.assertEqual(log.violation_write_index.item(), 0)
        self.assertEqual(graphs[4][1].pages[0, -1].item(), poison)

        # Corrupt the row copied to each band's new page, leaving the old copies intact.
        full_kv[80, 0] ^= 1
        swa_kv[80 + shift, 0] ^= 1
        step(1, 1)
        manager.drain()
        records = log.violation_ring[: log.violation_write_index.item()].tolist()
        self.assertCountEqual(
            [
                (row[VIOLATION_FIELD_KERNEL_KIND], row[VIOLATION_FIELD_SLOT_IDX])
                for row in records
                if row[VIOLATION_FIELD_FAIL_REASON_BITS]
                & int(FailReason.VERIFY_REAL_KV_HASH_MISMATCH)
            ],
            [(CanaryLaunchTag.TAIL_FULL, 80), (CanaryLaunchTag.TAIL_SWA, 80 + shift)],
        )


if __name__ == "__main__":
    unittest.main()
