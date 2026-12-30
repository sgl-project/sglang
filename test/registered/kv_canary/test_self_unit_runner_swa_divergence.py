from __future__ import annotations

import logging
import unittest
from types import SimpleNamespace

import torch

from sglang.kernels.ops.kv_canary.verify import VerifyPlan
from sglang.srt.environ import envs
from sglang.srt.kv_canary.runner import swa_divergence as swa_div_module
from sglang.srt.kv_canary.runner.swa_divergence import (
    SwaDivergenceLog,
    SwaDivergenceReporter,
    compute_swa_full_idx_divergence,
)
from sglang.srt.kv_canary.storage.api import PoolKind
from sglang.srt.utils import create_device_stream
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.kv_canary.fixtures import DEFAULT_DEVICE, make_band, make_forward_batch
from sglang.test.kv_canary.runner_test_base import CanaryManagerTestCase, make_manager
from sglang.test.test_utils import CustomTestCase

register_cuda_ci(est_time=14, stage="extra-a", runner_config="1-gpu-small")
register_amd_ci(est_time=45, suite="extra-a-test-1-gpu-small-amd")
register_xpu_ci(est_time=60, suite="extra-test-1-gpu-xpu")


def _make_verify_plan(value: int) -> VerifyPlan:
    plan = VerifyPlan.allocate(verify_capacity=4, device=DEFAULT_DEVICE)
    plan.verify_num_valid.copy_(torch.tensor([value], dtype=torch.int32))
    return plan


def _make_allocator_stub(mapping: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(full_to_swa_index_mapping=mapping)


def _make_req_to_token_pool_stub(req_to_token: torch.Tensor) -> SimpleNamespace:
    return SimpleNamespace(req_to_token=req_to_token)


def _make_identity_mapping(size: int) -> torch.Tensor:
    return torch.arange(size, dtype=torch.int64, device=DEFAULT_DEVICE)


def _make_identity_req_to_token(num_reqs: int, max_seq_len: int) -> torch.Tensor:
    base = torch.arange(
        num_reqs * max_seq_len, dtype=torch.int64, device=DEFAULT_DEVICE
    )
    return base.view(num_reqs, max_seq_len)


def _make_forward_batch(
    *, req_pool_indices: torch.Tensor, seq_lens: torch.Tensor
) -> SimpleNamespace:
    return SimpleNamespace(req_pool_indices=req_pool_indices, seq_lens=seq_lens)


def _parse_swa_divergence_line(line: str) -> SwaDivergenceLog:
    parsed = SwaDivergenceLog.parse(line)
    if parsed is None:
        raise AssertionError(f"line does not match swa_divergence format: {line!r}")
    return parsed


def _run_compute(
    *,
    swa_allocator: SimpleNamespace,
    req_to_token_pool: SimpleNamespace,
    forward_batch: SimpleNamespace,
) -> int:
    count = compute_swa_full_idx_divergence(
        swa_allocator=swa_allocator,
        req_to_token_pool=req_to_token_pool,
        maybe_inaccurate_forward_batch=forward_batch,
    )
    return int(count.item())


class TestSwaFullIdxDivergenceCompute(CustomTestCase):
    def test_compute_returns_zero_when_empty_batch(self) -> None:
        mapping = _make_identity_mapping(size=64)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=16)

        forward_batch = _make_forward_batch(
            req_pool_indices=torch.empty(0, dtype=torch.int64, device=DEFAULT_DEVICE),
            seq_lens=torch.empty(0, dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=forward_batch,
            ),
            0,
        )

    def test_compute_returns_zero_when_all_identity(self) -> None:
        mapping = _make_identity_mapping(size=64)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=16)

        forward_batch = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [0, 2], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([8, 5], dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=forward_batch,
            ),
            0,
        )

    def test_compute_counts_swa_full_idx_divergence_in_live_range(self) -> None:
        mapping = _make_identity_mapping(size=64)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=16)

        mapping[0] = 50
        mapping[1] = 51
        mapping[17] = 60

        forward_batch = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [0, 1], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([8, 8], dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=forward_batch,
            ),
            3,
        )

    def test_compute_ignores_swa_mapping_zero(self) -> None:
        # SWATokenToKVPoolAllocator writes 0 into full_to_swa_index_mapping for
        # FULL pool slots beyond the sliding window. Those entries are expected,
        # not real divergence, so the count must skip them.
        mapping = _make_identity_mapping(size=64)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=16)

        mapping[3] = 0
        mapping[5] = 0
        mapping[7] = 42

        forward_batch = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [0], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([8], dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=forward_batch,
            ),
            1,
        )

    def test_compute_ignores_writes_outside_seq_lens(self) -> None:
        mapping = _make_identity_mapping(size=128)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=32)

        mapping[20] = 99
        mapping[28] = 77

        forward_batch = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [0], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([10], dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=forward_batch,
            ),
            0,
        )

    def test_compute_reflects_current_forward_batch(self) -> None:
        mapping = _make_identity_mapping(size=64)
        req_to_token = _make_identity_req_to_token(num_reqs=4, max_seq_len=16)

        mapping[0] = 41
        mapping[1] = 42
        mapping[32] = 99
        mapping[33] = 100

        fb_req0 = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [0], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([4], dtype=torch.int64, device=DEFAULT_DEVICE),
        )
        fb_req2 = _make_forward_batch(
            req_pool_indices=torch.tensor(
                [2], dtype=torch.int64, device=DEFAULT_DEVICE
            ),
            seq_lens=torch.tensor([4], dtype=torch.int64, device=DEFAULT_DEVICE),
        )

        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=fb_req0,
            ),
            2,
        )
        self.assertEqual(
            _run_compute(
                swa_allocator=_make_allocator_stub(mapping),
                req_to_token_pool=_make_req_to_token_pool_stub(req_to_token),
                forward_batch=fb_req2,
            ),
            2,
        )


class TestSwaDivergenceLogFindAll(CustomTestCase):
    def test_find_all_returns_every_sample_in_order(self) -> None:
        text = "\n".join(
            SwaDivergenceLog(
                forward_ct=ct,
                verify_full=100 * ct,
                verify_swa=10 * ct,
                swa_full_idx_divergence=ct,
                swa_out_of_window_tokens=0,
            ).format()
            for ct in (20, 40, 60)
        )
        parsed = SwaDivergenceLog.find_all(text)
        self.assertEqual([p.forward_ct for p, _ in parsed], [20, 40, 60])

    def test_find_all_peak_survives_trailing_zero_sample(self) -> None:
        text = "\n".join(
            SwaDivergenceLog(
                forward_ct=ct,
                verify_full=1,
                verify_swa=0,
                swa_full_idx_divergence=1,
                swa_out_of_window_tokens=oow,
            ).format()
            for ct, oow in ((20, 0), (40, 4080), (60, 0))
        )
        parsed = SwaDivergenceLog.find_all(text)
        self.assertEqual(max(p.swa_out_of_window_tokens for p, _ in parsed), 4080)
        self.assertEqual(parsed[-1][0].swa_out_of_window_tokens, 0)

    def test_find_all_returns_empty_list_when_no_lines(self) -> None:
        self.assertEqual(SwaDivergenceLog.find_all("nothing here\n"), [])


class TestCanaryManagerSwaDivergenceWiring(CanaryManagerTestCase):
    def test_report_pairs_live_mapping_with_completed_forward_counts(self) -> None:
        batch = make_forward_batch(self.device, bs=1, seq_lens_list=(6,))
        full = make_band(device=self.device, kind=PoolKind.FULL, num_slots=1)
        swa = make_band(device=self.device, kind=PoolKind.SWA, num_slots=1)
        full_plan, swa_plan = _make_verify_plan(10), _make_verify_plan(3)
        for has_window in (False, True):
            with self.subTest(has_window=has_window):
                manager = make_manager(device=self.device)
                mapping = _make_identity_mapping(16)
                rows = _make_identity_req_to_token(2, 6)
                reporter = SwaDivergenceReporter(
                    device=self.device,
                    d2h_stream=create_device_stream(self.device),
                    interval=2,
                    swa_allocator=_make_allocator_stub(mapping) if has_window else None,
                    req_to_token_pool=_make_req_to_token_pool_stub(rows),
                )
                manager._swa_divergence_report = reporter
                initial = 2**31 - 1
                reporter.verify_total_count_device.fill_(initial)
                self.assertEqual(
                    reporter.verify_total_count_device.nbytes,
                    reporter.allocation_bytes(),
                )
                with self.assertLogs(
                    swa_div_module.logger.name, level=logging.INFO
                ) as logs:
                    for step in range(1, 6):
                        # Request 1 uses slots 6..11. Reuse them once the forward starts.
                        mapping[6:12] = 0
                        mapping[6 : 6 + step] = 15
                        with manager.with_ops_outside_graph(
                            single_forward_indices=[],
                            maybe_inaccurate_forward_batch=batch,
                        ):
                            mapping[6:12] = -1
                            reporter.observe_after_invoke_plan(
                                group=full, verify_plan=full_plan
                            )
                            reporter.observe_after_invoke_plan(
                                group=swa, verify_plan=swa_plan
                            )
                        self.assertEqual(len(logs.output), (step - 1) // 2)
                self.assertEqual(
                    [_parse_swa_divergence_line(line) for line in logs.output],
                    [
                        SwaDivergenceLog(
                            forward_ct=i,
                            verify_full=initial + 10 * i,
                            verify_swa=initial + 3 * i,
                            swa_full_idx_divergence=i if has_window else 0,
                            swa_out_of_window_tokens=6 - i if has_window else 0,
                        )
                        for i in (2, 4)
                    ],
                )

    def test_swa_divergence_report_is_none_when_env_disabled(self) -> None:
        with (
            envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.override(0),
            envs.SGLANG_KV_CANARY_PERTURB_TARGET_GROUP.override("full"),
        ):
            manager = make_manager(device=self.device)
        self.assertIsNone(manager._swa_divergence_report)

    def test_swa_divergence_report_present_when_env_enabled(self) -> None:
        with (
            envs.SGLANG_KV_CANARY_SWA_DIVERGENCE_STATS_INTERVAL.override(20),
            envs.SGLANG_KV_CANARY_PERTURB_TARGET_GROUP.override("full"),
        ):
            manager = make_manager(device=self.device)
        self.assertIsNotNone(manager._swa_divergence_report)
        self.assertIsInstance(manager._swa_divergence_report, SwaDivergenceReporter)


if __name__ == "__main__":
    unittest.main()
