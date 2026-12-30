"""Unit tests for KV transfer side-stream SM reservations."""

from __future__ import annotations

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.kernels.ops.kvcache.hicache import DEFAULT_BLOCK_QUOTA, TMA_BLOCK_QUOTA
from sglang.srt.environ import envs
from sglang.srt.managers import hisparse_coordinator
from sglang.srt.managers.hisparse_coordinator import HiSparseCoordinator
from sglang.srt.mem_cache.l2_transfer import (
    l2_transfer_side_stream_sms,
    l2_transfer_stream_block_quota,
    register_l2_transfer_side_stream_sms,
)
from sglang.srt.runtime_context import (
    get_context,
    get_resources,
    reset_context,
    restore_context,
    side_stream_reserved_sms,
    snapshot_context,
)
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _fake_arch(*, is_cuda: bool, sm_major: int):
    return SimpleNamespace(
        cuda=object() if is_cuda else None,
        is_sm_at_least=lambda major, minor=0: is_cuda and sm_major >= major,
    )


class TestSideStreamSmRegistration(CustomTestCase):
    def setUp(self):
        super().setUp()
        self._saved_context = snapshot_context()
        reset_context()
        # Isolate quota tests from ambient environment overrides.
        self._load_quota_override = envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA.override(None)
        self._load_quota_override.__enter__()
        self.addCleanup(self._load_quota_override.__exit__, None, None, None)
        self._aot_quota_override = envs.SGLANG_HICACHE_BLOCK_QUOTA.override(None)
        self._aot_quota_override.__enter__()
        self.addCleanup(self._aot_quota_override.__exit__, None, None, None)

    def tearDown(self):
        restore_context(self._saved_context)
        super().tearDown()

    def test_l2_transfer_quota_derives_from_hicache_constants(self):
        sm100 = _fake_arch(is_cuda=True, sm_major=10)
        sm80 = _fake_arch(is_cuda=True, sm_major=8)
        non_cuda = _fake_arch(is_cuda=False, sm_major=0)

        with patch("sglang.kernels.arch.current_arch", return_value=sm100):
            self.assertEqual(l2_transfer_stream_block_quota("direct"), 0)
            self.assertEqual(l2_transfer_side_stream_sms("direct"), 0)
            self.assertEqual(
                l2_transfer_stream_block_quota("kernel", is_load=False),
                TMA_BLOCK_QUOTA,
            )
            self.assertEqual(l2_transfer_side_stream_sms("kernel"), 2 * TMA_BLOCK_QUOTA)
            self.assertEqual(
                l2_transfer_side_stream_sms("kernel", enable_load=False),
                TMA_BLOCK_QUOTA,
            )
            with envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA.override(6):
                self.assertEqual(
                    l2_transfer_stream_block_quota("kernel", is_load=True), 6
                )
                self.assertEqual(
                    l2_transfer_stream_block_quota("kernel", is_load=False),
                    TMA_BLOCK_QUOTA,
                )
                self.assertEqual(
                    l2_transfer_side_stream_sms("kernel"), 6 + TMA_BLOCK_QUOTA
                )
            # Lower load override keeps stock quota floor so MLA / page_unified
            # pools (which ignore the override) never under-reserve.
            with envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA.override(1):
                self.assertEqual(
                    l2_transfer_stream_block_quota("kernel", is_load=True),
                    TMA_BLOCK_QUOTA,
                )
            # Independent AOT block quota override applies to both directions;
            # non-positive or malformed values fall back to the stock quota
            # during env parsing (including ServerArgs.resolve_once validation),
            # matching sgl_kernel.kvcacheio.
            with envs.SGLANG_HICACHE_BLOCK_QUOTA.override(8):
                self.assertEqual(l2_transfer_side_stream_sms("kernel"), 16)
            for unset_val in (0, -4, "abc"):
                with envs.SGLANG_HICACHE_BLOCK_QUOTA.override(unset_val):
                    ServerArgs(model_path="dummy").resolve_once()
                    self.assertEqual(
                        l2_transfer_side_stream_sms("kernel"), 2 * TMA_BLOCK_QUOTA
                    )

        with patch("sglang.kernels.arch.current_arch", return_value=sm80):
            self.assertEqual(
                l2_transfer_side_stream_sms("kernel"), 2 * DEFAULT_BLOCK_QUOTA
            )

        with (
            patch("sglang.kernels.arch.current_arch", return_value=non_cuda),
            envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA.override(6),
        ):
            # Non-CUDA pools ignore SGLANG_HICACHE_LOAD_BLOCK_QUOTA.
            self.assertEqual(
                l2_transfer_stream_block_quota("kernel", is_load=True),
                DEFAULT_BLOCK_QUOTA,
            )

    def test_register_l2_transfer_side_stream_sms(self):
        sm100 = _fake_arch(is_cuda=True, sm_major=10)
        with patch("sglang.kernels.arch.current_arch", return_value=sm100):
            # Unpublished RuntimeContext is a safe no-op.
            register_l2_transfer_side_stream_sms()
            self.assertEqual(get_resources().side_stream_sm_reservations, {})

            cases = [
                ({}, 0),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "hicache_io_backend": "direct",
                    },
                    0,
                ),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "hicache_io_backend": "kernel",
                    },
                    2 * TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_offload_kvcache": True,
                        "hicache_io_backend": "kernel",
                    },
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_offload_kvcache": True,
                        "hicache_io_backend": "direct",
                    },
                    0,
                ),
                # Genuinely backup-only PD decode host-pool retraction overlaps
                # forwards on device_to_host_stream (earlier pages) when the
                # scheduler runs ahead of forwards (overlap or PP), skips when
                # PP=1 without overlap, and never overlaps fenced last-page D2H
                # with forwards. Under PP, both retraction directions cannot
                # simultaneously overlap a forward, so it reserves
                # max(load_quota, backup_quota).
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                    },
                    0,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "direct",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    0,
                ),
                # Explicit decode radix cache + host-pool retraction enables
                # HiCache write-through on tree_core while enable_decode_hicache
                # stays False: PP=1 only overlaps async D2H write-through
                # (even without overlap scheduling); PP>1 also overlaps
                # move_resumed H2D restores.
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_radix_cache": True,
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                    },
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_radix_cache": True,
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    TMA_BLOCK_QUOTA,
                ),
                # Full HiCache + host-pool retraction still needs only one H2D
                # + one D2H quota because the fenced last-page D2H never
                # overlaps forwards.
                (
                    {
                        "enable_hierarchical_cache": True,
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    2 * TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    2 * TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                    },
                    2 * TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_offload_kvcache": True,
                        "hicache_io_backend": "kernel",
                    },
                    3 * TMA_BLOCK_QUOTA,
                ),
            ]
            for overrides, expected_sms in cases:
                with self.subTest(overrides=overrides):
                    reset_context()
                    with get_context().override_server_args(
                        model_path="dummy", **overrides
                    ):
                        register_l2_transfer_side_stream_sms()
                    self.assertEqual(side_stream_reserved_sms(), expected_sms)

            # Quota-override discrimination across retraction modes:
            # - PP=1 overlap backup-only uses D2H backup quota only (ignores load override).
            # - PP backup-only reserves max(load_quota, backup_quota) since both
            #   retraction directions cannot simultaneously overlap a forward.
            # - Full HiCache or explicit decode-radix host-pool reserves load + 1 D2H.
            quota_cases = [
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    {"SGLANG_HICACHE_LOAD_BLOCK_QUOTA": 16},
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    {"SGLANG_HICACHE_LOAD_BLOCK_QUOTA": 16},
                    16,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    {"SGLANG_HICACHE_BLOCK_QUOTA": 8},
                    8,
                ),
                (
                    {
                        "enable_hierarchical_cache": True,
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    {"SGLANG_HICACHE_LOAD_BLOCK_QUOTA": 16},
                    16 + TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_radix_cache": True,
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                    },
                    {"SGLANG_HICACHE_LOAD_BLOCK_QUOTA": 16},
                    TMA_BLOCK_QUOTA,
                ),
                (
                    {
                        "disaggregation_mode": "decode",
                        "disaggregation_decode_enable_radix_cache": True,
                        "disaggregation_decode_retraction_backup": "host_pool",
                        "hicache_io_backend": "kernel",
                        "disable_overlap_schedule": True,
                        "pp_size": 2,
                    },
                    {"SGLANG_HICACHE_LOAD_BLOCK_QUOTA": 16},
                    16 + TMA_BLOCK_QUOTA,
                ),
            ]
            for server_overrides, env_overrides, expected_sms in quota_cases:
                with self.subTest(
                    server_overrides=server_overrides,
                    env_overrides=env_overrides,
                ):
                    reset_context()
                    with (
                        envs.SGLANG_HICACHE_LOAD_BLOCK_QUOTA.override(
                            env_overrides.get("SGLANG_HICACHE_LOAD_BLOCK_QUOTA")
                        ),
                        envs.SGLANG_HICACHE_BLOCK_QUOTA.override(
                            env_overrides.get("SGLANG_HICACHE_BLOCK_QUOTA")
                        ),
                        get_context().override_server_args(
                            model_path="dummy",
                            **server_overrides,
                        ),
                    ):
                        register_l2_transfer_side_stream_sms()
                    self.assertEqual(side_stream_reserved_sms(), expected_sms)

    def test_hisparse_staging_and_prefetch_self_registration(self):
        sm100 = _fake_arch(is_cuda=True, sm_major=10)
        fake_device_module = SimpleNamespace(
            Stream=lambda: object(),
            Event=lambda: object(),
        )
        shared = [False, True, False, True]
        cases = [
            # Non-PD without / with shared-index prefetch.
            ({"disaggregation_mode": "null"}, None, 4, {"hisparse_staging": 4}),
            (
                {"disaggregation_mode": "null"},
                shared,
                4,
                {"hisparse_staging": 4, "hisparse_prefetch": 4},
            ),
            # PD decode with matching vs mismatched pattern length (hybrid/doubled-attn).
            ({"disaggregation_mode": "decode"}, shared, 4, {"hisparse_prefetch": 4}),
            ({"disaggregation_mode": "decode"}, shared, 2, {}),
            # Steady-state PD prefill skips both; role-switch keeps prefetch.
            ({"disaggregation_mode": "prefill"}, shared, 4, {}),
            (
                {
                    "disaggregation_mode": "prefill",
                    "enable_pd_role_switch": True,
                },
                shared,
                4,
                {"hisparse_prefetch": 4},
            ),
        ]
        for disagg_overrides, pattern, layer_num, expected in cases:
            with self.subTest(
                disagg_overrides=disagg_overrides,
                has_pattern=pattern is not None,
                layer_num=layer_num,
            ):
                reset_context()
                stub = SimpleNamespace(
                    device="cpu",
                    spec_swap=SimpleNamespace(miss_plan_capacity=8),
                )
                stub._register_prefetch_side_stream_sms = lambda s=stub: (
                    HiSparseCoordinator._register_prefetch_side_stream_sms(s)
                )
                with (
                    get_context().override_server_args(
                        model_path="dummy", enable_hisparse=True, **disagg_overrides
                    ),
                    patch("sglang.kernels.arch.current_arch", return_value=sm100),
                    patch.object(
                        hisparse_coordinator, "device_module", fake_device_module
                    ),
                    patch.object(hisparse_coordinator, "_is_xpu", False),
                ):
                    HiSparseCoordinator._register_staging_side_stream_sms()
                    HiSparseCoordinator._init_shared_index_prefetch(
                        stub,
                        shared_index_layers=pattern,
                        layer_num=layer_num,
                        max_num_req_slots=2,
                    )
                self.assertEqual(
                    get_resources().side_stream_sm_reservations,
                    expected,
                )


if __name__ == "__main__":
    unittest.main()
