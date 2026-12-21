import unittest
from types import SimpleNamespace
from unittest.mock import patch

from sglang.srt.mem_cache.allocation_sizing import fit_mamba_requests
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestStaticMambaPoolSizing(CustomTestCase):
    @staticmethod
    def _kv_bytes_for_tokens(tokens: int) -> int:
        return ((tokens + 3) // 4) * 4 * 8

    def _fit(self, budget: int, *, target=24, context=64, state_bytes=17):
        return fit_mamba_requests(
            target,
            available_bytes=budget,
            context_tokens=context,
            state_bytes_per_request=state_bytes,
            fixed_state_bytes=9,
            kv_bytes_for_tokens=self._kv_bytes_for_tokens,
        )

    def test_respects_target_when_more_requests_could_fit(self):
        self.assertEqual(self._fit(960), 24)

    def test_preserves_context_at_byte_boundary(self):
        self.assertEqual(self._fit(929), 24)
        self.assertEqual(self._fit(928), 23)

    def test_preserves_kv_capacity_for_admission_bound(self):
        self.assertEqual(self._fit(225, context=8), 6)

    def test_mtp_scratch_can_reduce_effective_concurrency(self):
        self.assertEqual(self._fit(885, target=32, state_bytes=14), 26)
        self.assertEqual(self._fit(885, target=32, state_bytes=17), 21)

    def test_no_requests_fit(self):
        self.assertEqual(self._fit(537), 0)


class TestStaticMambaPoolConfigurator(CustomTestCase):
    @staticmethod
    def _size(
        *,
        requested=24,
        opt_in=True,
        explicit_size=None,
        explicit_ratio=None,
        decode_ahead=1,
        replay_row_bytes=0,
        extra_row_bytes=0,
        reserved_kv_bytes=32,
    ):
        from sglang.srt.mem_cache import kv_cache_configurator as kcc
        from sglang.srt.model_executor import pool_configurator as pc

        schedule = SimpleNamespace(
            max_running_requests=requested,
            max_mamba_cache_size=explicit_size,
            mamba_full_memory_ratio=0.9,
            mamba_cache_size_from_max_running_requests=opt_in,
            max_total_tokens=None,
        )

        def override(_source, **updates):
            vars(schedule).update(updates)

        configurator = kcc.KVCacheConfigurator.__new__(kcc.KVCacheConfigurator)
        configurator.mambaish_config = SimpleNamespace(
            mamba2_cache_params=SimpleNamespace(
                layers=[1],
                mamba_cache_per_req=32,
                replayssm_ring_bytes_per_req=lambda *, record_len: replay_row_bytes,
            )
        )
        configurator.hybrid_gdn_config = configurator.mambaish_config
        configurator.hybrid_kda_config = None
        configurator.extra_mamba_cache_bytes_per_request_row = extra_row_bytes
        configurator.model_config = SimpleNamespace(context_len=64)
        configurator.server_args = SimpleNamespace(
            mamba_full_memory_ratio=explicit_ratio
        )
        configurator.spec_algorithm = SimpleNamespace(is_none=lambda: False)
        configurator.attn_dp_size = configurator.pp_size = 1
        configurator.page_size = 4
        configurator.post_capture_kv_active = False
        configurator.post_capture_mamba_active = False

        pool = pc.DefaultPoolConfigurator.__new__(pc.DefaultPoolConfigurator)
        pool._cell_size = 8
        pool._fixed_overhead_bytes = 0
        pool._fused_sparse_kv = False
        disagg = SimpleNamespace(
            disaggregation_mode="null", enable_pd_role_switch=False
        )
        toggles = SimpleNamespace(
            mamba=SimpleNamespace(
                enable_linear_replayssm_spec=bool(replay_row_bytes),
                decode_state_free_radix=False,
                linear_replayssm_cache_len=4,
            )
        )
        with (
            patch.object(
                kcc, "get_context", return_value=SimpleNamespace(override=override)
            ),
            patch.object(kcc, "get_schedule", return_value=schedule),
            patch.object(
                kcc, "get_parallel", return_value=SimpleNamespace(attn_dcp_size=1)
            ),
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(kcc, "get_exec", return_value=toggles),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(disable_radix_cache=False),
            ),
            patch.object(
                kcc,
                "get_spec",
                return_value=SimpleNamespace(speculative_num_draft_tokens=4),
            ),
            patch.object(kcc, "max_speculative_num_draft_tokens", return_value=4),
            patch.object(kcc, "get_decode_ahead", return_value=decode_ahead),
            patch.object(kcc, "pp_spec_stable_rows_enabled", return_value=False),
            patch.object(kcc, "_pd_prefill_skips_mamba_spec_state", return_value=False),
            patch.object(pc, "create_memory_pool_configurator", return_value=pool),
            patch.object(configurator, "fused_entry_bytes", return_value=None),
            patch.object(configurator, "_req_pool_pre_alloc_size", return_value=0),
            patch.object(
                configurator,
                "_replayssm_spec_model",
                return_value=bool(replay_row_bytes),
            ),
            patch.object(configurator, "_mamba2_replayssm_spec", return_value=False),
            patch.object(configurator, "_calculate_mamba_ratio", return_value=5),
            patch.object(
                configurator, "_linear_lossless_verify_enabled", return_value=False
            ),
        ):
            remaining_gib = configurator._handle_max_mamba_cache(
                7648 / (1 << 30), reserved_kv_bytes=reserved_kv_bytes
            )
        remaining_bytes = int(remaining_gib * (1 << 30)) - reserved_kv_bytes
        return schedule.max_mamba_cache_size, remaining_bytes

    def test_concurrency_allocates_slots_and_preserves_kv(self):
        # 120 + 1 state slots, 24 + 1 verify rows of four snapshots, and
        # a draft ring leave 68 KV tokens, including one prefill page.
        self.assertEqual(self._size(), (120, 544))

    def test_extra_kv_reservation_reduces_fitted_requests(self):
        # One byte more than the exact fit must leave room for the KV context.
        self.assertEqual(self._size(reserved_kv_bytes=33), (115, 831))

    def test_large_decode_lookahead_reserves_more_than_one_prefill_page(self):
        self.assertEqual(self._size(decode_ahead=8), (115, 832))

    def test_request_scoped_replay_ring_scales_with_fitted_requests(self):
        self.assertEqual(self._size(replay_row_bytes=400), (55, 1024))

    def test_extra_request_rows_scale_with_fitted_requests(self):
        self.assertEqual(self._size(extra_row_bytes=200), (65, 912))

    def test_explicit_slot_count_takes_precedence(self):
        self.assertEqual(self._size(explicit_size=80), (80, 2848))

    def test_explicit_default_ratio_takes_precedence(self):
        legacy = self._size(opt_in=False, explicit_ratio=0.9)
        self.assertEqual(self._size(explicit_ratio=0.9), legacy)
        self.assertNotEqual(legacy, self._size())


if __name__ == "__main__":
    unittest.main()
