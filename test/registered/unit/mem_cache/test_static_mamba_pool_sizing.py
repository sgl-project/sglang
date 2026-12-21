import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch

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
        explicit_limit=True,
        model_ratio=None,
        attn_dp_size=1,
        dcp_size=1,
        mode="null",
        post_capture=False,
        disable_radix=False,
        fixed_overhead=0,
        cell_size=8,
        sparse=False,
        max_total_tokens=None,
        context_len=64,
        speculative=True,
        explicit_size=None,
        explicit_ratio=None,
        decode_ahead=1,
        replay_row_bytes=0,
        extra_row_bytes=0,
        reserved_kv_bytes=32,
    ):
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (
            config as sparse_config,
        )
        from sglang.srt.mem_cache import kv_cache_configurator as kcc
        from sglang.srt.model_executor import pool_configurator as pc
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        schedule = SimpleNamespace(
            max_running_requests=requested,
            max_mamba_cache_size=explicit_size,
            mamba_full_memory_ratio=explicit_ratio or model_ratio or 0.9,
            _max_running_requests_explicitly_set=explicit_limit,
            max_total_tokens=max_total_tokens,
        )

        def override(_source, **updates):
            vars(schedule).update(updates)

        hybrid = SimpleNamespace(
            full_attention_layer_ids=[0],
            mamba2_cache_params=SimpleNamespace(
                layers=[1],
                mamba_cache_per_req=32,
                is_mamba2_ssd=False,
                replayssm_ring_bytes_per_req=lambda *, record_len: replay_row_bytes,
            ),
        )
        server_args = SimpleNamespace(
            mamba_full_memory_ratio=explicit_ratio,
            _resolved_overrides=(
                [("model", {"mamba_full_memory_ratio": model_ratio})]
                if model_ratio is not None
                else []
            ),
        )
        with (
            patch.object(kcc, "mambaish_config", return_value=hybrid),
            patch.object(kcc, "hybrid_gdn_config", return_value=hybrid),
            patch.object(kcc, "hybrid_kda_config", return_value=None),
            patch.object(kcc, "make_page_shard_spec", return_value=None),
        ):
            configurator = kcc.KVCacheConfigurator(
                device="cpu",
                gpu_id=0,
                attn_dp_size=attn_dp_size,
                pp_size=1,
                pp_group=None,
                model=None,
                model_config=SimpleNamespace(context_len=context_len, hf_config={}),
                server_args=server_args,
                kv_cache_dtype=torch.bfloat16,
                model_dtype=torch.bfloat16,
                page_size=4,
                sliding_window_size=None,
                spec_algorithm=(
                    SpeculativeAlgorithm.EAGLE
                    if speculative
                    else SpeculativeAlgorithm.NONE
                ),
                is_draft_worker=False,
                post_capture_kv_active=post_capture,
                spec_aux_config=SpecAuxHiddenStateConfig(),
                is_hybrid_swa=False,
                is_hybrid_swa_compress=False,
                use_mla_backend=False,
                layer_info=SimpleNamespace(
                    start_layer=0, end_layer=2, draft_owns_its_depth=False
                ),
                forward_stream=None,
                req_to_token_pool=None,
                sampling_params_pool=None,
                token_to_kv_pool_allocator=None,
                memory_pool_config=None,
                extra_mamba_cache_bytes_per_request_row=extra_row_bytes,
            )

        parallel = SimpleNamespace(attn_dcp_size=dcp_size)
        disagg = SimpleNamespace(disaggregation_mode=mode, enable_pd_role_switch=False)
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
            patch.object(kcc, "get_parallel", return_value=parallel),
            patch.object(kcc, "get_disagg", return_value=disagg),
            patch.object(kcc, "get_exec", return_value=toggles),
            patch.object(
                kcc,
                "get_memory",
                return_value=SimpleNamespace(
                    disable_radix_cache=disable_radix, enable_unified_memory=False
                ),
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
            patch.multiple(
                pc,
                get_parallel=lambda: parallel,
                get_schedule=lambda: schedule,
                mambaish_config=lambda _: hybrid,
            ),
            patch.object(
                pc.DefaultPoolConfigurator, "_compute_cell_size", return_value=cell_size
            ),
            patch.object(
                pc, "compute_page_shard_scratch_bytes", return_value=fixed_overhead
            ),
            patch.object(
                sparse_config, "is_fused_sparse_kv_offload_enabled", return_value=sparse
            ),
            patch.object(
                kcc.KVCacheConfigurator, "fused_entry_bytes", return_value=None
            ),
            patch.object(
                kcc.KVCacheConfigurator, "_calculate_mamba_ratio", return_value=5
            ),
            patch.object(
                kcc.KVCacheConfigurator,
                "_linear_lossless_verify_enabled",
                return_value=False,
            ),
        ):
            configurator.post_capture_mamba_active = (
                configurator._mamba_sized_after_capture()
            )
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
        # A manually supplied 0.9 must keep ratio sizing even though it
        # equals the generic fallback. The ratio budget fits 60 slots.
        self.assertEqual(self._size(explicit_ratio=0.9), (60, 4000))

    def test_model_ratio_takes_precedence(self):
        self.assertEqual(self._size(model_ratio=0.25), (23, 6208))

    def test_resolved_concurrency_keeps_ratio_sizing(self):
        self.assertEqual(self._size(explicit_limit=False), (60, 4000))
        self.assertEqual(
            self._size(requested=None, explicit_limit=False, speculative=False),
            (112, 4000),
        )

    def test_non_speculative_request_limit(self):
        self.assertEqual(self._size(speculative=False), (120, 3744))

    def test_global_limit_is_split_across_attention_dp(self):
        self.assertEqual(self._size(requested=40, attn_dp_size=2), (100, 1696))

    def test_token_cap_limits_concurrency(self):
        self.assertEqual(self._size(max_total_tokens=35), (80, 2848))

    def test_fixed_kv_overhead_reduces_the_fit(self):
        self.assertEqual(self._size(fixed_overhead=1), (115, 832))

    def test_ineligible_pools_keep_ratio_sizing(self):
        for options in (
            {"mode": "prefill"},
            {"dcp_size": 2},
            {"sparse": True},
            {"cell_size": 0},
        ):
            with self.subTest(options=options):
                self.assertEqual(self._size(**options), (60, 4000))

    def test_no_full_context_fit_keeps_ratio_sizing(self):
        self.assertEqual(self._size(context_len=2048), (60, 4000))

    def test_existing_pool_policies_take_precedence(self):
        self.assertEqual(self._size(post_capture=True), (238, 4416))
        self.assertEqual(self._size(disable_radix=True), (24, 3616))


if __name__ == "__main__":
    unittest.main()
