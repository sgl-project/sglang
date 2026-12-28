import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.environ import envs
from sglang.srt.mem_cache.allocation_sizing import (
    fit_mamba_requests,
    full_context_kv_tokens,
)
from sglang.srt.runtime_context import get_context, get_parallel, get_schedule
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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

    def test_kv_floor_covers_every_prompt_split(self):
        for page in (1, 4, 64):
            for headroom in (0.5, 1.0, 1.25):
                with self.subTest(page=page, headroom=headroom):
                    context = 127
                    floor = full_context_kv_tokens(context, page, 1, headroom)
                    peak = max(
                        (prompt + page - 1) // page * page
                        + page
                        + (context - prompt + 1) * max(headroom, 1.0)
                        for prompt in range(1, context)
                    )
                    self.assertGreater(floor, peak)
                    self.assertLessEqual(floor - 1, peak)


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
        context_len=59,  # 59 + two pages + one strict admission token = 68.
        page_size=4,
        budget_bytes=7648,
        speculative=True,
        explicit_size=None,
        explicit_ratio=None,
        decode_ahead=1,
        replay_row_bytes=0,
        extra_row_bytes=0,
        reserved_kv_bytes=32,
        int8_checkpoint=False,
        decode_replay=False,
        ple=False,
        npu=False,
        kda=False,
        dedup=False,
        runtime_ratio=None,
        draft_ring=False,
        lossless=False,
        allocate_ssm=True,
        headroom=1.0,
    ):
        from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import (
            config as sparse_config,
        )
        from sglang.srt.mem_cache.kv_cache_configurator import configurator as kcc
        from sglang.srt.mem_cache.kv_cache_configurator import pool_sizing as pc
        from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
            SpecAuxHiddenStateConfig,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        hybrid = SimpleNamespace(
            full_attention_layer_ids=[0],
            ple_layer_ids=[1] if ple else [],
            mamba2_cache_params=SimpleNamespace(
                layers=[1],
                mamba_cache_per_req=32,
                is_mamba2_ssd=False,
                is_kda=kda,
                shape=SimpleNamespace(
                    conv=[(3, 2) if kda else (2, 3)],
                    temporal=(1, 2, 5),
                    disable_conv_window_dedup=not dedup,
                ),
                dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.bfloat16),
                replayssm_ring_bytes_per_req=lambda *, record_len: replay_row_bytes,
            ),
        )
        draft = (
            SimpleNamespace(
                attention_arch=kcc.AttentionArch.MLA,
                hf_config={
                    "architectures": ["DFlashDraftModel"],
                    "num_hidden_layers": 1,
                    "dflash_config": {"attention_mode": "mla"},
                    "layer_types": ["sliding_attention"],
                    "sliding_window": 12,
                },
            )
            if draft_ring
            else None
        )
        # The override fixture declares fields before publication, like model
        # defaults. The topology fixture passes raw user arguments instead.
        publish = (
            get_context().override_server_args
            if model_ratio is not None
            else published_topology
        )
        with (
            publish(
                max_running_requests=requested,
                max_mamba_cache_size=explicit_size,
                mamba_full_memory_ratio=model_ratio
                if model_ratio is not None
                else explicit_ratio,
                _max_running_requests_explicitly_set=explicit_limit,
                max_total_tokens=max_total_tokens,
                page_size=page_size,
                speculative_num_draft_tokens=4 if speculative else None,
                speculative_eagle_topk=1,
                speculative_dflash_draft_kv_ring=draft_ring,
                disable_radix_cache=disable_radix,
                enable_unified_memory=False,
                disaggregation_mode=mode,
                enable_int8_mamba_checkpoint=int8_checkpoint,
                enable_linear_replayssm=decode_replay,
                enable_linear_replayssm_spec=bool(replay_row_bytes),
                linear_replayssm_cache_len=4,
            ) as server_args,
            get_parallel().override(attn_dcp_size=dcp_size),
            envs.SGLANG_DECODE_PROJECTION_HEADROOM.override(headroom),
            patch.object(kcc, "mambaish_config", return_value=hybrid),
            patch.object(
                kcc, "hybrid_gdn_config", return_value=None if kda else hybrid
            ),
            patch.object(
                kcc, "hybrid_kda_config", return_value=hybrid if kda else None
            ),
            patch.object(kcc, "make_page_shard_spec", return_value=None),
        ):
            configurator = kcc.KVCacheConfigurator(
                device="npu" if npu else "cpu",
                gpu_id=0,
                attn_dp_size=attn_dp_size,
                pp_size=1,
                pp_group=None,
                model=None,
                model_config=SimpleNamespace(context_len=context_len, hf_config={}),
                server_args=server_args,
                kv_cache_dtype=torch.bfloat16,
                model_dtype=torch.bfloat16,
                page_size=page_size,
                sliding_window_size=None,
                spec_algorithm=(
                    SpeculativeAlgorithm.EAGLE
                    if speculative
                    else SpeculativeAlgorithm.NONE
                ),
                is_draft_worker=False,
                post_capture_kv_active=post_capture,
                spec_aux_config=SpecAuxHiddenStateConfig(draft_model_config=draft),
                allocate_intermediate_ssm=allocate_ssm,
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

            if runtime_ratio is not None:
                get_context().override("runtime", mamba_full_memory_ratio=runtime_ratio)
            if draft_ring:
                configurator.dflash_draft_cell_size_per_token = 2
            with (
                patch("sglang.srt.mem_cache.memory_pool._is_cpu", not dedup),
                patch.object(kcc, "get_decode_ahead", return_value=decode_ahead),
                patch.object(kcc, "pp_spec_stable_rows_enabled", return_value=False),
                patch.object(
                    kcc, "_pd_prefill_skips_mamba_spec_state", return_value=False
                ),
                patch.multiple(
                    pc,
                    mambaish_config=lambda _: hybrid,
                ),
                patch.object(
                    pc.DefaultPoolConfigurator,
                    "_compute_cell_size",
                    return_value=cell_size,
                ),
                patch.object(
                    pc, "compute_page_shard_scratch_bytes", return_value=fixed_overhead
                ),
                patch.object(
                    sparse_config,
                    "is_fused_sparse_kv_offload_enabled",
                    return_value=sparse,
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
                    return_value=lossless,
                ),
            ):
                configurator.post_capture_mamba_active = (
                    configurator._mamba_sized_after_capture()
                )
                remaining_gib = configurator._handle_max_mamba_cache(
                    budget_bytes / (1 << 30),
                    draft_bytes_for_requests=(
                        configurator._draft_buffer_bytes
                        if draft_ring
                        else lambda _: reserved_kv_bytes
                    ),
                )
            remaining_bytes = int(remaining_gib * (1 << 30))
            return get_schedule().max_mamba_cache_size, remaining_bytes

    def test_deduplicated_snapshot_convolution(self):
        # D=4, width=3. Six shared columns instead of twelve save 24 bytes per row.
        self.assertEqual(self._size(dedup=True, budget_bytes=7048), (120, 544))

    def test_runtime_ratio_takes_precedence(self):
        self.assertEqual(self._size(runtime_ratio=0.9), (60, 4000))
        self.assertEqual(self._size(runtime_ratio=0.25), (23, 6208))

    def test_draft_ring_scales_with_fitted_requests(self):
        # 25 rows of 17 tokens, a sink token, page rounding, and a padding
        # page consume 432 tokens at two bytes each. A 49-row charge fits only 21.
        self.assertEqual(
            self._size(requested=48, draft_ring=True, budget_bytes=8480), (120, 544)
        )

    def test_projection_headroom(self):
        self.assertEqual(self._size(headroom=1.25), (115, 832))

    def test_lossless_or_external_ssm_scratch(self):
        # Per row, four dense windows cost 48 bytes, plus 128 bytes for fp32 tuples.
        self.assertEqual(self._size(lossless=True, budget_bytes=8848), (120, 544))
        self.assertEqual(self._size(allocate_ssm=False, budget_bytes=5648), (120, 544))

    def test_concurrency_allocates_slots_and_preserves_kv(self):
        # 120 + 1 state slots, 24 + 1 verify rows of four snapshots, and
        # a draft ring leave 68 KV tokens, including admission headroom.
        self.assertEqual(self._size(), (120, 544))

    def test_extra_kv_reservation_reduces_fitted_requests(self):
        # One byte more than the exact fit must leave room for the KV context.
        self.assertEqual(self._size(reserved_kv_bytes=33), (115, 831))

    def test_large_decode_lookahead_reserves_more_than_one_prefill_page(self):
        self.assertEqual(self._size(decode_ahead=12), (115, 832))

    def test_request_scoped_replay_ring_scales_with_fitted_requests(self):
        # Each row also keeps 4 draft windows of 2 * 3 BF16 values.
        self.assertEqual(self._size(replay_row_bytes=400), (50, 1056))

    def test_npu_widens_persistent_conv_slots_only(self):
        # Three extra columns of two BF16 channels cost 12 bytes per slot.
        # Verify rows still cost 4 * 32 bytes, without the widening.
        for kda in (False, True):
            with self.subTest(kda=kda):
                self.assertEqual(self._size(npu=True, kda=kda), (95, 832))
        self.assertEqual(self._size(npu=True, speculative=False), (120, 3744))

    def test_side_pools_keep_ratio_sizing(self):
        self.assertEqual(self._size(int8_checkpoint=True), (60, 4000))
        self.assertEqual(self._size(ple=True), (60, 4000))
        self.assertEqual(self._size(decode_replay=True, speculative=False), (112, 4000))

    def test_full_context_ignore_eos_prefill_fits_an_idle_pool(self):
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.scheduler_components.prefill_admission import (
            PrefillAdder,
        )
        from sglang.srt.mem_cache.allocator.paged import PagedTokenToKVPoolAllocator
        from sglang.srt.mem_cache.radix_cache import RadixCache
        from sglang.srt.sampling.sampling_params import SamplingParams

        # Two requests would leave 4160 KV tokens. The allocator clips the
        # aligned prompt's decode to 63 and admission rejects the exact tie.
        slots, remaining = self._size(
            requested=2,
            context_len=4096,
            page_size=64,
            cell_size=1,
            budget_bytes=4160 + 11 * 32 + 32,
            speculative=False,
        )
        for prompt in (4032, 4033):
            with self.subTest(prompt=prompt), published_topology():
                allocator = PagedTokenToKVPoolAllocator(
                    remaining, 64, torch.bfloat16, "cpu", None, False
                )
                cache = RadixCache.create_simulated(
                    mock_allocator=allocator, page_size=64
                )
                output = allocator.max_new_tokens_for_memory(
                    prompt,
                    4096 - prompt,
                    token_capacity=allocator.available_size(),
                    sliding_window_size=None,
                    chunk_size=None,
                    prefill_retire_lag=0,
                    eviction_interval=1,
                )
                req = Req(
                    "full",
                    None,
                    array("q", [1] * prompt),
                    SamplingParams(max_new_tokens=output, ignore_eos=True),
                )
                req.init_next_round_input(cache)
                adder = PrefillAdder(
                    page_size=64,
                    tree_cache=cache,
                    token_to_kv_pool_allocator=allocator,
                    running_batch=None,
                    new_token_ratio=1.0,
                    rem_input_tokens=8192,
                    rem_chunk_tokens=8192,
                )
                adder.add_one_req(
                    req, has_chunked_req=False, truncation_align_size=None
                )
                self.assertEqual(len(adder.can_run_list), 1)
                self.assertIs(adder.can_run_list[0], req)
                self.assertEqual(output, 4096 - prompt)
        self.assertEqual(slots, 5)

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
