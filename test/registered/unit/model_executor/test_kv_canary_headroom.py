import dataclasses
import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch
from transformers import PretrainedConfig

from sglang.kernels.ops.kv_canary.verify import CANARY_SLOT_BYTES
from sglang.srt.arg_groups.auto_kv_sizing import (
    decide_auto_kv_sizing,
    recorded_auto_kv_sizing,
)
from sglang.srt.arg_groups.memory_hook import handle_mem_fraction_static
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.kv_canary.capacities import (
    fixed_canary_bytes,
    pool_proportional_bytes,
    size_pool_beside_canary,
)
from sglang.srt.kv_canary.config import CanaryConfig
from sglang.srt.mem_cache import post_capture_kv_resize
from sglang.srt.mem_cache.kv_cache_configurator import (
    KVCacheConfigurator,
    MemoryPoolConfig,
    configurator,
)
from sglang.srt.model_executor.cuda_graph_config import (
    Backend,
    CudaGraphConfig,
    PhaseConfig,
)
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.pool_configurator_fixtures import make_sizing_configurator
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=4, stage="base-a", runner_config="cpu")
register_cpu_ci(est_time=9, stage="nightly", runner_config="cpu-intel-ut")

_GIB = 1 << 30


class TestCanaryHeadroom(CustomTestCase):
    def _resize(
        self,
        *,
        graph_borrow=False,
        eager_gap=False,
        pool=None,
        draft_pools=(),
    ):
        config = MemoryPoolConfig(max_total_num_tokens=1024)
        if pool is None:
            pool = Mock(post_capture_backed_bytes=2 * _GIB, dtype="bfloat16")
        configurator = Mock()
        configurator.config_from_budget.return_value = config
        configurator.resolve_max_num_reqs.return_value = 16
        runner = SimpleNamespace(
            token_to_kv_pool=pool,
            device="cuda",
            gpu_id=0,
            pre_model_load_memory=32,
            mem_fraction_static=0.875,
            # 2 GiB measured plus the 2 GiB fixed margin: the 4 GiB these tests assume.
            post_capture_transient_bytes=2 * _GIB,
            post_capture_unreplayable_shapes=[],
            post_capture_decode_max_bs=None,
            model=SimpleNamespace(modules=lambda: ()),
            max_running_requests=16 if eager_gap else None,
            model_config=SimpleNamespace(is_multimodal=False),
            sampling_prewarm_result=SimpleNamespace(sampling_headroom_bytes=6 * _GIB),
            max_total_num_tokens=1_000_000,
            token_to_kv_pool_allocator=Mock(),
            req_to_token_pool=Mock(),
        )
        with (
            get_context().override_server_args(
                disaggregation_mode="null",
                cuda_graph_config=CudaGraphConfig(
                    decode=PhaseConfig(backend=Backend.FULL, max_bs=8)
                ),
            ),
            patch.object(post_capture_kv_resize.torch.cuda, "synchronize"),
            get_parallel().override(
                world_group=SimpleNamespace(world_size=1, cpu_group=None)
            ),
            patch.object(
                post_capture_kv_resize, "get_available_gpu_memory", return_value=20
            ),
            patch.object(post_capture_kv_resize, "mambaish_config", return_value=None),
            patch.object(
                post_capture_kv_resize, "get_device_memory_capacity", return_value=32
            ),
            patch.object(
                post_capture_kv_resize,
                "pre_capture_activation_reserve_mb",
                return_value=8 * 1024,
            ),
            patch.object(
                post_capture_kv_resize,
                "graph_pool_borrow_enabled",
                return_value=graph_borrow,
            ),
            patch.object(
                post_capture_kv_resize, "mm_runtime_reservation_gb", return_value=1
            ),
        ):
            resize = post_capture_kv_resize.compute_post_capture_kv_resize(
                runner,
                kv_cache_configurator=configurator,
                draft_runners=tuple(
                    SimpleNamespace(
                        model=None,
                        token_to_kv_pool=p,
                        kv_loc_space_scale=1,
                        req_to_token_pool=SimpleNamespace(),
                    )
                    for p in draft_pools
                ),
            )
        pool.finalize_backing.assert_called_once_with(config)
        runner.token_to_kv_pool_allocator.resize.assert_called_once_with(config)
        runner.req_to_token_pool.reset_aux_cache_allocator.assert_called_once_with()
        self.assertEqual(resize.max_total_num_tokens, config.max_total_num_tokens)
        args, kwargs = configurator.config_from_budget.call_args
        self.assertEqual(kwargs, {"cap_tokens": 1_000_000})
        return args[0]

    def test_distinct_routed_drafts_share_one_backing_charge(self):
        from sglang.srt.mem_cache.kv.routed_cache import RoutedKVCache

        arena = SimpleNamespace(backed_after_capture=True, backed_bytes=2 * _GIB)
        pools = []
        for _ in range(3):
            pool = RoutedKVCache.__new__(RoutedKVCache)
            pool._arena = arena
            pool.dtype = "bfloat16"
            pool.size = 1024
            pool.finalize_backing = Mock()
            pools.append(pool)
        budget = self._resize(pool=pools[0], draft_pools=pools[1:])
        self.assertEqual(budget, 15 * _GIB)
        for draft in pools[1:]:
            draft.finalize_backing.assert_not_called()

    def test_canary_off_preserves_every_budget_byte(self):
        for graph_borrow, eager_gap, headroom in (
            (False, False, 6),
            (True, False, 4),
            (True, True, 8),
        ):
            with self.subTest(graph_borrow=graph_borrow, eager_gap=eager_gap):
                self.assertEqual(
                    self._resize(
                        graph_borrow=graph_borrow,
                        eager_gap=eager_gap,
                        draft_pools=(SimpleNamespace(post_capture_active=False),),
                    ),
                    (20 - headroom - 1 + 2) * _GIB,
                )

    def test_reserved_draft_pools_are_backed_to_the_target_config(self):
        """A draft pool that reserved post-capture backing is finalized to the
        target's config and its backed bytes rejoin the budget; an eagerly
        allocated draft pool and a draft aliasing the target pool are left alone."""
        pool = Mock(post_capture_backed_bytes=2 * _GIB, dtype="bfloat16")
        reserved = Mock(
            post_capture_active=True,
            post_capture_backed_bytes=_GIB,
            dtype="bfloat16",
            size=1024,
        )
        eager = Mock(post_capture_active=False)
        budget = self._resize(pool=pool, draft_pools=(reserved, eager, pool))
        self.assertEqual(budget, self._resize() + _GIB)
        reserved.finalize_backing.assert_called_once_with(
            pool.finalize_backing.call_args.args[0]
        )
        eager.finalize_backing.assert_not_called()


class TestCanaryBesideAPrecapturePool(CustomTestCase):
    def test_pool_and_canary_fill_the_budget_without_exceeding_it(self):
        """Leave room for each pool's labels even when KV slots are small.
        Verification borrows attention's IDs and needs no per-slot ID storage."""
        available = 64 * _GIB
        # Bytes per slot of a two-layer MLA mock, a hybrid's one MHA layer, a
        # window model; with no draft pool, one, or one per step of a
        # three-step multi-layer EAGLE.
        for slot_bytes, window_ratio, num_draft_pools in (
            (2304, None, 0),
            (512, None, 1),
            (512, None, 3),
            (4096, 0.5, 0),
        ):
            with self.subTest(
                slot_bytes=slot_bytes,
                window_ratio=window_ratio,
                num_draft_pools=num_draft_pools,
            ):

                def config_from_budget(budget: int) -> MemoryPoolConfig:
                    tokens = budget // slot_bytes
                    return MemoryPoolConfig(
                        max_total_num_tokens=tokens,
                        swa_max_total_num_tokens=(
                            int(tokens * window_ratio) if window_ratio else None
                        ),
                    )

                config = size_pool_beside_canary(
                    config_from_budget,
                    available_bytes=available,
                    num_draft_pools=num_draft_pools,
                    page_size=1,
                    fixed_bytes=lambda config: 0,
                )
                tokens = config.max_total_num_tokens
                used = tokens * slot_bytes + pool_proportional_bytes(
                    full_slots=tokens,
                    window_slots=config.swa_max_total_num_tokens or 0,
                    num_draft_pools=num_draft_pools,
                    page_size=1,
                )
                self.assertLessEqual(used, available)
                # Not a reservation at the unshrunk pool's size: on 512-byte
                # slots that would leave a tenth of the budget idle.
                self.assertGreater(used, 0.999 * available)

    def test_window_only_target_preserves_draft_capacity(self):
        """A window-only target needs one label band. A draft can still need both."""
        cap, slot_bytes = 1024, 512

        def window_only(budget):
            slots = min(cap, budget // slot_bytes)
            return MemoryPoolConfig(
                max_total_num_tokens=slots,
                full_max_total_num_tokens=0,
                swa_max_total_num_tokens=slots,
            )

        for drafts, draft_window, bands in (
            (0, None, 1),
            (1, False, 2),
            (1, True, 3),
            (1, None, 3),
        ):
            # One padding row per live band, including the draft's full band.
            exact = cap * slot_bytes + bands * (cap + 1) * CANARY_SLOT_BYTES
            for budget, expected_slots in ((exact, cap), (exact - 1, cap - 1)):
                with self.subTest(drafts=drafts, window=draft_window, budget=budget):
                    pool = size_pool_beside_canary(
                        window_only,
                        available_bytes=budget,
                        num_draft_pools=drafts,
                        draft_has_window=draft_window,
                        page_size=1,
                        fixed_bytes=lambda _: 0,
                    )
                    self.assertEqual(pool.max_total_num_tokens, expected_slots)

    def _fit(self, config_from_budget, *, available, slot_bytes, fixed=0):
        """The pool and canary bytes of the sized pool, and the sized pool."""
        config = size_pool_beside_canary(
            config_from_budget,
            available_bytes=available,
            num_draft_pools=0,
            page_size=16,
            fixed_bytes=lambda config: fixed,
        )
        tokens = config.max_total_num_tokens
        reserved = pool_proportional_bytes(
            full_slots=tokens, window_slots=0, num_draft_pools=0, page_size=16
        )
        return tokens * slot_bytes + reserved + fixed, tokens

    def test_a_capped_pool_fits_beside_the_canary(self):
        """--max-total-tokens caps the pool whatever its budget, so a smaller
        budget need not give a smaller pool: the second size must still leave
        room for the canary's bytes at the pool it returns."""
        available, slot_bytes, cap = 1_170_000, 1024, 1024

        def capped(budget: int) -> MemoryPoolConfig:
            return MemoryPoolConfig(max_total_num_tokens=min(budget // slot_bytes, cap))

        used, tokens = self._fit(capped, available=available, slot_bytes=slot_bytes)
        self.assertLessEqual(used, available)
        self.assertGreater(tokens, 0)

    def test_a_configurator_with_its_own_fixed_cost_fits(self):
        """A configurator that spends part of every budget on something else
        sizes fewer slots than the budget's share; the canary still fits."""
        available, slot_bytes, own = 64 * _GIB, 512, 3 * _GIB

        def with_fixed_cost(budget: int) -> MemoryPoolConfig:
            return MemoryPoolConfig(
                max_total_num_tokens=max(budget - own, 0) // slot_bytes
            )

        used, _ = self._fit(with_fixed_cost, available=available, slot_bytes=slot_bytes)
        self.assertLessEqual(used + own, available)

    def test_fixed_canary_bytes_are_reserved_at_the_largest_pool(self):
        """The largest pool bounds the request count for workspaces and
        optional exact-token history. Reserve those costs before pricing labels."""
        available, slot_bytes, fixed = 64 * _GIB, 512, 5 * _GIB
        asked = []

        def config_from_budget(budget: int) -> MemoryPoolConfig:
            return MemoryPoolConfig(max_total_num_tokens=budget // slot_bytes)

        config = size_pool_beside_canary(
            config_from_budget,
            available_bytes=available,
            num_draft_pools=0,
            page_size=16,
            fixed_bytes=lambda config: (
                asked.append(config.max_total_num_tokens) or fixed
            ),
        )
        self.assertEqual(asked, [available // slot_bytes])
        tokens = config.max_total_num_tokens
        used = (
            tokens * slot_bytes
            + fixed
            + pool_proportional_bytes(
                full_slots=tokens, window_slots=0, num_draft_pools=0, page_size=16
            )
        )
        self.assertLessEqual(used, available)
        self.assertGreater(used, 0.999 * available)

    def test_each_draft_pool_is_reserved(self):
        """At the exact budget for all label bands, one byte less costs a slot."""
        cap, slot_bytes = 1024, 512
        pool = SimpleNamespace(
            calculate_pool_sizes=lambda budget, _: MemoryPoolConfig(
                max_total_num_tokens=min(cap, budget // slot_bytes)
            ),
            finalize_with_max_running_requests=lambda cfg: cfg,
        )
        with (
            get_context().override_server_args(
                kv_canary="log",
                page_size=1,
                speculative_num_steps=3,
                max_running_requests=16,
                enable_unified_memory=False,
            ),
            patch.object(
                configurator, "create_memory_pool_configurator", return_value=pool
            ),
        ):
            for count, window, bands in ((1, False, 2), (1, True, 3), (3, False, 4)):
                kvc = make_sizing_configurator(
                    KVCacheConfigurator, context_len=4096, num_draft_pools=count
                )
                if window:
                    kvc.draft_runners[0].model_config = SimpleNamespace(
                        is_hybrid_swa=True,
                        is_compressed_kv_arch=False,
                        swa_attention_layer_ids=[0],
                    )
                fixed = kvc._canary_fixed_bytes(
                    MemoryPoolConfig(max_total_num_tokens=cap),
                    num_draft_pools=count,
                    draft_has_window=window,
                )
                exact = fixed + cap * slot_bytes + bands * (cap + 1) * CANARY_SLOT_BYTES
                for budget, expected in ((exact, cap), (exact - 1, cap - 1)):
                    with (
                        self.subTest(count=count, window=window, budget=budget),
                        patch.object(
                            KVCacheConfigurator,
                            "_profile_available_bytes",
                            return_value=budget,
                        ),
                    ):
                        cfg, _ = kvc._resolve_memory_pool_config(
                            pre_model_load_memory=0
                        )
                        self.assertEqual(cfg.max_total_num_tokens, expected)


class TestCanaryFixedCostsNearTheCap(CustomTestCase):
    """The canary's fixed allocations, priced by fixed_canary_bytes itself, come
    off a budget a capped pool nearly fills, with the sweep off: no sweep
    workspace's overestimate is there to hide a missing count."""

    def setUp(self):
        override = get_context().override_server_args(
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(backend=Backend.FULL, max_bs=8)
            ),
            speculative_num_draft_tokens=0,
            chunked_prefill_size=None,
            max_prefill_tokens=4096,
        )
        override.install()
        self.addCleanup(override.restore)

    @staticmethod
    def _fixed(config) -> int:
        return fixed_canary_bytes(
            config=dataclasses.replace(
                CanaryConfig.from_env(), enable_verify_token_assert=True
            ),
            num_target_bands=1,
            num_draft_pools=0,
            req_pool_size=64,
            req_to_token_rows=66,
            req_to_token_row_width=4096,
            forward_managers_per_runner=2,
            swa_divergence_report=True,
        )

    def test_a_near_cap_budget_fits_the_fixed_costs(self):
        slot_bytes, cap = 1024, 4096
        fixed = self._fixed(None)
        available = (
            cap * slot_bytes
            + fixed
            + pool_proportional_bytes(
                full_slots=cap, window_slots=0, num_draft_pools=0, page_size=16
            )
            - 1
        )

        def capped(budget: int) -> MemoryPoolConfig:
            return MemoryPoolConfig(max_total_num_tokens=min(budget // slot_bytes, cap))

        config = size_pool_beside_canary(
            capped,
            available_bytes=available,
            num_draft_pools=0,
            page_size=16,
            fixed_bytes=self._fixed,
        )
        tokens = config.max_total_num_tokens
        used = (
            tokens * slot_bytes
            + fixed
            + pool_proportional_bytes(
                full_slots=tokens, window_slots=0, num_draft_pools=0, page_size=16
            )
        )
        self.assertLessEqual(used, available)
        self.assertGreater(tokens, 0)

    def test_fixed_costs_that_exhaust_the_budget_are_refused(self):
        def config_from_budget(budget: int) -> MemoryPoolConfig:
            return MemoryPoolConfig(max_total_num_tokens=max(budget, 0) // 1024)

        with self.assertRaisesRegex(ValueError, "fixed allocations .* leave nothing"):
            size_pool_beside_canary(
                config_from_budget,
                available_bytes=self._fixed(None),
                num_draft_pools=0,
                page_size=16,
                fixed_bytes=self._fixed,
            )

    def test_a_remainder_that_funds_no_pool_is_refused(self):
        """One byte cannot fund a KV slot and its labels. Reject the pool
        without handing the configurator a negative budget."""
        for slots in (0, 1):
            with self.subTest(slots=slots):
                budgets = []

                def spy(budget: int, slots=slots) -> SimpleNamespace:
                    self.assertGreaterEqual(budget, 0)
                    budgets.append(budget)
                    # A configurator that sizes no pool, or the smallest one.
                    return SimpleNamespace(
                        max_total_num_tokens=slots,
                        full_max_total_num_tokens=None,
                        swa_max_total_num_tokens=None,
                    )

                with self.assertRaisesRegex(
                    ValueError, "fixed allocations .* leave nothing"
                ):
                    size_pool_beside_canary(
                        spy,
                        available_bytes=self._fixed(None) + 1,
                        num_draft_pools=0,
                        page_size=16,
                        fixed_bytes=self._fixed,
                    )
                self.assertTrue(budgets)


_GPU_MIB = 80 * 1024


class TestCanaryKeepsPreCaptureSizing(CustomTestCase):
    """With the canary on, the shared decision behind both the memory fraction
    and the runtime pool keeps pre-capture sizing: the post-capture probe runs
    real forwards through an initialized canary, and the canary's own tensors
    are sized beside a pool sized before capture."""

    def _args(self, *, kv_canary="none", **overrides):
        """A configuration that qualifies for post-capture sizing with the
        canary off: CUDA, no PD, captured decode and prefill graphs that cover
        the prefill buffer, a plain MHA model."""
        prefill = PhaseConfig(backend=Backend.BREAKABLE, max_bs=4096, bs=[4096])
        decode = PhaseConfig(backend=Backend.FULL, max_bs=8, bs=[1, 2, 4, 8])
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            kv_canary=kv_canary,
            chunked_prefill_size=4096,
            cuda_graph_config=CudaGraphConfig(decode=decode, prefill=prefill),
            **overrides,
        )
        args._raw_input = {"mem_fraction_static": None}
        args._model_config = SimpleNamespace(
            hf_config=PretrainedConfig(
                architectures=["LlamaForCausalLM"],
                hidden_size=4096,
                intermediate_size=14336,
            ),
            dtype=torch.bfloat16,
            attention_arch=AttentionArch.MHA,
            is_multimodal=False,
            context_len=8192,
        )
        return args

    def _decide(self, args, *, flag=True):
        """The post-capture plan and the memory fraction derived from it, as
        server-argument resolution decides them on an 80 GiB CUDA device."""
        with (
            patch(
                "sglang.srt.arg_groups.auto_kv_sizing.use_mla_backend",
                return_value=False,
            ),
            patch(
                "sglang.srt.arg_groups.auto_kv_sizing.max_prefill_buffer_tokens",
                return_value=4096,
            ),
            patch(
                "sglang.srt.arg_groups.memory_hook.get_device_memory_capacity",
                return_value=_GPU_MIB,
            ),
            patch.object(envs.SGLANG_CUSTOM_MEM_POOL, "get", return_value=None),
            patch(
                "sglang.srt.arg_groups.auto_kv_sizing.get_platform",
                return_value=SimpleNamespace(is_cuda=True, is_sm100=True),
            ),
            envs.SGLANG_ENABLE_POST_CAPTURE_KV_SIZING.override(flag),
        ):
            planned = decide_auto_kv_sizing(args).active
            handle_mem_fraction_static(args)
            recorded = recorded_auto_kv_sizing(args).active
            with patch.object(
                configurator.current_platform, "is_cuda", return_value=True
            ):
                active = configurator.is_post_capture_kv_active(
                    server_args=args,
                    is_draft_worker=False,
                    spec_algorithm=SpeculativeAlgorithm.NONE,
                    token_to_kv_pool_allocator=None,
                )
        return planned, recorded, active, resolution_result(args, "mem_fraction_static")

    def test_both_canary_modes_keep_pre_capture_sizing(self):
        """`log` and `raise` take pre-capture sizing: the plan, the fraction
        and the runtime pool all say so, and the fraction is the one the
        flag-off path derives, with its graph and activation reserve."""
        _, _, _, pre_capture = self._decide(self._args(), flag=False)
        for mode in ("log", "raise"):
            with self.subTest(kv_canary=mode):
                planned, recorded, active, fraction = self._decide(
                    self._args(kv_canary=mode)
                )
                self.assertEqual((planned, recorded, active), (False, False, False))
                self.assertEqual(fraction, pre_capture)

    def test_the_canary_off_control_keeps_post_capture_sizing(self):
        """The same configuration with the canary off still qualifies: the
        fraction keeps only the floor and the parallel slack."""
        planned, recorded, active, fraction = self._decide(self._args())
        self.assertEqual((planned, recorded, active), (True, True, True))
        self.assertEqual(fraction, round((_GPU_MIB - (1536 + 1024 / 8)) / _GPU_MIB, 3))
        _, _, _, pre_capture = self._decide(self._args(), flag=False)
        self.assertGreater(fraction, pre_capture)

    def test_a_configuration_already_pre_capture_is_unaffected(self):
        """With the flag on but sizing already inactive for another reason,
        the canary changes neither the plan nor the fraction."""
        for reason, overrides in (
            ("memory saver", dict(enable_memory_saver=True)),
            ("logical-page sharding", dict(enable_kv_cache_sharding=True)),
        ):
            for mode in ("none", "log", "raise"):
                with self.subTest(reason=reason, kv_canary=mode):
                    decision = self._decide(self._args(kv_canary=mode, **overrides))
                    self.assertEqual(decision[:3], (False, False, False))
                    self.assertEqual(
                        decision,
                        self._decide(self._args(**overrides)),
                    )


class TestCanaryPPSizingCollectiveOrder(CustomTestCase):
    """Under PP, every rank sizes beside canary locally and shares common MIN
    barriers for the token cap and post-cap agreement — even when one rank
    exhausts on probe 1, fixed costs, or applying the shared cap."""

    def _run_two_ranks(
        self,
        *,
        budgets: tuple[int, int],
        slot_bytes: int = 1024,
        page_size: int = 16,
        fixed_bytes_pair: tuple[int, int] = (0, 0),
        user_cap: int | None = None,
        swa_ratio: float | None = None,
        swa_ratios: tuple[float | None, float | None] | None = None,
        min_swa_tokens: tuple[int, int] = (0, 0),
        num_draft_pools: int = 0,
    ):
        import threading

        ratios = swa_ratios if swa_ratios is not None else (swa_ratio, swa_ratio)
        barrier = threading.Barrier(2, timeout=2.0)
        shared_vals = [0, 0]
        collective_counts = [0, 0]
        outcomes: list[object] = [None, None]
        local_rank = threading.local()

        class _PoolConfigurator:
            def _make(self, tokens, ps):
                r = local_rank.rank
                ratio = ratios[r]
                swa = (int(tokens * ratio) // ps) * ps if ratio else None
                if swa is not None and swa <= min_swa_tokens[r]:
                    raise ValueError(
                        f"rank {r} SWA pool {swa} <= minimum {min_swa_tokens[r]}"
                    )
                return MemoryPoolConfig(
                    max_total_num_tokens=tokens, swa_max_total_num_tokens=swa
                )

            def calculate_pool_sizes(self, budget_bytes, ps):
                tokens = (budget_bytes // slot_bytes // ps) * ps
                return self._make(tokens, ps)

            def calculate_pool_sizes_from_max_tokens(self, max_tokens, ps):
                tokens = (max_tokens // ps) * ps
                return self._make(tokens, ps)

            def finalize_with_max_running_requests(self, cfg):
                return cfg

        def fake_all_reduce(tensor, op=None, group=None):
            r = local_rank.rank
            collective_counts[r] += 1
            shared_vals[r] = int(tensor.item())
            barrier.wait()
            tensor.fill_(min(shared_vals))
            barrier.wait()

        class _RankConfigurator(KVCacheConfigurator):
            def _profile_available_bytes(self, _pre):
                return budgets[local_rank.rank]

            def _canary_fixed_bytes(self, cfg, **kw):
                return fixed_bytes_pair[local_rank.rank]

            def resolve_max_num_reqs(self, tokens):
                return max(1, min(16, tokens // 2))

        def run_rank(rank: int):
            local_rank.rank = rank
            kvc = make_sizing_configurator(
                _RankConfigurator, context_len=4096, num_draft_pools=num_draft_pools
            )
            try:
                cfg, _ = kvc._resolve_memory_pool_config(pre_model_load_memory=0)
                outcomes[rank] = cfg
            except Exception as exc:
                outcomes[rank] = exc

        with (
            get_context().override_server_args(
                kv_canary="raise",
                page_size=page_size,
                max_total_tokens=user_cap,
                speculative_num_steps=max(1, num_draft_pools),
                enable_unified_memory=False,
            ),
            get_parallel().override(
                pp_size=2,
                pp_rank=0,
                world_group=SimpleNamespace(world_size=2, cpu_group="cpu"),
            ),
            patch.object(torch.distributed, "all_reduce", side_effect=fake_all_reduce),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.configurator.create_memory_pool_configurator",
                return_value=_PoolConfigurator(),
            ),
            patch(
                "sglang.srt.mem_cache.kv_cache_configurator.configurator.get_foundry_adapter",
                return_value=SimpleNamespace(
                    replay_saved_memory_pool_config=lambda: None,
                    record_memory_pool_config=lambda cfg: None,
                ),
            ),
        ):
            threads = [
                threading.Thread(target=run_rank, args=(r,), daemon=True)
                for r in (0, 1)
            ]
            for t in threads:
                t.start()
            for t in threads:
                t.join(timeout=3.0)
                self.assertFalse(t.is_alive(), "PP sizing deadlocked")
        return outcomes, collective_counts

    def test_pp_first_probe_exhaustion_on_one_rank_does_not_deadlock(self):
        outcomes, counts = self._run_two_ranks(budgets=(0, 8 * 1024 * 1024))
        self.assertEqual(counts, [1, 1])
        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertIsInstance(outcomes[1], RuntimeError)

    def test_pp_fixed_cost_exhaustion_on_one_rank_does_not_deadlock(self):
        outcomes, counts = self._run_two_ranks(
            budgets=(4 * 1024 * 1024, 8 * 1024 * 1024),
            fixed_bytes_pair=(4 * 1024 * 1024, 1024),
        )
        self.assertEqual(counts, [1, 1])
        self.assertIsInstance(outcomes[0], ValueError)
        self.assertIsInstance(outcomes[1], RuntimeError)

    def test_pp_agrees_on_token_limit_and_resize_success(self):
        for name, kwargs in (
            ("asymmetric", dict(budgets=(2 * 1024 * 1024, 8 * 1024 * 1024))),
            (
                "small_user_cap",
                dict(budgets=(2 * 1024 * 1024, 8 * 1024 * 1024), user_cap=512),
            ),
            (
                "swa_and_draft",
                dict(
                    budgets=(4 * 1024 * 1024, 12 * 1024 * 1024),
                    swa_ratio=0.5,
                    num_draft_pools=1,
                ),
            ),
        ):
            with self.subTest(case=name):
                outcomes, counts = self._run_two_ranks(**kwargs)
                self.assertEqual(counts, [2, 2])
                self.assertIsInstance(outcomes[0], MemoryPoolConfig)
                self.assertIsInstance(outcomes[1], MemoryPoolConfig)
                self.assertEqual(
                    outcomes[0].max_total_num_tokens,
                    outcomes[1].max_total_num_tokens,
                )
                self.assertEqual(
                    outcomes[0].swa_max_total_num_tokens,
                    outcomes[1].swa_max_total_num_tokens,
                )

    def test_pp_heterogeneous_swa_post_cap_agreement(self):
        # Both stages have full and window bands. Stage 0 keeps 2,048 tokens.
        # Stage 1's 0.5 ratio leaves 1,024 SWA slots, below its 1,152 minimum.
        outcomes, counts = self._run_two_ranks(
            budgets=(2_300_000, 4_600_000),
            page_size=128,
            swa_ratios=(1.0, 0.5),
            min_swa_tokens=(1152, 1152),
        )
        self.assertEqual(counts, [2, 2])
        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertIsInstance(outcomes[1], ValueError)

        # With enough room on Stage 0 (~2,944 tokens), Stage 1 retains >= 1,408
        # SWA slots and both ranks return configs with the same total tokens.
        outcomes, counts = self._run_two_ranks(
            budgets=(3_300_000, 4_600_000),
            page_size=128,
            swa_ratios=(1.0, 0.5),
            min_swa_tokens=(1152, 1152),
        )
        self.assertEqual(counts, [2, 2])
        self.assertIsInstance(outcomes[0], MemoryPoolConfig)
        self.assertIsInstance(outcomes[1], MemoryPoolConfig)
        self.assertEqual(
            outcomes[0].max_total_num_tokens,
            outcomes[1].max_total_num_tokens,
        )
        self.assertGreater(
            outcomes[0].swa_max_total_num_tokens,
            outcomes[1].swa_max_total_num_tokens,
        )


if __name__ == "__main__":
    unittest.main()
