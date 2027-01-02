"""ROCm GQA DSpark draft KV ring sizing, backend binding, HiCache plan, and startup resolution."""

import tempfile
import unittest
from contextlib import contextmanager, nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch
from transformers import PretrainedConfig, Qwen3Config

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention import triton_backend, triton_draft_hip
from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
from sglang.srt.mem_cache.hicache_draft_plan import HiCacheDraftPlan
from sglang.srt.mem_cache.kv.router import PlainPoolRouter
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig, PhaseConfig
from sglang.srt.model_executor.model_runner_components.spec_aux_hidden_state import (
    SpecAuxHiddenStateConfig,
)
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dspark_components import (
    dspark_kv_inject,
    dspark_worker_v2,
)
from sglang.srt.speculative.dspark_components.dspark_draft_ring_hip import (
    rocm_dspark_gqa_ring_unsupported_reason,
)
from sglang.srt.speculative.dspark_components.dspark_kv_inject import (
    TargetHiddenKvInjector,
)
from sglang.srt.speculative.dspark_components.dspark_verify import (
    TargetVerifyExecutor,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_amd_ci(est_time=10, suite="base-b-test-1-gpu-small-amd-mi35x")

POOL, WINDOW = 16, 64
# Pool ids a reverted writer would use instead of ring rows.
POOL_ID = 9999
GQA_DRAFT = SimpleNamespace(
    architectures=["DSparkDraftModel"],
    layer_types=["sliding_attention"] * 5,
    sliding_window=2048,
    num_hidden_layers=5,
    dflash_config={
        "mask_token_id": 163839,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "aux_hidden_stream": "prefix",
    },
)


def _make_triton_backend(*, window):
    pool = SimpleNamespace(
        start_layer=0,
        layer_num=1,
        get_value_buffer=lambda layer: torch.empty(8, 2, 4),
    )
    pool.layer_router = PlainPoolRouter(pool, "full")
    config = SimpleNamespace(
        hf_config=SimpleNamespace(architectures=["DSparkDraftModel"]),
        context_len=128,
        attention_arch=AttentionArch.MHA,
        get_max_num_attention_heads=lambda: 4,
        get_num_kv_heads=lambda tp, dcp: 2,
        head_dim=4,
        v_head_dim=4,
        swa_v_head_dim=4,
        is_encoder_decoder=False,
    )
    runner = SimpleNamespace(
        model_config=config,
        device="cpu",
        gpu_id=0,
        page_size=1,
        is_draft_worker=False,
        spec_algorithm=SpeculativeAlgorithm.NONE,
        sliding_window_size=window,
        token_to_kv_pool=pool,
        token_to_kv_pool_allocator=None,
        req_to_token_pool=SimpleNamespace(
            size=4, row_width=config.context_len, req_to_token=None
        ),
        runner_ids=SimpleNamespace(
            window_sub_pools=(), is_translating=False, window_storage="full"
        ),
        decode_num_tokens_per_req=lambda: 2,
    )
    with (
        published_topology(speculative_eagle_topk=1),
        patch.object(triton_backend, "get_device_core_count", return_value=1),
        patch.object(triton_backend, "mambaish_config", return_value=None),
    ):
        return triton_backend.TritonAttnBackend(model_runner=runner)


class _RecordingRing:
    """Ring rows are 1000 + position for prefill."""

    def __init__(self):
        self.calls = []

    def extend_locs(self, *, req_pool_indices, positions, extend_lens, seq_ends):
        self.calls.append(("extend", req_pool_indices, extend_lens, seq_ends))
        return 1000 + positions.to(torch.int64)

    def record_floors(self, reqs, prefix_lens, req_generation):
        self.calls.append(("floors", prefix_lens))


class _PoolPlan:
    def write_ids(self, runner_ids, *, cols=None, kind=None):
        return torch.full((32,), POOL_ID, dtype=torch.int64)


def _ring_injector(*, block):
    """A real injector whose draft model records each KV write."""
    writes = []
    plan = _PoolPlan()
    injector = TargetHiddenKvInjector(
        draft_model=SimpleNamespace(
            is_mrope_enabled=False,
            write_target_hidden_kv=lambda **kw: writes.append(kw),
        ),
        draft_model_runner=SimpleNamespace(token_to_kv_pool=object(), runner_ids=None),
        model_runner=SimpleNamespace(
            device="cpu",
            prefill_attention_backend_str="torch_native",
            runner_ids=SimpleNamespace(own_plan=lambda batch: plan),
            req_to_token_pool=SimpleNamespace(req_generation=None),
        ),
        device="cpu",
        verify_num_draft_tokens=block,
        block_pos_offsets=torch.arange(block),
    )
    injector.draft_kv_ring = _RecordingRing()
    return injector, plan, writes


def _reason(draft=GQA_DRAFT, verify_mode="static", **overrides):
    kwargs = dict(
        draft_backend="triton", disaggregation_mode="null", draft_window_size=None
    )
    kwargs.update(overrides)
    with envs.SGLANG_RAGGED_VERIFY_MODE.override(verify_mode):
        return rocm_dspark_gqa_ring_unsupported_reason(lambda: draft, **kwargs)


def _launch(
    *,
    dspark,
    dflash=False,
    draft=GQA_DRAFT,
    draft_backend="triton",
    attention_backend=None,
    is_rocm=True,
    target_architecture="KimiK3ForConditionalGeneration",
):
    with tempfile.TemporaryDirectory() as draft_path:
        extra = {}
        if draft_backend is not None:
            extra["speculative_draft_attention_backend"] = draft_backend
        if attention_backend is not None:
            extra["attention_backend"] = attention_backend
        args = ServerArgs(
            model_path="dummy",
            device="cuda",
            tp_size=8,
            speculative_algorithm="DSPARK",
            speculative_draft_model_path=draft_path,
            speculative_num_draft_tokens=8,
            dcp_size=8,
            **extra,
        )
        with (
            patch.object(type(current_platform), "is_rocm", lambda self: is_rocm),
            envs.SGLANG_ENABLE_DSPARK_DRAFT_KV_RING.override(dspark),
            envs.SGLANG_ENABLE_DFLASH_DRAFT_KV_RING.override(dflash),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
            patch.object(speculative_hook, "_load_draft_hf_config", lambda cfg: draft),
            patch.object(
                speculative_hook,
                "model_config_of",
                lambda args: SimpleNamespace(
                    hf_config=PretrainedConfig(architectures=[target_architecture])
                ),
            ),
        ):
            speculative_hook._handle_dspark(args)
    return resolution_result(args, "speculative_dflash_draft_kv_ring")


def _configurator(*, server_args, is_draft_worker, draft_arch=AttentionArch.MHA):
    return KVCacheConfigurator(
        device="cpu",
        gpu_id=0,
        attn_dp_size=1,
        pp_size=1,
        pp_group=None,
        model=None,
        model_config=SimpleNamespace(
            hf_config=PretrainedConfig(), linear_attn_registry_result=None
        ),
        server_args=server_args,
        kv_cache_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        page_size=16,
        sliding_window_size=None,
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        is_draft_worker=is_draft_worker,
        post_capture_kv_active=False,
        is_hybrid_swa=False,
        is_hybrid_swa_compress=False,
        use_mla_backend=draft_arch == AttentionArch.MLA,
        layer_info=SimpleNamespace(draft_owns_its_depth=False),
        forward_stream=None,
        req_to_token_pool=None,
        sampling_params_pool=None,
        token_to_kv_pool_allocator=None,
        memory_pool_config=None,
    )


@contextmanager
def _draft_worker(*, backend=None):
    target_config = Qwen3Config(vocab_size=32)
    target_runner = SimpleNamespace(
        model_config=SimpleNamespace(
            hf_config=target_config,
            hf_text_config=target_config,
            vocab_size=32,
            linear_attn_registry_result=None,
        ),
        model=object(),
        attn_backend=AttentionBackend(),
        spec_aux_config=SpecAuxHiddenStateConfig(),
        spec_algorithm=SpeculativeAlgorithm.DSPARK,
        sliding_window_size=None,
    )
    draft_config = Qwen3Config(
        hidden_size=8,
        num_hidden_layers=1,
        block_size=3,
        mask_token_id=31,
        target_layer_ids=[0],
        markov_rank=4,
        markov_head_type="vanilla",
    )
    draft = SimpleNamespace(
        sample_from_anchor=True,
        uses_own_vocab_modules=True,
        supports_pre_gather_target_hidden_projection=False,
        lm_head=torch.nn.Linear(draft_config.hidden_size, target_config.vocab_size),
        markov_head=None,
        confidence_head=None,
    )
    draft_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=draft_config),
        device="cpu",
        attn_backend=backend,
        model=draft,
        draft_attention_backend="triton",
        init_attention_backends=lambda: None,
        sliding_window_size=None,
    )
    group = SimpleNamespace(world_size=1, rank_in_group=0, is_last_rank=True)
    with (
        get_context().override_server_args(
            device="cpu",
            speculative_algorithm="DSPARK",
            speculative_num_draft_tokens=4,
            page_size=1,
            max_running_requests=4,
            cuda_graph_config=CudaGraphConfig(
                decode=PhaseConfig(), prefill=PhaseConfig()
            ),
        ) as args,
        get_parallel().override(
            tp_group=group,
            attn_tp_group=group,
            pp_group=group,
            tp_rank=0,
            attn_tp_rank=0,
        ),
        envs.SGLANG_RAGGED_VERIFY_MODE.override("static"),
        patch.object(
            dspark_worker_v2, "draft_uses_compressed_kv_attention", return_value=False
        ),
        patch.object(dspark_worker_v2, "draft_pp_context", nullcontext),
        patch.object(
            dspark_worker_v2, "draft_tp_context", lambda layout: nullcontext()
        ),
        patch.object(dspark_worker_v2, "get_pp_stage_load_group", return_value=group),
        patch.object(dspark_worker_v2, "get_dp_tp_group", return_value=group),
        patch.object(
            dspark_worker_v2, "build_draft_model_runner", return_value=draft_runner
        ),
    ):
        yield dspark_worker_v2.DSparkWorkerV2(
            server_args=args,
            gpu_id=0,
            nccl_port=0,
            target_worker=SimpleNamespace(
                model_runner=target_runner, device="cpu", random_seed=0
            ),
        )


class TestDSparkDraftKVRingHipUnit(CustomTestCase):
    def test_gqa_ring_pool_page_size_is_not_widened_by_target_dcp(self):
        """A private GQA ring must use the page width charged by its target."""
        for ring_enabled, expected_scale in ((False, 8), (True, 1)):
            with (
                self.subTest(ring_enabled=ring_enabled),
                get_context().override_server_args(
                    tp_size=8,
                    dcp_size=8,
                    page_size=16,
                    speculative_dflash_draft_kv_ring=ring_enabled,
                ) as args,
                get_parallel().override(attn_dcp_size=8),
            ):
                configurator = _configurator(server_args=args, is_draft_worker=True)
                self.assertEqual(configurator.loc_space_scale, expected_scale)
                self.assertEqual(configurator.pool_page_size, 16 * expected_scale)

    def test_target_charges_a_gqa_ring_at_its_own_page_width(self):
        """The target charges a GQA ring at its own page size, not the DCP-widened MLA width."""
        from sglang.srt.speculative.dflash_draft_ring import (
            draft_kv_ring_overhead_bytes,
        )

        charged = []

        def pool_rows(hf_config, *, req_to_token_rows, page_size):
            charged.append(page_size)
            return 1000

        for arch, page_size in ((AttentionArch.MHA, 16), (AttentionArch.MLA, 128)):
            with self.subTest(arch=arch):
                draft_runner = SimpleNamespace(
                    model_config=SimpleNamespace(
                        hf_config=GQA_DRAFT, attention_arch=arch
                    ),
                    layer_info=SimpleNamespace(num_effective_layers=5),
                    kv_cache_dtype=torch.bfloat16,
                    use_mla_backend=arch == AttentionArch.MLA,
                )
                with (
                    get_context().override_server_args(
                        tp_size=8,
                        dcp_size=8,
                        page_size=16,
                        max_running_requests=4,
                        speculative_dflash_draft_kv_ring=True,
                    ) as args,
                    get_parallel().override(attn_dcp_size=8),
                    patch(
                        "sglang.srt.speculative.dflash_draft_ring."
                        "draft_kv_ring_pool_rows_from_config",
                        pool_rows,
                    ),
                    patch(
                        "sglang.srt.speculative.dflash_utils."
                        "dflash_draft_cell_size_per_token",
                        return_value=1,
                    ),
                    patch(
                        "sglang.srt.mem_cache.kv_cache_configurator.sizing_helpers."
                        "draft_loc_space_scale",
                        return_value=8,
                    ),
                ):
                    configurator = _configurator(
                        server_args=args, is_draft_worker=False, draft_arch=arch
                    )
                    configurator.fixed_kv_overhead_bytes_fn = lambda rows: (
                        draft_kv_ring_overhead_bytes(
                            draft_runner, req_to_token_rows=rows
                        )
                    )
                    ring_bytes = configurator._draft_fixed_kv_overhead_bytes()
                self.assertEqual(charged[-1], page_size)
                self.assertEqual(ring_bytes, 1000 + page_size)

    def test_worker_ring_reaches_the_backend_window_rails(self):
        """Worker backend init binds the ring so window rails read from the ring instead of pool slots."""
        backend = _make_triton_backend(window=WINDOW)
        backend.window_lengths = {"swa": WINDOW}
        backend.window_kv_indptr = {"swa": torch.zeros(3, dtype=torch.int32)}
        ring = SimpleNamespace(
            min_pos=torch.zeros(POOL, dtype=torch.int32),
            rows_per_req=WINDOW,
            dcp_size=1,
        )
        lens = torch.tensor([3, 5], dtype=torch.int64)
        slots = torch.tensor([1, 2], dtype=torch.int64)
        with (
            patch.object(triton_backend, "_is_hip", True),
            patch.object(triton_backend, "_draft_hip", triton_draft_hip, create=True),
            patch(
                "sglang.kernels.ops.attention.dspark_ring_window_hip."
                "_dspark_ring_window_kv_indices_kernel",
                MagicMock(),
            ),
            _draft_worker(backend=backend) as worker,
        ):
            worker.draft_kv_ring = ring
            worker.init_attention_backends()
            rails = backend._window_rails(None, 2, lens, slots, with_offsets=False)
        self.assertIs(backend.gqa_draft_kv_ring_hip, ring)
        self.assertTrue(backend.verify_reads_window_kv_only)
        self.assertEqual(rails["swa"].kv_indptr.tolist(), [0, 3, 8])

    def test_prefill_and_verify_writers_address_the_ring(self):
        """Prefill and verify commit must write draft KV to ring rows, not pool ids, keeping partial acceptance."""
        block = 4
        injector, plan, writes = _ring_injector(block=block)
        slots = torch.tensor([1, 2], dtype=torch.int64)
        placement = injector.place_prefill(
            SimpleNamespace(
                reqs=[],
                extend_lens=[3, 2],
                prefix_lens=[0, 4],
                out_cache_loc=torch.zeros(5, dtype=torch.int64),
                req_pool_indices=slots,
            )
        )
        self.assertEqual(placement.cache_loc.tolist(), [1000, 1001, 1002, 1004, 1005])
        # Floors first: the window reader starts each request at its floor.
        self.assertEqual(injector.draft_kv_ring.calls[0], ("floors", [0, 4]))
        kind, _, extend_lens, seq_ends = injector.draft_kv_ring.calls[1]
        self.assertEqual(kind, "extend")
        self.assertEqual(extend_lens.tolist(), [3, 2])
        self.assertEqual(seq_ends.tolist(), [3, 6])

        executor = TargetVerifyExecutor(
            target_worker=SimpleNamespace(
                model_runner=SimpleNamespace(
                    model_config=SimpleNamespace(hf_text_config=SimpleNamespace())
                ),
                random_seed=0,
            ),
            gamma=block - 1,
            verify_num_draft_tokens=block,
            model_runner=None,
            kv_injector=injector,
            tp_sync=None,
        )
        positions_2d = torch.tensor([[3, 4, 5, 6], [6, 7, 8, 9]])
        commit_lens = torch.tensor([2, 1], dtype=torch.int32)
        executor.commit_hidden(
            batch=SimpleNamespace(req_pool_indices=slots),
            layout=None,
            hidden_strided=None,
            verify_window=SimpleNamespace(
                positions_2d=positions_2d,
                verify_cache_loc_2d=torch.empty(2, block),
                iteration_ids=plan,
                draft_ring_locs=2000 + positions_2d.reshape(-1),
            ),
            logits_output=SimpleNamespace(hidden_states=torch.zeros(2 * block, 8)),
            commit_lens=commit_lens,
            bs=2,
            run_compact=False,
        )
        (write,) = writes
        self.assertTrue(
            torch.equal(write["cache_loc"], 2000 + positions_2d.reshape(-1))
        )
        self.assertTrue(torch.equal(write["cache_loc_2d"], 2000 + positions_2d))
        self.assertEqual(write["commit_lens"].tolist(), [2, 1])
        # iteration_ids=None leaves no pool-addressed SWA write beside the ring rows.
        self.assertIsNone(write["swa_loc"])

    def test_prefill_ring_keeps_mrope_positions(self):
        """An mrope draft (MiniMax M3) on the ring still rotates by the target's mrope positions."""
        injector, _, _ = _ring_injector(block=4)
        injector.draft_model.is_mrope_enabled = True
        mrope = torch.arange(9).view(3, 3)
        with patch.object(
            dspark_kv_inject.ForwardBatch,
            "extend_mrope_positions_cpu",
            lambda batch, seq_lens_cpu: mrope,
        ):
            placement = injector.place_prefill(
                SimpleNamespace(
                    reqs=[],
                    extend_lens=[3],
                    prefix_lens=[0],
                    seq_lens_cpu=torch.tensor([3]),
                    out_cache_loc=torch.zeros(3, dtype=torch.int64),
                    req_pool_indices=torch.tensor([1]),
                )
            )
        self.assertEqual(placement.cache_loc.tolist(), [1000, 1001, 1002])
        self.assertTrue(torch.equal(placement.mrope_positions, mrope))

    def test_alloc_memory_pool_hands_the_rocm_ring_to_the_injector(self):
        """On ROCm the worker builds the unpaged GQA ring and the KV injector writes through it."""
        ring = object()
        with (
            _draft_worker() as worker,
            patch.object(dspark_worker_v2, "is_hip", return_value=True),
            patch.object(
                dspark_worker_v2,
                "maybe_build_dspark_draft_kv_ring",
                lambda **kwargs: ring,
            ),
            patch.object(
                dspark_worker_v2,
                "alloc_draft_runner_memory_pool",
                lambda *args, **kwargs: None,
            ),
        ):
            worker.model_runner.req_to_token_pool = SimpleNamespace(
                req_to_token=torch.zeros(4, 1)
            )
            worker.draft_model_runner.token_to_kv_pool = None
            worker.alloc_memory_pool()
        self.assertIs(worker.draft_kv_ring, ring)
        self.assertIs(worker._kv_injector.draft_kv_ring, ring)

    def test_ring_hicache_plan_and_non_last_pp_rank_init(self):
        """A ring worker plans no HiCache host copy, and non-last PP ranks initialize draft_kv_ring=None."""
        base_plan = object()
        with (
            _draft_worker() as worker,
            patch.object(
                BaseSpecWorker, "_build_hicache_draft_plan", lambda self: base_plan
            ),
        ):
            worker.draft_kv_ring = object()
            self.assertEqual(worker._build_hicache_draft_plan(), HiCacheDraftPlan())
            worker.draft_kv_ring = None
            self.assertIs(worker._build_hicache_draft_plan(), base_plan)

        # Non-last PP ranks return early in __init__ and still serve _build_hicache_draft_plan().
        draft_config = SimpleNamespace(hf_config=SimpleNamespace(architectures=[]))
        target_worker = SimpleNamespace(
            device="cpu",
            model_runner=SimpleNamespace(
                model_config=SimpleNamespace(),
                spec_aux_config=SimpleNamespace(draft_model_config=draft_config),
            ),
            random_seed=0,
        )
        fake_pp = SimpleNamespace(
            is_last_rank=False, world_size=2, broadcast_object=lambda value, src: value
        )
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(pp_size=2, pp_group=fake_pp),
            patch.object(
                BaseSpecWorker, "_build_hicache_draft_plan", lambda self: base_plan
            ),
        ):
            non_last = dspark_worker_v2.DSparkWorkerV2(
                server_args=SimpleNamespace(),
                gpu_id=0,
                nccl_port=0,
                target_worker=target_worker,
            )
            self.assertIsNone(non_last.draft_kv_ring)
            self.assertIs(non_last._build_hicache_draft_plan(), base_plan)

    def test_ring_window_rails_is_none_without_a_ring(self):
        """A Triton backend without a bound GQA ring falls through to pool-slot rails."""
        backend = _make_triton_backend(window=WINDOW)
        self.assertIsNone(backend.gqa_draft_kv_ring_hip)
        lens = torch.ones(1, dtype=torch.int32)
        self.assertIsNone(
            triton_draft_hip.ring_window_rails(
                backend, lens, lens, 1, with_offsets=False, graph=False, aligned=False
            )
        )

    def test_ring_is_rejected_where_it_has_no_reader_or_writer(self):
        """Non-Triton backends, PD disaggregation, unified memory, and draft_window_size are rejected."""
        for overrides in (
            dict(draft_backend="aiter"),
            dict(draft_backend="flashinfer"),
            dict(disaggregation_mode="prefill"),
            dict(enable_unified_memory=True),
            dict(draft_window_size=2048),
        ):
            with self.subTest(overrides=overrides):
                self.assertIsNotNone(_reason(**overrides))

    def test_ring_rejects_drafts_it_cannot_hold_and_normalizes_minimax(self):
        """MLA drafts, full layers, and missing windows fail; MiniMax M3.1 dflash_config normalizes cleanly."""
        base = vars(GQA_DRAFT)
        for name, changes in (
            (
                "mla",
                dict(dflash_config={**base["dflash_config"], "attention_mode": "mla"}),
            ),
            (
                "full layer",
                dict(layer_types=["sliding_attention"] * 4 + ["full_attention"]),
            ),
            ("no window", dict(sliding_window=1)),
        ):
            with self.subTest(case=name):
                self.assertIsNotNone(_reason(SimpleNamespace(**{**base, **changes})))

        # MiniMax M3.1 DSpark stores draft layer_types inside text_config.dflash_config.
        for archs in (
            ["DSparkMiniMaxDraftModel"],
            ["DSparkMiniMaxDraftModel", "DSparkDraftModel"],
        ):
            with self.subTest(architectures=archs):
                minimax = PretrainedConfig(
                    architectures=archs,
                    model_type="minimax_m3_vl",
                    dspark_use_dense_ffn=True,
                    dspark_ffn_hidden_size=4096,
                    dspark_block_size=8,
                    dspark_markov_rank=1,
                    dspark_noise_token_id=1,
                    text_config={
                        "model_type": "minimax_m3",
                        "sliding_window": 2048,
                        "num_hidden_layers": 5,
                        "layer_types": ["full_attention"] * 5,
                        "dflash_config": {
                            "num_target_layers": 64,
                            "num_hidden_layers": 5,
                            "target_layer_ids": [0, 1, 2, 3, 4],
                            "layer_types": ["sliding_attention"] * 5,
                            "sliding_window": 2048,
                        },
                    },
                )
                self.assertIsNone(_reason(minimax))

    def test_ring_needs_static_ragged_verify(self):
        """Compact and cap-accept verify are not supported on the ROCm ring, so the launch refuses them."""
        for mode in ("compact", "cap-accept"):
            with self.subTest(mode=mode):
                self.assertIn("SGLANG_RAGGED_VERIFY_MODE", _reason(verify_mode=mode))

    def test_switch_on_an_unsupported_draft_fails_the_launch(self):
        """On ROCm an unsupported draft stops launch with the reason; off ROCm the switch is ignored."""
        mla = SimpleNamespace(
            **{
                **vars(GQA_DRAFT),
                "dflash_config": {**GQA_DRAFT.dflash_config, "attention_mode": "mla"},
            }
        )
        with self.assertRaisesRegex(ValueError, "does not serve MLA drafts"):
            _launch(dspark=True, draft=mla, is_rocm=True)
        self.assertFalse(_launch(dspark=True, draft=mla, is_rocm=False))

    def test_dspark_launch_turns_the_ring_on_with_explicit_or_inherited_triton(self):
        """DSpark turns the ring on with explicit or inherited Triton, and ignores the DFLASH switch."""
        self.assertIs(_launch(dspark=True, draft_backend="triton"), True)
        self.assertIs(
            _launch(dspark=True, draft_backend=None, attention_backend="triton"), True
        )
        self.assertFalse(_launch(dspark=False, dflash=True))

    def test_rocm_ring_is_final_for_a_mistral_large_4_target(self):
        """Mistral Large 4's SM100-only ring resolver must not refuse a ring ROCm already resolved."""
        self.assertIs(
            _launch(
                dspark=True, dflash=True, target_architecture="MistralLarge4ForCausalLM"
            ),
            True,
        )


if __name__ == "__main__":
    unittest.main()
