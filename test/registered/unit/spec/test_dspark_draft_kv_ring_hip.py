"""ROCm GQA DSpark draft KV ring sizing, backend binding, HiCache plan, and startup resolution."""

import tempfile
import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.arg_groups import speculative_hook
from sglang.srt.arg_groups.overrides import resolution_result
from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.environ import envs
from sglang.srt.layers.attention import triton_backend, triton_draft_hip
from sglang.srt.layers.attention.triton_backend import TritonAttnBackend
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import get_context, get_parallel
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import (
    BaseSpecWorker,
    HiCacheDraftPlan,
)
from sglang.srt.speculative.dspark_components import dspark_worker_v2
from sglang.srt.speculative.dspark_components.dspark_draft_ring_hip import (
    rocm_dspark_gqa_ring_unsupported_reason,
)
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

POOL, WINDOW = 16, 64
GQA_DRAFT = SimpleNamespace(
    layer_types=["sliding_attention"] * 5,
    sliding_window=2048,
    num_hidden_layers=5,
    dflash_config={
        "mask_token_id": 163839,
        "target_layer_ids": [75, 79, 83, 87, 91],
        "aux_hidden_stream": "prefix",
    },
)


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
        ):
            speculative_hook._handle_dspark(args)
    return resolution_result(args, "speculative_dflash_draft_kv_ring")


class TestDSparkDraftKVRingHipUnit(CustomTestCase):
    def test_gqa_ring_pool_page_size_is_not_widened_by_target_dcp(self):
        """A private GQA ring must use the page width charged by its target."""
        configurator = object.__new__(KVCacheConfigurator)
        configurator.is_draft_worker = True
        configurator.use_mla_backend = False
        configurator.model_config = SimpleNamespace(hf_config=GQA_DRAFT)
        for ring_enabled, expected_scale in ((False, 8), (True, 1)):
            with (
                self.subTest(ring_enabled=ring_enabled),
                get_context().override_server_args(
                    tp_size=8,
                    dcp_size=8,
                    page_size=16,
                    speculative_dflash_draft_kv_ring=ring_enabled,
                ),
                get_parallel().override(attn_dcp_size=8),
            ):
                self.assertEqual(configurator.loc_space_scale, expected_scale)
                self.assertEqual(configurator.pool_page_size, 16 * expected_scale)

    def test_target_charges_a_gqa_ring_at_its_own_page_width(self):
        """The target charges a GQA ring at its own page size, not the DCP-widened MLA width."""
        configurator = object.__new__(KVCacheConfigurator)
        configurator.is_draft_worker = False
        configurator.attn_dp_size = 1
        configurator.model_config = SimpleNamespace(hf_config=SimpleNamespace())
        configurator.dflash_draft_loc_space_scale = 8
        configurator.dflash_draft_cell_size_per_token = 1
        charged = []

        def pool_rows(hf_config, *, req_to_token_rows, page_size):
            charged.append(page_size)
            return 1000

        for arch, page_size in ((AttentionArch.MHA, 16), (AttentionArch.MLA, 128)):
            with self.subTest(arch=arch):
                configurator.spec_aux_config = SimpleNamespace(
                    draft_model_config=SimpleNamespace(
                        attention_arch=arch, hf_config=GQA_DRAFT
                    )
                )
                with (
                    get_context().override_server_args(
                        tp_size=8,
                        dcp_size=8,
                        page_size=16,
                        max_running_requests=4,
                        speculative_dflash_draft_kv_ring=True,
                    ),
                    patch(
                        "sglang.srt.speculative.dflash_draft_ring."
                        "draft_kv_ring_pool_rows_from_config",
                        pool_rows,
                    ),
                ):
                    ring_bytes = configurator._dflash_draft_kv_ring_bytes()
                self.assertEqual(charged[-1], page_size)
                self.assertEqual(ring_bytes, 1000 + page_size)

    def test_dspark_draft_backend_skips_decode_partials(self):
        """A DSpark draft never runs forward_decode, so its ROCm backend skips decode partials."""
        backend = SimpleNamespace(use_mla=False, topk=1, dcp_size=1)
        triton_draft_hip.init_draft_backend(
            backend, SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.DSPARK)
        )
        self.assertIs(backend.runs_decode, False)

    def test_worker_ring_reaches_the_backend_window_rails(self):
        """Worker backend init binds the ring so window rails read from the ring instead of pool slots."""
        backend = object.__new__(TritonAttnBackend)
        backend.use_mla = False
        backend.window_lengths = {"swa": WINDOW}
        backend.window_kv_indptr = {"swa": torch.zeros(3, dtype=torch.int32)}
        ring = SimpleNamespace(
            min_pos=torch.zeros(POOL, dtype=torch.int32),
            rows_per_req=WINDOW,
            dcp_size=1,
        )
        worker = object.__new__(dspark_worker_v2.DSparkWorkerV2)
        worker._hosts_draft = True
        worker._draft_worker = SimpleNamespace(init_attention_backends=lambda: None)
        worker.draft_parallel_layout = None
        worker._target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(model=None)
        )
        worker.model_runner = SimpleNamespace(model_config=None)
        worker.draft_model = None
        worker._draft_is_moe = False
        worker.draft_kv_ring = ring
        worker.draft_model_runner = SimpleNamespace(attn_backend=backend)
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
            patch.object(dspark_worker_v2, "draft_pp_context", nullcontext),
            patch.object(
                dspark_worker_v2, "draft_tp_context", lambda layout: nullcontext()
            ),
            patch.object(
                dspark_worker_v2,
                "_configure_target_hidden_projection",
                lambda **_: False,
            ),
            patch.object(dspark_worker_v2, "mambaish_config", lambda config: None),
        ):
            worker.init_attention_backends()
            rails = backend._window_rails(None, 2, lens, slots, with_offsets=False)
        self.assertIs(backend.gqa_draft_kv_ring_hip, ring)
        self.assertTrue(backend.verify_reads_window_kv_only)
        self.assertEqual(rails["swa"].kv_indptr.tolist(), [0, 3, 8])

    def test_ring_hicache_plan_and_non_last_pp_rank_init(self):
        """A ring worker plans no HiCache host copy, and non-last PP ranks initialize draft_kv_ring=None."""
        base_plan = object()
        worker = object.__new__(dspark_worker_v2.DSparkWorkerV2)
        with patch.object(
            BaseSpecWorker, "_build_hicache_draft_plan", lambda self: base_plan
        ):
            worker.draft_kv_ring = object()
            self.assertEqual(worker._build_hicache_draft_plan(), HiCacheDraftPlan())
            worker.draft_kv_ring = None
            self.assertIs(worker._build_hicache_draft_plan(), base_plan)

        # Non-last PP ranks return early in __init__ and still serve _build_hicache_draft_plan().
        target_worker = SimpleNamespace(
            device="cpu",
            model_runner=SimpleNamespace(model_config=SimpleNamespace()),
            random_seed=0,
        )
        fake_pp = SimpleNamespace(is_last_rank=False)
        with (
            get_context().override_server_args(model_path="dummy"),
            get_parallel().override(pp_group=fake_pp),
            patch.object(BaseSpecWorker, "__init__", lambda self, *a, **k: None),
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
        backend = object.__new__(TritonAttnBackend)
        backend.use_mla = False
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
        from transformers import PretrainedConfig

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
        """Compact and cap-accept verify inject draft KV by pool ids, not ring rows."""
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


if __name__ == "__main__":
    unittest.main()
