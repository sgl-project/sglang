"""Regression tests for NPU DFlash-2 compact ragged verify, dual-length FIA v2
NPUGraph replay, adaptive draft width, mirrorless guard, and admission checks."""

from __future__ import annotations

import unittest
from contextlib import contextmanager
from types import SimpleNamespace
from unittest import mock

import torch

from sglang.srt.environ import envs
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=30, suite="extra-a-test-npu")

_IS_NPU = is_npu()


class TestDFlashNPUCompactVerifyContracts(unittest.TestCase):
    def test_inherited_capture_without_parent_init(self):
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )

        class _MockInheritedRunner(DecodeCudaGraphRunner):
            def __init__(self):
                self.capture_bs = [1]
                self.compile_bs = []
                self.captured_req_width = 1
                self.ragged_verify_mode = False
                self.capture_num_tokens = None
                self.record_nolora_graph = False
                self.model_runner = SimpleNamespace(
                    model=object(), device="cpu", gpu_id=0
                )
                self.captured_shapes = []

                class _FakeBackend:
                    @contextmanager
                    def prepare_capture_forward(self, *args, **kwargs):
                        yield lambda: None

                self.backend = _FakeBackend()

            def _capture_lora_variants(self):
                return (None,)

            def capture_one_shape(
                self, size, forward, variant_label=None, attention_variant=None
            ):
                self.captured_shapes.append((size, variant_label, attention_variant))

        runner = _MockInheritedRunner()
        self.assertEqual(runner._static_verify_bs, ())
        self.assertFalse(runner._adaptive_draft_width)
        with (
            mock.patch(
                "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_parallel",
                return_value=SimpleNamespace(tp_group=None, tp_rank=1),
            ),
            mock.patch(
                "sglang.srt.model_executor.runner.decode_cuda_graph_runner.get_available_gpu_memory",
                return_value=10.0,
            ),
        ):
            runner._capture_one_stream()
        self.assertEqual(runner.captured_shapes, [(1, None, None)])

    def test_fia_v2_replay_attr_selection_mha_and_mla(self):
        from sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend import (
            NPUCudaGraphBackend,
        )
        from sglang.srt.model_executor.forward_batch_info import ForwardMode
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        attn_meta = SimpleNamespace(
            actual_seq_qlen_cpu_list=[4, 7, 16],
            seq_lens_cpu_list=[20, 35, 9],
        )
        attn_backend = SimpleNamespace(forward_metadata=attn_meta, use_fia=True)
        runner = SimpleNamespace(
            attn_backend=attn_backend,
            model_runner=SimpleNamespace(
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["LlamaForCausalLM"])
                ),
                is_hybrid_swa=False,
                sliding_window_size=None,
            ),
            capture_forward_mode=ForwardMode.TARGET_VERIFY,
        )
        backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        backend._decode_runner = runner
        backend._graphs = {"k": object()}
        backend._outputs = {"k": "ok"}

        captured = {}

        def _fake_replay_with_input_update(
            shape_key, seq_lens=None, cpu_update_input=None, **kwargs
        ):
            captured["shape_key"] = shape_key
            captured["cpu_update_input"] = cpu_update_input
            return "replayed"

        backend.replay_with_input_update = _fake_replay_with_input_update
        backend.get_update_attr_name = lambda: "actual_seq_lengths_kv"

        static_fb = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
        with mock.patch(
            "sglang.srt.hardware_backend.npu.graph_runner.npu_cudagraph_backend.is_deepseek_dsa",
            return_value=False,
        ):
            out = backend.replay("k", static_fb)
        self.assertEqual(out, "replayed")
        self.assertEqual(
            captured["cpu_update_input"],
            [{"actual_seq_kvlen": [20, 35, 9], "actual_seq_qlen": [4, 7, 16]}],
        )

        # Hybrid-SWA MHA & sliding draft MHA with ASCEND_USE_FIA=0 -> actual_seq_kvlen.
        swa_runner = SimpleNamespace(
            attn_backend=SimpleNamespace(use_fia=False, use_mla=False),
            model_runner=SimpleNamespace(
                spec_algorithm=SpeculativeAlgorithm.DFLASH,
                model_config=SimpleNamespace(
                    hf_config=SimpleNamespace(architectures=["MuseGlimmerForCausalLM"])
                ),
                is_hybrid_swa=True,
                sliding_window_size=2048,
            ),
            capture_forward_mode=ForwardMode.TARGET_VERIFY,
        )
        swa_backend = NPUCudaGraphBackend.__new__(NPUCudaGraphBackend)
        swa_backend._decode_runner = swa_runner
        self.assertEqual(swa_backend._decode_update_attr_name(), "actual_seq_kvlen")

        swa_runner.model_runner.is_hybrid_swa = False
        self.assertEqual(swa_backend._decode_update_attr_name(), "actual_seq_kvlen")

        # Full-attention MHA MTP with ASCEND_USE_FIA=0 -> actual_seq_lengths_kv.
        swa_runner.model_runner.sliding_window_size = None
        self.assertEqual(
            swa_backend._decode_update_attr_name(), "actual_seq_lengths_kv"
        )

        # Sliding-window MLA MTP with ASCEND_USE_FIA=0 preserves FIA v1.
        swa_runner.attn_backend = SimpleNamespace(use_fia=False, use_mla=True)
        swa_runner.model_runner.sliding_window_size = 2048
        self.assertEqual(
            swa_backend._decode_update_attr_name(), "actual_seq_lengths_kv"
        )

        # Partial decode fixture lacking is_draft_extend_v2 must not raise.
        swa_runner.attn_backend = SimpleNamespace(use_fia=False, use_mla=False)
        swa_runner.model_runner.sliding_window_size = None
        swa_runner.capture_forward_mode = SimpleNamespace(
            is_target_verify=lambda: False
        )
        self.assertEqual(
            swa_backend._decode_update_attr_name(), "actual_seq_lengths_kv"
        )

    @unittest.skipUnless(_IS_NPU, "AscendAttnBackend requires torch_npu")
    def test_mirrorless_guard_retains_cpu_seq_lens_for_ngram_and_dflash_mla(self):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.hardware_backend.npu.attention import ascend_backend as mod
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        cases = [
            ("dflash_mha", AttentionArch.MHA, SpeculativeAlgorithm.DFLASH),
            ("ngram_mla", AttentionArch.MLA, SpeculativeAlgorithm.NGRAM),
            ("dflash_mla", AttentionArch.MLA, SpeculativeAlgorithm.DFLASH),
        ]
        masks = SimpleNamespace(
            mask=None,
            fia_mask=None,
            mtp_mask=torch.zeros(8, 8),
            mixed_chunk_attn_mask=None,
        )
        orig_tensor = torch.tensor

        def _cpu_tensor(*args, **kwargs):
            if kwargs.get("device") == "npu":
                kwargs["device"] = "cpu"
            return orig_tensor(*args, **kwargs)

        for label, arch, algo in cases:
            with self.subTest(case=label):
                is_mla = arch == AttentionArch.MLA
                model_config = SimpleNamespace(
                    attention_arch=arch,
                    dtype=torch.bfloat16,
                    kv_lora_rank=512,
                    qk_rope_head_dim=64,
                    qk_nope_head_dim=128,
                    num_attention_heads=8,
                    context_len=512,
                    hf_config=SimpleNamespace(architectures=["DeepseekV3ForCausalLM"]),
                )
                runner = SimpleNamespace(
                    device="cpu",
                    is_draft_worker=False,
                    page_size=128,
                    model_config=model_config,
                    kv_cache_dtype=torch.bfloat16,
                    kv_cache_configurator=SimpleNamespace(modelslim_cache_layout=None),
                    req_to_token_pool=SimpleNamespace(
                        row_width=512, req_to_token=torch.zeros(2, 512)
                    ),
                    token_to_kv_pool=object(),
                    use_mla_backend=is_mla,
                    spec_algorithm=algo,
                    is_hybrid_swa=False,
                    server_args=SimpleNamespace(enable_mixed_chunk=False),
                )
                with (
                    mock.patch.object(mod.torch, "tensor", side_effect=_cpu_tensor),
                    mock.patch.object(mod, "is_deepseek_dsa", return_value=False),
                    mock.patch.object(
                        mod, "get_sparse_kv_offload_mode", return_value=None
                    ),
                    mock.patch.object(mod, "AscendAttnMaskBuilder", return_value=masks),
                    mock.patch.object(
                        mod.DllmConfig, "from_server_args", return_value=None
                    ),
                    mock.patch.object(mod, "get_bool_env_var", return_value=False),
                    mock.patch.object(
                        mod,
                        "get_flags",
                        return_value=SimpleNamespace(
                            capture=SimpleNamespace(enable_torch_compile=False)
                        ),
                    ),
                    mock.patch.object(
                        mod,
                        "get_spec",
                        return_value=SimpleNamespace(speculative_num_draft_tokens=8),
                    ),
                    mock.patch.object(
                        mod,
                        "get_parallel",
                        return_value=SimpleNamespace(
                            attn_cp_size=1,
                            attn_tp_size=1,
                            attn_dcp_size=1,
                            attn_dcp_rank=0,
                            dcp_enabled=False,
                        ),
                    ),
                    mock.patch.object(
                        mod.envs.SGLANG_NPU_ATTN_BACKEND_NEEDS_CPU_SEQ_LENS,
                        "get",
                        return_value=False,
                    ),
                    mock.patch.object(
                        mod.envs.SGLANG_RAGGED_VERIFY_MODE,
                        "get",
                        return_value="static",
                    ),
                ):
                    backend = mod.AscendAttnBackend(runner)
                self.assertTrue(
                    backend.needs_cpu_seq_lens,
                    f"{label} must preserve needs_cpu_seq_lens=True with ASCEND_USE_FIA=0",
                )

    @unittest.skipUnless(_IS_NPU, "AscendAttnBackend requires torch_npu")
    def test_modelslim_gqa_mxfp8_rejected_from_compact_verify(self):
        from sglang.srt.configs.model_config import AttentionArch
        from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
            AscendAttnBackend,
        )
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        runner = SimpleNamespace(
            model_config=SimpleNamespace(
                hf_config=SimpleNamespace(architectures=["MuseGlimmerForCausalLM"]),
                attention_arch=AttentionArch.MHA,
            ),
            kv_cache_configurator=SimpleNamespace(
                modelslim_cache_layout=SimpleNamespace(layout="gqa_mxfp8")
            ),
            spec_algorithm=SpeculativeAlgorithm.DFLASH,
            is_draft_worker=False,
        )
        backend = AscendAttnBackend.__new__(AscendAttnBackend)
        backend.supports_ragged_verify_graph = False
        with envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"):
            backend._init_dspark_ragged_verify(runner)
        self.assertFalse(backend.dflash_compact_ragged_verify)
        self.assertFalse(backend.supports_ragged_verify_graph)

    def test_adaptive_draft_width_guards(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
        from sglang.srt.speculative.ragged_verify import npu_adaptive_draft_block_size

        def _make_worker(*, adaptive=True, sampler=object(), runner=None):
            w = DFlashWorkerV2.__new__(DFlashWorkerV2)
            w._adaptive_draft_width = adaptive
            w._draft_sampler = sampler
            w.draft_kv_ring = None
            w.draft_model_runner = SimpleNamespace(decode_cuda_graph_runner=runner)
            return w

        class _FakeDraftRunner:
            def __init__(
                self,
                capture_bs,
                disable_padding=False,
                adaptive=True,
                require_mlp_sync=False,
            ):
                self.capture_bs = capture_bs
                self.max_bs = max(capture_bs)
                self.disable_padding = disable_padding
                self._adaptive_draft_width = adaptive
                self.require_mlp_tp_gather = False
                self.require_mlp_sync = require_mlp_sync

            def _pad_to_bucket(self, bs, buckets):
                for b in buckets:
                    if b >= bs:
                        return b
                return buckets[-1]

            def _req_width_for_bs(self, bs):
                return npu_adaptive_draft_block_size(bs, 16)

        batch_ok = SimpleNamespace(can_run_decode_cuda_graph=True)
        batch_default_false = SimpleNamespace(can_run_decode_cuda_graph=False)

        w_no_graph = _make_worker(runner=None)
        self.assertEqual(
            w_no_graph._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=24, block_size=16
            ),
            16,
        )
        runner_custom = _FakeDraftRunner([1, 4, 24, 64], require_mlp_sync=False)
        w_custom = _make_worker(runner=runner_custom)
        self.assertEqual(
            w_custom._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=8, block_size=16
            ),
            10,
        )
        self.assertEqual(
            w_custom._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=25, block_size=16
            ),
            6,
        )
        runner_std = _FakeDraftRunner([1, 4, 8, 16, 32, 64], require_mlp_sync=False)
        w_std = _make_worker(runner=runner_std)
        self.assertEqual(
            w_std._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=16, block_size=16
            ),
            16,
        )
        self.assertEqual(
            w_std._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=32, block_size=16
            ),
            10,
        )
        runner_sync = _FakeDraftRunner([1, 4, 24, 64], require_mlp_sync=True)
        w_sync = _make_worker(runner=runner_sync)
        self.assertEqual(
            w_sync._resolve_adaptive_draft_block_size(
                batch=batch_default_false, bs=24, block_size=16
            ),
            16,
        )
        self.assertEqual(
            w_sync._resolve_adaptive_draft_block_size(
                batch=batch_ok, bs=24, block_size=16
            ),
            10,
        )
        w_eager_sampler = _make_worker(sampler=None, runner=runner_custom)
        self.assertEqual(
            w_eager_sampler._resolve_adaptive_draft_block_size(
                batch=batch_ok, bs=24, block_size=16
            ),
            16,
        )
        runner_nopad = _FakeDraftRunner([1, 4, 24, 64], disable_padding=True)
        w_nopad = _make_worker(runner=runner_nopad)
        self.assertEqual(
            w_nopad._resolve_adaptive_draft_block_size(
                batch=batch_ok, bs=12, block_size=16
            ),
            16,
        )
        self.assertEqual(
            w_nopad._resolve_adaptive_draft_block_size(
                batch=batch_ok, bs=24, block_size=16
            ),
            10,
        )
        with mock.patch(
            "sglang.srt.speculative.dflash_worker_v2.SIMULATE_ACC_LEN", 12.0
        ):
            self.assertEqual(
                w_custom._resolve_adaptive_draft_block_size(
                    batch=batch_ok, bs=64, block_size=16
                ),
                16,
            )

    def test_admission_rejects_nongreedy_for_compact_and_cap_accept(self):
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.dflash_utils import validate_dflash_request
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        greedy_req = SimpleNamespace(
            return_hidden_states=False,
            sampling_params=SamplingParams(temperature=0.0),
        )
        nongreedy_req = SimpleNamespace(
            return_hidden_states=False,
            sampling_params=SamplingParams(temperature=0.8, top_p=0.9, top_k=40),
        )

        w_host = DFlashWorkerV2.__new__(DFlashWorkerV2)
        w_host._hosts_draft = True
        w_host._verify_planner = object()
        w_host.selector = object()
        w_host._selector_sampling_enabled = False

        w_pp_no_draft = DFlashWorkerV2.__new__(DFlashWorkerV2)
        w_pp_no_draft._hosts_draft = False

        with (
            mock.patch("sglang.srt.speculative.dflash_worker_v2._is_npu", True),
            mock.patch(
                "sglang.srt.speculative.dflash_worker_v2._npu_selector_sampling_available",
                return_value=False,
            ),
        ):
            for mode, expect_greedy_only in (
                ("static", False),
                ("compact", True),
                ("cap-accept", True),
            ):
                with envs.SGLANG_RAGGED_VERIFY_MODE.override(mode):
                    self.assertEqual(
                        w_host.requires_greedy_sampling, expect_greedy_only
                    )
                    self.assertEqual(
                        w_pp_no_draft.requires_greedy_sampling, expect_greedy_only
                    )
                    with mock.patch(
                        "sglang.srt.speculative.dflash_utils.get_schedule",
                        return_value=SimpleNamespace(launches_before_result=False),
                    ):
                        self.assertIsNone(
                            validate_dflash_request(
                                greedy_req,
                                bound_runtime=False,
                                greedy_only=w_host.requires_greedy_sampling,
                            )
                        )
                        err = validate_dflash_request(
                            nongreedy_req,
                            bound_runtime=False,
                            greedy_only=w_host.requires_greedy_sampling,
                        )
                        if expect_greedy_only:
                            self.assertIsNotNone(err)
                            self.assertIn("greedy", err.lower())
                        else:
                            self.assertIsNone(err)

        w_host._selector_sampling_enabled = True
        with (
            mock.patch("sglang.srt.speculative.dflash_worker_v2._is_npu", True),
            mock.patch(
                "sglang.srt.speculative.dflash_worker_v2._npu_selector_sampling_available",
                return_value=True,
            ),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
        ):
            self.assertFalse(w_host.requires_greedy_sampling)
            self.assertFalse(w_pp_no_draft.requires_greedy_sampling)

    def test_draftless_pp_refresh_weight_copies_safe(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        w_no_draft = DFlashWorkerV2.__new__(DFlashWorkerV2)
        w_no_draft._hosts_draft = False
        fn = DFlashWorkerV2.refresh_weight_copies.__wrapped__
        with mock.patch("sglang.srt.speculative.dflash_worker_v2._is_npu", True):
            fn(w_no_draft)

    def test_compact_draft_window_exact_prefix_lengths(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        w = DFlashWorkerV2.__new__(DFlashWorkerV2)
        w.device = "cpu"
        w.draft_window_size = 64
        w._draft_compact_page_size = 16

        prefix_lens = torch.tensor([30, 100, 128], dtype=torch.int32)
        compact_prefix = w._compute_compact_draft_seq_lens(prefix_lens)
        self.assertEqual(compact_prefix.tolist(), [30, 68, 64])
        self.assertEqual((compact_prefix + 8).tolist(), [38, 76, 72])

    def test_compact_aux_append_projects_for_both_graph_and_eager(self):
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        fn = DFlashWorkerV2._append_target_hidden_decode_compact.__wrapped__
        for can_run_graph in (True, False):
            with self.subTest(can_run_graph=can_run_graph):
                w = DFlashWorkerV2.__new__(DFlashWorkerV2)
                projected_calls = []
                fallback_calls = []
                loaded_batches = []
                replayed = []

                class _FakeDraftModel:
                    fc_tp_columns = (0, 8)

                    def project_target_hidden(self, h):
                        projected_calls.append(h.shape)
                        return h[:, :8]

                class _FakeGraph:
                    def replay(self):
                        replayed.append(True)

                class _FakeAuxRunner:
                    def can_run_compact_graph(self, h):
                        return can_run_graph and h.shape[-1] == 8

                    def load_compact_batch(self, **kw):
                        loaded_batches.append(kw["target_hidden"].shape)
                        return _FakeGraph()

                w.draft_model = _FakeDraftModel()
                w.draft_parallel_layout = SimpleNamespace(
                    attn_tp_group=None, tp_group=None, pp_group=None
                )
                w._aux_graph_runner = _FakeAuxRunner()
                w._aux_overlap = False
                w._append_target_hidden_to_draft_kv_by_loc = (
                    lambda **kw: fallback_calls.append(kw)
                )

                with mock.patch(
                    "sglang.srt.speculative.dflash_worker_v2.draft_tp_context",
                    return_value=mock.MagicMock(
                        __enter__=lambda s: None, __exit__=lambda *a: False
                    ),
                ):
                    fn(
                        w,
                        target_hidden=torch.zeros(4, 16),
                        cache_loc=torch.arange(4),
                        positions=torch.arange(4),
                    )
                self.assertEqual(projected_calls, [torch.Size([4, 16])])
                if can_run_graph:
                    self.assertEqual(loaded_batches, [torch.Size([4, 8])])
                    self.assertEqual(replayed, [True])
                    self.assertEqual(fallback_calls, [])
                else:
                    self.assertEqual(len(fallback_calls), 1)
                    self.assertTrue(fallback_calls[0]["projected"])
                    self.assertEqual(
                        fallback_calls[0]["target_hidden"].shape, torch.Size([4, 8])
                    )

    def test_static_verify_env_defaults_and_forced_budget(self):
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            DSparkVerifyPlanner,
        )
        from sglang.srt.speculative.ragged_verify import (
            npu_adaptive_draft_width_enabled,
            npu_static_verify_max_bs,
        )

        self.assertEqual(envs.SGLANG_NPU_DFLASH_STATIC_VERIFY_MAX_BS.default, 0)
        with (
            mock.patch("sglang.srt.utils.is_npu", return_value=True),
            envs.SGLANG_RAGGED_VERIFY_MODE.override("compact"),
            envs.SGLANG_NPU_DFLASH_ADAPTIVE_DRAFT_WIDTH.override(False),
            envs.SGLANG_NPU_DFLASH_STATIC_VERIFY_MAX_BS.override(-5),
        ):
            self.assertFalse(npu_adaptive_draft_width_enabled(16))
            self.assertEqual(npu_static_verify_max_bs(), 0)

        planner = DSparkVerifyPlanner.__new__(DSparkVerifyPlanner)
        planner._is_verify_all = True
        planner._budget_planner = SimpleNamespace(forced_budget_frac=0.5)
        self.assertTrue(planner.has_forced_budget)
        self.assertFalse(planner.is_verify_all)
        planner._budget_planner.forced_budget_frac = None
        self.assertFalse(planner.has_forced_budget)
        self.assertTrue(planner.is_verify_all)

    @unittest.skipUnless(_IS_NPU, "Requires Ascend NPU")
    def test_npu_schedule_verify_lens_deterministic_ties(self):
        from sglang.kernels.ops.speculative.dspark import dspark_schedule as sched
        from sglang.kernels.ops.speculative.dspark.dspark_schedule import (
            ScheduleVerifyLensTopk,
        )
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            DSparkScheduleConfig,
        )

        cfg = DSparkScheduleConfig(gamma=8, min_verify_len=1)
        cases = [
            torch.full((6, 8), 0.5, dtype=torch.float32),
            torch.ones((6, 8), dtype=torch.float32),
            torch.zeros((6, 8), dtype=torch.float32),
            torch.tensor(
                [
                    [0.9, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1],
                    [0.9, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1],
                    [0.8, 0.8, 0.5, 0.5, 0.2, 0.1, 0.1, 0.1],
                    [0.9, 0.5, 0.5, 0.5, 0.2, 0.2, 0.1, 0.1],
                ],
                dtype=torch.float32,
            ),
        ]
        for conf in cases:
            for budget in (0, 1, 3, 7, 15, 48):
                ref = sched.schedule_verify_lens_topk(
                    confidence=conf, budget=budget, cfg=cfg
                )
                got = ScheduleVerifyLensTopk.execute(
                    confidence=conf.to("npu"), budget=budget, cfg=cfg
                ).cpu()
                torch.testing.assert_close(got, ref, rtol=0, atol=0)

    def test_aux_static_graph_pruning_under_compact_verify(self):
        """Under NPU compact verify, static full-block aux graphs are capped at
        max(static_verify_max_bs, 8) so 12-bucket capture stays within STARS 2.0 slots."""
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

        captured_kwargs = {}

        class _DummyAuxRunner:
            def __init__(self, append, **kwargs):
                captured_kwargs.update(kwargs)
                self.capture_bs = kwargs["capture_bs"]
                self.block_size = kwargs["block_size"]
                self.capture_compact_tokens = kwargs.get("capture_compact_tokens", ())

            def capture(self):
                pass

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker.block_size = 16
        worker.device = "cpu"
        worker.corrector = None
        worker._batched_small_copy = None
        worker._aux_graph_runner = None
        worker._verify_planner = SimpleNamespace(is_compact_mode=True)
        worker.draft_model = SimpleNamespace(
            fc_tp_columns=None, target_hidden_width=6656
        )
        worker._draft_writes_window_kv = lambda: False

        fake_target_worker = SimpleNamespace(
            model_runner=SimpleNamespace(
                decode_cuda_graph_capture_bs=[
                    1, 2, 4, 8, 12, 16, 20, 24, 32, 40, 48, 64
                ],
                max_running_requests=64,
                dtype=torch.bfloat16,
            )
        )

        with (
            mock.patch.object(
                DFlashWorkerV2,
                "target_worker",
                new_callable=mock.PropertyMock,
                return_value=fake_target_worker,
            ),
            mock.patch("sglang.srt.speculative.dflash_worker_v2._is_npu", True),
            mock.patch(
                "sglang.srt.speculative.dspark_components.dspark_planner."
                "ragged_capture_num_tokens",
                return_value=[16, 32, 64, 128, 192, 256, 320, 384, 512, 640, 768, 1024],
            ),
            mock.patch(
                "sglang.srt.speculative.dflash_worker_v2.DFlashAuxGraphRunner",
                _DummyAuxRunner,
            ),
            envs.SGLANG_NPU_DFLASH_STATIC_VERIFY_MAX_BS.override(8),
        ):
            DFlashWorkerV2._init_aux_graph_runner.__wrapped__(worker)

        self.assertEqual(captured_kwargs["capture_bs"], [1, 2, 4, 8])
        self.assertEqual(len(captured_kwargs["capture_compact_tokens"]), 12)

    @unittest.skipUnless(_IS_NPU, "Requires Ascend NPU")
    def test_npu_selector_sampling_accept_adaptive_width_and_buffer_reuse(self):
        """NPU selector sampling accepts mixed greedy + non-greedy batches across
        both full block=16 and narrowed adaptive block=10 without tail-padding bias."""
        from sglang.srt.layers import sampling_renorm
        from sglang.srt.speculative.dflash_worker_v2 import (
            DFlashWorkerV2,
            _npu_selector_sampling_available,
        )

        if not _npu_selector_sampling_available():
            self.skipTest("sgl_kernel_npu chain_speculative_sampling unavailable")

        device = torch.device("npu")
        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker._draft_probs_buf = None
        worker._block_verification = False
        worker._split_accept_group = None

        vocab = 4096
        block = 16
        bs = 2
        torch.manual_seed(7)

        for active_gamma, cutoff_vals in ((9, [10, 8]), (15, [16, 12])):
            logits = torch.randn((bs * block, vocab), dtype=torch.float32, device=device)
            logits_3d = logits.view(bs, block, vocab)
            greedy_targets = torch.randint(
                0, vocab, (block,), dtype=torch.int64, device=device
            )
            for j in range(block):
                logits_3d[0, j, greedy_targets[j]] = 25.0

            cands = torch.zeros((bs, block), dtype=torch.int64, device=device)
            cands[:, 0] = 1
            cands[0, 1 : active_gamma + 1] = greedy_targets[:active_gamma]
            top16 = logits_3d[1, :active_gamma].topk(16, dim=-1).indices
            cands[1, 1 : active_gamma + 1] = top16[:, 0]

            cand_ids = torch.zeros((bs, active_gamma, 16), dtype=torch.int64, device=device)
            q_rows = torch.zeros((bs, active_gamma, 16), dtype=torch.float32, device=device)
            cand_ids[0, :, 0] = cands[0, 1 : active_gamma + 1]
            q_rows[0, :, 0] = 1.0
            cand_ids[1] = top16
            q_rows[1] = torch.softmax(
                logits_3d[1, :active_gamma].gather(-1, top16), dim=-1
            )

            sinfo = SimpleNamespace(
                temperatures=torch.tensor([[1.0], [0.8]], dtype=torch.float32, device=device),
                top_ks=torch.tensor([1, 64], dtype=torch.int32, device=device),
                top_ps=torch.tensor([1.0, 0.95], dtype=torch.float32, device=device),
                min_ps=torch.zeros((bs,), dtype=torch.float32, device=device),
                sampling_seeds=None,
                request_filtered_rows=None,
                facts=SimpleNamespace(
                    need_top_k=True,
                    need_top_p=True,
                    need_min_p=False,
                    truncates=True,
                    all_greedy=False,
                    seeded=False,
                ),
            )
            dinput = SimpleNamespace(max_top_k=64, uniform_top_k_value=None)
            cutoff = torch.tensor(cutoff_vals, dtype=torch.int32, device=device)

            with mock.patch.object(
                sampling_renorm, "renorm_deterministic", return_value=False
            ):
                num_corr, bonus, trim = worker._selector_sampling_accept(
                    candidates=cands,
                    next_token_logits=logits,
                    candidate_ids=cand_ids,
                    q_rows=q_rows,
                    sampling_info=sinfo,
                    draft_input=dinput,
                    cutoff_verify_lens=cutoff,
                )
            torch.npu.synchronize()
            self.assertEqual(int(num_corr[0].item()), active_gamma)
            self.assertEqual(
                int(bonus[0].item()), int(greedy_targets[active_gamma].item())
            )
            self.assertLessEqual(int(num_corr[1].item()), cutoff_vals[1] - 1)
            self.assertEqual(float(worker._draft_probs_buf.abs().max().item()), 0.0)

    def test_eager_selector_fallback_narrowed_draft_block_size(self):
        """When adaptive draft width narrows draft_block_size < self.block_size
        and graph replay is unavailable, eager draft forward and
        _propose_selector_block must carry the active width with zero shape
        mismatch and pad acceptance estimator tensors to self.block_size - 1."""
        from sglang.srt.layers.logits_processor import LogitsProcessorOutput
        from sglang.srt.speculative import dflash_worker_v2 as mod
        from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
        from sglang.srt.speculative.online_acceptance_estimator import (
            OnlineAcceptanceEstimator,
        )

        bs, full_block, narrow_block, hidden_dim, top_k = 3, 16, 10, 8, 4
        mask_id = 999
        torch.manual_seed(11)

        class _FakeSelector:
            def __init__(self):
                self.top_k = top_k

            def build_lattice(
                self, *, candidate_ids, unary_logits, hidden_states, anchor_token_ids
            ):
                b, n_pred, k = candidate_ids.shape
                assert hidden_states.shape == (b, n_pred, hidden_dim)
                assert anchor_token_ids.shape == (b,)
                return unary_logits.unsqueeze(2).expand(b, n_pred, k, k).clone()

            def sample_path(
                self,
                *,
                candidate_ids,
                scores,
                uniforms,
                temperatures,
                greedy_mask,
            ):
                b, n_pred, k = candidate_ids.shape
                assert uniforms.shape == (b, n_pred)
                tokens = candidate_ids[:, :, 0].clone()
                q_rows = torch.softmax(scores[:, :, 0, :].float(), dim=-1)
                return tokens, q_rows

        class _FakeDraftModel:
            def __init__(self):
                self.block_size = full_block
                self.shift_label = False
                self.lm_head = object()
                self.candidate_selector = _FakeSelector()

            def set_block_size(self, width: int):
                self.block_size = int(width)

            def compute_candidates(self, flat_hidden: torch.Tensor):
                n = flat_hidden.shape[0]
                cand_ids = (
                    torch.arange(top_k, dtype=torch.int64).unsqueeze(0).expand(n, top_k)
                    + 10
                ).contiguous()
                logits = torch.linspace(2.0, 0.5, top_k).unsqueeze(0).expand(n, top_k)
                return cand_ids, logits.contiguous()

        estimator = OnlineAcceptanceEstimator(
            num_positions=full_block - 1,
            device=torch.device("cpu"),
            log_rank=False,
        )

        # 1) Direct _propose_selector_block contract with narrowed draft_block_size.
        for all_greedy in (True, False):
            with self.subTest(all_greedy=all_greedy):
                draft_model = _FakeDraftModel()
                worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
                worker.block_size = full_block
                worker.draft_model = draft_model
                worker.selector = draft_model.candidate_selector
                worker._fused_select = None
                worker._selector_sampling_enabled = True
                worker._selector_sample = None
                worker._acceptance_estimator = estimator
                worker._draft_feature = None
                worker._draft_confidence = None

                sinfo = SimpleNamespace(
                    temperatures=torch.full((bs, 1), 0.8, dtype=torch.float32),
                    top_ks=torch.full(
                        (bs,), 1 if all_greedy else 32, dtype=torch.int32
                    ),
                    facts=SimpleNamespace(all_greedy=all_greedy),
                )
                narrow_hidden = torch.randn(bs * narrow_block, hidden_dim)
                draft_next = worker._propose_selector_block(
                    draft_logits_output=LogitsProcessorOutput(
                        next_token_logits=None, hidden_states=narrow_hidden
                    ),
                    bs=bs,
                    lm_head=draft_model.lm_head,
                    anchor_token_ids=torch.arange(bs, dtype=torch.int64) + 1,
                    sampling_info=sinfo,
                    draft_block_size=narrow_block,
                )
                self.assertEqual(draft_next.shape, (bs, narrow_block - 1))
                self.assertEqual(worker._draft_feature.shape, (bs, full_block - 1))
                self.assertEqual(worker._draft_confidence.shape, (bs, full_block - 1))
                self.assertTrue(
                    torch.equal(
                        worker._draft_feature[:, narrow_block - 1 :],
                        torch.zeros(bs, full_block - narrow_block),
                    )
                )
                self.assertTrue(
                    torch.equal(
                        worker._draft_confidence[:, narrow_block - 1 :],
                        torch.zeros(bs, full_block - narrow_block),
                    )
                )
                if all_greedy:
                    self.assertIsNone(worker._selector_sample)
                else:
                    cand_ids, q_rows = worker._selector_sample
                    self.assertEqual(cand_ids.shape, (bs, narrow_block - 1, top_k))
                    self.assertEqual(q_rows.shape, (bs, narrow_block - 1, top_k))
                # Acceptance estimator observe() accepts the zero-padded features cleanly.
                estimator.observe(
                    features=worker._draft_feature,
                    num_correct_drafts=torch.tensor([2, 0, 5], dtype=torch.int32),
                    num_graded_drafts=torch.full(
                        (bs,), narrow_block - 1, dtype=torch.int32
                    ),
                )

        # 2) End-to-end narrowed eager fallback in forward_batch_generation up to bind_verify.
        class _StopAfterDraft(Exception):
            pass

        observed_in_forward = {}
        captured_draft_tokens = {}
        draft_model = _FakeDraftModel()
        draft_attn_backend = SimpleNamespace(speculative_num_draft_tokens=full_block)

        def _fake_draft_forward(fb):
            observed_in_forward["model_block_size"] = draft_model.block_size
            observed_in_forward["attn_draft_tokens"] = (
                draft_attn_backend.speculative_num_draft_tokens
            )
            observed_in_forward["input_ids_len"] = int(fb.input_ids.numel())
            observed_in_forward["input_embeds_shape"] = tuple(fb.input_embeds.shape)
            return SimpleNamespace(
                can_run_graph=False,
                logits_output=LogitsProcessorOutput(
                    next_token_logits=None,
                    hidden_states=torch.randn(bs * narrow_block, hidden_dim),
                ),
            )

        class _FakePlan:
            def bind(self, fb, translator, cols=None):
                observed_in_forward["bound_cols"] = cols
                fb.out_cache_loc = torch.arange(bs * narrow_block, dtype=torch.int64)

        class _FakeRunnerIds:
            def plan(self, **kwargs):
                return _FakePlan()

        class _FakeSamplingPipeline:
            def bind_verify(self, batch, verify_rows):
                captured_draft_tokens["tokens"] = verify_rows.draft_tokens.clone()
                raise _StopAfterDraft()

        fake_embed = torch.nn.Embedding(1024, hidden_dim)
        fake_lm_head = SimpleNamespace(weight=torch.zeros(1024, hidden_dim))
        fake_target_runner = SimpleNamespace(
            model=SimpleNamespace(
                embed_tokens=fake_embed,
                lm_head=fake_lm_head,
                get_input_embeddings=lambda: fake_embed,
            ),
            req_to_token_pool=SimpleNamespace(
                req_to_token=torch.arange(4 * 64, dtype=torch.int32).view(4, 64)
            ),
            runner_ids=_FakeRunnerIds(),
            sampling_pipeline=_FakeSamplingPipeline(),
        )

        worker = DFlashWorkerV2.__new__(DFlashWorkerV2)
        worker._hosts_draft = True
        worker._megakernel_dflash_runtime = None
        worker._validate_phase1_sampling_support = lambda _batch: None
        worker.device = "cpu"
        worker.block_size = full_block
        worker._mask_token_id = mask_id
        worker._info_dumper = SimpleNamespace(begin_step=lambda: None)
        worker._target_worker = SimpleNamespace(model_runner=fake_target_runner)
        worker.model_runner = fake_target_runner
        worker.draft_model = draft_model
        worker.selector = draft_model.candidate_selector
        worker.corrector = None
        worker.lilicorr = None
        worker._is_domino = False
        worker._corrector_sampling_enabled = False
        worker._fused_select = None
        worker._selector_sampling_enabled = True
        worker._acceptance_estimator = estimator
        worker._sampling_lm_head = fake_lm_head
        worker._use_triton_prepare_block = False
        worker._block_pos_offsets = torch.arange(full_block, dtype=torch.int64).view(
            1, full_block
        )
        worker._draft_block_ids_buf = torch.empty((bs, full_block), dtype=torch.int64)
        worker._draft_block_positions_buf = torch.empty(
            (bs, full_block), dtype=torch.int64
        )
        worker._draft_block_tokens_buf = torch.empty(
            (bs, full_block), dtype=torch.int64
        )
        worker._draft_verify_out_cache_loc_buf = torch.empty(
            (bs, full_block), dtype=torch.int64
        )
        worker._draft_block_end_buf = torch.empty((bs,), dtype=torch.int64)
        worker._draft_seq_lens_cpu_buf = torch.empty((bs,), dtype=torch.int32)
        worker._ensure_draft_block_buffers = lambda _bs: None
        worker._fill_draft_block = lambda _batch, _ids: None
        worker._resolve_adaptive_draft_block_size = lambda **kw: narrow_block
        worker._draft_block_spec_infos = {}
        worker._draft_block_spec_info = None
        worker._full_embed_gpu = None
        worker._noise_embed_scale = 1.0
        worker._condition_draft_embeds = lambda x: x
        worker.use_compact_draft_cache = False
        worker.draft_kv_ring = None
        worker._draft_sampler = SimpleNamespace(prepare_step=lambda **kw: None)
        worker._join_aux = lambda: None
        worker._batched_small_copy = None
        worker.draft_parallel_layout = SimpleNamespace(
            attn_tp_group=None, tp_group=None, pp_group=None
        )
        worker.draft_model_runner = SimpleNamespace(
            runner_ids=_FakeRunnerIds(),
            attn_backend=draft_attn_backend,
            forward=_fake_draft_forward,
        )

        class _SeqLens(torch.Tensor):
            def record_stream(self, _stream):
                return None

        draft_input = mod.DFlashDraftInputV2.__new__(mod.DFlashDraftInputV2)
        draft_input.bonus_tokens = torch.tensor([1, 2, 3], dtype=torch.int64)
        draft_input.nxt_kv_lens_cpu = None
        draft_input.nxt_kv_lens_sum = 0

        seq_lens = torch.tensor([4, 6, 8], dtype=torch.int64).as_subclass(_SeqLens)
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(
                is_extend=lambda: False, is_idle=lambda: False
            ),
            is_extend_in_batch=False,
            spec_info=draft_input,
            seq_lens=seq_lens,
            seq_lens_cpu=torch.tensor([4, 6, 8], dtype=torch.int32),
            req_pool_indices=torch.tensor([0, 1, 2], dtype=torch.int64),
            can_run_decode_cuda_graph=True,
            sampling_info=SimpleNamespace(
                temperatures=torch.full((bs, 1), 0.7, dtype=torch.float32),
                top_ks=torch.full((bs,), 16, dtype=torch.int32),
                facts=SimpleNamespace(all_greedy=False, watermark=False),
            ),
            reqs=[],
        )

        with (
            mock.patch.object(
                mod.torch,
                "get_device_module",
                return_value=SimpleNamespace(current_stream=lambda: None),
            ),
            mock.patch.object(
                mod,
                "assign_extend_cache_locs_func",
                return_value=torch.arange(bs * full_block, dtype=torch.int64),
            ),
            mock.patch.object(
                mod,
                "draft_tp_context",
                return_value=mock.MagicMock(
                    __enter__=lambda s: None, __exit__=lambda *a: False
                ),
            ),
            mock.patch.object(mod, "enable_num_token_non_padded", return_value=False),
        ):
            with self.assertRaises(_StopAfterDraft):
                DFlashWorkerV2.forward_batch_generation(worker, batch)

        self.assertEqual(observed_in_forward["model_block_size"], narrow_block)
        self.assertEqual(observed_in_forward["attn_draft_tokens"], narrow_block)
        self.assertEqual(observed_in_forward["input_ids_len"], bs * narrow_block)
        self.assertEqual(
            observed_in_forward["input_embeds_shape"], (bs * narrow_block, hidden_dim)
        )
        self.assertEqual(observed_in_forward["bound_cols"], slice(0, narrow_block))
        # Restored cleanly after forward_batch_generation exits.
        self.assertEqual(draft_model.block_size, full_block)
        self.assertEqual(draft_attn_backend.speculative_num_draft_tokens, full_block)
        tokens = captured_draft_tokens["tokens"]
        self.assertEqual(tokens.shape, (bs, full_block))
        self.assertEqual(tokens[:, 0].tolist(), [1, 2, 3])
        self.assertTrue(
            torch.equal(
                tokens[:, narrow_block:],
                torch.full((bs, full_block - narrow_block), mask_id, dtype=torch.int64),
            )
        )
        self.assertEqual(worker._draft_feature.shape, (bs, full_block - 1))
        self.assertEqual(worker._draft_confidence.shape, (bs, full_block - 1))
        self.assertEqual(
            worker._selector_sample[0].shape, (bs, narrow_block - 1, top_k)
        )

    def test_schedule_verify_lens_delegates_npu_to_sgl_kernel_npu(self):
        """ScheduleVerifyLensTopk delegates NPU execution directly to
        sgl_kernel_npu without duplicating a second NPU implementation."""
        import sys

        from sglang.kernels.ops.speculative.dspark import dspark_schedule as sched
        from sglang.srt.speculative.dspark_components.dspark_planner import (
            DSparkScheduleConfig,
        )

        self.assertFalse(hasattr(sched, "_schedule_verify_lens_topk_npu"))
        called = {}
        expected = torch.tensor([3, 2], dtype=torch.int32)

        def _fake_npu_kernel(*, confidence, budget, cfg):
            called["shape"] = tuple(confidence.shape)
            called["budget"] = budget
            called["cfg"] = cfg
            return expected

        fake_sample_mod = SimpleNamespace(
            schedule_verify_lens_topk_triton=_fake_npu_kernel
        )
        fake_ops_mod = SimpleNamespace(sample=fake_sample_mod)
        fake_pkg = SimpleNamespace(operators=fake_ops_mod)
        cfg = DSparkScheduleConfig(gamma=6, min_verify_len=1)
        conf = torch.ones((2, 6), dtype=torch.float32)

        with (
            mock.patch.object(sched, "_is_npu", True),
            mock.patch.dict(
                sys.modules,
                {
                    "sgl_kernel_npu": fake_pkg,
                    "sgl_kernel_npu.operators": fake_ops_mod,
                    "sgl_kernel_npu.operators.sample": fake_sample_mod,
                },
            ),
        ):
            got = sched.ScheduleVerifyLensTopk.triton(
                confidence=conf, budget=3, cfg=cfg
            )
        self.assertTrue(torch.equal(got, expected))
        self.assertEqual(called["shape"], (2, 6))
        self.assertEqual(called["budget"], 3)
        self.assertIs(called["cfg"], cfg)


if __name__ == "__main__":
    unittest.main()
