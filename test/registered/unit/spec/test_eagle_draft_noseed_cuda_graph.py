"""Unit tests for opt-in seedless EAGLE draft CUDA graph support."""

import sys
import types
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.attention import dsa_backend
from sglang.srt.layers.attention.dsa_backend import (
    DeepseekSparseAttnMultiStepBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_context, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative import eagle_disaggregation
from sglang.srt.speculative import eagle_draft_cuda_graph_runner as draft_graph
from sglang.srt.speculative.eagle_disaggregation import (
    build_eagle_disagg_draft_input,
)
from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
    _GREEDY_VARIANT,
    _NO_DSA_SEED_VARIANT,
    EAGLEDraftCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_pd_batch(*, seeds, with_dsa_config=True):
    reqs = [
        SimpleNamespace(
            output_topk_p=[0.5],
            output_topk_index=[3],
            hidden_states_tensor=torch.ones(4, dtype=torch.float32),
            output_dsa_topk_indices=seed,
        )
        for seed in seeds
    ]
    hf_config = (
        SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            index_share_for_mtp_iteration=True,
            index_topk=3,
        )
        if with_dsa_config
        else SimpleNamespace()
    )
    return SimpleNamespace(
        reqs=reqs,
        device="cpu",
        model_config=SimpleNamespace(vocab_size=16, hf_config=hf_config),
    )


class TestEagleDraftNoSeedCudaGraph(CustomTestCase):
    def setUp(self):
        reset_context()
        self.addCleanup(reset_context)
        publish(ServerArgs(model_path="dummy"), role="tokenizer")

    def test_env_flag_defaults_off(self):
        self.assertFalse(envs.SGLANG_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.default)

    def test_disagg_draft_input_cuda_graph_compatible(self):
        last_tokens = torch.tensor([1, 2], dtype=torch.int64)
        spec = SimpleNamespace(
            speculative_eagle_topk=1,
            speculative_num_steps=5,
            enable_multi_layer_eagle=False,
            speculative_use_rejection_sampling=False,
        )
        neg_seeds = [
            torch.tensor([0, 1, -1], dtype=torch.int32),
            torch.tensor([-1, -1, -1], dtype=torch.int32),
        ]
        cases = (
            ("missing_seed_off", [None, None], True, False, False),
            ("missing_seed_on", [None, None], True, True, True),
            ("all_neg_seed_off", neg_seeds, True, False, False),
            ("all_neg_seed_on", neg_seeds, True, True, True),
            ("non_dsa_off", [None, None], False, False, True),
        )
        with (
            patch.object(eagle_disaggregation, "get_spec", return_value=spec),
            get_context().override_server_args(disable_overlap_schedule=True),
        ):
            for name, seeds, with_dsa, flag, expect_compat in cases:
                with self.subTest(case=name):
                    batch = _make_pd_batch(seeds=seeds, with_dsa_config=with_dsa)
                    with envs.SGLANG_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.override(flag):
                        out = build_eagle_disagg_draft_input(batch, last_tokens, None)
                    self.assertIsNone(out.dsa_topk_indices)
                    self.assertEqual(out.cuda_graph_compatible, expect_compat)

    def test_sampling_variant_matrix_and_bare_new_default(self):
        bare_runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
        bare_runner.buffers = SimpleNamespace(dsa_seed_topk=None)
        fb_minimal = SimpleNamespace(
            sampling_info=None, spec_info=SimpleNamespace(dsa_topk_indices=None)
        )
        with patch.object(
            draft_graph,
            "get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=False),
        ):
            self.assertIsNone(bare_runner._sampling_variant(fb_minimal))

        seed_buf = torch.zeros((4, 3), dtype=torch.int32)
        seed_in = torch.zeros((2, 3), dtype=torch.int32)
        greedy_noseed = f"{_GREEDY_VARIANT}_{_NO_DSA_SEED_VARIANT}"
        cases = (
            (False, True, False, False, False, None),
            (False, True, True, True, False, _GREEDY_VARIANT),
            (True, False, False, False, False, None),
            (True, False, True, True, False, _GREEDY_VARIANT),
            (True, True, False, False, True, None),
            (True, True, True, True, True, _GREEDY_VARIANT),
            (True, True, False, False, False, _NO_DSA_SEED_VARIANT),
            (True, True, True, False, False, _NO_DSA_SEED_VARIANT),
            (True, True, True, True, False, greedy_noseed),
        )
        for flag, has_buf, rejection, all_greedy, seed_present, expected in cases:
            with self.subTest(
                flag=flag,
                has_buf=has_buf,
                rejection=rejection,
                all_greedy=all_greedy,
                seed_present=seed_present,
            ):
                runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
                runner._draft_noseed_cuda_graph = flag
                runner.buffers = SimpleNamespace(
                    dsa_seed_topk=seed_buf if has_buf else None
                )
                fb = SimpleNamespace(
                    sampling_info=SimpleNamespace(
                        facts=SimpleNamespace(all_greedy=all_greedy)
                    ),
                    spec_info=SimpleNamespace(
                        dsa_topk_indices=seed_in if seed_present else None
                    ),
                )
                with patch.object(
                    draft_graph,
                    "get_spec",
                    return_value=SimpleNamespace(
                        speculative_use_rejection_sampling=rejection
                    ),
                ):
                    self.assertEqual(runner._sampling_variant(fb), expected)

    def test_execute_selects_no_dsa_seed_graph_key_with_padding(self):
        capture_bs, raw_bs, num_steps = 4, 2, 3
        recorded_keys = []

        runner = EAGLEDraftCudaGraphRunner.__new__(EAGLEDraftCudaGraphRunner)
        runner._draft_noseed_cuda_graph = True
        runner.deepep_adapter = SimpleNamespace(replay=lambda: None)
        runner.buffers = SimpleNamespace(
            seq_lens=torch.empty(capture_bs, dtype=torch.int32),
            out_cache_loc=torch.empty(capture_bs * num_steps, dtype=torch.int64),
            positions=torch.empty(capture_bs, dtype=torch.int64),
            rids_int=None,
            bootstrap_room_ids_int=None,
            topk_p=torch.empty(capture_bs, 1, dtype=torch.float32),
            topk_index=torch.empty(capture_bs, 1, dtype=torch.int64),
            draft_probs=None,
            hidden_states=torch.empty(capture_bs, 2, dtype=torch.float32),
            req_pool_indices=torch.empty(capture_bs, dtype=torch.int32),
            seq_lens_cpu=torch.empty(capture_bs, dtype=torch.int32),
            dsa_seed_topk=torch.ones(capture_bs, 3, dtype=torch.int32),
        )
        runner.capture_bs = [1, capture_bs]
        runner.captured_req_width = 1
        runner.speculative_num_steps = num_steps
        runner.seq_len_fill_value = 1
        runner.require_mlp_tp_gather = runner.require_gathered_buffer = False
        runner.draft_attn_backend = SimpleNamespace(
            init_forward_metadata_out_graph=lambda fb: None
        )
        runner.model_runner = SimpleNamespace(
            model_config=SimpleNamespace(vocab_size=8, model_is_mrope=False),
            device_timer=None,
        )
        runner._postprocess_output_to_raw_bs = lambda out, raw_bs: out
        runner._replay_graph = lambda key, fb: (
            recorded_keys.append(key) or (None, None, None, None)
        )

        seqlens = torch.tensor([10, 12], dtype=torch.int32)
        fb = SimpleNamespace(
            batch_size=raw_bs,
            seq_lens=seqlens,
            seq_lens_cpu=seqlens.clone(),
            seq_lens_sum=22,
            out_cache_loc=torch.arange(raw_bs * num_steps, dtype=torch.int64),
            positions=torch.arange(raw_bs, dtype=torch.int64),
            req_pool_indices=torch.arange(raw_bs, dtype=torch.int32),
            rids_int=None,
            bootstrap_room_ids_int=None,
            sampling_info=SimpleNamespace(facts=SimpleNamespace(all_greedy=True)),
            spec_info=SimpleNamespace(
                topk_p=torch.ones(raw_bs, 1, dtype=torch.float32),
                topk_index=torch.zeros(raw_bs, 1, dtype=torch.int64),
                draft_probs=None,
                hidden_states=torch.zeros(raw_bs, 2, dtype=torch.float32),
                dsa_topk_indices=None,
            ),
        )

        with patch.object(
            draft_graph,
            "get_spec",
            return_value=SimpleNamespace(speculative_use_rejection_sampling=True),
        ):
            runner.execute(fb)

        self.assertEqual(len(recorded_keys), 1)
        self.assertEqual(recorded_keys[0].size, capture_bs)
        self.assertEqual(
            recorded_keys[0].variant_label,
            f"{_GREEDY_VARIANT}_{_NO_DSA_SEED_VARIANT}",
        )
        self.assertEqual(fb.batch_size, raw_bs)
        self.assertEqual(fb.seq_lens_sum, 22)

    def test_multistep_dsa_fused_replay_refreshes_step0_metadata_only_when_no_seed(
        self,
    ):
        bs = 2
        seqlens = torch.tensor([17, 29], dtype=torch.int32)
        cu_zeros = torch.zeros(bs + 1, dtype=torch.int32)
        table_zeros = torch.zeros((bs, 4), dtype=torch.int32)
        bs_zeros = torch.zeros(bs, dtype=torch.int32)

        def _make_sub_backend():
            meta = SimpleNamespace(
                cache_seqlens_int32=seqlens.clone(),
                cu_seqlens_k=cu_zeros.clone(),
                page_table_1=table_zeros.clone(),
                dsa_cache_seqlens_int32=bs_zeros.clone(),
                dsa_cu_seqlens_k=cu_zeros.clone(),
                real_page_table=table_zeros.clone(),
                flashmla_metadata=None,
                paged_mqa_ctx_lens_2d=torch.zeros((bs, 1), dtype=torch.int32),
            )
            sub = MagicMock()
            sub.draft_decode_len = 0
            sub.experimental_kpool_metadata_fusion = False
            sub.decode_cuda_graph_metadata = {bs: meta}
            sub._dcp_local_ctx_lens.side_effect = lambda x: x
            return sub

        precomputed = SimpleNamespace(
            cache_seqlens=seqlens,
            cu_seqlens_k=cu_zeros,
            page_indices=table_zeros,
            dsa_cache_seqlens=bs_zeros,
            dsa_cu_seqlens_k=cu_zeros,
            real_page_table=table_zeros,
            flashmla_metadata=None,
            max_len=29,
            seqlens_expanded_size=bs,
        )
        fused_mod_name = "sglang.kernels.ops.attention.dsa.fused_metadata_copy"
        fake_fused_mod = types.ModuleType(fused_mod_name)
        fake_fused_mod.fused_metadata_copy_multi_cuda = MagicMock()

        for flag, cuda_avail, expected in (
            (False, False, False),
            (False, True, False),
            (True, False, False),
            (True, True, True),
        ):
            with self.subTest(init_flag=flag, cuda_avail=cuda_avail):
                with (
                    patch.object(dsa_backend, "is_cuda", return_value=cuda_avail),
                    patch.object(
                        dsa_backend,
                        "DeepseekSparseAttnBackend",
                        return_value=MagicMock(),
                    ),
                    envs.SGLANG_EAGLE_DRAFT_NOSEED_CUDA_GRAPH.override(flag),
                ):
                    initialized = DeepseekSparseAttnMultiStepBackend(
                        model_runner=SimpleNamespace(runner_ids=None),
                        topk=1,
                        speculative_num_steps=2,
                    )
                self.assertEqual(initialized._refresh_step0_without_seed, expected)

        for flag, seed_tensor, expect_refresh in (
            (False, None, False),
            (True, torch.zeros((bs, 3), dtype=torch.int32), False),
            (True, None, True),
        ):
            with self.subTest(flag=flag, has_seed=seed_tensor is not None):
                multi = DeepseekSparseAttnMultiStepBackend.__new__(
                    DeepseekSparseAttnMultiStepBackend
                )
                self.assertFalse(multi._refresh_step0_without_seed)
                multi._refresh_step0_without_seed = flag
                multi.speculative_num_steps = 5
                multi.attn_backends = [_make_sub_backend() for _ in range(4)]
                multi.attn_backends[
                    0
                ]._precompute_replay_metadata.return_value = precomputed

                fb = SimpleNamespace(
                    batch_size=bs,
                    req_pool_indices=torch.tensor([0, 1], dtype=torch.int32),
                    seq_lens=seqlens,
                    seq_lens_cpu=seqlens,
                    spec_info=SimpleNamespace(dsa_topk_indices=seed_tensor),
                )

                with patch.dict(sys.modules, {fused_mod_name: fake_fused_mod}):
                    multi._init_forward_metadata_replay(fb)

                for idx in range(3):
                    upd = multi.attn_backends[
                        idx
                    ]._update_kpool_metadata_from_precomputed
                    upd.assert_called_once()
                    self.assertEqual(upd.call_args.args[2], ForwardMode.DECODE)
                multi.attn_backends[
                    3
                ].init_forward_metadata_replay_cuda_graph_from_precomputed.assert_called_once()

                first = multi.attn_backends[0]
                meta0 = first.decode_cuda_graph_metadata[bs]
                if expect_refresh:
                    first._refresh_paged_mqa_schedule_metadata.assert_called_once()
                    first._refresh_topk_v2_plan.assert_called_once_with(meta0)
                    self.assertEqual(meta0.paged_mqa_ctx_lens_2d.tolist(), [[17], [29]])
                else:
                    first._refresh_paged_mqa_schedule_metadata.assert_not_called()
                    first._refresh_topk_v2_plan.assert_not_called()
                    self.assertEqual(meta0.paged_mqa_ctx_lens_2d.tolist(), [[0], [0]])


if __name__ == "__main__":
    unittest.main()
