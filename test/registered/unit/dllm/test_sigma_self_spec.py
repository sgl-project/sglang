import unittest
from array import array
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.srt.dllm.algorithm import get_algorithm_cls
from sglang.srt.dllm.algorithm.sigma_self_spec import SigmaSelfSpec, accept_sigma_drafts
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.mixin.req import DllmReqPhase, ReqDllmMixin
from sglang.srt.dllm.mixin.scheduler import SchedulerDllmMixin
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.sampling.sampling_params import SamplingParams
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class TestSigmaSelfSpec(CustomTestCase):
    def test_algorithm_config_validates_mode_and_shared_keys(self):
        SigmaSelfSpec.validate_algorithm_config(
            {
                "block_size": 32,
                "capture_input_preparation": False,
                "verify_cuda_graphs": True,
                "radix_prefix_reuse": False,
            }
        )
        for options, message in (
            ({"sampler": "ddpm"}, "sampler"),
            ({"block_size": 16}, "block_size"),
            ({"capture_input_preparation": "false"}, "capture_input_preparation"),
            ({"radix_prefix_reuse": True}, "radix_prefix_reuse"),
        ):
            with (
                self.subTest(options=options),
                self.assertRaisesRegex(ValueError, message),
            ):
                SigmaSelfSpec.validate_algorithm_config(options)

    def test_graph_config_rejects_non_booleans_and_unbounded_cache(self):
        for options in (
            {"draft_cuda_graphs": 1},
            {"verify_cuda_graphs": "true"},
            {"graph_cache_limit": 0},
            {"graph_cache_limit": 33},
        ):
            with self.subTest(options=options), self.assertRaises(ValueError):
                SigmaSelfSpec.validate_algorithm_config(options)

    def test_registry_and_greedy_request(self):
        self.assertIs(get_algorithm_cls("SigmaSelfSpec"), SigmaSelfSpec)
        req = SimpleNamespace(
            sampling_params=SamplingParams(temperature=0),
            origin_input_ids=[1],
            input_embeds=None,
            positional_embed_overrides=None,
            bidir_prefix_len=-1,
            return_hidden_states=False,
            return_logprob=False,
            return_sampling_mask=False,
            custom_logit_processor=None,
        )
        self.assertIsNone(SigmaSelfSpec.validate_request(req))
        req.sampling_params = SamplingParams(temperature=1)
        self.assertIn("requires greedy", SigmaSelfSpec.validate_request(req))

    def test_accepts_only_the_leading_run_and_always_returns_an_ar_token(self):
        expected = torch.arange(33).repeat(33, 1)
        drafts = expected[:, :-1].clone()
        drafts[torch.arange(32), torch.arange(32)] = 99
        tokens, lengths = accept_sigma_drafts(drafts, expected[:, 0], expected[:, 1:])

        self.assertEqual(lengths, list(range(33)))
        self.assertEqual(
            [row.tolist() for row in tokens], [list(range(i)) for i in range(1, 34)]
        )

    def test_commit_keeps_only_verified_kv_within_the_visible_output(self):
        for budget, stopped, kv_end in ((8, 4, 9), (2, 2, 8), (8, 2, 8)):
            with self.subTest(budget=budget, stopped=stopped):
                req = SimpleNamespace(
                    dllm_block_offset=7,
                    dllm_algo_state=object(),
                    sampling_params=SimpleNamespace(max_new_tokens=budget),
                    output_ids=array("q", [5]),
                    output_ids_through_stop=array("q", [5, 10, 11, 99][:stopped]),
                    full_untruncated_fill_ids=array("q", [1] * 6 + [5] + [0] * 32),
                    update_finish_state=Mock(),
                    finished=lambda: stopped < 4,
                )
                scheduler = SimpleNamespace(
                    dllm_config=SimpleNamespace(fuse_bonus_draft=True),
                    model_config=SimpleNamespace(context_len=128),
                    metrics_reporter=SimpleNamespace(num_generated_tokens=0),
                    _trim_dllm_kv=Mock(),
                    _finish_dllm_request_if_needed=Mock(),
                )
                release = []
                SchedulerDllmMixin._commit_verified_dllm_tokens(
                    scheduler, req, [10, 11, 99], 2, release
                )
                self.assertEqual(len(req.output_ids), stopped)
                self.assertEqual(req.output_ids, req.output_ids_through_stop)
                self.assertEqual(
                    req.full_untruncated_fill_ids.tolist(),
                    [1] * 6 + req.output_ids.tolist(),
                )
                req.update_finish_state.assert_called_once_with(
                    new_accepted_len=min(budget - 1, 3)
                )
                self.assertEqual(
                    scheduler.metrics_reporter.num_generated_tokens, stopped - 1
                )
                self.assertIsNone(req.dllm_algo_state)
                self.assertEqual(req.dllm_bonus_pending, stopped == 4)
                scheduler._trim_dllm_kv.assert_called_once_with(req, kv_end)
                scheduler._finish_dllm_request_if_needed.assert_called_once_with(
                    req, release
                )

    def test_pending_bonus_is_admitted_as_decode_and_retract_clears_it(self):
        req = SimpleNamespace(
            dllm_incomplete_ids=[],
            dllm_config=SimpleNamespace(requires_separate_context_encoding=True),
            dllm_block_offset=65,
            prefix_len=64,
            dllm_bonus_pending=True,
            origin_input_ids=[1],
            output_ids=[2],
        )
        ReqDllmMixin.determine_dllm_phase(req)
        self.assertEqual(req.dllm_phase, DllmReqPhase.STAGING_DECODE)
        ReqDllmMixin.reset_dllm_progress(req)
        self.assertFalse(req.dllm_bonus_pending)
        self.assertIsNone(req.dllm_algo_state)
        self.assertEqual(req.dllm_phase, DllmReqPhase.INCOMING_PREFILL)

    def test_fused_verifier_skips_each_requests_bonus_slot(self):
        algorithm = SigmaSelfSpec(
            DllmConfig("SigmaSelfSpec", {}, 32, -1, 2, fuse_bonus_draft=True)
        )
        prefixes = [7, 18]
        positions = torch.cat([torch.arange(p, p + 33) for p in prefixes])
        slots = torch.arange(66)
        iteration_ids = Mock()
        batch = ForwardBatch(
            forward_mode=ForwardMode.DLLM_EXTEND,
            batch_size=2,
            input_ids=torch.zeros(66, dtype=torch.long),
            req_pool_indices=torch.arange(2),
            seq_lens=torch.tensor([40, 51]),
            seq_lens_sum=91,
            out_cache_loc=slots,
            iteration_ids=iteration_ids,
            positions=positions,
            extend_prefix_lens=torch.tensor(prefixes),
            extend_prefix_lens_cpu=prefixes,
            extend_seq_lens=torch.tensor([33, 33]),
            extend_seq_lens_cpu=[33, 33],
            rids=["short", "long"],
        )
        model = SimpleNamespace(
            config=SimpleNamespace(embed_dim=2),
            gamma_bounds=torch.tensor([0, 1]),
            prepare_latents=lambda z, *_: (z, None),
            embed_tokens=lambda ids: ids[..., None].expand(-1, -1, 2),
            readout=lambda hidden, *_args, **_kwargs: (hidden, None),
            ar_head=lambda hidden: hidden,
        )
        runner = SimpleNamespace(model=model, runner_ids=object())

        def forward(current):
            return SimpleNamespace(
                logits_output=SimpleNamespace(
                    hidden_states=torch.zeros(len(current.input_ids), 2)
                )
            )

        runner.forward = Mock(side_effect=forward)

        def bind(current, _reader, *, cols):
            current.out_cache_loc = slots.view(2, 33)[:, cols].reshape(-1)

        iteration_ids.bind.side_effect = bind
        with patch(
            "sglang.srt.model_executor.forward_batch_info.enable_num_token_non_padded",
            return_value=False,
        ):
            _, tokens, accepted, _, _ = algorithm.run(runner, batch)
        draft, verify = (call.args[0] for call in runner.forward.call_args_list)

        self.assertEqual(draft.bidir_blocks, [(8, 40), (19, 51)])
        self.assertIsNone(verify.bidir_blocks)
        self.assertEqual(verify.extend_prefix_lens_cpu, [8, 19])
        self.assertEqual(verify.extend_seq_lens_cpu, [32, 32])
        self.assertEqual(verify.extend_start_loc.tolist(), [0, 32])
        self.assertEqual(verify.extend_num_tokens, 64)
        self.assertEqual(verify.global_num_token_non_padded_cpu, 64)
        self.assertEqual(
            verify.positions.tolist(), list(range(8, 40)) + list(range(19, 51))
        )
        self.assertEqual(
            verify.out_cache_loc.tolist(), list(range(1, 33)) + list(range(34, 66))
        )
        self.assertEqual(accepted, [32, 32])
        self.assertEqual([len(row) for row in tokens], [33, 33])

    def test_decode_groups_alternate_and_fall_back_when_preferred_cannot_fit(self):
        ordinary = SimpleNamespace(dllm_bonus_pending=False)
        fused = SimpleNamespace(dllm_bonus_pending=True)
        adder = SimpleNamespace(can_run_list=[])
        batch = object()
        scheduler = SimpleNamespace(
            dllm_manager=SimpleNamespace(
                get_prefill_requests=lambda: [],
                get_decode_requests=lambda: [fused, ordinary],
            ),
            dllm_config=SimpleNamespace(fuse_bonus_draft=True),
            _last_dllm_bonus_pending=True,
            _process_batch_by_phase=Mock(),
        )

        def admit_group(adder, group, *_args, **_kwargs):
            if group == [fused] or can_fit_ordinary:
                adder.can_run_list.extend(group)

        scheduler._process_batch_by_phase.side_effect = admit_group
        for can_fit_ordinary, selected in (
            (False, fused),
            (True, ordinary),
            (True, fused),
        ):
            adder.can_run_list.clear()
            mode = SchedulerDllmMixin._process_dllm_batches(scheduler, adder, batch)
            self.assertIs(mode, ForwardMode.DLLM_EXTEND)
            self.assertEqual(adder.can_run_list, [selected])
            self.assertEqual(
                scheduler._last_dllm_bonus_pending, selected.dllm_bonus_pending
            )
        self.assertEqual(
            [
                entry.args[1]
                for entry in scheduler._process_batch_by_phase.call_args_list
            ],
            [[ordinary], [fused], [ordinary], [fused]],
        )


if __name__ == "__main__":
    unittest.main()
