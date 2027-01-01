import json
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import msgspec
import torch

from sglang.srt.arg_groups.model_override_base import resolving_view
from sglang.srt.arg_groups.serving_hook import handle_watermark_config
from sglang.srt.arg_groups.validation_hook import check_watermark_server_args
from sglang.srt.environ import envs
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL, SamplingParams
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.sampling.watermarking.config import load_watermark_config
from sglang.srt.sampling.watermarking.redaction import (
    redact_watermark_cli_args,
    redact_watermark_command_line,
    redact_watermark_secrets,
)
from sglang.srt.sampling.watermarking.synthid import adapter
from sglang.srt.sampling.watermarking.synthid.algorithm import SynthIDConfig
from sglang.srt.sampling.watermarking.synthid.watermark import SynthIDWatermark
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.synthid_utils import assert_synthid_state_equal, synthid_state
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_KEYS = [11, 22, 33]


def _resolve(watermark_config, **kwargs):
    args = ServerArgs(
        model_path="dummy",
        device="cuda",
        enable_watermark=True,
        watermark_algorithm=kwargs.pop("watermark_algorithm", "synthid"),
        watermark_config=json.dumps(watermark_config),
        **kwargs,
    )
    with patch.object(adapter, "is_cuda", return_value=True):
        handle_watermark_config(args)
        check_watermark_server_args(args)
    return resolving_view(args)


def _features(**kwargs):
    return SimpleNamespace(
        **{
            "enable_watermark": True,
            "watermark_default_enabled": False,
            "watermark_enforce_all": False,
            **kwargs,
        }
    )


def _request(watermark=None, top_k=TOP_K_ALL):
    return SimpleNamespace(
        sampling_params=SamplingParams(watermark=watermark, top_k=top_k)
    )


def _info(batch_size, *, top_ks=None, top_ps=None, min_ps=None, watermark=None):
    top_ks = torch.full((batch_size,), TOP_K_ALL) if top_ks is None else top_ks
    top_ps = torch.ones(batch_size) if top_ps is None else top_ps
    min_ps = torch.zeros(batch_size) if min_ps is None else min_ps
    return SamplingBatchInfo(
        temperatures=torch.linspace(0.6, 1.4, batch_size).view(-1, 1),
        top_ps=top_ps,
        top_ks=top_ks.to(torch.int32),
        min_ps=min_ps,
        facts=SamplingFacts(
            need_top_p=bool((top_ps < 1).any()),
            need_top_k=bool((top_ks != TOP_K_ALL).any()),
            need_min_p=bool((min_ps > 0).any()),
        ),
        vocab_size=16,
        watermark=watermark,
    )


def _watermarks(num_slots=8):
    config = SynthIDConfig(
        keys=(1, 2, 3), ngram_len=3, num_candidates=6, context_history_size=4
    )
    watermarks = []
    for _ in range(2):
        watermark = SynthIDWatermark(config, num_slots, "cpu")
        watermark.state.seed(torch.arange(num_slots), [[] for _ in range(num_slots)])
        watermark.state.commit(torch.arange(num_slots), torch.arange(num_slots) + 3)
        watermarks.append(watermark)
    return watermarks


def _top_k_top_p(top_ks, top_ps):
    """Each row's request top-k, then top-p, over its candidates, written out:
    walk the candidates by descending probability and keep one while fewer than
    top-k are kept and the mass kept before it is at most top-p."""

    def filter_probs(probs):
        kept = torch.zeros_like(probs)
        for row, (top_k, top_p) in enumerate(zip(top_ks, top_ps, strict=True)):
            mass = 0.0
            for rank, index in enumerate(probs[row].argsort(descending=True)):
                if rank >= top_k or mass > top_p:
                    break
                kept[row, index] = probs[row, index]
                mass += probs[row, index].item()
        return kept / kept.sum(dim=-1, keepdim=True)

    return filter_probs


def _rows(candidates):
    """The rows build_rows makes from the pool's gathered candidate field."""
    return adapter.build_rows(torch.tensor([[int(c) for c in candidates]]), candidates)


class TestSynthIDConfig(CustomTestCase):
    def test_file_fields_resolve_and_keys_are_redacted(self):
        cfg = _resolve({"keys": _KEYS, "ngram_len": 3, "num_candidates": 40})
        self.assertEqual(cfg.watermark_keys, _KEYS)
        config = adapter._synthid_config(cfg)
        self.assertEqual(config.keys, tuple(_KEYS))
        self.assertEqual((config.ngram_len, config.num_candidates), (3, 40))

        loaded = load_watermark_config(json.dumps({"keys": _KEYS}), algorithm="synthid")
        self.assertNotIn("11", repr(loaded))
        self.assertEqual(redact_watermark_secrets(loaded).keys, "<redacted>")
        self.assertEqual(
            redact_watermark_secrets({"watermark_keys": _KEYS}),
            {"watermark_keys": "<redacted>"},
        )

    def test_server_checks(self):
        eagle = {
            "speculative_algorithm": "EAGLE",
            "speculative_draft_model_path": "dummy",
            "speculative_eagle_topk": 1,
            "speculative_num_steps": 3,
            "speculative_num_draft_tokens": 4,
        }
        _resolve({"keys": _KEYS, "default_enabled": True}, **eagle)
        _resolve({"keys": _KEYS}, **eagle, speculative_use_rejection_sampling=True)
        refused = {
            "requires --speculative-eagle-topk 1": (
                {"keys": _KEYS},
                {**eagle, "speculative_eagle_topk": 2},
            ),
            "acceptance thresholds of 1": (
                {"keys": _KEYS},
                {**eagle, "speculative_accept_threshold_single": 0.5},
            ),
            r"\['key'\] are not supported with --watermark-algorithm synthid": (
                {"keys": _KEYS, "key": "abcd"},
                {},
            ),
            # Passed as server arguments instead of through the file.
            r"\['watermark_keys'\] are not supported with --watermark-algorithm gumbel": (
                {"key": "abcd"},
                {"watermark_algorithm": "gumbel", "watermark_keys": _KEYS},
            ),
        }
        for message, (config, kwargs) in refused.items():
            with self.subTest(message=message):
                with self.assertRaisesRegex(ValueError, message):
                    _resolve(config, **kwargs)

    def test_eagle_live_acceptance_threshold(self):
        from sglang.srt import runtime_context as rc
        from sglang.srt.managers.io_struct import SetInternalStateReq
        from sglang.srt.managers.scheduler_components import internal_state
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        self.addCleanup(rc.reset_context)
        args = ServerArgs(
            model_path="dummy", enable_watermark=True, watermark_algorithm="synthid"
        )
        rc.publish(args, role="test")
        scheduler = SimpleNamespace(spec_algorithm=SpeculativeAlgorithm.EAGLE)
        controller = internal_state.SchedulerInternalStateController(scheduler, False)
        req = SetInternalStateReq(server_args={"speculative_accept_threshold_acc": 0.5})
        self.assertFalse(controller.set_internal_state(req).updated)
        self.assertEqual(rc.get_spec().speculative_accept_threshold_acc, 1.0)


class TestSynthIDRequestPolicy(CustomTestCase):
    def test_rows_hold_enabled_sampling_rows(self):
        on, off = {"enabled": True}, {"enabled": False}
        requests = [_request(on), _request(off), _request(on, top_k=1), _request(on)]
        candidates, values = zip(
            *(adapter.pool_values(r, features=_features()) for r in requests)
        )
        self.assertEqual(candidates, (True, False, False, True))
        rows = adapter.build_rows(torch.tensor(values).T, list(candidates))
        self.assertEqual(rows.indices.tolist(), [0, 3])
        self.assertEqual(rows.candidates_host, [True, False, False, True])
        self.assertFalse(rows.all_on)


class TestSynthIDEngine(CustomTestCase):
    def test_prefill_seeds_completed_rows_and_masks_unfinished_chunks(self):
        def req(output_ids, *, done):
            return SimpleNamespace(output_ids=output_ids, extend_is_final=done)

        # Rows 0-2 prefill (row 1 is not watermarked, row 2 runs a non-final
        # chunk), rows 3-4 decode.
        reqs = [req([], done=True), req([5], done=True), req([7], done=False)]
        reqs += [req([9], done=True), req([1], done=True)]
        prefill = adapter.build_prefill(
            _rows([True, False, True, True, True]), reqs, 3, features=_features()
        )
        self.assertEqual(prefill.seed_rows.tolist(), [0])
        self.assertEqual(prefill.replay_token_ids, [[]])
        self.assertEqual(prefill.commit_rows.tolist(), [0, 3, 4])

    def test_chunked_prefill_state_equals_a_single_seed_from_the_prompt(self):
        """A chunked prefill, with a decode row beside it, leaves the state that
        seeding once from the whole prompt and committing the first token does,
        for a fresh request and for a retracted one replaying its outputs."""
        for output_ids in ([], [3, 5, 3]):
            with self.subTest(output_ids=output_ids):
                watermark, reference = _watermarks()
                engine = adapter.SynthIDEngine(watermark, allow_fused_sample=False)
                rows = _rows([True, True])
                prefilling = SimpleNamespace(output_ids=output_ids)
                decoding = SimpleNamespace(output_ids=[4])
                req_pool_indices = torch.tensor([6, 1])

                def step(extend_is_final, token_ids):
                    prefilling.extend_is_final = extend_is_final
                    info = msgspec.structs.replace(
                        _info(2, watermark=rows),
                        watermark_prefill=adapter.build_prefill(
                            rows, [prefilling, decoding], 1, features=_features()
                        ),
                    )
                    sample = engine.bind_sample(
                        SimpleNamespace(
                            sampling_info=info, req_pool_indices=req_pool_indices
                        )
                    )
                    sample.apply(torch.randn(2, 16), keep_logits=False)
                    sample.commit(torch.tensor(token_ids))

                torch.manual_seed(0)
                before = synthid_state(watermark.state)
                step(False, [7, 8])  # a non-final chunk: row 0 drops its token
                # Its slot is untouched; the decode row commits.
                for name, value in synthid_state(watermark.state).items():
                    self.assertTrue(torch.equal(value[6], before[name][6]), name)
                step(True, [9, 10])

                reference.state.commit(torch.tensor([1]), torch.tensor([8]))
                reference.state.seed(torch.tensor([6]), [output_ids])
                reference.state.commit(torch.tensor([6, 1]), torch.tensor([9, 10]))
                assert_synthid_state_equal(
                    synthid_state(watermark.state), synthid_state(reference.state)
                )

    def test_sample_watermarks_on_rows_and_commits_their_slots(self):
        watermark, twin = _watermarks()
        engine = adapter.SynthIDEngine(watermark, allow_fused_sample=False)
        rows = _rows([True, False, True, False])
        info = _info(
            4,
            top_ks=torch.tensor([3, 2, TOP_K_ALL, TOP_K_ALL]),
            top_ps=torch.tensor([0.9, 0.5, 1.0, 1.0]),
            watermark=rows,
        )
        req_pool_indices = torch.tensor([6, 1, 4, 2])
        info = msgspec.structs.replace(
            info,
            watermark_prefill=adapter.SynthIDPrefill(
                seed_rows=torch.tensor([2]),
                replay_token_ids=[[3, 5]],
                commit_rows=None,
            ),
        )
        forward_batch = SimpleNamespace(
            sampling_info=info, req_pool_indices=req_pool_indices
        )
        torch.manual_seed(0)
        logits = torch.randn(4, 16)
        original = logits.clone()

        sample = engine.bind_sample(forward_batch)
        self.assertIsNone(sample.sample_if_fused(logits, keep_logits=True))
        logprob_logits = sample.apply(logits, keep_logits=True)

        torch.testing.assert_close(logprob_logits, original, rtol=0, atol=0)
        torch.testing.assert_close(logits[[1, 3]], original[[1, 3]], rtol=0, atol=0)
        expected = original[[0, 2]].clone()
        twin.state.seed(torch.tensor([4]), [[3, 5]])
        twin.apply(
            expected,
            info.temperatures[[0, 2]],
            torch.tensor([6, 4]),
            filter_probs=_top_k_top_p([3, TOP_K_ALL], [0.9, 1.0]),
        )
        torch.testing.assert_close(logits[[0, 2]], expected, rtol=0, atol=0)
        # Row 0's request top-k ran before the tournament.
        self.assertEqual(int(torch.isfinite(logits[0]).sum()), 3)

        self.assertEqual(sample.request_filtered_rows.tolist(), [0, 2])
        self.assertAlmostEqual(info.top_ps[0].item(), 0.9, places=6)

        sample.commit(torch.tensor([7, 8, 9, 10]))
        twin.state.commit(torch.tensor([6, 4]), torch.tensor([7, 9]))
        assert_synthid_state_equal(
            synthid_state(watermark.state), synthid_state(twin.state)
        )

    def test_verify_preserves_rows_already_filtered_by_synthid(self):
        from sglang.srt.sampling.sampling_pipeline import _without_request_filters
        from sglang.srt.speculative import dflash_utils, eagle_utils

        width = 2
        batch_size = 3
        base = torch.tensor([[0.9, 0.1]]).repeat(batch_size * width, 1)
        info = msgspec.structs.replace(
            _info(batch_size, top_ps=torch.tensor([1.0, 0.75, 0.75])),
            temperatures=torch.ones(batch_size, 1),
        )

        def renorm(probs, top_ps):
            # FlashInfer can discard a positive tail even when passed p=1.
            return torch.tensor([[1.0, 0.0]]).expand_as(probs)

        baseline = eagle_utils._apply_joint_top_k_top_p(base, info, width, None, renorm)
        for rows in (torch.tensor([1]), torch.arange(batch_size)):
            with self.subTest(rows=rows.tolist()):
                adjusted = _without_request_filters(info, rows)
                expected = baseline.clone().view(batch_size, width, 2)
                expected[rows] = base.view_as(expected)[rows]
                eagle = eagle_utils._apply_joint_top_k_top_p(
                    base, adjusted, width, None, renorm
                )
                with patch.object(dflash_utils, "_dflash_top_p_renorm_prob", renorm):
                    dflash = dflash_utils.build_speculative_verify_target_probs(
                        next_token_logits=base.log(),
                        sampling_info=adjusted,
                        draft_token_num=width,
                        bs=batch_size,
                    )
                torch.testing.assert_close(eagle.view_as(expected), expected)
                torch.testing.assert_close(dflash, expected)

    def test_verify_watermarks_on_rows_and_appends_their_tokens(self):
        watermark, twin = _watermarks()
        engine = adapter.SynthIDEngine(watermark, allow_fused_sample=False)
        rows = _rows([False, True, True])
        info = _info(3, top_ks=torch.tensor([TOP_K_ALL, 4, TOP_K_ALL]))
        req_pool_indices = torch.tensor([5, 3, 7])
        draft_tokens = torch.tensor([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
        torch.manual_seed(1)
        logits = torch.randn(9, 16)
        original = logits.clone()

        verify = engine.bind_verify(rows)
        verified = verify.apply(
            logits,
            sampling_info=info,
            req_pool_indices=req_pool_indices,
            verify_rows=VerifyRows.block(draft_tokens),
            keep_logits=True,
        )

        torch.testing.assert_close(logits, original, rtol=0, atol=0)
        torch.testing.assert_close(verified[:3], original[:3], rtol=0, atol=0)
        expected = original[3:].clone()
        twin.apply_verify(
            expected,
            info.temperatures[1:],
            torch.tensor([3, 7]),
            draft_tokens[1:],
            filter_probs=_top_k_top_p([4] * 3 + [TOP_K_ALL] * 3, [1.0] * 6),
        )
        torch.testing.assert_close(verified[3:], expected, rtol=0, atol=0)
        self.assertLessEqual(int(torch.isfinite(verified[3:6]).sum(dim=1).max()), 4)

        accept_tokens = torch.tensor([[1, 0, 0], [4, 5, 0], [10, 11, 12]])
        accept_lens = torch.tensor([1, 2, 3], dtype=torch.int32)
        verify.commit(
            BlockAccept(
                num_correct_drafts=accept_lens - 1,
                bonus_tokens=torch.tensor([1, 5, 12]),
                accept_lens=accept_lens,
                tokens=accept_tokens,
                new_seq_lens=accept_lens,
            )
        )
        twin.state.commit(torch.tensor([3, 7]), accept_tokens[1:], accept_lens[1:])
        assert_synthid_state_equal(
            synthid_state(watermark.state), synthid_state(twin.state)
        )

    def test_verify_watermarks_sanitized_logits_in_sanitize_mode(self):
        """As the sample does: the candidate top-k never reads a NaN."""
        watermark, _ = _watermarks()
        engine = adapter.SynthIDEngine(watermark, allow_fused_sample=False)
        logits = torch.randn(3, 16)
        logits[1, 0] = float("nan")
        verify = engine.bind_verify(_rows([True]))
        # The NaN probe would raise first when a run enables it (rerun CI does).
        with (
            envs.SGLANG_SANITIZE_NAN_LOGITS.override(True),
            envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.override(False),
            envs.SGLANG_ENABLE_ASYNC_ASSERT.override(False),
        ):
            verified = verify.apply(
                logits,
                sampling_info=_info(1),
                req_pool_indices=torch.tensor([5]),
                verify_rows=VerifyRows.block(torch.tensor([[1, 2, 3]])),
                keep_logits=True,
            )

        self.assertFalse(verified.isnan().any())
        # The kept logits are the pipeline's to sanitize at the end of the stages.
        self.assertTrue(logits[1, 0].isnan())


class TestWatermarkCommandLineRedaction(CustomTestCase):
    def test_parsed_config_catches_spellings_the_flag_match_misses(self):
        """An abbreviated --watermark-config is caught only by matching the parsed value."""
        config = '{"key": "wm-test-placeholder"}'
        argv = ["--model-path", "m", "--watermark-con", config]
        argv += [f"--watermark-con={config}", "--seed", "1"]
        redacted = [
            "--model-path",
            "m",
            "--watermark-con",
            "<redacted>",
            "--watermark-con=<redacted>",
            "--seed",
            "1",
        ]
        self.assertEqual(redact_watermark_cli_args(argv, config), redacted)
        self.assertEqual(
            redact_watermark_command_line(argv, config), " ".join(redacted)
        )
        # Without the parsed value an abbreviation is not recognised.
        self.assertIn(config, redact_watermark_cli_args(argv))


if __name__ == "__main__":
    unittest.main()
