"""Release large transient logits tensors once the overlap result's consumers ran."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import Mock, patch

import torch

from sglang.test.ci.ci_register import register_cpu_ci, register_cuda_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.managers.scheduler import Scheduler
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

register_cpu_ci(est_time=4, suite="base-a-test-cpu")
register_cuda_ci(est_time=6, stage="base-b", runner_config="1-gpu-small")

TRANSIENT = (
    "next_token_logits next_token_logits_layout beam beam_normalizer "
    "mm_input_embeds full_logits last_hidden_states hidden_states_token_indices "
    "hidden_states"
).split()


def _logits(**fields):
    return LogitsProcessorOutput(
        next_token_logits=fields.pop("next_token_logits", torch.zeros(2, 4)),
        **fields,
    )


class TestGenerationBatchResultRelease(CustomTestCase):
    def test_clears_transients_and_preserves_the_readback_fields(self):
        kept = {
            name: object()
            for name in (
                "next_token_logprobs next_token_top_logprobs_val "
                "next_token_token_ids_logprobs_val sampling_mask_output "
                "customized_info auxiliary_device_output"
            ).split()
        }
        output = _logits(**kept)
        for name in TRANSIENT[1:]:
            setattr(output, name, torch.zeros(2))
        output.beam = object()
        GenerationBatchResult(logits_output=output).release_transient_device_outputs()
        for name in TRANSIENT:
            self.assertIsNone(getattr(output, name), name)
        for name, value in kept.items():
            self.assertIs(getattr(output, name), value, name)

        hidden = torch.arange(6, dtype=torch.float32).reshape(2, 3)
        output = _logits(hidden_states=hidden)
        result = GenerationBatchResult(
            logits_output=output, next_token_ids=torch.tensor([1, 2]), copy_done=Mock()
        )
        result.release_transient_device_outputs(return_hidden_states=True)
        result.copy_to_cpu(return_logprob=False, return_hidden_states=True)
        self.assertTrue(torch.equal(output.hidden_states, hidden))
        GenerationBatchResult().release_transient_device_outputs()


class TestForwardBatchGenerationRelease(CustomTestCase):
    def test_sampled_logits_are_cleared_only_without_beam_capture(self):
        worker = SimpleNamespace(
            sampling_barrier=None,
            pp_group=SimpleNamespace(is_last_rank=True),
            is_dllm=Mock(return_value=False),
            _samples_behind_barrier=Mock(return_value=False),
            enable_spec=False,
            _maybe_finalize_elastic_cuda_graph_scale=Mock(),
            model_runner=SimpleNamespace(
                forward=Mock(),
                sample=Mock(return_value=torch.tensor([1, 2])),
                _elastic_cuda_graph_enabled=Mock(return_value=False),
            ),
        )
        forward_batch = SimpleNamespace(
            apply_deprecated_skip_attn_backend_init=Mock(),
            is_prefill_only=False,
            return_logprob=False,
        )
        for beam, is_verify, cleared in (
            (None, False, True),
            (object(), False, False),
            (None, True, False),
        ):
            with self.subTest(beam=beam is None, verify=is_verify):
                output = _logits(next_token_logits_layout=object(), beam=beam)
                worker.model_runner.forward.return_value = Mock(
                    logits_output=output,
                    routed_experts_output=None,
                    can_run_graph=False,
                )
                result = TpModelWorker.forward_batch_generation(
                    worker,
                    batch=None,
                    forward_batch=forward_batch,
                    is_verify=is_verify,
                )
                self.assertIs(result.logits_output.next_token_logits is None, cleared)
                self.assertIs(
                    result.logits_output.next_token_logits_layout is None, cleared
                )


class TestSchedulerOverlapRelease(CustomTestCase):
    def test_release_is_after_relay_and_before_the_result_readback(self):
        output = _logits(hidden_states=torch.zeros(2, 8), beam=object())
        scheduler = Mock(
            scheduler_stage_metrics=None,
            forward_sleep_time=None,
            is_generation=True,
            enable_unified_memory=False,
            enable_unified_cache_external_linker=False,
            uocr_runtime=None,
            forward_stream_ctx=nullcontext(),
            _forward_isolation=Mock(return_value=nullcontext()),
        )
        scheduler.model_worker.forward_batch_generation.return_value = (
            GenerationBatchResult(logits_output=output)
        )
        scheduler._relay_forward_payload.side_effect = lambda *_: self.assertIsNotNone(
            output.next_token_logits
        )
        scheduler._copy_result_to_cpu.side_effect = lambda *_: self.assertIsNone(
            output.next_token_logits
        )
        batch = SimpleNamespace(
            forward_mode=SimpleNamespace(is_prebuilt=lambda: False),
            spec_algorithm=SpeculativeAlgorithm.NONE,
            return_logprob=False,
            return_hidden_states=False,
            req_pool_indices=torch.zeros(1, dtype=torch.int64),
            seq_lens=torch.ones(1, dtype=torch.int64),
        )
        with patch(
            "sglang.srt.managers.scheduler.get_schedule",
            return_value=SimpleNamespace(launches_before_result=True),
        ):
            Scheduler.run_batch(scheduler, batch)

        scheduler._relay_forward_payload.assert_called_once()
        scheduler._copy_result_to_cpu.assert_called_once()
        self.assertIsNone(output.beam)
        self.assertIsNone(output.hidden_states)


@unittest.skipUnless(torch.cuda.is_available(), "requires CUDA")
class TestOverlapRetention(CustomTestCase):
    def test_two_step_retention_drops_by_the_fp32_logits_size(self):
        for vocab_size in (151936, 262208):
            rows, peaks = 4, {}
            for release in (False, True):
                torch.cuda.empty_cache()
                torch.cuda.reset_peak_memory_stats()
                base = torch.cuda.memory_allocated()
                held = []
                for _ in range(2):
                    result = GenerationBatchResult(
                        logits_output=_logits(
                            next_token_logits=torch.empty(
                                (rows, vocab_size), device="cuda"
                            )
                        )
                    )
                    if release:
                        result.release_transient_device_outputs()
                    else:
                        held.append(result)
                torch.cuda.synchronize()
                peaks[release] = torch.cuda.max_memory_allocated() - base
                del held, result
            self.assertEqual(
                peaks[False] - peaks[True], 4 * rows * vocab_size, vocab_size
            )
        torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
