import types
import unittest
from unittest.mock import MagicMock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.req import Req  # noqa: E402
from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402
from sglang.srt.managers.scheduler import Scheduler  # noqa: E402
from sglang.srt.managers.scheduler_components.batch_result_processor import (  # noqa: E402
    SchedulerBatchResultProcessor,
)
from sglang.srt.model_executor.forward_batch_info import ForwardBatch  # noqa: E402
from sglang.srt.model_executor.forward_mode import (  # noqa: E402
    CaptureHiddenMode,
    ForwardMode,
)
from sglang.srt.platforms.interface import SRTPlatform  # noqa: E402
from sglang.srt.sampling.sampling_params import SamplingParams  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


class _DummyPlatform(SRTPlatform):
    def get_default_attention_backend(self) -> str:
        return "torch_native"

    def get_default_speculative_draft_attention_backend(self, algorithm: str) -> str:
        return "torch_native"


def _make_decode_req(rid: str = "r0") -> types.SimpleNamespace:
    return types.SimpleNamespace(
        rid=rid,
        lora_id=None,
        grammar=None,
        token_type_ids=None,
        return_hidden_states_mode=CaptureHiddenMode.NULL,
        input_candidate_selector=None,
        decode_batch_idx=0,
        inflight_decode_tokens=1,
        kv=types.SimpleNamespace(kv_committed_len=3, kv_allocated_len=3),
        beam_group=None,
    )


class TestMultiStepOrdinaryDecode(CustomTestCase):
    def test_platform_default_select_decode_steps_is_one(self):
        platform = _DummyPlatform()
        self.assertEqual(platform.select_decode_steps(types.SimpleNamespace()), 1)

    def test_prepare_for_decode_multistep_advances_schedule_and_snapshots_step0(self):
        override = get_context().override_server_args(
            device="cpu",
            mamba_radix_cache_strategy="no_buffer",
        )
        override.install()
        self.addCleanup(override.restore)

        batch = ScheduleBatch(reqs=[_make_decode_req("r0"), _make_decode_req("r1")])
        batch.device = "cpu"
        batch.model_config = types.SimpleNamespace(
            is_encoder_decoder=False, is_matryoshka=False
        )
        batch.spec_algorithm = types.SimpleNamespace(is_none=lambda: True)
        batch.hisparse_coordinator = None
        batch.seq_lens = torch.tensor([10, 20], dtype=torch.int64)
        batch.seq_lens_cpu = torch.tensor([10, 20], dtype=torch.int64)
        batch.orig_seq_lens = torch.tensor([10, 20], dtype=torch.int32)
        batch.input_ids = torch.tensor([5, 6], dtype=torch.int64)
        batch.req_pool_indices = torch.tensor([0, 1], dtype=torch.int64)

        locs = [
            torch.tensor([100, 200], dtype=torch.int64),
            torch.tensor([101, 201], dtype=torch.int64),
        ]
        with (
            patch(
                "sglang.srt.managers.schedule_batch.current_platform.select_decode_steps",
                return_value=2,
            ),
            patch(
                "sglang.srt.managers.schedule_batch.alloc_for_decode",
                side_effect=locs,
            ),
        ):
            batch.prepare_for_decode()

        self.assertEqual(batch.decode_steps, 2)
        self.assertEqual(batch.seq_lens.tolist(), [12, 22])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [12, 22])
        self.assertEqual(batch.orig_seq_lens.tolist(), [12, 22])
        self.assertEqual([r.inflight_decode_tokens for r in batch.reqs], [2, 2])
        self.assertEqual(batch.written_token_locs.tolist(), [100, 200, 101, 201])

        step0_seq, step0_cpu, step0_orig, step0_loc = batch.decode_step0_snapshot
        self.assertEqual(step0_seq.tolist(), [11, 21])
        self.assertEqual(step0_cpu.tolist(), [11, 21])
        self.assertEqual(step0_orig.tolist(), [11, 21])
        self.assertEqual(step0_loc.tolist(), [100, 200])

        runner = types.SimpleNamespace(
            device="cpu",
            is_draft_worker=False,
            model_config=types.SimpleNamespace(
                requires_mm_token_modalities=False,
                model_is_mrope=False,
                model_is_xdrope=False,
            ),
            runner_ids=MagicMock(),
            prefill_attention_backend_str="torch_native",
            ngram_embedding_manager=types.SimpleNamespace(enabled=False),
            lora_manager=None,
            attn_backend=MagicMock(),
            attn_tp_sequence_sharded=lambda _: False,
            req_to_token_pool=MagicMock(),
            token_to_kv_pool=MagicMock(),
            token_to_kv_pool_allocator=MagicMock(),
            sliding_window_size=None,
            is_hybrid_swa=False,
            is_hybrid_mamba=False,
        )
        with patch(
            "sglang.srt.model_executor.forward_batch_info.clamp_position",
            side_effect=lambda x: (x - 1).clamp(min=0),
        ):
            fb = ForwardBatch.init_new(
                batch,
                runner,
                capture_hidden_mode=CaptureHiddenMode.NULL,
                return_hidden_states_before_norm=False,
            )
        self.assertEqual(fb.decode_steps, 2)
        self.assertEqual(fb.seq_lens.tolist(), [11, 21])
        self.assertEqual(fb.seq_lens_cpu.tolist(), [11, 21])
        self.assertEqual(fb.orig_seq_lens.tolist(), [11, 21])
        self.assertEqual(fb.out_cache_loc.tolist(), [100, 200])
        self.assertEqual(fb.positions.tolist(), [10, 20])
        self.assertEqual(batch.seq_lens_cpu.tolist(), [12, 22])

    def test_req_inflight_decode_tokens_length_check_and_retract_reset(self):
        req = Req(
            rid="r0",
            origin_input_text="",
            origin_input_ids=[1, 2, 3],
            sampling_params=SamplingParams(max_new_tokens=6),
        )
        req.output_ids.extend([10, 11, 12, 13])
        self.assertFalse(req.next_output_finishes_by_length())

        req.inflight_decode_tokens = 2
        self.assertTrue(req.next_output_finishes_by_length())

        req.reset_for_retract()
        self.assertEqual(req.inflight_decode_tokens, 1)

    def test_resolve_output_ids_accepts_2d_ordinary_decode_blocks(self):
        proc = types.SimpleNamespace(
            _rows_still_in_batch=lambda b: [True] * len(b.reqs)
        )
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            spec_algorithm=types.SimpleNamespace(is_none=lambda: True),
            reqs=[_make_decode_req("r0"), _make_decode_req("r1")],
        )
        result_2d = types.SimpleNamespace(
            output_ids=None,
            copy_done=None,
            next_token_ids=torch.tensor([[101, 102], [201, 202]], dtype=torch.int32),
            num_non_draft_tokens_per_req=2,
            grammar_rejected_rows=None,
        )
        out_ids = SchedulerBatchResultProcessor.resolve_output_ids(
            proc, result_2d, batch
        )
        self.assertEqual(out_ids, [[101, 102], [201, 202]])

        result_1d = types.SimpleNamespace(
            output_ids=None,
            copy_done=None,
            next_token_ids=torch.tensor([101, 201], dtype=torch.int32),
            num_non_draft_tokens_per_req=1,
            grammar_rejected_rows=None,
        )
        out_1d = SchedulerBatchResultProcessor.resolve_output_ids(
            proc, result_1d, batch
        )
        self.assertEqual(out_1d, [[101], [201]])

    def test_relay_forward_payload_slices_last_column_of_2d_tokens(self):
        relayed = {}
        sched = types.SimpleNamespace(
            spec_algorithm=types.SimpleNamespace(is_ngram=lambda: False),
            uocr_runtime=None,
            future_map=types.SimpleNamespace(
                relay=lambda idx, payload, **kw: relayed.setdefault(
                    "bonus", payload.bonus_tokens.tolist()
                )
            ),
            beam_coordinator=types.SimpleNamespace(
                maybe_select_and_relay=lambda *a, **kw: None
            ),
            chunked_req=None,
        )
        tokens_2d = torch.tensor([[11, 12], [21, 22]], dtype=torch.int32)
        batch = types.SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            reqs=[],
            beam_tail=None,
        )
        batch_result = types.SimpleNamespace(
            next_draft_input=None,
            has_sampled_token_ids=True,
            next_token_ids=tokens_2d,
            accept_lens=None,
        )
        Scheduler._relay_forward_payload(
            sched, batch, torch.tensor([0, 1]), batch_result
        )
        self.assertEqual(relayed["bonus"], [12, 22])
        self.assertEqual(batch_result.next_token_ids.shape, (2, 2))


if __name__ == "__main__":
    unittest.main()
