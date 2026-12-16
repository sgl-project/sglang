import types
import unittest
from array import array
from functools import partial
from unittest.mock import Mock, patch

import torch

from sglang.srt.runtime_context import get_context
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import maybe_stub_sgl_kernel

maybe_stub_sgl_kernel()

from sglang.srt.managers.schedule_batch import ScheduleBatch  # noqa: E402

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


def _make_req():
    return types.SimpleNamespace(
        decode_batch_idx=0,
        kv=types.SimpleNamespace(kv_committed_len=3, kv_allocated_len=3),
        beam_group=None,
    )


def _make_decode_batch():
    batch = ScheduleBatch(reqs=[_make_req(), _make_req()])
    batch.device = "cpu"
    batch.model_config = types.SimpleNamespace(is_encoder_decoder=False)
    batch.spec_algorithm = types.SimpleNamespace(is_none=lambda: True)
    batch.hisparse_coordinator = None
    batch.seq_lens = torch.tensor([3, 5], dtype=torch.int64)
    batch.seq_lens_cpu = torch.tensor([3, 5], dtype=torch.int64)
    batch.orig_seq_lens = torch.tensor([3, 5], dtype=torch.int32)
    return batch


class TestPrepareForDecodeSeqLensOwnership(unittest.TestCase):
    def test_decode_seq_lens_bump_is_out_of_place(self):
        """Each prepare_for_decode call rebinds seq-lens tensors to new +1 objects without mutating the old ones."""
        batch = _make_decode_batch()

        # The mamba-extra-buffer predicate reads the published bags, so the
        # fixture publishes a config with the strategy off.
        override = get_context().override_server_args(
            mamba_radix_cache_strategy="no_buffer"
        )
        override.install()
        self.addCleanup(override.restore)
        with patch(
            "sglang.srt.managers.schedule_batch.alloc_for_decode",
            return_value=torch.tensor([6, 7], dtype=torch.int64),
        ):
            for step in range(1, 3):
                prev_seq_lens = batch.seq_lens
                prev_seq_lens_cpu = batch.seq_lens_cpu
                prev_orig_seq_lens = batch.orig_seq_lens
                prev_values = (
                    prev_seq_lens.clone(),
                    prev_seq_lens_cpu.clone(),
                    prev_orig_seq_lens.clone(),
                )

                batch.prepare_for_decode()

                self.assertIsNot(batch.seq_lens, prev_seq_lens)
                self.assertIsNot(batch.seq_lens_cpu, prev_seq_lens_cpu)
                self.assertIsNot(batch.orig_seq_lens, prev_orig_seq_lens)
                expected = torch.tensor([3 + step, 5 + step], dtype=torch.int64)
                self.assertTrue(torch.equal(batch.seq_lens, expected))
                self.assertTrue(torch.equal(batch.seq_lens_cpu, expected))
                self.assertTrue(
                    torch.equal(batch.orig_seq_lens, expected.to(torch.int32))
                )
                self.assertTrue(torch.equal(prev_seq_lens, prev_values[0]))
                self.assertTrue(torch.equal(prev_seq_lens_cpu, prev_values[1]))
                self.assertTrue(torch.equal(prev_orig_seq_lens, prev_values[2]))


class TestHiSparseDecodeMRoPE(unittest.TestCase):
    def test_staged_requests_keep_positions_and_logprob_candidates(self):
        from sglang.kernels.ops.attention.clamp_position import ClampPositionOp
        from sglang.kernels.spec import KernelBackend
        from sglang.srt.managers.req import Req
        from sglang.srt.managers.req_types import MultimodalInputs
        from sglang.srt.managers.scheduler import Scheduler
        from sglang.srt.model_executor.forward_batch_info import ForwardBatch
        from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
        from sglang.srt.sampling.sampling_params import SamplingParams
        from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

        image = MultimodalInputs(
            mm_items=[],
            mrope_positions=torch.arange(24).view(3, 8),
            mrope_position_delta=torch.tensor([[-2]]),
        )
        # The first image decode has precomputed spatial coordinates. Subsequent
        # tokens use its delta. The text request uses the ordinary token position.
        specs = {"text": (3, 3, None), "image": (1, 7, image)}
        candidates = {"text": None, "image": [29, 17]}
        coords = {
            "text": [[3] * 3, [4] * 3, [5] * 3],
            "image": [[7, 15, 23], [6] * 3, [7] * 3],
        }
        config = types.SimpleNamespace(
            vocab_size=32,
            token_id_vocab_size=32,
            is_encoder_decoder=False,
            requires_mm_token_modalities=False,
            model_is_mrope=True,
        )
        resources = dict(
            req_to_token_pool=types.SimpleNamespace(device="cpu"),
            token_to_kv_pool_allocator=None,
            tree_cache=None,
            model_config=config,
            spec_algorithm=SpeculativeAlgorithm.NONE,
        )
        scheduler = types.SimpleNamespace(**resources, device="cpu", future_map=Mock())
        runner = types.SimpleNamespace(
            device="cpu",
            model_config=config,
            runner_ids=Mock(),
            is_draft_worker=False,
            ngram_embedding_manager=types.SimpleNamespace(enabled=False),
            lora_manager=None,
        )

        def batch_for(order, staged):
            reqs = []
            for rid in order:
                slot, length, media = specs[rid]
                req = Req(
                    rid,
                    "",
                    array("q", range(length)),
                    SamplingParams(max_new_tokens=4),
                    return_logprob=True,
                    token_ids_logprob=candidates[rid],
                )
                req.kv.req_pool_idx = slot
                req.multimodal_inputs = media
                req.output_ids.append(1)
                req.refresh_fill_ids()
                req.extend_end = length
                req.logprob_start_len = 0
                reqs.append(req)
            if staged:
                return Scheduler._build_hisparse_decode_batch(scheduler, reqs)
            batch = ScheduleBatch.init_new(reqs, **resources)
            slots = torch.tensor([r.kv.req_pool_idx for r in reqs])
            with patch(
                "sglang.srt.managers.schedule_batch.alloc_for_extend",
                return_value=(
                    torch.arange(sum(r.extend_len for r in reqs)),
                    slots,
                    slots,
                ),
            ):
                batch.prepare_for_extend()
            return batch

        # The fixture carries CPU seq_lens even on a CUDA-capable test worker.
        with (
            get_context().override_server_args(
                device="cpu", mamba_radix_cache_strategy="no_buffer"
            ),
            patch(
                "sglang.srt.model_executor.forward_batch_info.clamp_position",
                partial(ClampPositionOp(), backend=KernelBackend.TORCH),
            ),
        ):
            for order in (("text",), ("text", "image"), ("image", "text")):
                for staged in (False, True):
                    with (
                        self.subTest(order=order, staged=staged),
                        patch(
                            "sglang.srt.managers.schedule_batch.alloc_for_decode",
                            return_value=torch.arange(len(order)),
                        ),
                    ):
                        batch = batch_for(order, staged)
                        for step in range(3):
                            batch.prepare_for_decode()
                            batch.input_ids = torch.ones(len(order), dtype=torch.int64)
                            forward = ForwardBatch.init_new(
                                batch,
                                runner,
                                capture_hidden_mode=CaptureHiddenMode.NULL,
                                return_hidden_states_before_norm=False,
                            )
                            expected = torch.tensor(
                                [coords[rid][step] for rid in order]
                            ).T
                            torch.testing.assert_close(
                                forward.mrope_positions, expected
                            )
                            self.assertEqual(
                                forward.token_ids_logprobs,
                                [candidates[rid] for rid in order],
                            )
                            for req, media in zip(
                                batch.reqs, forward.mm_inputs, strict=True
                            ):
                                self.assertIs(media, req.multimodal_inputs)


if __name__ == "__main__":
    unittest.main()
