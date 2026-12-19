"""Unit tests for multimodal InterleaveCPBCG breakable CUDA graph replay."""

import unittest
from contextlib import nullcontext
from types import SimpleNamespace
from unittest.mock import patch

import torch

from sglang.srt.layers.cp.base import init_cp_strategy
from sglang.srt.layers.cp.bcg.bcg import execute_prefill_cp_bcg
from sglang.srt.layers.cp.bcg.interleave_bcg import InterleaveCPBCGInput
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode
from sglang.srt.model_executor.runner.prefill_cuda_graph_runner import (
    PrefillCudaGraphRunner,
)
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

_MM_SENTINEL = 1 << 50
_IM_TOKEN_ID = 900


def _make_runner(model, *, is_first_rank: bool = True, max_num_tokens: int = 32):
    runner = PrefillCudaGraphRunner.__new__(PrefillCudaGraphRunner)
    runner.device = torch.device("cpu")
    runner.model_runner = SimpleNamespace(
        model=model,
        pp_group=SimpleNamespace(is_first_rank=is_first_rank),
        model_config=SimpleNamespace(hidden_size=4),
        dtype=torch.float32,
    )
    runner._is_full_backend = False
    runner._fa4_prefill = False
    runner._qwen_bcg_hc_sidechannel = False
    runner._qwen_bcg_mtp_draft = False
    runner._captured_attn_metadata_max_bs = None
    runner._backend_can_run_prefill_cuda_graph = None
    runner.enable_lora = False
    runner._capture_chunked_prefix = False
    runner.prefill_backend_name = Backend.TC_PIECEWISE
    runner.has_mha_companion_layers = False
    runner.capture_hidden_mode = CaptureHiddenMode.NULL
    runner.capture_num_tokens = [16, 32]
    runner.max_context_size = None
    runner.max_seq_len = None
    runner.max_num_tokens = max_num_tokens
    runner.enable_cp_bcg_capture = True
    return runner


class TestInterleaveCPBCGMultimodal(CustomTestCase):
    def tearDown(self):
        init_cp_strategy(enable_prefill_cp=False, cp_size=1, cp_strategy="zigzag")

    def test_allows_replay_and_create_capability_gating(self):
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        with get_parallel().override(attn_cp_rank=0, attn_cp_size=2):
            kimi_model = SimpleNamespace(
                prepare_cp_inputs=lambda fb, **kw: (None, fb.positions, kw),
                is_mrope_enabled=False,
            )
            bcg_kimi = InterleaveCPBCGInput.create(_make_runner(kimi_model))
            self.assertTrue(bcg_kimi.supports_mm_replay)
            self.assertTrue(bcg_kimi.allows_replay(1, 16, [0], True))
            self.assertTrue(bcg_kimi.allows_replay(1, 16, [0], False))

            # mRoPE models (3-D positions) stay eager for MM batches.
            mrope_model = SimpleNamespace(
                prepare_cp_inputs=lambda fb, **kw: (None, fb.positions, kw),
                is_mrope_enabled=True,
            )
            bcg_mrope = InterleaveCPBCGInput.create(_make_runner(mrope_model))
            self.assertFalse(bcg_mrope.supports_mm_replay)
            self.assertFalse(bcg_mrope.allows_replay(1, 16, [0], True))
            self.assertTrue(bcg_mrope.allows_replay(1, 16, [0], False))

            # Models without prepare_cp_inputs stay eager for MM batches.
            plain_model = SimpleNamespace()
            bcg_plain = InterleaveCPBCGInput.create(_make_runner(plain_model))
            self.assertFalse(bcg_plain.supports_mm_replay)
            self.assertFalse(bcg_plain.allows_replay(1, 16, [0], True))

    def test_can_run_graph_allows_prepare_cp_inputs_mm_and_keeps_vision_guard(self):
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        batch = SimpleNamespace(
            batch_size=2,
            input_embeds=None,
            replace_embeds=None,
            mm_inputs=[SimpleNamespace(mm_items=[object()]), None],
            contains_mm_inputs=lambda: True,
            forward_mode=ForwardMode.EXTEND,
            capture_hidden_mode=CaptureHiddenMode.NULL,
            global_num_tokens_cpu=None,
            return_logprob=False,
            input_ids=list(range(16)),
            seq_lens_cpu=[10, 6],
            extend_seq_lens_cpu=[10, 6],
            extend_prefix_lens_cpu=[0, 0],
            bidir_blocks=None,
        )

        with get_parallel().override(attn_cp_rank=0, attn_cp_size=2):
            kimi_model = SimpleNamespace(
                vision_tower=object(),
                prepare_cp_inputs=lambda fb, **kw: (None, fb.positions, kw),
                is_mrope_enabled=False,
            )
            runner = _make_runner(kimi_model)
            runner.prefill_cp_bcg_input = InterleaveCPBCGInput.create(runner)
            runner.prefill_cp_bcg_input.bucket_local_tokens = {16: 8, 32: 16}
            self.assertTrue(runner.can_run_graph(batch))

            # `.vision` models without prepare_cp_inputs must remain eager.
            dsv4_model = SimpleNamespace(vision=object())
            dsv4_runner = _make_runner(dsv4_model)
            dsv4_runner.prefill_cp_bcg_input = InterleaveCPBCGInput(
                input_embeds=torch.empty(0),
                positions=torch.empty(0),
                bucket_local_tokens={16: 8, 32: 16},
            )
            self.assertFalse(dsv4_runner.can_run_graph(batch))

    def test_prepare_mm_pp0_and_pp_non_first_ranks_preserve_static_buffers(self):
        init_cp_strategy(enable_prefill_cp=True, cp_size=2, cp_strategy="interleave")
        hidden_size = 4
        embed_table = torch.arange(1024 * hidden_size, dtype=torch.float32).reshape(
            1024, hidden_size
        )

        def fake_embed(ids):
            return embed_table[ids.clamp(min=0, max=1023)]

        for is_first_rank in (True, False):
            with self.subTest(is_first_rank=is_first_rank):
                seen_shapes = []

                def fake_prepare_cp_inputs(fb, **kwargs):
                    seen_shapes.append(
                        (
                            int(fb.input_ids.shape[0]),
                            int(fb.positions.shape[0]),
                            fb.input_embeds,
                        )
                    )
                    # Replace multimodal sentinels in-place (mirrors prepare_mm_inputs).
                    mask = fb.input_ids == _MM_SENTINEL
                    fb.input_ids[mask] = _IM_TOKEN_ID
                    fb.mm_inputs = None
                    if is_first_rank:
                        embeds = fake_embed(fb.input_ids).clone()
                        # Inject distinctive visual embeddings at image positions.
                        embeds[mask] = torch.tensor(
                            [100.0, 200.0, 300.0, 400.0], dtype=torch.float32
                        )
                        fb.mm_input_embeds = embeds
                        return embeds, fb.positions, kwargs
                    return None, fb.positions, kwargs

                model = SimpleNamespace(
                    get_input_embeddings=lambda: fake_embed,
                    prepare_cp_inputs=fake_prepare_cp_inputs,
                    is_mrope_enabled=False,
                )
                runner = _make_runner(model, is_first_rank=is_first_rank)

                with get_parallel().override(
                    attn_cp_rank=0,
                    attn_cp_size=2,
                    enable_cp_tp_group_sharing=True,
                ):
                    bcg = InterleaveCPBCGInput.create(runner)
                    base_embeds_ptr = bcg.input_embeds.data_ptr()
                    base_pos_ptr = bcg.positions.data_ptr()

                    # 1. Capture dummy text bucket (static_num_tokens=16).
                    cap_batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        input_ids=torch.arange(16, dtype=torch.int64),
                        positions=torch.arange(16, dtype=torch.int64),
                        input_embeds=None,
                        out_cache_loc=torch.arange(16, dtype=torch.int64),
                        extend_num_tokens=16,
                        seq_lens_cpu=[16],
                        extend_seq_lens_cpu=[16],
                        extend_prefix_lens_cpu=[0],
                        attn_cp_metadata=None,
                        mm_inputs=None,
                        contains_mm_inputs=lambda: False,
                    )
                    bcg.prepare(runner, cap_batch, static_num_tokens=16, capture=True)
                    captured_local = bcg.bucket_local_tokens[16]
                    self.assertGreaterEqual(captured_local, 8)
                    self.assertEqual(len(seen_shapes), 0)

                    # 2. Replay smaller multimodal batch (raw_tokens=10 < static_num_tokens=16).
                    static_ids = torch.zeros(16, dtype=torch.int64)
                    static_ids[:10] = torch.tensor(
                        [
                            1,
                            2,
                            _MM_SENTINEL,
                            _MM_SENTINEL,
                            5,
                            6,
                            7,
                            _MM_SENTINEL,
                            9,
                            10,
                        ],
                        dtype=torch.int64,
                    )
                    static_pos = torch.zeros(16, dtype=torch.int64)
                    static_pos[:10] = torch.arange(10, dtype=torch.int64)
                    mm_batch = SimpleNamespace(
                        forward_mode=ForwardMode.EXTEND,
                        input_ids=static_ids,
                        positions=static_pos,
                        input_embeds=torch.ones(16, hidden_size),
                        mm_input_embeds=None,
                        out_cache_loc=torch.arange(16, dtype=torch.int64),
                        extend_num_tokens=10,
                        seq_lens_cpu=[6, 4],
                        extend_seq_lens_cpu=[6, 4],
                        extend_prefix_lens_cpu=[0, 0],
                        attn_cp_metadata=None,
                        mm_inputs=[SimpleNamespace(mm_items=[object()]), None],
                        contains_mm_inputs=lambda: True,
                    )
                    bcg.prepare(runner, mm_batch, static_num_tokens=16, capture=False)

                    # prepare_cp_inputs saw exact unpadded raw_tokens=10 and input_embeds=None.
                    self.assertEqual(seen_shapes, [(10, 10, None)])
                    # Full static views restored; sentinels normalized in-place.
                    self.assertEqual(mm_batch.input_ids.shape[0], 16)
                    self.assertEqual(mm_batch.positions.shape[0], 16)
                    self.assertFalse((mm_batch.input_ids[:10] == _MM_SENTINEL).any())
                    self.assertEqual(
                        int((mm_batch.input_ids[:10] == _IM_TOKEN_ID).sum().item()), 3
                    )
                    self.assertFalse((mm_batch.input_ids_global == _MM_SENTINEL).any())

                    # Fixed GPU buffer addresses preserved for CUDA graph replay.
                    self.assertEqual(bcg.positions.data_ptr(), base_pos_ptr)
                    # Physical local rows match captured bucket capacity; logical token
                    # count for rank 0 of 10 interleaved tokens is 5 (indices 0,2,4,6,8).
                    self.assertEqual(bcg.live_local_tokens, captured_local)
                    self.assertEqual(int(bcg.moe_local_token_count.item()), 5)
                    # Padded tail beyond live_local_tokens must be zeroed.
                    if captured_local > bcg.live_local_tokens:
                        self.assertTrue(
                            torch.equal(
                                bcg.positions[bcg.live_local_tokens : captured_local],
                                torch.zeros(
                                    captured_local - bcg.live_local_tokens,
                                    dtype=torch.int64,
                                ),
                            )
                        )

                    if is_first_rank:
                        self.assertIsNotNone(mm_batch.input_embeds)
                        self.assertEqual(
                            mm_batch.input_embeds.data_ptr(), base_embeds_ptr
                        )
                        self.assertEqual(mm_batch.input_embeds.shape[0], captured_local)
                        # Interleave rank 0 owns even global indices [0, 2, 4, 6, 8]:
                        # index 2 was a visual token -> row 1 must have visual embed!
                        torch.testing.assert_close(
                            mm_batch.input_embeds[1],
                            torch.tensor([100.0, 200.0, 300.0, 400.0]),
                        )
                        if captured_local > bcg.live_local_tokens:
                            self.assertTrue(
                                torch.equal(
                                    mm_batch.input_embeds[
                                        bcg.live_local_tokens : captured_local
                                    ],
                                    torch.zeros(
                                        captured_local - bcg.live_local_tokens,
                                        hidden_size,
                                    ),
                                )
                            )
                    else:
                        self.assertIsNone(mm_batch.input_embeds)

    def test_execute_prefill_cp_bcg_uses_normalized_ids_without_mutating_live_batch(
        self,
    ):
        live_ids = torch.tensor([1, _MM_SENTINEL, 3, 4], dtype=torch.int64)
        static_ids = torch.tensor([1, _IM_TOKEN_ID, 3, 4, 0, 0], dtype=torch.int64)
        mm_embeds = torch.randn(4, 4)

        captured_logits_ids = []
        captured_mm_embeds = []

        def fake_logits_processor(
            input_ids, hidden_states, lm_head, logits_metadata, aux, **kwargs
        ):
            captured_logits_ids.append(input_ids.clone())
            captured_mm_embeds.append(logits_metadata.mm_input_embeds)
            return SimpleNamespace(next_token_logits=hidden_states)

        model = SimpleNamespace(
            pp_group=SimpleNamespace(is_last_rank=True),
            capture_aux_hidden_states=False,
            lm_head=object(),
            logits_processor=fake_logits_processor,
        )
        runner = SimpleNamespace(
            prefill_cp_bcg_input=SimpleNamespace(live_local_tokens=2),
            model_runner=SimpleNamespace(model=model),
            _prefill_forward_context=lambda *a, **kw: nullcontext(),
            backend=SimpleNamespace(replay=lambda *a, **kw: torch.ones(3, 4)),
        )
        live_batch = SimpleNamespace(
            input_ids=live_ids,
            mm_input_embeds=None,
            contains_mm_inputs=lambda: True,
        )
        static_batch = SimpleNamespace(
            input_ids=static_ids,
            mm_input_embeds=mm_embeds,
        )

        with (
            patch(
                "sglang.srt.layers.cp.bcg.bcg.cp_gather_after_forward",
                return_value=torch.ones(6, 4),
            ),
            patch("torch.cuda.current_stream", return_value=None),
        ):
            execute_prefill_cp_bcg(runner, live_batch, static_batch, 6, 4)

        self.assertEqual(len(captured_logits_ids), 1)
        torch.testing.assert_close(
            captured_logits_ids[0], torch.tensor([1, _IM_TOKEN_ID, 3, 4])
        )
        # Scheduler's live input_ids must NOT be mutated.
        self.assertEqual(int(live_ids[1].item()), _MM_SENTINEL)
        # mm_input_embeds propagated for speculative decoding tails.
        self.assertIs(captured_mm_embeds[0], mm_embeds)


if __name__ == "__main__":
    unittest.main()
