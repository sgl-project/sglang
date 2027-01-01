"""Image prefills replay the DeepSeek-V4.1 prefill-CP breakable CUDA graph."""

import unittest
from contextlib import ExitStack, contextmanager, nullcontext
from types import SimpleNamespace as NS
from unittest.mock import Mock, patch

import torch

from sglang.srt.environ import envs
from sglang.srt.layers.cp.bcg.bcg import PrefillCPBCGInput, execute_prefill_cp_bcg
from sglang.srt.layers.cp.bcg.dsv4_bcg import DSV4CPBCGInput, _extends_mm_span
from sglang.srt.layers.cp.interleave import InterleaveCPStrategy
from sglang.srt.layers.cp.padding import pad_logical_token_to_physical
from sglang.srt.managers.req_types import MM_PAD_SHIFT_VALUE, MultimodalInputs
from sglang.srt.managers.scheduler_components import dp_attn
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.model_interfaces import LanguageModelInputPreparation
from sglang.srt.model_executor.runner import prefill_cuda_graph_runner as pcgr
from sglang.srt.models.deepseek_v4 import DeepseekV4ForCausalLM
from sglang.srt.multimodal.modality import Modality
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")

IMAGE_ID = 129264
CP = "sglang.srt.layers.cp"
BCG = "sglang.srt.layers.cp.bcg.dsv4_bcg"


def _item(modality, offsets):
    return NS(
        modality=modality,
        offsets=offsets,
        is_image=lambda: modality == Modality.IMAGE,
        is_valid=lambda: True,
    )


def _mm(*items):
    return MultimodalInputs(mm_items=list(items))


@contextmanager
def cp_context(size, rank, lengths=(3, 6)):
    """Real interleave indexing and padding; only the runtime context is faked."""
    strategy = InterleaveCPStrategy(size)
    parallel = NS(attn_cp_size=size, attn_cp_rank=rank, attn_cp_group=None)
    batch = NS(
        forward_mode=ForwardMode.EXTEND,
        input_ids=torch.arange(1, sum(lengths) + 1),
        positions=torch.arange(sum(lengths)),
        extend_seq_lens_cpu=list(lengths),
        extend_prefix_lens_cpu=[0] * len(lengths),
        mm_inputs=None,
        mm_input_embeds=None,
        spec_info=None,
    )
    batch.attn_cp_metadata = strategy.build_metadata(
        sum(lengths), list(lengths), list(lengths)
    )
    with ExitStack() as stack:
        for module in ("base", "utils", "padding", "interleave"):
            stack.enter_context(
                patch(CP + "." + module + ".get_parallel", return_value=parallel)
            )
        stack.enter_context(patch(CP + ".utils.get_cp_strategy", return_value=strategy))
        stack.enter_context(
            patch(CP + ".padding.get_cp_padding_align_size", return_value=size)
        )
        stack.enter_context(
            patch(
                CP + ".utils.get_moe_a2a_backend", return_value=NS(is_none=lambda: True)
            )
        )
        pad_logical_token_to_physical(batch.attn_cp_metadata)
        yield strategy, batch


class _PreparedModel(NS, LanguageModelInputPreparation):
    pass


class TestImageSpans(CustomTestCase):
    def test_encoder_runs_only_for_spans_in_the_extend(self):
        image = _mm(_item(Modality.IMAGE, [(10, 25)]))
        cases = (
            # Prefix [0, 26) covers the image [10, 25].
            ([None, image], [0, 26], [4, 8], False),
            # Prefix [0, 25): the inclusive end 25 is still to compute.
            ([None, image], [0, 25], [4, 8], True),
            # Extend [2, 10) stops before the image starts.
            ([image], [2], [8], False),
            # Extend [2, 11) reaches its first token.
            ([image], [2], [9], True),
            # Items without offsets stay conservative.
            ([_mm()], [100], [10], True),
        )
        for mm_inputs, prefix, extend, expected in cases:
            with self.subTest(prefix=prefix, extend=extend):
                batch = NS(
                    mm_inputs=mm_inputs,
                    extend_prefix_lens_cpu=prefix,
                    extend_seq_lens_cpu=extend,
                )
                self.assertEqual(_extends_mm_span(batch), expected)


def _runner(*, cp=True, vision=True, image_replay=True):
    cp_input = DSV4CPBCGInput(input_embeds=torch.empty(0), positions=torch.empty(0))
    cp_input.supports_image_inputs = lambda: image_replay
    return NS(
        enable_cp_bcg_capture=cp,
        prefill_cp_bcg_input=cp_input,
        model_runner=NS(model=NS(vision=object() if vision else None)),
    )


class TestSharedGate(CustomTestCase):
    def test_gate_keeps_only_unembeddable_inputs_eager(self):
        image = _mm(_item(Modality.IMAGE, [(0, 3)]))
        video = _mm(_item(Modality.VIDEO, [(0, 3)]))
        cases = (
            (dict(), [None, image], False),
            (dict(), [None, None], False),
            (dict(), None, False),
            (dict(cp=False), [image], False),
            (dict(vision=False), [image], False),
            (dict(image_replay=False), [image], True),
            (dict(), [video], True),
            (dict(), [image, video], True),
        )
        for runner_kwargs, mm_inputs, expected in cases:
            with self.subTest(runner=runner_kwargs, mm=mm_inputs):
                self.assertEqual(
                    pcgr.cp_bcg_keeps_mm_eager(_runner(**runner_kwargs), mm_inputs),
                    expected,
                )
        self.assertFalse(
            PrefillCPBCGInput(
                input_embeds=torch.empty(0), positions=torch.empty(0)
            ).supports_image_inputs()
        )
        for enabled in (False, True):
            with envs.SGLANG_OPT_DSV41_CP_BCG_IMAGE_REPLAY.override(enabled):
                self.assertEqual(
                    DSV4CPBCGInput(
                        input_embeds=torch.empty(0), positions=torch.empty(0)
                    ).supports_image_inputs(),
                    enabled,
                )

    def test_vote_passes_the_batch_inputs_to_the_shared_gate(self):
        mm_inputs = [None, _mm(_item(Modality.IMAGE, [(0, 3)]))]
        runner = pcgr.PrefillCudaGraphRunner.__new__(pcgr.PrefillCudaGraphRunner)
        runner._backend_vote_prefill_cuda_graph = None
        runner.enable_lora = False
        runner.max_context_size = None
        runner.max_seq_len = None
        runner.can_replay_locally = Mock(return_value=True)
        batch = NS(
            forward_mode=ForwardMode.EXTEND,
            input_embeds=None,
            replace_embeds=None,
            prefix_lens=[0, 0],
            return_logprob=False,
            multimodal_inputs=mm_inputs,
            batch_size=lambda: 2,
            encoder_swa_reset=None,
            has_bidir_reqs=False,
            seq_lens_cpu=torch.tensor([229, 229]),
        )
        with patch.object(
            dp_attn, "PrefillCudaGraphRunner", pcgr.PrefillCudaGraphRunner
        ):
            dp_attn._local_prefill_cuda_graph_vote(
                local_batch=batch,
                num_tokens=458,
                prefill_graph_runner=runner,
                coordinated_prefill=True,
                breakable_prefill=True,
                spec_algorithm=NS(is_none=lambda: True),
                model_config=object(),
            )
        self.assertIs(
            runner.can_replay_locally.call_args.kwargs["mm_inputs"], mm_inputs
        )


class TestImageReplayInputs(CustomTestCase):
    def test_prepare_embeds_images_and_remaps_ids_across_replays(self):
        raw_ids = torch.tensor(
            [
                7,
                8,
                9,
                MM_PAD_SHIFT_VALUE + 11,
                MM_PAD_SHIFT_VALUE + 11,
                10,
                MM_PAD_SHIFT_VALUE + 23,
            ]
        )
        model_ids = torch.tensor([7, 8, 9, IMAGE_ID, IMAGE_ID, 10, IMAGE_ID])
        image_embeds = torch.arange(14, dtype=torch.float32).reshape(7, 2) + 500.0
        for backend_name in ("none", "megamoe"):
            with (
                self.subTest(backend=backend_name),
                cp_context(2, 1) as (strategy, batch),
            ):
                model = _PreparedModel(
                    vision=object(),
                    config=NS(image_token_id=IMAGE_ID),
                    get_input_embeddings=lambda: (
                        lambda ids: torch.stack([ids.float(), ids.float() + 1], -1)
                    ),
                )

                def prepare_mm(ids, fb):
                    fb.mm_input_embeds = image_embeds
                    return image_embeds

                model._prepare_mm_embeddings = Mock(side_effect=prepare_mm)
                model.prepare_language_model_inputs = lambda ids, fb, emb=None: (
                    DeepseekV4ForCausalLM.prepare_language_model_inputs(
                        model, ids, fb, emb
                    )
                )
                runner = NS(
                    max_num_tokens=16,
                    device="cpu",
                    model_runner=NS(
                        model=model,
                        model_config=NS(hidden_size=2),
                        dtype=torch.float32,
                    ),
                )

                def prepare_metadata(fb):
                    fb.attn_cp_metadata = strategy.build_metadata(
                        int(fb.extend_num_tokens), None, fb.extend_seq_lens_cpu
                    )
                    pad_logical_token_to_physical(fb.attn_cp_metadata)

                batch.out_cache_loc = torch.arange(len(batch.input_ids))
                batch.extend_num_tokens = len(batch.input_ids)
                batch.num_token_non_padded = None
                backend = NS(is_none=lambda name=backend_name: name == "none")
                with (
                    patch(BCG + ".get_cp_strategy", return_value=strategy),
                    patch(BCG + ".get_moe_a2a_backend", return_value=backend),
                    patch(BCG + ".prepare_cp_forward", side_effect=prepare_metadata),
                ):
                    cp_input = DSV4CPBCGInput.create(runner)
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=True)
                    embeds_ptr = batch.input_embeds.data_ptr()
                    ids_ptr = batch.cp_input_ids.data_ptr()
                    global_ptr = batch.input_ids_global.data_ptr()

                    # A text request and an uncached image request.
                    image = _mm(_item(Modality.IMAGE, [(0, 3)]))
                    batch.input_ids = raw_ids.clone()
                    batch.positions = torch.arange(7)
                    batch.extend_prefix_lens_cpu = [0, 0]
                    batch.extend_seq_lens_cpu = [3, 4]
                    batch.extend_num_tokens = 7
                    batch.mm_inputs = [None, image]
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=False)
                    model._prepare_mm_embeddings.assert_called_once()
                    self.assertEqual(batch.input_embeds.data_ptr(), embeds_ptr)
                    self.assertEqual(batch.cp_input_ids.data_ptr(), ids_ptr)
                    self.assertEqual(batch.input_ids_global.data_ptr(), global_ptr)
                    # Scheduler hashes stay in input_ids for the Engram hasher.
                    torch.testing.assert_close(batch.input_ids, raw_ids)
                    torch.testing.assert_close(
                        cp_input.logits_input_ids(batch), model_ids
                    )
                    torch.testing.assert_close(
                        batch.cp_input_ids[: len(model_ids[1::2])], model_ids[1::2]
                    )
                    torch.testing.assert_close(
                        batch.input_embeds[: len(model_ids[1::2])], image_embeds[1::2]
                    )
                    self.assertFalse(
                        (batch.input_ids_global >= MM_PAD_SHIFT_VALUE).any().item()
                    )
                    self.assertIs(batch.mm_input_embeds, image_embeds)

                    # A follow-up turn whose image the prefix already covers.
                    model._prepare_mm_embeddings.reset_mock()
                    followup = torch.tensor([21, 22, 23, 24])
                    batch.input_ids = followup.clone()
                    batch.positions = torch.arange(16, 20)
                    batch.extend_prefix_lens_cpu = [16]
                    batch.extend_seq_lens_cpu = [4]
                    batch.extend_num_tokens = 4
                    batch.mm_inputs = [image]
                    batch.mm_input_embeds = None
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=False)
                    model._prepare_mm_embeddings.assert_not_called()
                    self.assertIsNone(batch.mm_input_embeds)
                    torch.testing.assert_close(
                        cp_input.logits_input_ids(batch), followup
                    )

                    # Text-only replays keep the scheduler IDs for logits.
                    batch.mm_inputs = None
                    cp_input.prepare(runner, batch, static_num_tokens=9, capture=False)
                    self.assertIsNone(cp_input.model_global_input_ids)
                    self.assertIs(cp_input.logits_input_ids(batch), batch.input_ids)

    def test_replay_logits_read_the_model_ids(self):
        raw_ids = torch.tensor([5, MM_PAD_SHIFT_VALUE + 99, 6, 7])
        model_ids = torch.tensor([5, IMAGE_ID, 6, 7])
        cp_input = DSV4CPBCGInput(
            input_embeds=torch.zeros((4, 2)),
            positions=torch.zeros(4, dtype=torch.int64),
            model_global_input_ids=model_ids,
        )
        cp_input.live_local_tokens = 2
        model = NS(
            pp_group=NS(is_last_rank=True),
            capture_aux_hidden_states=False,
            lm_head=object(),
            logits_processor=Mock(return_value=NS()),
        )
        runner = NS(
            prefill_cp_bcg_input=cp_input,
            model_runner=NS(model=model),
            _prefill_forward_context=lambda *a, **kw: nullcontext(),
            backend=NS(replay=Mock(return_value=torch.ones((2, 2)))),
        )
        batch = NS(input_ids=raw_ids, attn_cp_metadata=None)
        with (
            patch(
                "sglang.srt.layers.cp.bcg.bcg.cp_gather_after_forward",
                return_value=torch.ones((4, 2)),
            ),
            patch(
                "sglang.srt.layers.cp.bcg.bcg.torch.cuda.current_stream",
                return_value=None,
            ),
        ):
            execute_prefill_cp_bcg(runner, batch, batch, 4, 4)
        torch.testing.assert_close(model.logits_processor.call_args.args[0], model_ids)


if __name__ == "__main__":
    unittest.main()
