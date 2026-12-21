"""Gemma suppression must mask global token ids before TP2 token selection."""

import datetime
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import Gemma4Config, Gemma4TextConfig

from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    LogitsProcessorOutput,
    configure_deferred_decode_logits,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.srt.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration
from sglang.srt.runtime_context import get_parallel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

register_cpu_ci(est_time=20, suite="base-a-test-cpu")


def _processor():
    with (
        published_topology(),
        patch.object(logits_processor, "get_parallel", get_parallel),
    ):
        processor = LogitsProcessor(SimpleNamespace(vocab_size=8), skip_all_gather=True)
    processor.defer_decode_gather = True
    processor.defer_decode_gather_available = True
    processor.beam_trie_output_head = None
    processor.vocab_size = 8
    processor.valid_vocab_size = None
    processor.use_row_gather = False
    processor.final_logit_softcapping = None
    processor._lm_head_vp_group = None
    return processor


def _all_gather(local, world):
    peers = [torch.empty_like(local) for _ in range(world)]
    dist.all_gather(peers, local)
    return peers


def _suppression_worker(rank, world, rendezvous):
    torch.set_num_threads(1)
    dist.init_process_group(
        "gloo",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=30),
    )
    try:
        full = torch.tensor([[0.0, 1.0, 9.0, 3.0, 4.0, 5.0, 10.0, 7.0]])
        local = full[:, rank * 4 : (rank + 1) * 4].contiguous()
        processor = _processor()
        processor.do_tensor_parallel_all_gather = True
        processor.do_tensor_parallel_all_gather_dp_attn = False
        processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = False
        processor.defer_verify_gather = False
        processor.verify_lm_head = processor.final_logit_softcapping = (
            processor.logit_scale
        ) = None
        processor._gather_dp_attn_hidden_states = lambda hidden, metadata: (
            hidden,
            hidden,
        )
        processor._compute_lm_head = lambda *a, **kw: local
        processor._logits_gatherer = lambda x: torch.cat(_all_gather(x, world), -1)
        # Substitute the CPU device gate; all authorization and real full-logit
        # gather/copy behavior still run through the producing processor.
        processor._can_defer_decode_gather = lambda *a: processor.defer_decode_gather
        processor._can_use_tp_lm_head_all_to_all = lambda *a: False
        config = Gemma4Config(
            text_config=Gemma4TextConfig(
                vocab_size=8,
                hidden_size=4,
                intermediate_size=8,
                num_hidden_layers=0,
                num_attention_heads=1,
                num_key_value_heads=1,
            ),
            language_model_only=True,
            eoi_token_id=2,
            eoa_token_id=6,
            eoa_token_index=6,
        )
        decoder = torch.nn.Module()
        decoder.embed_tokens = torch.nn.Embedding(8, 4)
        decoder.tie_weights = lambda: None
        with (
            published_topology(),
            get_parallel().override(
                pp_group=SimpleNamespace(
                    world_size=1, is_first_rank=False, is_last_rank=True
                )
            ),
            patch(
                "sglang.srt.models.gemma4_unified.Gemma4TextModel", return_value=decoder
            ),
            patch("sglang.srt.models.gemma4_mm.Gemma4TextModel", return_value=decoder),
        ):
            model = Gemma4UnifiedForConditionalGeneration(config)
            child = Gemma4ForConditionalGeneration(config)
        model.logits_processor = processor
        child.logits_processor = processor
        model.capable_child = child
        metadata = SimpleNamespace(
            forward_mode=ForwardMode.DECODE,
            next_token_logits_buffer=None,
            logits_in_lm_head_dtype=False,
            decode_deferred_gather=False,
        )
        with (
            envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True),
            patch.object(
                Gemma4ForConditionalGeneration,
                "supports_deferred_decode_logits",
                True,
                create=True,
            ),
            patch.object(
                logits_processor,
                "get_forward",
                return_value=SimpleNamespace(scoped=lambda **kw: nullcontext()),
            ),
        ):
            assert not configure_deferred_decode_logits(model)
            logits = processor._get_logits(torch.ones(1, 4), None, metadata)
            assert not metadata.decode_deferred_gather
            output = LogitsProcessorOutput(next_token_logits=logits)
            with patch.object(
                Gemma4ForConditionalGeneration, "forward", return_value=output
            ):
                actual = model()
            assert actual.next_token_logits.shape == (1, 8)
            assert actual.next_token_logits_shard is None
            expected = full.clone()
            expected[:, [2, 6]] = torch.finfo(expected.dtype).min
            torch.testing.assert_close(actual.next_token_logits, expected)
            assert actual.next_token_logits.argmax(-1).tolist() == [7]
    finally:
        dist.destroy_process_group()


class TestProducingModelCapability(CustomTestCase):
    @unittest.skipUnless(
        dist.is_available() and dist.is_gloo_available(), "CPU Gloo required"
    )
    def test_actual_suppression_model_under_tp2_flag(self):
        """Global ids 2/6 must be masked so token 7 wins on both TP ranks."""
        with tempfile.TemporaryDirectory() as directory:
            mp.spawn(
                _suppression_worker,
                args=(2, str(Path(directory) / "rendezvous")),
                nprocs=2,
                join=True,
            )


if __name__ == "__main__":
    unittest.main()
