"""Native decode shards cross real TP collectives and changed-input graph replay.

Only the terminal LM-head computation is substituted. The producing-model
contract, logits processing, startup agreement, sampling and suppression hook
run their actual implementations.
"""

import dataclasses
import datetime
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.activation.softcap import softcap_to_float32_logits
from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessor,
    LogitsProcessorOutput,
    initialize_deferred_decode_logits,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.gemma4_mm import Gemma4ForConditionalGeneration
from sglang.srt.models.gemma4_unified import Gemma4UnifiedForConditionalGeneration
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(est_time=90, stage="base-b", runner_config="2-gpu-large-amd")

pytestmark = pytest.mark.skipif(
    not torch.version.hip or torch.cuda.device_count() < 2,
    reason="HIP and two devices required",
)


class _Group:
    def __init__(self, rank, world, cpu_group):
        self.rank_in_group = rank
        self.world_size = world
        self.cpu_group = cpu_group

    def all_gather_into_tensor(self, output, local):
        dist.all_gather_into_tensor(output, local)


def _producer(model_class, local, vocab, cap, group):
    model = model_class.__new__(model_class)
    torch.nn.Module.__init__(model)
    processor = LogitsProcessor.__new__(LogitsProcessor)
    torch.nn.Module.__init__(processor)
    processor.defer_decode_gather_available = True
    processor.defer_decode_gather = False
    processor.use_row_gather = False
    processor.vocab_size = vocab
    processor.final_logit_softcapping = cap
    processor.beam_trie_output_head = None
    processor.do_tensor_parallel_all_gather = True
    processor.do_tensor_parallel_all_gather_dp_attn = False
    processor.use_attn_tp_group = processor.use_tp_lm_head_all_to_all = False
    processor.defer_verify_gather = False
    processor.verify_lm_head = processor.logit_scale = None
    processor._gather_dp_attn_hidden_states = lambda hidden, meta: (hidden, hidden)
    processor._compute_lm_head = lambda *a, **kw: local

    def gather_full(x):
        peers = torch.empty(
            (group.world_size, *x.shape), dtype=x.dtype, device=x.device
        )
        group.all_gather_into_tensor(peers.view(-1, x.shape[1]), x)
        return peers.movedim(0, 1).reshape(x.shape[0], -1)

    processor._logits_gatherer = gather_full
    model.logits_processor = processor
    lm_head = VocabParallelEmbedding.__new__(VocabParallelEmbedding)
    torch.nn.Module.__init__(lm_head)
    lm_head.shard_indices = SimpleNamespace(num_added_elements_padded=0)
    lm_head.num_embeddings_padded = local.shape[1] * group.world_size
    hidden = torch.ones(local.shape[0], 4, device=local.device)

    def produce():
        metadata = LogitsMetadata(forward_mode=ForwardMode.DECODE)
        logits = processor._get_logits(hidden, lm_head, metadata)
        return LogitsProcessorOutput(
            next_token_logits=None if metadata.decode_deferred_gather else logits,
            next_token_logits_shard=logits if metadata.decode_deferred_gather else None,
            next_token_logits_deferred_processor=(
                processor if metadata.decode_deferred_gather else None
            ),
        )

    return model, processor, produce


def _inputs(width, changed=False):
    x = torch.full((6, width * 2), -8.0, device="cuda")
    # Cross-rank ties, first NaN, saturated softcap, partial chunks, and padding.
    x[0, 7] = x[0, width + 1] = 2.0
    x[1, 11] = x[1, width + 2] = float("nan")
    x[2, 13], x[2, width + 3] = 1024.0, 2048.0
    x[3, 19], x[3, width + 4] = 30.000001, 30.0
    x[4].fill_(float("-inf"))
    x[5, width - 1] = 3.0
    if changed:
        x[0, 7] = -9.0
        x[1, 11] = 1.0
        x[2, 13] = -1.0
        x[3, width + 4] = 31.0
        x[4, width + 9] = 4.0
        x[5, width + 10] = 5.0
    x[:, -7:] = float("nan")
    return x


def _baseline(full, vocab, cap):
    reference = torch.empty(
        (full.shape[0], vocab), dtype=torch.float32, device=full.device
    )
    if cap:
        softcap_to_float32_logits(full[:, :vocab], cap, reference)
    else:
        reference.copy_(full[:, :vocab])
    return reference.argmax(-1)


def _worker(rank, world, rendezvous):
    torch.cuda.set_device(rank)
    dist.init_process_group(
        "nccl",
        init_method=f"file://{rendezvous}",
        rank=rank,
        world_size=world,
        timeout=datetime.timedelta(seconds=120),
    )
    cpu_group = dist.new_group(backend="gloo")
    group = _Group(rank, world, cpu_group)
    try:
        with ExitStack() as stack:
            stack.enter_context(
                patch.object(
                    logits_processor,
                    "get_parallel",
                    return_value=SimpleNamespace(tp_group=group, tp_size=world),
                )
            )
            stack.enter_context(
                patch.object(
                    logits_processor,
                    "get_forward",
                    return_value=SimpleNamespace(scoped=lambda **kw: nullcontext()),
                )
            )
            stack.enter_context(patch("sglang.srt.layers.sampler._use_aiter", False))
            stack.enter_context(
                patch("sglang.srt.layers.sampler.SYNC_TOKEN_IDS_ACROSS_TP", False)
            )
            for name in (
                "SGLANG_SANITIZE_NAN_LOGITS",
                "SGLANG_ENABLE_NAN_LOGITS_CHECK",
                "SGLANG_ENABLE_ASYNC_ASSERT",
                "SGLANG_TRACE_LOGITS_E2E",
                "SGLANG_TRACE_LOGITS_E2E_SYNC",
            ):
                stack.enter_context(getattr(envs, name).override(False))
            stack.enter_context(envs.SGLANG_ENABLE_SHARDED_GREEDY_DECODE.override(True))
            sampler = Sampler.__new__(Sampler)
            torch.nn.Module.__init__(sampler)
            batch = SimpleNamespace(
                sampling_info=SamplingBatchInfo(
                    vocab_size=8191,
                    device="cuda",
                    facts=SamplingFacts(all_greedy=True),
                ),
                return_logprob=False,
                top_logprobs_nums=[0] * 4,
                token_ids_logprobs=[None] * 4,
                positions=torch.zeros(4, dtype=torch.int64, device="cuda"),
                forward_mode=ForwardMode.DECODE,
            )
            for cap in (None, 30.0):
                width, vocab = 4099, 8191
                full = _inputs(width)
                local = full[:, rank * width : (rank + 1) * width].contiguous()
                model, processor, produce = _producer(
                    GptOssForCausalLM, local, vocab, cap, group
                )
                with patch.object(dist, "all_reduce", wraps=dist.all_reduce) as agree:
                    allowed = initialize_deferred_decode_logits(
                        model, local_allowed=True
                    )
                    assert allowed and agree.call_count == 1
                pipeline = SamplingPipeline(
                    sampler=sampler, watermark=None, sharded_greedy_allowed=allowed
                )
                cached = produce()
                assert cached.next_token_logits is None
                assert cached.next_token_logits_shard.data_ptr() == local.data_ptr()

                def step():
                    # Match the graph runner's row slicing and ownership: consuming
                    # a per-replay output must leave the captured shard available.
                    output = dataclasses.replace(
                        cached,
                        next_token_logits_shard=cached.next_token_logits_shard[:4],
                    )
                    ids = pipeline.sample(
                        output, batch, observer=None, graph_token_ids=None
                    )
                    assert output.next_token_logits_shard is None
                    assert output.next_token_logits_deferred_processor is None
                    return ids

                stream = torch.cuda.Stream()
                stream.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        step()
                torch.cuda.current_stream().wait_stream(stream)
                graph = torch.cuda.CUDAGraph()
                with patch.object(
                    dist, "all_reduce", side_effect=AssertionError("per-step agreement")
                ):
                    with torch.cuda.graph(graph, stream=stream):
                        captured_ids = step()
                    for changed in (False, True, False):
                        full = _inputs(width, changed)
                        local.copy_(full[:, rank * width : (rank + 1) * width])
                        graph.replay()
                        torch.testing.assert_close(
                            captured_ids,
                            _baseline(full[:4], vocab, cap),
                            rtol=0,
                            atol=0,
                        )
                assert cached.next_token_logits_shard.data_ptr() == local.data_ptr()
                assert cached.next_token_logits_deferred_processor is processor
                # Full-logit resolution on a fresh view retains the cached output.
                resolved = dataclasses.replace(cached)
                assert resolved.resolve_next_token_logits().shape == (6, vocab)
                assert (
                    resolved.resolve_next_token_logits() is resolved.next_token_logits
                )

                # One rank installs an inactive observer. Startup MIN selects full
                # logits for both ranks, including when that observer later activates.
                model, processor, produce = _producer(
                    GptOssForCausalLM, local, vocab, cap, group
                )
                observer = (
                    Mock(is_active=Mock(return_value=False)) if rank == 1 else None
                )
                allowed = initialize_deferred_decode_logits(
                    model, local_allowed=observer is None
                )
                assert not allowed and not processor.defer_decode_gather
                pipeline = SamplingPipeline(sampler=sampler, watermark=None)
                for active in (False, True):
                    if observer is not None:
                        observer.is_active.return_value = active
                    output = produce()
                    assert output.next_token_logits.shape == (6, vocab)
                    ids = pipeline.sample(
                        output, batch, observer=observer, graph_token_ids=None
                    )
                    torch.testing.assert_close(
                        ids, _baseline(full, vocab, cap), rtol=0, atol=0
                    )
                if observer is not None:
                    observer.before_grammar.assert_called_once()
                    assert observer.before_grammar.call_args.args[0].shape == (6, vocab)

            # A real suppression model must retain global-vocabulary indexing even
            # if an ancestor declares the capability. Use its actual forward hook.
            full = torch.arange(8, dtype=torch.float32, device="cuda").view(1, 8)
            local = full[:, rank * 4 : (rank + 1) * 4].contiguous()
            model, _, produce = _producer(
                Gemma4UnifiedForConditionalGeneration, local, 8, None, group
            )
            model.register_buffer("_suppress_idx", torch.tensor([2, 6], device="cuda"))
            with patch.object(
                Gemma4ForConditionalGeneration,
                "supports_deferred_decode_logits",
                True,
                create=True,
            ):
                assert not initialize_deferred_decode_logits(model, local_allowed=True)
                output = produce()
                with patch.object(
                    Gemma4ForConditionalGeneration, "forward", return_value=output
                ):
                    actual = model()
                expected = full.clone()
                expected[:, [2, 6]] = torch.finfo(expected.dtype).min
                torch.testing.assert_close(actual.next_token_logits, expected)
                assert actual.next_token_logits_shard is None
    finally:
        dist.destroy_process_group()


def test_native_tp_decode_graph_and_model_fallback():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(
            _worker, args=(2, str(Path(directory) / "rendezvous")), nprocs=2, join=True
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
