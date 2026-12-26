"""Native decode shards cross real TP collectives and changed-input graph replay.

The model body and LM head, the logits gatherer, DP-attention hidden-state
gathering and the forward/parallel accessors are substituted. The producing-model
contract, logits processing, startup agreement and sampling run their actual
implementations.
"""

import dataclasses
import datetime
import sys
import tempfile
from contextlib import ExitStack, nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from sglang.kernels.ops.activation.softcap import softcap_to_float32_logits
from sglang.srt.environ import envs
from sglang.srt.layers import logits_processor
from sglang.srt.layers.logits_processor import (
    LogitsMetadata,
    LogitsProcessorOutput,
    initialize_deferred_decode_logits,
)
from sglang.srt.layers.sampler import Sampler
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.gpt_oss import GptOssForCausalLM
from sglang.srt.runtime_context import get_parallel
from sglang.srt.sampling.logit_bias import LogitBiasRows
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import published_topology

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
    with (
        published_topology(),
        patch.object(logits_processor, "get_parallel", get_parallel),
        get_parallel().override(
            pp_group=SimpleNamespace(
                world_size=1, is_first_rank=True, is_last_rank=True
            )
        ),
        patch(
            "sglang.srt.models.gpt_oss.GptOssModel", return_value=torch.nn.Identity()
        ),
        patch(
            "sglang.srt.models.gpt_oss.ParallelLMHead", return_value=torch.nn.Identity()
        ),
    ):
        model = model_class(SimpleNamespace(vocab_size=vocab, hidden_size=4))
        processor = model.logits_processor
        lm_head = VocabParallelEmbedding(
            num_embeddings=local.shape[1] * group.world_size,
            embedding_dim=4,
            enable_tp=False,
        )
    processor.defer_decode_gather_available = True
    processor.defer_decode_gather = False
    processor.use_row_gather = False
    processor.vocab_size = vocab
    processor.valid_vocab_size = None
    processor.final_logit_softcapping = cap
    processor.beam_trie_output_head = None
    processor._lm_head_vp_group = None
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
    x = torch.full((4, width * 2), -8.0, device="cuda")
    # Cross-rank ties, first NaN, saturated softcap, partial chunks, and padding.
    x[0, 7] = x[0, width + 1] = 2.0
    x[1, 11] = x[1, width + 2] = float("nan")
    x[2, 13], x[2, width + 3] = 1024.0, 2048.0
    x[3, 19], x[3, width + 4] = 30.000001, 30.0
    if changed:
        x[0, 7] = -9.0
        x[1, 11] = 1.0
        x[2, 13] = -1.0
        x[3, width + 4] = 31.0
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
            with (
                published_topology(),
                get_parallel().override(
                    tp_group=SimpleNamespace(device_group=dist.group.WORLD)
                ),
            ):
                sampler = Sampler()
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
                # A peer-token edit must replace the unedited global tie winner.
                info = SamplingBatchInfo(
                    vocab_size=vocab,
                    device="cuda",
                    facts=SamplingFacts(all_greedy=True, logit_bias=True),
                )
                info.logit_bias = LogitBiasRows(
                    rows=torch.tensor([0], device="cuda"),
                    token_ids=torch.tensor([width + 1], device="cuda"),
                    values=torch.tensor([100.0], device="cuda"),
                )
                biased_batch = SimpleNamespace(**vars(batch))
                biased_batch.sampling_info = info
                biased_batch.positions = batch.positions[:1]
                biased_batch.top_logprobs_nums = batch.top_logprobs_nums[:1]
                biased_batch.token_ids_logprobs = batch.token_ids_logprobs[:1]
                biased = dataclasses.replace(
                    cached,
                    next_token_logits_shard=cached.next_token_logits_shard[:1],
                )
                with patch.object(
                    dist, "all_reduce", side_effect=AssertionError("per-step agreement")
                ):
                    ids = pipeline.sample(
                        biased, biased_batch, observer=None, graph_token_ids=None
                    )
                assert ids.tolist() == [width + 1]
                assert cached.next_token_logits_shard.data_ptr() == local.data_ptr()
                assert cached.next_token_logits_deferred_processor is processor
    except BaseException:
        # A peer may still wait in a collective that needs this rank; tearing the
        # group down here would block both. Exit so mp.spawn reports the error.
        raise
    else:
        # Release the graph that captured collectives first: on some RCCL
        # versions the communicator shutdown otherwise waits for it forever.
        del graph
        torch.cuda.synchronize()
        dist.destroy_process_group()


def test_native_tp_decode_graph_replay():
    with tempfile.TemporaryDirectory() as directory:
        mp.spawn(
            _worker, args=(2, str(Path(directory) / "rendezvous")), nprocs=2, join=True
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
