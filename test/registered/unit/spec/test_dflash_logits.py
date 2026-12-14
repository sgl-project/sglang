import contextlib
import sys
import tempfile
import threading
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import msgspec
import pytest
import torch
from transformers import LlamaConfig

from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.models.dflash import (
    CandidateSelector,
    DFlash2DraftModel,
    _grouped_conv,
)
from sglang.srt.runtime_context import SpawnRanks, create_context, use_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.srt.speculative.dflash_utils import (
    block_accept_tokens,
    parse_dflash_draft_config,
)
from sglang.srt.speculative.domino_utils import corrector_unary_scores
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=30, suite="base-a-test-cpu")


def _sampling_params_table(num_rows, device):
    from sglang.srt.sampling import sampling_params_pool as sp_pool

    with patch.object(sp_pool, "num_watermark_fields", return_value=0):
        return sp_pool.SamplingParamsTable(num_rows, device)


def _tagged_selector_model(shift_label, observed):
    """Use row tags as candidate IDs so choosing a wrong row changes tokens."""

    def compute_candidates(hidden):
        observed["candidate_hidden"] = hidden.clone()
        return hidden[:, :1].long(), hidden[:, :1].float()

    def build_lattice(**kwargs):
        observed["selector_hidden"] = kwargs["hidden_states"].clone()
        observed["anchor_ids"] = kwargs["anchor_token_ids"].clone()
        return kwargs["unary_logits"].unsqueeze(-2)

    def sample_path(**kwargs):
        candidates = kwargs["candidate_ids"]
        return candidates[..., 0], torch.ones_like(candidates, dtype=torch.float32)

    return SimpleNamespace(
        lm_head=None,
        shift_label=shift_label,
        candidate_selector=SimpleNamespace(
            top_k=1, build_lattice=build_lattice, sample_path=sample_path
        ),
        compute_candidates=compute_candidates,
    )


@pytest.mark.parametrize("path", ["lattice", "eager", "graph_sampler"])
@pytest.mark.parametrize(
    "shift_label, positions",
    [(True, [0, 1, 2]), (False, [1, 2, 3]), (None, [1, 2, 3])],
    ids=["shifted", "unshifted", "legacy"],
)
def test_selector_prediction_rows_follow_shift_label(path, shift_label, positions):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    hidden = torch.arange(16, dtype=torch.float32).view(2, 4, 2)
    block_ids = torch.tensor([[91, 0, 0, 0], [92, 0, 0, 0]])
    observed = {}
    model = _tagged_selector_model(shift_label, observed)
    if path == "lattice":
        candidates, _ = worker_mod._selector_lattice(model, hidden, block_ids[:, 0])
        tokens = candidates[..., 0]
    elif path == "eager":
        worker = SimpleNamespace(
            draft_model=model,
            selector=model.candidate_selector,
            block_size=4,
            _selector_sampling_enabled=False,
            _selector_sample=None,
            _acceptance_estimator=None,
            _fused_select=None,
        )
        tokens = worker_mod.DFlashWorkerV2._propose_selector_block(
            worker,
            draft_logits_output=SimpleNamespace(hidden_states=hidden.view(-1, 2)),
            bs=2,
            lm_head=object(),
            anchor_token_ids=block_ids[:, 0],
            sampling_info=SamplingBatchInfo.greedy(2, vocab_size=8, device="cpu"),
        )
    else:
        sampler = worker_mod._SelectorDraftSampler(
            draft_model=model,
            block_size=4,
            max_bs=2,
            device="cpu",
            sampling_enabled=False,
            sampling_params_table=_sampling_params_table(2, "cpu"),
        )
        slots = torch.arange(2)
        sampler(hidden.view(-1, 2), block_ids.flatten(), slots)
        tokens = sampler.out.view(2, 3)

    expected = hidden[:, positions]
    torch.testing.assert_close(tokens, expected[..., 0].long())
    torch.testing.assert_close(observed["candidate_hidden"], expected.reshape(-1, 2))
    torch.testing.assert_close(observed["selector_hidden"], expected)
    torch.testing.assert_close(observed["anchor_ids"], block_ids[:, 0])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize(
    "shift_label, positions",
    [(True, [0, 1, 2]), (False, [1, 2, 3])],
    ids=["shifted", "unshifted"],
)
def test_selector_prediction_rows_in_cuda_graph(shift_label, positions):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    hidden = torch.arange(16, dtype=torch.float32, device="cuda").view(2, 4, 2)
    block_ids = torch.tensor([[91, 0, 0, 0], [92, 0, 0, 0]], device="cuda")
    observed = {}
    sampler = worker_mod._SelectorDraftSampler(
        draft_model=_tagged_selector_model(shift_label, observed),
        block_size=4,
        max_bs=2,
        device="cuda",
        sampling_enabled=False,
        sampling_params_table=_sampling_params_table(2, "cuda"),
    )
    slots = torch.arange(2, device="cuda")
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            sampler(hidden.view(-1, 2), block_ids.flatten(), slots)
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampler(hidden.view(-1, 2), block_ids.flatten(), slots)

    # Replay must read fresh rows and anchors, not warmup/capture values.
    hidden.add_(100)
    block_ids[:, 0].add_(1)
    graph.replay()
    expected = hidden[:, positions]
    torch.testing.assert_close(sampler.out.view(2, 3), expected[..., 0].long())
    torch.testing.assert_close(observed["candidate_hidden"], expected.reshape(-1, 2))
    torch.testing.assert_close(observed["selector_hidden"], expected)
    torch.testing.assert_close(observed["anchor_ids"], block_ids[:, 0])


def test_dflash_unary_logit_transform():
    logits = torch.tensor([[-100.0, 0.0, 100.0]], dtype=torch.bfloat16)
    for fields in ({}, {"output_multiplier": 0.2, "final_logit_softcapping": 20.0}):
        config = parse_dflash_draft_config(
            draft_hf_config={
                "num_hidden_layers": 5,
                "dflash_config": {
                    "selector_rank": 256,
                    "selector_top_k": 16,
                    **fields,
                },
            }
        )
        actual = DFlash2DraftModel._transform_unary_logits(
            SimpleNamespace(draft_config=config), logits
        )
        expected = logits.float() * config.output_multiplier
        if config.final_logit_softcapping is not None:
            expected = torch.tanh(expected / config.final_logit_softcapping)
            expected *= config.final_logit_softcapping
        torch.testing.assert_close(actual, expected)


def test_selector_greedy_row_walk_is_deterministic_in_a_mixed_batch():
    """A greedy row walks the argmax, so the q it hands verify has to be the point
    mass there. Greedy reaches the selector as top_k=1 with the temperature reset
    to 1.0, so a softmax q stays a real distribution and verify would
    rejection-sample a deterministic request against it. The row must also not
    depend on who else is in the batch."""
    selector = CandidateSelector(hidden_size=4, vocab_size=16, state_rank=2, top_k=4)
    torch.manual_seed(1)
    candidate_ids = torch.randint(0, 16, (2, 3, 4))
    scores = torch.randn(2, 3, 4, 4)
    uniforms = torch.tensor([[0.2, 0.7, 0.4], [0.8, 0.1, 0.6]])
    temperatures = torch.tensor([1.0, 0.7])
    greedy_mask = torch.tensor([True, False])

    mixed_tokens, mixed_q = selector.sample_path(
        candidate_ids=candidate_ids,
        scores=scores,
        uniforms=uniforms,
        temperatures=temperatures,
        greedy_mask=greedy_mask,
    )
    assert torch.all((mixed_q[0] == 0) | (mixed_q[0] == 1))
    for row in range(2):
        tokens, q_rows = selector.sample_path(
            candidate_ids=candidate_ids[row : row + 1],
            scores=scores[row : row + 1],
            uniforms=uniforms[row : row + 1],
            temperatures=temperatures[row : row + 1],
            greedy_mask=greedy_mask[row : row + 1],
        )
        torch.testing.assert_close(mixed_tokens[row], tokens[0])
        torch.testing.assert_close(mixed_q[row], q_rows[0])


def test_selector_rejects_a_quantized_target_lm_head():
    """The candidate matmuls read the lm_head weight directly, so a packed or
    absent weight would be read as if it were dense."""
    model = SimpleNamespace(
        lm_head=SimpleNamespace(weight=torch.empty(8, 4, dtype=torch.int8)),
        candidate_selector=SimpleNamespace(top_k=4),
        merge_candidates_fused=False,
        hot_head_weight=None,
    )
    with pytest.raises(RuntimeError, match="requires a dense"):
        DFlash2DraftModel.compute_candidates(model, torch.randn(2, 4))


class _FakeQuantMethod:
    """Projects through a captured dense weight, asserting the packed-head
    call contract (packed dtype, no bias). The padded tail comes out as
    dominant garbage so a masking regression surfaces as wrong candidates."""

    def __init__(self, dense_weight, num_padded):
        self.dense_weight = dense_weight
        self.num_padded = num_padded
        self.called = False

    def apply(self, layer, x, bias):
        self.called = True
        assert layer.weight.dtype == torch.int8
        assert bias is None
        logits = torch.matmul(x, self.dense_weight.T)
        pad = logits.new_full((logits.shape[0], self.num_padded), 100.0)
        full = torch.cat([logits, pad], dim=-1)
        # A strided view, like a kernel writing into a wider workspace: the
        # projection must materialize it before flashinfer's radix top-k.
        return torch.stack([full, full], dim=-1)[..., 0]


# A head that is not vocab-sharded keeps the local path under any TP.
@pytest.mark.parametrize("draft_tp_size", [1, 2])
def test_selector_projects_a_quantized_target_lm_head_through_its_quant_method(
    monkeypatch, draft_tp_size
):
    """Packed head weights must be projected through their quantization method,
    with the padded-vocab tail masked out of the top-k on contiguous logits:
    flashinfer's radix top-k only reads dense rows, so a plain crop view would
    be copied on any padded vocab."""
    torch.manual_seed(0)
    hidden = torch.randn(2, 4)
    dense_weight = torch.randn(6, 4)

    quant_method = _FakeQuantMethod(dense_weight, num_padded=2)
    lm_head = SimpleNamespace(
        # Mimic a 2:1 packed head and two padded vocabulary rows.
        weight=torch.empty(8, 2, dtype=torch.int8),
        quant_method=quant_method,
        org_vocab_size=6,
        tp_size=1,
    )
    model = SimpleNamespace(
        lm_head=lm_head,
        candidate_selector=SimpleNamespace(top_k=4),
        _transform_unary_logits=lambda logits: logits.float(),
        merge_candidates_fused=False,
        hot_head_weight=None,
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_candidate_topk.get_parallel",
        lambda: SimpleNamespace(tp_size=draft_tp_size),
    )

    candidate_ids, unary_logits = DFlash2DraftModel.compute_candidates(model, hidden)

    expected_logits, expected_ids = torch.topk(
        torch.matmul(hidden, dense_weight.T), 4, dim=-1
    )
    assert quant_method.called
    torch.testing.assert_close(candidate_ids, expected_ids)
    torch.testing.assert_close(unary_logits, expected_logits)


def test_selector_gathers_global_candidates_across_vocab_shards(monkeypatch):
    """Pins the TP gather contract on the quantized path: the per-shard
    org-vocab restriction, the global id offset, and the fp32 cast before the
    all-gather -- a
    regression in any of them returns wrong global candidates only under TP,
    which no single-rank test observes."""
    torch.manual_seed(0)
    k = 4
    # bf16 like production: makes the fp32 upcast before the gather observable.
    hidden = torch.randn(2, 4, dtype=torch.bfloat16)
    full_weight = torch.randn(12, 4, dtype=torch.bfloat16)  # org vocab 12, 6+6

    # This process plays rank 1 of tp=2: org rows 6..12 as local rows 0..6,
    # plus two dominant padded columns that must never reach the candidates.
    quant_method = _FakeQuantMethod(full_weight[6:], num_padded=2)
    lm_head = SimpleNamespace(
        weight=torch.empty(8, 2, dtype=torch.int8),
        quant_method=quant_method,
        shard_indices=SimpleNamespace(num_org_elements=6, org_vocab_start_index=6),
        tp_size=2,
    )
    model = SimpleNamespace(
        lm_head=lm_head,
        candidate_selector=SimpleNamespace(top_k=k),
        _transform_unary_logits=lambda logits: logits.float(),
        merge_candidates_fused=False,
        hot_head_weight=None,
    )

    # Rank 0's gathered contribution, synthesized from the reference weights.
    rank0_vals, rank0_ids = torch.topk(
        torch.matmul(hidden, full_weight[:6].T), k, dim=-1
    )

    def fake_all_gather(x, dim):
        if x.is_floating_point():
            assert x.dtype == torch.float32
            return torch.cat([rank0_vals.float(), x], dim=dim)
        return torch.cat([rank0_ids.long(), x], dim=dim)

    lm_head.tp_group = SimpleNamespace(all_gather=fake_all_gather)
    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_candidate_topk.get_parallel",
        lambda: SimpleNamespace(tp_size=2),
    )

    candidate_ids, unary_logits = DFlash2DraftModel.compute_candidates(model, hidden)

    expected_logits, expected_ids = torch.topk(
        torch.matmul(hidden, full_weight.T), k, dim=-1
    )
    torch.testing.assert_close(candidate_ids, expected_ids)
    torch.testing.assert_close(unary_logits, expected_logits.float())


@pytest.mark.parametrize("has_own_lm_head,expected_token", [(False, 0), (True, 2)])
def test_sampling_head_selects_the_checkpoint_vocabulary(
    has_own_lm_head, expected_token
):
    from sglang.srt.lora.layers import BaseLayerWithLoRA
    from sglang.srt.speculative.dflash_worker_v2 import _resolve_dflash_sampling_head

    target_head = torch.nn.Linear(2, 3, bias=False)
    draft_head = torch.nn.Linear(2, 3, bias=False)
    with torch.no_grad():
        target_head.weight.copy_(torch.tensor([[3.0, 0.0], [0.0, 0.0], [-3.0, 0.0]]))
        draft_head.weight.copy_(torch.tensor([[-3.0, 0.0], [0.0, 0.0], [3.0, 0.0]]))
    head = _resolve_dflash_sampling_head(
        SimpleNamespace(own_lm_head=draft_head),
        SimpleNamespace(lm_head=BaseLayerWithLoRA(target_head, lora_backend=None)),
        has_own_lm_head=has_own_lm_head,
        draft_tp_size=2,
    )
    if not has_own_lm_head:
        assert head is target_head
    tokens = torch.argmax(
        torch.nn.functional.linear(torch.tensor([[1.0, 0.0]]), head.weight), dim=-1
    )
    assert tokens.tolist() == [expected_token]


@pytest.mark.parametrize("weight_name", ["weight", "qweight"])
def test_quantized_draft_head_is_rejected_before_tp_sampling(weight_name):
    from sglang.srt.speculative.dflash_worker_v2 import _resolve_dflash_sampling_head

    head = torch.nn.Module()
    head.register_parameter(
        weight_name,
        torch.nn.Parameter(torch.zeros(3, 2, dtype=torch.uint8), requires_grad=False),
    )
    draft = SimpleNamespace(own_lm_head=head)
    target = SimpleNamespace(lm_head=torch.nn.Linear(2, 3, bias=False))
    assert (
        _resolve_dflash_sampling_head(
            draft, target, has_own_lm_head=True, draft_tp_size=1
        )
        is head
    )
    with pytest.raises(
        ValueError, match="quantized draft lm_head.*draft_tp_size=1.*draft_tp_size=2"
    ):
        _resolve_dflash_sampling_head(
            draft, target, has_own_lm_head=True, draft_tp_size=2
        )


def test_sampling_head_requires_the_target_interface_when_borrowed():
    from sglang.srt.speculative.dflash_worker_v2 import _resolve_dflash_sampling_head

    with pytest.raises(AttributeError, match="lm_head"):
        _resolve_dflash_sampling_head(
            SimpleNamespace(), SimpleNamespace(), has_own_lm_head=False, draft_tp_size=1
        )


def _sharded_head(weight, rank):
    """Seven tokens over two ranks; the last rank holds one padded row."""
    start = 4 * rank
    rows = weight[start : start + 4]
    padded = torch.cat([rows, torch.full((4 - len(rows) + 1, 2), 1000.0)])
    return SimpleNamespace(
        weight=padded,
        shard_indices=SimpleNamespace(
            num_org_elements_padded=4,
            org_vocab_start_index=start,
            num_org_elements=len(rows),
        ),
    )


def test_corrector_unary_scores_span_only_the_original_vocabulary():
    hidden = torch.arange(12, dtype=torch.float32).view(2, 3, 2)
    weight = torch.arange(14, dtype=torch.float32).view(7, 2)
    other = torch.nn.functional.pad(hidden @ weight[4:].T, (0, 1), value=1000.0)
    group = SimpleNamespace(
        world_size=2, all_gather=lambda x, dim: torch.cat([x, other], dim=dim)
    )
    full = hidden @ weight.T
    for pool_size in (0, 7):
        picks, scores, candidate_ids = corrector_unary_scores(
            hidden,
            _sharded_head(weight, rank=0),
            tp_group=group,
            vocab_size=7,
            num_unary_slots=1,
            candidate_pool_size=pool_size,
            in_cuda_graph=False,
        )
        assert candidate_ids is None
        torch.testing.assert_close(picks, full[:, :1].argmax(-1))
        torch.testing.assert_close(scores, full[:, 1:])


def _expected_pool(full, num_unary_slots, pool_size):
    corrected = full[:, num_unary_slots:]
    ids = corrected.amax(dim=1).topk(pool_size, dim=-1).indices.sort(dim=-1).values
    return ids, corrected.gather(2, ids[:, None, :].expand(-1, corrected.shape[1], -1))


def _sorted_pool(scores, candidate_ids):
    order = candidate_ids.argsort(dim=-1)
    return candidate_ids.gather(1, order), scores.gather(
        2, order[:, None, :].expand(-1, scores.shape[1], -1)
    )


def test_corrector_unary_scores_share_one_candidate_pool():
    torch.manual_seed(0)
    hidden, weight = torch.randn(2, 3, 2), torch.randn(7, 2)
    full = hidden @ weight.T
    picks, scores, candidate_ids = corrector_unary_scores(
        hidden,
        SimpleNamespace(weight=weight),
        tp_group=SimpleNamespace(world_size=1, all_gather=lambda x, dim: x),
        vocab_size=7,
        num_unary_slots=1,
        candidate_pool_size=3,
        in_cuda_graph=True,
    )
    expected_ids, expected_scores = _expected_pool(full, 1, 3)
    candidate_ids, scores = _sorted_pool(scores, candidate_ids)
    torch.testing.assert_close(picks, full[:, :1].argmax(-1))
    torch.testing.assert_close(candidate_ids, expected_ids)
    torch.testing.assert_close(scores, expected_scores)


class _TwoRankGroup:
    """One TP group whose two ranks run in two threads and meet at each collective."""

    world_size = 2

    def __init__(self):
        self._barrier = threading.Barrier(2)
        self._parts = {}
        self._rank = threading.local()

    def bind(self, rank):
        self._rank.value = rank

    def _exchange(self, tensor):
        self._parts[self._rank.value] = tensor
        self._barrier.wait(timeout=30)
        parts = [self._parts[0], self._parts[1]]
        # Both ranks read before either deposits for the next collective.
        self._barrier.wait(timeout=30)
        return parts

    def all_gather_into_tensor(self, output, input_):
        output.copy_(torch.cat(self._exchange(input_), dim=0))

    def all_gather(self, input_, dim):
        return torch.cat(self._exchange(input_), dim=dim)

    def all_reduce(self, input_):
        first, second = self._exchange(input_)
        return first + second


def test_corrector_candidate_pool_agrees_across_tp_ranks():
    torch.manual_seed(0)
    hidden, weight = torch.randn(2, 4, 2), torch.randn(7, 2)
    full = hidden @ weight.T
    group, results = _TwoRankGroup(), {}

    def run(rank):
        group.bind(rank)
        results[rank] = corrector_unary_scores(
            hidden,
            _sharded_head(weight, rank),
            tp_group=group,
            vocab_size=7,
            num_unary_slots=1,
            candidate_pool_size=3,
            in_cuda_graph=True,
        )

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    expected_ids, expected_scores = _expected_pool(full, 1, 3)
    for rank in (0, 1):
        picks, scores, candidate_ids = results[rank]
        candidate_ids, scores = _sorted_pool(scores, candidate_ids)
        torch.testing.assert_close(picks, full[:, :1].argmax(-1))
        torch.testing.assert_close(candidate_ids, expected_ids)
        torch.testing.assert_close(scores, expected_scores)


@pytest.mark.parametrize(
    "in_cuda_graph", [True, False], ids=["tp_candidate_pool", "full_vocabulary"]
)
def test_corrector_candidate_pool_ignores_per_rank_topk_order(
    monkeypatch, in_cuda_graph
):
    """Per-rank topk order must not change the pool, or summed logits mix tokens."""
    hidden = torch.arange(1.0, 17.0).view(2, 4, 2)
    # Tokens 2 and 5, on different shards, tie for the last place of a pool of 3.
    weight = torch.tensor([[0.0, 0], [3, 3], [2, 2], [1, 1], [4, 4], [2, 2], [0, 1]])
    full = hidden @ weight.T
    group, results = _TwoRankGroup(), {}
    real_topk = torch.topk

    def per_rank_topk(input, k, dim=-1, largest=True, sorted=True):
        if sorted:
            return real_topk(input, k, dim=dim, largest=largest, sorted=True)
        assert dim == -1 and largest
        if group._rank.value == 0:
            values, indices = input.sort(dim=-1, descending=True, stable=True)
        else:
            # Ties to the highest position instead, and the result reversed.
            values, indices = input.flip(-1).sort(dim=-1, descending=True, stable=True)
            indices = input.shape[-1] - 1 - indices
            values, indices = values[..., :k].flip(-1), indices[..., :k].flip(-1)
        return torch.return_types.topk((values[..., :k], indices[..., :k]))

    monkeypatch.setattr(torch, "topk", per_rank_topk)

    def run(rank):
        group.bind(rank)
        results[rank] = corrector_unary_scores(
            hidden,
            _sharded_head(weight, rank),
            tp_group=group,
            vocab_size=7,
            num_unary_slots=1,
            candidate_pool_size=3,
            in_cuda_graph=in_cuda_graph,
        )

    threads = [threading.Thread(target=run, args=(rank,)) for rank in (0, 1)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=60)
    picks, scores, candidate_ids = results[0]
    torch.testing.assert_close(results[1][2], candidate_ids)
    torch.testing.assert_close(results[1][1], scores)
    torch.testing.assert_close(picks, full[:, :1].argmax(-1))
    for row in candidate_ids.tolist():
        assert sorted(row) in ([1, 2, 4], [1, 4, 5])
    torch.testing.assert_close(
        scores, full[:, 1:].gather(2, candidate_ids[:, None, :].expand(-1, 3, -1))
    )


def test_a_head_sharded_over_another_group_is_rejected(monkeypatch):
    lm_head = SimpleNamespace(
        weight=torch.empty(6, 4, dtype=torch.bfloat16), quant_method=None, tp_size=4
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_candidate_topk.get_parallel",
        lambda: SimpleNamespace(tp_size=2),
    )
    with pytest.raises(RuntimeError, match="--enable-dp-lm-head"):
        candidate_topk(torch.randn(2, 4, dtype=torch.bfloat16), lm_head, 4)


def test_corrector_rollout_is_folded_into_the_draft_graph(monkeypatch):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(
        worker_mod.envs.SGLANG_DFLASH_EAGER_DRAFT_SAMPLER, "get", lambda: False
    )
    decode = SimpleNamespace(bs=[1, 4])
    monkeypatch.setattr(
        worker_mod,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(cuda_graph_config=SimpleNamespace(decode=decode))
        ),
    )
    head = torch.nn.Linear(4, 8, bias=False)
    worker = SimpleNamespace(
        _sampling_lm_head=head,
        block_size=4,
        _target_tp_rank=1,
        selector=None,
        xpress=None,
        lilicorr=None,
        corrector=object(),
        domino_candidate_pool_size=2048,
        draft_model_runner=SimpleNamespace(
            sampling_params_pool=SimpleNamespace(table=None)
        ),
        _build_corrector_sampler=lambda max_bs: ("corrector sampler", max_bs),
        _megakernel_dflash_runtime=None,
        _target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(lm_head=head))
        ),
    )
    sampler = worker_mod.DFlashWorkerV2._maybe_build_draft_sampler(worker)
    assert sampler == ("corrector sampler", 4)
    assert worker._corrector_sampler is sampler

    # A bound runtime picks its round's phases on the same call; with no corrector
    # head of its own it returns None and the rollout stays the corrector's.
    asked = []
    worker._megakernel_dflash_runtime = SimpleNamespace(
        draft_sampler=lambda lm_head: asked.append(lm_head)
    )
    sampler = worker_mod.DFlashWorkerV2._maybe_build_draft_sampler(worker)
    assert sampler == ("corrector sampler", 4)
    assert asked == [worker._target_worker.model_runner.model.lm_head]


def test_candidate_topk_on_a_tied_embedding_head_under_tp(monkeypatch):
    """Gemma-4 ties lm_head to embed_tokens, a plain nn.Embedding that holds the
    whole vocabulary on every TP rank. Treating it as a vocab shard crashed the
    draft graph capture (no shard_indices); the candidates must come from the
    full local logits with no all-gather (the head has no tp_group)."""
    torch.manual_seed(0)
    k = 4
    hidden = torch.randn(3, 8, dtype=torch.bfloat16)
    lm_head = torch.nn.Embedding(16, 8).to(torch.bfloat16)

    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_candidate_topk.get_parallel",
        lambda: SimpleNamespace(tp_size=2),
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.dflash_candidate_topk.radix_topk",
        lambda logits, k: torch.topk(logits, k, dim=-1),
    )

    ids, vals, lse = candidate_topk(hidden, lm_head, k)

    expected_vals, expected_ids = torch.topk(
        torch.matmul(hidden, lm_head.weight.T), k, dim=-1
    )
    torch.testing.assert_close(ids, expected_ids)
    torch.testing.assert_close(vals, expected_vals)
    assert lse is None


def test_disabled_selector_sampling_forces_greedy_draft():
    from sglang.srt.sampling import sampling_params_pool as sp_pool
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    sampling_info = SimpleNamespace(
        temperatures=torch.tensor([[0.7]]),
        top_ks=torch.tensor([[8]]),
        facts=SamplingFacts(),
    )
    observed = {}

    def sample_path(**kwargs):
        observed.update(kwargs)
        return torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1, 2))

    selector = SimpleNamespace(
        top_k=2,
        build_lattice=lambda **kwargs: torch.zeros((1, 1, 2, 2)),
        sample_path=sample_path,
    )
    draft_model = SimpleNamespace(
        lm_head=None,
        shift_label=False,
        candidate_selector=selector,
        compute_candidates=lambda hidden: (
            torch.zeros((1, 2), dtype=torch.int64),
            torch.zeros((1, 2)),
        ),
    )
    worker = SimpleNamespace(
        draft_model=draft_model,
        selector=selector,
        block_size=2,
        _selector_sampling_enabled=False,
        _fused_select=None,
        _selector_sample=None,
        _acceptance_estimator=None,
    )
    draft_logits_output = SimpleNamespace(hidden_states=torch.zeros((2, 4)))

    # The graph-folded sampler reads the request's slot of the sampling table.
    with patch.object(sp_pool, "num_watermark_fields", return_value=0):
        table = sp_pool.SamplingParamsTable(4, "cpu")
    slot = 2
    table.values.view(torch.float32)[table.TEMPERATURE, slot] = 0.7
    table.values[table.TOP_K, slot] = 8
    sampler = worker_mod._SelectorDraftSampler(
        draft_model=draft_model,
        block_size=2,
        max_bs=1,
        device="cpu",
        sampling_enabled=False,
        sampling_params_table=table,
    )

    def run_sampler():
        observed.clear()
        sampler(
            draft_logits_output.hidden_states,
            torch.zeros(2, dtype=torch.int64),
            torch.tensor([slot]),
        )
        return observed["temperatures"].tolist(), observed["greedy_mask"].tolist()

    assert run_sampler() == ([1.0], [True])
    sampler.sampling_enabled = True
    temperatures, greedy_mask = run_sampler()
    assert greedy_mask == [False]
    torch.testing.assert_close(torch.tensor(temperatures), torch.tensor([0.7]))
    # A greedy stand-in, whose rows are not the table's: every row drafts greedily
    # at temperature 1.
    sampler.prepare_step(
        bs=1, sampling_info=SamplingBatchInfo.greedy(1, vocab_size=8, device="cpu")
    )
    assert run_sampler() == ([1.0], [True])

    worker_mod.DFlashWorkerV2._propose_selector_block(
        worker,
        draft_logits_output=draft_logits_output,
        bs=1,
        lm_head=object(),
        anchor_token_ids=torch.zeros(1, dtype=torch.int64),
        sampling_info=sampling_info,
    )

    torch.testing.assert_close(observed["temperatures"], torch.ones(1))
    assert observed["greedy_mask"].tolist() == [True]
    assert worker._selector_sample is None


def test_selector_accept_uses_greedy_fallback_without_staged_sample(monkeypatch):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(
        worker_mod, "is_dflash_sampling_verify_available", lambda: False
    )
    observed = {}

    def fake_correct_drafts_and_bonus(**kwargs):
        observed.update(kwargs)
        return torch.tensor([0]), torch.tensor([7])

    monkeypatch.setattr(
        worker_mod,
        "compute_dflash_correct_drafts_and_bonus",
        fake_correct_drafts_and_bonus,
    )

    sync_sites = []
    worker = SimpleNamespace(
        _selector_sample=None,
        _selector_sampling_accept=lambda **kwargs: pytest.fail(
            "selector sampling must not run without a staged sample"
        ),
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: sync_sites.append(site)),
        _use_triton_accept_bonus=False,
        block_size=2,
    )

    accept = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.tensor([[9, 1]]),
        next_token_logits=torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]),
        sampling_info=SimpleNamespace(facts=SamplingFacts()),
        draft_input=object(),
        prefix_lens=torch.tensor([3]),
        bs=1,
    )

    assert accept.num_correct_drafts.tolist() == [0]
    assert accept.accept_lens.tolist() == [1]
    assert accept.bonus_tokens.tolist() == [7]
    assert accept.tokens.tolist() == [[7, 0]]
    assert accept.cap_trim_lens is None
    assert observed["target_predict"].tolist() == [[1, 0]]
    assert sync_sites == [worker_mod.SpecTpSyncSite.DFLASH_ACCEPT_GREEDY]


@pytest.mark.parametrize("branch", ["selector", "sampled", "cutoff", "triton_failed"])
def test_accept_commits_the_block_in_one_launch_into_the_accept_ring(
    monkeypatch, branch
):
    """Once the greedy Triton kernel fails, the eager commit returns no stale lengths."""
    from types import MethodType

    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    # Row 0 rejects every draft, row 1 accepts every draft, row 2 accepts one.
    candidates = torch.tensor([[9, 1, 2, 3], [9, 4, 5, 6], [9, 7, 8, 0]])
    target_predict = torch.tensor([[11, 0, 0, 0], [4, 5, 6, 12], [7, 13, 0, 0]])
    accept_len = torch.tensor([0, 3, 1], dtype=torch.int32)
    bonus = torch.tensor([11, 12, 13])
    launches = []

    def commit_block(**kwargs):
        launches.append(kwargs)
        tokens, num_accept = block_accept_tokens(
            kwargs["candidates"], kwargs["num_correct_drafts"], kwargs["bonus_tokens"]
        )
        kwargs["out_tokens"].copy_(tokens)
        kwargs["num_accept_tokens_out"].copy_(num_accept)
        kwargs["new_seq_lens_out"].copy_(kwargs["prefix_lens"] + num_accept)

    monkeypatch.setattr(worker_mod, "dflash_commit_block", commit_block)
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        block_size=4,
        _use_triton_accept_bonus=True,
        _accept_bonus_buffer_cap=0,
        _accept_bonus_buffer_slot=0,
        _num_correct_drafts_buf=None,
        _selector_sample=None,
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
    )
    for name in ("_ensure_accept_bonus_buffers", "_next_accept_bonus_buffers"):
        method = getattr(worker_mod.DFlashWorkerV2, name)
        setattr(worker, name, MethodType(method, worker))
    inputs = dict(
        candidates=candidates,
        next_token_logits=None,
        sampling_info=SimpleNamespace(facts=SamplingFacts()),
        draft_input=SimpleNamespace(max_top_k=4, uniform_top_k_value=None),
        prefix_lens=torch.tensor([100, 200, 300]),
        bs=3,
    )
    if branch == "selector":
        worker._selector_sample = (None, None)
        worker._selector_sampling_accept = lambda **kwargs: (
            accept_len,
            bonus,
            torch.zeros(3, dtype=torch.int32),
        )
    elif branch == "sampled":
        monkeypatch.setattr(
            worker_mod, "is_dflash_sampling_verify_available", lambda: True
        )
        monkeypatch.setattr(
            worker_mod,
            "compute_dflash_sampling_correct_drafts_and_bonus",
            lambda **kwargs: (accept_len, bonus),
        )
    else:
        inputs["target_predict"] = target_predict
    if branch == "cutoff":
        inputs["cutoff_verify_lens"] = torch.full((3,), 4, dtype=torch.int32)
    if branch == "triton_failed":

        def fail(**kwargs):
            raise ValueError("non-contiguous")

        monkeypatch.setattr(
            worker_mod, "_compute_dflash_accept_bonus_triton_unchecked", fail
        )

    rounds = [worker_mod.DFlashWorkerV2._accept_block(worker, **inputs) for _ in "ab"]

    for slot, accept in enumerate(rounds):
        assert accept.tokens.tolist() == [
            [11, 2, 3, 0],
            [4, 5, 6, 12],
            [7, 13, 0, 0],
        ]
        assert accept.accept_lens.dtype == torch.int32
        assert accept.accept_lens.tolist() == [1, 4, 2]
        assert accept.new_seq_lens.tolist() == [101, 204, 302]
        if branch == "triton_failed":
            continue
        assert accept.tokens.data_ptr() == worker._accept_tokens_bufs[slot].data_ptr()
        assert (
            accept.accept_lens.data_ptr() == worker._accept_lens_bufs[slot].data_ptr()
        )
        assert (
            accept.new_seq_lens.data_ptr() == worker._new_seq_lens_bufs[slot].data_ptr()
        )
    assert len(launches) == (0 if branch == "triton_failed" else 2)


@pytest.mark.parametrize("with_cutoff", [False, True])
def test_selector_broadcasts_sampled_decision_before_commit(with_cutoff):
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    candidates = torch.tensor([[9, 1]])
    accept_len = torch.tensor([1], dtype=torch.int32)
    bonus = torch.tensor([7])
    cap_trim_lens = torch.tensor([0], dtype=torch.int32)
    sync_tensors = []

    def sync(site, tensor):
        assert site == worker_mod.SpecTpSyncSite.DFLASH_SELECTOR
        sync_tensors.append(tensor)
        if tensor is accept_len:
            tensor.zero_()
        if tensor is bonus:
            tensor.fill_(8)

    worker = SimpleNamespace(
        _selector_sample=(object(), object()),
        _selector_sampling_accept=lambda **kwargs: (accept_len, bonus, cap_trim_lens),
        _use_triton_accept_bonus=False,
        _tp_sync=SimpleNamespace(sync=sync),
    )
    accept = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=candidates,
        next_token_logits=None,
        sampling_info=None,
        draft_input=object(),
        prefix_lens=torch.tensor([3]),
        bs=1,
        cutoff_verify_lens=torch.tensor([2]) if with_cutoff else None,
    )
    expected = [accept_len, bonus]
    if with_cutoff:
        expected.append(cap_trim_lens)
    assert list(map(id, sync_tensors)) == list(map(id, expected))
    assert accept.accept_lens.tolist() == [1]
    assert accept.tokens.tolist() == [[8, 0]]
    assert accept.new_seq_lens.tolist() == [4]


def test_grouped_conv_supports_runtime_block_sizes():
    """The conv indexes a position inside the block, so it must follow whatever
    block size the worker resolved -- including one that is not a power of two."""
    torch.manual_seed(0)
    groups, group_size, taps = 3, 2, 2
    hidden_size = groups * group_size
    batch_size = 2

    for block_size in (5, 8, 16):
        hidden = torch.randn(batch_size * block_size, hidden_size)
        delta = torch.randn(batch_size * block_size, taps, groups)
        base = torch.randn(taps, hidden_size)

        actual = _grouped_conv(
            hidden, delta, base, block_size, groups, group_size, taps
        )

        expected = torch.empty_like(hidden)
        hidden_3d = hidden.view(batch_size, block_size, groups, group_size)
        delta_4d = delta.view(batch_size, block_size, taps, groups)
        base_3d = base.view(taps, groups, group_size)
        for batch in range(batch_size):
            for position in range(block_size):
                value = torch.zeros(groups, group_size)
                for tap in range(min(taps, position + 1)):
                    coefficient = base_3d[tap] + delta_4d[batch, position, tap, :, None]
                    value += coefficient * hidden_3d[batch, position - tap]
                expected[batch * block_size + position] = value.flatten()
        torch.testing.assert_close(actual, expected)


_SPARSE_WORLD = 4
_SPARSE_SHARD = 256


def _sparse_verify():
    from sglang.srt.speculative.dflash_sparse_verify import DFlashSparseVerify

    return DFlashSparseVerify(
        softcap=20.0, vocab_size=_SPARSE_WORLD * _SPARSE_SHARD, tp_size=_SPARSE_WORLD
    )


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (dict(), True),
        (dict(top_ks=(65,)), False),
        (dict(top_ks=(64, 128)), False),
        (dict(top_ks=(64, TOP_K_ALL)), False),
        (dict(top_ks=(TOP_K_ALL, TOP_K_ALL)), False),
        (dict(shard_width=_SPARSE_SHARD + 1), False),
        (dict(facts={"need_top_p": True}), False),
        (dict(facts={"need_min_p": True}), False),
        (dict(facts={"custom_logit_processor": True}), False),
        (dict(facts={"penalties": True}), False),
        (dict(facts={"logit_bias": True}), False),
        (dict(facts={"watermark": True}), False),
        (dict(facts={"grammar": True}), False),
        (dict(facts={"sanitize": True}), False),
        (dict(sampling_mask_batch_indices=torch.zeros(1)), False),
        (dict(return_logprob=True), False),
    ],
)
def test_sparse_verify_is_eligible_only_where_the_support_matches(case, expected):
    """Only a sampled batch with top_k <= 64, no logit adjustment and unpadded vocab
    shards may skip the dense gather; top_k -1 or above 64 keeps it."""
    top_ks = case.get("top_ks", (64, 20, 1, 64))
    bs = len(top_ks)
    facts = SamplingFacts.from_top_ks(
        min(top_ks), max(top_ks), need_top_p=False, need_min_p=False
    )
    sampling_info = SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        sampling_mask_batch_indices=case.get("sampling_mask_batch_indices"),
        facts=msgspec.structs.replace(facts, **case.get("facts", {})),
        vocab_size=_SPARSE_WORLD * _SPARSE_SHARD,
    )
    batch = SimpleNamespace(
        return_logprob=case.get("return_logprob", False), sampling_info=sampling_info
    )
    verify = SamplingPipeline(sampler=None, watermark=None).bind_verify(
        batch, VerifyRows.block(torch.zeros(bs, 1, dtype=torch.long))
    )
    eligible = _sparse_verify().eligible(
        verify=verify,
        max_top_k=max(top_ks),
        shard_width=case.get("shard_width", _SPARSE_SHARD),
    )
    assert eligible is expected


def test_sparse_verify_gathers_rank_major_shards_with_global_ids(monkeypatch):
    """The merge reads rank r's candidates at gathered rows r * rows.., with ids
    offset by r * shard_width."""
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    calls = []

    def fake_pack(logits_shard, *, max_top_k, col_offset):
        calls.append(("pack", max_top_k, col_offset))
        return torch.zeros(logits_shard.shape[0], 256, dtype=torch.int32)

    def fake_merge(gathered, *, world, softcap, max_top_k):
        calls.append(("merge", world, softcap, max_top_k))
        return "support"

    monkeypatch.setattr(sparse_mod, "pack_shard_topk", fake_pack)
    monkeypatch.setattr(sparse_mod, "merge_shard_topk", fake_merge)
    gathered = []
    group = SimpleNamespace(
        world_size=_SPARSE_WORLD,
        rank_in_group=2,
        all_gather_into_tensor=lambda output, input: gathered.append(output.shape),
    )
    support = _sparse_verify().support(
        tp_group=group, logits_shard=torch.zeros(4 * 8, _SPARSE_SHARD), max_top_k=64
    )
    assert support == "support"
    assert calls == [
        ("pack", 64, 2 * _SPARSE_SHARD),
        ("merge", _SPARSE_WORLD, 20.0, 64),
    ]
    assert gathered == [torch.Size([_SPARSE_WORLD * 4 * 8, 256])]


class _SparseHead(VocabParallelEmbedding):
    """A target lm_head with a 256-wide vocab shard and no ``weight`` (as GGUF)."""

    def __init__(self):
        torch.nn.Module.__init__(self)
        self.num_embeddings_per_partition = _SPARSE_SHARD


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (dict(), True),
        (dict(enabled=False), False),
        (dict(softcap=None), False),
        (dict(tp_size=1), False),
        (dict(has_selector=False), False),
        (dict(block_verification=True), False),
        # 1000 splits evenly over TP 4, but the LM head pads each shard to 256.
        (dict(vocab_size=1000), False),
        # Processor padded vocab_size to match LM head, with fewer valid columns.
        (dict(valid_vocab_limit=1000), False),
        # No vocab-parallel head, so verify never gets a vocab shard.
        (dict(lm_head=None), False),
    ],
)
def test_sparse_verify_is_built_only_where_it_can_run(case, expected, monkeypatch):
    """merge_shard_topk always softcaps, so a target without softcap keeps the
    dense gather; enabling sparse verify there compiled the merge kernel with
    softcap=None and failed startup.
    Without a sampled draft, under block verification or with padded vocab shards
    the sparse path never runs, so it must not log, prewarm or count."""
    from sglang.srt.environ import envs
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    monkeypatch.setattr(sparse_mod, "is_cuda", lambda: True)
    monkeypatch.setattr(sparse_mod, "get_parallel", lambda: SimpleNamespace(tp_rank=0))
    args = dict(
        enabled=True,
        softcap=20.0,
        tp_size=_SPARSE_WORLD,
        has_selector=True,
        block_verification=False,
        vocab_size=_SPARSE_WORLD * _SPARSE_SHARD,
        valid_vocab_limit=None,
        lm_head=_SparseHead(),
    )
    args.update(case)
    valid_vocab_limit = (
        args["vocab_size"]
        if args["valid_vocab_limit"] is None
        else args["valid_vocab_limit"]
    )
    with envs.SGLANG_OPT_DFLASH_SPARSE_VERIFY.override(args["enabled"]):
        built = sparse_mod.DFlashSparseVerify.create(
            logits_processor=SimpleNamespace(
                final_logit_softcapping=args["softcap"],
                vocab_size=args["vocab_size"],
                valid_vocab_limit=valid_vocab_limit,
            ),
            tp_size=args["tp_size"],
            has_selector=args["has_selector"],
            block_verification=args["block_verification"],
            lm_head=args["lm_head"],
        )
    assert (built is not None) is expected


def test_sparse_support_samples_even_with_a_resolved_argmax(monkeypatch):
    """Real-draft-token simulation also hands the sparse path a resolved argmax, which
    alone means a greedy accept; the support must still route to the sampled accept,
    whose decision syncs like the dense selector accept's."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", 0)
    bs, block = 2, 4
    worker = worker_mod.DFlashWorkerV2.__new__(worker_mod.DFlashWorkerV2)
    worker._selector_sample = ("ids", "q")
    syncs = []
    worker._tp_sync = SimpleNamespace(sync=lambda site, tensor: syncs.append(site))
    worker.block_size = block
    sparse_calls = []

    def fake_sparse_accept(**kwargs):
        sparse_calls.append(kwargs["support"])
        return torch.ones(bs, dtype=torch.int32), torch.zeros(bs, dtype=torch.int64)

    worker._sparse_verify = SimpleNamespace(accept=fake_sparse_accept)
    worker._selector_sampling_accept = lambda **kwargs: pytest.fail("dense accept")
    worker._use_triton_accept_bonus = False
    accept = worker._accept_block(
        candidates=torch.zeros(bs, block, dtype=torch.int64),
        next_token_logits=None,
        sampling_info=None,
        draft_input=SimpleNamespace(max_top_k=64),
        prefix_lens=torch.zeros(bs, dtype=torch.int64),
        bs=bs,
        target_predict=torch.zeros(bs, block, dtype=torch.int64),
        sparse_support="support",
    )
    assert sparse_calls == ["support"]
    assert accept.num_correct_drafts.tolist() == [1, 1]
    assert syncs == [worker_mod.SpecTpSyncSite.DFLASH_SELECTOR] * 2
    # Zero trims, like the dense selector accept, so block_accept_lens counts the step.
    assert accept.cap_trim_lens.tolist() == [0, 0]
    block_accept_lens = accept.num_correct_drafts + 1 + accept.cap_trim_lens
    assert block_accept_lens.tolist() == accept.accept_lens.tolist()


class TestDFlashHotVocabulary(CustomTestCase):
    def setUp(self):
        super().setUp()
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.config = LlamaConfig(
            hidden_size=8,
            num_hidden_layers=1,
            num_attention_heads=2,
            num_key_value_heads=2,
            intermediate_size=16,
            vocab_size=11,
            architectures=["DFlash2DraftModel"],
            max_position_embeddings=64,
            dflash_config=dict(
                selector_rank=2,
                selector_top_k=3,
                target_layer_ids=[0],
                num_target_layers=1,
                output_multiplier=1.5,
                final_logit_softcapping=0.8,
            ),
        )
        self.config.save_pretrained(directory.name)
        context = create_context(
            ServerArgs(
                model_path=directory.name,
                device="cpu",
                dtype="float32",
                skip_tokenizer_init=True,
                disable_cuda_graph=True,
            ),
            role="test",
            ranks=SpawnRanks(world_rank=0, gpu_id=None),
        )
        scope = use_context(context)
        scope.__enter__()
        self.addCleanup(scope.__exit__, None, None, None)

    def _model(self, dtype):
        # These tests never apply RoPE; on a GPU-less host without the CPU engine,
        # constructing it would otherwise import vllm's rotary kernel.
        with mock.patch("sglang.srt.layers.rotary_embedding.base._is_cpu", True):
            model = DFlash2DraftModel(self.config)
        head = ParallelLMHead(
            11, 8, padding_size=8, params_dtype=dtype, enable_tp=False
        )
        with torch.no_grad():
            head.weight.copy_(
                torch.arange(head.weight.numel()).reshape_as(head.weight) / 200
            )
            head.weight[11:].fill_(1000)
            model.candidate_selector.predecessor_codebook.copy_(
                torch.arange(22).reshape(11, 2) / 100
            )
            model.candidate_selector.successor_codebook.copy_(
                torch.arange(22).reshape(11, 2) / 80
            )
            model.candidate_selector.hidden_projection.weight.fill_(0.1)
        model.lm_head = head
        return model

    def test_hotmap_order_keeps_global_ids_and_selector_paths(self):
        """Map positions must not leak into global candidate/codebook indices.

        Dominant padded head rows must stay outside the vocabulary, and a
        permutation of the same map must preserve candidates and mixed
        greedy/sampling selector paths, including an anchor outside a hot subset.
        """
        maps = [
            ([10, 2, 7, 0, 9], [7, 9, 0, 10, 2], [10, 9, 7]),
            (list(range(11)), list(reversed(range(11))), [10, 9, 8]),
        ]
        for dtype in [torch.float32, torch.float16, torch.bfloat16]:
            for first, second, expected in maps:
                with self.subTest(dtype=dtype, map_size=len(first)):
                    model = self._model(dtype)
                    target_weight = model.lm_head.weight.detach().clone()
                    hidden = torch.ones(2, 3, 8)
                    full_ids, _ = model.compute_candidates(hidden.reshape(6, 8))
                    self.assertEqual(full_ids.tolist(), [[10, 9, 8]] * 6)
                    outputs = []
                    for mapping in [first, second]:
                        model.set_hot_vocab(torch.tensor(mapping))
                        ids, values = model.compute_candidates(hidden.reshape(6, 8))
                        self.assertEqual(ids.tolist(), [expected] * 6)
                        ids, values = ids.reshape(2, 3, 3), values.reshape(2, 3, 3)
                        scores = model.candidate_selector.build_lattice(
                            candidate_ids=ids,
                            unary_logits=values,
                            hidden_states=hidden,
                            anchor_token_ids=torch.tensor([3, 3]),
                        )
                        tokens, rows = model.candidate_selector.sample_path(
                            candidate_ids=ids,
                            scores=scores,
                            uniforms=torch.tensor([[0.2, 0.8, 0.5], [0.7, 0.3, 0.9]]),
                            temperatures=torch.tensor([1.0, 0.7]),
                            greedy_mask=torch.tensor([True, False]),
                        )
                        torch.testing.assert_close(rows.sum(-1), torch.ones(2, 3))
                        outputs.append((ids, values, tokens, rows))
                        self.assertTrue(
                            torch.equal(
                                model.lm_head.weight.view(torch.uint8),
                                target_weight.view(torch.uint8),
                            )
                        )
                    for left, right in zip(outputs[0], outputs[1]):
                        torch.testing.assert_close(left, right)

    def test_refresh_hot_vocab_follows_head_updates(self):
        """After an online update the hot rows match the new head, in the same buffer."""
        model = self._model(torch.float32)
        model.set_hot_vocab(torch.tensor([10, 2, 7, 0, 9]))
        buffer = model.hot_head_weight
        ptr = buffer.data_ptr()
        with torch.no_grad():
            model.lm_head.weight[:11].mul_(-2).add_(0.5)
        self.assertFalse(
            torch.equal(
                model.hot_head_weight, model.lm_head.weight[model.hot_token_ids]
            )
        )
        model.refresh_hot_vocab()
        self.assertIs(model.hot_head_weight, buffer)
        self.assertEqual(model.hot_head_weight.data_ptr(), ptr)
        self.assertTrue(
            torch.equal(
                model.hot_head_weight, model.lm_head.weight[model.hot_token_ids]
            )
        )
        hidden = torch.ones(6, 8)
        refreshed = model.compute_candidates(hidden)
        model.set_hot_vocab(torch.tensor([10, 2, 7, 0, 9]))
        for got, want in zip(refreshed, model.compute_candidates(hidden)):
            self.assertTrue(torch.equal(got, want))

    def test_refresh_without_a_token_map_is_a_no_op(self):
        model = self._model(torch.float32)
        model.refresh_hot_vocab()
        self.assertIsNone(model.hot_head_weight)

    def test_tied_embedding_head_takes_a_token_map(self):
        """A head tied to a plain nn.Embedding (Gemma 4) has no tp_size; mapping it
        must still bind, and candidates stay global ids."""
        model = self._model(torch.float32)
        tied = torch.nn.Embedding(11, 8)
        with torch.no_grad():
            tied.weight.copy_(model.lm_head.weight[:11])
        model.lm_head = tied
        model.set_hot_vocab(torch.tensor([10, 2, 7, 0, 9]))
        ids, _ = model.compute_candidates(torch.ones(6, 8))
        self.assertEqual(ids.tolist(), [[10, 9, 7]] * 6)

    def test_sharded_head_over_another_group_is_rejected_once(self):
        """The TP-group check runs only for a vocab-sharded head (one head-type
        check per proposal), and still rejects a head sharded elsewhere."""
        from sglang.srt.speculative.dflash_candidate_topk import candidate_topk

        head = SimpleNamespace(
            weight=torch.zeros(8, 4),
            tp_size=2,
            org_vocab_size=8,
            shard_indices=SimpleNamespace(num_org_elements=4, org_vocab_start_index=0),
        )
        with mock.patch(
            "sglang.srt.speculative.dflash_candidate_topk.get_parallel",
            return_value=SimpleNamespace(tp_size=4),
        ):
            with self.assertRaisesRegex(RuntimeError, "enable-dp-lm-head"):
                candidate_topk(torch.zeros(2, 4), head, 2)

    def test_hot_head_copy_lives_in_the_weights_region(self):
        """With the memory saver, releasing the weights must release the copy too."""
        regions = []

        class Adapter:
            @contextlib.contextmanager
            def region(self, tag, enable_cpu_backup=False):
                regions.append(tag)
                yield

        model = self._model(torch.float32)
        model.set_hot_vocab(
            torch.tensor([10, 2, 7, 0, 9]), memory_saver_adapter=Adapter()
        )
        self.assertEqual(regions, [GPU_MEMORY_TYPE_WEIGHTS])

    def test_invalid_map_does_not_replace_an_existing_valid_binding(self):
        """Failed startup binding must not partially replace an admitted map."""
        model = self._model(torch.float32)
        invalid = [
            torch.tensor([0, 1]),
            torch.tensor([0, 1, 1]),
            torch.tensor([0, 1, 11]),
            torch.tensor([-1, 0, 1]),
            torch.tensor([0.0, 1.0, 2.0]),
            torch.tensor([[0, 1, 2]]),
        ]
        for mapping in invalid:
            model.set_hot_vocab(torch.tensor([10, 2, 7, 0, 9]))
            original_ids = model.hot_token_ids
            original_weight = model.hot_head_weight
            with self.subTest(mapping=mapping.tolist()):
                with self.assertRaises(ValueError):
                    model.set_hot_vocab(mapping)
                self.assertIs(model.hot_token_ids, original_ids)
                self.assertIs(model.hot_head_weight, original_weight)


def test_the_mask_token_is_looked_up_without_the_whole_vocab():
    """get_vocab() builds a dict of every token (0.14 s for 200k tokens)."""
    from sglang.srt.speculative.dflash_worker_v2 import _vocab_token_id

    def whole_vocab():
        raise AssertionError("whole vocab")

    fast = SimpleNamespace(
        _tokenizer=SimpleNamespace(token_to_id={"<|MASK|>": 7}.get),
        get_vocab=whole_vocab,
    )
    assert _vocab_token_id(fast, "<|MASK|>") == 7
    assert _vocab_token_id(fast, "<|ABSENT|>") is None
    slow = SimpleNamespace(get_vocab=lambda: {"<|MASK|>": 3})
    assert _vocab_token_id(slow, "<|MASK|>") == 3
    assert _vocab_token_id(slow, "<|ABSENT|>") is None


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
