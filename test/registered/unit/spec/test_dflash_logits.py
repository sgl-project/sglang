import contextlib
import sys
import tempfile
import threading
from functools import partial
from types import SimpleNamespace
from unittest import mock
from unittest.mock import patch

import msgspec
import pytest
import torch
from transformers import LlamaConfig

from sglang.srt.constants import GPU_MEMORY_TYPE_WEIGHTS
from sglang.srt.layers.logits_processor import LogitsProcessorOutput
from sglang.srt.layers.vocab_parallel_embedding import (
    ParallelLMHead,
    VocabParallelEmbedding,
)
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.models.dflash import (
    CandidateSelector,
    DFlash2DraftModel,
    _grouped_conv,
)
from sglang.srt.runtime_context import SpawnRanks, create_context, use_context
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline, VerifyStep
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

    def sample_path(*, candidate_ids, out=None, **_):
        observed["walk_out"] = out
        tokens = candidate_ids[..., 0]
        q_rows = torch.ones_like(candidate_ids, dtype=torch.float32)
        if out is None:
            return tokens, q_rows
        out[0].copy_(tokens)
        out[1].copy_(q_rows)
        return out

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


@pytest.mark.parametrize("on_hip", [None, True])
def test_selector_sampler_walks_into_its_buffers_on_hip_only(monkeypatch, on_hip):
    """Only HIP, where it was checked, has the walk write the sampler's token and
    q buffers itself; every other device copies the walk's results into them.
    None is this host's own platform."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod
    from sglang.srt.utils import is_hip

    if on_hip is not None:
        monkeypatch.setattr(worker_mod, "_is_hip", on_hip)
    walks_in_place = is_hip() if on_hip is None else on_hip
    observed = {}
    # One request slot more than the batch fills.
    sampler = worker_mod._SelectorDraftSampler(
        draft_model=_tagged_selector_model(True, observed),
        block_size=4,
        max_bs=3,
        device="cpu",
        sampling_enabled=False,
        sampling_params_table=_sampling_params_table(3, "cpu"),
    )
    sampler.out.fill_(-1)
    sampler.q_out.fill_(-1.0)
    hidden = torch.arange(16, dtype=torch.float32).view(2, 4, 2)
    block_ids = torch.tensor([[91, 0, 0, 0], [92, 0, 0, 0]])
    sampler(hidden.view(-1, 2), block_ids.flatten(), torch.arange(2))

    walk_out = observed["walk_out"]
    if walks_in_place:
        tokens_out, q_out = walk_out
        assert tokens_out.shape == (2, 3) and q_out.shape == (2, 3, 1)
        assert tokens_out.data_ptr() == sampler.out.data_ptr()
        assert q_out.data_ptr() == sampler.q_out.data_ptr()
    else:
        assert walk_out is None
    # Either way the batch's rows hold the walk's results, and no row past them.
    assert sampler.out.view(3, 3).tolist() == [[0, 2, 4], [8, 10, 12], [-1] * 3]
    assert sampler.q_out.view(3, 3).tolist() == [[1.0] * 3, [1.0] * 3, [-1.0] * 3]


@pytest.mark.parametrize("on_hip", [None, True])
def test_compact_rebuild_takes_the_one_launch_kernel_on_hip_only(monkeypatch, on_hip):
    """Only HIP, where it was checked, takes the kernel that computes the compact
    lengths with the rows; every other device computes the lengths, then writes
    the rows. None is this host's own platform."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod
    from sglang.srt.utils import is_hip

    if on_hip is not None:
        monkeypatch.setattr(worker_mod, "_is_hip", on_hip)
    takes_one_launch = is_hip() if on_hip is None else on_hip
    launched = []
    monkeypatch.setattr(
        worker_mod,
        "compute_and_rebuild_compact_draft_req_to_token_func",
        lambda **kwargs: launched.append("lengths and rows"),
    )
    monkeypatch.setattr(
        worker_mod,
        "rebuild_compact_draft_req_to_token_func",
        lambda **kwargs: launched.append("rows"),
    )
    table = torch.zeros((2, 64), dtype=torch.int32)
    pool = SimpleNamespace(req_to_token_pool=SimpleNamespace(req_to_token=table))
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        draft_window_size=16,
        _draft_compact_page_size=4,
        _use_triton_compact_rebuild=True,
        draft_model_runner=pool,
        model_runner=pool,
        _draft_kv_full_to_swa_mapping=lambda: None,
    )
    worker._compute_compact_draft_seq_lens = (
        worker_mod.DFlashWorkerV2._compute_compact_draft_seq_lens.__get__(worker)
    )
    worker._rebuild_compact_draft_cache = (
        worker_mod.DFlashWorkerV2._rebuild_compact_draft_cache.__get__(worker)
    )
    lens = worker_mod.DFlashWorkerV2._compute_and_rebuild_compact_draft_cache(
        worker,
        req_pool_indices=torch.tensor([0, 1]),
        prefix_lens=torch.tensor([5, 30]),
        verify_out_cache_loc_2d=torch.zeros((2, 4), dtype=torch.int64),
        bs=2,
        block_size=4,
    )
    assert launched == ["lengths and rows" if takes_one_launch else "rows"]
    assert lens.dtype == torch.int32 and lens.shape == (2,)
    if not takes_one_launch:
        # Window 16 on pages of 4: the second prefix starts at 12, not 14.
        assert lens.tolist() == [5, 18]


@pytest.mark.parametrize("on_hip", [None, True])
def test_draft_block_token_count_is_a_table_entry_on_hip_only(monkeypatch, on_hip):
    """A draft block of bs requests hands the MoE the tokens of its forward as a
    device scalar: bs * draft_block_size, here one slot narrower than the verify
    block. Only HIP, where it was checked, reads it from a table built with the
    block buffers instead of building a scalar every step. None is this host's
    own platform."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod
    from sglang.srt.utils import is_hip

    if on_hip is not None:
        monkeypatch.setattr(worker_mod, "_is_hip", on_hip)
    reads_table = is_hip() if on_hip is None else on_hip
    monkeypatch.setattr(worker_mod, "enable_num_token_non_padded", lambda: True)
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        block_size=4,
        draft_block_size=3,
        _draft_block_ids_buf=None,
        _draft_block_num_tokens_buf=None,
    )
    count = partial(worker_mod.DFlashWorkerV2._draft_block_num_token_non_padded, worker)
    # The buffers grow from 2 requests to 5: every entry has to follow.
    for cap in (2, 5):
        worker_mod.DFlashWorkerV2._ensure_draft_block_buffers(worker, cap)
        for bs in range(1, cap + 1):
            scalar = count(bs)
            assert scalar.shape == () and scalar.dtype == torch.int32
            assert scalar.item() == bs * 3
            assert (count(bs).data_ptr() == scalar.data_ptr()) == reads_table

    # No MoE reads the count.
    monkeypatch.setattr(worker_mod, "enable_num_token_non_padded", lambda: False)
    assert count(1) is None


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


def test_selector_walk_fills_the_buffers_it_is_handed():
    """The draft sampler on HIP reads the walk's tokens and q from its own
    buffers, so a walk handed buffers has to leave in them what it returns
    when it allocates."""
    selector = CandidateSelector(hidden_size=4, vocab_size=16, state_rank=2, top_k=4)
    torch.manual_seed(2)
    walk = dict(
        candidate_ids=torch.randint(0, 16, (2, 3, 4)),
        scores=torch.randn(2, 3, 4, 4),
        uniforms=torch.tensor([[0.2, 0.7, 0.4], [0.8, 0.1, 0.6]]),
        temperatures=torch.tensor([1.0, 0.7]),
        greedy_mask=torch.tensor([True, False]),
    )
    want_tokens, want_q = selector.sample_path(**walk)
    out = (torch.full((2, 3), -1), torch.full((2, 3, 4), -1.0))
    selector.sample_path(**walk, out=out)
    assert torch.equal(out[0], want_tokens) and torch.equal(out[1], want_q)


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


def _batch_with_request_1_evicting(tokens_left):
    # Three requests; the eviction clamp cuts request 1's accept to tokens_left.
    from sglang.srt.managers.req import Req
    from sglang.srt.sampling.sampling_params import SamplingParams

    reqs = [
        Req(
            f"req-{row}",
            None,
            [1, 2, 3],
            SamplingParams(max_new_tokens=tokens_left),
            vocab_size=128,
        )
        for row in range(3)
    ]
    reqs[1].eviction_request = object()
    return SimpleNamespace(reqs=reqs, model_config=None)


@pytest.mark.parametrize(
    ("relayed", "evicted"),
    [(True, False), (False, False), (True, True)],
    ids=["relayed", "scattered", "relayed_then_clamped"],
)
def test_commit_relays_the_lengths_and_bonus_for_the_future_map(
    monkeypatch, relayed, evicted
):
    """The FutureMap scatters a step's new lengths and bonus at its requests'
    rows. Handed those rows, the commit kernel writes them and the FutureMap
    skips both scatters; its buffers end up the same either way. An accept the
    eviction clamp replaced after the commit is scattered over the relayed rows."""
    from types import MethodType

    from sglang.srt.managers import overlap_utils
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    launches = []

    def commit_block(*, relay, **kwargs):
        launches.append(relay)
        tokens, num_accept = block_accept_tokens(
            kwargs["candidates"], kwargs["num_correct_drafts"], kwargs["bonus_tokens"]
        )
        kwargs["out_tokens"].copy_(tokens)
        kwargs["num_accept_tokens_out"].copy_(num_accept)
        kwargs["new_seq_lens_out"].copy_(kwargs["prefix_lens"] + num_accept)
        if relay is not None:
            rows, seq_lens, bonus_tokens = relay
            seq_lens[rows] = kwargs["new_seq_lens_out"]
            bonus_tokens[rows] = kwargs["bonus_tokens"]

    monkeypatch.setattr(worker_mod, "dflash_commit_block", commit_block)
    relay = overlap_utils.FutureRelayBuffers(req_pool_size=8, device="cpu")
    monkeypatch.setattr(overlap_utils, "_offered_relay", relay)
    future_map = overlap_utils.FutureMap(
        device=torch.device("cpu"),
        spec_algo=SpeculativeAlgorithm.NONE,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(8, 1)),
    )
    future_map.new_seq_lens_buf.fill_(-1)
    future_map.output_tokens_buf.fill_(-1)
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        block_size=4,
        _use_triton_accept_bonus=True,
        _accept_bonus_buffer_cap=0,
        _accept_bonus_buffer_slot=0,
        _num_correct_drafts_buf=None,
        _selector_sample=(None, None),
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        _future_relay=relay,
        _selector_sampling_accept=lambda **kwargs: (
            torch.tensor([0, 3, 1], dtype=torch.int32),
            torch.tensor([11, 12, 13]),
            torch.zeros(3, dtype=torch.int32),
        ),
        # The eviction clamp runs only with streaming sessions.
        _streaming_session_enabled=evicted,
        _eviction_clamped_accept_len=(
            worker_mod.DFlashWorkerV2._eviction_clamped_accept_len
        ),
    )
    for name in ("_ensure_accept_bonus_buffers", "_next_accept_bonus_buffers"):
        method = getattr(worker_mod.DFlashWorkerV2, name)
        setattr(worker, name, MethodType(method, worker))
    rows = torch.tensor([5, 2, 7])
    prefix_lens = torch.tensor([100, 200, 300])
    accept = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.tensor([[9, 1, 2, 3], [9, 4, 5, 6], [9, 7, 8, 0]]),
        next_token_logits=None,
        sampling_info=SimpleNamespace(facts=SamplingFacts()),
        draft_input=SimpleNamespace(max_top_k=4, uniform_top_k_value=None),
        prefix_lens=prefix_lens,
        bs=3,
        relay_rows=rows if relayed else None,
    )
    if relayed:
        relay_rows, seq_lens, bonus_tokens = launches[0]
        assert relay_rows is rows
        assert seq_lens is future_map.new_seq_lens_buf
        assert bonus_tokens is future_map.output_tokens_buf
        # The markers publish and stash skip their scatters by.
        assert relay.published_seq_lens is accept.new_seq_lens
        assert relay.published_bonus is accept.bonus_tokens
    else:
        assert launches == [None]
        assert relay.published_seq_lens is None and relay.published_bonus is None

    # What the worker does next: request 1 accepted four tokens with two left.
    accept = worker_mod.DFlashWorkerV2._clamp_eviction_verify_accept(
        worker,
        batch=_batch_with_request_1_evicting(tokens_left=2),
        accept=accept,
        prefix_lens=prefix_lens,
    )
    # What the scheduler does with the step's accept and its next draft input.
    next_draft_input = worker_mod.DFlashWorkerV2._make_next_draft_input_decode(
        worker, bonus_tokens=accept.bonus_tokens, new_seq_lens=accept.new_seq_lens
    )
    future_map.publish(rows, accept.new_seq_lens)
    future_map.stash(
        rows, overlap_utils.RelayPayload.from_draft_input(next_draft_input)
    )

    # Request 1 is at row 2: clamped, it ends at its second token.
    seq_len, bonus = (202, 5) if evicted else (204, 12)
    seq_lens_buf = future_map.new_seq_lens_buf
    assert seq_lens_buf.tolist() == [-1, -1, seq_len, -1, -1, 101, -1, 302]
    assert future_map.output_tokens_buf.tolist() == [-1, -1, bonus, -1, -1, 11, -1, 13]
    # Set only by a stash that left its scatter to the forward.
    assert future_map._bonus_before_publish == (relayed and not evicted)
    if not evicted:
        assert relay.published_seq_lens is None and relay.published_bonus is None


@pytest.mark.parametrize(
    "case",
    ["adopted", "no_publish", "no_relay", "not_adopted", "simulated", "other_rows"],
)
def test_commit_relay_rows_need_a_future_map_that_reads_the_relay(monkeypatch, case):
    """The commit kernel may write the relay rows only when the step publishes
    its accept (the scheduler without overlap reads no relay), the FutureMap
    reads those buffers, nothing rewrites the accept in place after the commit,
    and the batch has one row an accepted request. Markers that an earlier step
    left behind are dropped either way."""
    from sglang.srt.managers import overlap_utils
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    relay = overlap_utils.FutureRelayBuffers(req_pool_size=8, device="cpu")
    relay.adopted = case != "not_adopted"
    relay.published_seq_lens = relay.published_bonus = torch.zeros(1)
    worker = SimpleNamespace(_future_relay=None if case == "no_relay" else relay)
    if case == "simulated":
        monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", 2.0)
    batch = SimpleNamespace(req_pool_indices=torch.tensor([5, 2, 7]))
    rows = worker_mod.DFlashWorkerV2._commit_relay_rows(
        worker,
        batch=batch,
        bs=2 if case == "other_rows" else 3,
        publishes=case != "no_publish",
    )
    if case == "adopted":
        assert rows is batch.req_pool_indices
    else:
        assert rows is None
    if case != "no_relay":
        assert relay.published_seq_lens is None and relay.published_bonus is None


@pytest.mark.parametrize("hip", [True, False])
def test_commit_relay_rows_are_offered_at_the_pool_step(monkeypatch, hip):
    """The rows the commit kernel writes are offered at the pool step, sized by the
    target's request pool, and adopted by a FutureMap built afterwards (HIP only)."""
    from types import MethodType

    from sglang.srt.managers import overlap_utils
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    monkeypatch.setattr(worker_mod, "_is_hip", hip)
    monkeypatch.setattr(overlap_utils, "_offered_relay", None)
    monkeypatch.setattr(
        worker_mod,
        "get_spec",
        lambda: SimpleNamespace(speculative_dflash_draft_kv_ring=False),
    )
    pool = SimpleNamespace(req_to_token=torch.zeros(8, 1))
    worker = SimpleNamespace(
        device=torch.device("cpu"),
        _hosts_draft=True,
        _future_relay=None,
        model_runner=SimpleNamespace(req_to_token_pool=pool),
        draft_parallel_layout=SimpleNamespace(tp_group=None),
        use_compact_draft_cache=False,
        _draft_worker=SimpleNamespace(alloc_memory_pool=lambda **kwargs: None),
        corrector=None,
    )
    worker._offer_future_relay = MethodType(
        worker_mod.DFlashWorkerV2._offer_future_relay, worker
    )

    worker_mod.DFlashWorkerV2.alloc_memory_pool(worker, req_to_token_pool=pool)
    # What the scheduler builds once the pools and the graphs are in place.
    future_map = overlap_utils.FutureMap(
        device=torch.device("cpu"),
        spec_algo=SpeculativeAlgorithm.NONE,
        req_to_token_pool=pool,
    )

    if hip:
        relay = worker._future_relay
        assert relay is not None and relay.adopted
        assert future_map.new_seq_lens_buf is relay.new_seq_lens
        assert future_map.output_tokens_buf is relay.output_tokens
    else:
        assert worker._future_relay is None
        assert overlap_utils._offered_relay is None


def test_commit_relay_rows_are_checked_against_the_accept_in_debug_mode(monkeypatch):
    """Publish and stash skip the scatter of an accept the commit relayed, so an
    accept rewritten in place after the commit would leave stale rows; in debug
    mode the skipped scatters check the rows against the tensors."""
    from sglang.srt.managers import overlap_utils
    from sglang.srt.speculative import spec_utils
    from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    relay = overlap_utils.FutureRelayBuffers(req_pool_size=8, device="cpu")
    monkeypatch.setattr(overlap_utils, "_offered_relay", relay)
    monkeypatch.setattr(overlap_utils, "_DEBUG_ASSERT", True)
    # A DFLASH config's answer; no runtime config is published here.
    monkeypatch.setattr(spec_utils, "spec_need_hidden_states", lambda: False)
    future_map = overlap_utils.FutureMap(
        device=torch.device("cpu"),
        spec_algo=SpeculativeAlgorithm.DFLASH,
        req_to_token_pool=SimpleNamespace(req_to_token=torch.zeros(8, 1)),
    )
    rows = torch.tensor([5, 2, 7])

    def relayed_step():
        # A step's accept as the commit kernel leaves it: rows written, marked.
        seq_lens, bonus = torch.tensor([101, 204, 302]), torch.tensor([11, 12, 13])
        relay.new_seq_lens[rows] = seq_lens
        relay.output_tokens[rows] = bonus
        relay.published_seq_lens, relay.published_bonus = seq_lens, bonus
        draft_input = make_draft_input_v2(bonus_tokens=bonus, new_seq_lens=seq_lens)
        return seq_lens, overlap_utils.RelayPayload.from_draft_input(draft_input)

    seq_lens, payload = relayed_step()
    future_map.publish(rows, seq_lens)
    future_map.stash(rows, payload)
    assert future_map._bonus_before_publish

    seq_lens, payload = relayed_step()
    seq_lens.sub_(1)
    payload.bonus_tokens.add_(1)
    with pytest.raises(RuntimeError):
        future_map.publish(rows, seq_lens)
    with pytest.raises(RuntimeError):
        future_map.stash(rows, payload)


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


def test_selector_sampling_accept_gathers_the_bonus_where_the_tensors_are():
    """Host tensors keep the torch bonus gather: the bonus is the target's token
    at each request's first unaccepted row."""
    from sglang.kernels.ops.speculative.dspark import dspark_accept
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    bs, block, vocab = 3, 5, 32
    correct = torch.tensor([4, 1, 0], dtype=torch.int32)
    flat_rows = torch.arange(bs * block, dtype=torch.int32)

    def fake_chain(*, predicts, accept_index, accept_token_num, **_):
        # What the chain-verify kernel leaves: the target's token of every row
        # and the flat row ids along each request's accept path.
        predicts.copy_(100 + flat_rows)
        accept_index.copy_(flat_rows.view(bs, block))
        accept_token_num.copy_(correct)

    candidate_ids = torch.zeros((bs, block - 1, 2), dtype=torch.int64)
    candidate_ids[..., 1] = 1
    worker = SimpleNamespace(
        _draft_probs_buf=None, _block_verification=False, _split_accept_group=None
    )
    with mock.patch.object(
        dspark_accept, "chain_speculative_sampling_triton", fake_chain
    ):
        num_correct_drafts, bonus_tokens, cap_trim_lens = (
            worker_mod.DFlashWorkerV2._selector_sampling_accept(
                worker,
                candidates=torch.zeros((bs, block), dtype=torch.int64),
                next_token_logits=torch.zeros(bs * block, vocab),
                candidate_ids=candidate_ids,
                q_rows=torch.full(candidate_ids.shape, 0.5),
                sampling_info=SimpleNamespace(
                    temperatures=torch.ones(bs, 1), facts=SamplingFacts()
                ),
                draft_input=None,
            )
        )
    assert num_correct_drafts.tolist() == [4, 1, 0]
    assert bonus_tokens.dtype == torch.int64
    assert bonus_tokens.tolist() == [
        100 + request * block + num_correct
        for request, num_correct in enumerate([4, 1, 0])
    ]
    assert cap_trim_lens.tolist() == [0, 0, 0]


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


def _shard_topk(checked_rows=(8, 16)):
    from sglang.srt.speculative.dflash_sparse_verify import DFlashShardTopK

    shard_topk = DFlashShardTopK(
        softcap=20.0, vocab_size=_SPARSE_WORLD * _SPARSE_SHARD, tp_size=_SPARSE_WORLD
    )
    # As prewarm leaves it for blocks of 8 rows and up to two requests.
    shard_topk._checked_rows = frozenset(checked_rows)
    return shard_topk


def _shard_topk_step(case):
    """A verify step of two requests with top_k 64, unless ``case`` says otherwise:
    the bound verify, the top_k fields DFlashDraftInputV2 reports, the row count."""
    top_ks = case.get("top_ks", (64, 64))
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
    draft_input = SimpleNamespace(
        max_top_k=max(top_ks),
        uniform_top_k_value=top_ks[0] if len(set(top_ks)) == 1 else None,
    )
    return verify, draft_input, case.get("num_rows", bs * 8)


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (dict(), True),
        # A smaller top_k is a prefix of the 64 sorted candidates.
        (dict(top_ks=(20, 20)), True),
        # Min-p renormalizes the probabilities, not the logits.
        (dict(facts={"need_min_p": True}), True),
        (dict(top_ks=(65, 65)), False),
        (dict(top_ks=(64, 20)), False),
        (dict(shard_width=_SPARSE_SHARD + 1), False),
        # Row counts the start-up check did not go through; a lone row never is.
        (dict(num_rows=24), False),
        (dict(num_rows=1), False),
        # Before prewarm, and after a check that met another top-k.
        (dict(checked_rows=()), False),
        (dict(facts={"need_top_p": True}), False),
        # One of the stages SamplingFacts.edits_logits covers.
        (dict(facts={"grammar": True}), False),
        (dict(sampling_mask_batch_indices=torch.zeros(1)), False),
        (dict(return_logprob=True), False),
    ],
)
def test_shard_topk_is_eligible_only_where_the_verify_reads_one_topk(case, expected):
    """The shards' top-k stands in only at a row count the start-up check went through,
    and where the dense verify reads its logits through one top-k of at most 64."""
    verify, draft_input, num_rows = _shard_topk_step(case)
    eligible = _shard_topk(case.get("checked_rows", (8, 16))).eligible(
        verify=verify,
        max_top_k=draft_input.max_top_k,
        uniform_top_k_value=draft_input.uniform_top_k_value,
        num_rows=num_rows,
        shard_width=case.get("shard_width", _SPARSE_SHARD),
    )
    assert eligible is expected


@pytest.mark.parametrize(
    ("case", "expected"),
    [
        (dict(), True),
        # 32769 columns, the floor itself.
        (dict(tp_size=3, shard=10923), True),
        # CUDA, and HIP cards whose sampler is not prewarmed: nothing would run
        # the start-up check that opens the path.
        (dict(gfx95=False), False),
        (dict(sampling_verify=False), False),
        # FlashInfer's radix select picks other ids among tied logits.
        (dict(flashinfer=True), False),
        (dict(softcap=None), False),
        (dict(tp_size=1), False),
        (dict(has_selector=False), False),
        # The head's shards hold padding columns past the vocabulary.
        (dict(shard=10001, vocab_size=40000), False),
        (dict(valid_vocab_limit=32000), False),
        (dict(lm_head=None), False),
        # A shard narrower than the 64-candidate shortlist.
        (dict(tp_size=1024, shard=63), False),
        # The shortlist carries each token id in an fp32.
        (dict(shard=1 << 22), False),
        # 32768 columns: torch.topk may run a kernel there whose tied ids race.
        (dict(shard=8192), False),
        # The probes read the gathered rows of every verify.
        (dict(nan_check=True), False),
        (dict(async_assert=True), False),
    ],
)
def test_shard_topk_is_built_only_where_it_selects_what_the_dense_verify_does(
    case, expected, monkeypatch
):
    """The shard top-k keeps the lowest ids among tied softcapped logits,
    so it is built only where radix_topk is a torch.topk that keeps them too."""
    from sglang.srt.environ import envs
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    args = dict(
        gfx95=True,
        sampling_verify=True,
        flashinfer=False,
        softcap=20.0,
        tp_size=_SPARSE_WORLD,
        has_selector=True,
        shard=8193,
        vocab_size=None,
        valid_vocab_limit=None,
        lm_head=_SparseHead(),
        nan_check=False,
        async_assert=False,
    )
    args.update(case)
    if args["lm_head"] is not None:
        args["lm_head"].num_embeddings_per_partition = args["shard"]
    vocab_size = args["vocab_size"] or args["tp_size"] * args["shard"]
    monkeypatch.setattr(sparse_mod, "is_gfx95_supported", lambda: args["gfx95"])
    monkeypatch.setattr(
        sparse_mod,
        "is_dflash_sampling_verify_available",
        lambda: args["sampling_verify"],
    )
    monkeypatch.setattr(
        sparse_mod, "is_flashinfer_available", lambda: args["flashinfer"]
    )
    with (
        envs.SGLANG_ENABLE_NAN_LOGITS_CHECK.override(args["nan_check"]),
        envs.SGLANG_ENABLE_ASYNC_ASSERT.override(args["async_assert"]),
    ):
        built = sparse_mod.DFlashShardTopK.create(
            logits_processor=SimpleNamespace(
                final_logit_softcapping=args["softcap"],
                vocab_size=vocab_size,
                valid_vocab_limit=args["valid_vocab_limit"] or vocab_size,
            ),
            tp_size=args["tp_size"],
            has_selector=args["has_selector"],
            lm_head=args["lm_head"],
        )
    assert (built is not None) is expected


def test_shard_topk_floor_clears_torch_natives_topk_kernels():
    """torch._native's gfx950 top-k kernels need not keep the lowest ids among ties;
    the floor must stay above every row width their gate tables reach at k <= 64."""
    flydsl_impl = pytest.importorskip("torch._native.ops.topk.flydsl_impl")
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    widest = [
        n_max
        for (k_min, _), (_, n_max) in flydsl_impl._RADIX_GATE_RANGES
        if k_min <= sparse_mod.SHARD_TOPK_WIDTH
    ]
    if min(flydsl_impl._REGISTER_KS) <= sparse_mod.SHARD_TOPK_WIDTH:
        widest.append(flydsl_impl._REGISTER_N_BOUNDS[1])
    assert sparse_mod._SHARD_TOPK_MIN_VOCAB > max(widest)


_NAN = float("nan")


@pytest.mark.parametrize(
    ("dense", "shard", "same"),
    [
        # Float-equal values in another order, NaNs whatever their payload.
        (([5.0, 3.0, 3.0], [10, 20, 30]), ([5.0, 3.0, 3.0], [10, 30, 20]), True),
        (([_NAN, 0.0, -0.0], [7, 1, 2]), ([_NAN, 0.0, 0.0], [7, 2, 1]), True),
        # The same ids and the same values, attached the other way round.
        (([5.0, 3.0, 1.0], [10, 20, 30]), ([5.0, 3.0, 1.0], [20, 10, 30]), False),
        # The same value at every id, which the softmax would sum in another order.
        (([5.0, 3.0, 1.0], [10, 20, 30]), ([3.0, 5.0, 1.0], [20, 10, 30]), False),
        (([5.0, 3.0, 1.0], [10, 20, 30]), ([5.0, _NAN, 1.0], [10, 20, 30]), False),
    ],
)
def test_same_topk_is_what_gives_the_dense_accept_the_same_probabilities(
    dense, shard, same
):
    """The dense accept takes the top-k's softmax in place order and scatters it by id,
    so two top-k must agree in floats place by place and in the value at each id."""
    from sglang.srt.speculative.dflash_sparse_verify import _same_topk

    def rows(values, ids):
        return torch.tensor([values, values]), torch.tensor([ids, ids])

    logits, ids = rows(*shard)
    assert bool(_same_topk(dense=rows(*dense), logits=logits, ids=ids)) is same


@pytest.mark.parametrize(
    ("case", "opened"),
    [
        (dict(), {4, 8, 12}),
        # The dense top-k keeps other ids among tied logits on this build,
        # at one row count only or at one of the two top-k sizes only.
        (dict(dense_other_ids_at_rows=8), set()),
        (dict(dense_other_ids_at_k=64), set()),
        (dict(dense_other_ids_at_k=20), set()),
        # Another rank's check failed, or got less far.
        (dict(group_min=0), set()),
        (dict(group_min=8), {4, 8}),
        # More requests than the check goes through keep the dense gather.
        (dict(max_probe_batch=2), {4, 8}),
        # torch.topk sorts a lone row whole, so one row is never opened.
        (dict(block_size=1), {2, 3}),
    ],
)
def test_shard_topk_opens_only_at_row_counts_where_it_matched_the_dense_topk(
    case, opened, monkeypatch
):
    """Which ids torch.topk keeps among ties changes with the build and the shape,
    so prewarm opens only row counts at which every rank saw the shards match it."""
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod
    from sglang.test.kernels import dflash_shard_topk as reference

    def gathered_softcap(gathered, softcap, output):
        world, _, shard = gathered.shape
        rows = output.shape[0]
        full = gathered[:, :rows].transpose(0, 1).reshape(rows, world * shard)
        return output.copy_(reference.softcap_reference(full, softcap))

    packs = []

    def pack(logits_shard, *, softcap, col_offset):
        packs.append((tuple(logits_shard.shape), col_offset))
        return reference.pack_softcapped_shard_topk_reference(
            logits_shard, softcap=softcap, col_offset=col_offset
        )

    def dense_topk(scores, k):
        other_ids = k == case.get("dense_other_ids_at_k")
        other_ids |= scores.shape[0] == case.get("dense_other_ids_at_rows")
        return reference.shard_topk_oracle(scores, k, lowest_ids=not other_ids)

    monkeypatch.setattr(sparse_mod, "gathered_softcap_logits", gathered_softcap)
    monkeypatch.setattr(sparse_mod, "pack_softcapped_shard_topk", pack)
    monkeypatch.setattr(
        sparse_mod, "merge_shard_topk", reference.merge_shard_topk_reference
    )
    monkeypatch.setattr(sparse_mod, "radix_topk", dense_topk)
    monkeypatch.setattr(
        sparse_mod,
        "_group_min",
        lambda value, cpu_group: min(value, case.get("group_min", value)),
    )
    monkeypatch.setattr(sparse_mod, "_PROBE_MAX_BATCH", case.get("max_probe_batch", 64))
    block_size = case.get("block_size", 4)
    shard_topk = _shard_topk(checked_rows=())
    shard_topk.prewarm(
        device=torch.device("cpu"),
        block_size=block_size,
        max_batch_size=3,
        tp_group=SimpleNamespace(rank_in_group=2, cpu_group=None),
    )
    verify, draft_input, _ = _shard_topk_step({})
    eligible_rows = {
        rows
        for rows in range(1, 17)
        if shard_topk.eligible(
            verify=verify,
            max_top_k=draft_input.max_top_k,
            uniform_top_k_value=draft_input.uniform_top_k_value,
            num_rows=rows,
            shard_width=_SPARSE_SHARD,
        )
    }
    assert eligible_rows == opened
    # This rank's own launch ran, so its first step compiles nothing in traffic.
    assert ((block_size, _SPARSE_SHARD), 2 * _SPARSE_SHARD) in packs


def test_group_min_is_the_lowest_value_any_rank_holds(monkeypatch):
    """Every rank acts on the group's most cautious answer about the start-up check:
    a rank whose own check failed, or went less far, bounds what all of them open."""
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    groups = []

    def all_reduce(tensor, op, group):
        # A group whose other rank holds 8.
        groups.append(group)
        other = torch.tensor([8])
        if op == torch.distributed.ReduceOp.MIN:
            tensor.copy_(torch.minimum(tensor, other))
        elif op == torch.distributed.ReduceOp.MAX:
            tensor.copy_(torch.maximum(tensor, other))
        else:
            tensor.add_(other)

    monkeypatch.setattr(torch.distributed, "all_reduce", all_reduce)
    assert sparse_mod._group_min(value=12, cpu_group="tp cpu group") == 8
    assert sparse_mod._group_min(value=0, cpu_group="tp cpu group") == 0
    assert groups == ["tp cpu group"] * 2


def test_shard_topk_gathers_rank_major_shortlists_of_softcapped_logits(monkeypatch):
    """Each rank softcaps before it shortlists, with ids offset by its shard,
    so the merge of the rank-major gather must not softcap again."""
    from sglang.srt.speculative import dflash_sparse_verify as sparse_mod

    calls = []

    def fake_pack(logits_shard, *, softcap, col_offset):
        calls.append(("pack", softcap, col_offset))
        return torch.full((logits_shard.shape[0], 128), 7.0)

    def all_gather(output, input):
        output.copy_(torch.cat([input + rank for rank in range(_SPARSE_WORLD)]))

    def fake_merge(gathered, *, world, softcap, max_top_k, ids_dtype):
        calls.append(("merge", world, softcap, max_top_k))
        # What the all-gather delivered, every rank's 32 rows after the one before.
        ranks = torch.arange(_SPARSE_WORLD).repeat_interleave(32)[:, None]
        assert torch.equal(gathered, (7.0 + ranks).expand(-1, 128))
        return torch.ones(32, 64), torch.ones(32, 64, dtype=ids_dtype)

    monkeypatch.setattr(sparse_mod, "pack_softcapped_shard_topk", fake_pack)
    monkeypatch.setattr(sparse_mod, "merge_shard_topk", fake_merge)
    group = SimpleNamespace(
        world_size=_SPARSE_WORLD, rank_in_group=2, all_gather_into_tensor=all_gather
    )
    shard_topk = _shard_topk()
    topk = shard_topk.topk(tp_group=group, logits_shard=torch.zeros(32, _SPARSE_SHARD))
    assert calls == [
        ("pack", 20.0, 2 * _SPARSE_SHARD),
        ("merge", _SPARSE_WORLD, None, 64),
    ]
    assert topk.ids.dtype == torch.int64
    assert topk.vocab_size == _SPARSE_WORLD * _SPARSE_SHARD
    assert shard_topk.verify_ct == 1


def test_shard_topk_feeds_the_dense_selector_accept(monkeypatch):
    """A verify left on its shards has no logits: the dense selector accept gets the
    shards' top-k instead and sizes its dense q by the top-k's vocabulary."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", 0)
    bs, block, vocab = 2, 4, 32
    seen = {}

    def fake_execute(**kwargs):
        seen.update(kwargs)
        return (
            torch.ones(bs, dtype=torch.int32),
            torch.zeros(bs, dtype=torch.int64),
            torch.zeros(bs, dtype=torch.int32),
        )

    monkeypatch.setattr(worker_mod.AcceptSampling, "execute", fake_execute)
    worker = SimpleNamespace(
        _selector_sample=(
            torch.zeros(bs, block - 1, 2, dtype=torch.int64),
            torch.full((bs, block - 1, 2), 0.5),
        ),
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        block_size=block,
        _draft_probs_buf=None,
        _block_verification=False,
        _split_accept_group=None,
        _use_triton_accept_bonus=False,
    )
    worker._selector_sampling_accept = partial(
        worker_mod.DFlashWorkerV2._selector_sampling_accept, worker
    )
    target_topk = SimpleNamespace(vocab_size=vocab)
    accept = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.zeros(bs, block, dtype=torch.int64),
        next_token_logits=None,
        sampling_info=None,
        draft_input=SimpleNamespace(max_top_k=64),
        prefix_lens=torch.zeros(bs, dtype=torch.int64),
        bs=bs,
        target_topk=target_topk,
    )
    assert seen["target_topk"] is target_topk
    assert seen["target_logits"] is None
    assert tuple(seen["draft_probs"].shape) == (bs, block - 1, vocab)
    assert accept.num_correct_drafts.tolist() == [1, 1]


@pytest.mark.parametrize(
    ("case", "reader"),
    [
        (dict(), "topk"),
        (dict(sparse=True), "sparse"),
        (dict(argmax=True), "argmax"),
        # Each of these keeps the dense gather.
        (dict(ragged=True), None),
        (dict(selector_sample=None), None),
        (dict(simulate_acc_len=4), None),
        (dict(shard_topk=None), None),
        (dict(top_ks=(64, 20)), None),
        (dict(num_rows=24), None),
        # The forward gathered the rows itself: nothing is deferred.
        (dict(deferred=False), None),
    ],
)
def test_deferred_shard_goes_to_one_reader_or_is_gathered(case, reader, monkeypatch):
    """A deferred vocab shard has one reader: argmax, the sparse verify or the top-k;
    any other step gathers the rows first, and one that keeps the shard never does."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", case.get("simulate_acc_len", 0))
    verify, draft_input, num_rows = _shard_topk_step(case)
    deferred = case.get("deferred", True)
    logits_output = SimpleNamespace(
        next_token_logits_layout=SimpleNamespace(kind="vocab") if deferred else None,
        next_token_logits=torch.zeros(num_rows, _SPARSE_SHARD),
    )
    gathered = []
    worker = SimpleNamespace(
        _target_logits_processor=SimpleNamespace(
            materialize_deferred_logits=gathered.append
        ),
        _can_skip_verify_logits=lambda verify: case.get("argmax", False),
        _sparse_verify=(
            SimpleNamespace(eligible=lambda **_: True) if case.get("sparse") else None
        ),
        _shard_topk=case.get("shard_topk", _shard_topk()),
        _selector_sample=case.get("selector_sample", object()),
    )
    got = worker_mod.DFlashWorkerV2._deferred_shard_reader(
        worker,
        verify=verify,
        logits_output=logits_output,
        layout=object() if case.get("ragged") else None,
        draft_input=draft_input,
    )
    assert got == reader
    assert gathered == ([logits_output] if deferred and reader is None else [])


@pytest.mark.parametrize("reuse", [True, False])
@pytest.mark.parametrize("step", ["uncut", "cutoff", "evicted", "first_row", "greedy"])
def test_uncut_accept_lens_is_accept_lens_only_when_nothing_was_cut(
    monkeypatch, step, reuse
):
    """A step that no cutoff, eviction clamp or first-row-only cut shortened hands
    its accept_lens out as the uncut length; a cut step adds its cut tokens back.
    The scheduler still gets its own host copy of each. A greedy accept reports no
    cutoff trims, and its step no uncut length, on any device."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    monkeypatch.setattr(worker_mod, "SIMULATE_ACC_LEN", 0)
    # The reuse is HIP only.
    monkeypatch.setattr(worker_mod, "_is_hip", reuse)
    # Row 0 accepts no draft and row 2 one; row 1 accepts all three, or one of
    # them under the cutoff, which trims the other two.
    layout = None
    if step == "cutoff":
        layout = SimpleNamespace(verify_lens=torch.tensor([4, 2, 4], dtype=torch.int32))
    cut = layout is not None
    evicted = step == "evicted"
    num_correct_drafts = torch.tensor([0, 1 if cut else 3, 1], dtype=torch.int32)
    cap_trim_lens = torch.tensor([0, 2 if cut else 0, 0], dtype=torch.int32)
    worker = SimpleNamespace(
        _selector_sample=(None, None),
        _selector_sampling_accept=lambda **kwargs: (
            num_correct_drafts,
            torch.tensor([11, 12, 13]),
            cap_trim_lens,
        ),
        _tp_sync=SimpleNamespace(sync=lambda site, tensor: None),
        _use_triton_accept_bonus=False,
        block_size=4,
        _streaming_session_enabled=evicted,
        _eviction_clamped_accept_len=(
            worker_mod.DFlashWorkerV2._eviction_clamped_accept_len
        ),
    )
    prefix_lens = torch.tensor([100, 200, 300])
    accept = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.tensor([[9, 1, 2, 3], [9, 4, 5, 6], [9, 7, 8, 0]]),
        next_token_logits=None,
        sampling_info=None,
        draft_input=None,
        prefix_lens=prefix_lens,
        bs=3,
        # A resolved argmax makes the accept greedy; it accepts 0, 3 and 1 drafts.
        target_predict=(
            torch.tensor([[11, 15, 15, 15], [4, 5, 6, 12], [7, 13, 15, 15]])
            if step == "greedy"
            else None
        ),
        cutoff_verify_lens=None if layout is None else layout.verify_lens,
    )
    # Request 1 asks for an eviction with two tokens left, in every step;
    # the clamp cuts its accept to them only with streaming sessions.
    accept = worker_mod.DFlashWorkerV2._clamp_eviction_verify_accept(
        worker,
        batch=_batch_with_request_1_evicting(tokens_left=2),
        accept=accept,
        prefix_lens=prefix_lens,
    )
    # Request 1's processor reads no uncommitted output ids: commit cuts it.
    first_row = step == "first_row"
    verify = VerifyStep(
        batch=SimpleNamespace(
            sampling_info=SimpleNamespace(
                facts=SamplingFacts(custom_logit_processor=first_row),
                custom_logit_processors=[
                    SimpleNamespace(
                        rows=torch.tensor([1]),
                        processor=SimpleNamespace(
                            supports_uncommitted_output_ids=False
                        ),
                    )
                ],
                penalties=None,
            ),
            return_logprob=False,
        ),
        rows=None,
        watermark=None,
    )
    accept = verify.commit(accept, logits_output=None)
    request_1_accept_len = 1 if first_row else (2 if cut or evicted else 4)
    assert accept.accept_lens.tolist() == [1, request_1_accept_len, 2]

    uncut_accept_lens = worker_mod.DFlashWorkerV2._uncut_accept_lens(
        worker, accept=accept, verify=verify, layout=layout
    )
    if step == "greedy":
        assert accept.cap_trim_lens is None
        assert uncut_accept_lens is None
        return
    assert uncut_accept_lens.dtype == accept.accept_lens.dtype
    assert uncut_accept_lens.tolist() == [1, 4, 2]
    assert (uncut_accept_lens is accept.accept_lens) == (reuse and step == "uncut")

    monkeypatch.setattr(
        "sglang.srt.managers.utils._async_d2h", lambda tensor: tensor.clone()
    )
    result = GenerationBatchResult(
        logits_output=LogitsProcessorOutput(next_token_logits=None),
        next_token_ids=accept.tokens.reshape(-1),
        accept_lens=accept.accept_lens,
        block_accept_lens=uncut_accept_lens,
        copy_done=SimpleNamespace(record=lambda: None),
    )
    result.copy_to_cpu(return_logprob=False)
    # A host-side edit of one length must not reach the other.
    result.accept_lens.zero_()
    assert result.block_accept_lens.tolist() == [1, 4, 2]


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
