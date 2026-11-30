import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch

from sglang.srt.models.dflash import (
    CandidateSelector,
    DFlash2DraftModel,
    _grouped_conv,
    candidate_topk,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo, SamplingFacts
from sglang.srt.sampling.verify_accept import ChainAccept
from sglang.srt.speculative.dflash_utils import (
    commit_accept,
    parse_dflash_draft_config,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=42, suite="base-a-test-cpu")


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
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.get_parallel",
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
        "sglang.srt.models.dflash.get_parallel", lambda: SimpleNamespace(tp_size=2)
    )

    candidate_ids, unary_logits = DFlash2DraftModel.compute_candidates(model, hidden)

    expected_logits, expected_ids = torch.topk(
        torch.matmul(hidden, full_weight.T), k, dim=-1
    )
    torch.testing.assert_close(candidate_ids, expected_ids)
    torch.testing.assert_close(unary_logits, expected_logits.float())


def test_a_head_sharded_over_another_group_is_rejected(monkeypatch):
    lm_head = SimpleNamespace(
        weight=torch.empty(6, 4, dtype=torch.bfloat16), quant_method=None, tp_size=4
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.get_parallel", lambda: SimpleNamespace(tp_size=2)
    )
    with pytest.raises(RuntimeError, match="--enable-dp-lm-head"):
        candidate_topk(torch.randn(2, 4, dtype=torch.bfloat16), lm_head, 4)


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

    assert accept.correct_len.tolist() == [0]
    assert accept.commit_lens.tolist() == [1]
    assert accept.bonus.tolist() == [7]
    assert accept.out_tokens.tolist() == [[7, 0]]
    assert accept.cap_trim_lens is None
    assert observed["target_predict"].tolist() == [[1, 0]]
    assert sync_sites == [worker_mod.SpecTpSyncSite.DFLASH_ACCEPT_GREEDY]


def test_tree_accept_returns_chain_accept():
    from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2

    tokens = torch.tensor([[7, 0], [3, 9]])
    commit_lens = torch.tensor([1, 2], dtype=torch.int32)
    bonus = torch.tensor([7, 9])
    worker = SimpleNamespace(
        _tree=object(),
        _kv_move=object(),
        _accept_tree=lambda **kwargs: (tokens, commit_lens, bonus),
    )
    accept = DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.tensor([[1, 4], [2, 3]]),
        next_token_logits=None,
        sampling_info=SamplingBatchInfo.greedy(2, vocab_size=10, device="cpu"),
        draft_input=None,
        prefix_lens=torch.tensor([10, 20], dtype=torch.int64),
        bs=2,
        target_predict=tokens.flatten(),
        tree_loc=torch.arange(4).reshape(2, 2),
    )
    assert isinstance(accept, ChainAccept)
    torch.testing.assert_close(accept.correct_len, commit_lens - 1)
    torch.testing.assert_close(accept.new_seq_lens, torch.tensor([11, 22]))
    assert accept.commit_lens is commit_lens
    assert accept.out_tokens is tokens
    assert accept.bonus is bonus
    assert accept.cap_trim_lens is None


def test_mixed_verify_result_carries_the_kv_weight_version_record(monkeypatch):
    """With --enable-prefill-weight-versions, a prompt finishing in a mixed DFlash
    step needs the target forward's KV weight-version record in the result."""
    from sglang.srt.speculative import dflash_worker_v2 as w

    worker, record, rows = object.__new__(w.DFlashWorkerV2), object(), torch.arange(2)
    req = object()
    batch = SimpleNamespace(
        decoding_reqs=[req],
        reqs=[req],
        extend_lens=[],
        prefix_lens=[],
        seq_lens=torch.tensor([5]),
        seq_lens_cpu=torch.tensor([5]),
        req_pool_indices=torch.tensor([0]),
        input_ids=torch.tensor([7]),
        out_cache_loc=torch.tensor([3]),
        hicache_consumer_index=0,
        sampling_info=SamplingBatchInfo.greedy(1, vocab_size=4, device="cpu"),
    )
    logits = torch.zeros(2, 4)
    target_out = SimpleNamespace(
        logits_output=SimpleNamespace(
            next_token_logits=logits, hidden_states=torch.zeros(2, 3)
        ),
        can_run_cuda_graph=False,
        kv_weight_version_record=record,
    )
    worker.__dict__.update(
        block_size=2,
        device="cpu",
        model_runner=None,
        _bind=None,
        _tree=None,
        _wait_for_fused_hicache_load=lambda b: None,
        _target_worker=SimpleNamespace(
            set_hicache_consumer=lambda i: None,
            forward_batch_generation=lambda **k: target_out,
        ),
        _draft_block=lambda *a, **k: SimpleNamespace(
            tokens=torch.zeros(1, 2, dtype=torch.long),
            verify_out_cache_loc=rows,
            tree=False,
            iteration_ids=None,
            positions=None,
        ),
        _target_logits_processor=SimpleNamespace(is_deferred_shard=lambda _: False),
        _tp_sync=SimpleNamespace(sync=lambda *a: None),
        _accept_block=lambda **k: ChainAccept(
            correct_len=torch.tensor([0]),
            bonus=torch.tensor([5]),
            commit_lens=torch.tensor([1]),
            out_tokens=torch.tensor([[5, 0]]),
            new_seq_lens=torch.tensor([5]),
        ),
        _draft_write_ids=lambda *a: rows,
        _append_target_hidden_to_draft_kv_by_loc=lambda **k: None,
        _make_next_draft_input_decode=lambda **k: None,
    )
    monkeypatch.setattr(
        w.ForwardBatch, "init_new", lambda *a, **k: SimpleNamespace(iteration_ids=None)
    )
    with patch.object(w, "maybe_detect_nan") as detect_nan:
        result = worker._forward_mixed_verify(batch)
    detect_nan.assert_called_once_with(logits, "verify: model logits")
    assert result.mixed_verify
    assert result.kv_weight_version_record is record


def test_deferred_mixed_tails_wait_for_the_d2h_copy_once():
    """A mixed DFlash step binds its decode tails inside the forward, whose isolation
    then restores the batch; the scheduler's batch must still end with the fresh
    lengths, behind one wait on the D2H stream per step."""
    from sglang.srt.managers.overlap_utils import FutureMap

    waits = []
    fm = object.__new__(FutureMap)
    fm.fwd_prepare_d2h_stream = SimpleNamespace(synchronize=lambda: waits.append(1))
    fm.new_seq_lens_cpu_pinned = torch.tensor([0, 9, 0, 6])
    fm.deferred_tails = torch.tensor([3, 1])
    batch = SimpleNamespace(
        seq_lens_cpu=torch.tensor([4, 5, 2, 2]),
        seq_lens_sum=13,
        prefix_lens=[0, 1, 1, 1],
    )
    scheduled = dict(vars(batch))
    fm.bind_tails(batch)  # the worker's callback
    bound = dict(vars(batch))
    vars(batch).update(scheduled)  # the forward isolation restores the batch
    fm.finish_deferred_tails(batch)
    assert waits == [1] and fm.deferred_tails is None
    assert batch.prefix_lens == bound["prefix_lens"] == [0, 1, 6, 9]
    assert batch.seq_lens_cpu.tolist() == [4, 5, 7, 10] and batch.seq_lens_sum == 26
    fm.finish_deferred_tails(batch)  # nothing deferred: no wait
    assert waits == [1]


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
        tokens, num_accept = commit_accept(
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
        _accept_len_buf=None,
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
        assert accept.out_tokens.tolist() == [
            [11, 2, 3, 0],
            [4, 5, 6, 12],
            [7, 13, 0, 0],
        ]
        assert accept.commit_lens.dtype == torch.int32
        assert accept.commit_lens.tolist() == [1, 4, 2]
        assert accept.new_seq_lens.tolist() == [101, 204, 302]
        if branch == "triton_failed":
            continue
        assert accept.out_tokens.data_ptr() == worker._out_tokens_bufs[slot].data_ptr()
        assert (
            accept.commit_lens.data_ptr() == worker._commit_lens_bufs[slot].data_ptr()
        )
        assert (
            accept.new_seq_lens.data_ptr() == worker._new_seq_lens_bufs[slot].data_ptr()
        )
    assert len(launches) == (0 if branch == "triton_failed" else 2)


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


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
