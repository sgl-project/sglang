import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.models.dflash import (
    CandidateSelector,
    DFlash2DraftModel,
    _grouped_conv,
    candidate_topk,
)
from sglang.srt.sampling.sampling_batch_info import SamplingBatchInfo
from sglang.srt.sampling.sampling_params import TOP_K_ALL
from sglang.srt.sampling.sampling_pipeline import SamplingPipeline
from sglang.srt.speculative.dflash_utils import parse_dflash_draft_config
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=42, suite="base-a-test-cpu")


@pytest.mark.parametrize("fields", [{}, {"shift_label": False}, {"shift_label": True}])
def test_legacy_selector_shift_label_parsing_is_unchanged(fields):
    config = parse_dflash_draft_config(
        draft_hf_config={
            "architectures": ["DFlash2DraftModel"],
            # The new default belongs to the draft architecture, not every
            # draft that happens to use the GigaChat config class/model_type.
            "model_type": "gigachat4",
            "num_hidden_layers": 2,
            "shift_label": True,
            "dflash_config": {"selector_rank": 2, "selector_top_k": 1, **fields},
        }
    )
    assert config.shift_label is None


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
            sampling_info=None,
        )
    else:
        sampler = worker_mod._SelectorDraftSampler(
            draft_model=model,
            block_size=4,
            max_bs=2,
            device="cpu",
            sampling_enabled=False,
        )
        sampler(hidden.view(-1, 2), block_ids.flatten())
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
    )
    warmup = torch.cuda.Stream()
    warmup.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(warmup):
        for _ in range(3):
            sampler(hidden.view(-1, 2), block_ids.flatten())
    torch.cuda.current_stream().wait_stream(warmup)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        sampler(hidden.view(-1, 2), block_ids.flatten())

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


def test_merged_candidates_gather_over_the_head_group(monkeypatch):
    packed, gathered = torch.zeros(2, 8), torch.ones(2, 16)
    ids, vals = torch.zeros(2, 4, dtype=torch.long), torch.zeros(2, 4)
    lm_head = SimpleNamespace(
        weight=torch.empty(6, 4, dtype=torch.bfloat16),
        quant_method=None,
        shard_indices=SimpleNamespace(num_org_elements=6, org_vocab_start_index=6),
        tp_size=2,
        tp_group=SimpleNamespace(
            all_gather=lambda x, dim: gathered if x is packed else None
        ),
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.get_parallel", lambda: SimpleNamespace(tp_size=2)
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash._project_candidate_logits",
        lambda hidden, lm_head, num_org, use_quant_head: torch.zeros(2, num_org),
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.topk_packed",
        lambda logits, k, start: packed,
        raising=False,
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.merge_candidates",
        lambda g, k, multiplier, softcap: (ids, vals) if g is gathered else None,
        raising=False,
    )

    out = candidate_topk(
        torch.randn(2, 4, dtype=torch.bfloat16),
        lm_head,
        4,
        merged_unary_transform=(1.0, None),
    )

    assert out[0] is ids and out[1] is vals and out[2] is None


def test_a_head_sharded_over_another_group_is_rejected(monkeypatch):
    lm_head = SimpleNamespace(
        weight=torch.empty(6, 4, dtype=torch.bfloat16), quant_method=None, tp_size=4
    )
    monkeypatch.setattr(
        "sglang.srt.models.dflash.get_parallel", lambda: SimpleNamespace(tp_size=2)
    )
    with pytest.raises(RuntimeError, match="--enable-dp-lm-head"):
        candidate_topk(torch.randn(2, 4, dtype=torch.bfloat16), lm_head, 4)


@pytest.mark.parametrize("head_tp_size", [1, 3])
def test_fused_candidates_need_a_power_of_two_head_split(monkeypatch, head_tp_size):
    calls = []

    def fake_candidate_topk(hidden, lm_head, k, **kwargs):
        calls.append(kwargs)
        return torch.zeros(2, k, dtype=torch.long), torch.zeros(2, k), None

    monkeypatch.setattr("sglang.srt.models.dflash.candidate_topk", fake_candidate_topk)
    model = SimpleNamespace(
        lm_head=SimpleNamespace(tp_size=head_tp_size),
        candidate_selector=SimpleNamespace(top_k=4),
        _transform_unary_logits=lambda logits: logits.float(),
        merge_candidates_fused=True,
    )
    DFlash2DraftModel.compute_candidates(model, torch.randn(2, 4))
    assert calls == [{}]


def test_worker_folds_a_gate_admitted_quantized_selector_head(monkeypatch):
    """The pre-capture screen decides whether a quantized head reaches the
    graph-folded selector sampler or silently degrades to the eager per-round
    fallback -- a revert there keeps every compute_candidates test green, so
    the admission (and the rejection of an unsupported packed head) needs its
    own guard."""
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    built = {}
    built_sampler = object()

    def build_sampler(**kwargs):
        built.update(kwargs)
        return built_sampler

    monkeypatch.setattr(
        worker_mod,
        "_SelectorDraftSampler",
        build_sampler,
    )
    monkeypatch.setattr(
        worker_mod,
        "get_exec",
        lambda: SimpleNamespace(
            graph=SimpleNamespace(
                cuda_graph_config=SimpleNamespace(decode=SimpleNamespace(bs=[1]))
            )
        ),
    )
    quant_head = SimpleNamespace(
        weight=torch.empty(8, 2, dtype=torch.int8),
        quant_method=_FakeQuantMethod(torch.randn(6, 4), num_padded=2),
    )
    worker = SimpleNamespace(
        block_size=8,
        selector=object(),
        _target_tp_rank=0,
        ps=SimpleNamespace(tp_rank=0),
        draft_model=SimpleNamespace(lm_head=None),
        device="cpu",
        _selector_sampling_enabled=True,
        _acceptance_estimator=None,
        _runtime=None,
        _target_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(lm_head=quant_head))
        ),
    )

    sampler = worker_mod.DFlashWorkerV2._maybe_build_draft_sampler(worker)
    assert sampler is built_sampler
    assert built["sampling_enabled"] is True
    assert worker.draft_model.lm_head is quant_head

    # A packed head without an applicable quant method must stay eager.
    worker._target_worker.model_runner.model.lm_head = SimpleNamespace(
        weight=torch.empty(8, 2, dtype=torch.int8)
    )
    worker.draft_model.lm_head = None
    assert worker_mod.DFlashWorkerV2._maybe_build_draft_sampler(worker) is None
    assert worker.draft_model.lm_head is None


def test_disabled_selector_sampling_forces_greedy_draft():
    from sglang.srt.speculative import dflash_worker_v2 as worker_mod

    sampling_info = SimpleNamespace(
        temperatures=torch.tensor([[0.7]]),
        top_ks=torch.tensor([[8]]),
        is_all_greedy=False,
    )

    sampler = worker_mod._SelectorDraftSampler.__new__(worker_mod._SelectorDraftSampler)
    sampler.temperatures = torch.zeros(1)
    sampler.greedy_mask = torch.zeros(1, dtype=torch.bool)
    sampler.sampling_enabled = False
    sampler.stage_sampling_params(bs=1, sampling_info=sampling_info)
    torch.testing.assert_close(sampler.temperatures, torch.ones(1))
    assert sampler.greedy_mask.tolist() == [True]

    sampler.sampling_enabled = True
    sampler.stage_sampling_params(bs=1, sampling_info=sampling_info)
    torch.testing.assert_close(sampler.temperatures, torch.tensor([0.7]))
    assert sampler.greedy_mask.tolist() == [False]
    observed = {}

    def sample_path(**kwargs):
        observed.update(kwargs)
        return torch.zeros((1, 1), dtype=torch.int64), torch.zeros((1, 1, 2))

    selector = SimpleNamespace(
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

    result = worker_mod.DFlashWorkerV2._accept_block(
        worker,
        candidates=torch.tensor([[9, 1]]),
        next_token_logits=torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]),
        sampling_info=SimpleNamespace(is_all_greedy=False),
        draft_input=object(),
        prefix_lens=torch.tensor([3]),
        bs=1,
    )

    accept_len, commit_lens, bonus, out_tokens, _, cap_trim_lens = result
    assert accept_len.tolist() == [0]
    assert commit_lens.tolist() == [1]
    assert bonus.tolist() == [7]
    assert out_tokens.tolist() == [[7, 0]]
    assert cap_trim_lens is None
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
        tokens, num_accept = worker_mod._commit_accept(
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
        sampling_info=SimpleNamespace(is_all_greedy=False),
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

    for slot, (_, commit_lens, _, out_tokens, new_seq_lens, _) in enumerate(rounds):
        assert out_tokens.tolist() == [[11, 2, 3, 0], [4, 5, 6, 12], [7, 13, 0, 0]]
        assert commit_lens.dtype == torch.int32
        assert commit_lens.tolist() == [1, 4, 2]
        if branch == "triton_failed":
            assert new_seq_lens is None
            continue
        assert new_seq_lens.tolist() == [101, 204, 302]
        assert out_tokens.data_ptr() == worker._out_tokens_bufs[slot].data_ptr()
        assert commit_lens.data_ptr() == worker._commit_lens_bufs[slot].data_ptr()
        assert new_seq_lens.data_ptr() == worker._new_seq_lens_bufs[slot].data_ptr()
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
        (dict(sampling_fields={"need_top_p_sampling": True}), False),
        (dict(sampling_fields={"need_min_p_sampling": True}), False),
        (dict(sampling_fields={"has_custom_logit_processor": True}), False),
        (dict(sampling_fields={"step_penalties": object()}), False),
        (dict(sampling_fields={"logit_bias": torch.zeros(1)}), False),
        (dict(sampling_fields={"watermark": object()}), False),
        (dict(sampling_fields={"sampling_mask_batch_indices": torch.zeros(1)}), False),
        (dict(batch_fields={"has_grammar": True}), False),
        (dict(batch_fields={"return_logprob": True}), False),
    ],
)
def test_sparse_verify_is_eligible_only_where_the_support_matches(case, expected):
    """Only a sampled batch with top_k <= 64, no logit adjustment and unpadded vocab
    shards may skip the dense gather; top_k -1 or above 64 keeps it."""
    top_ks = case.get("top_ks", (64, 20, 1, 64))
    bs = len(top_ks)
    sampling_info = SamplingBatchInfo(
        temperatures=torch.ones(bs, 1),
        top_ps=torch.ones(bs),
        top_ks=torch.tensor(top_ks, dtype=torch.int32),
        min_ps=torch.zeros(bs),
        is_all_greedy=False,
        is_any_greedy=1 in top_ks,
        need_top_p_sampling=False,
        need_top_k_sampling=any(k != TOP_K_ALL for k in top_ks),
        need_min_p_sampling=False,
        vocab_size=_SPARSE_WORLD * _SPARSE_SHARD,
    )
    batch = SimpleNamespace(
        has_grammar=False, return_logprob=False, sampling_info=sampling_info
    )
    for target, fields in (
        (batch, case.get("batch_fields", {})),
        (sampling_info, case.get("sampling_fields", {})),
    ):
        for name, value in fields.items():
            setattr(target, name, value)
    verify = SamplingPipeline(sampler=None, watermark=None).plan_verify(
        batch, watermark_full_mask=False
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
        lm_head=_SparseHead(),
    )
    args.update(case)
    with envs.SGLANG_OPT_DFLASH_SPARSE_VERIFY.override(args["enabled"]):
        built = sparse_mod.DFlashSparseVerify.create(
            logits_processor=SimpleNamespace(
                final_logit_softcapping=args["softcap"], vocab_size=args["vocab_size"]
            ),
            tp_size=args["tp_size"],
            has_selector=args["has_selector"],
            block_verification=args["block_verification"],
            lm_head=args["lm_head"],
        )
    assert (built is not None) is expected


def test_sparse_support_samples_even_with_a_resolved_argmax(monkeypatch):
    """The sparse path also hands over the support's argmax as target_predict, which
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
    accept_len, commit_lens, *_, cap_trim_lens = worker._accept_block(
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
    assert accept_len.tolist() == [1, 1]
    assert syncs == [worker_mod.SpecTpSyncSite.DFLASH_SELECTOR] * 2
    # Zero trims, like the dense selector accept, so block_accept_lens counts the step.
    assert cap_trim_lens.tolist() == [0, 0]
    assert (commit_lens + cap_trim_lens).tolist() == commit_lens.tolist()


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
