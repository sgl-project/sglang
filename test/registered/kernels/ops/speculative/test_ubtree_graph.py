# SPDX-License-Identifier: MIT
# Copyright (c) 2026 The DeepSpec Authors
# See python/sglang/srt/speculative/ubtree_components/LICENSE.

"""UBTree proposal, verify metadata, and cache-commit CUDA Graph regressions."""

import gc
import weakref
from collections import Counter
from contextlib import contextmanager
from types import SimpleNamespace

import msgspec
import pytest
import torch

from sglang.srt.speculative.ubtree_components.config import parse_ubtree_config
from sglang.srt.speculative.ubtree_components.epilogue import UBTreeVerifyEpilogue
from sglang.srt.speculative.ubtree_components.selector import UBTreeSelector
from sglang.srt.speculative.ubtree_components.tree_graph import build_ubtree_proposal
from sglang.srt.speculative.ubtree_info import UBTreeVerifyInput
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=90, stage="base-b-kernel-unit", runner_config="1-gpu-large")


def _config():
    return SimpleNamespace(
        vocab_size=17,
        hidden_size=8,
        block_size=5,
        ubtree_config={
            "rank": 4,
            "candidate_k": 3,
            "tree_budget": 5,
            "tree_supertree_width": 3,
            "factorizer_hidden_width": 6,
            "target_embedding_dim": 8,
            "depth_condition_count": 4,
            "objective": "kl",
            "adds_unary_logits": True,
            "token_factorizer": "target_embedding_mlp",
            "hidden_projection_type": "shared",
            "tree_depth_bonus": 0.0,
        },
    )


def _make_fa3_verify_backend(width, algorithm, *, max_bs=1):
    from sglang.srt.configs.model_config import AttentionArch
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend
    from sglang.srt.mem_cache.kv.alloc.id_space import IdSpace, IdSpaceKind
    from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
    from sglang.srt.runtime_context import get_context, get_parallel

    pool = SimpleNamespace(
        req_to_token=torch.arange(3 * 512, device="cuda").reshape(3, 512),
        row_width=512,
    )
    kv_pool = SimpleNamespace(
        layer_router=SimpleNamespace(routes_to=lambda kind: False),
        id_spaces=lambda: {IdSpaceKind.FULL: IdSpace(key=(IdSpaceKind.FULL, None))},
    )
    runner = SimpleNamespace(
        sliding_window_size=None,
        model_config=SimpleNamespace(
            is_encoder_decoder=False,
            context_len=512,
            attention_arch=AttentionArch.MHA,
            is_local_attention_model=False,
            head_dim=64,
            hf_text_config=SimpleNamespace(num_attention_heads=4),
            get_num_kv_heads=lambda _: 2,
        ),
        device="cuda",
        req_to_token_pool=pool,
        token_to_kv_pool=kv_pool,
        kv_cache_dtype=torch.bfloat16,
        kv_cache_dtype_str="bfloat16",
        page_size=1,
        is_draft_worker=False,
        runner_ids=RunnerIds(
            req_to_token=pool.req_to_token,
            token_to_kv_pool_allocator=SimpleNamespace(hands_out_virtual_ids=False),
            token_to_kv_pool=kv_pool,
            page_size=1,
            device="cuda",
        ),
    )
    with (
        get_context().override_server_args(
            speculative_algorithm=algorithm,
            speculative_num_draft_tokens=width,
            speculative_eagle_topk=2,
        ),
        get_parallel().override(attn_tp_size=1),
    ):
        backend = FlashAttentionBackend(runner)
        backend.init_cuda_graph_state(max_bs, max_bs * width)
    return backend


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA3 requires CUDA")
@pytest.mark.parametrize("width", [17])
@pytest.mark.parametrize(
    "mode,batch_size,live_bs",
    [
        ("eager", 1, 1),
        ("eager", 2, 2),
        ("replay", 1, 1),
        ("replay", 2, 2),
        ("replay", 2, 1),
    ],
)
def test_eagle_full_mask_metadata_reuses_tree_columns(width, mode, batch_size, live_bs):
    from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
    from sglang.srt.model_executor.forward_mode import ForwardMode

    backend = _make_fa3_verify_backend(width, "EAGLE", max_bs=batch_size)
    lengths = [4, 7][:live_bs] + [0] * (batch_size - live_bs)
    visible = torch.ones(width, width, dtype=torch.bool, device="cuda").tril()
    masks = [
        torch.cat(
            (torch.ones(width, length, dtype=torch.bool, device="cuda"), visible), dim=1
        )
        for length in lengths[:live_bs]
    ]
    spec = SimpleNamespace(
        tree_mask_mode=TreeMaskMode.FULL_MASK,
        custom_mask=torch.cat([mask.flatten() for mask in masks]),
        positions=torch.arange(live_bs * width, device="cuda"),
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=batch_size,
        req_pool_indices=torch.arange(batch_size, device="cuda"),
        seq_lens=torch.tensor(lengths, device="cuda"),
        seq_lens_cpu=torch.tensor(lengths),
        encoder_lens=None,
        spec_info=spec,
        positions=spec.positions,
        out_cache_loc=None,
        iteration_ids=None,
        ragged_verify_layout=None,
    )
    if mode == "replay":
        backend.init_forward_metadata_out_graph(batch, in_capture=True)

    if mode == "eager":
        backend.init_forward_metadata(batch)
    else:
        backend.init_forward_metadata_out_graph(batch)
    metadata = backend.forward_metadata_spec_decode_expand
    torch.testing.assert_close(
        metadata.cache_seqlens_int32[: live_bs * width],
        visible.sum(1).int().repeat(live_bs),
    )
    columns = torch.arange(width, device="cuda").expand(width, -1)
    order = torch.where(visible, columns, columns + width).argsort(dim=1)
    expected = torch.cat(
        [
            backend.req_to_token[row, length : length + width]
            .expand(width, -1)
            .gather(1, order)
            for row, length in enumerate(lengths[:live_bs])
        ]
    )
    torch.testing.assert_close(
        metadata.page_table[: live_bs * width, :width].long(), expected.long()
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="FA3 requires CUDA")
@pytest.mark.parametrize(
    "algorithm,width", [("UBTREE", 32), ("UBTREE", 49), ("EAGLE", 17)]
)
def test_fa3_verify_metadata_graph_isolated_and_refreshes_live_inputs(algorithm, width):
    from sglang.kernels.ops.speculative.spec_tree import TreeMaskMode
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative.eagle_info import EagleVerifyInput

    backend = _make_fa3_verify_backend(width, algorithm)
    q = torch.randn(width, 4, 64, dtype=torch.bfloat16, device="cuda")
    k = torch.randn(3 * 512, 1, 2, 64, dtype=torch.bfloat16, device="cuda")
    v = torch.randn_like(k)
    mode = TreeMaskMode.QLEN_ONLY if algorithm == "UBTREE" else TreeMaskMode.FULL_MASK
    extra = {"tree_mask_mode": mode} if algorithm == "UBTREE" else {}
    spec_cls = UBTreeVerifyInput if algorithm == "UBTREE" else EagleVerifyInput
    spec = spec_cls(
        draft_token=None,
        custom_mask=None,
        positions=torch.arange(width, device="cuda"),
        retrieve_index=None,
        retrieve_next_token=None,
        retrieve_next_sibling=None,
        retrieve_cum_len=None,
        spec_steps=1,
        topk=2,
        draft_token_num=width,
        capture_hidden_mode=None,
        seq_lens_sum=None,
        seq_lens_cpu=None,
        **extra,
    )
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        batch_size=1,
        req_pool_indices=torch.tensor([1], device="cuda"),
        seq_lens=torch.tensor([4], device="cuda"),
        seq_lens_cpu=None,
        encoder_lens=None,
        spec_info=spec,
        positions=spec.positions,
        out_cache_loc=None,
        iteration_ids=None,
        ragged_verify_layout=None,
    )

    def stage_mask(visible, length):
        if mode == TreeMaskMode.FULL_MASK:
            visible = torch.cat(
                (torch.ones(width, length, dtype=torch.bool, device="cuda"), visible),
                dim=1,
            )
        spec.custom_mask = visible.flatten().clone()

    visible = torch.ones(width, width, dtype=torch.bool, device="cuda").tril()
    stage_mask(visible, 4)
    backend.init_forward_metadata_out_graph(batch, in_capture=True)
    backend.init_forward_metadata_out_graph(batch)

    def attend():
        results = []
        for metadata in (
            backend.forward_metadata,
            backend.forward_metadata_spec_decode_expand,
        ):
            result = backend.flash_attn_with_kvcache(
                q=q,
                k_cache=k,
                v_cache=v,
                page_table=metadata.page_table,
                cache_seqlens=metadata.cache_seqlens_int32,
                cu_seqlens_q=metadata.cu_seqlens_q,
                cu_seqlens_k_new=metadata.cu_seqlens_k,
                max_seqlen_q=metadata.max_seq_len_q,
                softmax_scale=64**-0.5,
                causal=False,
                return_softmax_lse=True,
                num_splits=backend.num_splits,
                ver=backend.fa_impl_ver,
            )
            results.extend(result[:2])
        return results

    def run():
        backend.init_forward_metadata_in_graph(batch)
        return attend()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        run()
    torch.cuda.current_stream().wait_stream(stream)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        captured = run()
    prefix = backend.forward_metadata
    suffix = backend.forward_metadata_spec_decode_expand
    metadata_pointers = (prefix.page_table.data_ptr(), suffix.page_table.data_ptr())
    for iteration, (row, length) in enumerate(((2, 13), (1, 2), (2, 193))):
        batch.req_pool_indices.fill_(row)
        batch.seq_lens.fill_(length)
        q.copy_(torch.randn_like(q))
        if iteration == 1:
            backend.req_to_token[1].copy_(backend.req_to_token[1].flip(0))
        visible = torch.eye(width, dtype=torch.bool, device="cuda")
        visible[:, 0] = True
        if iteration == 2:
            visible = torch.ones_like(visible).tril()
        stage_mask(visible, length)
        backend.init_forward_metadata_out_graph(batch)
        graph.replay()
        torch.cuda.synchronize()
        assert metadata_pointers == (
            prefix.page_table.data_ptr(),
            suffix.page_table.data_ptr(),
        )
        assert prefix.cache_seqlens_int32.item() == length
        torch.testing.assert_close(
            prefix.page_table[0, :length].long(), backend.req_to_token[row, :length]
        )
        torch.testing.assert_close(suffix.cache_seqlens_int32, visible.sum(1).int())
        columns = torch.arange(width, device="cuda").expand(width, -1)
        order = torch.where(visible, columns, columns + width).argsort(dim=1)
        slots = backend.req_to_token[row, length : length + width].expand(width, -1)
        torch.testing.assert_close(suffix.page_table.long(), slots.gather(1, order))
        expected = attend()
        for actual, reference in zip(captured, expected):
            torch.testing.assert_close(actual, reference, rtol=2e-2, atol=2e-2)


def _make_selector_graph_components(device):
    config = _config()
    selector = UBTreeSelector(config).to(device=device, dtype=torch.float32)
    embedding = torch.randn(config.vocab_size, config.hidden_size, device=device)
    selector.materialize_cache(embedding)
    lm_head = torch.nn.Linear(
        config.hidden_size, config.vocab_size, bias=False, device=device
    )
    lm_head.shard_indices = SimpleNamespace(
        num_org_elements=config.vocab_size, org_vocab_start_index=0
    )
    return config, selector, lm_head


def _assert_tree_batches_equal(actual, expected):
    assert actual.__struct_fields__ == expected.__struct_fields__
    for name, actual_value, expected_value in zip(
        actual.__struct_fields__,
        msgspec.structs.astuple(actual),
        msgspec.structs.astuple(expected),
    ):
        if expected_value is None or actual_value is None:
            assert actual_value is expected_value, name
        elif isinstance(expected_value, torch.Tensor):
            if expected_value.dtype.is_floating_point:
                torch.testing.assert_close(actual_value, expected_value, rtol=0, atol=0)
            else:
                assert torch.equal(actual_value, expected_value), name
        else:
            assert actual_value == expected_value, name


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
def test_proposal_tail_replays_changing_inputs_exactly():
    config, selector, lm_head = _make_selector_graph_components("cuda")
    hidden = torch.zeros(2, 4, 8, device="cuda")
    bonus_tokens = torch.zeros(2, dtype=torch.int64, device="cuda")

    def build():
        return build_ubtree_proposal(
            hidden=hidden,
            bonus_tokens=bonus_tokens,
            config=parse_ubtree_config(config),
            num_nodes=6,
            lm_head=lm_head,
            selector=selector,
            tp_group=SimpleNamespace(world_size=1),
        )

    for _ in range(2):
        build()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = build()
    for seed in (61, 62):
        generator = torch.Generator(device="cuda").manual_seed(seed)
        hidden.copy_(torch.randn(2, 4, 8, device="cuda", generator=generator))
        bonus_tokens.copy_(
            torch.randint(0, 17, (2,), device="cuda", generator=generator)
        )
        expected = build()
        graph.replay()
        torch.cuda.synchronize()
        _assert_tree_batches_equal(actual, expected)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
def test_full_draft_graph_refreshes_replaced_request_tensors(monkeypatch):
    from sglang.srt.speculative.ubtree_components import draft_graph

    # No collectives in this small backbone. Keep the real CUDA capture/replay
    # and production runner, replacing only the distributed stream context.
    @contextmanager
    def capture_context(stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            yield SimpleNamespace(stream=stream)

    monkeypatch.setattr(draft_graph, "graph_capture", capture_context)

    class Layer(torch.nn.Module):
        def forward(self, positions, hidden, batch, residual, output_conv):
            values = positions + batch.seq_lens[0] + batch.req_pool_indices[0]
            return hidden + values[:, None], None, None

    embedding = torch.nn.Embedding(17, 8, device="cuda")
    model = SimpleNamespace(
        layers=[Layer()],
        norm=torch.nn.Identity(),
        draft_config=SimpleNamespace(is_mla=False),
    )
    backend = SimpleNamespace(
        init_forward_metadata_in_graph=lambda *args: None,
        init_forward_metadata_out_graph=lambda *args, **kwargs: None,
    )
    runner = draft_graph.UBTreeDraftSegmentGraphRunner(
        model=model,
        input_embedding=embedding,
        attn_backend=backend,
        batch_sizes=[1],
        block_size=4,
        hidden_size=8,
        device="cuda",
    )
    req_to_token = torch.arange(4 * 64, device="cuda").view(4, 64)
    tail_positions = torch.empty((1, 4), dtype=torch.int64, device="cuda")
    tail_cache_locs = torch.empty_like(tail_positions)

    def tail(output, input_ids, batch):
        torch.add(
            batch.seq_lens[:, None], torch.arange(4, device="cuda"), out=tail_positions
        )
        rows = batch.req_pool_indices[:, None].long()
        tail_cache_locs.copy_(req_to_token[rows, tail_positions])
        return tail_positions, tail_cache_locs

    runner.attach_capture_tail(tail)
    batches = []
    for seq_len, req_index in ((5, 1), (11, 2), (3, 1)):
        # Retain the previous tensors so new inputs cannot reuse their addresses.
        batch = SimpleNamespace(
            batch_size=1,
            seq_lens=torch.tensor([seq_len], dtype=torch.int32, device="cuda"),
            req_pool_indices=torch.tensor(
                [req_index], dtype=torch.int32, device="cuda"
            ),
            out_cache_loc=torch.arange(4, device="cuda") + seq_len,
            mark_forward_metadata_ready=lambda: None,
        )
        batches.append(batch)
        tokens = torch.arange(4, device="cuda")
        positions = torch.arange(4, device="cuda") + seq_len
        actual = runner(input_ids=tokens, positions=positions, forward_batch=batch)
        torch.cuda.synchronize()
        expected = embedding(tokens) + (positions + seq_len + req_index)[:, None]
        torch.testing.assert_close(actual.hidden_states, expected, rtol=0, atol=0)
        torch.testing.assert_close(tail_positions, positions[None, :])
        torch.testing.assert_close(
            tail_cache_locs, req_to_token[req_index, positions][None, :]
        )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
def test_prepare_unified_commit_metadata_is_cuda_graph_replay_safe():
    from sglang.kernels.ops.speculative.ubtree import prepare_unified_commit_metadata

    device = torch.device("cuda")
    target_req_to_token = torch.arange(4 * 64, dtype=torch.int64, device=device).view(
        4, 64
    )
    draft_req_to_token = target_req_to_token + 1000
    req_pool_indices = torch.tensor([2, 0], dtype=torch.int32, device=device)
    seq_lens = torch.tensor([3, 11], dtype=torch.int32, device=device)
    accept_index = torch.tensor(
        [[0, 2, 4, -1], [5, 6, -1, -1]], dtype=torch.int32, device=device
    )
    accept_lens = torch.tensor([3, 2], dtype=torch.int32, device=device)
    out_cache_loc = torch.arange(10, dtype=torch.int64, device=device) + 2000
    target = torch.empty((2, 4), dtype=torch.int64, device=device)
    source = torch.empty_like(target)
    positions = torch.empty_like(target)
    draft = torch.empty_like(target)
    kwargs = dict(
        req_pool_indices=req_pool_indices,
        target_req_to_token=target_req_to_token,
        draft_req_to_token=draft_req_to_token,
        seq_lens=seq_lens,
        accept_index=accept_index,
        accept_lens=accept_lens,
        out_cache_loc=out_cache_loc,
        target_cache_loc_out=target,
        source_cache_loc_out=source,
        draft_positions_out=positions,
        draft_cache_loc_out=draft,
    )

    prepare_unified_commit_metadata(**kwargs)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        prepare_unified_commit_metadata(**kwargs)

    seq_lens.copy_(torch.tensor([7, 13], dtype=torch.int32, device=device))
    req_pool_indices.copy_(torch.tensor([1, 3], dtype=torch.int32, device=device))
    accept_index.copy_(
        torch.tensor([[1, -1, -1, -1], [3, 7, 8, -1]], dtype=torch.int32, device=device)
    )
    accept_lens.copy_(torch.tensor([1, 3], dtype=torch.int32, device=device))
    graph.replay()
    torch.cuda.synchronize()

    assert torch.equal(positions.cpu(), torch.tensor([[7, 8, 9, 10], [13, 14, 15, 16]]))
    assert torch.equal(target.cpu(), torch.tensor([[71, 0, 0, 0], [205, 206, 207, 0]]))
    assert torch.equal(
        source.cpu(), torch.tensor([[2001, 0, 0, 0], [2003, 2007, 2008, 0]])
    )
    assert torch.equal(
        draft.cpu(), torch.tensor([[1071, 1072, 1073, 1074], [1205, 1206, 1207, 1208]])
    )


@pytest.mark.parametrize("track", [False, True])
def test_verify_epilogue_folds_factorized_kda_commit(monkeypatch, track):
    epilogue = UBTreeVerifyEpilogue(
        max_bs=2,
        node_count=5,
        max_depth=3,
        device="cpu",
    )
    spec_state = SimpleNamespace(tree_rawv=torch.empty((1, 2, 1, 5, 2)))
    mapping = torch.tensor([7, 11, 13, 17], dtype=torch.int32)
    epilogue.attach_kda_tree_commit(
        spec_state=spec_state,
        mamba_index_mapping=mapping,
        mamba_track_interval=64,
    )
    tree = SimpleNamespace(
        tokens=torch.arange(10, dtype=torch.int64).view(2, 5),
        retrieve_index=torch.arange(10, dtype=torch.int64).view(2, 5),
        retrieve_next_token=torch.full((2, 5), -1, dtype=torch.int64),
        retrieve_next_sibling=torch.full((2, 5), -1, dtype=torch.int64),
        batch_size=2,
    )
    seq_lens = torch.tensor([60, 20], dtype=torch.int64)
    req_pool_indices = torch.tensor([2, 0], dtype=torch.int64)
    epilogue.begin_tree_step(tree, seq_lens)

    def fake_verify(**kwargs):
        kwargs["predicts"].copy_(kwargs["target_predict"].reshape(-1))
        kwargs["accept_index"].copy_(
            torch.tensor([[0, 2, -1], [5, 7, 8]], dtype=torch.int32)
        )
        kwargs["accept_token_num"].copy_(torch.tensor([1, 2], dtype=torch.int32))

    def fake_track(
        accept_index,
        accept_lens,
        seq_lens,
        draft_token_num,
        mamba_track_interval,
        *,
        last_correct_out,
        track_steps_out,
    ):
        assert track, "tracking indices must not be computed without tracking"
        last_correct_out[:2].copy_(torch.tensor([2, 3], dtype=torch.int64))
        track_steps_out[:2].copy_(torch.tensor([0, -1], dtype=torch.int64))
        return last_correct_out[:2], track_steps_out[:2]

    committed = {}

    def fake_commit(**kwargs):
        committed.update(
            {
                name: value.clone() if isinstance(value, torch.Tensor) else value
                for name, value in kwargs.items()
            }
        )

    monkeypatch.setattr(
        "sglang.srt.speculative.ubtree_components.epilogue.verify_tree_greedy_func",
        fake_verify,
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.ubtree_components.epilogue.fused_commit_track_indices",
        fake_track,
    )
    monkeypatch.setattr(
        "sglang.srt.speculative.ubtree_components.epilogue.commit_kda_tree_after_verify",
        fake_commit,
    )

    logits = torch.full((10, 16), -10.0)
    logits[torch.arange(10), torch.arange(10)] = 10.0
    hidden = torch.arange(20, dtype=torch.float32).view(10, 2)
    track_indices = torch.tensor([21, 22], dtype=torch.int64) if track else None
    epilogue(
        logits=logits,
        hidden=hidden,
        bs=2,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        mamba_track_indices=track_indices,
    )

    assert epilogue.folds_kda_commit
    assert epilogue.read_result(2).bonus_tokens.tolist() == [2, 8]
    assert torch.equal(
        committed["state_batch_indices"], torch.tensor([13, 7], dtype=torch.int32)
    )
    assert torch.equal(
        committed["factor_cache_indices"], torch.tensor([0, 1], dtype=torch.int32)
    )
    assert torch.equal(
        committed["accept_lens"], torch.tensor([2, 3], dtype=torch.int32)
    )
    if track:
        assert torch.equal(committed["mamba_track_indices"], track_indices)
        assert torch.equal(committed["mamba_steps_to_track"], torch.tensor([0, -1]))
    else:
        assert committed["mamba_track_indices"] is None
        assert committed["mamba_steps_to_track"] is None

    monkeypatch.setenv("SGLANG_ENABLE_PP_SPEC", "1")
    epilogue(
        logits=logits,
        hidden=hidden,
        bs=2,
        req_pool_indices=req_pool_indices,
        seq_lens=seq_lens,
        mamba_track_indices=track_indices,
    )
    assert torch.equal(committed["factor_cache_indices"], req_pool_indices)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required")
@pytest.mark.parametrize("graph_replay", [False, True])
def test_worker_commits_once_and_keeps_scheduler_outputs_alive(
    monkeypatch, graph_replay
):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.speculative import ubtree_worker_v2 as worker_module
    from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
    from sglang.srt.speculative.ubtree_components.tree import build_ubtree_batch

    class CountingEpilogue(UBTreeVerifyEpilogue):
        calls = 0

        def __call__(self, **kwargs):
            self.calls += 1
            return super().__call__(**kwargs)

    worker = worker_module.UBTreeWorkerV2.__new__(worker_module.UBTreeWorkerV2)
    worker.device = "cuda"
    worker.ubtree_config = SimpleNamespace(block_size=3, depth_count=2)
    worker._verify_positions_buf = torch.empty((1, 5), dtype=torch.int64, device="cuda")
    epilogue = worker._verify_epilogue = CountingEpilogue(
        max_bs=1, node_count=5, max_depth=3, device="cuda"
    )
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    batch = SimpleNamespace(
        forward_mode=ForwardMode.DECODE,
        is_extend_in_batch=False,
        return_logprob=False,
        has_grammar=False,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(all_greedy=True),
            sampling_seed=None,
        ),
        spec_info=DFlashDraftInputV2.create_idle_input(device="cuda"),
        seq_lens=torch.tensor([3], dtype=torch.int32, device="cuda"),
    )
    tree = build_ubtree_batch(
        anchor_tokens=torch.tensor([0], device="cuda"),
        candidate_ids=torch.tensor([[[1, 2], [3, 4]]], device="cuda"),
        edge_log_probs=torch.log_softmax(torch.zeros((1, 2, 2, 2), device="cuda"), -1),
        budget=4,
        supertree_width=2,
    )
    worker._draft_tree = lambda *args: (tree, batch.seq_lens, None)
    worker.req_to_token_pool = None
    forward = SimpleNamespace(
        req_pool_indices=torch.tensor([1], dtype=torch.int32, device="cuda"),
        seq_lens=batch.seq_lens,
        out_cache_loc=torch.arange(5, device="cuda"),
        mamba_track_indices=None,
    )
    logits = torch.zeros((5, 17), device="cuda")
    logits[:, 11] = 10
    output = LogitsProcessorOutput(
        next_token_logits=logits, hidden_states=torch.randn((5, 8), device="cuda")
    )

    def target_forward(**kwargs):
        if graph_replay:
            epilogue(
                logits=logits,
                hidden=output.hidden_states,
                bs=1,
                req_pool_indices=forward.req_pool_indices,
                seq_lens=forward.seq_lens,
                out_cache_loc=forward.out_cache_loc,
            )
        return SimpleNamespace(
            logits_output=output,
            can_run_cuda_graph=graph_replay,
            routed_experts_output=None,
            indexer_topk_output=None,
        )

    worker._target_worker = SimpleNamespace(
        forward_batch_generation=target_forward,
        model_runner=SimpleNamespace(shared_read_done_event=object()),
    )
    worker._make_next_draft_input_decode = lambda **kwargs: SimpleNamespace(**kwargs)
    monkeypatch.setattr(
        worker_module,
        "eagle_prepare_for_verify",
        lambda verify_input, pool, batch, target_worker: (
            forward,
            graph_replay,
        ),
    )
    published = []
    result = worker.forward_batch_generation(
        batch, on_publish=lambda lens: published.append(lens.clone())
    )
    assert worker._target_worker.model_runner.shared_read_done_event is None
    assert epilogue.calls == 1
    assert result.accept_lens.tolist() == [1]
    assert result.next_token_ids[0].item() == 11
    assert published[0].tolist() == [4]
    assert result.extra_keep_alive_refs == [forward]
    epilogue.predict_buf.zero_()
    epilogue.compact_predict_buf.zero_()
    epilogue.accept_lens_buf.zero_()
    assert result.accept_lens.tolist() == [1]
    assert result.next_token_ids[0].item() == 11


def test_worker_rejects_penalties_before_prefill():
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts
    from sglang.srt.speculative.ubtree_worker_v2 import UBTreeWorkerV2

    worker = UBTreeWorkerV2.__new__(UBTreeWorkerV2)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        is_extend_in_batch=False,
        return_logprob=False,
        has_grammar=False,
        sampling_info=SimpleNamespace(
            facts=SamplingFacts(all_greedy=True, logit_bias=True),
            sampling_seed=None,
        ),
    )
    with pytest.raises(ValueError, match="without penalties"):
        worker.forward_batch_generation(batch)


def test_epilogue_capture_binds_verify_checkpoint_ids_and_sanitizes_nan(monkeypatch):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput

    epilogue = UBTreeVerifyEpilogue(max_bs=1, node_count=4, max_depth=3, device="cpu")
    recorded = {}

    def fake_verify(**kwargs):
        recorded["target_predict"] = kwargs["target_predict"].clone()
        kwargs["predicts"].copy_(kwargs["target_predict"].reshape(-1))
        kwargs["accept_index"].copy_(torch.tensor([[0, -1, -1]], dtype=torch.int32))
        kwargs["accept_token_num"].copy_(torch.tensor([0], dtype=torch.int32))

    monkeypatch.setattr(
        "sglang.srt.speculative.ubtree_components.epilogue.verify_tree_greedy_func",
        fake_verify,
    )
    monkeypatch.setenv("SGLANG_SANITIZE_NAN_LOGITS", "1")
    checkpoint_ids = torch.tensor([37], dtype=torch.int64)
    runner = SimpleNamespace(
        model_runner=SimpleNamespace(is_draft_worker=False),
        _verify_checkpoint_ids=checkpoint_ids,
    )
    logits = torch.tensor(
        [
            [float("nan"), 1.0, 0.5, 0.0],
            [0.0, float("nan"), 2.0, 0.0],
            [0.0, 0.0, 0.0, 3.0],
            [4.0, 0.0, 0.0, 0.0],
        ]
    )
    out = LogitsProcessorOutput(
        next_token_logits=logits, hidden_states=torch.zeros((4, 2))
    )
    fb = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([1], dtype=torch.int64),
        seq_lens=torch.tensor([10], dtype=torch.int64),
        out_cache_loc=torch.arange(4, dtype=torch.int64),
        mamba_track_indices=None,
    )
    epilogue.capture_hook(runner, out, fb, num_tokens=4)
    assert epilogue.graph_metadata(1)[3] is not None
    assert epilogue.graph_metadata(1)[3].data_ptr() == checkpoint_ids.data_ptr()
    assert runner._reset_verify_checkpoint_ids_on_absent is True
    assert checkpoint_ids.tolist() == [-1]
    assert recorded["target_predict"].reshape(-1).tolist() == [1, 2, 3, 0]

    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )

    stage_buf = torch.full((4,), -1, dtype=torch.int64)
    dflash_runner = SimpleNamespace(
        _verify_checkpoint_ids=stage_buf,
        _verify_checkpoint_ids_dirty=False,
        _reset_verify_checkpoint_ids_on_absent=False,
    )
    DecodeCudaGraphRunner._stage_verify_checkpoint_ids(
        dflash_runner,
        SimpleNamespace(mamba_track_indices=torch.tensor([7, 9], dtype=torch.int64)),
        4,
    )
    assert stage_buf.tolist() == [7, 9, 0, 0]
    DecodeCudaGraphRunner._stage_verify_checkpoint_ids(
        dflash_runner, SimpleNamespace(mamba_track_indices=None), 2
    )
    assert stage_buf.tolist() == [7, 9, 0, 0]

    stage_buf.fill_(-1)
    stage_runner = SimpleNamespace(
        _verify_checkpoint_ids=stage_buf,
        _verify_checkpoint_ids_dirty=False,
        _reset_verify_checkpoint_ids_on_absent=True,
    )
    DecodeCudaGraphRunner._stage_verify_checkpoint_ids(
        stage_runner, SimpleNamespace(mamba_track_indices=None), 4
    )
    assert stage_buf.tolist() == [-1, -1, -1, -1]
    assert stage_runner._verify_checkpoint_ids_dirty is False
    DecodeCudaGraphRunner._stage_verify_checkpoint_ids(
        stage_runner,
        SimpleNamespace(mamba_track_indices=torch.tensor([7, 9], dtype=torch.int64)),
        4,
    )
    assert stage_buf.tolist() == [7, 9, 0, 0]
    assert stage_runner._verify_checkpoint_ids_dirty is True
    DecodeCudaGraphRunner._stage_verify_checkpoint_ids(
        stage_runner, SimpleNamespace(mamba_track_indices=None), 2
    )
    assert stage_buf.tolist() == [-1, -1, -1, -1]
    assert stage_runner._verify_checkpoint_ids_dirty is False


@pytest.mark.parametrize("overlap", [False, True])
def test_compact_topk_capture_follows_accepted_branch(overlap):
    from sglang.srt.speculative.ubtree_worker_v2 import UBTreeWorkerV2
    from sglang.srt.state_capturer.base import BaseTopkCapturer, TopkCaptureOutput

    epilogue = UBTreeVerifyEpilogue(max_bs=1, node_count=3, max_depth=2, device="cpu")
    epilogue.target_kvcache = object()
    epilogue.safe_accept_index_buf[0].copy_(torch.tensor([0, 2], dtype=torch.int64))
    epilogue.source_cache_loc_buf[0].copy_(torch.tensor([10, 14], dtype=torch.int64))
    epilogue.target_cache_loc_buf[0].copy_(torch.tensor([10, 17], dtype=torch.int64))
    accept_lens = torch.tensor([2], dtype=torch.int32)

    cap = BaseTopkCapturer.__new__(BaseTopkCapturer)
    cap.topk_size = 1
    cap.host_cache = SimpleNamespace(buffer=torch.zeros((20, 1, 1), dtype=torch.int32))
    locs = torch.tensor([10, 17, 14], dtype=torch.int64)
    rows = torch.tensor([101, 202, 303], dtype=torch.int32).view(3, 1, 1)
    if overlap:
        out = TopkCaptureOutput(
            out_cache_loc=locs.clone(), topk=rows.clone(), host_cache=cap.host_cache
        )
        compacted = UBTreeWorkerV2._compact_topk_capture(
            out, cap, epilogue, 1, accept_lens
        )
        assert compacted is not None
        compacted.map_device_tensors(lambda t: t.clone())
        compacted.finalize()
    else:
        cap.host_cache.buffer[locs] = rows
        compacted = UBTreeWorkerV2._compact_topk_capture(
            None, cap, epilogue, 1, accept_lens
        )
        assert compacted is None
    req_pool = SimpleNamespace(req_to_token=locs[None, :])
    assert cap.get_topk(0, 3, req_pool).flatten().tolist() == [101, 303]


def _reference_tree_metadata(parent_ids):
    batch, nodes = parent_ids.shape
    parents = parent_ids.tolist()
    visibility = [[[False] * nodes for _ in range(nodes)] for _ in range(batch)]
    next_token = [[-1] * nodes for _ in range(batch)]
    next_sibling = [[-1] * nodes for _ in range(batch)]
    for row in range(batch):
        for node in range(nodes):
            ancestor = node
            while ancestor > 0:
                visibility[row][node][ancestor] = True
                ancestor = parents[row][ancestor]
            visibility[row][node][0] = True
        for node in range(nodes - 1, 0, -1):
            parent = parents[row][node]
            next_sibling[row][node] = next_token[row][parent]
            next_token[row][parent] = node
    retrieve_index = torch.arange(batch * nodes).view(batch, nodes)
    return (
        torch.tensor(visibility),
        retrieve_index,
        torch.tensor(next_token),
        torch.tensor(next_sibling),
    )


def _reference_ubtree_batch(
    *, anchor_tokens, candidate_ids, edge_log_probs, budget, supertree_width
):
    from sglang.srt.speculative.ubtree_components.tree import UBTreeBatch

    batch, depth_count, candidate_k = candidate_ids.shape
    width, device = supertree_width, candidate_ids.device
    neg_inf = torch.finfo(torch.float32).min
    tokens = torch.zeros((batch, 1 + depth_count * width), dtype=torch.long)
    tokens = tokens.to(device)
    parents = torch.full_like(tokens, -1)
    depths = torch.zeros_like(tokens)
    scores = torch.full(tokens.shape, neg_inf, device=device)
    tokens[:, 0], scores[:, 0] = anchor_tokens, 0
    frontier_nodes = torch.zeros((batch, width), dtype=torch.long, device=device)
    frontier_candidates = torch.zeros_like(frontier_nodes)
    frontier_scores = torch.full((batch, width), neg_inf, device=device)
    frontier_scores[:, 0] = 0
    for depth in range(depth_count):
        edges = edge_log_probs[:, depth].gather(
            1, frontier_candidates[:, :, None].expand(-1, -1, candidate_k)
        )
        expanded = (frontier_scores[:, :, None] + edges).reshape(batch, -1)
        chosen_scores, chosen = expanded.topk(width, dim=-1)
        slots, successors = chosen // candidate_k, chosen % candidate_k
        rows = slice(1 + depth * width, 1 + (depth + 1) * width)
        parents[:, rows] = frontier_nodes.gather(1, slots)
        tokens[:, rows] = candidate_ids[:, depth].gather(1, successors)
        depths[:, rows], scores[:, rows] = depth + 1, chosen_scores
        frontier_nodes = torch.arange(rows.start, rows.stop, device=device)
        frontier_nodes = frontier_nodes.expand(batch, -1)
        frontier_candidates, frontier_scores = successors, chosen_scores
    chosen = scores[:, 1:].argsort(dim=-1, descending=True, stable=True)[:, :budget]
    old_nodes = torch.cat(
        (torch.zeros_like(chosen[:, :1]), (chosen + 1).sort(dim=-1).values), dim=1
    )
    old_to_new = torch.full_like(tokens, -1)
    new_ids = torch.arange(budget + 1, device=device).expand(batch, -1)
    old_to_new.scatter_(1, old_nodes, new_ids)
    parent_ids = old_to_new.gather(1, parents.gather(1, old_nodes).clamp_min(0))
    parent_ids[:, 0] = -1
    visibility, retrieve_index, next_token, next_sibling = (
        value.to(device) for value in _reference_tree_metadata(parent_ids.cpu())
    )
    return UBTreeBatch(
        tokens=tokens.gather(1, old_nodes),
        parent_ids=parent_ids,
        depths=depths.gather(1, old_nodes),
        visibility=visibility,
        retrieve_index=retrieve_index,
        retrieve_next_token=next_token,
        retrieve_next_sibling=next_sibling,
    )


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("width", [2, 16, 17, 32, 33, 49])
def test_tree_metadata_all_widths_matches_cpu_after_replay(width):
    from sglang.srt.speculative.ubtree_components.tree import (
        _tree_metadata,
        build_ubtree_batch,
    )

    generator = torch.Generator(device="cuda").manual_seed(317)
    proposal_args = dict(
        anchor_tokens=torch.tensor([63], device="cuda"),
        candidate_ids=torch.arange(60, device="cuda").view(1, 15, 4),
        edge_log_probs=torch.log_softmax(
            torch.randn(1, 15, 4, 4, device="cuda", generator=generator), dim=-1
        ),
        budget=width - 1,
        supertree_width=4,
    )
    proposal = build_ubtree_batch(**proposal_args)
    _assert_tree_batches_equal(proposal, _reference_ubtree_batch(**proposal_args))
    assert torch.all(proposal.parent_ids[:, 1:] >= 0)
    assert torch.all(proposal.parent_ids[:, 1:] < torch.arange(1, width, device="cuda"))
    if width == 2:
        for bad_bonus in (float("-inf"), float("nan")):
            with pytest.raises(ValueError, match="depth_bonus"):
                build_ubtree_batch(**proposal_args, depth_bonus=bad_bonus)
        tiled_edge = torch.full(
            (2, 2, 1025, 1025), -10.0, dtype=torch.float32, device="cuda"
        )
        tiled_edge[0, :, :, 0] = -0.1
        tiled_edge[0, :, :, 1] = -0.2
        tiled_edge[1, :, :, 2] = -0.1
        tiled_edge[1, :, :, 3] = -0.2
        tiled = build_ubtree_batch(
            anchor_tokens=torch.tensor([0, 7], device="cuda"),
            candidate_ids=torch.arange(2 * 1025, device="cuda")
            .view(1, 2, 1025)
            .expand(2, 2, 1025)
            .contiguous(),
            edge_log_probs=tiled_edge,
            budget=2,
            supertree_width=1024,
        )
        assert tiled.tokens[0].tolist() == [0, 0, 1]
        assert tiled.tokens[1].tolist() == [7, 2, 3]
        assert tiled.parent_ids[0].tolist() == [-1, 0, 0]
        assert tiled.parent_ids[1].tolist() == [-1, 0, 0]
        neg_inf_logits = torch.tensor(
            [[[[60000.0, -60000.0, -60000.0, -60000.0]] * 4]],
            dtype=torch.float16,
            device="cuda",
        )
        root_out = build_ubtree_batch(
            anchor_tokens=torch.tensor([99], device="cuda"),
            candidate_ids=torch.tensor([[[10, 11, 12, 13]]], device="cuda"),
            edge_log_probs=torch.log_softmax(neg_inf_logits, dim=-1).float(),
            budget=4,
            supertree_width=4,
        )
        assert sorted(root_out.tokens[0, 1:].tolist()) == [10, 11, 12, 13]
        assert root_out.parent_ids[0, 1:].tolist() == [0, 0, 0, 0]
    if width == 49:
        extreme = build_ubtree_batch(**proposal_args, depth_bonus=-1e38)
        assert torch.all(extreme.parent_ids[:, 1:] >= 0)
        assert torch.all(
            extreme.parent_ids[:, 1:] < torch.arange(1, width, device="cuda")
        )
        edges = list(
            zip(
                extreme.parent_ids[0, 1:].tolist(),
                extreme.tokens[0, 1:].tolist(),
            )
        )
        assert len(set(edges)) == width - 1

    parent_values = [
        [-1] + [(node - 1) // 2 for node in range(1, width)],
        [-1] + [node - 1 if node < 16 else 0 for node in range(1, width)],
    ]
    parents = torch.tensor(parent_values, dtype=torch.long, device="cuda")

    def build():
        return _tree_metadata(parents, max_depth=16)

    expected = _reference_tree_metadata(parents.cpu())
    actual = build()
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        actual = build()
    # Change both ancestry and sibling links without changing storage.
    parents[:, 1:] = 0
    graph.replay()
    expected = _reference_tree_metadata(parents.cpu())
    for value, reference in zip(actual, expected):
        torch.testing.assert_close(value.cpu(), reference, rtol=0, atol=0)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("capture_sampling", [False, True])
@pytest.mark.parametrize("full_tree", [False, True])
@pytest.mark.parametrize(
    "temperature,top_k,top_p,min_p,uniform",
    [
        (1.0, 3, 1.0, 0.0, False),
        (0.7, 2, 0.85, 0.0, False),
        (1.0, 2, 0.65, 0.0, False),
        (1.0, 2, 0.65, 0.01, False),
        (1.3, 3, 0.9, 0.6, False),
        (1.0, 2, 1.0, 0.0, True),
    ],
)
def test_sampling_and_tree_walk_match_joint_ar_distribution(
    capture_sampling, full_tree, temperature, top_k, top_p, min_p, uniform
):
    from sglang.kernels.ops.speculative.spec_tree import verify_tree_greedy_func
    from sglang.srt.speculative.ubtree_components.sampling_graph import (
        _sample_target_tokens,
    )
    from sglang.srt.speculative.ubtree_components.tree import _tree_metadata

    # Tokens 0/1 continue, token 2 is EOS. The complete binary proposal returns
    # exactly the AR sequence up to EOS or three tokens. The sparse proposal
    # also exercises a non-EOS mismatch at the root and at an internal node.
    parents = [-1, 0, 0, 1, 1, 2, 2] if full_tree else [-1, 0, 1]
    tokens = [0, 0, 1, 0, 1, 0, 1] if full_tree else [0, 0, 1]
    prefixes = [()]
    for node in range(1, len(parents)):
        prefixes.append((*prefixes[parents[node]], tokens[node]))
    node_logits = torch.tensor(
        [
            [0.0] * 3
            if uniform
            else [
                -0.6 + 0.35 * sum(prefix),
                0.8 - 0.2 * len(prefix) - 0.4 * sum(prefix),
                -0.2 + 0.3 * len(prefix),
            ]
            for prefix in prefixes
        ],
        dtype=torch.float32,
    )

    def top_p_mask(probs):
        sorted_probs = probs.sort(descending=True).values
        cutoff = torch.searchsorted(sorted_probs.cumsum(0), top_p).clamp(max=2)
        return probs >= sorted_probs[cutoff]

    # Independent CPU-double oracle: enumerate conditional AR probabilities
    # under the same proposal-dependent stopping rule, with ties retained.
    probabilities = []
    for logits in node_logits:
        probs = torch.softmax(logits.double() / temperature, dim=0)
        probs *= (probs >= probs.topk(top_k).values[-1]) & top_p_mask(probs)
        probs *= probs >= probs.max() * min_p
        probabilities.append(probs / probs.sum())
    expected = {}

    def enumerate_paths(node, mass):
        for token, probability in enumerate(probabilities[node].tolist()):
            if probability == 0:
                continue
            child = next(
                (
                    i
                    for i in range(1, len(parents))
                    if parents[i] == node and tokens[i] == token
                ),
                None,
            )
            if child is None:
                expected[(*prefixes[node], token)] = mass * probability
            else:
                enumerate_paths(child, mass * probability)

    enumerate_paths(0, 1.0)
    assert sum(expected.values()) == pytest.approx(1.0)
    num_draws, width = 32768, len(parents)
    parent_tensor = torch.tensor([parents], device="cuda").repeat(num_draws, 1)
    _, retrieve_index, next_token, next_sibling = _tree_metadata(
        parent_tensor, max_depth=3
    )
    candidates = torch.tensor([tokens], device="cuda").repeat(num_draws, 1)
    logits = node_logits.cuda().repeat(num_draws, 1)
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    info = SimpleNamespace(
        temperatures=torch.tensor([[temperature]], device="cuda"),
        top_ks=torch.tensor([top_k], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([top_p], device="cuda"),
        min_ps=torch.tensor([min_p], device="cuda"),
        facts=SamplingFacts(need_min_p=min_p > 0),
    )
    generator = torch.Generator(device="cuda").manual_seed(7183)
    seed = torch.empty(1, dtype=torch.int64, device="cuda")
    offset = torch.zeros_like(seed)
    predict = torch.empty(num_draws * width, dtype=torch.int32, device="cuda")
    accept_index = torch.empty((num_draws, 3), dtype=torch.int32, device="cuda")
    num_correct_drafts = torch.empty(num_draws, dtype=torch.int32, device="cuda")

    def draw():
        seed.random_(generator=generator)
        target_predict = _sample_target_tokens(
            logits, info, num_draws * width, seed, offset
        ).view(num_draws, width)
        predict.zero_()
        accept_index.fill_(-1)
        verify_tree_greedy_func(
            predicts=predict,
            accept_index=accept_index,
            accept_token_num=num_correct_drafts,
            candidates=candidates,
            retrieve_index=retrieve_index,
            retrieve_next_token=next_token,
            retrieve_next_sibling=next_sibling,
            target_predict=target_predict,
        )

    draw()
    if capture_sampling:
        graph = torch.cuda.CUDAGraph()
        graph.register_generator_state(generator)
        with torch.cuda.graph(graph):
            draw()
        graph.replay()
    values = predict[accept_index.clamp_min(0)].cpu().tolist()
    lengths = (num_correct_drafts + 1).cpu().tolist()
    observed = Counter(tuple(row[:length]) for row, length in zip(values, lengths))
    assert observed.keys() <= expected.keys()
    for path, probability in expected.items():
        error = abs(observed[path] / num_draws - probability)
        bound = 8 * (probability * (1 - probability) / num_draws) ** 0.5
        assert error <= bound + 2 / num_draws, (path, error, probability)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
def test_sampling_graph_refreshes_coins_parameters_and_logits(monkeypatch):
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ubtree_components import sampling_graph
    from sglang.srt.speculative.ubtree_components.sampling_graph import (
        UBTreeSamplingGraphRunner,
    )

    @contextmanager
    def capture_context(stream):
        stream.wait_stream(torch.cuda.current_stream(stream.device))
        with torch.cuda.stream(stream):
            yield SimpleNamespace(stream=stream)

    # Keep real capture/replay; this one-device fixture has no TP process group.
    monkeypatch.setattr(sampling_graph, "graph_capture", capture_context)

    width, vocab_size = 33, 64
    epilogue = UBTreeVerifyEpilogue(
        max_bs=1, node_count=width, max_depth=2, device="cuda"
    )
    metadata = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([0], dtype=torch.int64, device="cuda"),
        seq_lens=torch.tensor([7], dtype=torch.int64, device="cuda"),
        out_cache_loc=torch.arange(width, device="cuda"),
        mamba_track_indices=None,
    )
    tree = SimpleNamespace(
        batch_size=1,
        tokens=torch.arange(width, device="cuda").view(1, -1),
        retrieve_index=torch.arange(width, device="cuda").view(1, -1),
        retrieve_next_token=torch.full((1, width), -1, device="cuda"),
        retrieve_next_sibling=torch.full((1, width), -1, device="cuda"),
    )
    tree.retrieve_next_token[0, 0] = 1
    tree.retrieve_next_sibling[0, 1:-1] = torch.arange(2, width, device="cuda")
    epilogue.begin_tree_step(tree, metadata.seq_lens)
    logits = torch.zeros((width, vocab_size), device="cuda")
    hidden = torch.randn((width, 8), device="cuda")
    epilogue.capture_hook(
        SimpleNamespace(
            model_runner=SimpleNamespace(is_draft_worker=False),
            _verify_checkpoint_ids=None,
        ),
        LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden),
        metadata,
        width,
    )
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    sampling_info = SimpleNamespace(
        temperatures=torch.ones((1, 1), device="cuda"),
        top_ks=torch.tensor([20], dtype=torch.int32, device="cuda"),
        top_ps=torch.ones((1,), device="cuda"),
        min_ps=torch.zeros((1,), device="cuda"),
        facts=SamplingFacts(all_greedy=False, need_min_p=False),
        sampling_seed=None,
    )
    runner = UBTreeSamplingGraphRunner("cuda")
    assert runner.device == logits.device
    runner._generator.manual_seed(314159)

    def run(graph=True):
        return runner.run(
            logits=logits,
            hidden=hidden,
            sampling_info=sampling_info,
            epilogue=epilogue,
            forward_batch=metadata,
            can_run_cuda_graph=graph,
        )

    with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
        samples = []
        for _ in range(4):
            run()
            captured = next(iter(runner._captured.values()))
            samples.append(captured.target_predict.clone())
        assert all(not torch.equal(samples[0], sample) for sample in samples[1:])
        # A full-vocabulary top-k cutoff retains all equal-probability ties.
        assert torch.cat(samples).max().item() >= 20
        assert len(runner._captured) == 1

        logits.fill_(-100)
        logits[:, 3] = 0
        logits[:, 5] = -0.1
        sampling_info.top_ps.fill_(0.01)
        run()
        assert torch.all(captured.target_predict == 3)
        assert len(runner._captured) == 1
        logits[:, 3] = -100
        logits[:, 5] = 0
        run()
        assert torch.all(captured.target_predict == 5)

        sampling_info.facts = SamplingFacts(all_greedy=False, need_min_p=True)
        sampling_info.min_ps.fill_(0.9)
        sampling_info.top_ps.fill_(1.0)
        run()
        assert len(runner._captured) == 2
        assert epilogue.read_result(1).predict[0].item() == 5
        result = run(graph=False)
        assert result.predict[0].item() == 5
        assert result.accept_lens.item() == 2
        assert result.new_seq_lens.item() == 9
        # Eager metadata may alias the previous relay output.
        metadata.seq_lens = result.new_seq_lens
        epilogue.begin_tree_step(tree, metadata.seq_lens)
        result = run(graph=False)
        assert result.new_seq_lens.item() == 11


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA Graph requires CUDA")
@pytest.mark.parametrize("capture_sampling", [False, True])
def test_verify_graphs_retain_materializer_workspace_after_prefill_growth(
    monkeypatch, capture_sampling
):
    from sglang.kernels.ops.speculative.fused_kv_materialize import (
        FusedKVMaterializeHelper,
    )
    from sglang.srt.layers.logits_processor import LogitsProcessorOutput
    from sglang.srt.runtime_context import get_parallel
    from sglang.srt.speculative.ubtree_components import sampling_graph

    @contextmanager
    def capture_context(stream):
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            yield SimpleNamespace(stream=stream)

    monkeypatch.setattr(sampling_graph, "graph_capture", capture_context)
    rotary = SimpleNamespace(
        rotary_dim=16,
        is_neox_style=True,
        cos_sin_cache=torch.cat(
            (torch.ones(512, 8, device="cuda"), torch.zeros(512, 8, device="cuda")),
            dim=1,
        ),
    )
    layers = [
        SimpleNamespace(
            self_attn=SimpleNamespace(
                num_kv_heads=1,
                head_dim=16,
                rotary_emb=rotary,
                q_size=16,
                kv_size=16,
                qkv_proj=SimpleNamespace(
                    weight=torch.randn(48, 8, device="cuda", dtype=torch.bfloat16)
                ),
                k_norm=SimpleNamespace(
                    weight=torch.ones(16, device="cuda", dtype=torch.bfloat16),
                    variance_epsilon=1e-6,
                ),
            )
        )
        for _ in range(2)
    ]
    helper = FusedKVMaterializeHelper(
        layers, rotary, 1, 16, torch.device("cuda"), max_position_hint=512
    )
    assert helper.get_workspace_tensors() == ()
    output_k = torch.empty(2, 2, 1, 16, device="cuda", dtype=torch.bfloat16)
    output_v = torch.empty_like(output_k)

    def write_kv(layer, k, v):
        output_k[layer].copy_(k)
        output_v[layer].copy_(v)

    def draft_commit(*, target_hidden, positions, **kwargs):
        helper.materialize(target_hidden, positions, write_kv)

    def grow_prefill_workspace(length):
        helper.materialize(
            torch.randn(length, 8, device="cuda", dtype=torch.bfloat16),
            torch.arange(length, device="cuda"),
            lambda layer, k, v: None,
        )
        torch.cuda.synchronize()
        gc.collect()

    def workspace_refs():
        return tuple(weakref.ref(tensor) for tensor in helper.get_workspace_tensors())

    epilogue = UBTreeVerifyEpilogue(max_bs=1, node_count=3, max_depth=2, device="cuda")
    req_to_token = torch.arange(512, device="cuda").view(1, -1)
    epilogue.attach_kv_commit(
        target_kvcache=SimpleNamespace(move_kv_cache=lambda target, source: None),
        target_req_to_token=req_to_token,
        draft_commit=draft_commit,
        draft_req_to_token=req_to_token,
        get_workspace_tensors=helper.get_workspace_tensors,
    )
    metadata = SimpleNamespace(
        batch_size=1,
        req_pool_indices=torch.tensor([0], device="cuda"),
        seq_lens=torch.tensor([7], device="cuda"),
        out_cache_loc=torch.arange(3, device="cuda"),
        mamba_track_indices=None,
    )
    tree = SimpleNamespace(
        batch_size=1,
        tokens=torch.tensor([[0, 2, 3]], device="cuda"),
        retrieve_index=torch.arange(3, device="cuda").view(1, -1),
        retrieve_next_token=torch.tensor([[1, 2, -1]], device="cuda"),
        retrieve_next_sibling=torch.full((1, 3), -1, device="cuda"),
    )
    epilogue.begin_tree_step(tree, metadata.seq_lens)
    logits = torch.full((3, 32), -100.0, device="cuda")
    logits[:, 2] = 0
    hidden = torch.randn(3, 8, device="cuda", dtype=torch.bfloat16)
    output = LogitsProcessorOutput(next_token_logits=logits, hidden_states=hidden)

    def target_tail():
        epilogue.capture_hook(
            SimpleNamespace(
                model_runner=SimpleNamespace(is_draft_worker=False),
                _verify_checkpoint_ids=None,
            ),
            output,
            metadata,
            3,
        )

    target_tail()
    target_refs = workspace_refs()
    assert len(target_refs) == 3
    assert epilogue._graph_draft_kv_workspaces == {}
    target_graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(target_graph):
        target_tail()
    target_graph.replay()
    expected_k, expected_v = output_k.clone(), output_v.clone()

    # Prefill replaces all three workspaces captured by the folded target tail.
    grow_prefill_workspace(80)
    assert all(ref() is not None for ref in target_refs)
    sampling_refs = workspace_refs()
    runner = sampling_graph.UBTreeSamplingGraphRunner("cuda")
    from sglang.srt.sampling.sampling_batch_info import SamplingFacts

    sampling_info = SimpleNamespace(
        temperatures=torch.ones(1, 1, device="cuda"),
        top_ks=torch.tensor([20], dtype=torch.int32, device="cuda"),
        top_ps=torch.tensor([0.95], device="cuda"),
        min_ps=torch.zeros(1, device="cuda"),
        facts=SamplingFacts(all_greedy=False, need_min_p=False),
        sampling_seed=None,
    )

    def sampling_tail():
        return runner.run(
            logits=logits,
            hidden=hidden,
            sampling_info=sampling_info,
            epilogue=epilogue,
            forward_batch=metadata,
            can_run_cuda_graph=True,
        )

    with get_parallel().override(tp_group=SimpleNamespace(world_size=1)):
        if capture_sampling:
            sampling_tail()
        # A second growth must also preserve the separate sampling tail's
        # workspace. Uncaptured intermediate prefill buffers remain reclaimable.
        grow_prefill_workspace(200)
        uncaptured_refs = workspace_refs()
        grow_prefill_workspace(400)
        assert all(ref() is None for ref in uncaptured_refs)
        assert all(ref() is not None for ref in target_refs)
        assert all((ref() is not None) == capture_sampling for ref in sampling_refs)
        torch.cuda.empty_cache()
        epilogue.set_armed(True)
        target_graph.replay()
        torch.testing.assert_close(output_k, expected_k, rtol=0, atol=0)
        torch.testing.assert_close(output_v, expected_v, rtol=0, atol=0)
        if capture_sampling:
            assert sampling_tail().accept_lens.item() == 2
            torch.testing.assert_close(output_k, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(output_v, expected_v, rtol=0, atol=0)
            runner._captured.clear()
            gc.collect()
            assert all(ref() is None for ref in sampling_refs)


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
