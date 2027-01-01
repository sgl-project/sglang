"""Small real-cache fixtures shared by eager and graph MLU Indexer tests."""

from types import SimpleNamespace as NS
from typing import TYPE_CHECKING, cast
from unittest import TestCase
from unittest.mock import Mock, patch

import torch

from sglang.srt.hardware_backend.mlu.attention.dsa_backend import MLUDSABackend
from sglang.srt.hardware_backend.mlu.memory_pool import (
    MLUDSATokenToKVPool,
    MLUMLATokenToKVPool,
)
from sglang.srt.layers.attention import mqa_logits_utils
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.radix_attention import AttentionType
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel
from sglang.test.test_utils import enter_scope, published_topology

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.model_runner import ModelRunner


def create_mlu_dsa_runner(
    *,
    req_to_token: torch.Tensor,
    token_to_kv_pool: MLUMLATokenToKVPool | NS | None = None,
    page_size: int = 64,
    is_draft_worker: bool = False,
) -> NS:
    width = req_to_token.shape[1]
    return NS(
        device=req_to_token.device,
        is_draft_worker=is_draft_worker,
        use_mla_backend=True,
        model=torch.nn.Module(),
        page_size=page_size,
        model_config=NS(
            context_len=width,
            kv_lora_rank=512,
            hf_config=NS(
                architectures=["GlmMoeDsaForCausalLM"],
                index_topk=2048,
                index_n_heads=32,
            ),
        ),
        req_to_token_pool=NS(req_to_token=req_to_token, row_width=width),
        token_to_kv_pool=token_to_kv_pool,
        kv_cache_dtype=torch.bfloat16,
    )


def create_mlu_dsa_backend(*, req_to_token: torch.Tensor, **kwargs) -> MLUDSABackend:
    with get_parallel().override(attn_dcp_size=1, attn_cp_size=1):
        runner = create_mlu_dsa_runner(req_to_token=req_to_token, **kwargs)
        return MLUDSABackend(model_runner=cast("ModelRunner", runner))


def create_dsa_layer(*, heads: int = 8, qk_dim: int = 576, v_dim: int = 512) -> NS:
    return NS(
        layer_id=0,
        tp_q_head_num=heads,
        tp_k_head_num=1,
        qk_head_dim=qk_dim,
        v_head_dim=v_dim,
        scaling=qk_dim**-0.5,
        logit_cap=0,
        is_cross_attention=False,
        attn_type=AttentionType.DECODER,
    )


def enter_mlu_indexer_scope(test_case: TestCase) -> None:
    """Keep the single-rank MLU topology active until test cleanup."""
    enter_scope(
        test_case=test_case, scope=published_topology(device="mlu", dtype="bfloat16")
    )
    enter_scope(
        test_case=test_case,
        scope=get_parallel().override(attn_tp_group=NS(world_size=1)),
    )


def create_indexer() -> Indexer:
    """Create the selection path; projection outputs are supplied by the test."""
    return Indexer(
        hidden_size=128,
        index_n_heads=32,
        index_head_dim=128,
        rope_head_dim=64,
        index_topk=2048,
        q_lora_rank=128,
        max_position_embeddings=128,
        rope_theta=10000,
        layer_id=0,
        scale_fmt=None,
    )


def run_indexer(
    case: NS, *, chunked: bool, padded: bool = False
) -> torch.Tensor | None:
    """Supply projected Q/K and gates while exercising real selection and cache writes."""
    indexer = create_indexer()
    q, k, gates = (t.to("mlu") for t in (case.q, case.k, case.weights))
    if padded:
        q = torch.cat([q, q[:1]])
        k = torch.cat([k, k[:1]])
    with (
        forward_context(ForwardContext(attn_backend=case.backend)),
        patch.multiple(
            indexer,
            _get_q_k_bf16=lambda q_lora, x, **kwargs: (q_lora, x, None),
            _get_k_bf16=Mock(return_value=k),
            _project_and_scale_head_gates=Mock(return_value=gates),
            _get_mqa_logits_budget_bytes=Mock(return_value=1024 if chunked else 2**30),
        ),
        patch.object(mqa_logits_utils, "MQA_LOGITS_STATIC_SKIP_ELEMS", 0),
    ):
        return indexer.forward_mlu(
            x=k,
            q_lora=q,
            positions=torch.arange(q.shape[0], device=q.device),
            forward_batch=case.batch,
            layer_id=0,
        )


def _reference_selection(*, keys, q, weights, slots, lengths, queries):
    """Select physical slots using independent causal FP32 CPU scores."""
    width = keys.shape[1]
    expected = torch.full((q.shape[0], 2048), -1, dtype=torch.int32)
    visible = torch.cat(
        [torch.arange(n - c + 1, n + 1) for n, c in zip(lengths, queries)]
    )
    row_keys = keys.repeat_interleave(torch.tensor(queries), dim=0)
    scores = torch.einsum("rkd,rhd->rkh", row_keys.float(), q.float()).relu()
    scores = (scores * weights[:, None]).sum(-1) * q.shape[-1] ** -0.5
    scores.masked_fill_(torch.arange(width)[None] >= visible[:, None], -torch.inf)
    if width > 2048:
        boundary = scores.topk(2048 + 1).values[:, -2:]
        boundary = boundary[visible > 2048]
        if not (boundary[:, 0] > boundary[:, 1]).all().item():
            raise AssertionError("Test scores must be distinct at the top-k boundary")
    take = min(width, 2048)
    selected = scores.topk(take).indices
    physical = slots.repeat_interleave(torch.tensor(queries), 0).gather(1, selected)
    physical[torch.arange(take)[None] >= visible[:, None]] = -1
    expected[:, :take] = physical.int()
    return expected


def _create_index_cache(*, lengths, prefix_lens, page_size):
    """Seed only historical keys and keep the full CPU keys for reference scoring."""
    requests = len(lengths)
    width = (max(lengths) + page_size - 1) // page_size * page_size
    # Interleaved, reversed pages expose request and chunk row-offset errors.
    pages = (
        torch.arange(1, requests * width // page_size + 1)
        .flip(0)
        .reshape(-1, requests)
        .T
    )
    slots = (pages[:, :, None] * page_size + torch.arange(page_size)).reshape(
        requests, width
    )
    pool = MLUDSATokenToKVPool(
        size=requests * width,
        page_size=page_size,
        dtype=torch.bfloat16,
        kv_lora_rank=512,
        qk_rope_head_dim=64,
        kv_cache_dim=576,
        index_head_dim=128,
        layer_num=1,
        device="mlu:0",
        enable_memory_saver=False,
    )
    keys = torch.zeros(width, 128, dtype=torch.bfloat16)
    keys[:, 0] = torch.arange(width) % 256
    keys[:, 1] = torch.arange(width) // 256
    # Reverse token order for the other request so a cross-request read
    # changes rankings rather than merely rescaling the same scores.
    keys = torch.stack([keys if i % 2 == 0 else keys.flip(0) for i in range(requests)])
    for request, length in enumerate(prefix_lens):
        pool.set_index_k_scale_buffer(
            layer_id=0,
            loc=slots[request, :length].to("mlu", torch.int32),
            index_k=keys[request, :length].to("mlu"),
            index_k_scale=None,
        )
    return pool, slots, keys


def _active_rows(values, *, lengths, queries):
    return torch.cat(
        [values[i, n - count : n] for i, (n, count) in enumerate(zip(lengths, queries))]
    )


def create_forward_batch(
    *,
    prefill: bool,
    short: bool = False,
    lengths: list[int] | None = None,
    page_size: int = 64,
    verify_width: int | None = None,
) -> NS:
    """Prepare requests, shuffled cache pages and deterministic Q/K."""
    if lengths is None:
        lengths = [63, 65] if short else [2113, 2183]
    requests = len(lengths)
    if verify_width is not None:
        mode = ForwardMode.TARGET_VERIFY
        queries = [verify_width] * requests
    else:
        mode = ForwardMode.EXTEND if prefill else ForwardMode.DECODE
        queries = [3 - i % 2 if prefill else 1 for i in range(requests)]
    rows = sum(queries)
    prefix_lens = [n - count for n, count in zip(lengths, queries)]
    pool, slots, keys = _create_index_cache(
        lengths=lengths, prefix_lens=prefix_lens, page_size=page_size
    )
    q = torch.zeros(rows, 32, 128, dtype=torch.bfloat16)
    q[:, 0, :2] = torch.tensor([128, 1])
    q[:, 0, 1] += torch.arange(rows)
    q[:, 1, :2] = torch.tensor([1, 128])
    q[:, 2, :2] = -1  # Negative dot products must be removed by ReLU.
    weights = torch.zeros(rows, 32)
    weights[:, :3] = torch.tensor([1, 3, 7])
    active_keys = _active_rows(keys, lengths=lengths, queries=queries)
    write_slots = _active_rows(slots, lengths=lengths, queries=queries)
    qlens = torch.tensor(queries, dtype=torch.int32, device="mlu")
    seq_lens = prefix_lens if mode.is_target_verify() else lengths
    batch = NS(
        forward_mode=mode,
        batch_size=requests,
        req_pool_indices=torch.arange(requests, device="mlu"),
        seq_lens_cpu=torch.tensor(seq_lens),
        seq_lens=torch.tensor(seq_lens, device="mlu"),
        seq_lens_sum=sum(seq_lens),
        extend_seq_lens_cpu=queries,
        extend_seq_lens=qlens,
        extend_prefix_lens_cpu=prefix_lens,
        extend_start_loc=torch.tensor(
            [sum(queries[:i]) for i in range(requests)],
            dtype=torch.int32,
            device="mlu",
        ),
        out_cache_loc=write_slots.to("mlu"),
        attn_cp_metadata=None,
    )
    if mode.is_target_verify():
        batch.spec_info = NS(num_tokens_per_req=verify_width, topk=1)
    backend = create_mlu_dsa_backend(
        req_to_token=slots.to("mlu", torch.int32),
        token_to_kv_pool=pool,
        page_size=page_size,
    )
    backend.init_forward_metadata(cast("ForwardBatch", batch))
    return NS(
        batch=batch,
        backend=backend,
        q=q,
        k=active_keys,
        weights=weights,
        expected=_reference_selection(
            keys=keys,
            q=q,
            weights=weights,
            slots=slots,
            lengths=lengths,
            queries=queries,
        ),
    )
