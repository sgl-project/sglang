"""DMTP greedy proposal and request-slot state across real ACLGraph replays."""

from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.dflash import CandidateSelector
from sglang.srt.speculative.dflash_candidate_topk import candidate_topk
from sglang.srt.speculative.dmtp_worker import (
    _DMTPSelectorDraftSampler,
    _T1Proposer,
    _tail_lattice,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=60, suite="extra-b-test-1-npu-a3")

pytestmark = pytest.mark.skipif(not is_npu(), reason="requires an Ascend NPU")


@pytest.mark.parametrize("draft_slots", [8, 9])
@torch.no_grad()
def test_greedy_dmtp_proposals_replay_with_reordered_requests(draft_slots):
    torch.manual_seed(42)
    device = "npu"
    dtype = torch.bfloat16
    bs, hidden_size, vocab_size, top_k = 4, 16, 64, 4
    head = torch.nn.Embedding(vocab_size, hidden_size).to(device=device, dtype=dtype)
    conditioner = torch.nn.Linear(hidden_size, hidden_size, bias=False).to(
        device=device, dtype=dtype
    )
    selector = CandidateSelector(
        hidden_size=hidden_size, vocab_size=vocab_size, state_rank=8, top_k=top_k
    ).to(device=device, dtype=dtype)
    selector.predecessor_codebook.normal_()
    selector.successor_codebook.normal_()

    def compute_candidates(hidden):
        ids, logits, _ = candidate_topk(hidden, head, top_k)
        return ids, logits.float()

    draft_model = SimpleNamespace(
        block_size=draft_slots,
        candidate_selector=selector,
        compute_candidates=compute_candidates,
    )
    state = SimpleNamespace(
        tokens=torch.full((8,), -1, dtype=torch.int64, device=device),
        residual=torch.zeros((8, hidden_size), dtype=dtype, device=device),
    )
    proposer = _T1Proposer(
        mixer=SimpleNamespace(mix=lambda x: (x, None)),
        lm_head=head,
        conditioner=conditioner,
        top_k=top_k,
        state=state,
        max_bs=bs,
        device=device,
        sampling_enabled=False,
    )
    sampler = _DMTPSelectorDraftSampler(
        draft_model=draft_model,
        block_size=9,
        max_bs=bs,
        device=device,
        sampling_enabled=False,
        sampling_params_table=None,
    )
    mtp_hidden = torch.zeros((bs, hidden_size), dtype=dtype, device=device)
    draft_hidden = torch.zeros(
        (bs, draft_slots, hidden_size), dtype=dtype, device=device
    )
    block_ids = torch.zeros((bs, draft_slots), dtype=torch.int64, device=device)
    rows = torch.tensor([3, 1, 0, 0], device=device)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.DRAFT_EXTEND_V2,
        batch_size=bs,
        req_pool_indices=rows,
    )
    output = SimpleNamespace(hidden_states=mtp_hidden)

    def draft_round():
        proposer.capture_hook(None, output, batch, bs * 9)
        block_ids[:, 1].copy_(state.tokens.index_select(0, rows))
        sampler(draft_hidden.flatten(0, 1), block_ids.flatten(), rows)

    for _ in range(2):
        draft_round()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        draft_round()

    # Slot zero is reserved for graph padding; only live rows are observed.
    for request_rows in ([3, 1, 0, 0], [2, 4, 0, 0], [1, 3, 0, 0]):
        rows.copy_(torch.tensor(request_rows, device=device))
        mtp_hidden.copy_(torch.randn_like(mtp_hidden))
        draft_hidden.copy_(torch.randn_like(draft_hidden))
        graph.replay()
        torch.npu.synchronize()

        ids, logits, _ = candidate_topk(mtp_hidden, head, top_k)
        t1 = ids.gather(-1, logits.argmax(-1, keepdim=True)).squeeze(-1)
        candidates, scores = _tail_lattice(draft_model, draft_hidden, t1, 7)
        # Compare against the original probability-based greedy walk on CPU,
        # using the actual NPU scores. Equal batch shapes avoid GEMM-rounding drift.
        tail, _ = selector.sample_path(
            candidate_ids=candidates[:2].cpu(),
            scores=scores[:2].cpu(),
            uniforms=torch.zeros((2, 7)),
            temperatures=torch.ones(2),
            greedy_mask=torch.ones(2, dtype=torch.bool),
        )
        torch.testing.assert_close(state.tokens[rows[:2]], t1[:2], rtol=0, atol=0)
        assert state.tokens[0].item() == 0
        torch.testing.assert_close(
            state.residual[0], torch.zeros_like(state.residual[0]), rtol=0, atol=0
        )
        torch.testing.assert_close(
            state.residual[rows[:2]], conditioner(mtp_hidden)[:2], rtol=0, atol=0
        )
        torch.testing.assert_close(
            sampler.out.view(bs, 8)[:2].cpu(),
            torch.cat((t1[:2, None].cpu(), tail), dim=1),
            rtol=0,
            atol=0,
        )


@pytest.mark.parametrize("width", [8, 9])
@torch.no_grad()
def test_dmtp_bidirectional_sliding_attention(width):
    from sglang.srt.hardware_backend.npu.attention.ascend_backend import (
        AscendAttnBackend,
        AscendAttnMaskBuilder,
        ForwardMetadata,
    )
    from sglang.srt.layers.radix_attention import AttentionType

    torch.manual_seed(13)
    page_size, prefix, window = 128, 135, 32
    dim, q_heads, kv_heads = 256, 2, 1
    kv_len = prefix + width
    q = torch.randn(width, q_heads, dim, dtype=torch.bfloat16)
    k = torch.randn(2, page_size, kv_heads, dim, dtype=torch.bfloat16)
    v = torch.randn_like(k)
    cache_k, cache_v = k.npu(), v.npu()
    backend = AscendAttnBackend.__new__(AscendAttnBackend)
    backend.use_mla = False
    backend.use_flash_mla = False
    backend.use_paged_mtp = False
    backend.use_quant_flash_attn = False
    backend.dense_mla_dcp_target = False
    backend.is_hybrid_swa = False
    backend.use_fias_v2_bsnd = False
    backend.graph_mode = False
    backend.page_size = page_size
    backend.speculative_num_draft_tokens = width
    backend.mtp_mask = AscendAttnMaskBuilder.generate_mask_flag(2048).npu()
    backend.token_to_kv_pool = SimpleNamespace(
        get_key_buffer=lambda layer_id: cache_k,
        get_value_buffer=lambda layer_id: cache_v,
    )
    backend.forward_metadata = ForwardMetadata(
        seq_lens_cpu_int=torch.tensor([kv_len]),
        block_tables=torch.tensor([[0, 1]], dtype=torch.int32, device="npu"),
    )
    layer = SimpleNamespace(
        layer_id=0,
        attn_type=AttentionType.ENCODER_ONLY,
        sliding_window_size=window,
        tp_q_head_num=q_heads,
        tp_k_head_num=kv_heads,
        tp_v_head_num=kv_heads,
        qk_head_dim=dim,
        v_head_dim=dim,
        scaling=dim**-0.5,
    )
    batch = SimpleNamespace(
        spec_info=None,
        forward_mode=ForwardMode.TARGET_VERIFY,
        global_num_token_non_padded_cpu=width,
    )
    result = backend.forward_mtp(q.npu(), None, None, layer, batch, False)

    # Query p sees [p - window, end of the draft block], including future slots.
    keys = k.flatten(0, 1)[:kv_len, 0].float()
    values = v.flatten(0, 1)[:kv_len, 0].float()
    scores = torch.einsum("qhd,kd->qhk", q.float(), keys) * layer.scaling
    positions = prefix + torch.arange(width)
    mask = torch.arange(kv_len)[None, :] < (positions[:, None] - window)
    scores.masked_fill_(mask[:, None, :], float("-inf"))
    reference = torch.einsum("qhk,kd->qhd", scores.softmax(-1), values)
    torch.testing.assert_close(
        result.cpu().view_as(reference).float(), reference, rtol=0.03, atol=0.02
    )


@pytest.mark.parametrize(
    "mrope,cache_dtype",
    [(False, torch.bfloat16), (False, torch.float32), (True, torch.bfloat16)],
)
@torch.no_grad()
def test_dmtp_partial_rope_keeps_flat_kv_shape(mrope, cache_dtype):
    from types import MethodType

    from sglang.srt.layers.rotary_embedding.base import RotaryEmbedding
    from sglang.srt.layers.rotary_embedding.mrope import MRotaryEmbedding
    from sglang.srt.models.dflash import DFlashAttention

    rope_cls = MRotaryEmbedding if mrope else RotaryEmbedding
    rope = rope_cls(
        head_size=256,
        rotary_dim=64,
        max_position_embeddings=4096,
        base=10000,
        is_neox_style=True,
        dtype=torch.bfloat16,
        **({"mrope_section": [8, 12, 12]} if mrope else {}),
    ).to("npu")
    rope.cos_sin_cache = rope.cos_sin_cache.to(cache_dtype)
    attention = SimpleNamespace(head_dim=256, rotary_emb=rope)
    attention.apply_qk_rope = MethodType(DFlashAttention.apply_qk_rope, attention)
    positions = torch.tensor([0, 3, 512, 2048], device="npu")
    q = torch.randn((4, 4 * 256), dtype=torch.bfloat16, device="npu")
    k = torch.randn((4, 2 * 256), dtype=torch.bfloat16, device="npu")
    q_ref, k_ref = rope.forward_native(positions, q.clone(), k.clone())
    q_out, k_out = attention.apply_qk_rope(positions, q.clone(), k.clone())
    k_only = DFlashAttention.apply_k_rope(attention, positions, k.clone())
    torch.testing.assert_close(q_out, q_ref, rtol=0.02, atol=0.02)
    torch.testing.assert_close(k_out, k_ref, rtol=0.02, atol=0.02)
    torch.testing.assert_close(k_only, k_out, rtol=0.02, atol=0.02)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-v", "-rs"]))
