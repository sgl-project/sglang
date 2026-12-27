import sys
from itertools import accumulate
from types import MethodType, ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch

from sglang.kernels.ops.attention import qwen38_qsa_sm121_varlen
from sglang.srt.configs.qwen4_exp import Qwen4ExpConfig
from sglang.srt.layers.attention import qwen_sparse_attn_backend as qsa_backend_module
from sglang.srt.layers.attention.qsa import qsa_indexer as qsa_indexer_module
from sglang.srt.layers.attention.qsa.config import QSAProfile
from sglang.srt.layers.attention.qsa.kernel import (
    expand_qsa_block_indices,
    qsa_fast_topk,
    qsa_sparse_attention,
    torch_expand_qsa_block_indices,
    triton_expand_qsa_block_indices,
)
from sglang.srt.layers.attention.qsa.metadata import (
    QSAIndexerMetadata,
    build_qsa_row_ranges,
)
from sglang.srt.layers.attention.qsa.mqa import (
    qsa_mqa_decode,
    qsa_mqa_prefill,
)
from sglang.srt.layers.attention.qsa.qsa_indexer import QSAIndexer
from sglang.srt.layers.attention.qsa.sparse_attn import (
    pack_qsa_prefill_kv,
    qwen_sparse_fa2_cu_seqlens_triton,
    qwen_sparse_kv_extraction_compact_triton,
    sparse_gqa_fwd_interface_triton,
    sparse_gqa_fwd_interface_triton_ck,
    sparse_gqa_packed_decode_triton,
    sparse_gqa_paged_prefill_triton,
)
from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
    QSAMTPSharedSparseIndices,
    QwenSparseAttnBackend,
    QwenSparseMultiStepDraftBackend,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.mem_cache_utils import routed

register_cuda_ci(est_time=60, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

COMPRESS_RATIO = 4
TOKEN_TOPK = 2048
BLOCK_TOPK = TOKEN_TOPK // COMPRESS_RATIO
FINAL_TOPK = TOKEN_TOPK + COMPRESS_RATIO - 1


def test_qsa_chunk_prefill_accepts_fp8_cached_prefix():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")

    torch.manual_seed(42)
    device = torch.device("cuda")
    num_requests, num_q_heads, num_kv_heads, head_dim, topk = 2, 4, 1, 128, 16
    q = torch.randn(
        num_requests, num_q_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    k = torch.randn(
        num_requests * topk,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    ).to(torch.float8_e4m3fn)
    v = torch.randn(
        num_requests * topk,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    ).to(torch.float8_e4m3fn)
    indices = torch.arange(topk, dtype=torch.int32, device=device).repeat(
        num_requests, 1
    )
    cu_q = torch.arange(num_requests + 1, dtype=torch.int32, device=device)
    cu_k = torch.arange(
        0,
        (num_requests + 1) * topk,
        topk,
        dtype=torch.int32,
        device=device,
    )
    kv_lens = torch.full((num_requests,), topk, dtype=torch.int32, device=device)
    scale = head_dim**-0.5

    actual = sparse_gqa_fwd_interface_triton_ck(
        q, k, v, indices, cu_q, cu_k, kv_lens, scale
    )
    expected = sparse_gqa_fwd_interface_triton_ck(
        q,
        k.to(torch.bfloat16),
        v.to(torch.bfloat16),
        indices,
        cu_q,
        cu_k,
        kv_lens,
        scale,
    )
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((12, 0), True), ((12, 1), False), ((10, 0), False)],
)
def test_is_sm120_matches_exact_capability(monkeypatch, capability, expected):
    from sglang.srt.utils import device as device_utils

    device_utils.is_sm120.cache_clear()
    monkeypatch.setattr(device_utils, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)

    try:
        assert device_utils.is_sm120() is expected
    finally:
        device_utils.is_sm120.cache_clear()


@pytest.mark.parametrize(
    ("capability", "expected"),
    [((12, 1), True), ((12, 0), False), ((10, 0), False)],
)
def test_is_sm121_matches_exact_capability(monkeypatch, capability, expected):
    from sglang.srt.utils import device as device_utils

    device_utils.is_sm121.cache_clear()
    monkeypatch.setattr(device_utils, "is_cuda", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda: capability)

    try:
        assert device_utils.is_sm121() is expected
    finally:
        device_utils.is_sm121.cache_clear()


@pytest.mark.parametrize(
    ("sm100", "sm120", "expected_enabled"),
    [(False, True, True), (True, False, True), (False, False, False)],
    ids=["sm120", "sm100", "other-sm12x"],
)
def test_qsa_trtllm_sparse_decode_arch_gate(
    monkeypatch, sm100, sm120, expected_enabled
):
    resolver = qsa_backend_module._resolve_trtllm_sparse_decode
    resolver.cache_clear()

    trtllm_decode_func = object()
    flashinfer_decode = ModuleType("flashinfer.decode")
    flashinfer_decode.trtllm_batch_decode_with_kv_cache = trtllm_decode_func

    monkeypatch.setattr(qsa_backend_module, "is_sm100_supported", lambda: sm100)
    monkeypatch.setattr(qsa_backend_module, "is_sm120", lambda: sm120)
    monkeypatch.setitem(sys.modules, flashinfer_decode.__name__, flashinfer_decode)

    try:
        expected = trtllm_decode_func if expected_enabled else None
        assert resolver() is expected
    finally:
        resolver.cache_clear()


def test_qsa_sm121_resolves_kda_varlen_kernel_with_fallback(monkeypatch):
    import sglang.kernels.ops.attention as attn_ops

    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    kda_sentinel = object()
    fallback_sentinel = object()
    allow_kda = True
    calls = []

    def fake_can_use(q, k, v, cu_seqlens_q, cu_seqlens_k, max_seqlen_k):
        calls.append(("can_use", max_seqlen_k))
        return allow_kda

    def fake_kda(*args, **kwargs):
        calls.append("kda")
        return kda_sentinel

    def fake_fallback(*args, **kwargs):
        calls.append("fallback")
        return fallback_sentinel

    flash_attn = ModuleType("flash_attn")
    flash_attn.flash_attn_varlen_func = fake_fallback

    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: True)
    monkeypatch.setattr("sglang.srt.utils.is_hip", lambda: False)
    monkeypatch.setattr(attn_ops, "can_use_kda_qwen38_qsa_sm121", fake_can_use)
    monkeypatch.setattr(attn_ops, "get_kernel", lambda *args: fake_kda)
    monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)

    try:
        fn = resolver()
        assert (
            fn(
                q=None,
                k=None,
                v=None,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=1,
                max_seqlen_k=2048,
            )
            is kda_sentinel
        )
        assert fn(None, None, None, None, None, 1, 2048) is kda_sentinel
        assert fn(None, None, None, None, None, 2, 2048) is fallback_sentinel
        allow_kda = False
        assert (
            fn(
                q=None,
                k=None,
                v=None,
                cu_seqlens_q=None,
                cu_seqlens_k=None,
                max_seqlen_q=1,
                max_seqlen_k=2048,
            )
            is fallback_sentinel
        )
        assert calls == [
            ("can_use", 2048),
            "kda",
            ("can_use", 2048),
            "kda",
            "fallback",
            ("can_use", 2048),
            "fallback",
        ]
    finally:
        resolver.cache_clear()


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads,expected",
    [
        (24, 2, True),  # TP1
        (12, 1, True),  # TP2
        (6, 1, True),  # TP4, KV head replicated
        (3, 1, True),  # TP8, KV head replicated
        (32, 2, True),
        (17, 1, False),  # GQA group larger than the 16-row tile
        (48, 2, False),
        (8, 4, False),  # more KV heads than the scratch holds
        (7, 2, False),  # not a whole GQA group
        (0, 1, False),
        (6, 0, False),
    ],
)
def test_qsa_sm121_head_topology_gate(num_q_heads, num_kv_heads, expected):
    from sglang.kernels.kda_kernels.qwen38_qsa_sm121 import (
        is_supported_head_topology,
    )

    assert is_supported_head_topology(num_q_heads, num_kv_heads) is expected


@pytest.mark.parametrize(
    "batch,num_q_heads,expected",
    [(128, 6, "kda"), (128, 3, "kda"), (129, 6, "fallback"), (160, 3, "fallback")],
)
def test_qsa_sm121_packed_decode_dispatch(monkeypatch, batch, num_q_heads, expected):
    from torch._subclasses.fake_tensor import FakeTensorMode

    import sglang.kernels.ops.attention as attn_ops

    monkeypatch.setattr("sglang.srt.utils.is_sm121", lambda: True)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda device: SimpleNamespace(major=12, minor=1),
    )
    kda = Mock(return_value="kda")
    fallback = Mock(return_value="fallback")
    monkeypatch.setattr(attn_ops, "get_kernel", lambda *args: kda)
    monkeypatch.setattr(
        qsa_backend_module, "_resolve_default_flash_attn_varlen_func", lambda: fallback
    )

    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    try:
        with FakeTensorMode():
            q = torch.empty(
                batch, num_q_heads, 256, dtype=torch.bfloat16, device="cuda:0"
            )
            kv = q.new_empty((batch * FINAL_TOPK, 1, 256))
            cu = q.new_empty((batch + 1,), dtype=torch.int32)
            assert resolver()(q, kv, kv, cu, cu, 1, FINAL_TOPK) == expected
    finally:
        resolver.cache_clear()


def test_qsa_sm121_direct_call_validates_inputs():
    tensor = torch.empty(0)
    with pytest.raises(ValueError, match="unsupported SM121 QSA call"):
        qwen38_qsa_sm121_varlen(tensor, tensor, tensor, tensor, tensor)


@pytest.mark.parametrize(
    ("capability", "shared_mem", "hip", "has_fa2", "expected"),
    [
        ((8, 9), 101376, False, False, True),
        ((8, 9), 101376, False, True, False),
        ((8, 6), 101376, False, False, True),
        ((8, 6), 101376, False, True, False),
        ((8, 0), 167936, False, False, False),
        ((9, 0), 232448, False, False, False),
        ((12, 1), 101376, False, False, False),
        ((9, 4), 65536, True, False, True),
    ],
    ids=[
        "sm89-l20-no-fa2",
        "sm89-l20-with-fa2",
        "sm86-no-fa2",
        "sm86-with-fa2",
        "sm80-a100",
        "sm90-hopper",
        "sm121-gb10",
        "hip",
    ],
)
def test_qsa_triton_packed_decode_arch_and_smem_gate(
    monkeypatch, capability, shared_mem, hip, has_fa2, expected
):
    smem_gate = qsa_backend_module._has_insufficient_smem_for_fa4_sm80
    fa2_gate = qsa_backend_module._has_external_flash_attn
    smem_gate.cache_clear()
    fa2_gate.cache_clear()
    if has_fa2:
        flash_attn = ModuleType("flash_attn")
        flash_attn.flash_attn_varlen_func = object()
        monkeypatch.setitem(sys.modules, "flash_attn", flash_attn)
    else:
        monkeypatch.setitem(sys.modules, "flash_attn", None)
    monkeypatch.setattr(qsa_backend_module, "is_hip", lambda: hip)
    monkeypatch.setattr(
        torch.cuda, "get_device_capability", lambda _idx=None: capability
    )
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _idx=None: SimpleNamespace(shared_memory_per_block_optin=shared_mem),
    )

    try:
        assert (
            qsa_backend_module._use_triton_packed_decode(torch.device("cuda", 0))
            is expected
        )
    finally:
        smem_gate.cache_clear()
        fa2_gate.cache_clear()


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads",
    [(24, 2), (12, 1), (6, 1), (3, 1)],
    ids=["tp1", "tp2", "tp4", "tp8"],
)
def test_qsa_sm121_compaction_and_attention_match_sparse_reference(
    num_q_heads, num_kv_heads
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121-only kernel")
    torch.manual_seed(2028)
    device = torch.device("cuda")
    batch, topk = 3, FINAL_TOPK
    head_dim = 256
    sequence_lengths = torch.tensor([17, 1050, 4096], dtype=torch.int32)
    valid_counts_cpu = [17, 911, topk]
    max_sequence_length = int(sequence_lengths.max())

    req_to_token = torch.arange(
        batch * max_sequence_length, dtype=torch.int32, device=device
    ).reshape(batch, max_sequence_length)
    indices = torch.full((batch, topk), -1, dtype=torch.int32, device=device)
    for row, valid_count in enumerate(valid_counts_cpu):
        indices[row, :valid_count] = torch.randperm(
            int(sequence_lengths[row]), device=device, dtype=torch.int64
        )[:valid_count].to(torch.int32)

    slots = torch.full_like(indices, -1)
    for row, valid_count in enumerate(valid_counts_cpu):
        slots[row, :valid_count] = req_to_token[row, indices[row, :valid_count].long()]

    pool_size = batch * max_sequence_length
    q = torch.randn(batch, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_cache = torch.randn(
        pool_size, num_kv_heads, head_dim, dtype=torch.bfloat16, device=device
    )
    v_cache = torch.randn_like(k_cache)
    valid_counts = torch.empty(batch, dtype=torch.int32, device=device)
    cu_k = torch.empty(batch + 1, dtype=torch.int32, device=device)
    cu_q = torch.arange(batch + 1, dtype=torch.int32, device=device)
    qwen_sparse_fa2_cu_seqlens_triton(
        sequence_lengths.to(device),
        indices,
        valid_counts,
        cu_k,
        batch,
        topk,
    )
    packed_k = torch.empty(
        batch * topk,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    packed_v = torch.empty_like(packed_k)
    qwen_sparse_kv_extraction_compact_triton(
        k_cache,
        v_cache,
        req_to_token,
        torch.arange(batch, dtype=torch.int32, device=device),
        indices,
        sequence_lengths.to(device),
        cu_k,
        packed_k,
        packed_v,
        batch,
        topk,
    )

    scale = head_dim**-0.5
    actual = qwen38_qsa_sm121_varlen(
        q,
        packed_k,
        packed_v,
        cu_q,
        cu_k,
        max_seqlen_k=topk,
        softmax_scale=scale,
    )
    expected = qsa_sparse_attention(q, k_cache, v_cache, slots, scale)
    assert valid_counts.tolist() == valid_counts_cpu
    torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-2)


def _run_sm121_packed_decode(
    q, k_cache, v_cache, req_to_token, indices, sequence_lengths
):
    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(
        SimpleNamespace(
            get_key_buffer=lambda layer_id: k_cache,
            get_value_buffer=lambda layer_id: v_cache,
        )
    )
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    backend.forward_metadata = SimpleNamespace(
        sequence_lengths=sequence_lengths,
        row_req_pool_indices=None,
        is_cuda_graph=False,
    )
    layer = SimpleNamespace(layer_id=0, scaling=q.shape[-1] ** -0.5)
    forward_batch = SimpleNamespace(
        req_pool_indices=torch.arange(q.shape[0], dtype=torch.int32, device=q.device)
    )
    return backend._forward_paged_attention(q, layer, forward_batch, indices)


@pytest.mark.parametrize(
    "num_q_heads,num_kv_heads",
    [(12, 1), (6, 1), (3, 1)],
    ids=["tp2", "tp4", "tp8"],
)
def test_qsa_sm121_large_batch_varlen_matches_sparse_reference(
    monkeypatch, num_q_heads, num_kv_heads
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() != (12, 1):
        pytest.skip("SM121-only dispatch")
    torch.manual_seed(2029)
    device = torch.device("cuda")
    batch, topk, head_dim = 160, FINAL_TOPK, 256
    sequence_lengths = torch.randint(1, 3 * topk, (batch,), dtype=torch.int32)
    valid_counts_cpu = [min(int(n), topk) for n in sequence_lengths]
    max_sequence_length = int(sequence_lengths.max())

    req_to_token = torch.arange(
        batch * max_sequence_length, dtype=torch.int32, device=device
    ).reshape(batch, max_sequence_length)
    indices = torch.full((batch, topk), -1, dtype=torch.int32, device=device)
    slots = torch.full_like(indices, -1)
    for row, valid_count in enumerate(valid_counts_cpu):
        picked = torch.randperm(
            int(sequence_lengths[row]), device=device, dtype=torch.int64
        )[:valid_count]
        indices[row, :valid_count] = picked.to(torch.int32)
        slots[row, :valid_count] = req_to_token[row, picked]

    q = torch.randn(batch, num_q_heads, head_dim, dtype=torch.bfloat16, device=device)
    k_cache = torch.randn(
        batch * max_sequence_length,
        num_kv_heads,
        head_dim,
        dtype=torch.bfloat16,
        device=device,
    )
    v_cache = torch.randn_like(k_cache)
    fallback = Mock(wraps=qsa_backend_module._resolve_default_flash_attn_varlen_func())
    monkeypatch.setattr(
        qsa_backend_module, "_resolve_default_flash_attn_varlen_func", lambda: fallback
    )
    resolver = qsa_backend_module._resolve_flash_attn_varlen_func
    resolver.cache_clear()
    try:
        actual = _run_sm121_packed_decode(
            q, k_cache, v_cache, req_to_token, indices, sequence_lengths.to(device)
        )
        fallback.assert_called_once()
    finally:
        resolver.cache_clear()
    expected = qsa_sparse_attention(q, k_cache, v_cache, slots, head_dim**-0.5)
    torch.testing.assert_close(
        actual.reshape(expected.shape), expected, rtol=2e-2, atol=2e-2
    )


def _compressed_config_namespace(**overrides):
    fields = dict(
        model_type="qwen4_exp",
        indexer_n_heads=8,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=TOKEN_TOPK,
        indexer_compress_ratio=COMPRESS_RATIO,
    )
    fields.update(overrides)
    return SimpleNamespace(**fields)


def test_qsa_profile_parses_compressed_qwen4_exp_schema():
    from sglang.srt.layers.attention.qsa.config import (
        is_qwen_qsa,
        parse_qsa_profile,
    )

    wrapped = Qwen4ExpConfig(
        text_config={
            "hc_count": 4,
            "hidden_size": 32,
            "num_hidden_layers": 1,
            "num_attention_heads": 4,
            "num_key_value_heads": 1,
            "indexer_n_heads": 8,
            "indexer_kv_heads": 1,
            "indexer_head_dim": 128,
            "indexer_budget": TOKEN_TOPK,
            "indexer_compress_ratio": COMPRESS_RATIO,
        },
    )
    for config in (wrapped, _compressed_config_namespace()):
        profile = parse_qsa_profile(config)
        assert profile.n_heads == 8
        assert profile.kv_heads == 1
        assert profile.head_dim == 128
        assert profile.budget == TOKEN_TOPK
        assert profile.compress_ratio == COMPRESS_RATIO
        assert profile.block_topk == BLOCK_TOPK
        assert is_qwen_qsa(config)
    # The legacy backend module keeps re-exporting the shared detector.
    assert qsa_backend_module.is_qwen_qsa is is_qwen_qsa
    assert not is_qwen_qsa(SimpleNamespace())
    assert parse_qsa_profile(None) is None


def test_qsa_profile_rejects_malformed_compressed_schema():
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile

    bad_configs = {
        "missing": _compressed_config_namespace(indexer_budget=None),
        "ratio_one": _compressed_config_namespace(indexer_compress_ratio=1),
        "indivisible": _compressed_config_namespace(indexer_budget=TOKEN_TOPK - 2),
        "bad_block_topk": _compressed_config_namespace(
            indexer_budget=1024, indexer_compress_ratio=4
        ),
        "kv_heads": _compressed_config_namespace(indexer_kv_heads=2),
    }
    for name, config in bad_configs.items():
        try:
            parse_qsa_profile(config)
        except ValueError:
            continue
        raise AssertionError(f"{name} compressed config must be rejected")


def test_qsa_glue_builds_compressed_indexer(monkeypatch):
    from sglang.srt.layers.attention.qsa.glue import build_qsa_indexer

    recorded = {}

    class _FakeIndexer:
        def __init__(
            self, config, layer_id, quant_config=None, prefix="", rotary_emb=None
        ):
            recorded.update(
                config=config,
                layer_id=layer_id,
                quant_config=quant_config,
                prefix=prefix,
                rotary_emb=rotary_emb,
            )

    monkeypatch.setattr(qsa_indexer_module, "QSAIndexer", _FakeIndexer)
    rotary = object()
    config = _compressed_config_namespace()
    indexer = build_qsa_indexer(
        config, layer_id=7, quant_config="qc", prefix="p", rotary_emb=rotary
    )
    assert isinstance(indexer, _FakeIndexer)
    assert recorded == dict(
        config=config, layer_id=7, quant_config="qc", prefix="p", rotary_emb=rotary
    )

    try:
        build_qsa_indexer(SimpleNamespace(), layer_id=0, rotary_emb=rotary)
    except ValueError as exc:
        assert "QSA indexer schema" in str(exc)
    else:
        raise AssertionError("non-QSA configs must be rejected")


def test_qsa_glue_fetches_indexer_metadata_without_model_unwrap():
    from sglang.srt.layers.attention.base_attn_backend import AttentionBackend
    from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
        HybridLinearAttnBackend,
    )
    from sglang.srt.layers.attention.qsa.glue import get_qsa_indexer_metadata

    full = SimpleNamespace(
        get_indexer_metadata=lambda layer_id, forward_batch: f"meta-{layer_id}",
        token_to_kv_pool=None,
        req_to_token_pool=None,
        runner_ids=None,
        needs_cpu_seq_lens=True,
    )
    full.resolve = lambda forward_mode: full
    hybrid = HybridLinearAttnBackend(
        full_attn_backend=full,
        linear_attn_backend=SimpleNamespace(needs_cpu_seq_lens=True),
        full_attn_layers=[3],
    )
    forward_batch = SimpleNamespace(forward_mode=ForwardMode.DECODE)
    # Full-attention layers fetch from the backend the hybrid wrapper resolves to.
    assert get_qsa_indexer_metadata(hybrid, 3, forward_batch) == "meta-3"
    # A backend that provides no indexer metadata anywhere must surface an
    # explicit error instead of silently running without sparse selection.
    empty = AttentionBackend()
    try:
        get_qsa_indexer_metadata(empty, 3, forward_batch)
    except RuntimeError as exc:
        assert "indexer metadata" in str(exc)
    else:
        raise AssertionError("QSA must fail when no indexer metadata exists")


def test_qsa_draft_extend_backend_decision_follows_profile():
    from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
    from sglang.srt.speculative.draft_utils import DraftBackendFactory

    def factory(config):
        runner = SimpleNamespace(
            model_config=SimpleNamespace(hf_config=config),
            draft_attention_backend=None,
        )
        return DraftBackendFactory(
            draft_model_runner=runner,
            topk=1,
            speculative_num_steps=3,
            qsa_profile=parse_qsa_profile(config),
        )

    compressed = factory(_compressed_config_namespace())
    backend = compressed.create_draft_extend_backend()
    assert isinstance(backend, QwenSparseAttnBackend)
    assert backend.runner is compressed.draft_model_runner
    assert backend.decode_attention_backend_str == "qsa"


def _make_mtp_draft_batch(steps: int, seq_lens=(8, 16), loc_base: int = 40):
    bs = len(seq_lens)
    pool = _FakeQSAPool(capacity=bs * steps + 256)
    req_to_token = torch.stack(
        [torch.arange(i * 64, (i + 1) * 64, dtype=torch.int32) for i in range(bs)]
    )
    runner = SimpleNamespace(
        device="cpu",
        token_to_kv_pool=routed(pool),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, row_width=64),
        model_config=SimpleNamespace(
            context_len=64,
            hf_config=SimpleNamespace(indexer_compress_ratio=COMPRESS_RATIO),
        ),
    )
    backend = QwenSparseMultiStepDraftBackend(
        runner, topk=1, speculative_num_steps=steps
    )
    full_out_cache_loc = loc_base + torch.arange(bs * steps, dtype=torch.int32)
    forward_batch = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=runner.req_to_token_pool,
        batch_size=bs,
        req_pool_indices=torch.arange(bs, dtype=torch.int32),
        seq_lens=torch.tensor(seq_lens, dtype=torch.int32),
        seq_lens_cpu=torch.tensor(seq_lens, dtype=torch.int32),
        positions=torch.tensor([length - 1 for length in seq_lens], dtype=torch.int64),
        out_cache_loc=full_out_cache_loc,
        forward_mode=ForwardMode.DECODE,
    )
    return backend, forward_batch, pool


@pytest.mark.parametrize("verify", [False, True], ids=["draft-extend", "target-verify"])
def test_qsa_speculative_row_bound(verify):
    from sglang.srt.speculative.eagle_info import EagleDraftExtendInput

    # Draft-extend lengths already include four draft tokens: 16 + 4 = 20.
    spec = SimpleNamespace(draft_token_num=4) if verify else EagleDraftExtendInput()
    lengths = torch.tensor([8, 16] if verify else [12, 20], dtype=torch.int32)
    batch = SimpleNamespace(seq_lens_cpu=lengths, spec_info=spec)
    assert QwenSparseAttnBackend._speculative_max_row_length(batch, lengths) == 20


def test_qsa_cuda_graph_pads_dynamic_draft_extend_rows():
    row_lengths, row_req_pool_indices, row_prefix_lengths = (
        QwenSparseAttnBackend._graph_speculative_layout(
            bs=2,
            num_tokens=8,
            req_pool_indices=torch.tensor([3, 7], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([11, 21], dtype=torch.int32),
            forward_mode=ForwardMode.DRAFT_EXTEND_V2,
            spec_info=SimpleNamespace(extend_seq_lens_cpu=[1, 2]),
        )
    )
    assert row_lengths.tolist() == [11, 20, 21, 1, 1, 1, 1, 1]
    assert row_req_pool_indices.tolist() == [3, 7, 7, 3, 3, 3, 3, 3]
    assert row_prefix_lengths.tolist() == [10, 19, 19, 0, 0, 0, 0, 0]


def test_qsa_cuda_graph_target_verify_ignores_capture_bucket_requests():
    row_lengths, row_req_pool_indices, row_prefix_lengths = (
        QwenSparseAttnBackend._graph_speculative_layout(
            bs=2,
            num_tokens=8,
            req_pool_indices=torch.tensor([3, 0], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([9, 1], dtype=torch.int32),
            forward_mode=ForwardMode.TARGET_VERIFY,
            spec_info=SimpleNamespace(draft_token_num=4),
            num_padding=1,
        )
    )
    assert row_lengths.tolist() == [10, 11, 12, 13, 1, 1, 1, 1]
    assert row_req_pool_indices.tolist() == [3] * 8
    assert row_prefix_lengths.tolist() == [9, 9, 9, 9, 0, 0, 0, 0]


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_fa2_scratch_outlives_a_larger_eager_batch():
    # A captured graph keeps writing the scratch it was captured with; a larger
    # eager batch must not hand that memory back to the allocator.
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend._fa2_scratch = {}
    backend._fa2_graph_scratch = {}
    args = (8, 256, torch.bfloat16, torch.device("cuda"))  # 16 MiB per buffer
    backend._get_fa2_scratch(4096, *args, in_graph=True)  # warmup before capture
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        packed_k, packed_v = backend._get_fa2_scratch(4096, *args, in_graph=True)
        packed_k.fill_(1)
        packed_v.fill_(1)
    shape = packed_k.shape
    del packed_k, packed_v
    backend._get_fa2_scratch(8192, *args, in_graph=False)
    # Default caching allocator: if the captured pair was freed, its two 16 MiB
    # blocks are the only free ones of that size, so these two take them.
    others = [torch.zeros(shape, dtype=torch.bfloat16, device="cuda") for _ in range(2)]
    graph.replay()
    torch.cuda.synchronize()
    assert all(t.count_nonzero().item() == 0 for t in others)


def test_qsa_target_verify_rejects_branching_speculation():
    backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
    backend.compress_ratio = 4
    backend.token_to_kv_pool = SimpleNamespace(qsa_ring_size=8)
    try:
        backend._require_chain_speculation(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(topk=2)
        )
    except NotImplementedError as exc:
        assert "topk=1" in str(exc)
    else:
        raise AssertionError("QSA target verification must reject tree branches")
    try:
        backend._require_chain_speculation(
            ForwardMode.TARGET_VERIFY, SimpleNamespace(topk=1, draft_token_num=6)
        )
    except NotImplementedError as exc:
        assert "pending index-key ring" in str(exc)
    else:
        raise AssertionError("QSA must reject windows the pending ring cannot hold")
    backend._require_chain_speculation(
        ForwardMode.TARGET_VERIFY, SimpleNamespace(topk=1, draft_token_num=5)
    )


def test_qsa_mtp_cuda_graph_padding_stays_below_compression_boundary():
    backend, forward_batch, _ = _make_mtp_draft_batch(steps=4, seq_lens=(3, 1))

    class Recorder:
        def __init__(self):
            self.capture_lengths = None
            self.replay_lengths = None

        def _capture_cuda_graph_metadata(self, **kwargs):
            self.capture_lengths = kwargs["seq_lens"].clone()

        def _replay_cuda_graph_metadata(self, *, bs, seq_lens, **kwargs):
            self.replay_lengths = seq_lens[:bs].clone()

    recorders = [Recorder() for _ in backend.attn_backends]
    backend.attn_backends = recorders
    forward_batch.spec_info = SimpleNamespace()

    backend.init_forward_metadata_out_graph(forward_batch, in_capture=True)
    forward_batch.num_padding = 1
    backend.init_forward_metadata_out_graph(forward_batch)

    assert [r.capture_lengths.tolist() for r in recorders] == [[1, 1]] * 3
    assert [r.replay_lengths.tolist() for r in recorders] == [
        [4, 1],
        [5, 1],
        [6, 1],
    ]


def test_qsa_mtp_draft_decode_rows_keep_valid_entries_first():
    # The packed K/V gather reads each row's valid entries as a prefix.
    state = QSAMTPSharedSparseIndices(
        layer_ids=[3], num_requests=3, token_topk=8, tail_width=4, device="cpu"
    )
    selection = torch.tensor(
        [[0, 1, 2, -1, -1, -1, -1, -1], [9, 2, 5, 7, 0, 4, 1, 3]], dtype=torch.int32
    )
    state.capture(selection, torch.tensor([0, 2]), torch.tensor([3, 10]), layer_id=3)

    rows = state.lookup(torch.tensor([0, 2]), torch.tensor([4, 11]), layer_id=3)

    assert rows.tolist() == [
        [0, 1, 2, 3, 4, -1, -1, -1, -1, -1, -1, -1],
        [9, 2, 5, 7, 0, 4, 1, 3, 10, 11, -1, -1],
    ]


def test_qsa_indexer_ignores_dp_attention_token_padding():
    calls = {}

    def run(num_rows):
        mapping = torch.zeros(15, dtype=torch.int32)
        metadata = SimpleNamespace(
            token_to_kv_pool=None,
            compress_member_rows=None,
            decode_logical_positions=None,
            pending_ring_slots=None,
            prefill_tp_layout=None,
            get_token_to_batch_idx=lambda: mapping,
            prefill_max_row_keys=lambda *_: None,
            get_prefill_mqa_inputs=lambda layer_id, logical_positions, query_sequence_ids=None: (
                torch.empty(0, 1, 128),
                torch.zeros(15, dtype=torch.int32),
                torch.zeros(15, dtype=torch.int32),
                torch.tensor([15], dtype=torch.int32),
            ),
        )
        indexer = SimpleNamespace(
            layer_id=0,
            index_n_heads=1,
            project_qk=lambda hidden, rope_positions, **kwargs: (
                hidden.reshape(-1, 1, 2),
                hidden.reshape(-1, 1, 2),
                False,
            ),
            _pending_ring_slots=lambda metadata, logical_positions, is_extend: (
                torch.zeros(logical_positions.numel(), dtype=torch.long)
            ),
            update_key_state_and_compress=lambda token_k, logical, rope, meta, state_slots=None, state_stored=False: (
                calls.update(
                    token_rows=token_k.shape[0],
                    logical_rows=logical.numel(),
                    rope_rows=rope.numel(),
                )
            ),
            select_prefill_tokens=lambda q, keys, starts, ends, logical, lengths, **_: (
                q.squeeze(1)
            ),
        )
        indexer._forward_impl = MethodType(QSAIndexer._forward_impl, indexer)
        forward_batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            positions=torch.cat(
                [torch.arange(15), torch.zeros(num_rows - 15, dtype=torch.long)]
            ),
            out_cache_loc=torch.arange(num_rows, dtype=torch.int32),
        )
        hidden = torch.arange(num_rows * 2, dtype=torch.float32).reshape(num_rows, 2)
        return QSAIndexer.forward_cuda(
            indexer, hidden, forward_batch.positions, forward_batch, metadata
        )

    unpadded = run(15)
    padded = run(16)
    torch.testing.assert_close(padded, unpadded)
    assert padded.shape[0] == 15
    assert calls == {"token_rows": 15, "logical_rows": 15, "rope_rows": 15}


def test_qsa_cuda_extend_ignores_dp_attention_padding(monkeypatch):
    if not torch.cuda.is_available():
        return

    kernel_shapes = []

    def fake_sparse_gqa(q, k, v, max_seqlen_k, indices, cu_seqlens, scale):
        kernel_shapes.append((q.shape[0], k.shape[0], v.shape[0], indices.shape[0]))
        return q + 1

    monkeypatch.setattr(
        qsa_backend_module, "sparse_gqa_fwd_interface_triton", fake_sparse_gqa
    )
    backend = QwenSparseAttnBackend()

    class Pool:
        def set_kv_buffer(self, layer, loc, k, v):
            pass

    pool = Pool()
    backend.token_to_kv_pool = routed(pool)
    layer = SimpleNamespace(tp_q_head_num=1, head_dim=2, layer_id=0, scaling=1.0)
    topk = torch.zeros(15, 3, dtype=torch.int32, device="cuda")

    def run(num_rows):
        values = torch.arange(num_rows * 2, dtype=torch.float32, device="cuda").reshape(
            num_rows, 2
        )
        batch = SimpleNamespace(
            forward_mode=ForwardMode.EXTEND,
            token_to_kv_pool=routed(pool),
            out_cache_loc=torch.arange(num_rows, dtype=torch.int32, device="cuda"),
            extend_seq_lens=torch.tensor([15], dtype=torch.int32, device="cuda"),
            extend_seq_lens_cpu=[15],
            seq_lens_cpu=[15],
        )
        return backend.forward_extend(
            values, values.clone(), values.clone(), layer, batch, topk_indices=topk
        )

    unpadded = run(15)
    padded = run(16)
    torch.testing.assert_close(padded[:15], unpadded)
    torch.testing.assert_close(padded[15], torch.zeros(2, device="cuda"))
    assert kernel_shapes == [(15, 15, 15, 15), (15, 15, 15, 15)]


def _make_paged_extend_backend():
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        token_to_batch_idx=torch.zeros(3, dtype=torch.int32),
        sequence_lengths=torch.tensor([8], dtype=torch.int32),
        token_slot_table=torch.arange(16, dtype=torch.int32).reshape(1, 16),
    )
    backend = QwenSparseAttnBackend()
    backend.forward_metadata = metadata

    class Pool:
        def set_kv_buffer(self, layer, loc, k, v):
            pass

        def get_key_buffer(self, layer_id):
            return torch.zeros(16, 1, 2)

        def get_value_buffer(self, layer_id):
            return torch.zeros(16, 1, 2)

    layer = SimpleNamespace(tp_q_head_num=1, head_dim=2, layer_id=0, scaling=1.0)
    pool = Pool()
    backend.token_to_kv_pool = routed(pool)
    return backend, pool, layer


def test_qsa_paged_extend_trims_padding_rows_and_restores_output(monkeypatch):
    kernel_rows = []

    def fake_sparse_attention(q, k, v, slots, scale):
        kernel_rows.append((q.shape[0], slots.shape[0]))
        return q + 1

    monkeypatch.setattr(
        qsa_backend_module, "qsa_sparse_attention", fake_sparse_attention
    )
    backend, pool, layer = _make_paged_extend_backend()
    topk = torch.zeros(3, 2, dtype=torch.int32)

    def run(num_rows, mode):
        values = torch.arange(num_rows * 2, dtype=torch.float32).reshape(num_rows, 2)
        batch = SimpleNamespace(
            forward_mode=mode,
            token_to_kv_pool=routed(pool),
            out_cache_loc=torch.arange(num_rows, dtype=torch.int32),
        )
        return backend.forward_extend(
            values, values.clone(), values.clone(), layer, batch, topk_indices=topk
        )

    # DP attention pads the physical q rows past the semantic draft rows in
    # every speculative paged mode; padding must round-trip through the kernel.
    for mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
        unpadded = run(3, mode)
        padded = run(5, mode)
        torch.testing.assert_close(padded[:3], unpadded)
        torch.testing.assert_close(padded[3:], torch.zeros(2, 2))
        assert padded.shape == (5, 2)
    # The reference path (and any kernel behind it) only ever saw valid rows.
    assert kernel_rows == [(3, 3)] * 4

    # More semantic rows than physical q rows is a bug and must not silently
    # truncate the top-k table.
    short_q = torch.zeros(2, 2, dtype=torch.float32)
    batch = SimpleNamespace(
        forward_mode=ForwardMode.TARGET_VERIFY,
        token_to_kv_pool=routed(pool),
        out_cache_loc=torch.arange(2, dtype=torch.int32),
    )
    try:
        backend.forward_extend(
            short_q, short_q.clone(), short_q.clone(), layer, batch, topk_indices=topk
        )
    except ValueError as exc:
        assert "top-k rows exceed query rows" in str(exc)
    else:
        raise AssertionError("QSA must reject top-k rows beyond the query rows")


def test_qsa_indexer_rejects_shorter_source_than_request_mapping():
    metadata = SimpleNamespace(
        get_token_to_batch_idx=lambda: torch.zeros(16, dtype=torch.int32)
    )
    indexer = SimpleNamespace()
    indexer._forward_impl = MethodType(QSAIndexer._forward_impl, indexer)
    batch = SimpleNamespace(forward_mode=ForwardMode.EXTEND, positions=torch.arange(15))
    try:
        QSAIndexer.forward_cuda(
            indexer, torch.zeros(15, 2), batch.positions, batch, metadata
        )
    except ValueError as exc:
        assert "logical positions are shorter" in str(exc)
    else:
        raise AssertionError("QSA must reject a request mapping longer than positions")


def _make_qsa_runner_and_pool(num_reqs=4):
    pool = _FakeQSAPool(capacity=256)
    req_to_token = torch.stack(
        [torch.arange(i * 64, (i + 1) * 64, dtype=torch.int32) for i in range(num_reqs)]
    )
    runner = SimpleNamespace(
        device="cpu",
        token_to_kv_pool=routed(pool),
        req_to_token_pool=SimpleNamespace(req_to_token=req_to_token, row_width=64),
        model_config=SimpleNamespace(
            context_len=64,
            hf_config=SimpleNamespace(indexer_compress_ratio=COMPRESS_RATIO),
        ),
    )
    return runner, pool, runner.req_to_token_pool


def test_qsa_idle_metadata_builds_empty_rows():
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    idle_batch = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=req_pool,
        req_pool_indices=torch.empty(0, dtype=torch.int32),
        seq_lens=torch.empty(0, dtype=torch.int32),
        seq_lens_cpu=torch.empty(0, dtype=torch.int64),
        positions=torch.empty(0, dtype=torch.int64),
        out_cache_loc=torch.empty(0, dtype=torch.int32),
        # The MTP wrapper forwards idle batches as zero-row DECODE steps.
        forward_mode=ForwardMode.DECODE,
    )
    backend = QwenSparseAttnBackend(runner)
    backend.init_forward_metadata(idle_batch)
    metadata = backend.forward_metadata
    assert metadata.sequence_lengths.numel() == 0
    assert metadata.token_to_batch_idx.numel() == 0
    assert metadata.row_req_pool_indices.numel() == 0
    assert metadata.token_slot_table.shape[0] == 0
    assert metadata.indexer_metadata.out_cache_loc.numel() == 0

    # The MTP multi-step wrapper forwards idle batches as zero-row DECODE
    # steps; those must not fall into the empty extend/max() path either.
    draft = QwenSparseMultiStepDraftBackend(runner, topk=1, speculative_num_steps=2)
    draft.init_forward_metadata(idle_batch)
    step_metadata = draft.attn_backends[0].forward_metadata
    assert step_metadata.sequence_lengths.numel() == 0
    assert step_metadata.row_req_pool_indices.numel() == 0
    # Per-step out_cache_loc slicing must stay empty without allocating rows.
    for attn_backend in draft.attn_backends:
        assert attn_backend.forward_metadata.indexer_metadata.out_cache_loc.numel() == 0


def test_qsa_decode_requires_one_query_row_per_request():
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    backend = QwenSparseAttnBackend(runner)
    forward_batch = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=req_pool,
        req_pool_indices=torch.tensor([1, 3], dtype=torch.int32),
        seq_lens=torch.tensor([8, 16], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([8, 16], dtype=torch.int32),
        # 2 request rows but 3 query rows: this layout is ambiguous under DP.
        positions=torch.tensor([7, 15, 0], dtype=torch.int64),
        out_cache_loc=torch.arange(3, dtype=torch.int32),
        forward_mode=ForwardMode.DECODE,
    )
    try:
        backend.init_forward_metadata(forward_batch)
    except ValueError as exc:
        assert "exactly one query row per request" in str(exc)
    else:
        raise AssertionError("QSA decode must reject multi-row requests")


def test_qsa_extend_rope_matrix_uses_mrope_coordinates():
    """extend_rope_matrix must be built from forward_batch.mrope_positions ([3, N])
    when set, so prefill- and decode-compressed keys RoPE with the same coordinates."""
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    backend = QwenSparseAttnBackend(runner)
    num_tokens = 8
    flat = torch.arange(num_tokens, dtype=torch.int64)
    mrope = torch.stack([flat, flat + 100, flat + 200])
    forward_batch = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=req_pool,
        req_pool_indices=torch.tensor([1], dtype=torch.int32),
        seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([num_tokens], dtype=torch.int32),
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor([num_tokens], dtype=torch.int32),
        extend_seq_lens_cpu=[num_tokens],
        extend_prefix_lens=torch.zeros(1, dtype=torch.int32),
        positions=flat,
        mrope_positions=mrope,
        input_ids=torch.zeros(num_tokens, dtype=torch.int32),
        out_cache_loc=torch.arange(num_tokens, dtype=torch.int32),
        _original_forward_mode=None,
    )
    backend.init_forward_metadata(forward_batch)
    got = backend.forward_metadata.indexer_metadata.extend_rope_matrix
    assert got is not None
    assert torch.equal(got, mrope.transpose(0, 1))


def test_qsa_speculative_pseudo_extend_is_rejected():
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    backend = QwenSparseAttnBackend(runner)
    for original_mode in (ForwardMode.TARGET_VERIFY, ForwardMode.DRAFT_EXTEND_V2):
        forward_batch = SimpleNamespace(
            token_to_kv_pool=routed(pool),
            req_to_token_pool=req_pool,
            req_pool_indices=torch.tensor([1], dtype=torch.int32),
            seq_lens=torch.tensor([10], dtype=torch.int32),
            seq_lens_cpu=torch.tensor([10], dtype=torch.int32),
            # DP MAX_LEN pseudo-extend rewrites the mode and loses the
            # per-request draft fan-out of the original speculative mode.
            forward_mode=ForwardMode.EXTEND,
            extend_seq_lens=torch.ones(1, dtype=torch.int32),
            positions=torch.tensor([9], dtype=torch.int64),
            out_cache_loc=torch.arange(1, dtype=torch.int32),
            _original_forward_mode=original_mode,
        )
        try:
            backend.init_forward_metadata(forward_batch)
        except ValueError as exc:
            assert "pseudo-extend" in str(exc)
        else:
            raise AssertionError(f"QSA must reject pseudo-extend of {original_mode}")


class _FakeQSAPool:
    qsa_index_kv_heads = 1
    qsa_index_head_dim = 128
    qsa_compressed_page_size = 64
    qsa_compress_ratio = COMPRESS_RATIO
    qsa_ring_size = 2 * COMPRESS_RATIO
    qsa_token_topk = TOKEN_TOPK
    qsa_block_topk = BLOCK_TOPK

    def __init__(self, capacity=32):
        self.token_k = torch.zeros(capacity, 1, 128, dtype=torch.bfloat16)
        self.compressed_k = torch.zeros(3 * 64, 1, 128, dtype=torch.bfloat16)
        self.mapping = torch.full((capacity,), -1, dtype=torch.int32)
        self.qsa_index_loc_map = self.mapping
        self.qsa_page_loc_map = torch.full((capacity,), -1, dtype=torch.int32)
        self.qsa_free_index_slots = torch.empty(0, dtype=torch.int32)
        self.rope_positions = torch.zeros(capacity, 3, dtype=torch.int64)
        self.qsa_page_table = None
        self.qsa_page_owned = None
        self.next_page = 1
        self.bulk_alloc_calls = 0

    def set_qsa_key_state_buffer(self, layer_id, loc, token_k):
        self.token_k[loc.long()] = token_k

    def get_qsa_key_state_buffer(self, layer_id):
        return self.token_k

    def clear_qsa_key_state_buffer(self, layer_id, loc):
        self.token_k[loc.long()] = 0

    def set_qsa_rope_position_buffer(self, loc, positions):
        positions = positions.long()
        if positions.ndim == 1:
            positions = positions.unsqueeze(0).expand(3, -1)
        self.rope_positions[loc.long()] = positions.transpose(0, 1)

    def get_qsa_rope_position_buffer(self, loc):
        return self.rope_positions[loc.long()]

    def get_or_alloc_qsa_index_locs(self, full_locs, page_anchor_locs, page_offsets):
        result = torch.empty_like(full_locs, dtype=torch.int32)
        for index, (full_loc, anchor, offset) in enumerate(
            zip(full_locs.long(), page_anchor_locs.long(), page_offsets.int())
        ):
            if self.mapping[anchor] < 0:
                self.mapping[anchor] = self.next_page * 64
                self.next_page += 1
            result[index] = self.mapping[anchor] + offset
            self.mapping[full_loc] = result[index]
        return result

    def alloc_qsa_compressed_pages(self, num_pages):
        self.bulk_alloc_calls += 1
        pages = torch.arange(
            self.next_page, self.next_page + num_pages, dtype=torch.int32
        )
        self.next_page += num_pages
        return pages

    def copy_qsa_compressed_page_prefixes(
        self, source_pages, destination_pages, copy_blocks
    ):
        for source, destination, blocks in zip(
            source_pages.tolist(), destination_pages.tolist(), copy_blocks.tolist()
        ):
            src = source * 64
            dst = destination * 64
            self.compressed_k[dst : dst + blocks] = self.compressed_k[
                src : src + blocks
            ]

    def alloc_qsa_compressed_page(self, source_page=-1, copy_blocks=0):
        page = int(self.alloc_qsa_compressed_pages(1)[0])
        if source_page >= 0 and copy_blocks > 0:
            self.copy_qsa_compressed_page_prefixes(
                torch.tensor([source_page]),
                torch.tensor([page]),
                torch.tensor([copy_blocks]),
            )
        return page

    def set_qsa_index_locs(self, full_locs, page, page_offsets):
        result = page * 64 + page_offsets.int()
        self.mapping[full_locs.long()] = result
        return result

    def get_qsa_index_locs(self, full_locs):
        result = self.mapping[full_locs.long()]
        assert torch.all(result >= 0)
        return result

    def get_qsa_compressed_page_locs(self, page_anchor_locs):
        return self.get_qsa_index_locs(page_anchor_locs) // 64

    def set_qsa_compressed_k_buffer(self, layer_id, loc, compressed_k):
        self.compressed_k[loc.long()] = compressed_k

    def get_qsa_compressed_k_buffer(self, layer_id):
        return self.compressed_k


class _DispatchIndexer:
    layer_id = 3
    index_n_heads = 4
    compress_ratio = 4
    _pending_ring_slots = QSAIndexer._pending_ring_slots
    # forward_cuda (the code under test) delegates to _forward_impl; bind the
    # real implementation so this mock indexer can be dispatched through it.
    _forward_impl = QSAIndexer._forward_impl

    def __init__(self):
        self.selected = None
        self.logical_positions = None

    @staticmethod
    def project_qk(hidden_states, positions, **kwargs):
        rows = hidden_states.shape[0]
        return torch.zeros(rows, 4, 128), torch.zeros(rows, 1, 128), False

    def select_prefill_tokens(self, *args, **kwargs):
        self.selected = "prefill"
        return torch.tensor([1])

    def select_decode_tokens(self, *args, defer_expansion=False, rows_per_request=1):
        self.selected = "decode"
        return torch.tensor([2])

    def update_key_state_and_compress(
        self, token_k, logical_positions, rope_positions, metadata, **kwargs
    ):
        self.logical_positions = logical_positions.clone()


class _DispatchMetadata:
    token_to_kv_pool = SimpleNamespace(qsa_ring_size=COMPRESS_RATIO)
    out_cache_loc = None
    compress_member_rows = None
    decode_logical_positions = None
    pending_ring_slots = None
    prefill_tp_layout = None
    # Consumed by the real _pending_ring_slots helper the dispatch indexer
    # borrows: one token row owned by request slot 1.
    token_to_batch_idx = torch.zeros(2, dtype=torch.int32)
    req_pool_indices = torch.ones(2, dtype=torch.int32)
    sequence_lengths = torch.ones(2, dtype=torch.int32)

    @staticmethod
    def get_decode_mqa_inputs(layer_id):
        return (
            torch.zeros(2, 1, 1, 128),
            torch.zeros(1, 1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            1,
        )

    @staticmethod
    def prefill_max_row_keys(*_):
        return None

    @staticmethod
    def get_prefill_mqa_inputs(layer_id, positions, query_sequence_ids=None):
        return (
            torch.zeros(1, 1, 128),
            torch.zeros(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
            torch.ones(1, dtype=torch.int32),
        )

    @staticmethod
    def get_token_to_batch_idx():
        return torch.zeros(1, dtype=torch.int32)

    @staticmethod
    def get_seqlens_int32():
        return torch.ones(1, dtype=torch.int32)

    @staticmethod
    def get_seqlens_expanded():
        return torch.tensor([7], dtype=torch.int32)


class _ForwardMode:
    def __init__(self, decode):
        self.decode = decode

    def is_decode(self):
        return self.decode


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
def test_qsa_prefill_mqa_inputs_gather_all_compressed_keys_at_once(dtype):
    """One launch packs every request's complete compressed keys, byte-equal
    to the per-request index_select it replaces, without a host sync when the
    host lengths are known."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(11)
    page, lengths = 64, [131, 3, 4096 + 7, 64, 257]
    max_len = max(lengths)
    pages_per_request = -(-max_len // page)
    pages = torch.randperm(len(lengths) * pages_per_request * 2)[
        : len(lengths) * pages_per_request
    ].reshape(len(lengths), pages_per_request, 1)
    # Page-aligned token slots, as the QSA allocator hands them out.
    token_slot_table = (
        (pages * page + torch.arange(page)).reshape(len(lengths), -1)[:, :max_len]
    ).to(device="cuda", dtype=torch.int32)
    capacity = int(token_slot_table.max()) // COMPRESS_RATIO + 1
    compressed = torch.randn(capacity, 1, 128, device="cuda").to(dtype)
    pool = SimpleNamespace(
        get_qsa_compressed_k_buffer=lambda layer_id: compressed,
        qsa_index_kv_heads=1,
        qsa_index_head_dim=128,
    )
    rows = torch.repeat_interleave(torch.arange(len(lengths)), 2).to(torch.int32)
    positions = torch.tensor(
        [p for n in lengths for p in (n - 2, n - 1)], device="cuda"
    )
    metadata = QSAIndexerMetadata(
        sequence_lengths=torch.tensor(lengths, dtype=torch.int32, device="cuda"),
        token_to_batch_idx=rows.cuda(),
        token_slot_table=token_slot_table,
        out_cache_loc=torch.empty(0, dtype=torch.int32, device="cuda"),
        token_to_kv_pool=routed(pool),
        compress_ratio=COMPRESS_RATIO,
        block_topk=BLOCK_TOPK,
        prefill_sequence_lengths_cpu=tuple(lengths),
    )
    metadata.get_prefill_mqa_inputs(0, positions)  # compile outside the check
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        keys, starts, ends, _ = metadata.get_prefill_mqa_inputs(0, positions)
    finally:
        torch.cuda.set_sync_debug_mode("default")
    expected = torch.cat(
        [
            compressed.index_select(
                0,
                token_slot_table[i, : (n // COMPRESS_RATIO) * COMPRESS_RATIO].long()[
                    ::COMPRESS_RATIO
                ]
                // COMPRESS_RATIO,
            )
            for i, n in enumerate(lengths)
        ]
    )
    assert keys.dtype == dtype
    assert torch.equal(keys.view(torch.uint8), expected.view(torch.uint8))
    blocks = [n // COMPRESS_RATIO for n in lengths]
    cu = [0, *accumulate(blocks)]
    assert starts.tolist() == [cu[i] for i in rows.tolist()]
    assert ends.tolist() == [
        cu[i] + min((p + 1) // COMPRESS_RATIO, blocks[i])
        for i, p in zip(rows.tolist(), positions.tolist())
    ]


@pytest.mark.parametrize("is_npu", [False, True])
def test_qsa_extend_metadata_carries_host_sequence_lengths(monkeypatch, is_npu):
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    runner.is_draft_worker = False
    runner.model_config.get_total_num_kv_heads = lambda: 2
    monkeypatch.setattr(qsa_backend_module, "_is_npu", is_npu)
    monkeypatch.setattr(
        qsa_backend_module,
        "get_parallel",
        lambda: SimpleNamespace(attn_tp_size=8, attn_tp_rank=0, dcp_enabled=False),
    )
    backend = QwenSparseAttnBackend(runner)
    backend.qsa_profile = QSAProfile(
        n_heads=4, kv_heads=1, head_dim=128, budget=TOKEN_TOPK, compress_ratio=4
    )
    forward_batch = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=req_pool,
        req_pool_indices=torch.tensor([1, 2], dtype=torch.int32),
        seq_lens=torch.tensor([8, 6], dtype=torch.int32),
        seq_lens_cpu=torch.tensor([8, 6], dtype=torch.int32),
        forward_mode=ForwardMode.EXTEND,
        attn_cp_metadata=None,
        extend_seq_lens=torch.tensor([4, 6], dtype=torch.int32),
        extend_seq_lens_cpu=[4, 6],
        extend_prefix_lens=torch.tensor([4, 0], dtype=torch.int32),
        positions=torch.tensor([4, 5, 6, 7, 0, 1, 2, 3, 4, 5]),
        mrope_positions=None,
        input_ids=torch.zeros(10, dtype=torch.int32),
        out_cache_loc=torch.arange(10, dtype=torch.int32),
        _original_forward_mode=None,
    )
    backend.init_forward_metadata(forward_batch)
    indexer = backend.forward_metadata.indexer_metadata
    assert indexer.prefill_sequence_lengths_cpu == (8, 6)
    assert (indexer.prefill_tp_layout is not None) == is_npu


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_qsa_extend_rows_take_the_host_lens_without_a_sync():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        _extend_token_to_batch_idx,
    )

    lens = [4, 0, 7, 1]
    device_lens = torch.tensor(lens, dtype=torch.int32, device="cuda")
    want = _extend_token_to_batch_idx(device_lens, None, len(lens), "cuda")
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        got = _extend_token_to_batch_idx(device_lens, lens, len(lens), "cuda")
    finally:
        torch.cuda.set_sync_debug_mode("default")
    assert torch.equal(got, want)
    assert got.tolist() == [0] * 4 + [2] * 7 + [3]
    # Host lens that do not line up with the device tensor keep the device read.
    short = _extend_token_to_batch_idx(device_lens, lens[:2], len(lens), "cuda")
    assert torch.equal(short, want)


def test_qsa_mtp_extend_capture_seeds_last_rows_without_a_sync():
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QSAMTPSharedSparseIndices,
        QwenSparseAttnBackend,
        _extend_token_to_batch_idx,
    )

    lens, pool_ids, layer_id = [4, 0, 7, 1], [5, 2, 9, 3], 3
    rows = sum(lens)
    topk = torch.arange(rows * 6, dtype=torch.int32, device="cuda").view(rows, 6)
    seqlens = torch.arange(100, 100 + rows, dtype=torch.int32, device="cuda")
    row_map = _extend_token_to_batch_idx(
        torch.tensor(lens, device="cuda"), lens, len(lens), "cuda"
    )
    metadata = SimpleNamespace(
        is_cuda_graph=False,
        req_pool_indices=torch.tensor(pool_ids, device="cuda"),
        get_token_to_batch_idx=lambda: row_map,
        get_seqlens_expanded=lambda: seqlens,
    )
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(is_draft_extend_v2=lambda: False)
    )
    state = QSAMTPSharedSparseIndices(
        layer_ids=[layer_id], num_requests=16, token_topk=6, tail_width=2, device="cuda"
    )
    backend = SimpleNamespace(_mtp_shared_sparse_indices=state)
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        QwenSparseAttnBackend.capture_mtp_sparse_indices(
            backend, topk, forward_batch, layer_id, metadata=metadata
        )
    finally:
        torch.cuda.set_sync_debug_mode("default")
    # Each request with rows is seeded from its last row; the empty one is untouched.
    for pool_id, last in ((5, 3), (9, 10), (3, 11)):
        assert torch.equal(state.indices[0, pool_id, :6], topk[last])
        assert state.captured_len[0, pool_id].item() == 100 + last
    assert state.indices[0, 2].eq(0).all() and state.captured_len[0, 2].item() == 1


def test_qsa_row_ranges_do_not_cross_sequences():
    sequence_lengths = torch.tensor([10, 7], dtype=torch.int32)
    query_positions = torch.tensor([8, 9, 4, 6], dtype=torch.int32)
    query_sequence_ids = torch.tensor([0, 0, 1, 1], dtype=torch.int32)
    starts, ends, compressed_cu = build_qsa_row_ranges(
        sequence_lengths, query_positions, query_sequence_ids, COMPRESS_RATIO
    )
    assert compressed_cu.tolist() == [0, 2, 3]
    assert starts.tolist() == [0, 0, 2, 2]
    assert ends.tolist() == [2, 2, 3, 3]


def test_qsa_weight_free_mqa_logits_matches_explicit_formula():
    torch.manual_seed(1)
    q = torch.randn(3, 4, 128, dtype=torch.bfloat16)
    k = torch.randn(5, 1, 128, dtype=torch.bfloat16)
    starts = torch.tensor([0, 1, 3], dtype=torch.int32)
    ends = torch.tensor([2, 4, 5], dtype=torch.int32)
    actual = qsa_mqa_prefill(q, k, starts, ends)
    broadcast_k = k.expand(-1, 4, -1)
    expected = torch.einsum("mhd,nhd->mnh", q.float(), broadcast_k.float())
    expected = torch.relu(expected).sum(-1) / (128**0.5)
    columns = torch.arange(5).unsqueeze(0)
    expected.masked_fill_(
        (columns < starts[:, None]) | (columns >= ends[:, None]), -float("inf")
    )
    torch.testing.assert_close(actual, expected)


def test_qsa_prefill_selection_microchunks_rows(monkeypatch):
    rows, keys, heads, head_dim = 65, 64, 4, 8
    token_topk, compress_ratio = 8, 4
    indexer = SimpleNamespace(
        token_topk=token_topk,
        compress_ratio=compress_ratio,
        block_topk=token_topk // compress_ratio,
    )
    torch.manual_seed(2)
    q = torch.randn(rows, heads, head_dim, dtype=torch.bfloat16)
    k = torch.randn(keys, 1, head_dim, dtype=torch.bfloat16)
    starts = torch.zeros(rows, dtype=torch.int32)
    ends = torch.full((rows,), keys, dtype=torch.int32)
    positions = torch.full((rows,), keys * compress_ratio - 1, dtype=torch.long)
    sequence_lengths = torch.full((rows,), keys * compress_ratio, dtype=torch.int32)

    monkeypatch.setattr(
        qsa_indexer_module,
        "_QSA_PREFILL_LOGITS_BUDGET_BYTES",
        32 * keys * torch.float32.itemsize,
    )
    assert qsa_indexer_module._qsa_prefill_row_chunk_size(rows, keys, heads) == 32
    actual = QSAIndexer.select_prefill_tokens(
        indexer, q, k, starts, ends, positions, sequence_lengths
    )

    logits = qsa_mqa_prefill(q, k, starts, ends)
    blocks = qsa_fast_topk(logits, starts, ends, topk=indexer.block_topk)
    expected = expand_qsa_block_indices(
        blocks,
        positions,
        sequence_lengths,
        compress_ratio=compress_ratio,
        token_topk=token_topk,
    )
    torch.testing.assert_close(actual, expected)


def test_qsa_forward_cuda_dispatches_prefill_and_decode_mqa():
    indexer = _DispatchIndexer()
    metadata = _DispatchMetadata()
    inputs = torch.zeros(1, 16)
    positions = torch.zeros(1, dtype=torch.int32)

    prefill_result = QSAIndexer.forward_cuda(
        indexer,
        inputs,
        positions,
        SimpleNamespace(forward_mode=_ForwardMode(False)),
        metadata,
    )
    assert indexer.selected == "prefill"
    assert indexer.logical_positions.tolist() == [0]
    assert prefill_result.item() == 1

    positions.fill_(99)
    decode_result = QSAIndexer.forward_cuda(
        indexer,
        inputs,
        positions,
        SimpleNamespace(forward_mode=_ForwardMode(True)),
        metadata,
    )
    assert indexer.selected == "decode"
    assert indexer.logical_positions.tolist() == [6]
    assert decode_result.item() == 2


def test_qsa_block_expansion_adds_only_incomplete_tail():
    blocks = torch.full((2, BLOCK_TOPK), -1, dtype=torch.int32)
    blocks[0, 0] = 0
    blocks[1, :2] = torch.tensor([1, 0])
    result = expand_qsa_block_indices(
        blocks,
        query_positions=torch.tensor([5, 10]),
        sequence_lengths=torch.tensor([6, 11]),
        compress_ratio=COMPRESS_RATIO,
        token_topk=TOKEN_TOPK,
    )
    assert result.shape == (2, FINAL_TOPK)
    assert result[0, :6].tolist() == [0, 1, 2, 3, 4, 5]
    assert sorted(result[1, :11].tolist()) == list(range(11))
    assert torch.all(result[0, 6:] == -1)
    assert torch.all(result[1, 11:] == -1)


def test_qsa_triton_block_expansion_matches_torch_reference():
    if not torch.cuda.is_available():
        return
    torch.manual_seed(9)
    # Regression coverage for the largest default CUDA graph batch.  The old
    # 2-D Triton expansion exceeded the per-program element limit at bs=512.
    rows = 512
    blocks = torch.full((rows, BLOCK_TOPK), -1, dtype=torch.int32)
    query_positions = torch.randint(0, 3000, (rows,), dtype=torch.int64)
    sequence_lengths = query_positions + 1
    complete_blocks = (query_positions + 1) // COMPRESS_RATIO
    valid_counts = torch.randint(0, BLOCK_TOPK + 1, (rows,))
    for row in range(rows):
        width = min(int(valid_counts[row]), int(complete_blocks[row]))
        if width:
            blocks[row, :width] = torch.randperm(int(complete_blocks[row]))[:width].to(
                torch.int32
            )

    expected = torch_expand_qsa_block_indices(
        blocks,
        query_positions,
        sequence_lengths,
        COMPRESS_RATIO,
        TOKEN_TOPK,
    )
    actual = triton_expand_qsa_block_indices(
        blocks.cuda(),
        query_positions.cuda(),
        sequence_lengths.cuda(),
        COMPRESS_RATIO,
        TOKEN_TOPK,
    ).cpu()
    assert torch.equal(actual, expected)


def test_qsa_decode_mqa_reads_paged_cache():
    torch.manual_seed(7)
    q = torch.randn(2, 4, 128, dtype=torch.bfloat16)
    cache = torch.randn(8, 64, 1, 128, dtype=torch.bfloat16)
    page_table = torch.tensor([[3, 1, 5], [4, 2, 0]], dtype=torch.int32)
    context_lens = torch.tensor([130, 67], dtype=torch.int32)
    actual = qsa_mqa_decode(
        q,
        cache,
        page_table,
        context_lens,
        max_model_len=192,
    )

    gathered = cache[page_table.long(), :, 0].reshape(2, 192, 128)
    expected = torch.einsum("bhd,bnd->bnh", q.float(), gathered.float())
    expected = torch.relu(expected).sum(-1) / (128**0.5)
    positions = torch.arange(192).unsqueeze(0)
    expected.masked_fill_(positions >= context_lens[:, None], -float("inf"))
    torch.testing.assert_close(actual, expected)


def test_qsa_mtp_step_out_cache_loc_matches_draft_forward_layout():
    """EagleDraftWorker.draft_forward gives each MTP draft step an out_cache_loc slice;
    the step's metadata must reference that slice, not the first batch_size slots.
    """
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        QwenSparseMultiStepDraftBackend,
    )

    backend = QwenSparseMultiStepDraftBackend.__new__(QwenSparseMultiStepDraftBackend)
    backend.topk, backend.speculative_num_steps = 1, 3
    bs, topk, steps = 4, 1, 3
    flat = torch.arange(bs * topk * steps, dtype=torch.int64)
    fb = SimpleNamespace(out_cache_loc=flat, batch_size=bs, seq_lens=torch.ones(bs))
    # Reference: the exact draft_forward expression chain.
    reference = flat.reshape(bs, topk, steps).permute(2, 0, 1).reshape(steps, -1)
    for step in range(steps):
        got = backend._step_out_cache_loc(fb, step)
        assert torch.equal(got, reference[step]), step
    # Steps must address disjoint slots -- the guarded regression is every
    # step landing on the first bs slots.
    step_slices = [backend._step_out_cache_loc(fb, i) for i in range(steps)]
    all_slots = torch.cat(step_slices)
    assert all_slots.unique().numel() == bs * topk * steps
    # Non-draft layouts pass through untouched instead of inventing slots.
    odd = SimpleNamespace(
        out_cache_loc=torch.arange(5), batch_size=bs, seq_lens=torch.ones(bs)
    )
    assert torch.equal(backend._step_out_cache_loc(odd, 1), odd.out_cache_loc)
    backend.speculative_num_steps = 1
    assert torch.equal(backend._step_out_cache_loc(fb, 0), flat)


@pytest.mark.parametrize("max_pages", [32, 129, 2048, 8193])
def test_qsa_graph_metadata_kernels_match_legacy_host_path(max_pages):
    """For decode rows and target-verify fan-out (boundary and non-boundary),
    replay kernels and the host refresh must build identical graph buffers."""
    from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata

    device = "cuda"
    ratio, full_page = 4, 64

    class _Pool:
        qsa_compress_ratio = ratio
        qsa_ring_size = 2 * ratio
        # compressed slots per full-KV page (page 64 tokens / ratio 4)
        qsa_compressed_page_size = full_page // ratio
        qsa_block_topk = 512

    def run_case(mode, bs, num_rows, seq_lens_list, extend_len, extend_lens=None):
        pool = _Pool()
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        # A page-aligned token table: request r's token i lives in full page
        # (r * max_pages + i // 64) at offset i % 64, mirroring the paged allocator.
        rows = torch.arange(8, dtype=torch.int32, device=device)[:, None]
        cols = torch.arange(max_pages * full_page, dtype=torch.int32, device=device)[
            None, :
        ]
        backend.req_to_token = (
            (rows * max_pages + cols // full_page) * full_page + cols % full_page
        ).contiguous()
        seq_lens = torch.tensor(seq_lens_list, dtype=torch.int32, device=device)
        req_pool_indices = torch.arange(bs, dtype=torch.int32, device=device)

        def make_metadata():
            indexer = QSAIndexerMetadata(
                sequence_lengths=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                token_to_batch_idx=torch.arange(
                    num_rows, dtype=torch.int32, device=device
                ),
                token_slot_table=torch.zeros(
                    (num_rows, 1), dtype=torch.int32, device=device
                ),
                out_cache_loc=torch.zeros(num_rows, dtype=torch.int64, device=device),
                token_to_kv_pool=routed(pool),
                compress_ratio=ratio,
                block_topk=512,
                req_pool_indices=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                is_cuda_graph=True,
                graph_write_locs=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                graph_compressed_page_table=torch.zeros(
                    (num_rows, max_pages), dtype=torch.int32, device=device
                ),
                graph_compressed_lengths=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                graph_prefix_lengths=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                decode_logical_positions=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                pending_ring_slots=torch.zeros(
                    num_rows, dtype=torch.int64, device=device
                ),
                graph_ring_group_locs=torch.zeros(
                    (num_rows, ratio), dtype=torch.int32, device=device
                ),
            )
            return qsa_backend_module.QwenSparseAttnMetadata(
                sequence_lengths=indexer.sequence_lengths,
                token_to_batch_idx=indexer.token_to_batch_idx,
                token_slot_table=indexer.token_slot_table,
                indexer_metadata=indexer,
                row_req_pool_indices=torch.zeros(
                    num_rows, dtype=torch.int32, device=device
                ),
                is_cuda_graph=True,
            )

        # Path 1: recorded kernels.
        kernel_metadata = make_metadata()
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=seq_lens,
            req_pool_indices=req_pool_indices,
            extend_lens=(
                None
                if extend_lens is None
                else torch.tensor(extend_lens, dtype=torch.int32, device=device)
            ),
            extend_len=extend_len,
            num_padding=0,
            metadata=kernel_metadata,
            req_to_token=backend.req_to_token,
            pool=pool,
        )
        # Path 2: legacy host refresh over the layout the kernels produced.
        host_metadata = make_metadata()
        host_metadata.sequence_lengths.copy_(kernel_metadata.sequence_lengths)
        host_metadata.row_req_pool_indices.copy_(kernel_metadata.row_req_pool_indices)
        backend._update_qsa_cuda_graph_metadata(
            host_metadata.indexer_metadata, host_metadata.row_req_pool_indices
        )
        for field in (
            "graph_write_locs",
            "graph_compressed_page_table",
            "graph_compressed_lengths",
            "decode_logical_positions",
            "pending_ring_slots",
            "graph_ring_group_locs",
        ):
            kernel_buf = getattr(kernel_metadata.indexer_metadata, field)
            host_buf = getattr(host_metadata.indexer_metadata, field)
            assert torch.equal(kernel_buf, host_buf), (mode, field)

    # Decode: lengths straddling boundaries (256 is a boundary, others not).
    run_case(mode=0, bs=4, num_rows=4, seq_lens_list=[255, 256, 257, 512], extend_len=0)
    # Target verify: 2 requests x 3 draft rows, one request crossing a boundary.
    run_case(mode=1, bs=2, num_rows=6, seq_lens_list=[254, 300], extend_len=3)
    # Draft extend: ragged per-request rows plus a dummy-tail row.
    run_case(
        mode=2,
        bs=2,
        num_rows=6,
        seq_lens_list=[256, 303],
        extend_len=0,
        extend_lens=[3, 2],
    )


def _qsa_expected_graph_layout(
    *, mode, bs, num_rows, seq_lens, req_pool, extend_lens, extend_len, num_padding
):
    """Independent host oracle for the graph row layout and padded dummy tail."""
    real_reqs = bs - num_padding
    row_lens, row_prefix, row_reqs = [], [], []
    for pid in range(bs):
        base = seq_lens[pid]
        if mode == 0:
            base = base if pid < real_reqs else 1
            row_lens.append(base)
            row_prefix.append(max(base - 1, 0))
            row_reqs.append(req_pool[pid] if pid < real_reqs else 0)
            continue
        eff = (
            (extend_len if pid < real_reqs else 0)
            if mode == 1
            else (extend_lens[pid] if pid < real_reqs else 0)
        )
        prefix, limit = (base, base + eff) if mode == 1 else (max(base - eff, 0), base)
        for j in range(eff):
            row_lens.append(min(prefix + 1 + j, limit))
            row_prefix.append(prefix)
            row_reqs.append(req_pool[pid])
    # Dummy tail: length 1, prefix 0, aliased to request slot 0 (never
    # allocated, so its pending-ring rows are the inert store dump).
    while len(row_lens) < num_rows:
        row_lens.append(1)
        row_prefix.append(0)
        row_reqs.append(0)
    return row_lens, row_prefix, row_reqs


@pytest.mark.parametrize("seq_offset", [0, 1, 3])
def test_qsa_graph_layout_covers_speculative_rows_and_padded_tail(seq_offset):
    """The layout kernel must rebuild speculative row fan-out and the padded dummy tail;
    the row-metadata kernel must derive compressed slots from those rows."""
    from sglang.srt.layers.attention.qsa.graph_metadata import launch_graph_metadata

    device = "cuda"
    ratio, full_page = 4, 64

    class _Pool:
        qsa_compress_ratio = ratio
        qsa_ring_size = 2 * ratio
        qsa_compressed_page_size = full_page // ratio
        qsa_block_topk = 512

    def run_case(mode, bs, num_rows, seq_lens, extend_lens, extend_len, num_padding):
        pool = _Pool()
        backend = QwenSparseAttnBackend.__new__(QwenSparseAttnBackend)
        rows = torch.arange(8, dtype=torch.int32, device=device)[:, None]
        cols = torch.arange(4096, dtype=torch.int32, device=device)[None, :]
        backend.req_to_token = (
            (rows * 64 + cols // full_page) * full_page + cols % full_page
        ).contiguous()
        req_pool = list(range(bs))
        max_pages = 64
        indexer = QSAIndexerMetadata(
            sequence_lengths=torch.zeros(num_rows, dtype=torch.int32, device=device),
            token_to_batch_idx=torch.arange(num_rows, dtype=torch.int32, device=device),
            token_slot_table=torch.zeros(
                (num_rows, 1), dtype=torch.int32, device=device
            ),
            out_cache_loc=torch.zeros(num_rows, dtype=torch.int64, device=device),
            token_to_kv_pool=routed(pool),
            compress_ratio=ratio,
            block_topk=512,
            req_pool_indices=torch.zeros(num_rows, dtype=torch.int32, device=device),
            is_cuda_graph=True,
            graph_write_locs=torch.zeros(num_rows, dtype=torch.int32, device=device),
            graph_compressed_page_table=torch.zeros(
                (num_rows, max_pages), dtype=torch.int32, device=device
            ),
            graph_compressed_lengths=torch.zeros(
                num_rows, dtype=torch.int32, device=device
            ),
            graph_prefix_lengths=torch.zeros(
                num_rows, dtype=torch.int32, device=device
            ),
            decode_logical_positions=torch.zeros(
                num_rows, dtype=torch.int32, device=device
            ),
            pending_ring_slots=torch.zeros(num_rows, dtype=torch.int64, device=device),
            graph_ring_group_locs=torch.zeros(
                (num_rows, ratio), dtype=torch.int32, device=device
            ),
        )
        metadata = qsa_backend_module.QwenSparseAttnMetadata(
            sequence_lengths=indexer.sequence_lengths,
            token_to_batch_idx=indexer.token_to_batch_idx,
            token_slot_table=indexer.token_slot_table,
            indexer_metadata=indexer,
            row_req_pool_indices=torch.zeros(
                num_rows, dtype=torch.int32, device=device
            ),
            is_cuda_graph=True,
        )
        launch_graph_metadata(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=torch.tensor(seq_lens, dtype=torch.int32, device=device),
            req_pool_indices=torch.tensor(req_pool, dtype=torch.int32, device=device),
            extend_lens=(
                None
                if extend_lens is None
                else torch.tensor(extend_lens, dtype=torch.int32, device=device)
            ),
            extend_len=extend_len,
            num_padding=num_padding,
            metadata=metadata,
            req_to_token=backend.req_to_token,
            pool=pool,
            seq_offset=seq_offset if mode == 0 else 0,
        )
        torch.cuda.synchronize()

        exp_lens, exp_prefix, exp_reqs = _qsa_expected_graph_layout(
            mode=mode,
            bs=bs,
            num_rows=num_rows,
            seq_lens=[x + seq_offset for x in seq_lens] if mode == 0 else seq_lens,
            req_pool=req_pool,
            extend_lens=extend_lens,
            extend_len=extend_len,
            num_padding=num_padding,
        )
        assert metadata.sequence_lengths.tolist() == exp_lens, (mode, "lengths")
        assert indexer.graph_prefix_lengths.tolist() == exp_prefix, (mode, "prefix")
        assert metadata.row_req_pool_indices.tolist() == exp_reqs, (mode, "req rows")

        r2t = backend.req_to_token.cpu()
        if mode == 1:
            # Grouped scoring reads the page table and the longest context from
            # the last row of each group. This must also hold for the dummy tail.
            pages = indexer.graph_compressed_page_table.reshape(
                -1, extend_len, max_pages
            )
            lengths = indexer.graph_compressed_lengths.reshape(-1, extend_len)
            assert torch.equal(pages, pages[:, -1:].expand_as(pages))
            assert torch.all(lengths[:, :-1] <= lengths[:, 1:])
            assert torch.count_nonzero(lengths[bs - num_padding :]) == 0

        for row, (length, req) in enumerate(zip(exp_lens, exp_reqs)):
            assert int(indexer.graph_compressed_lengths[row]) == length // ratio
            if length > 0 and length % ratio == 0:
                expect = int(r2t[req, length - 1]) // ratio
            else:
                expect = 0  # non-boundary rows keep the inert reserved slot
            assert int(indexer.graph_write_locs[row]) == expect, (row, length)

    # Target verify: uniform 4-token window, 2 padded request slots.
    run_case(
        mode=1,
        bs=6,
        num_rows=32,
        seq_lens=[254, 255, 256, 300, 7, 7],
        extend_lens=None,
        extend_len=4,
        num_padding=2,
    )
    # Draft extend: per-request extend lengths (accept-count dependent), padded.
    run_case(
        mode=2,
        bs=5,
        num_rows=24,
        seq_lens=[260, 512, 257, 9, 9],
        extend_lens=[3, 1, 4, 0, 0],
        extend_len=0,
        num_padding=2,
    )
    run_case(
        mode=0,
        bs=4,
        num_rows=4,
        seq_lens=[255, 1024, 4096, 4096],
        extend_lens=None,
        extend_len=0,
        num_padding=2,
    )
    # Decode with a padded tail (dummy rows alias request slot 0).
    run_case(
        mode=0,
        bs=4,
        num_rows=4,
        seq_lens=[256, 1024, 1025, 4080],
        extend_lens=None,
        extend_len=0,
        num_padding=0,
    )


@pytest.mark.parametrize("bs", [1, 3, 128])
@pytest.mark.parametrize("padding", [0, 1])
def test_qsa_draft_metadata_multi_step_graph(bs, padding):
    from types import SimpleNamespace

    from sglang.srt.layers.attention.qsa.graph_metadata import (
        launch_draft_graph_metadata,
        launch_graph_metadata,
        prepare_draft_graph_metadata,
    )

    pages, ratio, full_page = 129, 4, 64
    pool = SimpleNamespace(
        qsa_compress_ratio=ratio, qsa_ring_size=2 * ratio, qsa_compressed_page_size=16
    )
    table = torch.arange(
        (bs + 2) * pages * full_page, dtype=torch.int32, device="cuda"
    ).reshape(bs + 2, -1)
    seq = torch.full((bs,), 8190, dtype=torch.int64, device="cuda")
    reqs = torch.arange(1, bs + 1, dtype=torch.int32, device="cuda")

    def metadata():
        indexer = SimpleNamespace(
            graph_compressed_lengths=torch.empty(bs, dtype=torch.int32, device="cuda"),
            graph_write_locs=torch.empty(bs, dtype=torch.int32, device="cuda"),
            graph_compressed_page_table=torch.empty(
                (bs, pages), dtype=torch.int32, device="cuda"
            ),
            decode_logical_positions=torch.empty(bs, dtype=torch.int32, device="cuda"),
            pending_ring_slots=torch.empty(bs, dtype=torch.int64, device="cuda"),
            graph_ring_group_locs=torch.empty(
                (bs, ratio), dtype=torch.int32, device="cuda"
            ),
            graph_prefix_lengths=torch.empty(bs, dtype=torch.int32, device="cuda"),
            compress_ratio=ratio,
        )
        return SimpleNamespace(
            sequence_lengths=torch.empty(bs, dtype=torch.int32, device="cuda"),
            row_req_pool_indices=torch.empty(bs, dtype=torch.int32, device="cuda"),
            indexer_metadata=indexer,
        )

    outputs = [metadata() for _ in range(3)]
    references = [metadata() for _ in range(3)]
    args = prepare_draft_graph_metadata(outputs, table, pool)
    launch_draft_graph_metadata(args, seq, reqs, bs, padding)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        launch_draft_graph_metadata(args, seq, reqs, bs, padding)
    for replay in range(3):
        seq.add_(replay)
        reqs.copy_(reqs.roll(1))
        graph.replay()
        for step, (out, ref) in enumerate(zip(outputs, references)):
            launch_graph_metadata(
                mode=0,
                bs=bs,
                num_rows=bs,
                seq_lens=seq,
                req_pool_indices=reqs,
                extend_lens=None,
                extend_len=0,
                num_padding=padding,
                metadata=ref,
                req_to_token=table,
                pool=pool,
                seq_offset=step + 1,
            )
            torch.testing.assert_close(
                out.sequence_lengths, ref.sequence_lengths, rtol=0, atol=0
            )
            torch.testing.assert_close(
                out.row_req_pool_indices, ref.row_req_pool_indices, rtol=0, atol=0
            )
            for key, value in vars(out.indexer_metadata).items():
                if isinstance(value, torch.Tensor):
                    torch.testing.assert_close(
                        value, getattr(ref.indexer_metadata, key), rtol=0, atol=0
                    )


@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize(
    "dtype,output_dtype",
    [
        (torch.bfloat16, None),
        (torch.float8_e4m3fn, None),
        (torch.float8_e4m3fn, torch.bfloat16),
    ],
)
@pytest.mark.parametrize("head_dim,num_kv_heads,group_size", [(128, 2, 4), (256, 1, 6)])
@pytest.mark.parametrize(
    "query_lens,prefix_lens",
    [
        ([1, 7], [31, 19]),
        ([17, 33], [23, 0]),
        ([2049, 3], [7, 40]),
        ([3, 1, 2], [1018, 128, 128]),
        ([3, 1, 2], [253, 63, 62]),
        ([3, 1, 2], [254, 63, 62]),
        ([3, 1, 2], [8189, 2047, 2046]),
        ([3, 1, 2], [8190, 2047, 2046]),
    ],
)
def test_qsa_prefill_kv_packing(
    dtype,
    output_dtype,
    head_dim,
    num_kv_heads,
    group_size,
    query_lens,
    prefix_lens,
    strided,
):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(42)
    device = "cuda"
    lens = [q + p for q, p in zip(query_lens, prefix_lens)]
    request_ids = [3, 1, 0][: len(lens)]
    replay_ids = [2, 0, 3][: len(lens)]
    table_width = max(lens) + 11
    pool_size = 16 * table_width
    table = torch.randperm(pool_size, device=device).reshape(8, table_width * 2)[
        ::2, ::2
    ]
    if strided:
        table = table.to(torch.int32)
    req_indices = torch.tensor(request_ids, device=device, dtype=torch.int64)
    k = torch.randn(
        pool_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
    ).to(dtype)
    v = torch.randn_like(k.to(torch.bfloat16)).to(dtype)
    if strided:
        k_storage = torch.empty(
            pool_size, num_kv_heads, head_dim * 2, device=device, dtype=dtype
        )
        v_storage = torch.empty_like(k_storage)
        k = k_storage[..., ::2].copy_(k)
        v = v_storage[..., ::2].copy_(v)
    q = torch.randn(
        sum(query_lens),
        num_kv_heads * group_size,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    cu_q = torch.tensor([0, *accumulate(query_lens)], device=device, dtype=torch.int32)
    cu_k = torch.tensor([0, *accumulate(lens)], device=device, dtype=torch.int32)
    kv_lens = torch.tensor(lens, device=device, dtype=torch.int32)
    indices = torch.full((sum(query_lens), 32), -1, device=device, dtype=torch.int32)
    row = 0
    for count, prefix in zip(query_lens, prefix_lens):
        for offset in range(count):
            visible = prefix + offset + 1
            selected = torch.randperm(visible, device=device)[:32]
            indices[row, : selected.numel()] = selected
            row += 1

    def reference(request_ids):
        slots = torch.cat([table[request_ids[i], :n] for i, n in enumerate(lens)])
        return sparse_gqa_fwd_interface_triton_ck(
            q,
            k.index_select(0, slots).to(output_dtype or k.dtype),
            v.index_select(0, slots).to(output_dtype or v.dtype),
            indices,
            cu_q,
            cu_k,
            kv_lens,
            head_dim**-0.5,
        )

    def packed():
        packed_k, packed_v = pack_qsa_prefill_kv(
            k=k,
            v=v,
            req_to_token=table,
            req_indices=req_indices,
            cu_k=cu_k,
            total_k=sum(lens),
            max_k=max(lens),
            output_dtype=output_dtype,
        )
        if not torch.cuda.is_current_stream_capturing():
            slots = torch.cat([table[req_indices[i], :n] for i, n in enumerate(lens)])
            torch.testing.assert_close(
                packed_k.float(), k.index_select(0, slots).float(), rtol=0, atol=0
            )
            torch.testing.assert_close(
                packed_v.float(), v.index_select(0, slots).float(), rtol=0, atol=0
            )
        return packed_k, packed_v

    def attend(packed_k, packed_v):
        return sparse_gqa_fwd_interface_triton_ck(
            q,
            packed_k,
            packed_v,
            indices,
            cu_q,
            cu_k,
            kv_lens,
            head_dim**-0.5,
        )

    expected = reference(request_ids)
    actual = attend(*packed())
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = packed()
    req_indices.copy_(torch.tensor(replay_ids, device=device))
    expected = reference(replay_ids)
    graph.replay()
    torch.testing.assert_close(attend(*captured), expected, rtol=0, atol=0)


@pytest.mark.parametrize("two_entries_per_request", [False, True])
@pytest.mark.parametrize("strided", [False, True])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("head_dim,num_kv_heads,group_size", [(128, 2, 4), (256, 1, 6)])
@pytest.mark.parametrize(
    "query_lens,prefix_lens",
    [
        ([2, 7], [31, 19]),
        ([17, 33], [23, 0]),
        ([2049, 3], [7, 40]),
        ([3, 2, 2], [1018, 128, 128]),
        ([3, 2, 2], [253, 63, 62]),
        ([3, 2, 2], [254, 63, 62]),
        ([3, 2, 2], [8189, 2047, 2046]),
        ([3, 2, 2], [8190, 2047, 2046]),
    ],
)
def test_qsa_paged_prefill_matches_packed_context(
    dtype,
    head_dim,
    num_kv_heads,
    group_size,
    query_lens,
    prefix_lens,
    strided,
    two_entries_per_request,
):
    """Reading each selected token in place through the slot table is the
    packed-context kernel bit for bit: same entries, same values, same tile.
    Two entries per request is the prefill-CP geometry (zigzag prev blocks,
    then next blocks, over one slot-table row per request)."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(42)
    device = "cuda"
    lens = [q + p for q, p in zip(query_lens, prefix_lens)]
    request_ids = [3, 1, 0][: len(lens)]
    replay_ids = [2, 0, 3][: len(lens)]
    table_width = max(lens) + 11
    pool_size = 16 * table_width
    table = torch.randperm(pool_size, device=device).reshape(8, table_width * 2)[
        ::2, ::2
    ]
    if strided:
        table = table.to(torch.int32)
    k = torch.randn(
        pool_size, num_kv_heads, head_dim, device=device, dtype=torch.bfloat16
    ).to(dtype)
    v = torch.randn_like(k.to(torch.bfloat16)).to(dtype)
    if strided:
        k_storage = torch.empty(
            pool_size, num_kv_heads, head_dim * 2, device=device, dtype=dtype
        )
        v_storage = torch.empty_like(k_storage)
        k = k_storage[..., ::2].copy_(k)
        v = v_storage[..., ::2].copy_(v)

    # Entries: (request, first query offset, query count). Prefill CP lists every
    # request's first block, then every request's second block.
    if two_entries_per_request:
        halves = [count // 2 for count in query_lens]
        entries = [(i, 0, h) for i, h in enumerate(halves)] + [
            (i, h, count - h) for i, (h, count) in enumerate(zip(halves, query_lens))
        ]
    else:
        entries = [(i, 0, count) for i, count in enumerate(query_lens)]
    entry_rows = [count for _, _, count in entries]
    total_q = sum(entry_rows)
    q = torch.randn(
        total_q,
        num_kv_heads * group_size,
        head_dim,
        device=device,
        dtype=torch.bfloat16,
    )
    cu_q = torch.tensor([0, *accumulate(entry_rows)], device=device, dtype=torch.int32)
    kv_lens = torch.tensor(
        [prefix_lens[i] + first + count for i, first, count in entries],
        device=device,
        dtype=torch.int32,
    )
    indices = torch.full((total_q, 32), -1, device=device, dtype=torch.int32)
    row = 0
    for i, first, count in entries:
        for offset in range(first, first + count):
            visible = prefix_lens[i] + offset + 1
            selected = torch.randperm(visible, device=device)[:32]
            indices[row, : selected.numel()] = selected
            row += 1
    request_base = [0, *accumulate(lens)][:-1]
    cu_k = torch.tensor(
        [request_base[i] for i, _, _ in entries], device=device, dtype=torch.int32
    )

    def packed_reference(ids):
        # Keep the pool dtype: both kernels then convert FP8 in registers alike.
        slots = torch.cat([table[ids[i], :n] for i, n in enumerate(lens)])
        return sparse_gqa_fwd_interface_triton_ck(
            q,
            k.index_select(0, slots),
            v.index_select(0, slots),
            indices,
            cu_q,
            cu_k,
            kv_lens,
            head_dim**-0.5,
        )

    slot_table = table[torch.tensor(request_ids, device=device)]

    def paged():
        return sparse_gqa_paged_prefill_triton(
            q,
            k,
            v,
            slot_table,
            indices,
            cu_q,
            kv_lens,
            head_dim**-0.5,
            max_q=max(entry_rows),
        )

    torch.testing.assert_close(paged(), packed_reference(request_ids), rtol=0, atol=0)
    # No host sync: the launch replays from a graph with the table updated in place.
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        captured = paged()
    slot_table.copy_(table[torch.tensor(replay_ids, device=device)])
    graph.replay()
    torch.testing.assert_close(captured, packed_reference(replay_ids), rtol=0, atol=0)


def _qsa_prefix_case(cache_dtype, prefix_lens, extend_lens, *, heads=(4, 2), dim=64):
    """A pool holding each request's cached prefix, random request slots, and
    the new tokens' full-precision K/V (rounded to the cache on store)."""
    device = "cuda"
    num_q_heads, num_kv_heads = heads
    seq_lens = [p + e for p, e in zip(prefix_lens, extend_lens)]
    req_indices = [5, 2][: len(seq_lens)]
    num_slots = 4 * sum(seq_lens) + 64
    k_cache = torch.full(
        (num_slots, num_kv_heads, dim), float("nan"), device=device
    ).to(cache_dtype)
    v_cache = torch.full_like(k_cache, float("nan"))
    req_to_token = torch.zeros(8, max(seq_lens) + 9, dtype=torch.int32, device=device)
    slots = torch.randperm(num_slots - 1, device=device)[: sum(seq_lens)] + 1
    keys = torch.randn(sum(seq_lens), num_kv_heads, dim, device=device)
    values = torch.randn_like(keys)
    out_cache_loc, new_k, new_v, offset = [], [], [], 0
    for i, (length, prefix) in enumerate(zip(seq_lens, prefix_lens)):
        request = slots[offset : offset + length]
        req_to_token[req_indices[i], :length] = request.to(torch.int32)
        k_cache[request[:prefix]] = keys[offset : offset + prefix].to(cache_dtype)
        v_cache[request[:prefix]] = values[offset : offset + prefix].to(cache_dtype)
        out_cache_loc.append(request[prefix:])
        new_k.append(keys[offset + prefix : offset + length].to(torch.bfloat16))
        new_v.append(values[offset + prefix : offset + length].to(torch.bfloat16))
        offset += length

    def store(layer, loc, k, v):
        k_cache[loc.long()] = k.reshape(-1, num_kv_heads, dim).to(cache_dtype)
        v_cache[loc.long()] = v.reshape(-1, num_kv_heads, dim).to(cache_dtype)

    pool = SimpleNamespace(
        set_kv_buffer=store,
        get_key_buffer=lambda layer_id: k_cache,
        get_value_buffer=lambda layer_id: v_cache,
    )
    backend = QwenSparseAttnBackend()
    backend.token_to_kv_pool = routed(pool)
    backend.req_to_token_pool = SimpleNamespace(req_to_token=req_to_token)
    rows = torch.tensor(req_indices, device=device)
    backend.forward_metadata = SimpleNamespace(
        token_slot_table=req_to_token[rows, : max(seq_lens)],
        sequence_lengths=torch.tensor(seq_lens, dtype=torch.int32, device=device),
    )
    layer = SimpleNamespace(
        layer_id=0,
        tp_q_head_num=num_q_heads,
        tp_k_head_num=num_kv_heads,
        tp_v_head_num=num_kv_heads,
        head_dim=dim,
        qk_head_dim=dim,
        v_head_dim=dim,
        scaling=dim**-0.5,
    )
    return SimpleNamespace(
        backend=backend,
        layer=layer,
        seq_lens=seq_lens,
        req_indices=req_indices,
        out_cache_loc=torch.cat(out_cache_loc),
        new_k=torch.cat(new_k),
        new_v=torch.cat(new_v),
        k_cache=k_cache,
        v_cache=v_cache,
        req_to_token=req_to_token,
    )


def _qsa_selection(positions, width=48):
    """Per row, up to ``width`` distinct causal positions, -1 padded at the end."""
    rows = []
    for position in positions.tolist():
        chosen = torch.randperm(position + 1)[:width].sort().values
        rows.append(
            torch.cat([chosen, torch.full((width - chosen.numel(),), -1)]).int()
        )
    return torch.stack(rows).cuda()


def _qsa_float_reference(case, q, indices, row_requests):
    """Attention over each row's selected tokens as stored in the pool."""
    scale = case.layer.scaling
    group = q.shape[1] // case.k_cache.shape[1]
    out = torch.empty(q.shape, dtype=torch.float64, device=q.device)
    for row, request in enumerate(row_requests):
        selected = indices[row][indices[row] >= 0].long()
        slots = case.req_to_token[case.req_indices[request], selected].long()
        keys = case.k_cache[slots].double().repeat_interleave(group, dim=1)
        values = case.v_cache[slots].double().repeat_interleave(group, dim=1)
        scores = torch.einsum("hd,nhd->hn", q[row].double(), keys) * scale
        out[row] = torch.einsum("hn,nhd->hd", scores.softmax(-1), values)
    return out


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("prefix_lens", [(200, 75), (0, 75)])
@pytest.mark.parametrize("use_metadata_slot_table", [True, False])
def test_qsa_extend_reads_cached_prefix_in_place(
    monkeypatch, cache_dtype, prefix_lens, use_metadata_slot_table
):
    """Non-CP extend with a cached prefix reads selected tokens straight from
    the paged KV pool without packing the whole context; with bf16 K/V it
    matches the packed fallback bit for bit."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(11)
    extend_lens = [40, 27]
    case = _qsa_prefix_case(cache_dtype, list(prefix_lens), extend_lens)
    if not use_metadata_slot_table:
        case.backend.forward_metadata = None
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        token_to_kv_pool=case.backend.token_to_kv_pool,
        seq_lens_cpu=case.seq_lens,
        extend_seq_lens=torch.tensor(extend_lens, dtype=torch.int32, device="cuda"),
        extend_seq_lens_cpu=extend_lens,
        req_pool_indices=torch.tensor(
            case.req_indices, dtype=torch.int32, device="cuda"
        ),
        out_cache_loc=case.out_cache_loc,
    )
    positions = torch.cat(
        [torch.arange(p, p + e) for p, e in zip(prefix_lens, extend_lens)]
    )
    requests = torch.repeat_interleave(
        torch.arange(len(extend_lens)), torch.tensor(extend_lens)
    ).tolist()
    q = torch.randn(sum(extend_lens), 4, 64, device="cuda", dtype=torch.bfloat16)
    indices = _qsa_selection(positions)

    paged_spy = Mock(wraps=qsa_backend_module.sparse_gqa_paged_prefill_triton)
    pack_spy = Mock(wraps=qsa_backend_module.pack_qsa_prefill_kv)
    monkeypatch.setattr(
        qsa_backend_module, "sparse_gqa_paged_prefill_triton", paged_spy
    )
    monkeypatch.setattr(qsa_backend_module, "pack_qsa_prefill_kv", pack_spy)

    actual = case.backend.forward_extend(
        q.flatten(1),
        case.new_k.flatten(1),
        case.new_v.flatten(1),
        case.layer,
        batch,
        save_kv_cache=True,
        topk_indices=indices,
    )
    paged_spy.assert_called_once()
    pack_spy.assert_not_called()

    expected = _qsa_float_reference(case, q, indices, requests)
    torch.testing.assert_close(
        actual.double(), expected.flatten(1), rtol=2e-2, atol=2e-2
    )
    if cache_dtype == torch.bfloat16:
        # Pool already holds the current chunk; save_kv_cache=False runs the
        # packed fallback on identical K/V values and must agree bit for bit.
        packed_out = case.backend.forward_extend(
            q.flatten(1),
            case.new_k.flatten(1),
            case.new_v.flatten(1),
            case.layer,
            batch,
            save_kv_cache=False,
            topk_indices=indices,
        )
        pack_spy.assert_called_once()
        torch.testing.assert_close(packed_out, actual, rtol=0, atol=0)


@pytest.mark.parametrize("cache_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("rank", [0, 1])
@pytest.mark.parametrize("prefix_lens", [(200, 75), (0, 75)])
@pytest.mark.parametrize("prefetch", [False, True])
def test_qsa_cp_extend_reads_cached_prefix_in_place(
    monkeypatch, cache_dtype, rank, prefix_lens, prefetch
):
    """Prefill CP with a cached prefix attends this rank's zigzag rows straight
    off the pool (the gathered new tokens are stored first); with bf16 K/V it
    matches the per-request pack it replaces bit for bit."""
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    from sglang.srt.layers.cp import base as cp_base
    from sglang.srt.layers.cp import zigzag

    torch.manual_seed(5 + rank)
    extend_lens = [40, 27]
    case = _qsa_prefix_case(cache_dtype, list(prefix_lens), extend_lens)
    monkeypatch.setattr(
        cp_base, "get_parallel", lambda: SimpleNamespace(attn_cp_rank=rank)
    )
    monkeypatch.setattr(zigzag, "get_device", lambda: SimpleNamespace(device="cuda"))
    strategy = zigzag.ZigzagCPStrategy(cp_size=2)
    meta = strategy.build_metadata(sum(extend_lens), case.seq_lens, extend_lens)
    monkeypatch.setattr(qsa_backend_module, "get_cp_strategy", lambda: strategy)
    batch = SimpleNamespace(
        attn_cp_metadata=meta,
        seq_lens_cpu=case.seq_lens,
        extend_seq_lens_cpu=extend_lens,
        req_pool_indices=torch.tensor(case.req_indices, device="cuda"),
        out_cache_loc=case.out_cache_loc,
    )
    num_local = meta.total_q_prev_tokens + meta.total_q_next_tokens
    local_rows = strategy.shard_hidden_states(
        torch.arange(sum(extend_lens), device="cuda"), batch
    )[:num_local]
    positions = torch.cat(
        [torch.arange(p, p + e) for p, e in zip(prefix_lens, extend_lens)]
    ).cuda()[local_rows]
    requests = torch.repeat_interleave(
        torch.arange(len(extend_lens)), torch.tensor(extend_lens)
    ).cuda()[local_rows]
    full_kv = torch.cat([case.new_k.flatten(1), case.new_v.flatten(1)], dim=-1)
    monkeypatch.setattr(
        qsa_backend_module,
        "cp_materialize_global_token_order",
        lambda local, forward_batch: full_kv,
    )
    q = torch.randn(num_local, 4, 64, device="cuda", dtype=torch.bfloat16)
    indices = _qsa_selection(positions.cpu())
    local_k = case.new_k[local_rows]
    local_v = case.new_v[local_rows]

    side_stream = qsa_backend_module.get_stream("qsa_cp_kv")
    release_waits = []
    wait_stream = torch.cuda.Stream.wait_stream

    def track_wait(stream, other):
        if stream == side_stream:
            release_waits.append(other)
        return wait_stream(stream, other)

    monkeypatch.setattr(torch.cuda.Stream, "wait_stream", track_wait)

    def run(save_kv_cache):
        if prefetch:
            case.backend.prefetch_cp_kv(
                case.layer, local_k.flatten(1), local_v.flatten(1), batch
            )
        release_waits.clear()
        output = QwenSparseAttnBackend._forward_extend_cp(
            case.backend,
            q.flatten(1),
            local_k.flatten(1),
            local_v.flatten(1),
            case.layer,
            batch,
            indices,
            save_kv_cache,
        )
        assert case.backend._cp_kv_pending is None
        assert release_waits == ([torch.cuda.current_stream()] if prefetch else [])
        return output

    actual = run(save_kv_cache=True)
    expected = _qsa_float_reference(case, q, indices, requests.tolist())
    torch.testing.assert_close(
        actual.double(), expected.flatten(1), rtol=2e-2, atol=2e-2
    )
    if cache_dtype == torch.bfloat16:
        # The pack path (still taken when the new K/V is not stored) reads the
        # same values; the pool already holds this forward's tokens.
        torch.testing.assert_close(run(save_kv_cache=False), actual, rtol=0, atol=0)


@pytest.mark.parametrize("head_dim", [128, 256])
@pytest.mark.parametrize("heads", [1, 3, 6, 12])
def test_qsa_large_fp8_prefill_float_reference(head_dim, heads):
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(19)
    rows, prefix, topk = 2053, 64, 64
    q = torch.randn(rows, heads, head_dim, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(rows + prefix, 1, head_dim, device="cuda", dtype=torch.bfloat16).to(
        torch.float8_e4m3fn
    )
    v = torch.randn_like(k.to(torch.bfloat16)).to(k.dtype)
    visible = torch.arange(rows, device="cuda") + prefix + 1
    indices = (
        torch.arange(topk, device="cuda")[None, :]
        + torch.arange(rows, device="cuda")[:, None] * 7
    ) % visible[:, None]
    indices = indices.to(torch.int32)
    cu_q = torch.tensor([0, rows], device="cuda", dtype=torch.int32)
    cu_k = torch.tensor([0, rows + prefix], device="cuda", dtype=torch.int32)
    lengths = cu_k[1:]
    actual = sparse_gqa_fwd_interface_triton_ck(
        q, k, v, indices, cu_q, cu_k, lengths, head_dim**-0.5
    )
    for row in [0, 17, rows // 2, rows - 1]:
        keys = k.index_select(0, indices[row].long()).squeeze(1).double()
        values = v.index_select(0, indices[row].long()).squeeze(1).double()
        expected = (
            torch.softmax(q[row].double() @ keys.T * head_dim**-0.5, dim=-1) @ values
        )
        torch.testing.assert_close(actual[row].double(), expected, rtol=2e-2, atol=2e-2)


def test_qsa_paged_fp8_prefill_matches_gathered_without_sync():
    if not torch.cuda.is_available() or torch.cuda.get_device_capability() < (8, 9):
        pytest.skip("FP8-capable CUDA GPU required")
    torch.manual_seed(23)
    dev, i32, bf16 = torch.device("cuda"), torch.int32, torch.bfloat16
    pls, els = [128, 0, 64], [513, 1025, 257]
    sls = [p + e for p, e in zip(pls, els)]
    max_seq, max_q, sc, tot = max(sls), max(els), 128**-0.5, sum(sls) + 64
    perm = torch.randperm(tot, device=dev, dtype=i32)
    st = torch.zeros(len(sls), max_seq, device=dev, dtype=i32)
    off = 0
    for i, sl in enumerate(sls):
        st[i, :sl] = perm[off : off + sl]
        off += sl
    kp = torch.randn(tot, 1, 128, device=dev, dtype=bf16).to(torch.float8_e4m3fn)
    vp = torch.randn(tot, 1, 128, device=dev, dtype=bf16).to(torch.float8_e4m3fn)
    q = torch.randn(sum(els), 6, 128, device=dev, dtype=bf16)
    ar = lambda n: torch.arange(n, device=dev)  # noqa: E731
    idx = torch.cat(
        [
            ((ar(64)[None, :] + ar(e)[:, None] * 5) % (ar(e) + p + 1)[:, None]).to(i32)
            for p, e in zip(pls, els)
        ]
    )
    cu_q = torch.tensor([0, *accumulate(els)], device=dev, dtype=i32)
    sl_t = torch.tensor(sls, device=dev, dtype=i32)

    def run_paged():
        return sparse_gqa_paged_prefill_triton(
            q, kp, vp, st, idx, cu_q, sl_t, sc, max_q=max_q
        )

    run_paged()
    torch.cuda.synchronize()
    torch.cuda.set_sync_debug_mode("error")
    try:
        paged_out = run_paged()
    finally:
        torch.cuda.set_sync_debug_mode("default")

    gk = torch.cat([kp.index_select(0, st[i, :s].long()) for i, s in enumerate(sls)])
    gv = torch.cat([vp.index_select(0, st[i, :s].long()) for i, s in enumerate(sls)])
    cu_k = torch.tensor([0, *accumulate(sls)], device=dev, dtype=i32)
    ref = sparse_gqa_fwd_interface_triton_ck(
        q, gk, gv, idx, cu_q, cu_k, sl_t, sc, max_q=max_q
    )
    torch.testing.assert_close(paged_out, ref, rtol=1e-2, atol=1e-2)


def test_qsa_prefill_config_preserves_h200_bf16_and_uses_sm100_fp8_stages(monkeypatch):
    from sglang.srt.layers.attention.qsa import sparse_attn as sa

    sa._prefill_config_table.cache_clear()
    try:
        monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(torch.version, "hip", None)
        specs = (
            ("NVIDIA H200", (9, 0), ((96, 0, (32, 4, 2)), (2048, 1, (16, 1, 2)))),
            (
                "NVIDIA B300",
                (10, 3),
                ((96, 0, (64, 4, 2)), (2048, 0, (16, 1, 2)), (2048, 1, (16, 1, 3))),
            ),
        )
        for name, cc, checks in specs:
            monkeypatch.setattr(torch.cuda, "get_device_name", lambda _, n=name: n)
            monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _, c=cc: c)
            sa._prefill_config_table.cache_clear()
            for q_len, fp8, exp in checks:
                assert sa._get_best_config(q_len, is_fp8=bool(fp8)) == exp
    finally:
        sa._prefill_config_table.cache_clear()


def test_qsa_mixed_chunk_unaligned_prefix_ring_slots():
    runner, pool, req_pool = _make_qsa_runner_and_pool()
    be = QwenSparseAttnBackend(runner)
    i32 = lambda v: torch.tensor(v, dtype=torch.int32)  # noqa: E731
    fb = SimpleNamespace(
        token_to_kv_pool=routed(pool),
        req_to_token_pool=req_pool,
        req_pool_indices=i32([1, 2]),
        seq_lens=i32([8, 12]),
        seq_lens_cpu=i32([8, 12]),
        forward_mode=ForwardMode.MIXED,
        extend_seq_lens=i32([1, 8]),
        extend_seq_lens_cpu=[1, 8],
        extend_prefix_lens=i32([7, 4]),
        extend_prefix_lens_cpu=[7, 4],
        positions=torch.tensor([7, 4, 5, 6, 7, 8, 9, 10, 11]),
        mrope_positions=None,
        input_ids=torch.zeros(9, dtype=torch.int32),
        out_cache_loc=torch.arange(9, dtype=torch.int32),
        _original_forward_mode=None,
    )
    be.init_forward_metadata(fb)
    m = be.forward_metadata.indexer_metadata
    exp_slot = int(req_pool.req_to_token[1, 7].item()) // COMPRESS_RATIO
    ring = pool.qsa_ring_size
    assert m.mixed_ring_write_locs.tolist() == [exp_slot, 0]
    assert m.mixed_ring_group_locs[0].tolist() == [
        ring + (p % ring) for p in range(4, 8)
    ]
    assert int(m.pending_ring_slots[0].item()) == ring + (7 % ring)
    assert m.prefill_row_starts is not None and m.prefill_row_lengths is not None


def test_qsa_expand_block_indices_out_zero_copy():
    if not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(31)
    dev, i32, rows, btopk, ttopk = torch.device("cuda"), torch.int32, 16, 8, 32
    pos = torch.randint(4, 128, (rows,), dtype=i32, device=dev)
    sls = pos + 4
    bi = torch.full((rows, btopk), -1, dtype=i32, device=dev)
    for r in range(rows):
        k = min(btopk, int(sls[r]) // COMPRESS_RATIO)
        bi[r, :k] = torch.arange(k, dtype=i32, device=dev)
    width = ttopk + COMPRESS_RATIO - 1
    bridge = torch.full((rows + 4, width), 99, dtype=i32, device=dev)
    out = triton_expand_qsa_block_indices(
        bi, pos, sls, COMPRESS_RATIO, ttopk, out=bridge[:rows]
    )
    assert out.data_ptr() == bridge.data_ptr()
    ref = torch_expand_qsa_block_indices(
        bi.cpu(), pos.cpu(), sls.cpu(), COMPRESS_RATIO, ttopk
    )
    assert torch.equal(out.cpu(), ref) and torch.all(bridge[rows:] == 99)
    ov = torch.empty((1, width), dtype=i32, device=dev).expand(rows, -1)
    with pytest.raises(ValueError, match="invalid expand_qsa_block_indices out buffer"):
        triton_expand_qsa_block_indices(bi, pos, sls, COMPRESS_RATIO, ttopk, out=ov)


def test_qsa_rejects_hnd_kv_cache_early_and_in_paged_prefill(monkeypatch):
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        prewarm_qsa_prefill_kernels,
    )

    ns, i32, bf16 = SimpleNamespace, torch.int32, torch.bfloat16
    q, k4, idx = (
        torch.zeros((2, 4, 32), dtype=bf16),
        torch.zeros((4, 1, 16, 32), dtype=bf16),
        torch.zeros((2, 8), dtype=i32),
    )
    with pytest.raises(ValueError, match="3D NHD KV cache"):
        sparse_gqa_paged_prefill_triton(
            q,
            k4,
            k4,
            torch.zeros((1, 16), dtype=i32),
            idx,
            torch.tensor([0, 2], dtype=i32),
            torch.tensor([2], dtype=i32),
            1.0,
            max_q=2,
        )

    def mk_pool(lay, **kw):
        return ns(full_kv_pool=ns(use_hnd=False, kv_cache_layout=lay), **kw)

    vec5d = mk_pool("vectorized_5d", qsa_token_topk=64)
    bad = [
        (ns(full_kv_pool=ns(use_hnd=True)), "HND"),
        (ns(kv_cache_layout="hnd"), "HND"),
        (vec5d, "vectorized_5d"),
        (
            mk_pool("page_major_layer_major", qsa_token_topk=64),
            "page_major_layer_major",
        ),
    ]
    for p, pat in bad:
        with pytest.raises(ValueError, match=pat):
            QwenSparseAttnBackend(ns(token_to_kv_pool=p))
        b = QwenSparseAttnBackend()
        with pytest.raises(ValueError, match=pat):
            b.token_to_kv_pool = p
        assert b.token_to_kv_pool is None

    lr = ns(token_to_kv_pool=None)
    lb = QwenSparseAttnBackend(lr)
    lr.token_to_kv_pool = vec5d
    with pytest.raises(ValueError, match="vectorized_5d"):
        lb._capture_cuda_graph_metadata(
            bs=1,
            num_tokens=1,
            req_pool_indices=torch.zeros(1, dtype=i32),
            seq_lens=torch.ones(1, dtype=i32),
            forward_mode=ForwardMode.DECODE,
            spec_info=None,
        )
    pb = QwenSparseAttnBackend()
    pb._token_to_kv_pool = vec5d
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    for b in (None, ns(resolve=lambda _m: object())):
        prewarm_qsa_prefill_kernels(attn_backend=b, model=torch.nn.Module())
    with pytest.raises(ValueError, match="vectorized_5d"):
        prewarm_qsa_prefill_kernels(attn_backend=ns(resolve=lambda _m: pb), model=None)

    orig, calls = qsa_backend_module._require_supported_kv_pool_layout, []
    monkeypatch.setattr(
        qsa_backend_module,
        "_require_supported_kv_pool_layout",
        lambda p: (calls.append(p), orig(p))[1],
    )
    nhd, pm = mk_pool("nhd"), mk_pool("page_major")
    eg = QwenSparseAttnBackend(ns(token_to_kv_pool=nhd))
    eg.init_forward_metadata(ns(forward_mode=ForwardMode.IDLE))
    monkeypatch.setattr(eg, "_forward_extend_cp", lambda *_a, **_k: q)
    monkeypatch.setattr(eg, "_forward_paged_attention", lambda *_a, **_k: q)
    monkeypatch.setattr(qsa_backend_module, "is_cp_active", lambda _fb: True)
    fb, ly = (
        ns(forward_mode=ForwardMode.EXTEND, attn_cp_metadata=ns()),
        ns(layer_id=0, tp_q_head_num=4, head_dim=32),
    )
    for _ in range(3):
        eg.forward_extend(q, k4, k4, ly, fb, save_kv_cache=False, topk_indices=idx)
        eg.forward_decode(q, k4, k4, ly, fb, save_kv_cache=False, topk_indices=idx)
    assert calls == [nhd]
    eg.token_to_kv_pool = pm
    assert calls == [nhd, pm]


def test_qsa_prewarm_uses_two_slot_scratch_without_dequantizing_fp4_pool(monkeypatch):
    from sglang.srt.layers.attention.qsa import sparse_attn as sa
    from sglang.srt.layers.attention.qwen_sparse_attn_backend import (
        prewarm_qsa_prefill_kernels,
    )
    from sglang.srt.layers.radix_attention import RadixAttention

    ns, bf16 = SimpleNamespace, torch.bfloat16

    def _no_read(_lid):
        raise AssertionError("prewarm must not call layer_router.read()")

    qm = ns(
        needs_plain_kv_dequant_read=lambda: True, plain_attention_kv_dtype=lambda: None
    )
    pool = ns(
        full_kv_pool=ns(
            use_hnd=False,
            kv_cache_layout="nhd",
            is_quantized_kv_cache=True,
            dtype=torch.uint8,
            quant_method=qm,
        ),
        layer_router=ns(layer_ids=lambda: (0,), read=_no_read),
        qsa_token_topk=64,
        qsa_compress_ratio=4,
        qsa_compressed_dtype=bf16,
    )
    fa = RadixAttention(
        num_heads=6,
        head_dim=256,
        scaling=256**-0.5,
        num_kv_heads=1,
        layer_id=0,
    )
    req_to_token = torch.zeros((2, 64), dtype=torch.int32)
    be = QwenSparseAttnBackend(
        ns(
            device=torch.device("cpu"),
            token_to_kv_pool=pool,
            req_to_token_pool=ns(req_to_token=req_to_token),
        )
    )
    be.dtype = torch.float16

    cap = []
    sa._prefill_config_table.cache_clear()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "NVIDIA B300")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (10, 3))
    monkeypatch.setattr(
        qsa_backend_module, "sparse_gqa_fwd_interface_triton", lambda q, *_a, **_k: q
    )
    monkeypatch.setattr(
        qsa_backend_module,
        "sparse_gqa_paged_prefill_triton",
        lambda q, kc, vc, *_a, **_k: (
            cap.append((q.dtype, tuple(kc.shape), kc.dtype, tuple(vc.shape), vc.dtype))
            or q
        ),
    )
    try:
        prewarm_qsa_prefill_kernels(attn_backend=be, model=torch.nn.ModuleList([fa]))
    finally:
        sa._prefill_config_table.cache_clear()
    exp = (torch.float16, (2, 1, 256), bf16, (2, 1, 256), bf16)
    assert cap and all(x == exp for x in cap)


def test_qsa_triton_empty_rows_and_all_masked_tiles_are_finite():
    if not torch.cuda.is_available():
        pytest.skip("CUDA GPU required")
    torch.manual_seed(101)
    device = torch.device("cuda")
    dtype = torch.bfloat16
    num_q_heads, num_kv_heads, head_dim, topk = 16, 2, 256, 64
    scale = head_dim**-0.5

    q = torch.randn(3, num_q_heads, head_dim, dtype=dtype, device=device)
    k = torch.randn(192, num_kv_heads, head_dim, dtype=dtype, device=device)
    v = torch.randn(192, num_kv_heads, head_dim, dtype=dtype, device=device)

    # Row 0: normal valid prefix; Row 1: kv_len == 0 (empty/padding row);
    # Row 2: kv_len > 0 with leading all-(-1) tile followed by valid tokens in [32, 40).
    indices = torch.full((3, topk), -1, dtype=torch.int32, device=device)
    indices[0, :12] = torch.arange(12, dtype=torch.int32, device=device)
    indices[2, 32:40] = torch.arange(8, dtype=torch.int32, device=device)
    cu_q = torch.tensor([0, 1, 2, 3], dtype=torch.int32, device=device)
    cu_k = torch.tensor([0, 64, 64, 128], dtype=torch.int32, device=device)
    kv_lens = torch.tensor([12, 0, 64], dtype=torch.int32, device=device)

    out_decode = sparse_gqa_packed_decode_triton(
        q, k, v, indices, cu_q, cu_k, kv_lens, scale
    )
    assert torch.isfinite(out_decode).all()
    assert torch.equal(out_decode[1], torch.zeros_like(out_decode[1]))

    # Compare row 2 (leading all-(-1) tile) against exact FP64 reference over valid tokens [0..8).
    group_size = num_q_heads // num_kv_heads
    for g in range(num_kv_heads):
        q_g = q[2, g * group_size : (g + 1) * group_size].double()
        k_g = k[64 : 64 + 8, g].double()
        v_g = v[64 : 64 + 8, g].double()
        ref_g = torch.softmax(q_g @ k_g.T * scale, dim=-1) @ v_g
        torch.testing.assert_close(
            out_decode[2, g * group_size : (g + 1) * group_size].double(),
            ref_g,
            rtol=2e-2,
            atol=2e-2,
        )

    # All-(-1) row with kv_len > 0 in both chunk-prefill and prefill kernels must emit exact zeros.
    indices_all_neg = torch.full((2, topk), -1, dtype=torch.int32, device=device)
    indices_all_neg[0, :8] = torch.arange(8, dtype=torch.int32, device=device)
    out_ck = sparse_gqa_fwd_interface_triton_ck(
        q[:2],
        k[:64],
        v[:64],
        indices_all_neg,
        torch.tensor([0, 1, 2], dtype=torch.int32, device=device),
        torch.tensor([0, 32, 64], dtype=torch.int32, device=device),
        torch.tensor([8, 8], dtype=torch.int32, device=device),
        scale,
    )
    assert torch.isfinite(out_ck).all()
    assert torch.equal(out_ck[1], torch.zeros_like(out_ck[1]))

    indices_pf = torch.full((2, topk), -1, dtype=torch.int32, device=device)
    indices_pf[0, 0] = 0
    out_pf = sparse_gqa_fwd_interface_triton(
        q[:2],
        k[:2],
        v[:2],
        2,
        indices_pf,
        torch.tensor([0, 2], dtype=torch.int32, device=device),
        scale,
    )
    assert torch.isfinite(out_pf).all()
    assert torch.equal(out_pf[1], torch.zeros_like(out_pf[1]))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
