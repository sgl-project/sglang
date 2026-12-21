"""gfx942 DSA prefill indexer logits: AITER's FlyDSL fp8_mqa_logits, built at load
for the k-pool indexer and for the dense one of GLM-5.x, against the Triton kernel
it replaces."""

import contextlib
import sys
from types import SimpleNamespace
from unittest import mock

import pytest
import torch

from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.srt.layers.attention.dsa import dsa_indexer, dsa_indexer_kpool
from sglang.srt.layers.attention.dsa.dsa_indexer import Indexer
from sglang.srt.layers.attention.dsa.dsa_indexer_hip import FlyDSLLogitsInputs
from sglang.srt.layers.attention.dsa.dsa_indexer_kpool import IndexerKPool
from sglang.srt.model_executor.forward_context import ForwardContext, forward_context
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.utils import is_gfx942_supported
from sglang.srt.utils.aiter import use_aiter_gfx942
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import published_topology

# backend-specific: the gfx942 (MI300X) build of AITER's FlyDSL fp8_mqa_logits.
register_amd_ci(est_time=40, stage="base-b", runner_config="1-gpu-small-amd")

HEADS, HEAD_DIM, TOPK = 32, 128, 2048
HIDDEN, Q_LORA = 4096, 1024
FN = torch.float8_e4m3fn
PAGE = 64  # index keys of a pool page

pytestmark = pytest.mark.skipif(not is_gfx942_supported(), reason="gfx942 kernel")


def _eager(method):
    return getattr(method, "_torchdynamo_orig_callable", method)


def _skip_without_flydsl_logits() -> None:
    """Skip, saying why, where the installed AITER has no FlyDSL fp8_mqa_logits to
    import: the indexer keeps Triton there by design and builds nothing at load."""
    try:
        from aiter.ops.flydsl import flydsl_fp8_mqa_logits  # noqa: F401
    except ImportError as error:
        pytest.skip(f"the installed AITER provides no FlyDSL fp8_mqa_logits: {error}")


def _indexer_kwargs() -> dict:
    return dict(
        hidden_size=HIDDEN,
        index_n_heads=HEADS,
        index_head_dim=HEAD_DIM,
        index_topk=TOPK,
        q_lora_rank=Q_LORA,
        max_position_embeddings=4096,
        rope_theta=10000.0,
        layer_id=0,
        scale_fmt="ue8m0",
    )


def _queries_and_weights(indexer, rows: int, seed: int):
    """Prefill queries and head weights as the indexer makes them:
    act_quant's fp8 rows, and the fp32 head gate scaled by their scales."""
    from sglang.kernels.ops.quantization.act_quant_tilelang import act_quant

    gen = torch.Generator().manual_seed(seed)
    query = torch.randn(rows, HEADS, HEAD_DIM, generator=gen) * 0.5
    q_fp8, q_scale = act_quant(query.cuda().bfloat16(), indexer.block_size, "ue8m0")
    head_gate = (torch.randn(rows, HEADS, generator=gen) * 0.05).cuda()
    weights = _eager(type(indexer)._apply_q_scale_and_softmax_scale)(
        indexer, head_gate, q_scale
    )
    return q_fp8, weights


def _keys(keys: int, seed: int, dtype: torch.dtype = FN):
    """Index K bytes and their scales, as a pool hands them out."""
    gen = torch.Generator().manual_seed(seed)
    k_fp8 = (torch.randn(keys, HEAD_DIM, generator=gen) * 0.5).cuda().to(dtype)
    return k_fp8.view(torch.uint8), (torch.rand(keys, generator=gen) * 0.05).cuda()


def _windows(requests, kpool: int):
    """The k-pool plan's key windows for requests of (cached, new) tokens in one batch:
    each starts on its own page, and a row sees floor(tokens so far / kpool) keys."""
    ks, ke, pages_before = [], [], 0
    for cached, new in requests:
        start = pages_before * PAGE
        ks.append(torch.full((new,), start))
        ke.append(start + (cached + 1 + torch.arange(new)) // kpool)
        pages_before += -(-((cached + new) // kpool) // PAGE)
    return torch.cat(ks).int().cuda(), torch.cat(ke).int().cuda(), pages_before * PAGE


def _window(keys: int, ks: torch.Tensor, ke: torch.Tensor) -> torch.Tensor:
    col = torch.arange(keys, device=ks.device)[None, :]
    return (col >= ks[:, None]) & (col < ke[:, None])


def _assert_scores_match(got, ref, window):
    # measured on real GLM-5.3-Flash prefill calls and on random batches:
    # at most 3 ulp of the largest score apart; the bound is 8x that
    top = ref[window].abs().max()
    ulp = float(torch.nextafter(top, top.new_tensor(torch.inf)) - top)
    torch.testing.assert_close(got[window], ref[window], rtol=0, atol=24 * ulp)


@contextlib.contextmanager
def _only_the_load_time_build():
    """A prefill inside scores with what was built at load:
    the Triton kernel is not launched and AITER builds no further FlyDSL kernel."""
    from aiter.ops.flydsl.fp8_mqa_logits_kernels import compile_fp8_mqa_logits

    builds = compile_fp8_mqa_logits.cache_info().misses
    with mock.patch(
        "aiter.ops.triton.fp8_mqa_logits.fp8_mqa_logits",
        side_effect=AssertionError("the Triton kernel scored the rows"),
    ):
        yield
    assert compile_fp8_mqa_logits.cache_info().misses == builds, "built in a prefill"


def _kpool_logits(*, indexer, q_fp8, weights, k_u8, k_scale, ks, ke, chunk_rows):
    """The logits IndexerKPool's planned prefill hands its top-k,
    scored in one call or in chunks of ``chunk_rows`` rows."""
    rows, keys = q_fp8.shape[0], k_u8.shape[0]
    plan = SimpleNamespace(
        seq_lens_expanded=(ke - ks) * indexer.index_kpool,
        pooled_seq_lens_expanded=ke - ks,
        ragged_q_ks=ks,
        ragged_q_ke=ke,
        ragged_total_k_rows=keys,
        ragged_k_u8=k_u8,
        ragged_k_scale=k_scale,
        ragged_concat_page_table=None,
    )
    metadata = SimpleNamespace(
        attn_metadata=SimpleNamespace(kpool_extend_plan=plan),
        topk_transform_method=None,
        force_unfused_topk=True,
    )
    scored = []

    def topk(logits, **kwargs):
        scored.append(logits.clone())
        return torch.zeros(logits.shape[0], 1, dtype=torch.int32, device="cuda")

    chunks = tuple(
        slice(i, min(i + (chunk_rows or rows), rows))
        for i in range(0, rows, chunk_rows or rows)
    )
    with (
        forward_context(
            ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=None))
        ),
        mock.patch.object(
            dsa_indexer_kpool, "_mqa_logits_row_chunks", lambda **kwargs: chunks
        ),
        mock.patch(
            "sglang.srt.layers.attention.dsa.kpool_fp8_index."
            "gather_index_k_scale_prefix_into",
            lambda **kwargs: None,
        ),
        mock.patch.object(indexer, "_get_index_k_read_buffer", lambda *args: None),
        mock.patch.object(indexer, "_topk_from_kpool_logits", topk),
    ):
        indexer._get_topk_ragged_kpool_plan(None, 0, q_fp8, weights, metadata)
    return torch.cat(scored)


@pytest.mark.parametrize(
    "requests,chunk_rows",
    [
        pytest.param([(33900, 2100)], None, id="whole_batch"),
        pytest.param([(33900, 2100)], 500, id="row_chunks"),
        pytest.param([(11700, 300)], None, id="small_extend"),
        # the second request's windows start past zero and its first rows see no key
        pytest.param([(33900, 2100), (0, 600)], None, id="two_requests"),
        # few rows over many keys: AITER's launch splits the keys over the CUs
        pytest.param([(80000, 8), (60000, 8), (0, 3)], None, id="short_extends"),
    ],
)
def test_kpool_indexer_scores_prefill_with_its_load_time_flydsl_build(
    requests, chunk_rows
):
    """IndexerKPool scores a planned prefill batch with its load-time FlyDSL build:
    -inf outside each row's key window, Triton's scores to rounding inside it."""
    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

    _skip_without_flydsl_logits()
    config = SimpleNamespace(
        index_kpool=4, index_kpool_always_select_tail=True, index_kpool_compress=True
    )
    with published_topology():
        indexer = IndexerKPool(
            **_indexer_kwargs(), rope_head_dim=0, skip_rope=True, config=config
        )
    assert indexer._flydsl_logits_inputs == FlyDSLLogitsInputs(
        num_heads=HEADS, head_dim=HEAD_DIM, q_dtype=fp8_dtype, kv_dtype=FN
    )
    ks, ke, keys = _windows(requests, indexer.index_kpool)
    q_fp8, weights = _queries_and_weights(indexer, ks.shape[0], seed=len(requests))
    k_u8, k_scale = _keys(keys, seed=keys)

    with _only_the_load_time_build():
        got = _kpool_logits(
            indexer=indexer,
            q_fp8=q_fp8,
            weights=weights,
            k_u8=k_u8,
            k_scale=k_scale,
            ks=ks,
            ke=ke,
            chunk_rows=chunk_rows,
        )

    ref = fp8_mqa_logits(
        q_fp8, k_u8.view(FN), k_scale, weights.squeeze(-1), ks, ke, clean_logits=True
    )
    window = _window(keys, ks, ke)
    assert bool(torch.isneginf(got[~window]).all())
    _assert_scores_match(got, ref, window)


def _dense_windows(requests):
    """The dense plan's key windows for requests of (cached, new) tokens in one batch:
    a request's keys follow the one before, and a row sees the tokens up to its own."""
    ks, ke, keys_before = [], [], 0
    for cached, new in requests:
        ks.append(torch.full((new,), keys_before))
        ke.append(keys_before + cached + 1 + torch.arange(new))
        keys_before += cached + new
    return torch.cat(ks).int().cuda(), torch.cat(ke).int().cuda(), keys_before


def _dense_logits(
    *, indexer, requests, q_fp8, weights, k_u8, k_scale, ks, ke, chunk_rows
):
    """The logits Indexer's ragged prefill hands its top-k,
    scored in one call or in chunks of ``chunk_rows`` rows."""
    keys = k_u8.shape[0]
    seq_lens = torch.tensor([cached + new for cached, new in requests])
    batch = SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        seq_lens_cpu=seq_lens,
        extend_seq_lens_cpu=[new for _, new in requests],
    )
    scored = []

    def topk(logits, topk, **kwargs):
        scored.append(logits.clone())
        return torch.zeros(logits.shape[0], topk, dtype=torch.int32, device="cuda")

    metadata = SimpleNamespace(
        attn_metadata=SimpleNamespace(topk_indices_offset=ks),
        get_logical_page_table=lambda: torch.zeros(len(requests), 1, dtype=torch.int32),
        get_indexer_kvcache_range=lambda: (ks, ke),
        get_indexer_kvcache_start_cpu=lambda: None,
        get_indexer_seq_len=lambda: None,
        get_indexer_seq_len_cpu=lambda: seq_lens,
        get_seqlens_expanded=lambda: ke - ks,
        get_token_to_batch_idx=lambda: None,
        topk_transform=topk,
    )
    pool = SimpleNamespace(
        index_page_size=PAGE,
        get_index_k_scale_buffer=lambda *args: (k_u8, k_scale.view(keys, 1)),
    )
    chunk_bytes = (chunk_rows or 0) * keys * Indexer._MQA_LOGITS_BYTES_PER_ELEM
    with (
        published_topology(),
        forward_context(
            ForwardContext(attn_backend=SimpleNamespace(token_to_kv_pool=pool))
        ),
        mock.patch.object(
            dsa_indexer,
            "mqa_logits_should_chunk",
            lambda **kwargs: (chunk_rows is not None, chunk_bytes),
        ),
    ):
        indexer._get_topk_ragged(
            forward_batch=batch,
            layer_id=0,
            q_fp8=q_fp8,
            weights=weights,
            metadata=metadata,
        )
    return torch.cat(scored)


# AITER's FlyDSL variant on gfx942 by rows x keys: r1 below 2**19 (odd rows: below
# 2**21), r2 below 2**21, else r4; w2 from 2,048 rows over 8,192 keys, else w4
@pytest.mark.skipif(not use_aiter_gfx942(), reason="the dense indexer needs aiter")
@pytest.mark.parametrize(
    "requests,chunk_rows",
    [
        # 2,100 x 36,000: mfma_r4_w2
        pytest.param([(33900, 2100)], None, id="whole_batch"),
        # the loop of the row chunks and the TP row split, 500 x 36,000: mfma_r4_w4
        pytest.param([(33900, 2100)], 500, id="row_chunks"),
        # the second request's windows start past zero; 2,700 x 36,600: mfma_r4_w2
        pytest.param([(33900, 2100), (0, 600)], None, id="two_requests"),
        # short extends, the keys split over the CUs; 8 x 100,008: mfma_r2_w4
        pytest.param([(100000, 8)], None, id="short_extend"),
        # 7 x 30,007: mfma_r1_w4
        pytest.param([(30000, 7)], None, id="short_extend_few_keys"),
    ],
)
def test_dense_indexer_scores_prefill_with_its_load_time_flydsl_build(
    requests, chunk_rows
):
    """A dense Indexer scores a prefill batch with its load-time FlyDSL build:
    Triton's scores to rounding inside each row's key window."""
    from aiter.ops.triton.fp8_mqa_logits import fp8_mqa_logits

    _skip_without_flydsl_logits()
    with published_topology():
        # rope_head_dim=0: no rotary table is built, and the scoring call reads none
        indexer = Indexer(**_indexer_kwargs(), rope_head_dim=0)
        indexer.build_flydsl_prefill_logits()
    assert indexer._flydsl_logits_inputs == FlyDSLLogitsInputs(
        num_heads=HEADS, head_dim=HEAD_DIM, q_dtype=fp8_dtype, kv_dtype=fp8_dtype
    )
    ks, ke, keys = _dense_windows(requests)
    q_fp8, weights = _queries_and_weights(indexer, ks.shape[0], seed=len(requests))
    k_u8, k_scale = _keys(keys, seed=keys, dtype=fp8_dtype)

    with _only_the_load_time_build():
        got = _dense_logits(
            indexer=indexer,
            requests=requests,
            q_fp8=q_fp8,
            weights=weights,
            k_u8=k_u8,
            k_scale=k_scale,
            ks=ks,
            ke=ke,
            chunk_rows=chunk_rows,
        )

    ref = fp8_mqa_logits(
        q_fp8,
        k_u8.view(fp8_dtype),
        k_scale,
        weights.squeeze(-1),
        ks,
        ke,
        clean_logits=False,
    )
    _assert_scores_match(got, ref, _window(keys, ks, ke))


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
