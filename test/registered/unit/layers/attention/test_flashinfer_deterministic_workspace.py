"""The deterministic FlashInfer workspace must hold the fixed-split prefill plan.

Regression: with --enable-deterministic-inference the B200 default backend
(flashinfer) died on the first 32,768-token prompt. Its second 16,384-token chunk
attends 32,768 keys in 8 splits of 4,096, so FlashInfer's plan wants 2 GiB of
partial outputs plus 16 MiB of LSEs, and the workspace was a fixed 2 GiB.
"""

import logging
import math
from types import SimpleNamespace

import pytest

from sglang.srt.layers.attention.flashinfer_backend import (
    deterministic_prefill_workspace_size,
    deterministic_workspace_size,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=11, suite="base-a-test-cpu")

SPLIT = 4096  # SGLANG_FLASHINFER_PREFILL_SPLIT_TILE_SIZE default
HEADS = 32
HEAD_DIM = 128
CHUNK = 16384
GiB = 1 << 30
# Memory reserved outside weights and KV pool: B200, mem_fraction_static 0.854.
B200_RESERVE = int(183359 * (1 << 20) * (1 - 0.854))


def _plan_float_bytes(groups, num_kv_heads, num_qo_heads=HEADS):
    """Float workspace FlashInfer's PrefillPlan claims for a batch of
    (query len, KV len, count) groups: eager plan, page size 1,
    fixed_split_size=SPLIT. Follows PrefillSplitQOKVIndptr, FA2DetermineCtaTileQ
    (SM80+, head_dim < 256) and the tmp_v / tmp_s sizes in
    include/flashinfer/attention/scheduler.cuh."""
    gqa = num_qo_heads // num_kv_heads
    num_reqs = sum(n for _, _, n in groups)
    mean_packed = sum(q * gqa * n for q, _, n in groups) // num_reqs
    cta_tile_q = 128 if mean_packed > 64 else 64 if mean_packed > 16 else 16
    splits = [math.ceil(max(kv, 1) / SPLIT) for _, kv, _ in groups]
    if max(splits) == 1:
        return 0  # no split, no partials
    tiles = sum(
        math.ceil(q * gqa / cta_tile_q) * s * n for (q, _, n), s in zip(groups, splits)
    )
    rows = math.ceil(tiles * cta_tile_q / gqa)
    tmp_v = num_qo_heads * rows * HEAD_DIM * 4
    return tmp_v + (-tmp_v % 16) + num_qo_heads * rows * 4


def _workspace(
    context_len, num_kv_heads=8, attn_tp_size=1, reserve=B200_RESERVE, chunk=CHUNK
):
    model_config = SimpleNamespace(
        context_len=context_len,
        head_dim=HEAD_DIM,
        get_max_num_attention_heads=lambda: HEADS,
        get_num_kv_heads=lambda tp, dcp: num_kv_heads // tp,
    )
    return deterministic_workspace_size(
        model_config=model_config,
        attn_tp_size=attn_tp_size,
        attn_dcp_size=1,
        prefill_buffer_tokens=chunk,
        max_prefill_tokens=CHUNK,
        split_tile_size=SPLIT,
        reserve_bytes=reserve,
    )


def test_qwen3_8b_long_prompt_chunk_fits():
    # Qwen3-8B: 32 query heads, 8 KV heads.
    assert _plan_float_bytes([(CHUNK, 32768, 1)], 8) > 2 * GiB
    for context_len in (40960, 131072):
        need = _plan_float_bytes([(CHUNK, context_len, 1)], 8)
        assert need <= _workspace(context_len)
        # Attention TP splits the heads, and the workspace with them.
        need_tp2 = _plan_float_bytes([(CHUNK, context_len, 1)], 4, num_qo_heads=16)
        assert need_tp2 <= _workspace(context_len, attn_tp_size=2) < need
    # With many splits per prompt, tile padding is the only slack.
    assert _workspace(131072) < 1.01 * need


def test_workspace_between_floor_and_cap(caplog):
    # A 1M context needs 64.6 GiB: capped at a third of the reserve, and the
    # warning names the longest sequence the cap covers. Even 4,096-token chunks
    # miss the cap there, so it asks for a shorter context.
    with caplog.at_level(logging.WARNING):
        assert _workspace(1048576) == B200_RESERVE // 3
    assert "longer than 139264 tokens" in caplog.text
    assert "--context-length to 139264" in caplog.text
    assert _workspace(131072, reserve=GiB) == 2 * GiB
    # One split never needs partials: keep 2 GiB, even for MHA.
    assert _workspace(4096, num_kv_heads=32) == 2 * GiB
    # No reserve means the KV pool is sized afterwards (post-capture): no cap.
    assert _workspace(1048576, reserve=None) > 64 * GiB
    # Without chunked prefill the batch is a whole prompt.
    assert _workspace(40960, chunk=0) >= _plan_float_bytes([(40960, 40960, 1)], 8)


@pytest.mark.parametrize("num_kv_heads", [32, 16, 8, 4])
@pytest.mark.parametrize("max_kv_len", [4096, 16384, 40960, 131072])
def test_bound_covers_batches_deterministic_serving_forms(num_kv_heads, max_kv_len):
    # At most CHUNK new tokens and at most one request with a prefix (the
    # chunked one): the radix cache is off and mixed chunks are disabled.
    size = deterministic_prefill_workspace_size(
        num_qo_heads=HEADS,
        num_kv_heads=num_kv_heads,
        head_dim=HEAD_DIM,
        max_extend_tokens=CHUNK,
        max_kv_len=max_kv_len,
        split_tile_size=SPLIT,
    )
    for prefixed in (CHUNK, CHUNK // 2, SPLIT, 64, 1):
        prefixed = min(prefixed, max_kv_len)
        rest = CHUNK - prefixed
        batches = [[(prefixed, max_kv_len, 1)]]
        # Short prompts that each still fill a query tile, at every count.
        batches += [[(prefixed, max_kv_len, 1), (1, 1, k)] for k in range(1, rest + 1)]
        batches += [
            [(prefixed, max_kv_len, 1), (3, 3, k)] for k in range(1, rest // 3 + 1)
        ]
        # Prompts longer than one split.
        n = rest // (SPLIT + 1)
        if n and max_kv_len > SPLIT:
            batches.append([(prefixed, max_kv_len, 1), (SPLIT + 1, SPLIT + 1, n)])
        for batch in batches:
            assert _plan_float_bytes(batch, num_kv_heads) <= size, batch
