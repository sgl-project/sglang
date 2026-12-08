"""FLOW's clean anchor mask, checked against the training mask definition."""

import pytest
import torch

from sglang.kernels.ops.attention.causal_anchor import flash_attn_with_causal_anchor
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=15, suite="base-a-test-cpu")


def dense_attention(*, training_mask=False, **kwargs):
    q, keys, values = kwargs["q"], kwargs["k_cache"], kwargs["v_cache"]
    result = kwargs.get("out")
    if result is None:
        result = torch.empty_like(q)
    for row, length in enumerate(kwargs["cache_seqlens"].tolist()):
        start, end = kwargs["cu_seqlens_q"][row : row + 2].tolist()
        if length == 0:
            result[start:end].zero_()
            continue
        table = kwargs["page_table"][row].long()
        k = keys[table].flatten(0, 1)[:length]
        v = values[table].flatten(0, 1)[:length]
        repeat = q.shape[1] // k.shape[1]
        k, v = k.repeat_interleave(repeat, 1), v.repeat_interleave(repeat, 1)
        n_query = end - start
        anchor = length - n_query
        offset = torch.arange(n_query, device=q.device)[:, None]
        key = torch.arange(length, device=q.device)[None, :]
        left, right = kwargs.get("window_size", (-1, -1))
        if training_mask:
            # The clean anchor sees only its prefix; proposal rows see the block.
            # context keys precede the anchor; clean queries are causal;
            # noisy queries see their complete block.
            context = key < anchor
            if left >= 0:
                context = context & (anchor + offset - key <= left)
            block = (key >= anchor) & ((offset > 0) | (key <= anchor + offset))
            mask = context | block
        else:
            mask = torch.ones(n_query, length, dtype=torch.bool, device=q.device)
            if left >= 0:
                mask &= key >= anchor + offset - left
            if right >= 0:
                mask &= key <= anchor + offset + right
            if kwargs.get("causal", False):
                mask &= key <= anchor + offset
        scores = torch.einsum("qhd,khd->hqk", q[start:end].float(), k.float())
        scores *= kwargs["softmax_scale"]
        probabilities = scores.masked_fill(~mask[None], -torch.inf).softmax(-1)
        result[start:end] = torch.einsum("hqk,khd->qhd", probabilities, v.float())
    return result


def inputs(context=17, block=16, window=8191):
    torch.manual_seed(29)
    length = context + block
    return dict(
        q=torch.randn(block, 4, 8, dtype=torch.bfloat16),
        k_cache=torch.randn(length, 1, 2, 8, dtype=torch.bfloat16),
        v_cache=torch.randn(length, 1, 2, 8, dtype=torch.bfloat16),
        page_table=torch.randperm(length).to(torch.int32)[None],
        cache_seqlens=torch.tensor([length], dtype=torch.int32),
        cu_seqlens_q=torch.tensor([0, block], dtype=torch.int32),
        max_seqlen_q=block,
        softmax_scale=8**-0.5,
        causal=False,
        window_size=(window, window),
        out=None,
    )


@pytest.mark.parametrize("context", [0, 1, 17, 8191, 8192, 8210])
def test_training_mask_and_proposal_rows(context):
    kwargs = inputs(context)
    raw = dense_attention(**kwargs)
    expected = dense_attention(training_mask=True, **kwargs)
    before = [kwargs[name].clone() for name in ("k_cache", "v_cache")]
    output = torch.empty_like(kwargs["q"])
    kwargs["out"] = output
    actual = flash_attn_with_causal_anchor(dense_attention, block_size=16, **kwargs)
    assert actual.data_ptr() == output.data_ptr()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    torch.testing.assert_close(actual[1:], raw[1:], rtol=0, atol=0)
    assert not torch.equal(actual[0], raw[0])
    for name, value in zip(("k_cache", "v_cache"), before):
        torch.testing.assert_close(kwargs[name], value, rtol=0, atol=0)


@pytest.mark.parametrize("length", [0, 1])
def test_padding_has_no_negative_length(length):
    kwargs = inputs()
    kwargs["cache_seqlens"].fill_(length)
    seen = []

    def attention(**arguments):
        seen.append(arguments["cache_seqlens"].clone())
        return torch.zeros_like(arguments["q"])

    actual = flash_attn_with_causal_anchor(attention, block_size=16, **kwargs)
    assert actual.shape == kwargs["q"].shape
    assert seen[-1].tolist() == [0]


@pytest.mark.parametrize(
    "field,value",
    [
        ("causal", True),
        ("return_softmax_lse", True),
        ("k", torch.zeros(1)),
        ("k_descale", torch.ones(1)),
        ("window_size", (7, 7)),
        ("window_size", (8191, 0)),
    ],
)
def test_unsupported_modes_fail_before_attention(field, value):
    kwargs = inputs()
    kwargs[field] = value

    def attention(**arguments):
        pytest.fail("Unsupported attention must not run.")

    with pytest.raises(NotImplementedError):
        flash_attn_with_causal_anchor(attention, block_size=16, **kwargs)


def test_ragged_queries_are_rejected():
    kwargs = inputs()
    kwargs["q"] = kwargs["q"][:15]
    with pytest.raises(ValueError, match="complete draft blocks"):
        flash_attn_with_causal_anchor(dense_attention, block_size=16, **kwargs)


def test_native_backend_preserves_unflagged_calls():
    from sglang.srt.layers.attention.flashattention_backend import FlashAttentionBackend

    backend = FlashAttentionBackend.__new__(FlashAttentionBackend)
    backend._fa_kernels = {3: (None, dense_attention)}
    kwargs = inputs()
    expected = dense_attention(**kwargs)
    actual = backend.flash_attn_with_kvcache(ver=3, **kwargs)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)
    actual = backend.flash_attn_with_kvcache(
        ver=3, causal_anchor_block_size=16, **kwargs
    )
    torch.testing.assert_close(
        actual, dense_attention(training_mask=True, **kwargs), rtol=0, atol=0
    )
    with pytest.raises(NotImplementedError, match="paged FA3"):
        backend.flash_attn_with_kvcache(ver=4, causal_anchor_block_size=16, **kwargs)
