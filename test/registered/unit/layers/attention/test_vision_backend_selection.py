import importlib
import itertools
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch
import torch.nn.functional as F
from einops import rearrange

import sglang.srt.utils as srt_utils
from sglang.srt.layers.attention import vision, vision_utils
from sglang.test.ci.ci_register import register_cpu_ci, register_npu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")
register_npu_ci(est_time=2, suite="extra-b-test-1-npu-a3")
register_npu_ci(est_time=2, suite="nightly-test-1-npu-a3", nightly=True)


@pytest.fixture
def npu_platform(monkeypatch):
    monkeypatch.setattr(vision, "is_cuda", lambda: False)
    monkeypatch.setattr(vision, "_is_npu", True)
    monkeypatch.setattr(vision, "_is_musa", False)
    monkeypatch.setattr(vision, "_is_hip", False)
    monkeypatch.setattr(vision, "_is_cpu", False)
    monkeypatch.setattr(vision, "_is_xpu", False)


def test_musa_fa3_backend_has_flash_attn_func():
    # Bug regression: `flash_attn_func` was only defined under `if _is_cuda:`,
    # but VisionFlash3Attention (selectable on MUSA) calls it unconditionally,
    # so every VL model died at vision warmup with NameError on MUSA.
    sentinel = object()
    original_fai = sys.modules.get("flash_attn_interface", sentinel)
    # restored after the reload, so later tests keep the classes they were built on
    original_vision = dict(vars(vision))
    real_is_musa, real_is_cuda = srt_utils.is_musa, srt_utils.is_cuda
    calls = []

    fake_fai = ModuleType("flash_attn_interface")

    def fake_varlen(*args, **kwargs):
        calls.append((args, kwargs))
        return args[0]

    fake_fai.flash_attn_varlen_func = fake_varlen
    sys.modules["flash_attn_interface"] = fake_fai
    srt_utils.is_musa = lambda: True
    srt_utils.is_cuda = lambda: False
    try:
        importlib.reload(vision)

        assert hasattr(vision, "flash_attn_func")
        vision.VisionFlash3Attention()
        q = torch.randn(6, 2, 8)
        vision.flash_attn_func(
            q, q, q, ver=3, cu_seqlens_q=torch.tensor([0, 6]), softmax_scale=0.5
        )
    finally:
        srt_utils.is_musa, srt_utils.is_cuda = real_is_musa, real_is_cuda
        if original_fai is sentinel:
            sys.modules.pop("flash_attn_interface", None)
        else:
            sys.modules["flash_attn_interface"] = original_fai
        vars(vision).clear()
        vars(vision).update(original_vision)

    ((args, kwargs),) = calls
    assert all(a is q for a in args)
    assert "ver" not in kwargs
    assert kwargs["softmax_scale"] == 0.5


def test_sdpa_preserves_flattened_batch_layout():
    torch.manual_seed(0)
    bsz, seq_len, num_heads, head_dim = 3, 5, 2, 8
    q, k, v = [torch.randn(bsz * seq_len, num_heads, head_dim) for _ in range(3)]
    backend = vision.VisionSdpaAttention(
        head_dim=head_dim,
        num_heads=num_heads,
        num_kv_heads=num_heads,
    )

    output = backend(q=q, k=k, v=v, bsz=bsz)
    q_ref, k_ref, v_ref = [
        x.reshape(bsz, seq_len, num_heads, head_dim).transpose(1, 2) for x in (q, k, v)
    ]
    expected = F.scaled_dot_product_attention(
        q_ref,
        k_ref,
        v_ref,
        scale=backend.scale,
    )
    expected = expected.transpose(1, 2).reshape(bsz * seq_len, num_heads, head_dim)

    torch.testing.assert_close(output, expected)


@pytest.mark.parametrize("mask_kind", ["causal", "padding"])
def test_ascend_attention_masked_inputs_fall_back_to_sdpa(
    monkeypatch,
    npu_platform,
    mask_kind,
):
    torch.manual_seed(0)
    bsz, seq_len, num_heads, head_dim = 2, 4, 2, 8
    softmax_scale = 0.37
    q, k, v = [torch.randn(bsz * seq_len, num_heads, head_dim) for _ in range(3)]
    mask = torch.zeros(bsz, 1, seq_len, seq_len)
    if mask_kind == "causal":
        masked_positions = torch.ones(seq_len, seq_len, dtype=torch.bool).triu(1)
        mask.masked_fill_(masked_positions, torch.finfo(mask.dtype).min)
    else:
        mask[:, :, :, -1] = torch.finfo(mask.dtype).min

    fused_attention = Mock(
        side_effect=AssertionError("masked inputs must not use Ascend fused attention")
    )
    monkeypatch.setattr(
        vision, "fused_infer_attention_score", fused_attention, raising=False
    )
    backend = vision.VisionAscendAttention(
        head_dim=head_dim,
        num_heads=num_heads,
        num_kv_heads=num_heads,
        softmax_scale=softmax_scale,
    )

    output = backend(
        q=q,
        k=k,
        v=v,
        cu_seqlens=torch.arange(0, (bsz + 1) * seq_len, seq_len),
        bsz=bsz,
        seq_len=seq_len,
        attention_mask=mask,
    )
    q_ref, k_ref, v_ref = [
        rearrange(x, "(b s) h d -> b h s d", b=bsz) for x in (q, k, v)
    ]
    expected = F.scaled_dot_product_attention(
        q_ref,
        k_ref,
        v_ref,
        attn_mask=mask,
        scale=softmax_scale,
    )
    expected = rearrange(expected, "b h s d -> (b s) h d")

    torch.testing.assert_close(output, expected)
    fused_attention.assert_not_called()


def test_intel_xpu_uses_precomputed_max_seqlen(monkeypatch):
    """Intel XPU vision attention must not sync per layer; XPU graph capture rejects it."""

    recorded = {}

    def fake_flash_attn(q, k, v, **kwargs):
        recorded.update(kwargs)
        return q

    def fail_device_max(*args, **kwargs):
        raise AssertionError("max_seqlen was recomputed from device cu_seqlens")

    monkeypatch.setattr(vision, "_is_xpu", True)
    monkeypatch.setattr(
        vision, "flash_attn_varlen_func", fake_flash_attn, raising=False
    )
    monkeypatch.setattr(vision, "resolve_max_seqlen", fail_device_max)

    attention = vision.VisionIntelXPUAttention()
    q = torch.zeros(3, 1, 8)
    output = attention(
        q,
        q,
        q,
        cu_seqlens=torch.tensor([0, 1, 3], dtype=torch.int32),
        bsz=1,
        seq_len=3,
        max_seqlen=17,
    )

    assert output is q
    assert recorded["max_seqlen_q"] == 17
    assert recorded["max_seqlen_k"] == 17


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))


SDPA_NUM_HEADS = 2
SDPA_HEAD_DIM = 8


def _sdpa_qkv(s):
    torch.manual_seed(0)
    return [torch.randn(s, SDPA_NUM_HEADS, SDPA_HEAD_DIM) for _ in range(3)]


def _masked_forward(backend, q, k, v, cu_seqlens):
    """The original path: an explicit attention_mask bypasses the per-sequence split."""
    mask = backend.generate_patch_attention_mask(
        q.shape[0], cu_seqlens, flatten_batch=backend.flatten_batch
    )
    return backend(q=q, k=k, v=v, bsz=1, cu_seqlens=cu_seqlens, attention_mask=mask)


@pytest.mark.parametrize(
    ("flatten_batch", "cu"),
    [
        (False, [0, 12]),  # one image: the mask is all-True
        (True, [0, 12]),
        (True, [0, 5, 12, 20]),  # several images: block-diagonal mask
        (True, [0, 5, 5, 12]),  # zero-length segment
    ],
)
def test_per_sequence_sdpa_matches_masked(flatten_batch, cu):
    backend = vision.VisionSdpaAttention(
        head_dim=SDPA_HEAD_DIM,
        num_heads=SDPA_NUM_HEADS,
        num_kv_heads=SDPA_NUM_HEADS,
        flatten_batch=flatten_batch,
    )
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)
    q, k, v = _sdpa_qkv(cu[-1])

    assert backend._maskless_seq_lens(s=cu[-1], bsz=1, cu_seqlens=cu_seqlens)
    output = backend(q=q, k=k, v=v, bsz=1, cu_seqlens=cu_seqlens)

    torch.testing.assert_close(output, _masked_forward(backend, q, k, v, cu_seqlens))


def test_packed_segment_plan_groups_short_equal_segments():
    lengths = (4, 4, 0, 2, 4, 16, 2, 2, 4)
    bounds = (0, *itertools.accumulate(lengths))
    pairs = tuple(zip(bounds[:-1], bounds[1:]))
    plan = vision_utils._batch_plan(bounds, 8, "offsets")
    assert vision_utils._batch_plan(lengths, 8, "lengths") == plan
    # the 16-token segment exceeds the block
    assert plan.singles == ((14, 30),) and plan.segments == 8
    assert plan.groups == ((4, (0, 4, 10, 34)), (2, (8, 30, 32)))
    covered = [
        vision_utils._group_index(length, starts, torch.device("cpu"))
        for length, starts in plan.groups
    ]
    covered = torch.cat(covered).tolist() + list(range(14, 30))
    assert sorted(covered) == list(range(38))
    assert vision_utils._segment_plan(pairs, 0).groups == ()
    # two equal segments are not worth a batch
    plan = vision_utils._segment_plan(((0, 3), (3, 6), (6, 9), (9, 11), (11, 13)), 8)
    assert plan.groups == ((3, (0, 3, 6)),)
    assert plan.singles == ((9, 11), (11, 13))


@pytest.mark.parametrize(
    "lengths",
    [
        (3, 3),
        (5, 7, 8, 7),
        (3, 3, 3, 5, 6),  # one batch and two calls do not halve five calls
        (16, 16, 16),  # nothing fits in the block
        (5,),
    ],
)
def test_packed_segment_plan_rejects_batches_that_save_too_few_calls(lengths):
    assert vision_utils._batch_plan(lengths, 8, "lengths") is None


@pytest.mark.parametrize(
    ("capability", "head_dim", "served"),
    [((7, 5), 80, False), ((8, 0), 80, True), ((9, 0), 72, True), ((9, 0), 76, False)],
)
def test_packed_segment_batching_needs_the_flash_kernel(
    monkeypatch, capability, head_dim, served
):
    monkeypatch.setattr(
        torch.backends.cuda, "is_flash_attention_available", lambda: True
    )
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda index: capability)
    assert vision_utils._flash_serves.__wrapped__(0, head_dim) is served


@pytest.mark.parametrize("lengths", [[5], [5, 5]])
def test_one_or_two_segments_skip_batch_planning(monkeypatch, lengths):
    probe = Mock(side_effect=AssertionError("fewer than three segments never batch"))
    monkeypatch.setattr(vision_utils, "_flash_can_batch", probe)
    monkeypatch.setattr(vision_utils, "_batch_plan", probe)
    monkeypatch.setattr(vision_utils, "_on_nvidia", lambda q: True)
    bounds = (0, *itertools.accumulate(lengths))
    q, k, v = torch.randn(bounds[-1], 3, 2, 4).unbind(1)
    expected = [
        F.scaled_dot_product_attention(
            *(t[a:b].transpose(0, 1).unsqueeze(0) for t in (q, k, v))
        )[0].transpose(0, 1)
        for a, b in zip(bounds[:-1], bounds[1:])
    ]
    actual = vision_utils.sdpa_packed_segments(q, k, v, lengths)
    if len(lengths) == 1:
        # one segment needs no join
        assert torch.equal(actual, expected[0])
        assert actual.stride() == expected[0].stride()
    else:
        assert torch.equal(actual, torch.cat(expected))
    assert vision_utils.attend_packed_segments_batched(q, k, v, bounds, None) is None


def _attend(q, k, v, out):
    out.copy_(
        F.scaled_dot_product_attention(
            q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), enable_gqa=True
        ).transpose(1, 2)
    )


def test_attend_packed_segments_batched_matches_per_segment_calls(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    monkeypatch.setattr(vision_utils, "_flash_can_batch", lambda q: True)
    torch.manual_seed(0)
    bounds = (0, 5, 5, 10, 15, 22)  # three 5s batched, the 7 alone
    qkv = torch.randn(22, 3, 4, 8)
    q = qkv[:, 0]  # strided, as split from a fused projection
    k, v = qkv[:, 1, :2].contiguous(), qkv[:, 2, :2].contiguous()

    actual = vision_utils.attend_packed_segments_batched(q, k, v, bounds, _attend)
    for start, stop in zip(bounds[:-1], bounds[1:]):
        if start == stop:
            continue
        expected = torch.empty_like(actual[start:stop])
        _attend(
            *(t[start:stop].unsqueeze(0) for t in (q, k, v)),
            expected.unsqueeze(0),
        )
        if stop - start == 7:
            assert torch.equal(actual[start:stop], expected)
        else:
            torch.testing.assert_close(actual[start:stop], expected)


def test_cudnn_bypasses_layout_planning(monkeypatch):
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: True)
    build = Mock(side_effect=AssertionError("cuDNN always uses the segment loop"))
    monkeypatch.setattr(vision_utils, "_batch_plan", build)
    assert vision_utils._plan_if_batched(None, [256] * 4, "lengths") is None
    build.assert_not_called()


def test_attend_packed_segments_batched_leaves_other_layouts_to_the_caller(
    monkeypatch,
):
    q, k, v = torch.randn(3, 20, 2, 8)
    batched = vision_utils.attend_packed_segments_batched
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    monkeypatch.setattr(vision_utils, "_flash_can_batch", lambda q: False)
    assert batched(q, k, v, (0, 5, 10, 15, 20), _attend) is None
    # a layout that does not halve the calls never asks about the device
    probe = Mock(side_effect=AssertionError("planned layout must be rejected first"))
    monkeypatch.setattr(vision_utils, "_flash_can_batch", probe)
    assert batched(q, k, v, (0, 5, 12, 20), _attend) is None


@pytest.mark.parametrize(
    ("nvidia", "batch", "lengths", "calls", "contiguous"),
    [
        (True, False, [3, 3, 3, 0, 3, 3, 3, 5], 8, False),  # SRT's loop
        (True, True, [3, 3, 3, 0, 3, 3, 3, 5], 2, True),  # six 3s batched, the 5 alone
        (True, True, [5, 7, 8, 7], 4, True),  # batching two 7s saves too few calls
        (True, False, [300, 400], 2, True),  # up to four segments take Kimi-K3's loop
        (True, False, [800] * 5, 5, True),  # so do long ones
        (False, False, [300, 400], 2, False),  # elsewhere SRT's loop stays
        (False, False, [800] * 5, 5, False),
    ],
)
def test_sdpa_packed_segments_keeps_the_layout_of_one_call_per_segment(
    monkeypatch, nvidia, batch, lengths, calls, contiguous
):
    torch.manual_seed(0)
    bounds = (0, *itertools.accumulate(lengths))
    qkv = torch.randn(bounds[-1], 3, 2, 4)
    q, k, v = qkv.unbind(1)  # strided, as split from a fused projection
    segments = list(zip(bounds[:-1], bounds[1:]))

    def per_segment(t, start, stop):
        return t[start:stop].transpose(0, 1).unsqueeze(0)

    expected = [
        F.scaled_dot_product_attention(
            *(per_segment(t, *s) for t in (q, k, v)), scale=0.3
        )[0].transpose(0, 1)
        for s in segments
    ]
    lone_strides = per_segment(q, 0, 5).stride()
    real_sdpa, seen = F.scaled_dot_product_attention, []

    def recording_sdpa(q, k, v, **kwargs):
        seen.append((q.shape[0], q.stride(), kwargs["scale"]))
        return real_sdpa(q, k, v, **kwargs)

    monkeypatch.setattr(F, "scaled_dot_product_attention", recording_sdpa)
    monkeypatch.setattr(torch.backends.cuda, "cudnn_sdp_enabled", lambda: False)
    monkeypatch.setattr(vision_utils, "_flash_can_batch", lambda q: batch)
    monkeypatch.setattr(vision_utils, "_on_nvidia", lambda q: nvidia)
    vision_utils.release_packed_segment_indices()
    actual = vision_utils.sdpa_packed_segments(q, k, v, lengths, scale=0.3)

    assert len(seen) == calls and actual.is_contiguous() == contiguous
    # gather indices are built only for a batch that runs
    batched = calls < sum(n > 0 for n in lengths)
    assert (vision_utils._group_index.cache_info().currsize > 0) == batched
    for count, stride, scale in seen:
        assert scale == 0.3 and (count > 1 or stride == lone_strides)
    for (start, stop), want in zip(segments, expected):
        if calls == 2 and stop - start == 3:
            torch.testing.assert_close(actual[start:stop], want)
        else:
            assert torch.equal(actual[start:stop], want)


@pytest.mark.parametrize(
    ("flatten_batch", "cu", "s"),
    [
        (True, [0, 6, 10], 12),  # cu_seqlens does not cover the padded tail
        (False, [0, 6, 12], 12),  # non-flatten masks are padding masks, not blocks
    ],
)
def test_mask_kept_when_not_block_diagonal(flatten_batch, cu, s):
    backend = vision.VisionSdpaAttention(
        head_dim=SDPA_HEAD_DIM,
        num_heads=SDPA_NUM_HEADS,
        num_kv_heads=SDPA_NUM_HEADS,
        flatten_batch=flatten_batch,
    )
    cu_seqlens = torch.tensor(cu, dtype=torch.int32)

    assert backend._maskless_seq_lens(s=s, bsz=1, cu_seqlens=cu_seqlens) is None


def test_host_offsets_only_split_their_own_cu_seqlens():
    backend = vision.VisionSdpaAttention(
        head_dim=SDPA_HEAD_DIM,
        num_heads=SDPA_NUM_HEADS,
        num_kv_heads=SDPA_NUM_HEADS,
        flatten_batch=True,
    )
    cu_seqlens = torch.tensor([0, 5, 12, 20], dtype=torch.int32)
    other_cu_seqlens = torch.tensor([0, 10, 20], dtype=torch.int32)
    q, k, v = _sdpa_qkv(20)
    expected = _masked_forward(backend, q, k, v, cu_seqlens)

    for metadata in (
        vision.prepare_vision_attention_metadata(
            cu_seqlens, device=torch.device("cpu"), actual_seq_lengths_cpu=[5, 12, 20]
        ),
        vision.prepare_vision_attention_metadata(
            other_cu_seqlens,
            device=torch.device("cpu"),
            actual_seq_lengths_cpu=[10, 20],
        ),
    ):
        output = backend(
            q=q, k=k, v=v, bsz=1, cu_seqlens=cu_seqlens, forward_metadata=metadata
        )
        torch.testing.assert_close(output, expected)


# Consumer Blackwell uses SGLang's architecture-owned FA4 kernels. Keep the
# mapping scoped to known SM12x devices rather than future major versions.
@pytest.mark.parametrize(
    ("capability", "expected"),
    [
        ((8, 9), "triton_attn"),  # Ada: the fused kernel stays
        ((10, 0), "fa4"),  # datacenter Blackwell
        ((11, 0), "triton_attn"),  # unverified future architecture
        ((12, 0), "fa4"),  # RTX 50 series / SM120
        ((12, 1), "fa4"),  # SM121
        ((13, 0), "triton_attn"),  # unverified future architecture
    ],
)
def test_cuda_default_backend_by_capability(monkeypatch, capability, expected):
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: capability)
    monkeypatch.setattr(
        vision, "get_mm", lambda: SimpleNamespace(mm_attention_backend=None)
    )

    backend = vision.VisionAttention._determine_attention_backend(None, None)

    assert backend == expected


def test_consumer_blackwell_explicit_backend_override(monkeypatch):
    """The SM120 default must not override an explicitly requested backend."""
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(
        vision, "get_mm", lambda: SimpleNamespace(mm_attention_backend=None)
    )

    backend = vision.VisionAttention._determine_attention_backend(None, "sdpa")

    assert backend == "sdpa"


def test_consumer_blackwell_keeps_fa4_for_vit_cuda_graph(monkeypatch):
    """FA4 is supported by the ViT CUDA-graph runner on consumer Blackwell."""
    monkeypatch.setattr(vision, "is_cuda", lambda: True)
    monkeypatch.setattr(vision, "get_device_capability", lambda: (12, 0))
    monkeypatch.setattr(
        vision, "get_mm", lambda: SimpleNamespace(mm_attention_backend=None)
    )
    monkeypatch.setattr(
        vision,
        "envs",
        SimpleNamespace(SGLANG_VIT_ENABLE_CUDA_GRAPH=SimpleNamespace(get=lambda: True)),
    )

    backend = vision.VisionAttention._determine_attention_backend(None, None)

    assert backend == "fa4"
