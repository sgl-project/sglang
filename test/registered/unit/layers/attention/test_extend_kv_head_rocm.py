"""Extend attention whose first request's K/V starts ahead of its queries (ROCm GPU).

A request cut between two micro-batches: the second micro-batch's queries attend to
the first's rows of that request as extend K/V (in BF16) instead of as cached prefix.
Its output must match the rows of the same request run whole, for the Triton extend
kernel (sliding window and full) and the aiter flash-attention prefix path, to the
BF16 output's rounding (the two runs tile the keys differently).
"""

import pytest
import torch

from sglang.srt.utils import is_hip

pytestmark = pytest.mark.skipif(
    not (torch.cuda.is_available() and is_hip()), reason="ROCm GPU only"
)

HQ, HKV, D = 16, 2, 128


def _case(prefix_lens, extend_lens, head, kv_dtype):
    dev = "cuda"
    g = torch.Generator(device=dev).manual_seed(0)
    T, P = sum(extend_lens), sum(prefix_lens)
    pool = P + T + 64
    k_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    v_buf = (torch.randn(pool, HKV, D, generator=g, device=dev) * 0.5).to(kv_dtype)
    slots = (torch.randperm(pool - 1, generator=g, device=dev) + 1).to(torch.int64)
    q = torch.randn(T, HQ, D, generator=g, device=dev).to(torch.bfloat16)
    k = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    v = (torch.randn(T, HKV, D, generator=g, device=dev) * 0.5).to(torch.bfloat16)
    # The whole pass: prefixes from the cache, every new row extend.
    whole_idx = slots[:P]
    # The second micro-batch: request 0's first `head` new rows are cached (prefix)
    # as the first micro-batch stored them; its K/V rows still ride as extend.
    p0 = prefix_lens[0]
    head_slots = slots[P : P + head]
    k_buf[head_slots] = k[:head].to(kv_dtype)
    v_buf[head_slots] = v[:head].to(kv_dtype)
    split_idx = torch.cat([whole_idx[:p0], head_slots, whole_idx[p0:]])
    split_prefix = [p0 + head] + list(prefix_lens[1:])
    split_extend = [extend_lens[0] - head] + list(extend_lens[1:])
    return q, k, v, k_buf, v_buf, whole_idx, split_idx, split_prefix, split_extend


def _indptr(lens, dev="cuda"):
    return torch.tensor([0] + torch.tensor(lens).cumsum(0).tolist(), dtype=torch.int32, device=dev)


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize("window", [-1, 511])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens,head",
    [([0], [4096], 2048), ([70000, 0], [2600, 900], 300), ([100, 50], [700, 64], 650)],
)
def test_triton_extend_kv_head(kv_dtype, window, prefix_lens, extend_lens, head):
    from sglang.kernels.ops.attention.extend_attention import extend_attention_fwd

    q, k, v, k_buf, v_buf, whole_idx, split_idx, split_prefix, split_extend = _case(
        prefix_lens, extend_lens, head, kv_dtype
    )
    scale = D**-0.5
    ref = torch.empty_like(q)
    extend_attention_fwd(q, k, v, ref, k_buf, v_buf, _indptr(extend_lens), _indptr(prefix_lens), whole_idx,
                         None, True, None, max(extend_lens), 1.0, 1.0, sm_scale=scale,
                         sliding_window_size=window)
    qs = q[head:]
    out = torch.empty_like(qs)
    extend_attention_fwd(qs, k, v, out, k_buf, v_buf, _indptr(split_extend), _indptr(split_prefix), split_idx,
                         None, True, None, max(split_extend), 1.0, 1.0, sm_scale=scale,
                         sliding_window_size=window, extend_kv_indptr=_indptr(extend_lens))
    want = ref[head:].float()
    rel = (out.float() - want).norm() / want.norm()
    assert rel < 3e-3, rel


@pytest.mark.parametrize("kv_dtype", [torch.bfloat16, torch.float8_e4m3fn])
@pytest.mark.parametrize(
    "prefix_lens,extend_lens,head",
    [([0], [4096], 2048), ([70000, 0], [2600, 900], 300), ([100, 50], [700, 64], 650)],
)
def test_prefix_split_kv_head(kv_dtype, prefix_lens, extend_lens, head):
    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _Plan,
        extend_attention_prefix_split,
    )

    q, k, v, k_buf, v_buf, whole_idx, split_idx, split_prefix, split_extend = _case(
        prefix_lens, extend_lens, head, kv_dtype
    )
    scale = D**-0.5
    ref = torch.empty_like(q)
    extend_attention_prefix_split(q, k, v, ref, k_buf, v_buf, whole_idx, _Plan(prefix_lens, extend_lens, "cuda"),
                                  1.0, 1.0, scale)
    qs = q[head:]
    out = torch.empty_like(qs)
    extend_attention_prefix_split(qs, k, v, out, k_buf, v_buf, split_idx,
                                  _Plan(split_prefix, split_extend, "cuda", head), 1.0, 1.0, scale)
    want = ref[head:].float()
    rel = (out.float() - want).norm() / want.norm()
    assert rel < 3e-3, rel


@pytest.mark.parametrize(
    "prefix_lens,extend_lens,head,reused",
    [([70000, 0], [2600, 900], 300, True), ([20000], [4096], 2048, True), ([100, 50], [700, 64], 650, False)],
)
def test_prefix_split_reuses_first_micro_batch_prefix(prefix_lens, extend_lens, head, reused):
    """The second micro-batch attends over the first's BF16 prefix K/V, handed
    over by the backend, with the bits of gathering it again."""
    from types import SimpleNamespace

    from sglang.kernels.ops.attention.prefix_split_flash_attention import (
        _Plan,
        extend_attention_prefix_split,
    )
    from sglang.srt.batch_overlap.prefill_micro_batches import MicroBatchKV
    from sglang.srt.layers.attention.triton_backend import TritonAttnBackend

    q, k, v, k_buf, v_buf, whole_idx, split_idx, split_prefix, split_extend = _case(
        prefix_lens, extend_lens, head, torch.float8_e4m3fn
    )
    scale = D**-0.5
    layer = SimpleNamespace(layer_id=7)
    link = MicroBatchKV()
    first = SimpleNamespace(micro_batch_kv=link, micro_batch_index=0)
    second = SimpleNamespace(micro_batch_kv=link, micro_batch_index=1)
    p0 = prefix_lens[0]
    # split_extend_batch sets this on both micro-batches when the cut request holds all of the
    # second's prefix keys.
    batch = SimpleNamespace(micro_batch_prefix_rows=p0 if not any(prefix_lens[1:]) else None)
    assert bool(batch.micro_batch_prefix_rows) == reused
    prefix_kv = extend_attention_prefix_split(q[:head], k[:head], v[:head], torch.empty_like(q[:head]), k_buf,
                                              v_buf, whole_idx[:p0], _Plan([p0], [head], "cuda"), 1.0, 1.0, scale)
    TritonAttnBackend._share_prefix_kv(first, layer, batch, prefix_kv)
    qs = q[head:]
    plan = _Plan(split_prefix, split_extend, "cuda", head)
    shared = TritonAttnBackend._reused_prefix_kv(second, layer, batch)
    assert (shared is not None) == reused and link.prefix is None
    gathered, out = torch.empty_like(qs), torch.empty_like(qs)
    extend_attention_prefix_split(qs, k, v, gathered, k_buf, v_buf, split_idx, plan, 1.0, 1.0, scale)
    extend_attention_prefix_split(qs, k, v, out, k_buf, v_buf, split_idx, plan, 1.0, 1.0, scale, shared)
    assert torch.equal(out.view(torch.int16), gathered.view(torch.int16))
