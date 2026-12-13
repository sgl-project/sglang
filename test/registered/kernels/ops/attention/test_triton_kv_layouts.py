"""The Triton decode, extend, verify and draft kernels and the DLLM pack read a
KV row wherever its view puts it.

The same rows as a flat buffer, as the K and V columns of (page, token)-major
entries, and as the K and V regions of (page, layer)-major pages must give
bit-identical attention: only the address of a row differs between them.
"""

import pytest
import torch

from sglang.kernels.ops.attention import dflash_draft_swa_verify
from sglang.kernels.ops.attention import extend_attention as extend_module
from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.dllm_kv_pack import pack_prefix_current
from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd
from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd
from sglang.kernels.ops.kvcache.paged_rows import kernel_page_size
from sglang.kernels.ops.quantization.fp8_kernel import fp8_dtype
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=80, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=120, stage="base-a-jit-kernel-unit", runner_config="amd")

_DEVICE, _DTYPE = "cuda", torch.bfloat16
_IS_HIP = torch.version.hip is not None
_PAGE, _PAGES, _H_KV, _D = 16, 12, 2, 64
_TOKENS = _PAGE * _PAGES


def _placements(k_rows: torch.Tensor, v_rows: torch.Tensor) -> dict:
    """``(k, v)`` views of the same ``[tokens, heads, dim]`` rows, by placement."""
    k_row, v_row = k_rows[0].numel(), v_rows[0].numel()
    dtype = k_rows.dtype
    entries = torch.zeros(_TOKENS, k_row + v_row + 16, dtype=dtype, device=_DEVICE)
    entries[:, :k_row] = k_rows.view(_TOKENS, k_row)
    entries[:, k_row : k_row + v_row] = v_rows.view(_TOKENS, v_row)
    k_region, v_region = _PAGE * k_row, _PAGE * v_row
    pages = torch.zeros(_PAGES, k_region + v_region + 64, dtype=dtype, device=_DEVICE)
    pages[:, :k_region] = k_rows.view(_PAGES, k_region)
    pages[:, k_region : k_region + v_region] = v_rows.view(_PAGES, v_region)
    return {
        "flat": (k_rows, v_rows),
        "token_major": (
            entries[:, :k_row].view(k_rows.shape),
            entries[:, k_row : k_row + v_row].view(v_rows.shape),
        ),
        "layer_major": (
            pages[:, :k_region].view(_PAGES, _PAGE, *k_rows.shape[1:]),
            pages[:, k_region : k_region + v_region].view(
                _PAGES, _PAGE, *v_rows.shape[1:]
            ),
        ),
    }


# Only the layer-major placement's pages are not packed: its rows sit a real
# page stride apart, which the kernels must follow.
_VIEW_PAGE_SIZE = {"flat": 1, "token_major": 1, "layer_major": _PAGE}


def _kv_rows(seed: int):
    gen = torch.Generator(device=_DEVICE).manual_seed(seed)
    shape = (_TOKENS, _H_KV, _D)
    k = torch.randn(shape, generator=gen, device=_DEVICE, dtype=torch.float32)
    v = torch.randn(shape, generator=gen, device=_DEVICE, dtype=torch.float32)
    return k.to(_DTYPE), v.to(_DTYPE), gen


def _indices(seq_lens: list[int], gen: torch.Generator):
    """CSR rows of distinct token ids, slot 0 left out as the padding sink."""
    ids = torch.randperm(_TOKENS - 1, generator=gen, device=_DEVICE)[: sum(seq_lens)]
    indptr = torch.zeros(len(seq_lens) + 1, dtype=torch.int32, device=_DEVICE)
    indptr[1:] = torch.cumsum(torch.tensor(seq_lens, device=_DEVICE), 0)
    return indptr, (ids + 1).to(torch.int64)


def _run_each_placement(k_rows, v_rows, run) -> dict:
    outputs = {}
    for name, (k, v) in _placements(k_rows, v_rows).items():
        assert kernel_page_size(k, v) == _VIEW_PAGE_SIZE[name], name
        outputs[name] = run(k, v)
    return outputs


def _assert_all_equal(outputs: dict) -> None:
    for name, out in outputs.items():
        assert torch.equal(out, outputs["flat"]), f"{name} differs from flat"


@pytest.mark.parametrize("h_q", [_H_KV, 4 * _H_KV])
def test_decode_reads_every_placement_bit_identically(h_q: int):
    k_rows, v_rows, gen = _kv_rows(seed=h_q)
    seq_lens = [37, 5, 70]
    batch, max_kv_splits = len(seq_lens), 8
    kv_indptr, kv_indices = _indices(seq_lens, gen)
    q = torch.randn(batch, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)

    def run(k, v):
        o = torch.zeros(batch, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        decode_attention_fwd(
            q,
            k,
            v,
            o,
            kv_indptr,
            kv_indices,
            torch.empty(batch, h_q, max_kv_splits, _D, device=_DEVICE),
            torch.empty(batch, h_q, max_kv_splits, device=_DEVICE),
            torch.full((batch,), 4, dtype=torch.int32, device=_DEVICE),
            max_kv_splits,
            _D**-0.5,
            1.0,
            1.0,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


def test_extend_reads_every_placement_bit_identically():
    k_rows, v_rows, gen = _kv_rows(seed=7)
    prefix_lens, extend_lens = [20, 0, 33], [9, 14, 1]
    h_q = 4 * _H_KV
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
    num_extend = sum(extend_lens)
    q = torch.randn(num_extend, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)
    k_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)
    v_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)

    def run(k, v):
        o = torch.zeros(num_extend, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        extend_attention_fwd(
            q,
            k_extend.to(_DTYPE),
            v_extend.to(_DTYPE),
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            max(extend_lens),
            1.0,
            1.0,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


def test_unified_extend_reads_every_placement_bit_identically():
    k_rows, v_rows, gen = _kv_rows(seed=11)
    prefix_lens, extend_lens = [20, 0, 33], [9, 14, 1]
    h_q = 4 * _H_KV
    kv_indptr, kv_indices = _indices(
        [p + e for p, e in zip(prefix_lens, extend_lens)], gen
    )
    qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
    num_extend = sum(extend_lens)
    q = torch.randn(num_extend, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)
    prefix = torch.tensor(prefix_lens, dtype=torch.int32, device=_DEVICE)

    def run(k, v):
        o = torch.zeros(num_extend, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        extend_attention_fwd_unified(
            q,
            o,
            k,
            v,
            1.0,
            1.0,
            qo_indptr,
            kv_indptr,
            kv_indices,
            prefix,
            max(extend_lens),
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


# Each verify entry point with (query heads, KV heads, head dim, V head dim) it serves:
# per-head split-KV on GQA rows; grouped heads on GQA rows and on MLA latent rows.
_VERIFY_CASES = {
    "split_kv": (verify_splitkv_fwd, (4 * _H_KV, _H_KV, _D, _D)),
    "grouped_gqa": (verify_shared_kv_fwd, (4 * _H_KV, _H_KV, _D, _D)),
    "grouped_mla": (verify_shared_kv_fwd, (8, 1, 576, 512)),
    "mla_draft": (verify_mla_draft_fwd, (8, 1, 576, 512)),
}


@pytest.mark.parametrize("case", sorted(_VERIFY_CASES))
def test_verify_reads_every_placement_bit_identically(case: str):
    verify_fwd, (h_q, h_kv, d, dv) = _VERIFY_CASES[case]
    gen = torch.Generator(device=_DEVICE).manual_seed(d + h_kv)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=_DEVICE).to(_DTYPE)

    k_rows, v_rows = randn(_TOKENS, h_kv, d), randn(_TOKENS, h_kv, dv)
    # A topk-1 verify: every request checks the same number of draft tokens.
    prefix_lens, num_draft_per_req = [37, 70, 5], 4
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    num_draft = len(prefix_lens) * num_draft_per_req
    qo_indptr = torch.arange(
        0, num_draft + 1, num_draft_per_req, dtype=torch.int32, device=_DEVICE
    )
    q = randn(num_draft, h_q, d)
    k_draft, v_draft = randn(num_draft, h_kv, d), randn(num_draft, h_kv, dv)

    def run(k, v):
        o = torch.zeros(num_draft, h_q, dv, dtype=_DTYPE, device=_DEVICE)
        served = verify_fwd(
            q,
            k_draft,
            v_draft,
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            num_draft_per_req,
            1.0,
            1.0,
            sm_scale=d**-0.5,
        )
        assert served, "the verify kernel declined a placement it reads"
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


def test_dflash_draft_window_verify_reads_every_placement_bit_identically():
    k_rows, v_rows, gen = _kv_rows(seed=13)
    # A window shorter than the longest prefix: its keys start mid-prefix.
    prefix_lens, num_draft_per_req, window = [37, 70, 5], 4, 40
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    num_draft = len(prefix_lens) * num_draft_per_req
    qo_indptr = torch.arange(
        0, num_draft + 1, num_draft_per_req, dtype=torch.int32, device=_DEVICE
    )
    h_q = 4 * _H_KV
    q = torch.randn(num_draft, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)
    k_draft = torch.randn(num_draft, _H_KV, _D, generator=gen, device=_DEVICE)
    v_draft = torch.randn(num_draft, _H_KV, _D, generator=gen, device=_DEVICE)
    k_draft, v_draft = k_draft.to(_DTYPE), v_draft.to(_DTYPE)

    def run(k, v):
        assert dflash_draft_swa_verify.can_handle(
            q,
            k_draft,
            v_draft,
            k,
            v,
            qo_indptr,
            num_draft_per_req,
            causal=True,
            sinks=None,
            logit_cap=0.0,
            xai_temperature_len=None,
            score_mod=None,
        ), "the draft window verify kernel declined a placement it reads"
        o = torch.zeros(num_draft, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        dflash_draft_swa_verify.draft_swa_verify_fwd(
            q,
            k_draft,
            v_draft,
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            num_draft_per_req,
            _D**-0.5,
            window,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


@pytest.mark.skipif(not _IS_HIP, reason="the kernel launches with AMD-only options")
def test_dflash_block_splitkv_reads_every_placement_bit_identically(monkeypatch):
    # The DFlash draft block shape: 8 query rows x 8 heads per KV head, head dim
    # 128, non-causal, over an FP8 prefix.
    gen = torch.Generator(device=_DEVICE).manual_seed(17)

    def randn(*shape, dtype=_DTYPE):
        return torch.randn(*shape, generator=gen, device=_DEVICE).to(dtype)

    h_kv, d, rows = _H_KV, 128, 8
    k_rows = randn(_TOKENS, h_kv, d, dtype=torch.float8_e4m3fn)
    v_rows = randn(_TOKENS, h_kv, d, dtype=torch.float8_e4m3fn)
    prefix_lens = [37, 70, 5]
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    num_q = len(prefix_lens) * rows
    qo_indptr = torch.arange(0, num_q + 1, rows, dtype=torch.int32, device=_DEVICE)
    q = randn(num_q, 8 * h_kv, d)
    k_block, v_block = randn(num_q, h_kv, d), randn(num_q, h_kv, d)

    splitkv, launches = extend_module.dflash_block_splitkv, []

    def recording_splitkv(*args, **kwargs):
        launches.append(args)
        return splitkv(*args, **kwargs)

    monkeypatch.setattr(extend_module, "_use_dflash_block_splitkv", True)
    monkeypatch.setattr(extend_module, "dflash_block_splitkv", recording_splitkv)

    def run(k, v):
        o = torch.zeros(num_q, 8 * h_kv, d, dtype=_DTYPE, device=_DEVICE)
        before = len(launches)
        extend_attention_fwd(
            q,
            k_block,
            v_block,
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            False,
            None,
            rows,
            1.0,
            1.0,
            page_size=_PAGE,
        )
        assert len(launches) == before + 1, "extend left the DFlash split-KV path"
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


def test_dllm_pack_reads_every_placement_bit_identically():
    k_rows, v_rows, gen = _kv_rows(seed=19)
    prefix_lens, current_lens = [20, 0, 33], [9, 14, 1]
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    qo_indptr = torch.zeros(len(current_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(current_lens, device=_DEVICE), 0)
    num_current = sum(current_lens)
    k_current = torch.randn(num_current, _H_KV, _D, generator=gen, device=_DEVICE)
    v_current = torch.randn(num_current, _H_KV, _D, generator=gen, device=_DEVICE)
    k_current, v_current = k_current.to(_DTYPE), v_current.to(_DTYPE)
    max_length = max(p + c for p, c in zip(prefix_lens, current_lens))

    def run(k, v):
        dense = torch.zeros(
            2, sum(prefix_lens) + num_current, _H_KV, _D, dtype=_DTYPE, device=_DEVICE
        )
        cu_seqlens = torch.zeros_like(qo_indptr)
        pack_prefix_current(
            k_current,
            v_current,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            dense[0],
            dense[1],
            cu_seqlens,
            max_length,
        )
        return dense

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


@pytest.mark.skipif(not _IS_HIP, reason="Inkling2's relative-bias kernels are ROCm's")
@pytest.mark.parametrize("kernel", ["rel_extend", "rel_verify"])
def test_inkling2_relative_bias_reads_every_placement_bit_identically(kernel: str):
    from sglang.kernels.ops.attention import inkling2_attn_hip

    k_rows, v_rows, gen = _kv_rows(seed=23)
    if kernel == "rel_extend":
        attention, prefix_lens, extend_lens = (
            inkling2_attn_hip.rel_extend_attention,
            [20, 0, 33],
            [9, 14, 1],
        )
    else:
        attention, prefix_lens, extend_lens = (
            inkling2_attn_hip.rel_verify_attention,
            [37, 70, 5],
            [4, 4, 4],
        )
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
    num_extend, h_q = sum(extend_lens), 4 * _H_KV

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=_DEVICE).to(_DTYPE)

    q = randn(num_extend, h_q, _D)
    k_extend, v_extend = randn(num_extend, _H_KV, _D), randn(num_extend, _H_KV, _D)
    rel_bias = randn(num_extend, h_q, 32)

    def run(k, v):
        o = torch.zeros(num_extend, h_q, _D, dtype=torch.float32, device=_DEVICE)
        lse = torch.zeros(num_extend, h_q, dtype=torch.float32, device=_DEVICE)
        attention(
            q,
            k_extend,
            v_extend,
            k,
            v,
            rel_bias,
            o,
            lse,
            qo_indptr,
            kv_indptr,
            kv_indices,
            max(extend_lens),
            _D**-0.5,
            page_size=_PAGE,
        )
        return torch.cat([o.flatten(), lse.flatten()])

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


def test_windowed_extend_with_sinks_reads_every_placement_bit_identically():
    """The two-stage extend kernel as gpt-oss-20b's sliding-window layers run it:
    keys past the window masked out of each query's row, each head's sink in
    its softmax."""
    k_rows, v_rows, gen = _kv_rows(seed=29)
    # A window shorter than two of the prefixes: their keys start mid-prefix.
    prefix_lens, extend_lens, window = [40, 0, 70], [9, 14, 3], 24
    h_q = 4 * _H_KV
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
    num_extend = sum(extend_lens)
    q = torch.randn(num_extend, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)
    k_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)
    v_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)
    sinks = torch.randn(h_q, generator=gen, device=_DEVICE)

    def run(k, v):
        o = torch.zeros(num_extend, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        extend_attention_fwd(
            q,
            k_extend.to(_DTYPE),
            v_extend.to(_DTYPE),
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            max(extend_lens),
            1.0,
            1.0,
            sliding_window_size=window,
            sinks=sinks,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


@pytest.mark.parametrize("case", ["sinks", "one_request"])
def test_decode_with_sinks_or_alone_reads_every_placement_bit_identically(case: str):
    """Decode with each head's sink, as gpt-oss-20b runs it, and decode of one
    request alone, as greedy requests sent one at a time run it: on sm90, sm100
    and sm103 that reads V tokens-last."""
    k_rows, v_rows, gen = _kv_rows(seed=31)
    seq_lens = [37, 5, 70] if case == "sinks" else [70]
    batch, max_kv_splits, h_q = len(seq_lens), 8, 4 * _H_KV
    kv_indptr, kv_indices = _indices(seq_lens, gen)
    q = torch.randn(batch, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)
    sinks = torch.randn(h_q, generator=gen, device=_DEVICE)

    def run(k, v):
        o = torch.zeros(batch, h_q, _D, dtype=_DTYPE, device=_DEVICE)
        decode_attention_fwd(
            q,
            k,
            v,
            o,
            kv_indptr,
            kv_indices,
            torch.empty(batch, h_q, max_kv_splits, _D, device=_DEVICE),
            torch.empty(batch, h_q, max_kv_splits, device=_DEVICE),
            torch.full((batch,), 4, dtype=torch.int32, device=_DEVICE),
            max_kv_splits,
            _D**-0.5,
            1.0,
            1.0,
            sinks=sinks if case == "sinks" else None,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))


# MLA's latent row: 512 values, then the 64-wide RoPE part; V is the first 512.
_LATENT, _LATENT_V = 576, 512


def _run_each_latent_placement(rows: torch.Tensor, run) -> dict:
    """`_run_each_placement` for ``[tokens, 1, 576]`` latent rows, whose V is
    the first 512 values of each row at the row's own stride, as `MLAView`
    hands them out."""
    width = rows.shape[-1]
    entries = torch.zeros(_TOKENS, width + 16, dtype=rows.dtype, device=_DEVICE)
    entries[:, :width] = rows.view(_TOKENS, width)
    region = _PAGE * width
    pages = torch.zeros(_PAGES, region + 64, dtype=rows.dtype, device=_DEVICE)
    pages[:, :region] = rows.view(_PAGES, region)
    placed = {
        "flat": rows,
        "token_major": entries[:, :width].view(_TOKENS, 1, width),
        "layer_major": pages[:, :region].view(_PAGES, _PAGE, 1, width),
    }
    outputs = {}
    for name, k in placed.items():
        v = k[..., :_LATENT_V]
        assert kernel_page_size(k, v) == _VIEW_PAGE_SIZE[name], name
        outputs[name] = run(k, v)
    return outputs


def test_latent_extend_and_decode_read_every_placement_bit_identically():
    """MLA's latent rows through the two-stage extend kernel, whose RoPE part
    takes its ``BLOCK_DPE`` path, and through MLA decode, which reads V out of
    the K tile it loaded."""
    gen = torch.Generator(device=_DEVICE).manual_seed(37)

    def randn(*shape):
        return torch.randn(*shape, generator=gen, device=_DEVICE).to(_DTYPE)

    rows, h_q = randn(_TOKENS, 1, _LATENT), 8
    prefix_lens, extend_lens = [20, 0, 33], [9, 14, 1]
    kv_indptr, kv_indices = _indices(prefix_lens, gen)
    qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
    qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
    num_extend = sum(extend_lens)
    q = randn(num_extend, h_q, _LATENT)
    k_extend = randn(num_extend, 1, _LATENT)
    v_extend = k_extend[..., :_LATENT_V].contiguous()

    def extend(k, v):
        o = torch.zeros(num_extend, h_q, _LATENT_V, dtype=_DTYPE, device=_DEVICE)
        extend_attention_fwd(
            q,
            k_extend,
            v_extend,
            o,
            k,
            v,
            qo_indptr,
            kv_indptr,
            kv_indices,
            None,
            True,
            None,
            max(extend_lens),
            1.0,
            1.0,
            sm_scale=_LATENT**-0.5,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_latent_placement(rows, extend))

    seq_lens = [37, 5, 70]
    batch, max_kv_splits = len(seq_lens), 8
    kv_indptr, kv_indices = _indices(seq_lens, gen)
    q = randn(batch, h_q, _LATENT)

    def decode(k, v):
        o = torch.zeros(batch, h_q, _LATENT_V, dtype=_DTYPE, device=_DEVICE)
        decode_attention_fwd(
            q,
            k,
            v,
            o,
            kv_indptr,
            kv_indices,
            torch.empty(batch, h_q, max_kv_splits, _LATENT_V, device=_DEVICE),
            torch.empty(batch, h_q, max_kv_splits, device=_DEVICE),
            torch.full((batch,), 4, dtype=torch.int32, device=_DEVICE),
            max_kv_splits,
            _LATENT**-0.5,
            1.0,
            1.0,
            has_mla=True,
            page_size=_PAGE,
        )
        return o

    _assert_all_equal(_run_each_latent_placement(rows, decode))


@pytest.mark.parametrize("kernel", ["decode", "extend"])
def test_fp8_rows_read_every_placement_bit_identically(kernel: str):
    """FP8 K/V rows, as ``--kv-cache-dtype fp8_e4m3`` stores them, dequantized
    by the K and V scales each kernel takes."""
    k_rows, v_rows, gen = _kv_rows(seed=41)
    k_rows, v_rows = k_rows.to(fp8_dtype), v_rows.to(fp8_dtype)
    h_q, k_scale, v_scale = 4 * _H_KV, 0.5, 0.25
    if kernel == "decode":
        seq_lens = [37, 5, 70]
        batch, max_kv_splits = len(seq_lens), 8
        kv_indptr, kv_indices = _indices(seq_lens, gen)
        q = torch.randn(batch, h_q, _D, generator=gen, device=_DEVICE).to(_DTYPE)

        def run(k, v):
            o = torch.zeros(batch, h_q, _D, dtype=_DTYPE, device=_DEVICE)
            decode_attention_fwd(
                q,
                k,
                v,
                o,
                kv_indptr,
                kv_indices,
                torch.empty(batch, h_q, max_kv_splits, _D, device=_DEVICE),
                torch.empty(batch, h_q, max_kv_splits, device=_DEVICE),
                torch.full((batch,), 4, dtype=torch.int32, device=_DEVICE),
                max_kv_splits,
                _D**-0.5,
                k_scale,
                v_scale,
                page_size=_PAGE,
            )
            return o

    else:
        prefix_lens, extend_lens = [20, 0, 33], [9, 14, 1]
        kv_indptr, kv_indices = _indices(prefix_lens, gen)
        qo_indptr = torch.zeros(len(extend_lens) + 1, dtype=torch.int32, device=_DEVICE)
        qo_indptr[1:] = torch.cumsum(torch.tensor(extend_lens, device=_DEVICE), 0)
        num_extend = sum(extend_lens)
        q = torch.randn(num_extend, h_q, _D, generator=gen, device=_DEVICE)
        k_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)
        v_extend = torch.randn(num_extend, _H_KV, _D, generator=gen, device=_DEVICE)

        def run(k, v):
            o = torch.zeros(num_extend, h_q, _D, dtype=_DTYPE, device=_DEVICE)
            extend_attention_fwd(
                q.to(_DTYPE),
                k_extend.to(_DTYPE),
                v_extend.to(_DTYPE),
                o,
                k,
                v,
                qo_indptr,
                kv_indptr,
                kv_indices,
                None,
                True,
                None,
                max(extend_lens),
                k_scale,
                v_scale,
                page_size=_PAGE,
            )
            return o

    _assert_all_equal(_run_each_placement(k_rows, v_rows, run))
