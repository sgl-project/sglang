"""The Triton decode, extend and verify kernels read a KV row wherever its view
puts it.

The same rows as a flat buffer, as the K and V columns of (page, token)-major
entries, and as the K and V regions of (page, layer)-major pages must give
bit-identical attention: only the address of a row differs between them.
"""

import pytest
import torch

from sglang.kernels.ops.attention.decode_attention import decode_attention_fwd
from sglang.kernels.ops.attention.extend_attention import (
    extend_attention_fwd,
    extend_attention_fwd_unified,
)
from sglang.kernels.ops.attention.verify_mla import verify_shared_kv_fwd
from sglang.kernels.ops.attention.verify_mla_draft import verify_mla_draft_fwd
from sglang.kernels.ops.attention.verify_splitkv import verify_splitkv_fwd
from sglang.kernels.ops.kvcache.paged_rows import kernel_page_size
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=70, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=90, stage="base-a-jit-kernel-unit", runner_config="amd")

_DEVICE, _DTYPE = "cuda", torch.bfloat16
_PAGE, _PAGES, _H_KV, _D = 16, 12, 2, 64
_TOKENS = _PAGE * _PAGES


def _placements(k_rows: torch.Tensor, v_rows: torch.Tensor) -> dict:
    """``(k, v)`` views of the same ``[tokens, heads, dim]`` rows, by placement."""
    k_row, v_row = k_rows[0].numel(), v_rows[0].numel()
    entries = torch.zeros(_TOKENS, k_row + v_row + 16, dtype=_DTYPE, device=_DEVICE)
    entries[:, :k_row] = k_rows.view(_TOKENS, k_row)
    entries[:, k_row : k_row + v_row] = v_rows.view(_TOKENS, v_row)
    k_region, v_region = _PAGE * k_row, _PAGE * v_row
    pages = torch.zeros(_PAGES, k_region + v_region + 64, dtype=_DTYPE, device=_DEVICE)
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
