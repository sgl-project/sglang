from types import SimpleNamespace

import pytest
import torch
import triton
import triton.language as tl

from sglang.kernels.ops.attention.glm_loop_fp8_dual_bank_decode_h64 import (
    sparse_mla_dual_bank_decode_fp8_h64,
)
from sglang.srt.layers.attention.dsa.dsa_loop import (
    FUSED_H64_SINGLE_BANK_MAX_ROWS,
    FUSED_H64_SPLITS,
    FUSED_H64_SPLITS_SM107,
    fused_h64_decode_applies,
)
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.test.ci.ci_register import register_cuda_ci

register_cuda_ci(est_time=120, stage="base-b-kernel-unit", runner_config="4-gpu-b200")

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available()
    or torch.cuda.get_device_capability() not in ((10, 0), (10, 3), (10, 7)),
    reason="the fused 64-head FP8 decode needs SM100 / SM103 / SM107",
)

HEADS, D_LATENT, KV_DIM = 64, 512, 576
TOPK, WINDOW = 2048, 128
SM_SCALE = KV_DIM**-0.5
CONTEXT = 32768
# P is rounded to e4m3: against fp32 attention on the same e4m3 query a row is 2-4% off in
# relative L2 on this data, whatever the launch config.
ROW_TOL = 0.06


def _call(*, rows: int, dual: bool, gen: torch.Generator):
    def pool():
        kv = torch.randn(CONTEXT + 64, KV_DIM, generator=gen, device="cuda") * 0.5
        return kv.to(torch.float8_e4m3fn)

    q = torch.randn(rows, HEADS, KV_DIM, generator=gen, device="cuda") * 0.5
    call = dict(
        q=q.to(torch.float8_e4m3fn),
        kv_a=pool(),
        idx_a=torch.stack(
            [
                torch.randperm(CONTEXT, generator=gen, device="cuda")[:TOPK]
                for _ in range(rows)
            ]
        ).to(torch.int32),
        kv_b=None,
        idx_b=None,
        valid_rows=None,
    )
    if dual:
        pos = torch.arange(CONTEXT - rows, CONTEXT, device="cuda")
        off = torch.arange(-(WINDOW - 1), 1, device="cuda")
        call["kv_b"] = pool()
        call["idx_b"] = (pos[:, None] + off[None, :]).to(torch.int32)
        call["valid_rows"] = torch.ones(rows, dtype=torch.bool, device="cuda")
    return call


def _reference(call) -> torch.Tensor:
    """fp32 softmax over both banks' keys with the e4m3 query; invalid rows are zero."""
    q = call["q"].float()
    outs = []
    for r in range(q.shape[0]):
        banks = [(call["kv_a"], call["idx_a"])]
        if call["idx_b"] is not None:
            banks.append((call["kv_b"], call["idx_b"]))
        k = torch.cat([kv[idx[r].clamp(min=0).long()].float() for kv, idx in banks])
        mask = torch.cat([idx[r] >= 0 for _, idx in banks])
        s = (q[r] @ k.T * SM_SCALE).masked_fill(~mask[None, :], float("-inf"))
        o = torch.softmax(s, dim=-1) @ k[:, :D_LATENT]
        valid = call["valid_rows"] is None or bool(call["valid_rows"][r])
        outs.append(o if valid else torch.zeros_like(o))
    return torch.stack(outs)


def _assert_close(out: torch.Tensor, ref: torch.Tensor):
    assert torch.isfinite(out.float()).all()
    err = (out.float() - ref).flatten(1).norm(dim=1)
    scale = ref.flatten(1).norm(dim=1).clamp(min=1e-6)
    assert (err / scale).max().item() < ROW_TOL, (err / scale).tolist()


# Every (rows, splits, tile keys, stages) either dispatch table launches, on any SM10x.
CONFIGS = sorted(set(FUSED_H64_SPLITS) | set(FUSED_H64_SPLITS_SM107))


def _skip_without_oversized_smem(tile_keys: int, stages: int):
    # Over 256 keys in flight the plan is past 227 KB: SM107's oversized shared memory only.
    if tile_keys * stages > 256 and torch.cuda.get_device_capability() != (10, 7):
        pytest.skip("needs SM107's oversized shared memory")


@pytest.mark.parametrize("rows,splits,tile_keys,stages", CONFIGS)
@pytest.mark.parametrize("dual", [False, True])
def test_every_launch_config_matches_reference(rows, splits, tile_keys, stages, dual):
    _skip_without_oversized_smem(tile_keys, stages)
    gen = torch.Generator(device="cuda").manual_seed(rows * 100 + splits + dual)
    call = _call(rows=rows, dual=dual, gen=gen)
    out = sparse_mla_dual_bank_decode_fp8_h64(
        sm_scale=SM_SCALE, splits=splits, tile_keys=tile_keys, stages=stages, **call
    )
    _assert_close(out, _reference(call))


@pytest.mark.parametrize("rows,splits,tile_keys,stages", CONFIGS)
@pytest.mark.parametrize("dual", [False, True])
def test_masked_keys_and_invalid_rows(rows, splits, tile_keys, stages, dual):
    _skip_without_oversized_smem(tile_keys, stages)
    gen = torch.Generator(device="cuda").manual_seed(rows + splits)
    call = _call(rows=rows, dual=dual, gen=gen)
    call["idx_a"][:, ::7] = -1
    call["idx_a"][0, :1024] = -1
    call["valid_rows"] = torch.ones(rows, dtype=torch.bool, device="cuda")
    call["valid_rows"][rows // 2] = False
    # A padding row's slots, as serving builds them, all point at the reserved slot 0.
    call["idx_a"][rows // 2] = 0
    if dual:
        call["idx_b"][:, :5] = -1
        call["idx_b"][rows // 2] = 0
    out = sparse_mla_dual_bank_decode_fp8_h64(
        sm_scale=SM_SCALE, splits=splits, tile_keys=tile_keys, stages=stages, **call
    )
    assert (out[rows // 2] == 0).all()
    _assert_close(out, _reference(call))


@triton.jit
def _late_copy(dst_a, src_a, n_a, dst_b, src_b, n_b, spin, BLOCK: tl.constexpr):
    # Lets the dependent launch at once, then copies after ~spin dependent FMAs.
    tl.extra.cuda.gdc_launch_dependents()
    acc = tl.program_id(0).to(tl.float32)
    for _ in range(spin):
        acc = acc * 0.999 + 1.0
    offs = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    keep = acc > -1.0
    tl.store(
        dst_a + offs, tl.load(src_a + offs, mask=offs < n_a), mask=(offs < n_a) & keep
    )
    tl.store(
        dst_b + offs, tl.load(src_b + offs, mask=offs < n_b), mask=(offs < n_b) & keep
    )


@pytest.mark.parametrize("rows,splits,tile_keys,stages", CONFIGS)
@pytest.mark.parametrize("dual", [False, True])
def test_pdl_reads_what_the_previous_kernel_writes(
    rows, splits, tile_keys, stages, dual
):
    """Under PDL the previous kernel may still be writing Q and the current token's
    KV rows (bank B's window; on a single-bank call, rows in bank A's Top-K)."""
    _skip_without_oversized_smem(tile_keys, stages)
    gen = torch.Generator(device="cuda").manual_seed(rows * 10 + splits + dual)
    call = _call(rows=rows, dual=dual, gen=gen)
    current = slice(CONTEXT - rows, CONTEXT)
    bank = "kv_b" if dual else "kv_a"
    if not dual:
        call["idx_a"][:, 0] = torch.arange(CONTEXT - rows, CONTEXT, device="cuda")
    run = dict(sm_scale=SM_SCALE, splits=splits, tile_keys=tile_keys, stages=stages)
    expected = sparse_mla_dual_bank_decode_fp8_h64(**run, **call)

    q_src, kv_src = call["q"].clone(), call[bank][current].clone()
    call["q"].view(torch.uint8).fill_(0x7E)  # e4m3 448
    call[bank][current].view(torch.uint8).fill_(0x7E)
    q_bytes, kv_bytes = call["q"].view(torch.uint8), call[bank].view(torch.uint8)
    n_q, n_kv, block = q_bytes.numel(), rows * KV_DIM, 1024
    _late_copy[(triton.cdiv(max(n_q, n_kv), block),)](
        q_bytes,
        q_src.view(torch.uint8),
        n_q,
        kv_bytes[current],
        kv_src.view(torch.uint8),
        n_kv,
        20000,
        BLOCK=block,
    )
    out = sparse_mla_dual_bank_decode_fp8_h64(**run, **call, use_pdl=True)
    assert torch.equal(out, expected)


@pytest.mark.parametrize(
    "rows,splits,tile_keys,stages",
    [(64, 2, 128, 2), (128, 1, 128, 2), (256, 1, 128, 2)],
)
@pytest.mark.parametrize("dual", [False, True])
def test_high_bs_cuda_graph_replay(rows, splits, tile_keys, stages, dual):
    gen = torch.Generator(device="cuda").manual_seed(900 + rows + splits + int(dual))
    call = _call(rows=rows, dual=dual, gen=gen)
    run = dict(sm_scale=SM_SCALE, splits=splits, tile_keys=tile_keys, stages=stages)
    sparse_mla_dual_bank_decode_fp8_h64(**run, **call)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        out = sparse_mla_dual_bank_decode_fp8_h64(**run, **call)
    call["q"].copy_(
        (torch.randn(rows, HEADS, KV_DIM, generator=gen, device="cuda") * 0.5).to(
            torch.float8_e4m3fn
        )
    )
    if dual:
        call["valid_rows"][0] = False
        call["valid_rows"][-1] = False
    graph.replay()
    torch.cuda.synchronize()
    if dual:
        assert (out[0] == 0).all()
        assert (out[-1] == 0).all()
        _assert_close(out[1:-1], _reference(call)[1:-1])
    else:
        _assert_close(out, _reference(call))


def test_high_bs_dispatch_bounds():
    backend = SimpleNamespace(
        loop_fused_h64_decode=True,
        dsa_index_kpool=1,
        attn_dcp_size=1,
        device_sm_major=10,
        kv_cache_dtype=torch.float8_e4m3fn,
        kv_cache_dim=576,
    )
    batch = SimpleNamespace(forward_mode=ForwardMode.TARGET_VERIFY)
    single_layer = SimpleNamespace(
        loop_split_decode=True,
        tp_q_head_num=64,
        v_head_dim=512,
        loop_prefix_layer_id=None,
    )
    dual_layer = SimpleNamespace(
        loop_split_decode=True,
        tp_q_head_num=64,
        v_head_dim=512,
        loop_prefix_layer_id=0,
    )
    assert fused_h64_decode_applies(
        backend,
        layer=single_layer,
        forward_batch=batch,
        rows=FUSED_H64_SINGLE_BANK_MAX_ROWS,
        k_scale=1.0,
    )
    assert not fused_h64_decode_applies(
        backend,
        layer=single_layer,
        forward_batch=batch,
        rows=FUSED_H64_SINGLE_BANK_MAX_ROWS + 1,
        k_scale=1.0,
    )
    assert fused_h64_decode_applies(
        backend,
        layer=dual_layer,
        forward_batch=batch,
        rows=FUSED_H64_SPLITS[-1][0],
        k_scale=1.0,
    )
    assert not fused_h64_decode_applies(
        backend,
        layer=dual_layer,
        forward_batch=batch,
        rows=FUSED_H64_SPLITS[-1][0] + 1,
        k_scale=1.0,
    )


if __name__ == "__main__":
    import sys

    sys.exit(pytest.main([__file__]))
