"""ROCm Muse Spark SP prefill, the whole last layer on the logits rows (SGLANG_ROCM_MUSE_LAST_LAYER_ROWS) at TP8 /
EP8: a two-layer small-config ``MuseSpark1xModel`` (real Ulysses all-to-alls, norm-gate, O projection, boundary
kernels, router / pooler, fused BF16 Triton experts, unpooler, final norm; the attention kernel itself is stubbed
by a row-local function, since the switch does not touch it) is run on the same three-request SP prefill with the
switch off and on. The logits rows of the final hidden states must agree (bitwise where the dense GEMMs permit,
else to bf16 rounding: the O projection / pooler / unpooler run at another M), every other row of the narrowed
run must be exactly zero, and the slot primitives (``sp_gather_slots``, ``sp_reduce_slots``) are checked over the
real TP group against their full-row counterparts.

Run with ``python test_muse_spark_last_layer_rows_rocm.py`` (relaunches under ``torchrun --nproc_per_node=8``)
on a gfx1250 host.
"""

import os
import zlib
from types import SimpleNamespace

import pytest
import torch
import torch.nn as nn

from sglang.srt.distributed.parallel_state import (
    destroy_distributed_environment,
    destroy_model_parallel,
    get_tp_group,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.runtime_context import reset_context
from sglang.srt.utils import is_hip
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.kernels.utils import multigpu_pytest_main
from sglang.test.test_utils import publish_build_topology

# No CI runner has a gfx1250 GPU: on the mi35x runner this file skips (like the other gfx1250-only tests under
# test/registered); run it by hand on a gfx1250 host (python test_muse_spark_last_layer_rows_rocm.py).
register_amd_ci(est_time=300, stage="base-c", runner_config="large-8-gpu-amd-mi35x")


def _gfx1250() -> bool:
    try:
        from sglang.srt.utils import is_gfx1250_supported

        return bool(is_gfx1250_supported())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not is_hip() or "LOCAL_RANK" not in os.environ or not _gfx1250(),
    reason="run through the eight-GPU torchrun entry point on a gfx1250 ROCm host",
)

WORLD = 8
LENS = (1500, 700, 300)  # 2500 tokens >= SP_MIN_TOKENS; padded 2504, 313 rows per shard
HIDDEN, HEAD_DIM = 2048, 64
#: Relative L2 between the narrowed and the full run's logits rows: the dense GEMMs at another M re-associate
#: (a bf16 rounding per element, ~4e-3); a dropped head block, a wrong slot or a mis-owned row is O(1).
REL_L2_BOUND = 2e-2


@pytest.fixture(scope="module")
def group():
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != WORLD or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires a TP{WORLD} / EP{WORLD} group of {WORLD} GPUs")
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(tp_size=world, ep_size=world, world_rank=rank)
    initialize_model_parallel()
    yield get_tp_group()
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


class _StubAttn(nn.Module):
    """A row-local stand-in for the attention kernel: [tokens, heads * 64] from q and v of the same row."""

    def __init__(self, num_heads, num_kv_heads, head_dim):
        super().__init__()
        self.hq, self.hk, self.d = num_heads, num_kv_heads, head_dim

    def forward(self, q, k, v, forward_batch, save_kv_cache=True, **kwargs):
        n = q.shape[0]
        qh = q.reshape(n, self.hq, self.d).float()
        vh = v.reshape(n, self.hk, self.d).float()
        vh = vh.repeat_interleave(self.hq // self.hk, dim=1)
        return (0.5 * qh + 0.5 * vh).to(torch.bfloat16).reshape(n, self.hq * self.d)


def _config():
    from sglang.srt.configs.muse_spark import MuseSparkTextConfig

    return MuseSparkTextConfig(
        hidden_size=HIDDEN,
        head_dim=HEAD_DIM,
        intermediate_size=2048,
        moe_hidden_size=1024,
        moe_intermediate_size=1024,
        num_attention_heads=16,
        num_key_value_heads=8,
        num_hidden_layers=2,
        num_local_experts=64,
        num_experts_per_tok=8,
        vocab_size=8192,
        max_position_embeddings=8192,
        layer_types=["full_attention", "full_attention"],
        mlp_layer_types=["sparse", "sparse"],
    )


def _init_params(model, rank):
    """Deterministic weights: replicated parameters identical on every rank, TP / EP shards per rank."""
    sharded = ("qkv_proj", "o_proj", "embed_tokens", "experts.")
    with torch.no_grad():
        for name, p in model.named_parameters():
            # the same on every rank (hash() is salted per process)
            seed = zlib.crc32(name.encode())
            if any(s in name for s in sharded):
                seed += 1000003 * (rank + 1)
            gen = torch.Generator(device=p.device).manual_seed(seed)
            if p.dim() >= 2:
                scale = 0.02
            else:
                scale = 0.1
            p.data.copy_(torch.randn(p.shape, device=p.device, generator=gen) * scale)


@pytest.fixture(scope="module")
def model(group):
    from sglang.srt.rocm_muse_spark import model as mm
    from sglang.srt.rocm_muse_spark.layers import (
        MuseSpark1xNormPreservingResidualConnection,
    )
    from sglang.srt.rocm_muse_spark.sequence_parallel import prepare_ulysses

    rank = group.rank_in_group
    dev = torch.device("cuda", torch.cuda.current_device())
    default = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        with torch.device(dev):
            m = mm.MuseSpark1xModel(_config(), None, "model")
    finally:
        torch.set_default_dtype(default)
    _init_params(m, rank)
    for layer in m.layers:
        for residual in (
            layer.post_attention_residual_gate,
            layer.post_feedforward_residual_gate,
        ):
            if isinstance(residual, MuseSpark1xNormPreservingResidualConnection):
                residual.precompute_coefficients()
        prepare_ulysses(layer.self_attn, fp8=False)
        attn = layer.self_attn
        layer.self_attn.attn = _StubAttn(
            attn.num_heads, attn.num_kv_heads, attn.head_dim
        )
    assert m.layers[-1].mlp._is_last_layer and not m.layers[0].mlp._is_last_layer
    assert m._ffn_boundaries is not None
    return m


def _batch(dev):
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode, ForwardMode

    lens = list(LENS)
    return SimpleNamespace(
        forward_mode=ForwardMode.EXTEND,
        extend_seq_lens=torch.tensor(lens, dtype=torch.int64, device=dev),
        extend_seq_lens_cpu=lens,
        extend_prefix_lens_cpu=[0] * len(lens),
        extend_logprob_start_lens_cpu=None,
        return_logprob=False,
        capture_hidden_mode=CaptureHiddenMode.NULL,
        token_indices_to_pool=None,
        multi_item_delimiter_indices=None,
        spec_info=None,
        batch_size=len(lens),
        attn_attend_prefix_cache=False,
        attn_cp_metadata=None,
    )


def _inputs(dev):
    gen = torch.Generator().manual_seed(2024)  # CPU: identical on every rank
    ids = torch.randint(0, 8192, (sum(LENS),), generator=gen).to(dev)
    positions = torch.cat([torch.arange(n) for n in LENS]).to(dev)
    return ids, positions


def _run(model, rows_on: bool):
    from sglang.srt.rocm_muse_spark import model as mm

    dev = torch.device("cuda", torch.cuda.current_device())
    ids, positions = _inputs(dev)
    saved = mm._LAST_LAYER_LOGITS_ROWS, mm._LAST_LAYER_ROWS, mm._SP_ATTN_TAIL
    mm._LAST_LAYER_LOGITS_ROWS = True
    mm._LAST_LAYER_ROWS = rows_on
    # no attention backend here: the tail (tested on one GPU) stays off whatever the
    # host env says
    mm._SP_ATTN_TAIL = False
    try:
        with torch.no_grad():
            out = model(ids, positions, _batch(dev))
    finally:
        mm._LAST_LAYER_LOGITS_ROWS, mm._LAST_LAYER_ROWS, mm._SP_ATTN_TAIL = saved
    torch.cuda.synchronize()
    return out


def _rel_l2(x, ref):
    return ((x.float() - ref.float()).norm() / ref.float().norm()).item()


def test_last_layer_rows_matches_the_full_layer(group, model):
    from sglang.srt.rocm_muse_spark.sequence_parallel import sp_logits_rows

    dev = torch.device("cuda", torch.cuda.current_device())
    logits_rows = sp_logits_rows(_batch(dev))
    assert logits_rows.tolist() == [1499, 2199, 2499]
    full = _run(model, rows_on=False)
    narrow = _run(model, rows_on=True)
    again = _run(model, rows_on=True)
    assert full.shape == narrow.shape == (sum(LENS), HIDDEN)
    assert full.dtype == narrow.dtype == torch.bfloat16
    assert torch.isfinite(full).all() and torch.isfinite(narrow).all()
    # deterministic: the narrowed run repeats bitwise
    assert torch.equal(narrow, again)
    ref, got = full[logits_rows], narrow[logits_rows]
    keep = torch.zeros(sum(LENS), dtype=torch.bool, device=dev)
    keep[logits_rows] = True
    # only the logits rows are computed; the full run writes every row
    other_rows = narrow[~keep]
    assert not other_rows.any(), "non-zero rows outside the logits rows"
    assert full[~keep].abs().sum() > 0
    err = _rel_l2(got, ref)
    bitwise = (got == ref).float().mean().item()
    max_abs = (got.float() - ref.float()).abs().max().item()
    if group.rank_in_group == 0:
        print(
            f"last-layer rows vs full: rel_l2={err:.3e} bitwise_frac={bitwise:.4f} "
            f"max|diff|={max_abs:.3e}",
            flush=True,
        )
    msg = f"rank {group.rank_in_group}: logits rows differ, rel_l2 {err:.3e}"
    assert err <= REL_L2_BOUND, msg
    # every rank gathers the same final hidden states
    gathered = [torch.empty_like(got) for _ in range(WORLD)]
    torch.distributed.all_gather(gathered, got, group=group.device_group)
    for r, g in enumerate(gathered):
        assert torch.equal(g, got), f"rank {r} differs from rank {group.rank_in_group}"


def test_slot_primitives_over_the_group(group):
    from sglang.srt.rocm_muse_spark import sequence_parallel as sp

    dev = torch.device("cuda", torch.cuda.current_device())
    rank = group.rank_in_group
    padded = 2504
    shard = padded // WORLD
    rows = torch.tensor([1499, 2199, 2499, 0, 313, 2503], device=dev)
    shape = sp.SPShape(2500, padded, logits_rows=rows)
    slots = sp.sp_last_rows(shape)
    assert slots.shard_rows == shard
    assert slots.mine.tolist() == [(r // shard) == rank for r in rows.tolist()]
    # the full gathered tensors every rank agrees on, and this rank's shard of them
    gen = torch.Generator(device=dev).manual_seed(5)
    full_x = torch.randn(padded, 64, device=dev, generator=gen).to(torch.bfloat16)
    full_ids = torch.randint(0, 64, (padded, 8), device=dev, generator=gen)
    full_ids = full_ids.to(torch.int32)
    full_scores = torch.rand(padded, 8, device=dev, generator=gen)
    my = slice(rank * shard, (rank + 1) * shard)

    # slot tensors: the owner's slot holds the row, the other ranks' slots hold junk
    def slot_of(full, junk):
        picked = full[my].index_select(0, slots.local)
        mine = slots.mine.view(-1, *([1] * (full.dim() - 1)))
        return torch.where(mine, picked, torch.full_like(picked, junk))

    x, ids, scores = sp.sp_gather_slots(
        [slot_of(full_x, 7.0), slot_of(full_ids, -1), slot_of(full_scores, 99.0)], slots
    )
    assert torch.equal(x, full_x[rows])
    assert torch.equal(ids, full_ids[rows])
    assert torch.equal(scores, full_scores[rows])
    # the same rows through the shard-based gather of the logits-rows path
    assert torch.equal(x, sp.sp_gather_rows(full_x[my].contiguous(), rows))
    # fp32 rank-order sum of per-rank partials vs the zero-filled reduce-scatter
    pgen = torch.Generator(device=dev).manual_seed(100 + rank)
    partial = torch.randn(len(rows), 64, device=dev, generator=pgen) * 0.5
    partial = partial.to(torch.bfloat16)
    summed = sp.sp_reduce_slots(partial)
    parts = [torch.empty_like(partial) for _ in range(WORLD)]
    torch.distributed.all_gather(parts, partial, group=group.device_group)
    acc = parts[0].float()
    for r in range(1, WORLD):
        acc = acc + parts[r].float()
    assert torch.equal(summed, acc.to(torch.bfloat16))
    rs = sp.sp_reduce_scatter(sp.sp_scatter_rows(partial, rows, padded), padded)
    mine_rs = rs.index_select(0, slots.local)[slots.mine]
    torch.testing.assert_close(
        mine_rs.float(), summed[slots.mine].float(), rtol=2e-2, atol=2e-2
    )
    # scatter back to the shard: this rank's rows at their local positions, zeros else
    back = sp.sp_rows_scatter(summed, slots)
    assert back.shape == (shard, 64)
    expect = torch.zeros_like(back)
    expect[slots.local[slots.mine]] = summed[slots.mine]
    assert torch.equal(back, expect)


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(WORLD,), timeout=1800)
