"""Muse Spark fused SP embedding on ROCm (SGLANG_ROCM_MUSE_FUSED_SP_EMBED): the peer-read gather of this rank's
token shard is bitwise the vocab-shard lookup + reduce-scatter it replaces, at TP8 and 16k tokens.

Run with ``python test_muse_spark_sp_embed_gather.py`` (relaunches under ``torchrun --nproc_per_node=8``).
"""

import os
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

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
# test/registered); run it by hand on a gfx1250 host (python test_muse_spark_sp_embed_gather.py).
register_amd_ci(est_time=180, stage="base-c", runner_config="large-8-gpu-amd-mi35x")


def _gfx1250() -> bool:
    try:
        from sglang.srt.utils import is_gfx1250_supported

        return bool(is_gfx1250_supported())
    except Exception:
        return False


pytestmark = pytest.mark.skipif(
    not is_hip() or "LOCAL_RANK" not in os.environ or not _gfx1250(),
    reason="run through the eight-GPU torchrun entry point on a gfx1250 ROCm host (the fused SP embedding serves gfx1250 only)",
)

WORLD = 8
VOCAB = 202048  # Muse Spark's vocab: 8 uniform shards of 25256 rows, no padding
HIDDEN = 8192


@pytest.fixture(scope="module")
def group():
    rank, world = int(os.environ["LOCAL_RANK"]), int(os.environ["WORLD_SIZE"])
    if world != WORLD or torch.cuda.device_count() < WORLD:
        pytest.skip(f"requires a TP{WORLD} group of {WORLD} GPUs")
    torch.cuda.set_device(rank)
    init_distributed_environment(
        world_size=world, rank=rank, local_rank=rank, backend="nccl"
    )
    publish_build_topology(tp_size=world, world_rank=rank)
    initialize_model_parallel()
    yield get_tp_group()
    destroy_model_parallel()
    destroy_distributed_environment()
    reset_context()


@pytest.fixture(scope="module")
def embed(group):
    """A bf16 VocabParallelEmbedding with a distinct random shard per rank (a few -0.0 among them)."""
    from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding

    with torch.device("cuda"):
        e = VocabParallelEmbedding(VOCAB, HIDDEN, params_dtype=torch.bfloat16)
    gen = torch.Generator(device="cuda").manual_seed(1000 + group.rank_in_group)
    e.weight.data.normal_(generator=gen)
    # The reduce-scatter's sum with the other ranks' zeros turns -0.0 into +0.0; the gather must too.
    e.weight.data[::97, ::61] = -0.0
    return e


@pytest.fixture(scope="module")
def fused(embed, group):
    from sglang.srt.rocm_muse_spark.fused_sp_embed import build

    f = build(embed, group)
    yield f
    f.close()


def _ids(num_tokens: int, seed: int) -> torch.Tensor:
    gen = torch.Generator().manual_seed(seed)  # CPU: identical on every rank
    ids = torch.randint(0, VOCAB, (num_tokens,), generator=gen)
    ids[0], ids[-1] = 0, VOCAB - 1
    return ids.cuda()


@pytest.mark.parametrize("num_tokens", [2048, 16000, 16384])
@pytest.mark.parametrize("id_dtype", [torch.int64, torch.int32])
def test_matches_lookup_reduce_scatter(group, embed, fused, num_tokens, id_dtype):
    from sglang.srt.rocm_muse_spark import sequence_parallel as sp_mod
    from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape, sp_reduce_scatter

    ids = _ids(num_tokens, num_tokens).to(id_dtype)
    padded = -(-num_tokens // WORLD) * WORLD
    # The stock SP path: local vocab-shard lookup of every token, reduce-scattered to this rank's token shard.
    expected = sp_reduce_scatter(embed._embed_local_shard(ids), padded)
    # The fused gather, directly and through the model's glue (which pads the ids with -1).
    direct = fused.forward(F.pad(ids, (0, padded - num_tokens), value=-1))
    saved = sp_mod._sp_embed
    sp_mod._sp_embed = fused
    try:
        glued = sp_mod.sp_embed_shard(ids, SPShape(num_tokens, padded))
    finally:
        sp_mod._sp_embed = saved
    torch.cuda.synchronize()
    assert expected.shape == (padded // WORLD, HIDDEN)
    assert expected.dtype == torch.bfloat16
    for out in (direct, glued):
        assert out.shape == expected.shape and out.dtype == expected.dtype
        torch.testing.assert_close(out, expected, rtol=0, atol=0)
        # bitwise, including the sign of zero
        assert torch.equal(out.view(torch.int16), expected.view(torch.int16))


def test_alternating_row_counts(group, embed, fused):
    """Consecutive forwards of different lengths (a full 16k chunk, a prefix-cached 7980-token batch, 16k again)
    through the glue, each bitwise the stock path: no state carries over between forwards."""
    from sglang.srt.rocm_muse_spark import sequence_parallel as sp_mod
    from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape, sp_reduce_scatter

    saved = sp_mod._sp_embed
    sp_mod._sp_embed = fused
    try:
        outs = []
        for i, num_tokens in enumerate((16384, 7980, 16384, 2049)):
            ids = _ids(num_tokens, 7000 + i)
            padded = -(-num_tokens // WORLD) * WORLD
            expected = sp_reduce_scatter(embed._embed_local_shard(ids), padded)
            out = sp_mod.sp_embed_shard(ids, SPShape(num_tokens, padded))
            assert out.shape == (padded // WORLD, HIDDEN)
            assert torch.equal(out.view(torch.int16), expected.view(torch.int16))
            outs.append(out)
        # earlier outputs are untouched by later forwards (no shared buffer)
        ids = _ids(16384, 7000)
        expected = sp_reduce_scatter(embed._embed_local_shard(ids), 16384)
        assert torch.equal(outs[0].view(torch.int16), expected.view(torch.int16))
    finally:
        sp_mod._sp_embed = saved


def test_mapping_follows_the_weight(group, embed, fused):
    """The mapping is bound to the embedding's weight tensor and address: a weight that moves is no longer
    ``live()`` (and no longer ``maps()`` the embedding) until it is rebuilt."""
    assert fused.maps(embed) and fused.live()
    original = embed.weight.data
    embed.weight.data = original.clone()
    try:
        assert not fused.live()
        assert not fused.maps(embed)
    finally:
        embed.weight.data = original
    assert fused.maps(embed) and fused.live()


def test_glue_declines_without_build(group):
    from sglang.srt.rocm_muse_spark import sequence_parallel as sp_mod
    from sglang.srt.rocm_muse_spark.sequence_parallel import SPShape

    assert sp_mod._sp_embed is None
    assert sp_mod.sp_embed_shard(_ids(2048, 0), SPShape(2048, 2048)) is None


def test_one_rank_failing_the_address_table_refuses_everywhere(group, embed):
    """The device address table is the last allocation of the mapping: when it fails on one rank, every rank
    must refuse (the stock path's collectives would otherwise meet the fused path's on the others)."""
    from contextlib import nullcontext
    from unittest.mock import patch

    from sglang.srt.rocm_muse_spark import hip_peer
    from sglang.srt.rocm_muse_spark.fused_sp_embed import build

    def boom(self, addresses):
        raise RuntimeError("simulated allocation failure")

    failing = group.rank_in_group == group.world_size - 1
    ctx = (
        patch.object(hip_peer.PeerTensors, "_address_table", boom)
        if failing
        else nullcontext()
    )
    with ctx, pytest.raises(RuntimeError, match="peer tensors refused"):
        build(embed, group)


def test_gates_refuse_non_uniform_shards(group, embed):
    from sglang.srt.rocm_muse_spark.fused_sp_embed import static_reason

    rank, world = group.rank_in_group, group.world_size
    assert static_reason(embed, world, rank) is None
    part = embed.weight.shape[0]
    skewed = SimpleNamespace(
        weight=embed.weight,
        quant_method=embed.quant_method,
        num_embeddings_padded=embed.num_embeddings_padded,
        org_vocab_size_padded=embed.org_vocab_size_padded,
        org_vocab_size=embed.org_vocab_size,
        tp_size=embed.tp_size,
        shard_indices=SimpleNamespace(
            org_vocab_start_index=rank * part + 1,
            org_vocab_end_index=min((rank + 1) * part, VOCAB),
        ),
    )
    assert "uniform" in static_reason(skewed, world, rank)
    other_tp = SimpleNamespace(**{**vars(skewed), "tp_size": world // 2})
    assert "TP" in static_reason(other_tp, world, rank)
    assert "unquantized" in static_reason(
        SimpleNamespace(**{**vars(skewed), "quant_method": object()}), world, rank
    )


if __name__ == "__main__":
    multigpu_pytest_main(__name__, __file__, num_gpus=(WORLD,), timeout=1200)
