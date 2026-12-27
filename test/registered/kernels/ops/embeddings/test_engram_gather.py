import sys

import pytest
import torch

from sglang.kernels.ops.communication.engram_gather_peer import engram_gather_peer
from sglang.kernels.ops.embeddings import engram_gather as engram_gather_module
from sglang.kernels.ops.embeddings.engram_gather import engram_gather, unpack_mxfp4_rows
from sglang.test.ci.ci_register import register_amd_ci, register_cuda_ci

register_cuda_ci(est_time=15, stage="base-b-kernel-unit", runner_config="1-gpu-small")
register_amd_ci(est_time=5, stage="base-a-jit-kernel-unit", runner_config="amd")

_DIM = 256
_BLOCK = 32
# E2M1 magnitudes by 3-bit code, from the OCP Microscaling Formats spec.
_E2M1_VALUES = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def _packed_table(rows: int) -> tuple[torch.Tensor, torch.Tensor]:
    gen = torch.Generator().manual_seed(0)
    packed = torch.randint(0, 256, (rows, _DIM // 2), dtype=torch.uint8, generator=gen)
    packed[:2] = torch.arange(256, dtype=torch.uint8).view(2, _DIM // 2)
    exps = torch.randint(
        120, 135, (rows, _DIM // _BLOCK), dtype=torch.uint8, generator=gen
    )
    return packed.cuda(), exps.cuda()


def _reference(packed: torch.Tensor, exps: torch.Tensor) -> torch.Tensor:
    nibbles = torch.stack([packed & 0xF, packed >> 4], dim=-1).flatten(-2).long()
    magnitude = torch.tensor(_E2M1_VALUES, device=packed.device)[nibbles & 0x7]
    values = torch.where(nibbles >= 8, -magnitude, magnitude)
    scale = torch.exp2(exps.float() - 127).repeat_interleave(_BLOCK, dim=-1)
    return (values * scale).to(torch.bfloat16)


def _assert_bits_equal(actual: torch.Tensor, expected: torch.Tensor) -> None:
    # torch.equal treats -0.0 and +0.0 as equal; the bits do not.
    assert torch.equal(actual.view(torch.int16), expected.view(torch.int16))


def test_engram_gather_decodes_packed_mxfp4_bit_exactly() -> None:
    """Every E2M1 byte, -0 included, gathers to the spec value, packed or widened."""
    packed, exps = _packed_table(rows=64)
    widened = unpack_mxfp4_rows(packed)
    ids = torch.randperm(packed.shape[0], device="cuda")
    expected = _reference(packed, exps)[ids]
    for table, mxfp4 in ((packed, True), (widened, False)):
        out = torch.empty(ids.numel(), _DIM, dtype=torch.bfloat16, device="cuda")
        engram_gather(
            weight_ptr=table.data_ptr(),
            scale_ptr=exps.data_ptr(),
            ids=ids,
            out=out,
            dim=_DIM,
            block_size=_BLOCK,
            mxfp4=mxfp4,
        )
        _assert_bits_equal(out, expected)


def test_engram_gather_peer_decodes_packed_mxfp4() -> None:
    """The peer kernel decodes packed rows as it reads widened ones."""
    packed, exps = _packed_table(rows=64)
    widened = unpack_mxfp4_rows(packed)
    ids = torch.randperm(packed.shape[0], device="cuda").view(4, -1)
    expected = _reference(packed, exps)[ids]
    # The peer kernel writes every zero as +0.
    expected = torch.where(expected == 0, torch.zeros_like(expected), expected)
    starts = torch.zeros(1, dtype=torch.int64, device="cuda")
    s_bias = torch.tensor([exps.data_ptr()], dtype=torch.int64, device="cuda")
    for table, mxfp4 in ((packed, True), (widened, False)):
        w_bias = torch.tensor([table.data_ptr()], dtype=torch.int64, device="cuda")
        out = torch.empty(*ids.shape, _DIM, dtype=torch.bfloat16, device="cuda")
        engram_gather_peer(
            ids=ids,
            out=out,
            w_bias=w_bias,
            s_bias=s_bias,
            starts=starts,
            dim=_DIM,
            block_size=_BLOCK,
            mxfp4=mxfp4,
        )
        _assert_bits_equal(out, expected)


@pytest.mark.parametrize("rows_per_program", [2, 8, 16])
@pytest.mark.parametrize("mxfp4", [False, True])
@pytest.mark.parametrize("sort_ids", [False, True])
def test_engram_gather_rows_per_program_bit_exact(
    monkeypatch: pytest.MonkeyPatch, rows_per_program: int, mxfp4: bool, sort_ids: bool
) -> None:
    """Several rows per program give the one-row kernel's bits, ids outside the
    shard and a ragged last program included."""
    packed, exps = _packed_table(rows=1024)
    table = packed if mxfp4 else unpack_mxfp4_rows(packed)
    row_lo, row_hi = 3000, 3000 + table.shape[0]
    gen = torch.Generator(device="cuda").manual_seed(1)

    def gather(rows: int, ids: torch.Tensor) -> torch.Tensor:
        monkeypatch.setattr(
            engram_gather_module, "_gather_rows_per_program", lambda: rows
        )
        out = torch.full(
            (ids.numel(), _DIM), float("nan"), dtype=torch.bfloat16, device="cuda"
        )
        engram_gather(
            weight_ptr=table.data_ptr(),
            scale_ptr=exps.data_ptr(),
            ids=ids,
            out=out,
            dim=_DIM,
            block_size=_BLOCK,
            row_lo=row_lo,
            row_hi=row_hi,
            sort_ids=sort_ids,
            mxfp4=mxfp4,
        )
        return out

    for n in (1, 7, 8, 9, 1000, 4099):
        # About a quarter of the ids fall in this shard, as under 4-way DP.
        ids = torch.randint(
            0, 4 * table.shape[0], (n,), device="cuda", generator=gen
        ) + (row_lo - table.shape[0])
        _assert_bits_equal(gather(rows_per_program, ids), gather(1, ids))


def test_batched_tp_lookup_reduces_once(monkeypatch):
    from types import SimpleNamespace

    from sglang.srt.arg_groups.engram_config import EngramConfig
    from sglang.srt.layers.engram import EngramEmbedding, batched_tp_engram_lookup
    from sglang.test.test_utils import published_topology

    config = EngramConfig.from_dict({"lookup": "all_reduce"})
    packed, exps = _packed_table(64)
    table = _reference(packed, exps)
    ids = [
        torch.tensor([[3, 39], [31, 32]], device="cuda"),
        torch.tensor([[42], [12]], device="cuda"),
    ]
    with published_topology(tp_size=2, engram_config=config):
        layers = []
        for i in range(2):
            embed = EngramEmbedding(
                64, _DIM, i, (0, 32, 64), weight_dtype=torch.uint8
            ).cuda()
            embed.weight.copy_(packed[:32])
            embed.scale.view(torch.uint8).copy_(exps[:32])
            assert embed.uses_tp_all_reduce()
            layers.append(SimpleNamespace(embed=embed))

        # Rank zero owns [0, 32). The collective may return fresh storage.
        flat = torch.cat([idx.flatten() for idx in ids])
        expected = table[flat]
        remote = flat[:, None] >= 32
        reductions = []

        def reduce_rows(self, local):
            reductions.append(local.numel())
            torch.testing.assert_close(
                local.view_as(expected), expected.masked_fill(remote, 0), rtol=0, atol=0
            )
            return local + expected.masked_fill(~remote, 0).flatten()

        monkeypatch.setattr(EngramEmbedding, "_reduce_owned_rows", reduce_rows)
        output = batched_tp_engram_lookup(layers, ids)
        assert len(output) == len(ids)
        for actual, idx in zip(output, ids):
            assert actual.is_contiguous()
            torch.testing.assert_close(actual, table[idx], rtol=0, atol=0)

        empty = batched_tp_engram_lookup(layers, [idx[:0] for idx in ids])
        assert [t.shape for t in empty] == [(0, 2, _DIM), (0, 1, _DIM)]
        assert reductions == [expected.numel()]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v", "-s"]))
