import types
from types import SimpleNamespace

import pytest
import torch
import torch.nn.functional as F

try:
    import torch_npu  # noqa: F401
except ImportError:
    pass

from sglang.kernels.ops.embeddings.vocab_parallel_embedding import (
    vocab_parallel_embedding,
)
from sglang.srt.distributed.bootstrap import _prewarm_lm_head_all_to_all
from sglang.srt.distributed.device_communicators.vocab_exchange import row_all_to_all
from sglang.srt.layers.logits_processor import (
    LogitsProcessor,
    gathered_shards_to_float32,
)
from sglang.srt.layers.quantization.unquant import UnquantizedEmbeddingMethod
from sglang.srt.layers.vocab_parallel_embedding import (
    VocabParallelEmbedding,
    get_masked_input_and_mask,
)
from sglang.srt.utils import is_npu
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import published_topology

register_npu_ci(est_time=15, suite="extra-a-test-npu")

_HAS_NPU = is_npu() and hasattr(torch, "npu") and torch.npu.is_available()
pytestmark = pytest.mark.skipif(
    not _HAS_NPU, reason="Ascend NPU is required for this test."
)


class _FakeNpuGroup:
    def __init__(self, rank: int, sends: list[torch.Tensor]):
        self.world_size = len(sends)
        self.rank = rank
        self.sends = sends
        self.device = sends[0].device
        self.unique_name = "lm_head_vp_test"
        self.all_to_all_calls = 0

    def all_to_all_single(self, output: torch.Tensor, input: torch.Tensor) -> None:
        self.all_to_all_calls += 1
        chunk = input.numel() // self.world_size
        if self.sends and input.numel() == self.sends[0].numel():
            output.copy_(
                torch.cat(
                    [
                        send.reshape(-1)[self.rank * chunk : (self.rank + 1) * chunk]
                        for send in self.sends
                    ]
                )
            )
        else:
            output.copy_(input)


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
@pytest.mark.parametrize("vocab_size", [30, 32, 4096])
def test_npu_gathered_shards_to_float32_and_gate(dtype, vocab_size):
    device = torch.device("npu:0")
    rows, num_shards = 7, 4
    shard_width = (vocab_size + num_shards - 1) // num_shards
    rank_major = torch.randn(
        (num_shards, rows, shard_width), dtype=dtype, device=device
    )
    permuted = rank_major.permute(1, 0, 2)

    with published_topology():
        from sglang.srt.layers.logits_processor import _npu_gathered_shards_to_fp32

        lp = LogitsProcessor(SimpleNamespace(vocab_size=vocab_size))
        lp.final_logit_softcapping = None
        lp.do_tensor_parallel_all_gather_dp_attn = False
        assert lp._casts_gathered_shards(permuted) == (
            _npu_gathered_shards_to_fp32 is not None
        )

    actual = gathered_shards_to_float32(permuted, vocab_size=vocab_size)
    expected = permuted.reshape(rows, num_shards * shard_width)[:, :vocab_size].float()
    assert actual.dtype == torch.float32
    assert actual.device == device
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    out_buf = torch.empty((rows, vocab_size), dtype=torch.float32, device=device)
    actual_buf = gathered_shards_to_float32(
        permuted, out=out_buf, vocab_size=vocab_size
    )
    assert actual_buf is out_buf
    torch.testing.assert_close(actual_buf, expected, rtol=0, atol=0)


@pytest.mark.parametrize("softcap", [None, 30.0])
def test_npu_row_all_to_all_parity(softcap):
    device = torch.device("npu:0")
    world, max_rows, shard, vocab = 4, 5, 16, 60
    local_rows = [5, 2, 0, 4]
    full = [
        torch.randn(max_rows, world * shard, dtype=torch.bfloat16, device=device)
        for _ in range(world)
    ]
    sends = [
        torch.cat([full[r][:, p * shard : (p + 1) * shard] for r in range(world)])
        for p in range(world)
    ]
    for rank, rows in enumerate(local_rows):
        out = row_all_to_all(
            _FakeNpuGroup(rank, sends),
            sends[rank],
            local_rows=rows,
            vocab_size=vocab,
            softcap=softcap,
        )
        expected = full[rank][:rows, :vocab].float()
        if softcap is not None:
            expected = softcap * torch.tanh(expected / softcap)
        assert out.dtype == torch.float32
        assert out.device == device
        torch.testing.assert_close(out, expected)


def test_npu_prewarm_lm_head_all_to_all():
    device = torch.device("npu:0")
    dummy = [torch.zeros((4,), dtype=torch.uint8, device=device) for _ in range(2)]
    group = _FakeNpuGroup(0, dummy)
    _prewarm_lm_head_all_to_all(group, flag="--lm-head-vp-size")
    assert group.all_to_all_calls == 1


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16, torch.float32])
@pytest.mark.parametrize("input_dtype", [torch.int32, torch.int64])
@pytest.mark.parametrize("hidden_dim", [7, 128, 6144])
def test_npu_vocab_parallel_embedding_parity(dtype, input_dtype, hidden_dim):
    device = torch.device("npu:0")
    cfg = dict(
        org_vocab_start_index=16,
        org_vocab_end_index=32,
        num_org_vocab_padding=0,
        added_vocab_start_index=64,
        added_vocab_end_index=64,
    )
    weight = torch.randn((16, hidden_dim), dtype=dtype, device=device)
    token_ids = [-100, -1, 0, 16, 17, 31, 32, 63, 2**20]
    input_ids = torch.tensor(token_ids, dtype=input_dtype, device=device)

    layer = types.SimpleNamespace(
        tp_size=2,
        quant_method=UnquantizedEmbeddingMethod(),
        weight=weight,
    )
    assert VocabParallelEmbedding._use_triton_embedding(layer, input_ids)

    masked_input, input_mask = get_masked_input_and_mask(input_ids, **cfg)
    expected = F.embedding(masked_input.long(), weight)
    expected.masked_fill_(input_mask.unsqueeze(-1), 0)

    actual = vocab_parallel_embedding(input_ids, weight, **cfg)
    assert actual.dtype == expected.dtype
    assert actual.shape == expected.shape
    assert actual.is_contiguous()
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)


def test_npu_vocab_parallel_embedding_added_vocab_and_empty():
    device = torch.device("npu:0")
    cfg = dict(
        org_vocab_start_index=10,
        org_vocab_end_index=18,
        num_org_vocab_padding=4,
        added_vocab_start_index=100,
        added_vocab_end_index=103,
    )
    weight = torch.randn((16, 300), dtype=torch.bfloat16, device=device)[:, :257]
    input_ids = torch.tensor(
        [[9, 10, 17], [18, 100, 102]], dtype=torch.int64, device=device
    )
    masked_input, input_mask = get_masked_input_and_mask(input_ids, **cfg)
    expected = F.embedding(masked_input.long(), weight)
    expected.masked_fill_(input_mask.unsqueeze(-1), 0)
    actual = vocab_parallel_embedding(input_ids, weight, **cfg)
    torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    empty_ids = torch.empty((0,), dtype=torch.int64, device=device)
    actual_empty = vocab_parallel_embedding(empty_ids, weight, **cfg)
    assert actual_empty.shape == (0, 257)
    assert actual_empty.dtype == torch.bfloat16
