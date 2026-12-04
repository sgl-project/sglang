"""Focused MI35x coverage of the HIP paths changed by PR 51636."""

import sys
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.distributed import (
    destroy_distributed_environment,
    destroy_model_parallel,
    init_distributed_environment,
    initialize_model_parallel,
)
from sglang.srt.layers.attention.deepseek_v4_backend_hip_radix import (
    DSV4AttnMetadata,
    DeepseekV4HipRadixBackend,
)
from sglang.srt.layers.quantization.fp8 import Fp8Config
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.models.deepseek_v4 import MqaAttentionBase
from sglang.srt.models.deepseek_v4_dspark import DSparkAttention
from sglang.srt.runtime_context import reset_context
from sglang.test.ci.ci_register import register_amd_ci
from sglang.test.test_utils import publish_build_topology

register_amd_ci(est_time=60, stage="base-b", runner_config="1-gpu-small-amd-mi35x")


@pytest.fixture(scope="module", autouse=True)
def gfx950(tmp_path_factory):
    assert torch.version.hip and torch.cuda.is_available()
    assert torch.cuda.get_device_properties(0).gcnArchName.split(":")[0] == "gfx950"
    torch.cuda.set_device(0)
    store = tmp_path_factory.mktemp("rccl") / "group"
    init_distributed_environment(
        world_size=1,
        rank=0,
        local_rank=0,
        backend="nccl",
        distributed_init_method=store.as_uri(),
    )
    publish_build_topology(tp_size=1, world_rank=0)
    initialize_model_parallel()
    old_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)
    try:
        yield
    finally:
        torch.set_default_dtype(old_dtype)
        destroy_model_parallel()
        destroy_distributed_environment()
        reset_context()


def _config():
    return SimpleNamespace(
        model_type="deepseek_v41",
        hidden_size=512,
        head_dim=128,
        qk_rope_head_dim=64,
        num_attention_heads=4,
        num_key_value_heads=1,
        o_groups=1,
        q_lora_rank=256,
        o_lora_rank=128,
        q_head_norm=False,
        rms_norm_eps=1e-6,
        max_position_embeddings=32,
        window_size=16,
        rope_theta=10000,
        compress_ratios=[0],
    )


def _fp8(block):
    return Fp8Config(
        is_checkpoint_fp8_serialized=True,
        weight_block_size=[block, block],
        scale_fmt="ue8m0",
    )


@pytest.mark.parametrize("block", [32, 128])
def test_target_wo_a_initialized_from_materialized_weight(block):
    from sglang.srt.models.deepseek_common.amd.deepseek_v4_wo_a_fp8 import (
        wo_a_fp8_block,
    )

    with torch.device("cuda"):
        attn = MqaAttentionBase(_config(), 0, _fp8(block), "", wo_a_fp8=True)
    assert attn.wo_a.weight.is_cuda and attn.wo_a_fp8
    assert wo_a_fp8_block(attn.wo_a.weight, attn.wo_a.weight_scale_inv) == block
    assert attn.wo_a_fp8_block128 == (block == 128)


@torch.no_grad()
def test_dspark_real_q_forward_matches_unfused_projection():
    from sglang.kernels.ops.quantization.mxfp8_amd_gfx95 import (
        Fp8GridActivation,
        Mxfp8Activation,
    )

    torch.manual_seed(51636)
    with torch.device("cuda"):
        attn = DSparkAttention(_config(), 0, _fp8(32))
    assert attn.fused_rmsnorm_fake_quant and not attn.wo_a_fp8_block128
    for proj in (attn.wq_a, attn.wq_b):
        proj.weight.copy_(
            torch.randn(proj.weight.shape, device="cuda", dtype=torch.float32).mul_(
                0.125
            )
        )
        proj.weight_scale_inv.fill_(1)
        proj.quant_method.process_weights_after_loading(proj)
    attn.q_norm.weight.fill_(1)
    x = torch.randn(8, 512, dtype=torch.bfloat16, device="cuda")
    positions = torch.zeros(8, dtype=torch.int64, device="cuda")
    raw, _ = attn.wq_a(x)
    norm = attn.q_norm(raw)
    expected, _ = attn.wq_b(norm)
    captured_types = []
    hook = attn.wq_b.register_forward_pre_hook(
        lambda module, args: captured_types.append(type(args[0]))
    )
    try:
        actual = attn._compute_q(x, positions)
    finally:
        hook.remove()
    assert len(captured_types) == 1 and captured_types[0] in (
        Mxfp8Activation,
        Fp8GridActivation,
    )
    assert actual.is_cuda and torch.isfinite(actual).all()
    assert expected.norm() > 0
    relative = (
        actual.flatten(1).float() - expected.float()
    ).norm() / expected.float().norm()
    assert relative.item() < 0.025


@pytest.mark.parametrize("mode", [ForwardMode.DECODE, ForwardMode.TARGET_VERIFY])
def test_hip_backend_projects_its_own_query_and_writes_topk(mode):
    # Two disjoint sets of nine physical pages back the shuffled KV table. All packed keys are +1 except
    # logical position zero, so the 512 other keys win on the long row.
    rows, heads, page_size, topk = 2, 16, 64, 512
    dev = dict(device="cuda")
    table = torch.tensor(
        [list(reversed(range(9))), list(range(9, 18))], dtype=torch.int32, **dev
    )
    lengths = torch.tensor([513, 3], dtype=torch.int32, **dev)
    payload = torch.full((18, 1, 4, 64, 16), 0x22, dtype=torch.uint8, **dev)
    payload[8, :, :, 0, :] = 0
    scale = torch.full((18, 1, 4, 64), 127, dtype=torch.uint8, **dev)
    out = torch.full((rows, topk), -2, dtype=torch.int32, **dev)
    raw = torch.full_like(out, -2)
    core = object.__new__(DSV4AttnMetadata)
    core._aiter_sparse_masked_indices = {}
    core.c1_sparse_page_indices, core.c1_sparse_raw_indices = out, raw
    meta = SimpleNamespace(
        page_table=table, compressed_seq_lens=lengths, compressed_page_size=page_size
    )
    positions = torch.zeros(rows, dtype=torch.int64, **dev)
    backend = object.__new__(DeepseekV4HipRadixBackend)
    backend.tail_source_kv_layer_id, backend._opus_prefill_state = -1, None
    backend.low_ratio_prefill_graph, backend.low_ratio_identity_skip = False, False
    backend.max_kv_len = 576
    backend.forward_metadata = SimpleNamespace(
        core_metadata=core,
        low_ratio_pos_i64=positions,
        low_ratio_req_indices=torch.arange(rows, dtype=torch.int32, **dev),
        low_ratio_indexer_metadata=lambda ratio: meta,
        fp4_low_ratio_decode_workspaces={},
    )
    backend.token_to_kv_pool = SimpleNamespace(
        get_index_k_fp4_payload_buffer=lambda layer_id: payload,
        get_index_k_fp4_scale_buffer=lambda layer_id: scale,
        low_ratio_index_k_page8=lambda layer_id: False,
    )
    projections = []

    def project(q_lora):
        projections.append(q_lora.data_ptr())
        return q_lora.repeat(1, heads), None

    indexer = SimpleNamespace(
        n_heads=heads,
        n_local_heads=heads,
        index_head_dim=128,
        rope_head_dim=64,
        weights_proj_hip_max_tokens=0,
        is_candidate_source=False,
        uses_candidates=False,
        wq_b=project,
        head_weights=lambda x: torch.ones(rows, heads, dtype=x.dtype, **dev),
    )
    layer = SimpleNamespace(
        layer_id=0,
        compress_ratio=1,
        compressor=None,
        indexer=indexer,
        freqs_cis=torch.ones(2, 32, dtype=torch.complex64, **dev),
    )
    batch = SimpleNamespace(
        forward_mode=mode, encoder_swa_replay=False, attn_cp_metadata=None
    )
    x = torch.ones(rows, 128, dtype=torch.bfloat16, **dev)
    assert (
        backend.low_ratio_decode_index_positions(
            layer=layer, positions=positions, forward_batch=batch
        )
        is None
    )
    backend.forward_low_ratio_sources(
        layer=layer,
        x=x,
        q_lora=x,
        positions=positions,
        forward_batch=batch,
        index_q=None,
    )
    assert projections == [x.data_ptr()]
    for row, expected_positions in enumerate((list(range(1, 513)), [0, 1, 2])):
        expected = torch.tensor(expected_positions, dtype=torch.int32, **dev)
        live = raw[row] >= 0
        raw_sorted, order = raw[row, live].sort()
        torch.testing.assert_close(raw_sorted, expected)
        physical = (
            table[row, expected.long() // page_size] * page_size + expected % page_size
        )
        torch.testing.assert_close(out[row, live][order], physical)
        assert torch.all(raw[row, ~live] == -1) and torch.all(out[row, ~live] == -1)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
