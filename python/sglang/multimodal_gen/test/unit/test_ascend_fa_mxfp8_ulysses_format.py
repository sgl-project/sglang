# SPDX-License-Identifier: Apache-2.0
"""CPU/mock unit tests for Ascend 950 native MXFP8 Ulysses QKV format and NPU staging."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest
import torch
import torch.distributed as dist
import torch.nn.functional as F

from sglang.multimodal_gen.runtime.layers import usp as usp_mod
from sglang.multimodal_gen.runtime.layers.attention.backends import ascend_fa
from sglang.multimodal_gen.runtime.layers.attention.backends.ascend_fa import (
    AscendFAImpl,
    AscendFAMetadata,
)
from sglang.multimodal_gen.runtime.layers.attention.backends.attention_backend import (
    UlyssesQKVFormat,
)
from sglang.multimodal_gen.runtime.managers.forward_context import set_forward_context

_USP = "sglang.multimodal_gen.runtime.layers.usp"


class _FakeNpuDevice:
    """Lightweight NPU device descriptor for CPU-only staging buffer tests."""

    def __init__(self, index: int | None = 0):
        self.type = "npu"
        self.index = index


def _cpu_empty_for_fake_npu(real_empty):
    def _empty(*size, dtype=None, device=None, **kwargs):
        if isinstance(device, _FakeNpuDevice):
            device = torch.device("cpu")
        return real_empty(*size, dtype=dtype, device=device, **kwargs)

    return _empty


def test_npu_staging_buffer_reuses_and_bypasses_on_stream_capture(monkeypatch):
    usp_mod._A2A_STAGING_BUFFERS.clear()
    capturing = {"value": False}
    fake_npu_module = SimpleNamespace(
        current_device=lambda: 0,
        is_current_stream_capturing=lambda: capturing["value"],
    )
    fake_device = _FakeNpuDevice(index=0)
    real_empty = torch.empty

    monkeypatch.setattr(
        torch,
        "get_device_module",
        lambda dev=None: (
            fake_npu_module if isinstance(dev, _FakeNpuDevice) else torch.cpu
        ),
    )
    monkeypatch.setattr(torch, "empty", _cpu_empty_for_fake_npu(real_empty))

    try:
        with torch.no_grad():
            first = usp_mod._a2a_staging_buffer(
                "usp_format_src", (2, 64, 2, 396), torch.uint8, fake_device
            )
            second = usp_mod._a2a_staging_buffer(
                "usp_format_src", (2, 32, 2, 396), torch.uint8, fake_device
            )

            assert first.untyped_storage().data_ptr() == second.data_ptr()
            key = ("usp_format_src", torch.uint8, 0)
            assert list(usp_mod._A2A_STAGING_BUFFERS) == [key]
            cached_backing = usp_mod._A2A_STAGING_BUFFERS[key]

            capturing["value"] = True
            captured = usp_mod._a2a_staging_buffer(
                "usp_format_src", (2, 128, 2, 396), torch.uint8, fake_device
            )
            assert captured.shape == (2, 128, 2, 396)
            assert captured.data_ptr() != cached_backing.data_ptr()
            assert usp_mod._A2A_STAGING_BUFFERS[key] is cached_backing
    finally:
        usp_mod._A2A_STAGING_BUFFERS.clear()


@pytest.mark.parametrize(
    "case", ["capturing", "missing_module", "missing_query", "error", "unknown"]
)
def test_npu_staging_bypasses_capture_or_unknown_status(monkeypatch, case):
    def query():
        if case == "error":
            raise RuntimeError("capture query unavailable")
        return True if case == "capturing" else None

    def get_device_module(device):
        if case == "missing_module":
            raise RuntimeError("device module unavailable")
        if case == "missing_query":
            return SimpleNamespace()
        return SimpleNamespace(is_current_stream_capturing=query)

    device = _FakeNpuDevice()
    key = ("usp_format_src", torch.uint8, device.index)
    cached = torch.empty(8, dtype=torch.uint8)
    monkeypatch.setattr(usp_mod, "_A2A_STAGING_BUFFERS", {key: cached})
    monkeypatch.setattr(torch, "get_device_module", get_device_module)
    monkeypatch.setattr(torch, "empty", _cpu_empty_for_fake_npu(torch.empty))

    with torch.no_grad():
        first = usp_mod._a2a_staging_buffer(key[0], (8,), key[1], device)
        second = usp_mod._a2a_staging_buffer(key[0], (8,), key[1], device)

    assert len({cached.data_ptr(), first.data_ptr(), second.data_ptr()}) == 3
    assert usp_mod._A2A_STAGING_BUFFERS[key] is cached


def test_npu_never_enters_cuda_packed_qkv_a2a_4d(monkeypatch):
    assert "npu" not in usp_mod._A2A_DEVICE_TYPES
    monkeypatch.setattr(usp_mod.current_platform, "is_cpu", lambda: False)

    fake_tensor = SimpleNamespace(
        device=_FakeNpuDevice(index=0),
        ndim=4,
        shape=(1, 64, 4, 128),
        dtype=torch.bfloat16,
        stride=lambda *args: 1 if args == (-1,) else (64 * 4 * 128, 4 * 128, 128, 1),
    )
    assert not usp_mod._can_use_packed_qkv_a2a_4d(
        fake_tensor, fake_tensor, fake_tensor, world_size=2
    )


@pytest.fixture
def mxfp8_env(monkeypatch):
    monkeypatch.setattr(ascend_fa.current_platform, "is_npu", lambda: True)
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.npu.utils.is_ascend_950", lambda: True
    )
    monkeypatch.setenv("SGLANG_DIFFUSION_ENABLE_MXFP8_ATTENTION", "true")
    monkeypatch.setenv("SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE", "4")
    monkeypatch.setattr(torch, "float8_e8m0fnu", torch.uint8, raising=False)
    monkeypatch.setattr(torch.ops.npu, "npu_dynamic_mx_quant", object(), raising=False)
    monkeypatch.setattr(
        torch.ops.npu, "npu_fused_infer_attention_score_v2", object(), raising=False
    )
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.npu.utils.is_npu_op_supported", lambda op: True
    )
    monkeypatch.setattr(ascend_fa, "dynamic_mx_quant", object(), raising=False)
    monkeypatch.setattr(
        ascend_fa, "fused_infer_attention_score_v2", object(), raising=False
    )
    monkeypatch.setattr(AscendFAImpl, "_rot_matrices", {})
    usp_mod._GROUP_AGREEMENT.clear()

    def build(
        *,
        num_heads: int = 8,
        head_size: int = 128,
        causal: bool = False,
        is_cross_attention: bool = False,
        offline_rotation: bool = False,
        quant_config="default",
    ):
        if quant_config == "default":
            quant_config = type(
                "MXFP8Config", (), {"use_offline_qk_rotation": offline_rotation}
            )()
        return AscendFAImpl(
            num_heads=num_heads,
            head_size=head_size,
            causal=causal,
            softmax_scale=head_size**-0.5,
            quant_config=quant_config,
            is_cross_attention=is_cross_attention,
        )

    yield build
    usp_mod._GROUP_AGREEMENT.clear()


def test_ulysses_qkv_format_record_bytes_and_eligible_offer(monkeypatch, mxfp8_env):
    impl = mxfp8_env(num_heads=8, head_size=128)
    group = object()
    q = torch.randn(1, 64, 8, 128, dtype=torch.bfloat16)

    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    monkeypatch.setattr(usp_mod, "ulysses_group_agrees", lambda k, ok, dev: bool(ok))

    fmt = impl.ulysses_qkv_format(q, q, q, group)
    assert isinstance(fmt, UlyssesQKVFormat)
    # D=128 -> 3 * 128 + 3 * (128 // 32) = 384 + 12 = 396 bytes (~51.56% of BF16's 768 bytes)
    assert fmt.record_bytes == 396
    assert fmt.record_bytes / (3 * 128 * 2) == pytest.approx(396 / 768)


@pytest.mark.parametrize(
    "case",
    [
        "non_mxfp8",
        "causal",
        "cross_attention",
        "metadata_bf16",
        "metadata_mindiesd_fp8",
        "mismatched_kv_shape",
        "non_4d",
        "fp32_dtype",
        "mismatched_dtype",
        "heads_not_divisible",
        "seq_not_aligned_64",
        "dim_not_aligned_64",
        "stream_capturing",
        "group_disagrees",
    ],
)
def test_ulysses_qkv_format_fallbacks_to_bf16(monkeypatch, mxfp8_env, case):
    group = object()
    world = 2
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)
    monkeypatch.setattr(
        usp_mod,
        "ulysses_group_agrees",
        lambda k, ok, dev: False if case == "group_disagrees" else bool(ok),
    )
    monkeypatch.setattr(
        usp_mod,
        "_is_stream_capturing",
        lambda dev: case == "stream_capturing",
    )

    head_size = 96 if case == "dim_not_aligned_64" else 128
    num_heads = 6 if case == "heads_not_divisible" else 8
    if case == "heads_not_divisible":
        world = 4
        monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)

    impl = mxfp8_env(
        num_heads=num_heads,
        head_size=head_size,
        causal=case == "causal",
        is_cross_attention=case == "cross_attention",
        quant_config=None if case == "non_mxfp8" else "default",
    )

    seq_len = 96 if case == "seq_not_aligned_64" else 64
    dtype = torch.float32 if case == "fp32_dtype" else torch.bfloat16
    q = torch.randn(1, seq_len, num_heads, head_size, dtype=dtype)
    k = q.clone()
    v = q.clone()
    if case == "mismatched_kv_shape":
        k = torch.randn(1, seq_len, num_heads // 2, head_size, dtype=dtype)
        v = k.clone()
    elif case == "non_4d":
        q, k, v = q[0], k[0], v[0]
    elif case == "mismatched_dtype":
        k = k.to(torch.float16)

    metadata = None
    if case == "metadata_bf16":
        metadata = AscendFAMetadata(precision="bf16")
    elif case == "metadata_mindiesd_fp8":
        metadata = AscendFAMetadata(precision="fp8")

    with set_forward_context(0, metadata):
        assert impl.ulysses_qkv_format(q, k, v, group) is None


def _e8m0_quantize_blocks(blocks: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize blocks [..., 32] into (float8_e4m3fn [..., 32], uint8 E8M0 scale [...])."""
    amax = blocks.float().abs().amax(dim=-1)
    # Biased E8M0 exponent: scale = 2^(exp - 127), mapping amax / 448.0.
    safe_ratio = torch.clamp(amax / 448.0, min=2.0**-126)
    exp = torch.ceil(torch.log2(safe_ratio)).to(torch.int32) + 127
    exp = torch.where(amax > 0, torch.clamp(exp, 1, 254), torch.full_like(exp, 127))
    scale = torch.pow(2.0, (exp - 127).float())
    q = (blocks.float() / scale.unsqueeze(-1)).to(torch.float8_e4m3fn)
    return q, exp.to(torch.uint8)


def _mock_dynamic_mx_quant(
    tensor: torch.Tensor, *, dst_type: torch.dtype, axis: int
) -> tuple[torch.Tensor, torch.Tensor]:
    assert dst_type == torch.float8_e4m3fn
    assert tensor.ndim == 3
    t_len, heads, head_dim = tensor.shape
    if axis == -1:
        assert head_dim % 64 == 0
        blocks = tensor.reshape(t_len, heads, head_dim // 32, 32)
        q_blocks, exp = _e8m0_quantize_blocks(blocks)
        q = q_blocks.reshape(t_len, heads, head_dim)
        scale = exp.reshape(t_len, heads, head_dim // 64, 2)
        return q, scale
    if axis == 0:
        pad = (-t_len) % 64
        padded = F.pad(tensor, (0, 0, 0, 0, 0, pad)) if pad else tensor
        t_pad = padded.shape[0]
        # [T_pad // 32, 32, H, D] -> [T_pad // 32, H, D, 32]
        blocks = padded.reshape(t_pad // 32, 32, heads, head_dim).permute(0, 2, 3, 1)
        q_blocks, exp = _e8m0_quantize_blocks(blocks)
        q = (
            q_blocks.permute(0, 3, 1, 2)
            .contiguous()
            .reshape(t_pad, heads, head_dim)[:t_len]
            .contiguous()
        )
        # exp: [T_pad // 32, H, D] -> [T_pad // 64, 2, H, D] -> [T_pad // 64, H, D, 2]
        scale = (
            exp.reshape(t_pad // 64, 2, heads, head_dim)
            .permute(0, 2, 3, 1)
            .contiguous()
        )
        return q, scale
    raise AssertionError(f"Unexpected axis={axis}")


def _dequant_qk(fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    t_len, heads, head_dim = fp8.shape
    assert scale.shape == (t_len, heads, head_dim // 64, 2)
    exp = scale.view(torch.uint8).reshape(t_len, heads, head_dim // 32).to(torch.int32)
    s = torch.pow(2.0, (exp - 127).float()).unsqueeze(-1)
    return (fp8.float().reshape(t_len, heads, head_dim // 32, 32) * s).reshape(
        t_len, heads, head_dim
    )


def _dequant_v(fp8: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    t_len, heads, head_dim = fp8.shape
    n_blocks = (t_len + 63) // 64
    assert scale.shape == (n_blocks, heads, head_dim, 2)
    pad = n_blocks * 64 - t_len
    fp8_f = fp8.float()
    if pad:
        fp8_f = F.pad(fp8_f, (0, 0, 0, 0, 0, pad))
    exp = (
        scale.view(torch.uint8)
        .permute(0, 3, 1, 2)
        .contiguous()
        .reshape(n_blocks * 2, heads, head_dim)
        .to(torch.int32)
    )
    s = torch.pow(2.0, (exp - 127).float()).unsqueeze(1)
    return (
        (fp8_f.reshape(n_blocks * 2, 32, heads, head_dim) * s)
        .reshape(n_blocks * 64, heads, head_dim)[:t_len]
        .contiguous()
    )


def _make_mock_fia_v2(call_log: list[dict]):
    def _mock_fia_v2(
        query_fp8,
        key_fp8,
        value_fp8,
        *,
        input_layout,
        num_query_heads,
        num_key_value_heads,
        softmax_scale,
        dequant_scale_query,
        dequant_scale_key,
        dequant_scale_value,
        actual_seq_qlen,
        actual_seq_kvlen,
        sparse_mode,
        query_quant_mode,
        key_quant_mode,
        value_quant_mode,
        query_dtype,
        key_dtype,
        value_dtype,
        dequant_scale_query_dtype,
        dequant_scale_key_dtype,
        dequant_scale_value_dtype,
        out_dtype,
    ):
        assert input_layout == "TND"
        assert query_quant_mode == 6 and key_quant_mode == 6 and value_quant_mode == 8
        assert sparse_mode == 0
        assert (
            query_fp8.dtype == key_fp8.dtype == value_fp8.dtype == torch.float8_e4m3fn
        )
        assert query_dtype == key_dtype == value_dtype == torch.float8_e4m3fn
        assert (
            dequant_scale_query.dtype
            == dequant_scale_key.dtype
            == dequant_scale_value.dtype
            == dequant_scale_query_dtype
            == dequant_scale_key_dtype
            == dequant_scale_value_dtype
        )
        assert num_query_heads == query_fp8.shape[1]
        assert num_key_value_heads == key_fp8.shape[1]
        assert list(actual_seq_qlen) == list(actual_seq_kvlen)

        call_log.append(
            {
                "num_heads": num_query_heads,
                "actual_seq_qlen": list(actual_seq_qlen),
                "q_dtype": query_fp8.dtype,
                "v_scale_shape": tuple(dequant_scale_value.shape),
            }
        )

        q = _dequant_qk(query_fp8, dequant_scale_query)
        k = _dequant_qk(key_fp8, dequant_scale_key)
        v = _dequant_v(value_fp8, dequant_scale_value)

        outs = []
        start = 0
        for stop in actual_seq_qlen:
            q_seg = q[start:stop].transpose(0, 1).unsqueeze(0)  # [1, H, S, D]
            k_seg = k[start:stop].transpose(0, 1).unsqueeze(0)
            v_seg = v[start:stop].transpose(0, 1).unsqueeze(0)
            o_seg = F.scaled_dot_product_attention(
                q_seg, k_seg, v_seg, scale=softmax_scale
            )
            outs.append(o_seg.squeeze(0).transpose(0, 1))  # [S, H, D]
            start = stop
        return (torch.cat(outs, dim=0).to(out_dtype), None)

    return _mock_fia_v2


def _emulate_ulysses_all_ranks(world: int, run_rank):
    """In-process exact emulation of Ulysses input+output all_to_all_single across ranks."""
    sends_by_step: dict[int, list[torch.Tensor]] = {}
    recvs_by_step: dict[int, list[torch.Tensor]] = {}
    rank_step = {"step": 0}
    recorded_wire_bytes: list[int] = []

    def _run_pass(recording: bool):
        results = []
        for rank in range(world):
            rank_step["step"] = 0

            def fake_a2a(x: torch.Tensor, role: str | None = None) -> torch.Tensor:
                step = rank_step["step"]
                rank_step["step"] += 1
                if recording:
                    sends_by_step.setdefault(step, []).append(x.detach().clone())
                    if rank == 0:
                        recorded_wire_bytes.append(x.numel() * x.element_size())
                    return torch.empty_like(x)
                return recvs_by_step[step][rank].reshape(x.shape)

            with (
                patch(f"{_USP}._usp_all_to_all_single", fake_a2a),
                patch(f"{_USP}.get_ulysses_parallel_world_size", return_value=world),
                patch(f"{_USP}._ipc_ready_group", return_value=None),
            ):
                results.append(run_rank(rank))
        return results

    # Two-phase emulation: each collective step needs all ranks' sends before computing recvs.
    # For ulysses_attention_in_format there are 2 collectives (step 0: input QKV, step 1: output).
    # Run step-by-step barrier emulation by replaying until all steps are populated.
    # Step 0 recording:
    _run_pass(recording=True)
    for step, sends in sends_by_step.items():
        recvs_by_step[step] = [
            torch.cat([s.flatten().chunk(world)[r] for s in sends])
            for r in range(world)
        ]
    # Re-record step 1 with real step 0 recvs so output all_to_all gets real attend() outputs!
    sends_step1: list[torch.Tensor] = []
    for rank in range(world):
        rank_step["step"] = 0

        def fake_a2a_phase2(x: torch.Tensor, role: str | None = None) -> torch.Tensor:
            step = rank_step["step"]
            rank_step["step"] += 1
            if step == 0:
                return recvs_by_step[0][rank].reshape(x.shape)
            sends_step1.append(x.detach().clone())
            return torch.empty_like(x)

        with (
            patch(f"{_USP}._usp_all_to_all_single", fake_a2a_phase2),
            patch(f"{_USP}.get_ulysses_parallel_world_size", return_value=world),
            patch(f"{_USP}._ipc_ready_group", return_value=None),
        ):
            run_rank(rank)

    if sends_step1:
        recvs_by_step[1] = [
            torch.cat([s.flatten().chunk(world)[r] for s in sends_step1])
            for r in range(world)
        ]

    outputs = _run_pass(recording=False)
    return outputs, recorded_wire_bytes


@pytest.mark.parametrize("batch_size", [1, 2])
@pytest.mark.parametrize("head_chunk_size", [0, 2])
@pytest.mark.parametrize("offline_rotation", [False, True])
def test_mxfp8_ulysses_format_matches_eager_and_halves_wire_bytes(
    monkeypatch, mxfp8_env, batch_size, head_chunk_size, offline_rotation
):
    world = 2
    s_local = 64
    s_global = world * s_local
    heads = 8
    head_dim = 128

    monkeypatch.setenv(
        "SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE", str(head_chunk_size)
    )

    quant_calls = {"count": 0}

    def counted_quant(tensor, *, dst_type, axis):
        quant_calls["count"] += 1
        return _mock_dynamic_mx_quant(tensor, dst_type=dst_type, axis=axis)

    fia_calls: list[dict] = []
    monkeypatch.setattr(ascend_fa, "dynamic_mx_quant", counted_quant, raising=False)
    monkeypatch.setattr(
        ascend_fa,
        "fused_infer_attention_score_v2",
        _make_mock_fia_v2(fia_calls),
        raising=False,
    )
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)
    monkeypatch.setattr(usp_mod, "ulysses_group_agrees", lambda k, ok, dev: bool(ok))

    impl = mxfp8_env(
        num_heads=heads, head_size=head_dim, offline_rotation=offline_rotation
    )

    torch.manual_seed(2025)
    q_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.bfloat16)
    k_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.bfloat16)
    v_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.bfloat16)

    q_shards = q_full.chunk(world, dim=1)
    k_shards = k_full.chunk(world, dim=1)
    v_shards = v_full.chunk(world, dim=1)

    # Baseline: post-A2A eager AscendFAImpl.forward per rank's head shard, then gather heads
    h_local = heads // world
    expected_head_outs = [
        impl.forward(
            q_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
            k_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
            v_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
            None,
        )
        for r in range(world)
    ]
    expected_full = torch.cat(expected_head_outs, dim=2)

    # Reset counters before final replay measurement
    fia_calls.clear()
    quant_calls["count"] = 0

    group = object()

    def run_rank(rank: int) -> torch.Tensor:
        fmt = impl.ulysses_qkv_format(
            q_shards[rank], k_shards[rank], v_shards[rank], group
        )
        assert fmt is not None
        return usp_mod.ulysses_attention_in_format(
            fmt, q_shards[rank], k_shards[rank], v_shards[rank]
        )

    rank_outs, wire_bytes = _emulate_ulysses_all_ranks(world, run_rank)
    actual_full = torch.cat(rank_outs, dim=1)

    # Exact numerical equivalence to post-A2A eager MXFP8 attention
    assert torch.equal(actual_full, expected_full)

    # Wire-byte reduction on input QKV all-to-all: 396 B vs 768 B per (token, head) (~51.56%)
    expected_input_bytes = batch_size * s_local * heads * 396
    bf16_input_bytes = batch_size * s_local * heads * 3 * head_dim * 2
    assert wire_bytes[0] == expected_input_bytes
    assert wire_bytes[0] / bf16_input_bytes == pytest.approx(396 / 768)

    # Verify head chunking was preserved in FIA v2 calls (final pass had world ranks)
    expected_chunks_per_rank = 2 if head_chunk_size == 2 else 1
    final_pass_calls = fia_calls[-world * expected_chunks_per_rank :]
    assert all(
        c["num_heads"] == (2 if head_chunk_size == 2 else h_local)
        for c in final_pass_calls
    )
    assert all(c["q_dtype"] == torch.float8_e4m3fn for c in final_pass_calls)
    assert all(
        c["actual_seq_qlen"] == [s_global * i for i in range(1, batch_size + 1)]
        for c in final_pass_calls
    )

    # Verify zero dequantization & no post-A2A re-quantization in attend():
    # Each pass invokes encode() once per rank (3 dynamic_mx_quant calls per rank).
    assert quant_calls["count"] == 3 * world * 3  # 3 passes in emulator


def test_mxfp8_ulysses_format_multi_superblock_world4_fp16(monkeypatch, mxfp8_env):
    """Multi-superblock (S_local=128 > 64), B=2, world=4, D=64, FP16 exact equivalence."""
    world = 4
    batch_size = 2
    s_local = 128
    s_global = world * s_local
    heads = 8
    head_dim = 64

    monkeypatch.setenv("SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE", "0")
    fia_calls: list[dict] = []
    monkeypatch.setattr(
        ascend_fa, "dynamic_mx_quant", _mock_dynamic_mx_quant, raising=False
    )
    monkeypatch.setattr(
        ascend_fa,
        "fused_infer_attention_score_v2",
        _make_mock_fia_v2(fia_calls),
        raising=False,
    )
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)
    monkeypatch.setattr(usp_mod, "ulysses_group_agrees", lambda k, ok, dev: bool(ok))

    impl = mxfp8_env(num_heads=heads, head_size=head_dim, offline_rotation=False)

    torch.manual_seed(7)
    q_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.float16)
    k_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.float16)
    v_full = torch.randn(batch_size, s_global, heads, head_dim, dtype=torch.float16)

    h_local = heads // world
    expected_full = torch.cat(
        [
            impl.forward(
                q_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                k_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                v_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                None,
            )
            for r in range(world)
        ],
        dim=2,
    )

    q_shards = q_full.chunk(world, dim=1)
    k_shards = k_full.chunk(world, dim=1)
    v_shards = v_full.chunk(world, dim=1)
    group = object()

    def run_rank(rank: int) -> torch.Tensor:
        fmt = impl.ulysses_qkv_format(
            q_shards[rank], k_shards[rank], v_shards[rank], group
        )
        assert fmt is not None
        assert fmt.record_bytes == 3 * head_dim + 3 * (head_dim // 32)
        return usp_mod.ulysses_attention_in_format(
            fmt, q_shards[rank], k_shards[rank], v_shards[rank]
        )

    rank_outs, _ = _emulate_ulysses_all_ranks(world, run_rank)
    actual_full = torch.cat(rank_outs, dim=1)
    assert actual_full.dtype == torch.float16
    assert torch.equal(actual_full, expected_full)


def test_heterogeneous_ranks_vote_and_fallback_to_bf16(monkeypatch, mxfp8_env):
    """Rank 0 is Ascend 950 (MXFP8), rank 1 is non-950 -> MIN vote returns False on both."""
    group = object()
    world = 2
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)
    monkeypatch.setattr(
        usp_mod, "get_sp_group", lambda: SimpleNamespace(ulysses_group=group)
    )

    impl_rank0 = mxfp8_env(num_heads=8, head_size=128)
    monkeypatch.setattr(
        "sglang.srt.hardware_backend.npu.utils.is_ascend_950", lambda: False
    )
    impl_rank1 = mxfp8_env(num_heads=8, head_size=128)

    assert impl_rank0._quant_scheme == "MXFP8"
    assert impl_rank1._quant_scheme is None

    q = torch.randn(1, 64, 8, 128, dtype=torch.bfloat16)

    votes: list[int] = []

    def fake_all_reduce(tensor, op=None, group=None):
        assert op == dist.ReduceOp.MIN
        votes.append(int(tensor.item()))
        if len(votes) == world:
            agreed = min(votes)
            tensor.fill_(agreed)
        else:
            # Simulate second rank voting 0
            tensor.fill_(0)

    monkeypatch.setattr(dist, "all_reduce", fake_all_reduce)

    usp_mod._GROUP_AGREEMENT.clear()
    res0 = impl_rank0.ulysses_qkv_format(q, q, q, group)
    usp_mod._GROUP_AGREEMENT.clear()
    res1 = impl_rank1.ulysses_qkv_format(q, q, q, group)

    assert res0 is None
    assert res1 is None
    assert votes == [1, 0]


@pytest.mark.parametrize(
    "world,s_local,heads,head_dim,offline_rotation",
    [
        # Wan2.2-TI2V 17f (S_global=4400, s_local=2200 -> 24+40 straddle)
        (2, 2200, 4, 128, False),
        # Minimal unaligned edge (trail=1, lead=63)
        (2, 129, 4, 128, True),
        # 4-rank mixed aligned + unaligned boundaries (0->1 & 2->3 straddle, 1->2 aligned)
        (4, 160, 8, 128, False),
        # 4-rank all-unaligned boundaries (ranks 1 & 2 have BOTH lead > 0 and trail > 0)
        (4, 150, 8, 128, False),
    ],
)
def test_mxfp8_ulysses_straddle_path_is_bit_exact_and_single_collective(
    monkeypatch, mxfp8_env, world, s_local, heads, head_dim, offline_rotation
):
    """Non-64 s_local (e.g. Wan 17f/81f) stays bit-exact to eager MXFP8 FA in 1 A2A."""
    s_global = world * s_local
    monkeypatch.setenv("SGLANG_DIFFUSION_MXFP8_FA_HEAD_CHUNK_SIZE", "2")

    fia_calls: list[dict] = []
    monkeypatch.setattr(
        ascend_fa, "dynamic_mx_quant", _mock_dynamic_mx_quant, raising=False
    )
    monkeypatch.setattr(
        ascend_fa,
        "fused_infer_attention_score_v2",
        _make_mock_fia_v2(fia_calls),
        raising=False,
    )
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: world)
    monkeypatch.setattr(usp_mod, "ulysses_group_agrees", lambda k, ok, dev: bool(ok))

    impl = mxfp8_env(
        num_heads=heads, head_size=head_dim, offline_rotation=offline_rotation
    )

    torch.manual_seed(2026 + s_local)
    q_full = torch.randn(1, s_global, heads, head_dim, dtype=torch.bfloat16)
    k_full = torch.randn(1, s_global, heads, head_dim, dtype=torch.bfloat16)
    v_full = torch.randn(1, s_global, heads, head_dim, dtype=torch.bfloat16)

    h_local = heads // world
    expected_full = torch.cat(
        [
            impl.forward(
                q_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                k_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                v_full[:, :, r * h_local : (r + 1) * h_local, :].contiguous(),
                None,
            )
            for r in range(world)
        ],
        dim=2,
    )

    q_shards = q_full.chunk(world, dim=1)
    k_shards = k_full.chunk(world, dim=1)
    v_shards = v_full.chunk(world, dim=1)
    group = object()
    recorded_record_bytes: list[int] = []

    def run_rank(rank: int) -> torch.Tensor:
        with patch.object(dist, "get_rank", return_value=rank):
            fmt = impl.ulysses_qkv_format(
                q_shards[rank], k_shards[rank], v_shards[rank], group
            )
            assert fmt is not None
            if rank == 0:
                recorded_record_bytes.append(fmt.record_bytes)
            return usp_mod.ulysses_attention_in_format(
                fmt, q_shards[rank], k_shards[rank], v_shards[rank]
            )

    fia_calls.clear()
    rank_outs, wire_bytes = _emulate_ulysses_all_ranks(world, run_rank)
    actual_full = torch.cat(rank_outs, dim=1)

    assert torch.equal(actual_full, expected_full)
    # Single input QKV collective (step 0) + BF16 output collective (step 1)
    bf16_qkv_bytes = 3 * s_local * heads * head_dim * 2
    assert wire_bytes[0] == s_local * heads * recorded_record_bytes[0]
    assert wire_bytes[0] < bf16_qkv_bytes * (0.53 if s_local >= 1000 else 0.65)
    if s_local == 2200 and world == 2:
        # Wan 17f: 399 B vs 768 B = 51.95%
        assert recorded_record_bytes[0] == 399
    assert all(c["v_scale_shape"][0] == (s_global + 63) // 64 for c in fia_calls)


def test_mxfp8_ulysses_unaligned_multibatch_falls_back(monkeypatch, mxfp8_env):
    group = object()
    monkeypatch.setattr(dist, "get_world_size", lambda g=None: 2)
    monkeypatch.setattr(usp_mod, "ulysses_group_agrees", lambda k, ok, dev: bool(ok))
    impl = mxfp8_env(num_heads=8, head_size=128)
    q = torch.randn(2, 130, 8, 128, dtype=torch.bfloat16)
    assert impl.ulysses_qkv_format(q, q, q, group) is None
