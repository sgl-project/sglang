"""SM90 arch gate and host planner tests for packed-FP8 sparse MLA decode."""

import sys
from types import SimpleNamespace

import pytest
import torch

import sglang.kernels.arch as arch_module
from sglang.kernels.arch._cuda import CudaArch
from sglang.kernels.arch._hip import HipArch
from sglang.kernels.arch.base import DeviceArch
from sglang.kernels.ops.attention import glm_loop_sparse_decode
from sglang.srt.layers.attention.dsa import dsa_loop
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")


def _cuda_arch(major: int, minor: int) -> CudaArch:
    arch = CudaArch()
    arch.props = SimpleNamespace(major=major, minor=minor)
    return arch


def _hip_arch(gcn_arch: str, major: int = 9, minor: int = 0) -> HipArch:
    arch = HipArch()
    arch.props = SimpleNamespace(gcnArchName=gcn_arch, major=major, minor=minor)
    return arch


def _make_decode_dispatch_fixtures(
    *,
    num_heads: int,
    topk_a: int,
    window: int,
    dual_bank: bool,
    packed_workspace: glm_loop_sparse_decode.SparseDecodeWorkspace,
    legacy_workspace: glm_loop_sparse_decode.SparseDecodeWorkspace | None = None,
):
    kv = torch.empty((16, 1, 656), dtype=torch.float8_e4m3fn)
    kv_layers = SimpleNamespace(read=lambda _layer_id: SimpleNamespace(key=lambda: kv))
    if legacy_workspace is None:
        legacy_workspace = glm_loop_sparse_decode.SparseDecodeWorkspace()
    backend = SimpleNamespace(
        dsa_kv_cache_store_fp8=True,
        dsa_kv_cache_store_fp4=False,
        dsa_index_kpool=1,
        attn_dcp_size=1,
        dsa_index_topk=topk_a,
        device_sm_major=9,
        device_capability=(9, 0),
        kv_layers=kv_layers,
        loop_split_decode_workspace=legacy_workspace,
        loop_packed_fp8_decode_workspace=packed_workspace,
        loop_fused_fp8_decode=False,
        loop_fused_fp4_decode=False,
    )
    layer = SimpleNamespace(
        layer_id=1,
        tp_q_head_num=num_heads,
        loop_prefix_layer_id=0 if dual_bank else None,
        loop_window=window,
        loop_split_decode=True,
        v_head_dim=512,
    )
    forward_batch = SimpleNamespace(
        forward_mode=SimpleNamespace(
            is_decode=lambda: True,
            is_target_verify=lambda: False,
            is_draft_extend_v2=lambda: False,
        )
    )
    return backend, layer, forward_batch, kv


@pytest.mark.parametrize(
    "arch,expected",
    [
        (_cuda_arch(8, 0), False),
        (_cuda_arch(8, 9), False),
        (_cuda_arch(9, 0), True),
        (_cuda_arch(10, 0), False),
        (_cuda_arch(10, 3), False),
        (_cuda_arch(12, 0), False),
        (_hip_arch("gfx90a", major=9, minor=0), False),
        (_hip_arch("gfx950", major=9, minor=5), False),
        (DeviceArch(), False),
    ],
)
def test_sm90_packed_fp8_decode_arch_gate(monkeypatch, arch, expected):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", arch)
    kv = torch.empty((16, 1, 656), dtype=torch.float8_e4m3fn)
    assert glm_loop_sparse_decode.packed_fp8_decode_supported(kv) is expected
    layer_h8 = SimpleNamespace(tp_q_head_num=8, loop_prefix_layer_id=None)
    assert dsa_loop._sm90_packed_fp8_max_rows(layer_h8, kv) == (
        dsa_loop.SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
        if expected
        else dsa_loop.SPLIT_DECODE_MAX_ROWS
    )
    assert dsa_loop.packed_fp8_workspace_entries(8) == (
        glm_loop_sparse_decode.sm90_packed_fp8_reserved_entries(8) if expected else 0
    )


def test_sm90_packed_fp8_decode_rejects_bf16_fp4_and_paged(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))
    bf16_kv = torch.empty((16, 1, 576), dtype=torch.bfloat16)
    assert glm_loop_sparse_decode.packed_fp8_decode_supported(bf16_kv) is False
    fp4_kv = torch.empty((16, 1, 512), dtype=torch.uint8)
    assert glm_loop_sparse_decode.packed_fp8_decode_supported(fp4_kv) is False
    arena = torch.empty((4, 8, 2, 656), dtype=torch.float8_e4m3fn)
    paged_view = arena[:, :, :1, :]
    assert glm_loop_sparse_decode.packed_fp8_decode_supported(paged_view) is False


def test_sm90_packed_fp8_plan_sweep_invariants(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))
    assert (
        dsa_loop.SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
        == glm_loop_sparse_decode.SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
    )
    assert (
        dsa_loop.SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS
        == glm_loop_sparse_decode.SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS
    )

    for heads in (1, 8, 16, 32, 64, 128):
        max_rows = (
            dsa_loop.SM90_PACKED_FP8_LOW_HEAD_MAX_ROWS
            if heads <= 16
            else dsa_loop.SM90_PACKED_FP8_DUAL_BANK_MAX_ROWS
        )
        reserved = dsa_loop.packed_fp8_workspace_entries(heads)
        workspace = glm_loop_sparse_decode.SparseDecodeWorkspace()
        workspace.reserve(entries=reserved, d_v=512, device=torch.device("cpu"))
        lse_ptr = workspace.lse.data_ptr()
        acc_ptr = workspace.acc.data_ptr()

        for rows in range(1, max_rows + 1):
            for topk_a in (128, 512, 1024, 1152, 1280, 1536, 1792, 2048):
                for window in (0, 128, 256, 2048):
                    admitted = glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
                        rows=rows,
                        num_heads=heads,
                        topk_a=topk_a,
                        topk_b=window,
                        workspace=workspace,
                    )
                    if not admitted:
                        continue
                    _, _, _, splits_a, splits_b, _, entries = (
                        glm_loop_sparse_decode._sm90_packed_fp8_split_plan(
                            rows=rows,
                            num_heads=heads,
                            topk_a=topk_a,
                            topk_b=window,
                        )
                    )
                    assert (topk_a // 64) % splits_a == 0
                    if window:
                        assert (window // 64) % splits_b == 0
                    assert entries <= reserved
                    if entries > 0:
                        workspace.take(
                            entries=entries, d_v=512, device=torch.device("cpu")
                        )
                        assert workspace.lse.data_ptr() == lse_ptr
                        assert workspace.acc.data_ptr() == acc_ptr


def test_sm90_packed_fp8_rejects_workspace_overflow(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))

    reserved = dsa_loop.packed_fp8_workspace_entries(32)
    assert reserved == 12288
    workspace = glm_loop_sparse_decode.SparseDecodeWorkspace()
    workspace.reserve(entries=reserved, d_v=512, device=torch.device("cpu"))
    lse_ptr = workspace.lse.data_ptr()
    acc_ptr = workspace.acc.data_ptr()

    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=64, num_heads=32, topk_a=128, topk_b=128, workspace=workspace
        )
        is True
    )
    workspace.take(entries=8192, d_v=512, device=torch.device("cpu"))
    assert workspace.lse.data_ptr() == lse_ptr
    assert workspace.acc.data_ptr() == acc_ptr

    for rows, topk_a, window in (
        (97, 128, 128),
        (128, 128, 128),
        (128, 2048, 2048),
    ):
        assert (
            glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
                rows=rows,
                num_heads=32,
                topk_a=topk_a,
                topk_b=window,
                workspace=workspace,
            )
            is False
        )
        backend, layer, forward_batch, kv = _make_decode_dispatch_fixtures(
            num_heads=32,
            topk_a=topk_a,
            window=window,
            dual_bank=True,
            packed_workspace=workspace,
        )
        q_all = torch.empty((rows, 32, 576), dtype=torch.bfloat16)
        prefix_slots = torch.empty((rows, topk_a), dtype=torch.int32)
        assert (
            dsa_loop.split_decode_applies(
                backend,
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                kv_cache=kv,
                attn_sink=None,
                prefix_slots=prefix_slots,
            )
            is False
        )

    small_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()
    small_ws.reserve(entries=4096, d_v=512, device=torch.device("cpu"))
    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=64, num_heads=32, topk_a=128, topk_b=128, workspace=small_ws
        )
        is False
    )

    unreserved_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()
    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=64, num_heads=32, topk_a=128, topk_b=128, workspace=unreserved_ws
        )
        is False
    )
    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=512, num_heads=8, topk_a=2048, topk_b=0, workspace=unreserved_ws
        )
        is True
    )


def test_sm90_packed_fp8_workspace_isolated_across_fallback(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda device=None: (9, 0))

    legacy_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()
    legacy_ws.reserve(
        entries=dsa_loop.split_decode_workspace_entries(32),
        d_v=512,
        device=torch.device("cpu"),
    )
    packed_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()
    packed_entries = dsa_loop.packed_fp8_workspace_entries(32)
    assert packed_entries == 12288
    packed_ws.reserve(entries=packed_entries, d_v=512, device=torch.device("cpu"))

    packed_lse_obj = packed_ws.lse
    packed_acc_obj = packed_ws.acc
    packed_lse_ptr = packed_ws.lse.data_ptr()
    packed_acc_ptr = packed_ws.acc.data_ptr()
    legacy_lse_ptr = legacy_ws.lse.data_ptr()

    backend, layer, forward_batch, kv = _make_decode_dispatch_fixtures(
        num_heads=32,
        topk_a=128,
        window=2048,
        dual_bank=True,
        packed_workspace=packed_ws,
        legacy_workspace=legacy_ws,
    )

    events = []

    def _fake_window(_backend, *, layer, forward_batch, num_rows, dtype, **_kwargs):
        return torch.zeros((num_rows, layer.loop_window), dtype=dtype), None, None

    def _fake_dequant(kv_in, slots, *, keep_physical_slots=False):
        return torch.empty((slots.numel(), 576), dtype=torch.bfloat16), slots

    def _fake_sparse_decode(**kwargs):
        rows = kwargs["q"].shape[0]
        num_heads = kwargs["num_heads"]
        topk_a = kwargs["idx_a"].shape[1]
        topk_b = kwargs["idx_b"].shape[1]
        ws = kwargs["workspace"]
        if kwargs["packed_fp8"]:
            _, _, _, _, _, _, entries = (
                glm_loop_sparse_decode._sm90_packed_fp8_split_plan(
                    rows=rows, num_heads=num_heads, topk_a=topk_a, topk_b=topk_b
                )
            )
            ws.take(entries=entries, d_v=512, device=torch.device("cpu"))
        else:
            block_h, _, target = glm_loop_sparse_decode._decode_config(rows, num_heads)
            head_blocks = (num_heads + block_h - 1) // block_h
            splits_a = glm_loop_sparse_decode._splits(rows, head_blocks, topk_a, target)
            splits_b = max(1, min(splits_a * topk_b // topk_a, topk_b // 64))
            entries = rows * (splits_a + splits_b) * head_blocks * block_h
            ws.take(entries=entries, d_v=512, device=torch.device("cpu"))
        events.append((rows, kwargs["packed_fp8"], ws, entries))
        return torch.empty((rows, num_heads, 512), dtype=torch.bfloat16)

    monkeypatch.setattr(dsa_loop, "_current_bank_window", _fake_window)
    monkeypatch.setattr(dsa_loop, "dequant_selected", _fake_dequant)
    monkeypatch.setattr(
        glm_loop_sparse_decode, "sparse_mla_decode", _fake_sparse_decode
    )

    q_1 = torch.empty((1, 32, 576), dtype=torch.bfloat16)
    slots_1 = torch.zeros((1, 128), dtype=torch.int32)
    assert (
        dsa_loop.split_decode_applies(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            q_all=q_1,
            kv_cache=kv,
            attn_sink=None,
            prefix_slots=slots_1,
        )
        is True
    )
    dsa_loop.forward_split_decode(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        q=q_1,
        prefix_slots=slots_1,
        sm_scale=1.0,
    )
    assert events[-1] == (1, True, packed_ws, 1088)
    assert packed_ws.lse is packed_lse_obj
    assert packed_ws.acc is packed_acc_obj
    assert packed_ws.lse.data_ptr() == packed_lse_ptr
    assert packed_ws.acc.data_ptr() == packed_acc_ptr
    assert legacy_ws.lse.data_ptr() == legacy_lse_ptr

    q_64 = torch.empty((64, 32, 576), dtype=torch.bfloat16)
    slots_64 = torch.zeros((64, 128), dtype=torch.int32)
    assert (
        dsa_loop.split_decode_applies(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            q_all=q_64,
            kv_cache=kv,
            attn_sink=None,
            prefix_slots=slots_64,
        )
        is True
    )
    dsa_loop.forward_split_decode(
        backend,
        layer=layer,
        forward_batch=forward_batch,
        q=q_64,
        prefix_slots=slots_64,
        sm_scale=1.0,
    )
    assert events[-1] == (64, False, legacy_ws, 69632)
    assert legacy_ws.lse.numel() == 69632
    assert packed_ws.lse is packed_lse_obj
    assert packed_ws.acc is packed_acc_obj
    assert packed_ws.lse.data_ptr() == packed_lse_ptr
    assert packed_ws.acc.data_ptr() == packed_acc_ptr
    assert packed_ws.lse.numel() == packed_entries

    aliased_backend = SimpleNamespace(
        loop_split_decode_workspace=legacy_ws,
        loop_packed_fp8_decode_workspace=legacy_ws,
    )
    assert dsa_loop._sm90_packed_fp8_workspace(aliased_backend) is None
    assert (
        dsa_loop._sm90_packed_fp8_workspace(
            SimpleNamespace(loop_split_decode_workspace=legacy_ws)
        )
        is None
    )


@pytest.mark.parametrize("topk_a", (1152, 1280, 1536, 1792))
@pytest.mark.parametrize("window", (0, 128))
def test_sm90_packed_fp8_rejects_non_divisible_splits(monkeypatch, topk_a, window):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))
    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=1, num_heads=8, topk_a=topk_a, topk_b=window
        )
        is False
    )


def test_sm90_packed_fp8_rejects_non_divisible_window_bank(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))
    assert (
        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
            rows=1, num_heads=8, topk_a=2048, topk_b=320
        )
        is False
    )


def test_sm90_packed_fp8_admits_standard_shapes(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))

    for heads, max_rows in ((8, 512), (64, 128)):
        reserved = dsa_loop.packed_fp8_workspace_entries(heads)
        workspace = glm_loop_sparse_decode.SparseDecodeWorkspace()
        workspace.reserve(entries=reserved, d_v=512, device=torch.device("cpu"))
        for topk_a in (1024, 2048):
            for window in (0, 128):
                for rows in range(1, max_rows + 1):
                    assert (
                        glm_loop_sparse_decode.packed_fp8_decode_plan_supported(
                            rows=rows,
                            num_heads=heads,
                            topk_a=topk_a,
                            topk_b=window,
                            workspace=workspace,
                        )
                        is True
                    )

        backend, layer, forward_batch, kv = _make_decode_dispatch_fixtures(
            num_heads=heads,
            topk_a=2048,
            window=128,
            dual_bank=True,
            packed_workspace=workspace,
        )
        q_all = torch.empty((max_rows, heads, 576), dtype=torch.bfloat16)
        prefix_slots = torch.empty((max_rows, 2048), dtype=torch.int32)
        assert (
            dsa_loop.split_decode_applies(
                backend,
                layer=layer,
                forward_batch=forward_batch,
                q_all=q_all,
                kv_cache=kv,
                attn_sink=None,
                prefix_slots=prefix_slots,
            )
            is True
        )


def test_sm90_packed_fp8_forward_dispatch_fallback(monkeypatch):
    monkeypatch.setattr(arch_module, "_DEVICE_ARCH", _cuda_arch(9, 0))

    reserved = dsa_loop.packed_fp8_workspace_entries(8)
    packed_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()
    packed_ws.reserve(entries=reserved, d_v=512, device=torch.device("cpu"))
    legacy_ws = glm_loop_sparse_decode.SparseDecodeWorkspace()

    for topk_a, expect_packed in ((1536, False), (2048, True)):
        backend, layer, forward_batch, _ = _make_decode_dispatch_fixtures(
            num_heads=8,
            topk_a=topk_a,
            window=0,
            dual_bank=False,
            packed_workspace=packed_ws,
            legacy_workspace=legacy_ws,
        )
        calls = {"dequant": 0, "packed_fp8": None, "workspace": None}

        def _fake_dequant(kv, slots, *, keep_physical_slots=False):
            calls["dequant"] += 1
            return torch.empty((slots.numel(), 576), dtype=torch.bfloat16), slots

        def _fake_sparse_decode(**kwargs):
            calls["packed_fp8"] = kwargs["packed_fp8"]
            calls["workspace"] = kwargs["workspace"]
            return torch.empty((kwargs["q"].shape[0], kwargs["num_heads"], 512))

        monkeypatch.setattr(dsa_loop, "dequant_selected", _fake_dequant)
        monkeypatch.setattr(
            glm_loop_sparse_decode, "sparse_mla_decode", _fake_sparse_decode
        )

        q = torch.empty((1, 8, 576), dtype=torch.bfloat16)
        prefix_slots = torch.zeros((1, topk_a), dtype=torch.int32)
        dsa_loop.forward_split_decode(
            backend,
            layer=layer,
            forward_batch=forward_batch,
            q=q,
            prefix_slots=prefix_slots,
            sm_scale=1.0,
        )
        assert calls["packed_fp8"] is expect_packed
        assert calls["dequant"] == (0 if expect_packed else 1)
        assert calls["workspace"] is (packed_ws if expect_packed else legacy_ws)


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
