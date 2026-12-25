# SPDX-License-Identifier: Apache-2.0
"""Unit tests for 2-rank vectorized uint4 IPC A2A split-copy kernels and BCG capture."""

from __future__ import annotations

from unittest import mock

import pytest
import torch

from sglang.kernels.ops.communication.ipc_a2a import load_ipc_a2a_sync
from sglang.multimodal_gen.runtime.layers.attention import layer as attn_layer_mod
from sglang.multimodal_gen.runtime.layers.attention.parallel import usp
from sglang.multimodal_gen.runtime.platforms import AttentionBackendEnum

pytestmark = pytest.mark.skipif(
    not torch.cuda.is_available(), reason="CUDA is required"
)


@pytest.mark.parametrize(
    "batch,s_q,s_kv,h_q,h_kv,d,strided_qkv",
    [
        (2, 64, 64, 32, 32, 128, False),  # LTX-2 video self-attn layout
        (2, 64, 64, 32, 32, 128, True),  # strided packed to_qkv slices
        (2, 64, 16, 32, 32, 64, False),  # LTX-2 v2a unequal Q vs KV
        (2, 16, 64, 32, 32, 64, False),  # LTX-2 a2v unequal Q vs KV
        (1, 33, 17, 16, 8, 64, False),  # odd seq lens + GQA heads
    ],
)
def test_split_copy_qkv_2rank_bitexact_and_cudagraph(
    batch: int,
    s_q: int,
    s_kv: int,
    h_q: int,
    h_kv: int,
    d: int,
    strided_qkv: bool,
):
    ops = load_ipc_a2a_sync()
    torch.manual_seed(13)

    if strided_qkv:
        packed = torch.randn(
            batch, s_q, 3 * h_q * d, device="cuda", dtype=torch.bfloat16
        )
        inner = h_q * d
        q = packed[..., :inner].view(batch, s_q, h_q, d)
        k = packed[..., inner : 2 * inner].view(batch, s_q, h_q, d)
        v = packed[..., 2 * inner :].view(batch, s_q, h_q, d)
    else:
        q = torch.randn(batch, s_q, h_q, d, device="cuda", dtype=torch.bfloat16)
        k = torch.randn(batch, s_kv, h_kv, d, device="cuda", dtype=torch.bfloat16)
        v = torch.randn(batch, s_kv, h_kv, d, device="cuda", dtype=torch.bfloat16)

    nq = batch * (2 * s_q) * (h_q // 2) * d
    nk = batch * (2 * s_kv) * (h_kv // 2) * d
    nv = nk
    n_tot = nq + nk + nv
    elems_per_vec = 16 // q.element_size()

    vq = usp._uint4_row_strides(q, h_q // 2)
    vk = usp._uint4_row_strides(k, h_kv // 2)
    vv = usp._uint4_row_strides(v, h_kv // 2)
    assert vq is not None and vk is not None and vv is not None

    for rank in (0, 1):
        loc = torch.zeros(n_tot, device="cuda", dtype=torch.bfloat16)
        peer = torch.zeros(n_tot, device="cuda", dtype=torch.bfloat16)

        ops.split_copy_qkv_2rank(
            q,
            k,
            v,
            loc,
            peer,
            vq[0],
            vq[1],
            vq[2],
            vk[0],
            vk[1],
            vk[2],
            nq // elems_per_vec,
            vv[0],
            vv[1],
            vv[2],
            (nq + nk) // elems_per_vec,
            rank,
        )

        # Verify bit-exact match for both local and peer destination halves
        for t, s_l, h_g, off, n_g in (
            (q, s_q, h_q, 0, nq),
            (k, s_kv, h_kv, nq, nk),
            (v, s_kv, h_kv, nq + nk, nv),
        ):
            half = h_g // 2
            l_view = loc.narrow(0, off, n_g).view(batch, 2 * s_l, half, d)
            p_view = peer.narrow(0, off, n_g).view(batch, 2 * s_l, half, d)
            assert torch.equal(
                l_view.narrow(1, rank * s_l, s_l),
                t[:, :, rank * half : (rank + 1) * half],
            )
            assert torch.equal(
                p_view.narrow(1, rank * s_l, s_l),
                t[:, :, (1 - rank) * half : (2 - rank) * half],
            )

        # Verify CUDA Graph capture & replay bit-exactness
        loc_g = torch.zeros_like(loc)
        peer_g = torch.zeros_like(peer)
        g = torch.cuda.CUDAGraph()
        st = torch.cuda.Stream()
        with torch.cuda.stream(st):
            ops.split_copy_qkv_2rank(
                q,
                k,
                v,
                loc_g,
                peer_g,
                vq[0],
                vq[1],
                vq[2],
                vk[0],
                vk[1],
                vk[2],
                nq // elems_per_vec,
                vv[0],
                vv[1],
                vv[2],
                (nq + nk) // elems_per_vec,
                rank,
            )
            loc_g.zero_()
            peer_g.zero_()
            with torch.cuda.graph(g):
                ops.split_copy_qkv_2rank(
                    q,
                    k,
                    v,
                    loc_g,
                    peer_g,
                    vq[0],
                    vq[1],
                    vq[2],
                    vk[0],
                    vk[1],
                    vk[2],
                    nq // elems_per_vec,
                    vv[0],
                    vv[1],
                    vv[2],
                    (nq + nk) // elems_per_vec,
                    rank,
                )
        g.replay()
        torch.cuda.synchronize()
        assert torch.equal(loc_g, loc)
        assert torch.equal(peer_g, peer)


@pytest.mark.parametrize("batch,s_local,h_local,d", [(2, 64, 16, 128), (2, 17, 16, 64)])
def test_split_copy_output_2rank_bitexact(
    batch: int, s_local: int, h_local: int, d: int
):
    ops = load_ipc_a2a_sync()
    torch.manual_seed(19)
    x = torch.randn(batch, 2 * s_local, h_local, d, device="cuda", dtype=torch.bfloat16)
    n_out = batch * s_local * (2 * h_local) * d
    vec = usp._uint4_row_strides(x, h_local)
    assert vec is not None

    for rank in (0, 1):
        loc = torch.zeros(n_out, device="cuda", dtype=torch.bfloat16)
        peer = torch.zeros(n_out, device="cuda", dtype=torch.bfloat16)
        ops.split_copy_output_2rank(x, loc, peer, vec[0], vec[1], vec[2], rank)
        l_view = loc.view(batch, s_local, 2 * h_local, d)
        p_view = peer.view(batch, s_local, 2 * h_local, d)
        assert torch.equal(
            l_view[:, :, rank * h_local : (rank + 1) * h_local],
            x.narrow(1, rank * s_local, s_local),
        )
        assert torch.equal(
            p_view[:, :, rank * h_local : (rank + 1) * h_local],
            x.narrow(1, (1 - rank) * s_local, s_local),
        )


def test_uint4_row_strides_rejects_unaligned():
    # half_heads * d = 2 * 3 = 6 bf16 (12 bytes, not divisible by 16)
    t = torch.zeros(1, 8, 4, 3, device="cuda", dtype=torch.bfloat16)
    assert usp._uint4_row_strides(t, 2) is None


def test_can_capture_2rank_ipc_dense_attention_guards():
    layer = object.__new__(attn_layer_mod.USPAttention)
    layer.capture_dense_attention = True
    layer.backend = AttentionBackendEnum.TORCH_CUDNN_SDPA
    layer.enable_packed_qkv_input_a2a = False
    layer.skip_sequence_parallel = False
    layer.attn_impl = mock.MagicMock()
    layer.attn_impl.ulysses_qkv_format = None

    q = torch.zeros(2, 64, 32, 64, device="cuda", dtype=torch.bfloat16)
    kv = torch.zeros(2, 16, 32, 64, device="cuda", dtype=torch.bfloat16)

    with (
        mock.patch.object(
            attn_layer_mod, "_safe_sequence_parallel_world_size", lambda: 2
        ),
        mock.patch.object(attn_layer_mod, "get_ulysses_parallel_world_size", lambda: 2),
        mock.patch.object(attn_layer_mod, "get_ring_parallel_world_size", lambda: 1),
        mock.patch.object(usp, "_ipc_ready_group", lambda: object()),
    ):
        assert attn_layer_mod._can_capture_dense_attention(layer, (q, kv, kv), {})
        # Masked or varlen calls must still break
        assert not attn_layer_mod._can_capture_dense_attention(
            layer,
            (q, kv, kv),
            {"attn_mask": torch.ones(2, 16, device="cuda", dtype=torch.bool)},
        )
        assert not attn_layer_mod._can_capture_dense_attention(
            layer, (q, kv, kv), {"seq_lens": [16, 16]}
        )
        # Packed QKV side-stream mode must decline
        layer.enable_packed_qkv_input_a2a = True
        assert not attn_layer_mod._can_capture_dense_attention(layer, (q, kv, kv), {})
        layer.enable_packed_qkv_input_a2a = False

    # World size != 2 declines 2-rank IPC capture
    with (
        mock.patch.object(
            attn_layer_mod, "_safe_sequence_parallel_world_size", lambda: 4
        ),
        mock.patch.object(attn_layer_mod, "get_ulysses_parallel_world_size", lambda: 4),
        mock.patch.object(attn_layer_mod, "get_ring_parallel_world_size", lambda: 1),
        mock.patch.object(usp, "_ipc_ready_group", lambda: object()),
    ):
        assert not attn_layer_mod._can_capture_dense_attention(layer, (q, kv, kv), {})

    # LocalAttention with capture_dense_attention="local" captures even at sp=2
    local_layer = object.__new__(attn_layer_mod.LocalAttention)
    local_layer.capture_dense_attention = "local"
    local_layer.backend = AttentionBackendEnum.FA
    with mock.patch.object(
        attn_layer_mod, "_safe_sequence_parallel_world_size", lambda: 2
    ):
        assert attn_layer_mod._can_capture_dense_attention(local_layer, (q, kv, kv), {})
