# SPDX-License-Identifier: Apache-2.0
"""Host-side packing and pointer tables of the Qwen4-35B-A3B launches.

The experts are SGLang's own FusedMoE params (AITER layout), read in place. The
bf16 matrices SGLang keeps row-major and the kernel streams through its MFMA tiles
(the GDN and QSA projections, hyper-connection mixers, router, PLE, MTP input
fusion) are packed here; GDN's narrow in_proj_ba is read in place. Plain torch: the
kernel module does not import it, so it stays out of the kernels' cache key."""

import torch

from . import layout as LY
from .config import HIDDEN, MOE_INTER, N_EXPERTS


def pack_bf16(w: torch.Tensor) -> torch.Tensor:
    """Pack BF16 ``[N, K]`` for the kernel's 16-row, 64-K MFMA tiles: tile (16-row
    group, 64-K chunk) is 2 KB, its 32-K half h 1 KB of 64 lanes, lane l holding row
    l % 16, K 8 (l / 16) .. + 8 of the half. The same order as AITER's
    ``shuffle_weight(w, (16, 16))`` of a bf16 matrix."""
    rows, k = w.shape
    if rows % 16 or k % 64:
        raise ValueError(
            f"BF16 matrix dimensions must be divisible by (16, 64), got {(rows, k)}"
        )
    w16 = w.view(torch.int16).reshape(rows // 16, 16, k // 64, 2, 4, 8)
    return w16.permute(0, 2, 3, 4, 1, 5).contiguous().view(-1)


def unpack_bf16(p: torch.Tensor, rows: int, k: int) -> torch.Tensor:
    """``pack_bf16``'s inverse: the packed (or AITER (16, 16)-shuffled) bf16 storage
    of ``[rows, k]`` -> the row-major matrix."""
    w16 = p.contiguous().view(torch.int16).reshape(rows // 16, k // 64, 2, 4, 16, 8)
    return w16.permute(0, 4, 1, 2, 3, 5).reshape(rows, k).view(torch.bfloat16)


def check_moe_params(m):
    """Shape / dtype / layout asserts on the (sglang) BF16 MoE params the kernel reads:
    w13 [257, 2 * 512, 2048], w2 [257, 2048, 512], contiguous."""
    E = N_EXPERTS + 1
    for k, shape, nbytes in (
        ("gu", (E, 2 * MOE_INTER, HIDDEN), LY.GU_BYTES),
        ("dn", (E, HIDDEN, MOE_INTER), LY.DN_BYTES),
    ):
        t = m[k]
        assert t.dtype == torch.bfloat16 and tuple(t.shape) == shape, (k, t.shape)
        assert t.is_contiguous() and t[0].numel() * 2 == nbytes, k


def pack_hc_down(w_down, w_inj=None):
    """Mix down weights [HC_LOWRANK, HC_DIM] + one extra 16-row tile whose rows 0..3 are the
    combine-gate (inject) rows: the down GEMM of a K-slice also yields the gate
    partials."""
    extra = torch.zeros(16, w_down.shape[1], dtype=w_down.dtype, device=w_down.device)
    if w_inj is not None:
        extra[: w_inj.shape[0]] = w_inj
    return pack_bf16(torch.cat([w_down, extra], dim=0).contiguous())


def pack_router(lw):
    """Router rows: the 256 routed logits, the shared-expert gate, 15 zero rows."""
    gate, shared = lw["mlp.gate.weight"], lw["mlp.shared_expert_gate.weight"]
    pad = torch.zeros(15, HIDDEN, dtype=torch.bfloat16, device=gate.device)
    return pack_bf16(torch.cat([gate, shared, pad], dim=0).contiguous())


def pack_hc(lw, name):
    p = f"{name}."
    return {
        "norm": lw[p + "hc_norm.weight"].contiguous(),
        "down": pack_hc_down(
            lw[p + "input_mix_weight_down.weight"], lw[p + "block_inject_weight.weight"]
        ),
        "up": pack_bf16(lw[p + "input_mix_weight_up.weight"].contiguous()),
        "inj": lw[p + "block_inject_weight.weight"].contiguous(),
    }


def pack_gdn_layer(lw, moe, proj):
    """A GDN layer's views. moe: SGLang's FusedMoE params (read in place); proj: the
    layer's bf16 projections {"ip": in_proj_qkvz, "out": out_proj, "ba": in_proj_ba}
    as SGLang keeps them (row-major [N, K]): in_proj_qkvz and out_proj packed for the
    MFMA tiles, in_proj_ba read in place (the GDN core dots its head's two rows)."""
    a = "linear_attn."
    return {
        "hca": pack_hc(lw, "attn_hyper_connection"),
        "hcm": pack_hc(lw, "mlp_hyper_connection"),
        "ip": pack_bf16(proj["ip"]),
        "conv_w": lw[a + "conv1d.weight"].squeeze(1).contiguous(),
        "neg_a": (-torch.exp(lw[a + "A_log"].float())).contiguous(),
        "dt_bias": lw[a + "dt_bias"].float().contiguous(),
        "norm_w": lw[a + "norm.weight"].float().contiguous(),
        "out": pack_bf16(proj["out"]),
        "ba": proj["ba"],
        "router": pack_router(lw),
        "moe": moe,
    }


def gdn_ptr_row(t, conv_state, ssm_state):
    """Pointer table row of a GDN layer; conv / ssm state: the base of the layer's
    [slots, ...] pools."""
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_IP] = t["ip"].data_ptr()
    row[LY.P_CONV_W] = t["conv_w"].data_ptr()
    row[LY.P_NEG_A] = t["neg_a"].data_ptr()
    row[LY.P_DT_BIAS] = t["dt_bias"].data_ptr()
    row[LY.P_NORM_W] = t["norm_w"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_CONV_STATE] = conv_state.data_ptr()
    row[LY.P_SSM_STATE] = ssm_state.data_ptr()
    row[LY.P_BA] = t["ba"].data_ptr()
    return row


def pack_qsa_proj(proj):
    """SGLang's qkv_proj and indexer.index_qk_proj (bf16 [N, K]) as the kernel's one
    packed projection [QP_ROWS, HIDDEN]."""
    return pack_bf16(torch.cat([proj["qp"], proj["qp2"]]))


def pack_qsa_layer(lw, moe, proj):
    """A QSA layer's views. proj: SGLang's bf16 projections {"qp": qkv_proj, "qp2":
    indexer.index_qk_proj, "out": o_proj} (row-major [N, K]), packed."""
    a = "self_attn."
    return {
        "hca": pack_hc(lw, "attn_hyper_connection"),
        "hcm": pack_hc(lw, "mlp_hyper_connection"),
        "qp": pack_qsa_proj(proj),
        "qnorm": lw[a + "q_norm.weight"].contiguous(),
        "knorm": lw[a + "k_norm.weight"].contiguous(),
        "iqnorm": lw[a + "indexer.q_layernorm.weight"].contiguous(),
        "iknorm": lw[a + "indexer.k_layernorm.weight"].contiguous(),
        "out": pack_bf16(proj["out"]),
        "router": pack_router(lw),
        "moe": moe,
    }


def _common_rows(row, t):
    """The hyper-connection, router and MoE pointers every layer row carries."""
    row[LY.P_HCA_NORM] = t["hca"]["norm"].data_ptr()
    row[LY.P_HCA_DOWN] = t["hca"]["down"].data_ptr()
    row[LY.P_HCA_UP] = t["hca"]["up"].data_ptr()
    row[LY.P_HCA_INJ] = t["hca"]["inj"].data_ptr()
    row[LY.P_HCM_NORM] = t["hcm"]["norm"].data_ptr()
    row[LY.P_HCM_DOWN] = t["hcm"]["down"].data_ptr()
    row[LY.P_HCM_UP] = t["hcm"]["up"].data_ptr()
    row[LY.P_HCM_INJ] = t["hcm"]["inj"].data_ptr()
    row[LY.P_ROUTER] = t["router"].data_ptr()
    row[LY.P_GU] = t["moe"]["gu"].data_ptr()
    row[LY.P_DN] = t["moe"]["dn"].data_ptr()


def qsa_ptr_row(t, k_buf, v_buf, ring, comp):
    """Pointer table row of a QSA layer (and its KV / index-ring / compressed
    buffers)."""
    for b in (k_buf, v_buf):  # addressed with 64-bit pointers (any pool size)
        assert b.is_contiguous() and b.shape[-2:] == (2, 256)
    for b in (ring, comp):
        assert b.is_contiguous() and b.numel() * b.element_size() < 2**32, (
            "buffer offsets are 32-bit"
        )
    row = [0] * LY.N_PTR
    _common_rows(row, t)
    row[LY.P_IP] = t["qp"].data_ptr()
    row[LY.P_OUT] = t["out"].data_ptr()
    row[LY.P_QNORM] = t["qnorm"].data_ptr()
    row[LY.P_KNORM] = t["knorm"].data_ptr()
    row[LY.P_IQNORM] = t["iqnorm"].data_ptr()
    row[LY.P_IKNORM] = t["iknorm"].data_ptr()
    row[LY.P_KBUF] = k_buf.data_ptr()
    row[LY.P_VBUF] = v_buf.data_ptr()
    row[LY.P_RING] = ring.data_ptr()
    row[LY.P_COMP] = comp.data_ptr()
    return row


def global_ptr_row(
    positions,
    out_cache_loc,
    req_pool_idx,
    seq_lens,
    req_to_token,
    cos_sin,
    rope_pos,
    mamba_map,
):
    assert cos_sin.dtype == torch.bfloat16 and req_to_token.dtype == torch.int32
    row = [0] * LY.N_PTR
    row[LY.G_MAMBA_MAP] = mamba_map.data_ptr()
    row[LY.G_POS] = positions.data_ptr()
    row[LY.G_LOC] = out_cache_loc.data_ptr()
    row[LY.G_REQ] = req_pool_idx.data_ptr()
    row[LY.G_SEQ] = seq_lens.data_ptr()
    row[LY.G_RTT] = req_to_token.data_ptr()
    row[LY.G_COS] = cos_sin.data_ptr()
    row[LY.G_ROPEPOS] = rope_pos.data_ptr()
    return row


def pack_ple(lw):
    """PLE weights of layer 1: packed [key_proj; value_proj] + norms + dilated conv weight."""
    p = "ple."
    w = torch.cat(
        [lw[p + "key_proj.weight"], lw[p + "value_proj.weight"]], dim=0
    ).contiguous()
    return {
        "w": pack_bf16(w),
        "nk": lw[p + "norm_key.weight"].contiguous(),
        "nq": lw[p + "norm_query.weight"].contiguous(),
        "nc": lw[p + "norm_conv.weight"].contiguous(),
        "cw": lw[p + "conv1d.weight"].squeeze(1).contiguous(),
    }


def add_ple_ptrs(row, t, state):
    """Add PLE pointers (and the [slots, 10240, 9] short-conv state base) to a layer row."""
    assert (
        state.dtype == torch.bfloat16
        and state.is_contiguous()
        and state[0].numel() * 2 == LY.PLE_STATE_SLOT_BYTES
    )
    row[LY.P_PLE_W] = t["w"].data_ptr()
    row[LY.P_PLE_NK] = t["nk"].data_ptr()
    row[LY.P_PLE_NQ] = t["nq"].data_ptr()
    row[LY.P_PLE_NC] = t["nc"].data_ptr()
    row[LY.P_PLE_CW] = t["cw"].data_ptr()
    row[LY.P_PLE_STATE] = state.data_ptr()
    return row


def pack_mtp(lw, moe, proj):
    """MTP draft head: QSA layer 0 (bf16 projections packed, the routed + shared
    experts in place), input fusion, final mixer."""
    p = "layers.0."
    sub = {k[len(p) :]: v for k, v in lw.items() if k.startswith(p)}
    layer = pack_qsa_layer(sub, moe, proj)
    return {
        "layer": layer,
        "pe": lw["pre_fc_norm_embedding.weight"].contiguous(),
        "ph": lw["pre_fc_norm_hidden.weight"].contiguous(),
        "fce": pack_bf16(lw["fc_embedding.weight"].contiguous()),
        "fch": pack_bf16(lw["fc_hidden.weight"].contiguous()),
        "final": {
            "norm": lw["hyper_connection_mixer.hc_norm.weight"].contiguous(),
            "down": pack_hc_down(
                lw["hyper_connection_mixer.input_mix_weight_down.weight"]
            ),
            "up": pack_bf16(
                lw["hyper_connection_mixer.input_mix_weight_up.weight"].contiguous()
            ),
        },
    }


def mtp_rows(m, k_buf, v_buf, ring, comp, grow):
    """Pointer rows of a draft launch: [QSA layer row, global row (+ fusion
    pointers), final-mixer row]."""
    row = qsa_ptr_row(m["layer"], k_buf, v_buf, ring, comp)
    grow[LY.G_MTP_PE] = m["pe"].data_ptr()
    grow[LY.G_MTP_PH] = m["ph"].data_ptr()
    grow[LY.G_MTP_FCE] = m["fce"].data_ptr()
    grow[LY.G_MTP_FCH] = m["fch"].data_ptr()
    frow = [0] * LY.N_PTR
    frow[LY.P_HCA_NORM] = m["final"]["norm"].data_ptr()
    frow[LY.P_HCA_DOWN] = m["final"]["down"].data_ptr()
    frow[LY.P_HCA_UP] = m["final"]["up"].data_ptr()
    frow[LY.P_HCA_INJ] = m["layer"]["hca"]["inj"].data_ptr()  # combine gate unused
    return [row, grow, frow]


def unshuffle_moe_expert(m, e):
    """Expert e of SGLang's AITER-shuffled BF16 MoE params back to the checkpoint
    layout: (gate_up [2 * 512, 2048]: gate rows, then up rows; down [2048, 512])."""
    return (
        unpack_bf16(m["gu"][e], 2 * MOE_INTER, HIDDEN),
        unpack_bf16(m["dn"][e], HIDDEN, MOE_INTER),
    )
