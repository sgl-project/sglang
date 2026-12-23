# SPDX-License-Identifier: Apache-2.0
# Adapted from Tencent/DSpine (commit 63d70e56a381c0e11c648a1a57746f9bbdb273a7).

"""Configuration schema for Qwen4-DSpine2 (`CLSM + QSP-Bridge + CausalTailCorrector`) speculative draft."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Optional, Tuple


@dataclass(frozen=True)
class Qwen4DSpine2Config:
    hidden_size: int = 2048
    vocab_size: int = 248320
    num_hidden_layers: int = 5
    dense_intermediate_size: int = 6144
    num_proposals: int = 7
    block_size: int = 8
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10_000_000.0
    target_layer_ids: Tuple[int, ...] = (19, 23, 27, 31, 35)
    qsa_target_layers: Tuple[int, ...] = (23, 27, 31, 35, 39)
    qsa_head_dim: int = 256
    qsa_rotary_dim: int = 64
    qsa_num_heads: int = 16
    qsa_num_kv_heads: int = 2
    qsa_use_qo_adapter: bool = True
    lexval_layers: Tuple[int, ...] = ()
    use_sublayer_conv: bool = True
    conv_kernel_size: int = 2
    conv_group_size: int = 16
    aux_fusion_rank: int = 512
    ctx_slot_rank: int = 512
    # CLSM Target Linear States
    enable_clsm_gdn: bool = True
    gdn_layer_map: Tuple[Optional[int], ...] = (None, None, 34, 34, 38)
    gdn_modes: Tuple[str, ...] = (
        "none",
        "none",
        "readonly",
        "inblock_wy",
        "inblock_wy",
    )
    gdn_use_conv_silu: bool = True
    clsm_use_sink_gate: bool = True
    clsm_gate_base_init: float = 0.15
    # QSP-Bridge
    enable_qsp_bridge: bool = True
    qsp_core_k: int = 8192
    qsp_num_clusters: int = 1024
    qsp_cluster_cap: int = 256
    qsp_top_clusters: int = 2
    qsp_translator_rank: int = 384
    qsp_spine_dim: int = 512
    qsp_num_heads: int = 8
    qsp_enable_dynamic_clusters: bool = True
    qsp_enable_query_steer: bool = True
    qsp_enable_tail_innovation: bool = True
    # Tail Corrector
    tail_mode: str = "causal_dual"
    tail_intermediate_size: int = 2048
    tail_num_heads: int = 16
    # Serving runtime knobs
    k_sel: int = 2048
    w_loc: int = 512
    pass1_topk_cand: int = 1024
    use_fp8_weights: bool = True
    mask_token_id: int = 248077

    @classmethod
    def from_hf_config(cls, hf_config: Any) -> Qwen4DSpine2Config:
        raw = getattr(hf_config, "dspine2_config", None)
        if not isinstance(raw, dict) or raw.get("version") != 2:
            raise ValueError("DSPINE2 requires a version-2 checkpoint configuration.")
        dflash = getattr(hf_config, "dflash_config", None)
        if not isinstance(dflash, dict):
            dflash = {}

        def _get(key: str, default: Any) -> Any:
            if key in raw and raw[key] is not None:
                return raw[key]
            val = getattr(hf_config, key, None)
            return default if val is None else val

        num_proposals = int(_get("num_proposals", 7))
        block_size = int(_get("block_size", num_proposals + 1))
        if block_size != 8 or num_proposals != 7:
            raise ValueError("DSPINE2 supports the trained 8-token block (7 proposals).")
        if dflash.get("block_size") != block_size or dflash.get("zero_draft_kv") is not True:
            raise ValueError("DSPINE2 requires a matching DFlash block and zero draft KV.")

        gdn_map_raw = _get("gdn_layer_map", [None, None, 34, 34, 38])
        gdn_layer_map = tuple(None if x is None else int(x) for x in gdn_map_raw)

        config = cls(
            hidden_size=int(_get("hidden_size", 2048)),
            vocab_size=int(_get("vocab_size", 248320)),
            num_hidden_layers=int(_get("num_hidden_layers", 5)),
            dense_intermediate_size=int(
                _get("intermediate_size", _get("dense_intermediate_size", 6144))
            ),
            num_proposals=num_proposals,
            block_size=block_size,
            rms_norm_eps=float(_get("rms_norm_eps", 1e-6)),
            rope_theta=float(_get("rope_theta", 10_000_000.0)),
            target_layer_ids=tuple(
                int(x)
                for x in _get(
                    "target_layer_ids",
                    dflash.get("target_layer_ids", [19, 23, 27, 31, 35]),
                )
            ),
            qsa_target_layers=tuple(
                int(x) for x in _get("qsa_target_layers", [23, 27, 31, 35, 39])
            ),
            qsa_head_dim=int(_get("qsa_head_dim", 256)),
            qsa_rotary_dim=int(_get("qsa_rotary_dim", 64)),
            qsa_num_heads=int(_get("qsa_num_heads", 16)),
            qsa_num_kv_heads=int(_get("qsa_num_kv_heads", 2)),
            qsa_use_qo_adapter=bool(_get("qsa_use_qo_adapter", True)),
            lexval_layers=tuple(int(x) for x in _get("lexval_layers", [])),
            use_sublayer_conv=bool(_get("use_sublayer_conv", True)),
            conv_kernel_size=int(_get("conv_kernel_size", 2)),
            conv_group_size=int(_get("conv_group_size", 16)),
            aux_fusion_rank=int(_get("aux_fusion_rank", 512)),
            ctx_slot_rank=int(_get("ctx_slot_rank", 512)),
            enable_clsm_gdn=bool(_get("enable_clsm_gdn", True)),
            gdn_layer_map=gdn_layer_map,
            gdn_modes=tuple(
                str(x)
                for x in _get(
                    "gdn_modes",
                    ["none", "none", "readonly", "inblock_wy", "inblock_wy"],
                )
            ),
            gdn_use_conv_silu=bool(_get("gdn_use_conv_silu", True)),
            clsm_use_sink_gate=bool(_get("clsm_use_sink_gate", True)),
            clsm_gate_base_init=float(_get("clsm_gate_base_init", 0.15)),
            enable_qsp_bridge=bool(_get("enable_qsp_bridge", True)),
            qsp_core_k=int(_get("qsp_core_k", 8192)),
            qsp_num_clusters=int(_get("qsp_num_clusters", 1024)),
            qsp_cluster_cap=int(_get("qsp_cluster_cap", 256)),
            qsp_top_clusters=int(_get("qsp_top_clusters", 2)),
            qsp_translator_rank=int(_get("qsp_translator_rank", 384)),
            qsp_spine_dim=int(_get("qsp_spine_dim", 512)),
            qsp_num_heads=int(_get("qsp_num_heads", 8)),
            qsp_enable_dynamic_clusters=bool(_get("qsp_enable_dynamic_clusters", True)),
            qsp_enable_query_steer=bool(_get("qsp_enable_query_steer", True)),
            qsp_enable_tail_innovation=bool(_get("qsp_enable_tail_innovation", True)),
            tail_mode=str(_get("tail_mode", "causal_dual")),
            tail_intermediate_size=int(_get("tail_intermediate_size", 2048)),
            tail_num_heads=int(_get("tail_num_heads", 16)),
            k_sel=int(_get("k_sel", 2048)),
            w_loc=int(_get("w_loc", 512)),
            pass1_topk_cand=int(_get("pass1_topk_cand", 1024)),
            use_fp8_weights=bool(_get("use_fp8_weights", True)),
            mask_token_id=int(dflash.get("mask_token_id", 248077)),
        )

        # The released GPU kernels specialize to this checkpoint's geometry.
        # Reject incompatible checkpoints before any tensor is packed or indexed.
        trained = cls()
        for name in trained.__dataclass_fields__:
            if name not in ("use_fp8_weights",) and getattr(config, name) != getattr(trained, name):
                raise ValueError(
                    f"Unsupported DSPINE2 {name}: {getattr(config, name)!r}; "
                    f"expected {getattr(trained, name)!r}."
                )
        return config

    @property
    def required_qsa_layers(self) -> Tuple[int, ...]:
        return tuple(sorted(set(self.qsa_target_layers)))

    @property
    def required_gdn_layers(self) -> Tuple[int, ...]:
        if not self.enable_clsm_gdn:
            return ()
        return tuple(
            sorted(
                {
                    int(lid)
                    for lid, mode in zip(self.gdn_layer_map, self.gdn_modes)
                    if lid is not None and mode in ("readonly", "inblock_wy")
                }
            )
        )


def is_qwen4_dspine2_draft_config(draft_hf_config: Any) -> bool:
    if draft_hf_config is None:
        return False
    if isinstance(draft_hf_config, dict):
        archs = draft_hf_config.get("architectures") or []
        return "Qwen4DSpine2DraftModel" in archs or isinstance(
            draft_hf_config.get("dspine2_config"), dict
        )
    archs = getattr(draft_hf_config, "architectures", None) or []
    return "Qwen4DSpine2DraftModel" in archs or isinstance(
        getattr(draft_hf_config, "dspine2_config", None), dict
    )

