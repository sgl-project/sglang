import logging
import os
from dataclasses import dataclass
from typing import Dict, List, Optional

from transformers import PretrainedConfig

from sglang.srt.layers.quantization.base_config import QuantizationConfig

logger = logging.getLogger(__name__)

COMPRESS_RATIO_NEXTN_LAYER = 0


def has_dsv4_vision(hf_config, *, respect_lm_only: bool = True) -> bool:
    return (
        getattr(hf_config, "model_type", None) in ("deepseek_v4", "deepseek_v41")
        and int(getattr(hf_config, "vision_n_layers", 0) or 0) > 0
        and (
            not respect_lm_only
            or not bool(getattr(hf_config, "language_model_only", False))
        )
    )


def try_detect_fp4_experts(model_path: str) -> Optional[bool]:
    """True = mxfp4-packed (U8/I8/F4), False = converted FP8 (F8_E4M3) or
    unquantized (BF16/F16/F32),
    None when the header isn't readable (HF slug not cached yet, etc.).
    Caller falls back to user default. Pure read; never mutates env.
    """
    from sglang.srt.model_loader.weight_utils import (
        probe_routed_expert_weight_dtype,
    )
    from sglang.srt.utils import find_local_repo_dir

    if os.path.isdir(model_path):
        local_path = model_path
    else:
        local_path = find_local_repo_dir(model_path)
        if not local_path or not os.path.isdir(local_path):
            return None

    try:
        dtype = probe_routed_expert_weight_dtype(local_path)
    except Exception as e:
        logger.warning("Failed to probe routed-expert dtype for %s: %s", model_path, e)
        return None
    if dtype is None:
        return None
    if dtype in ("U8", "I8", "F4"):
        return True
    if dtype == "F8_E4M3":
        return False
    # Unquantized checkpoints (e.g. training-exported BF16/F16/F32) carry no
    # MXFP4 experts; route them to the unquantized path instead of falling
    # back to the FP4-experts env default.
    if dtype in ("BF16", "F16", "F32"):
        return False
    logger.warning(
        "Unexpected routed-expert safetensors dtype=%s for DeepSeek V4", dtype
    )
    return None


@dataclass(kw_only=True)
class DeepSeekV4Config(PretrainedConfig):
    architectures: Optional[List[str]] = None
    attention_bias: bool = False
    attention_dropout: float = 0.0
    bos_token_id: int = 0
    eos_token_id: int = 1
    ep_size: int = 1
    first_k_dense_replace: int = 0
    hidden_act: str = "silu"
    hidden_size: int = 4096
    index_head_dim: int = 128
    index_n_heads: int = 64
    index_topk: int = 512
    initializer_range: float = 0.02
    intermediate_size: int = 2048
    kv_lora_rank: int = 512
    max_position_embeddings: int = 65536
    model_type: str = "deepseek_v4"
    moe_intermediate_size: int = 2048
    moe_layer_freq: int = 1
    n_group: int = 8
    n_routed_experts: int = 256
    n_shared_experts: int = 1
    norm_topk_prob: bool = True

    num_attention_heads: int = 64
    num_experts_per_tok: int = 6
    num_hidden_layers: int = 43
    num_key_value_heads: int = 1

    q_lora_rank: int = 1024
    qk_nope_head_dim: int = 448
    qk_rope_head_dim: int = 64

    quantization_config: Optional[QuantizationConfig] = None

    rms_norm_eps: float = 1e-6

    rope_scaling: Optional[Dict[str, float]] = None
    rope_theta: int = 10000

    routed_scaling_factor: float = 1.5
    scoring_func: str = "sqrtsoftplus"

    tie_word_embeddings: bool = False

    topk_group: int = 8
    topk_method: str = "noaux_tc"

    use_cache: bool = True
    v_head_dim: int = 512
    vocab_size: int = 129280
    o_lora_rank: int = 1024
    o_groups: int = 8
    window_size: Optional[int] = None
    sliding_window: Optional[int] = None

    compress_rope_theta: int = 40000
    compress_ratios: Optional[List[int]] = None
    kv_source_layer_ids: Optional[List[int]] = None
    index_source_layer_ids: Optional[List[int]] = None
    candidate_source_layer_id: int = -1
    candidate_topk_blocks: int = 0
    candidate_block_size: int = 0

    engram_layer_ids: Optional[List[int]] = None
    engram_num_embeddings: Optional[List[int]] = None
    engram_max_ngram_size: int = 1
    engram_vocab_size: int = 0
    engram_n_heads: int = 0
    engram_head_dim: int = 0
    engram_pad_token_id: int = 2
    engram_compressed_vocab_size: int = 0

    vision_n_layers: int = 0
    vision_dim: int = 1024
    vision_n_heads: int = 16
    vision_inter_dim: int = 2816
    vision_patch_size: int = 14
    vision_rope_theta: float = 10000.0
    vision_downsample_ratio: int = 3
    vision_max_n_token: int = 1024
    vision_min_pixels: int = 295936
    vision_max_wh_ratio: Optional[int] = None
    image_token_id: int = 129264

    n_hash_layers: Optional[int] = None
    num_hash_layers: Optional[int] = None
    hc_mult: int = 4
    hc_pre_from_prev_sublayer: bool = False
    q_head_norm: bool = True
    hc_sinkhorn_iters: int = 20
    hc_eps: float = 1e-6

    def __post_init__(self, **kwargs):
        if self.architectures is None:
            self.architectures = ["DeepseekV4ForCausalLM"]
        if self.rope_scaling is None:
            self.rope_scaling = {}
        if self.compress_ratios is None:
            self.compress_ratios = []
        if self.kv_source_layer_ids is None:
            self.kv_source_layer_ids = []
        if self.index_source_layer_ids is None:
            self.index_source_layer_ids = []
        if self.engram_layer_ids is None:
            self.engram_layer_ids = []
        if self.engram_num_embeddings is None:
            self.engram_num_embeddings = []

        if (
            self.num_hash_layers is not None
            and self.n_hash_layers is not None
            and self.n_hash_layers != self.num_hash_layers
        ):
            raise ValueError(
                "Conflicting num_hash_layers and n_hash_layers values: "
                f"{self.num_hash_layers} != {self.n_hash_layers}"
            )
        self.n_hash_layers = (
            self.num_hash_layers
            if self.num_hash_layers is not None
            else self.n_hash_layers
            if self.n_hash_layers is not None
            else 3
        )
        self.num_hash_layers = self.n_hash_layers

        if (
            self.sliding_window is not None
            and self.window_size is not None
            and self.window_size != self.sliding_window
        ):
            raise ValueError(
                "Conflicting sliding_window and window_size values: "
                f"{self.sliding_window} != {self.window_size}"
            )
        self.window_size = (
            self.sliding_window
            if self.sliding_window is not None
            else self.window_size
            if self.window_size is not None
            else 128
        )
        self.sliding_window = self.window_size

        for k, v in kwargs.items():
            setattr(self, k, v)
        if hasattr(super(), "__post_init__"):
            super().__post_init__(**kwargs)
