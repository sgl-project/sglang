"""Strict, shared HF/DCP parameter contract for served Ling CSA layers."""

import logging

import torch

from sglang.srt.configs.ling import resolve_ling_sparse_config

logger = logging.getLogger(__name__)


class LingCSAWeightCoverage:
    """Validate before copy and record only successful parameter writes.

    The caller applies its normal PP/MTP name filtering first. Replicated
    indexer dimensions are global, including on nonzero TP ranks.
    """

    def __init__(
        self, config, parameters, *, start_layer=0, end_layer=None, quantization=None
    ):
        self.config = resolve_ling_sparse_config(config)
        self.use_csa = self.config is not None and self.config.is_csa
        self.parameters = parameters
        self.start_layer = start_layer
        self.end_layer = (
            end_layer
            if end_layer is not None
            else getattr(config, "num_hidden_layers", 0)
        )
        self.loaded = set()
        self.source_dtypes = set()
        self.quantization = quantization
        self.required = (
            {name for name in parameters if ".attention.indexer." in name}
            if self.use_csa
            else set()
        )
        self.shapes = {}
        if not self.use_csa:
            return
        c = self.config
        hidden = config.hidden_size
        q_rank = getattr(config, "q_lora_rank", None) or hidden
        suffix_shapes = {
            "wq_b.weight": (c.index_n_heads * c.index_head_dim, q_rank),
            "wk.weight": (c.index_head_dim, hidden),
            "weights_proj.weight": (c.index_n_heads, hidden),
            "k_norm.weight": (c.index_head_dim,),
        }
        if c.k_norm_type == "layernorm":
            suffix_shapes["k_norm.bias"] = (c.index_head_dim,)
        if c.weighted_pooling:
            suffix_shapes.update(
                {
                    "wk_gate.weight": (c.index_head_dim, hidden),
                    "wk_gate_ape": (c.compress_ratio, c.index_head_dim),
                }
            )
        prefixes = {name.split(".indexer.")[0] + ".indexer." for name in self.required}
        for prefix in prefixes:
            for suffix, shape in suffix_shapes.items():
                name = prefix + suffix
                if name not in parameters:
                    raise ValueError(
                        f"Ling CSA model is missing required parameter {name}"
                    )
                if tuple(parameters[name].shape) != shape:
                    raise ValueError(
                        f"Ling CSA model {name}: expected shape {shape}, got {tuple(parameters[name].shape)}"
                    )
                self.shapes[name] = shape
            for suffix in ("k_norm.weight", "k_norm.bias", "wk_gate_ape"):
                name = prefix + suffix
                if name in parameters and parameters[name].dtype != torch.float32:
                    raise ValueError(f"Ling CSA {name} must remain runtime FP32")
            for suffix in ("weights_proj.weight", "wk_gate.weight"):
                name = prefix + suffix
                if name in parameters and parameters[name].dtype != torch.bfloat16:
                    raise ValueError(
                        f"Ling CSA {name} must remain unquantized runtime BF16"
                    )

    def validate(self, name, tensor):
        if ".attention.indexer." not in name:
            return False
        if "model.layers." in name:
            layer = int(name.split("model.layers.", 1)[1].split(".", 1)[0])
            if not self.start_layer <= layer < self.end_layer:
                return False
        elif self.use_csa:
            raise ValueError("Ling CSA phase one does not support NextN/MTP execution")
        suffix = name.split(".indexer.", 1)[1]
        if not self.use_csa:
            if suffix in ("wk_gate.weight", "wk_gate_ape"):
                raise ValueError(
                    f"Ling checkpoint has CSA pooling parameter {name}, but CSA is disabled"
                )
            return False
        if (
            suffix in ("wk_gate.weight", "wk_gate_ape")
            and not self.config.weighted_pooling
        ):
            raise ValueError(
                f"Ling checkpoint pooling parameter {name} requires index_weighted_pooling=True"
            )
        if name not in self.required:
            raise ValueError(
                f"Unexpected Ling CSA checkpoint parameter {name}; check pooling, Norm and quantization configuration"
            )
        expected_shape = self.shapes.get(name, tuple(self.parameters[name].shape))
        if tuple(tensor.shape) != expected_shape:
            raise ValueError(
                f"Ling CSA {name}: expected exact shape {expected_shape}, got {tuple(tensor.shape)}"
            )
        if suffix in ("k_norm.weight", "k_norm.bias", "wk_gate_ape"):
            allowed = (torch.bfloat16, torch.float32)
        elif suffix in ("weights_proj.weight", "wk_gate.weight"):
            allowed = (torch.bfloat16,)
        elif suffix.endswith("weight_scale_inv"):
            allowed = (
                (torch.uint8,) if self.quantization == "mxfp8" else (torch.float32,)
            )
        elif suffix in ("wq_b.weight", "wk.weight"):
            target_dtype = self.parameters[name].dtype
            allowed = (
                (target_dtype,)
                if target_dtype == torch.float8_e4m3fn
                else (torch.bfloat16, torch.float32)
            )
        else:
            raise ValueError(f"Unsupported Ling CSA checkpoint parameter {name}")
        if tensor.dtype not in allowed:
            raise ValueError(
                f"Ling CSA {name}: expected checkpoint dtype {allowed}, got {tensor.dtype}"
            )
        return True

    def record(self, name, tensor):
        self.loaded.add(name)
        self.source_dtypes.add(str(tensor.dtype))

    def finish(self):
        missing = self.required - self.loaded
        if missing:
            raise ValueError(
                "Missing required Ling CSA checkpoint parameters: "
                + ", ".join(sorted(missing))
            )
        if self.use_csa:
            logger.info(
                "Ling CSA loaded %d parameters on layers [%d, %d), source dtypes=%s; "
                "APE/Norm runtime=float32, weight_layout=%s, rotary=%s -> %s (%s)",
                len(self.loaded),
                self.start_layer,
                self.end_layer,
                sorted(self.source_dtypes),
                self.config.weight_layout,
                self.config.rope_input_layout,
                self.config.rope_output_layout,
                self.config.rope_interleave_source,
            )
