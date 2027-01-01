# SPDX-License-Identifier: Apache-2.0
"""ModelSlim static HiFloat8 Q and latent KV for NoPE sparse MLA."""

import torch

from sglang.srt.model_loader.auto_loader import WeightsMapper

from .modelslim_kv_cache import ModelSlimKVCacheScheme

HIF8_MLA_SCALE_MAPPER = WeightsMapper(
    orig_to_new_suffix={
        ".self_attn.fa_q.scale": ".self_attn.attn_mqa.fa_q_scale",
        ".self_attn.fa_k.scale": ".self_attn.attn_mqa.fa_k_scale",
    }
)


def _quantize(x, reciprocal):
    import torch_npu

    return torch_npu.npu_quantize(
        x.contiguous(), reciprocal, None, torch_npu.hifloat8, -1, False
    )


class ModelSlimQKHiF8PerTensorScheme(ModelSlimKVCacheScheme):
    SUPPORTED_KV_CACHE_DTYPES = ("hif8",)

    def create_weights(self, layer, *, kv_lora_rank, qk_rope_head_dim, **kwargs):
        if kv_lora_rank != 512 or qk_rope_head_dim != 0:
            raise ValueError(f"{self.prefix}: HiF8 requires NoPE with kv_lora_rank=512")
        for name in ("fa_q_scale", "fa_k_scale"):
            param = torch.nn.Parameter(
                torch.full((1,), float("nan"), dtype=torch.float32), requires_grad=False
            )
            param.weight_loader = self._load_scale
            param.modelslim_loaded = False
            layer.register_parameter(name, param)

    def _load_scale(self, param, loaded_weight):
        # Some exporters repeat the one scalar across all heads. Never TP-shard it.
        values = loaded_weight.detach().flatten().float()
        if not values.numel() or not torch.equal(values, values[:1].expand_as(values)):
            raise ValueError(f"{self.prefix}: expected one uniform HiF8 scale")
        param.data.copy_(values[:1])
        param.modelslim_loaded = True

    def process_weights_after_loading(self, layer):
        for name in ("fa_q_scale", "fa_k_scale"):
            param = getattr(layer, name)
            if (
                not param.modelslim_loaded
                or not (torch.isfinite(param) & (param > 0)).all()
            ):
                raise ValueError(
                    f"{self.prefix}.{name} must be loaded, finite and positive"
                )
        self.q_scale = layer.fa_q_scale.detach()
        self.k_scale = layer.fa_k_scale.detach()
        # AscendQuantV3 expects the reciprocal in the BF16 activation dtype.
        self.q_inv_scale = self.q_scale.reciprocal().bfloat16()
        self.k_inv_scale = self.k_scale.reciprocal().bfloat16()

    def get_cache_layout(self, *, use_mla_backend):
        # DSA owns the page layout and the separate KPool indexer budget.
        return None

    def quantize_query(self, q):
        return _quantize(q, self.q_inv_scale), self.q_scale

    def quantize_cache(self, k, v):
        encoded = _quantize(k, self.k_inv_scale)
        # NoPE has a zero-width RoPE slice. Preserve byte storage when the
        # combined pool concatenates it with the latent.
        return encoded, encoded[..., :0] if v is not None else None, None
