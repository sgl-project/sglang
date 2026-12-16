"""Immutable wire contract for the two attention roles and their expert pool."""

import json
from dataclasses import asdict, dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class AFDConfig:
    attention: int
    ffn: int
    address: str
    offset: int = 0
    max_tokens: int = 512
    draft_layers: int = 0
    elastic_dir: str = ""
    executor: str = "grouped"
    graph: bool = False
    timeout: int = 600
    model_id: str = ""
    expert_quant: str = "w8a8"
    fused_activation: bool = False
    submit_batch_size: int = 1
    transport: str = "async"
    # V4 only. V2 and V4.1 have their own fixed router placement.
    v4_route_on_ffn: bool = False
    # Match the native A3 W8A8 fused FFN, which ignores the V4 clamp.
    w8a8_unclipped: bool = False

    @classmethod
    def parse(cls, raw):
        data = json.loads(raw)
        if not isinstance(data, dict):
            raise TypeError("AFD expects a JSON object")
        return cls(**data)

    def __post_init__(self):
        for name in ("address", "model_id", "elastic_dir"):
            if not isinstance(getattr(self, name), str):
                raise TypeError(f"{name} must be a string")
        if self.executor not in ("grouped", "layered", "mega"):
            raise ValueError("executor must be grouped, layered or mega")
        if self.transport not in ("async", "camp2p"):
            raise ValueError("transport must be async or camp2p")
        if self.transport == "camp2p" and (
            self.elastic_dir or self.executor == "mega" or self.submit_batch_size != 1
        ):
            raise ValueError(
                "CAMP2P requires a static pool and one submission per packet"
            )
        if type(self.v4_route_on_ffn) is not bool:
            raise TypeError("v4_route_on_ffn must be a boolean")
        if self.v4_route_on_ffn and (self.transport != "camp2p" or self.draft_layers):
            raise ValueError("V4 FFN routing requires CAMP2P without draft layers")
        if self.expert_quant not in ("w8a8", "w4a8", "bf16"):
            raise ValueError("expert_quant must be w8a8, w4a8 or bf16")
        if self.expert_quant == "bf16" and (
            self.transport != "camp2p"
            or self.executor != "grouped"
            or self.draft_layers
        ):
            raise ValueError("BF16 experts require grouped CAMP2P without draft layers")
        if self.expert_quant == "w4a8" and self.executor == "grouped":
            raise ValueError("Packed W4A8 requires layered or mega")
        if type(self.w8a8_unclipped) is not bool:
            raise TypeError("w8a8_unclipped must be a boolean")
        if self.w8a8_unclipped and (
            self.expert_quant != "w8a8"
            or self.transport != "async"
            or self.executor == "grouped"
            or self.fused_activation
        ):
            raise ValueError(
                "Unclipped W8A8 needs Async CAM layered or mega without fused_activation"
            )
        if self.executor == "mega" and (
            self.elastic_dir
            or (self.expert_quant != "w4a8" and not self.w8a8_unclipped)
        ):
            raise ValueError(
                "Mega requires a static W4A8 or explicitly unclipped W8A8 pool"
            )
        if type(self.graph) is not bool:
            raise TypeError("graph must be a boolean")
        if type(self.fused_activation) is not bool:
            raise TypeError("fused_activation must be a boolean")
        if self.fused_activation and self.expert_quant != "w8a8":
            raise ValueError("Fused clipped activation requires W8A8")
        if self.graph and self.executor == "grouped" and self.expert_quant != "bf16":
            raise ValueError("Quantized FFN graph requires layered or mega execution")
        if (
            type(self.submit_batch_size) is not int
            or not 1 <= self.submit_batch_size <= 64
        ):
            raise ValueError("submit_batch_size must be an integer in [1, 64]")
        if self.submit_batch_size > 1 and (
            self.executor != "layered" or not self.graph
        ):
            # Mega checks the device status before allowing another transaction.
            raise ValueError("Batched submission needs a layered FFN graph")
        if self.elastic_dir and (
            not self.model_id or not Path(self.elastic_dir).is_absolute()
        ):
            raise ValueError(
                "Online resize needs a model_id and absolute control directory"
            )
        host, _, port = self.address.rpartition(":")
        if not host or not port.isdigit() or not 0 < int(port) < 65536:
            raise ValueError("CAM needs a dedicated host:port")
        for name in (
            "attention",
            "ffn",
            "offset",
            "draft_layers",
            "max_tokens",
            "timeout",
        ):
            if type(getattr(self, name)) is not int:
                raise ValueError(f"{name} must be an integer")
        if not 0 <= self.offset < self.attention or self.ffn < 1:
            raise ValueError("Invalid AFD pool size or attention offset")
        if (
            self.timeout < 1
            or not 1 <= self.max_tokens <= 65535
            or self.draft_layers < 0
        ):
            raise ValueError(
                "Invalid timeout, per-source token capacity or draft depth"
            )

    def experts_per_rank(self, experts):
        # Async CAM maps global ID e to (e // width, e % width). Padding
        # the last bank leaves the gate and every real expert ID unchanged.
        width = (experts + self.ffn - 1) // self.ffn
        if self.ffn > experts or (
            self.transport == "async" and width * (self.ffn - 1) >= experts
        ):
            raise ValueError("Each FFN rank needs at least one routed expert")
        if experts % self.ffn and not (
            self.executor == "layered"
            and (self.transport == "async" or self.expert_quant == "w8a8")
        ):
            raise ValueError("This executor requires an even expert partition")
        return width

    def expert_range(self, experts, shard):
        if not 0 <= shard < self.ffn:
            raise ValueError("FFN shard out of range")
        width = self.experts_per_rank(experts)
        if self.transport == "camp2p":
            # Only hidden states cross the final reduction. Expert counts
            # can differ by one without padding the local projections.
            return range(experts * shard // self.ffn, experts * (shard + 1) // self.ffn)
        return range(width * shard, min(width * (shard + 1), experts))

    def signature(self, shape):
        fields = [asdict(replace(self, offset=0)), asdict(shape)]
        if self.elastic_dir:
            fields.append({"drain": "cam"})
        return json.dumps(fields, sort_keys=True)

    def source_rank(self, tp_rank, tp_size, replica=0, replicas=1):
        if (
            not 0 <= tp_rank < tp_size
            or not 0 <= replica < replicas
            or self.offset + replicas * tp_size > self.attention
        ):
            raise ValueError("SGLang ranks exceed the reserved AFD source slots")
        return self.offset + replica * tp_size + tp_rank


@dataclass(frozen=True)
class Shape:
    hidden: int
    width: int
    experts: int
    topk: int
    layers: int
    limit: float
    dense: int = 0
    renormalize: bool = False
    route_on_ffn: bool = False
    hash_layers: int = 0

    @classmethod
    def from_model(cls, model, cfg):
        if model.hidden_act != "silu":
            raise ValueError("Expected SiLU experts")
        dense = 0
        hash_layers = 0
        if cfg.v4_route_on_ffn:
            hash_layers = getattr(model, "num_hash_layers", 0)
            if (
                model.model_type != "deepseek_v4"
                or model.scoring_func != "sqrtsoftplus"
                or model.topk_method != "noaux_tc"
                or not model.norm_topk_prob
                or getattr(model, "router_fp32", False)
                or not 0 <= hash_layers <= model.num_hidden_layers
            ):
                raise ValueError(
                    "V4 FFN routing requires a normalized BF16 sqrtsoftplus gate"
                )
        if cfg.expert_quant == "bf16":
            if (
                model.model_type != "deepseek_v2"
                or model.moe_layer_freq != 1
                or model.scoring_func != "softmax"
                or model.topk_method != "greedy"
                or model.routed_scaling_factor != 1
                or not 0 <= model.first_k_dense_replace < model.num_hidden_layers
            ):
                raise ValueError(
                    "BF16 requires DeepSeek-V2 with greedy softmax routing and scale 1"
                )
            dense = model.first_k_dense_replace
        elif model.model_type == "deepseek_v41":
            if (
                cfg.expert_quant != "w4a8"
                or cfg.executor != "layered"
                or (cfg.transport == "camp2p" and cfg.graph)
                or cfg.elastic_dir
                or cfg.draft_layers
                or getattr(model, "num_hash_layers", 0)
                or getattr(model, "router_fp32", False)
                or model.scoring_func != "sqrtsoftplus"
                or model.topk_method != "noaux_tc"
                or not model.norm_topk_prob
            ):
                raise ValueError(
                    "V4.1 requires static W4A8 layered experts and normalized "
                    "sqrtsoftplus routing with BF16 gate weights, eager with CAMP2P"
                )
        elif model.model_type != "deepseek_v4":
            raise ValueError("ModelSlim AFD requires DeepSeek-V4 or V4.1")
        local_experts = cfg.experts_per_rank(model.n_routed_experts)
        if not 0 < model.num_experts_per_tok <= model.n_routed_experts:
            raise ValueError("bad expert count or top-k")
        if cfg.executor == "mega" and (
            cfg.attention + cfg.ffn > 384
            or local_experts > 128
            or cfg.max_tokens * model.num_experts_per_tok > 65535
            or any(
                n <= 0 or n % 256 or n > 8192
                for n in (model.hidden_size, model.moe_intermediate_size)
            )
        ):
            raise ValueError("Unsupported A3 Mega workspace dimensions")
        return cls(
            model.hidden_size,
            model.moe_intermediate_size,
            model.n_routed_experts,
            model.num_experts_per_tok,
            model.num_hidden_layers - dense,
            float(getattr(model, "swiglu_limit", 0) or 0),
            dense,
            cfg.expert_quant == "bf16" and model.norm_topk_prob,
            cfg.v4_route_on_ffn
            or (
                cfg.transport == "camp2p"
                and model.model_type in ("deepseek_v2", "deepseek_v41")
            ),
            hash_layers,
        )

    def layer_key(self, index):
        return (
            f"layers.{index}" if index < self.layers else f"mtp.{index - self.layers}"
        )


def validate_attention(args, model):
    cfg = AFDConfig.parse(args.afd_config)
    bf16 = cfg.expert_quant == "bf16"
    if args.device != "npu" or args.quantization != (None if bf16 else "modelslim"):
        raise ValueError("AFD needs NPU with unquantized BF16 V2 or ModelSlim V4/V4.1")
    if bf16 and args.speculative_algorithm is not None:
        raise ValueError("V2 CAMP2P requires non-speculative attention")
    if cfg.v4_route_on_ffn and args.speculative_algorithm is not None:
        raise ValueError("V4 FFN routing requires non-speculative attention")
    shape = Shape.from_model(model, cfg)
    if model.model_type == "deepseek_v41" and (
        not args.language_model_only
        or args.speculative_algorithm is not None
        or args.enable_two_batch_overlap
        or not args.disable_prefill_cuda_graph
        or not args.disable_decode_cuda_graph
    ):
        raise ValueError(
            "V4.1 AFD requires --language-model-only and eager attention "
            "without DBO or speculation"
        )
    if (
        (not bf16 and shape.limit <= 0)
        or args.moe_a2a_backend != "none"
        or not args.disable_shared_experts_fusion
    ):
        raise ValueError(
            "Check V4 clipping, --moe-a2a-backend none and --disable-shared-experts-fusion"
        )
    if (
        args.enable_eplb
        or getattr(args, "ep_num_redundant_experts", 0)
        or args.pp_size != 1
        or args.attn_cp_size != 1
        or getattr(args, "dcp_size", 1) != 1
    ):
        raise ValueError("AFD uses static expert placement with PP=CP=DCP=1")
    if (cfg.elastic_dir or cfg.executor == "mega") and not (
        args.disable_decode_cuda_graph and args.disable_prefill_cuda_graph
    ):
        raise ValueError("Online resize and Mega require eager attention")
    if cfg.transport == "camp2p" and args.tp_size != 1:
        # A graph is served atomically. A collective across two such graphs
        # would wait for another A source that cannot enter the FFN yet.
        if not (
            (cfg.v4_route_on_ffn or model.model_type == "deepseek_v41")
            and args.disable_decode_cuda_graph
            and args.disable_prefill_cuda_graph
            and not cfg.graph
        ):
            raise ValueError("CAMP2P TP>1 requires eager V4/V4.1 with FFN routing")
    if (
        cfg.transport == "camp2p"
        and not args.disable_prefill_cuda_graph
        and (
            model.model_type != "deepseek_v4"
            or not cfg.graph
            or args.speculative_algorithm is not None
            or cfg.draft_layers
            or getattr(args, "attention_backend", None) != "dsv4"
        )
    ):
        raise ValueError(
            "CAMP2P prefill graph needs non-speculative V4 with dsv4 attention and FFN graph"
        )
    overlap = getattr(args, "enable_two_batch_overlap", False)
    if overlap and (
        args.tp_size != 1
        or args.speculative_algorithm is not None
        or (
            not args.disable_decode_cuda_graph
            and not bf16
            and cfg.transport == "camp2p"
            and not cfg.graph
        )
        or not args.disable_prefill_cuda_graph
        or (bf16 and shape.dense < 1)
    ):
        raise ValueError(
            "AFD two-batch overlap needs TP1 without speculation and eager "
            "prefill, plus an FFN graph for V4 CAMP2P decode graphs or a V2 dense prefix"
        )
    if overlap:
        from sglang.srt.environ import envs

        for threshold in (
            envs.SGLANG_NPU_AFD_DBO_PREFILL_MIN_TOKENS,
            envs.SGLANG_NPU_AFD_DBO_DECODE_MIN_TOKENS,
        ):
            if threshold.get() < 2:
                raise ValueError(f"{threshold.name} must be at least 2")
    cfg.source_rank(
        args.tp_size - 1, args.tp_size, replicas=getattr(args, "dp_size", 1)
    )
