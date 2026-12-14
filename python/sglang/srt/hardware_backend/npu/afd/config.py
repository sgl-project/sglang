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
        if self.executor not in ("grouped", "layered"):
            raise ValueError("executor must be grouped or layered")
        if type(self.graph) is not bool:
            raise TypeError("graph must be a boolean")
        if self.graph and self.executor != "layered":
            raise ValueError("FFN graph requires layered execution")
        if self.elastic_dir and (
            self.attention != 1 or not Path(self.elastic_dir).is_absolute()
        ):
            raise ValueError(
                "Online resize requires one A and an absolute control directory"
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

    def signature(self, shape):
        return json.dumps(
            [asdict(replace(self, offset=0)), asdict(shape)], sort_keys=True
        )

    def source_rank(self, tp_rank, tp_size):
        if not 0 <= tp_rank < tp_size or self.offset + tp_size > self.attention:
            raise ValueError("SGLang TP ranks exceed the reserved AFD source slots")
        return self.offset + tp_rank


@dataclass(frozen=True)
class Shape:
    hidden: int
    width: int
    experts: int
    topk: int
    layers: int
    limit: float

    @classmethod
    def from_model(cls, model, cfg):
        if model.model_type != "deepseek_v4" or model.hidden_act != "silu":
            raise ValueError("AFD requires DeepSeek-V4 with SiLU")
        if model.n_routed_experts <= 0 or model.n_routed_experts % cfg.ffn:
            raise ValueError("static EP must divide n_routed_experts")
        if not 0 < model.num_experts_per_tok <= model.n_routed_experts:
            raise ValueError("bad expert count or top-k")
        return cls(
            model.hidden_size,
            model.moe_intermediate_size,
            model.n_routed_experts,
            model.num_experts_per_tok,
            model.num_hidden_layers,
            float(getattr(model, "swiglu_limit", 0) or 0),
        )

    def layer_key(self, index):
        return (
            f"layers.{index}" if index < self.layers else f"mtp.{index - self.layers}"
        )


def validate_attention(args, model):
    cfg = AFDConfig.parse(args.afd_config)
    if args.device != "npu" or args.quantization != "modelslim":
        raise ValueError("AFD requires --device npu --quantization modelslim")
    shape = Shape.from_model(model, cfg)
    if (
        shape.limit <= 0
        or args.moe_a2a_backend != "none"
        or not args.disable_shared_experts_fusion
    ):
        raise ValueError(
            "Use a clipped V4 checkpoint, --moe-a2a-backend none and --disable-shared-experts-fusion"
        )
    if args.enable_eplb or args.pp_size != 1 or args.attn_cp_size != 1:
        raise ValueError("AFD currently uses static expert placement with PP=CP=1")
    if cfg.elastic_dir and not (
        args.disable_decode_cuda_graph and args.disable_prefill_cuda_graph
    ):
        raise ValueError("Online resize requires disabling both attention graphs")
    cfg.source_rank(args.tp_size - 1, args.tp_size)
