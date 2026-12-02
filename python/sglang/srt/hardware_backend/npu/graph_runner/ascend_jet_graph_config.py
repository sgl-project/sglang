import torch

from sglang.srt.arg_groups.model_override_base import (
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.connector import ConnectorType
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.utils.common import parse_connector_type


def apply_ascend_jet_graph_config(server_args):
    """Apply Jet graph constraints to the parsed NPU graph configuration."""
    cfg = resolving_view(server_args)
    if parse_connector_type(cfg.model_path) == ConnectorType.INSTANCE:
        return

    model_config = model_config_of(server_args)
    architecture = model_config.hf_config.architectures[0]
    if architecture not in (
        "JetNemotronForCausalLM",
        "JetVLMForConditionalGeneration",
    ):
        return

    graph_config = resolve_jet_graph_config(
        server_args, cfg, architecture, model_config.dtype
    )
    declare_resolution(
        server_args, "jet_nemotron_npu_graphs", cuda_graph_config=graph_config
    )


def _jet_decode_graph_config_error(cfg, architecture, dtype, backend):
    if architecture != "JetNemotronForCausalLM":
        return "Ascend Jet graphs are supported for Jet-Nemotron only."
    if backend != Backend.FULL:
        return "Ascend Jet-Nemotron graphs require the full backend."
    if (
        (cfg.tp_size, cfg.dp_size, cfg.pp_size, cfg.attn_cp_size, cfg.attn_dp_size)
        != (1, 1, 1, 1, 1)
        or cfg.disaggregation_mode != "null"
        or cfg.speculative_algorithm is not None
        or cfg.enable_torch_compile
    ):
        return (
            "Ascend Jet-Nemotron graphs require single-card "
            "non-speculative serving without disaggregation or torch.compile."
        )
    # The NPU platform defaults fill an omitted page size with 128.
    if cfg.page_size not in (None, 128) or dtype != torch.bfloat16:
        return "Ascend Jet-Nemotron graphs require BF16 and --page-size 128."
    if (
        cfg.linear_attn_backend != "triton"
        or cfg.linear_attn_prefill_backend not in (None, "triton")
        or cfg.linear_attn_decode_backend not in (None, "triton")
    ):
        return "Ascend Jet-Nemotron graphs require Triton linear attention."
    return None


def resolve_jet_graph_config(args, cfg, architecture, dtype):
    locked_graph_fields = getattr(args, "_cuda_graph_config_locked", ())
    graph_config = cfg.cuda_graph_config
    if (
        Phase.PREFILL,
        "backend",
    ) in locked_graph_fields and graph_config.prefill.backend != Backend.DISABLED:
        raise ValueError(
            "Ascend Jet models require eager prefill. "
            "Use --cuda-graph-backend-prefill=disabled."
        )

    decode_backend = graph_config.decode.backend
    if decode_backend != Backend.DISABLED:
        error = _jet_decode_graph_config_error(cfg, architecture, dtype, decode_backend)
        if error is not None:
            if (Phase.DECODE, "backend") in locked_graph_fields:
                raise ValueError(error)
            graph_config = with_phase(
                graph_config, Phase.DECODE, backend=Backend.DISABLED
            )
    return with_phase(graph_config, Phase.PREFILL, backend=Backend.DISABLED)
