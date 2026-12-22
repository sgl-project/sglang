from contextlib import nullcontext
from types import SimpleNamespace

from sglang.srt.configs.model_execution import ModelRole, build_moe_backends
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.models.inkling_common import inkling2_attn
from sglang.srt.runtime_context import get_context, get_model, override_platform


def build_mxfp8_decode_prologue(
    sm,
    kv_cache_dtype="mxfp8",
    fused=False,
    mode="null",
    role_switch=False,
    decode_graph=Backend.DISABLED,
    spec=None,
    draft=False,
):
    graphs = SimpleNamespace(decode=SimpleNamespace(backend=decode_graph))
    with (
        get_context().override_server_args(
            kv_cache_dtype=kv_cache_dtype,
            disaggregation_mode=mode,
            enable_pd_role_switch=role_switch,
            cuda_graph_config=graphs,
            speculative_algorithm=spec,
        ),
        override_platform(is_sm90=sm == 90, is_sm120=sm == 120, device_sm=sm),
        (
            get_model().override(moe_backends=build_moe_backends(ModelRole.DRAFT))
            if draft
            else nullcontext()
        ),
    ):
        inkling2_attn._check_mxfp8_decode_prologue(fused)
