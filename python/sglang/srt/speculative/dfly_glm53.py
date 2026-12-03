"""Load the standalone GLM-5.3-Flash draft for the shared DFly worker."""

from sglang.srt.configs.device_config import DeviceConfig
from sglang.srt.configs.model_config import ModelConfig
from sglang.srt.layers.attention.dsa_backend import DeepseekSparseAttnBackend
from sglang.srt.layers.attention.hybrid_linear_attn_backend import (
    HybridLinearAttnBackend,
)
from sglang.srt.layers.moe.utils import draft_model_build_scope
from sglang.srt.model_executor.model_runner_components.load_model_utils import (
    build_load_config,
)
from sglang.srt.model_loader import get_model as load_srt_model
from sglang.srt.models.glm5_next_dfly import DFlyGlm53DraftModel
from sglang.srt.runtime_context import get_parallel, get_spec


def load_glm53_dfly_draft(server_args, model_runner) -> DFlyGlm53DraftModel:
    spec = get_spec()
    draft_config = ModelConfig.from_server_args(
        server_args,
        model_path=spec.speculative_draft_model_path,
        model_revision=spec.speculative_draft_model_revision,
        is_draft_model=True,
        context_length=model_runner.model_config.context_len,
    )
    if DFlyGlm53DraftModel.__name__ not in (draft_config.hf_config.architectures or ()):
        raise ValueError(
            "GLM-5.3-Flash DFly2 requires a DFlyGlm53DraftModel checkpoint."
        )
    load_config = build_load_config(
        server_args=server_args,
        tp_rank=get_parallel().tp_rank,
        load_format=spec.speculative_draft_load_format,
        remote_instance_weight_transporter_engine=None,
        remote_instance_weight_transporter_session_id="",
        draft_model_idx=0,
        weight_cache_mode="off",
        weight_cache_socket=None,
    )
    with draft_model_build_scope():
        draft = load_srt_model(
            model_config=draft_config,
            load_config=load_config,
            device_config=DeviceConfig(model_runner.device),
        )
    if not isinstance(draft, DFlyGlm53DraftModel):
        raise ValueError("GLM-5.3-Flash DFly2 requires the native SGLang draft model.")
    target = model_runner.model
    draft.bind_target(target.model.embed_tokens, target.lm_head)
    draft.bind_target_cache(target.model)
    target.dfly = draft
    return draft


def validate_glm53_dfly_backend(backend) -> None:
    if not isinstance(backend, HybridLinearAttnBackend):
        raise ValueError("GLM-5.3-Flash DFly2 requires hybrid attention.")
    sparse = backend.full_attn_backend
    if (
        not isinstance(sparse, DeepseekSparseAttnBackend)
        or sparse.dsa_prefill_impl != "trtllm"
        or sparse.dsa_decode_impl != "trtllm"
        or sparse.dsa_shards_index_k
    ):
        raise ValueError("GLM-5.3-Flash DFly2 requires paged TRT-LLM DSA.")
