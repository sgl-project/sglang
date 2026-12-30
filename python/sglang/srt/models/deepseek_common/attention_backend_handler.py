from sglang.srt.environ import envs
from sglang.srt.layers.cp.utils import is_cp_active, is_mla_cp_enabled
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_context import get_attn_backend
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph import (
    is_in_breakable_cuda_graph,
)
from sglang.srt.model_executor.runner_backend_utils.tc_piecewise_cuda_graph import (
    is_in_tc_piecewise_cuda_graph,
)
from sglang.srt.model_executor.runner_utils.prefill_graph import (
    is_in_full_prefill_graph,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_methods import (
    AttnForwardMethod,
)
from sglang.srt.models.deepseek_common.attention_forward_methods.forward_mla import (
    is_kv_b_lora_active,
)
from sglang.srt.models.deepseek_common.utils import _is_hip
from sglang.srt.runtime_context import (
    get_exec,
    get_lora,
    get_parallel,
    get_platform,
    get_schedule,
)
from sglang.srt.utils import (
    is_gfx95_supported,
    use_intel_amx_backend,
)

MHA_ONE_SHOT_SUPPORTED_BACKENDS = ["fa3", "flashinfer", "flashmla", "aiter"]

# FA3 prices each DeepSeek MLA prefill instead of using the fixed
# SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD. Absorbed MLA attends with 576/512 head
# dims, MHA with 192/128, but MHA first up-projects every cached prefix token
# through kv_b_proj. We fit both costs to profiled prefills of
# DeepSeek-V2-Lite (16 heads, 27 layers, TP1) on H100: one cached token costs
# MHA as much as about 400 causal query-key pairs cost absorbed MLA extra. The
# ratio holds only on Hopper and for these head dims (qk_nope, qk_rope, v,
# kv_lora), which DeepSeek-V2 and V3 share; other MLA shapes keep the
# threshold.
_MHA_PAIRS_PER_PREFIX_TOKEN = 400
_PRICED_MLA_HEAD_DIMS = (128, 64, 128, 512)

# The breakable prefill graph replays every prefill as absorbed MLA. A batch
# runs eagerly as MHA once the pairs it saves outweigh the host time the graph
# saves. On H100 at 16 local heads the crossover lies between 21M pairs (graph
# faster) and 34M pairs (eager MHA faster), and we take 24M.
_EAGER_MHA_MIN_HEAD_PAIRS = 16 * 24_000_000


def mha_prefill_saved_pairs(prefix_lens, extend_lens) -> int:
    """Absorbed-attention query-key pairs that MHA saves over a batch, net of
    up-projecting the batch's total cached prefix."""
    pairs = sum(e * (2 * p + e + 1) for p, e in zip(prefix_lens, extend_lens)) // 2
    return pairs - _MHA_PAIRS_PER_PREFIX_TOKEN * sum(prefix_lens)


def fa3_prices_mla_prefill(
    qk_nope_head_dim, qk_rope_head_dim, v_head_dim, kv_lora_rank
) -> bool:
    """Whether the fa3 handler picks MHA for cached prefixes by cost."""
    return (
        (qk_nope_head_dim, qk_rope_head_dim, v_head_dim, kv_lora_rank)
        == _PRICED_MLA_HEAD_DIMS
        and get_platform().is_sm90
        and not get_schedule().disable_chunked_prefix_cache
        and not envs.SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.is_set()
        and not get_exec().deterministic.enable_deterministic_inference
        and not get_parallel().dcp_enabled
    )


def prefers_eager_mha_prefill(prefix_lens, extend_lens, num_local_heads) -> bool:
    """Whether a batch the breakable prefill graph would replay as absorbed MLA
    runs faster eagerly as MHA."""
    saved = mha_prefill_saved_pairs(prefix_lens, extend_lens)
    return num_local_heads * saved >= _EAGER_MHA_MIN_HEAD_PAIRS


def eager_mha_prefill_local_heads(model_runner) -> int:
    """Local query heads when the breakable prefill graph should leave long fa3
    DeepSeek MLA prefills eager (see prefers_eager_mha_prefill), else 0."""
    if not (
        model_runner.use_mla_backend
        and model_runner.prefill_attention_backend_str == "fa3"
        and not model_runner.is_draft_worker
        and get_exec().graph.cuda_graph_config.prefill.backend == Backend.BREAKABLE
        and not get_lora().enable_lora
        and not is_mla_cp_enabled()
    ):
        return 0
    # Some MLA configs (MiniCPM3) set no qk_nope_head_dim; they keep the
    # threshold, like every shape the cost was not fitted on.
    config = model_runner.model_config
    if not fa3_prices_mla_prefill(
        getattr(config, "qk_nope_head_dim", None),
        getattr(config, "qk_rope_head_dim", None),
        getattr(config, "v_head_dim", None),
        getattr(config, "kv_lora_rank", None),
    ):
        return 0
    return config.num_attention_heads // get_parallel().attn_tp_size


# ROCm runs dedicated MHA/MLA implementations (forward_mha_rocm.py /
# forward_mla_rocm.py) so the shared CUDA paths carry no AMD branches. Backend
# handlers keep returning the generic method; the platform swap happens here.
_ROCM_FORWARD_METHODS = {
    AttnForwardMethod.MHA: AttnForwardMethod.MHA_ROCM,
    AttnForwardMethod.MHA_ONE_SHOT: AttnForwardMethod.MHA_ONE_SHOT_ROCM,
    AttnForwardMethod.MHA_CHUNKED_KV: AttnForwardMethod.MHA_CHUNKED_KV_ROCM,
    AttnForwardMethod.MLA: AttnForwardMethod.MLA_ROCM,
}


def resolve_rocm_forward_method(method: AttnForwardMethod) -> AttnForwardMethod:
    if not _is_hip:
        return method
    return _ROCM_FORWARD_METHODS.get(method, method)


class AttentionBackendRegistry:
    _handlers = {}

    @classmethod
    def register(cls, backend_name, handler_func):
        cls._handlers[backend_name] = handler_func

    @classmethod
    def get_handler(cls, backend_name):
        return cls._handlers.get(backend_name, cls._handlers.get("triton"))


def _dispatch_mla_subtype(attn, forward_batch):
    if _is_hip:
        if (
            attn.rocm_fused_decode_mla
            and forward_batch.forward_mode.is_decode()
            and attn.current_attention_backend == "aiter"
        ):
            return AttnForwardMethod.MLA_FUSED_ROPE_ROCM
        else:
            return AttnForwardMethod.MLA
    else:
        if hasattr(attn, "fused_qkv_a_proj_with_mqa") and use_intel_amx_backend(attn):
            return AttnForwardMethod.MLA_FUSED_ROPE_CPU
        else:
            return AttnForwardMethod.MLA


def handle_attention_ascend(attn, forward_batch):
    if (
        forward_batch.forward_mode.is_extend()
        and not forward_batch.forward_mode.is_target_verify()
        and not forward_batch.forward_mode.is_draft_extend_v2()
    ):
        if hasattr(attn, "use_dsa") and attn.use_dsa:
            return AttnForwardMethod.DSA_NPU
        else:
            return AttnForwardMethod.MHA_NPU
    else:
        if hasattr(attn, "use_dsa") and attn.use_dsa:
            return AttnForwardMethod.DSA_NPU
        else:
            return AttnForwardMethod.MLA_NPU


def _get_sum_extend_prefix_lens(forward_batch):
    return (
        sum(forward_batch.extend_prefix_lens_cpu)
        if forward_batch.extend_prefix_lens_cpu is not None
        else 0
    )


def _support_mha_one_shot(forward_batch, backend_name):
    attn_supported = backend_name in MHA_ONE_SHOT_SUPPORTED_BACKENDS
    sum_seq_lens = (
        sum(forward_batch.seq_lens_cpu) if forward_batch.seq_lens_cpu is not None else 0
    )
    return attn_supported and sum_seq_lens <= forward_batch.get_max_chunk_capacity()


def _use_mha_for_cached_prefix(
    attn, forward_batch, backend_name, sum_extend_prefix_lens
) -> bool:
    # MHA re-projects cached prefix rows through kv_b_proj, which a kv_b_proj
    # LoRA adapter cannot cover (#49848), so those layers keep the threshold.
    # The full prefill graph captures its cached-prefix buckets as MHA
    # chunked-KV, so its capture keeps the threshold too.
    if (
        backend_name == "fa3"
        and not is_in_full_prefill_graph()
        and not is_kv_b_lora_active(attn)
        and fa3_prices_mla_prefill(
            attn.qk_nope_head_dim,
            attn.qk_rope_head_dim,
            attn.v_head_dim,
            attn.kv_lora_rank,
        )
    ):
        saved = mha_prefill_saved_pairs(
            forward_batch.extend_prefix_lens_cpu, forward_batch.extend_seq_lens_cpu
        )
        return saved > 0
    return (
        sum_extend_prefix_lens >= attn.chunked_prefix_cache_threshold
        and not attn.disable_chunked_prefix_cache
    )


def _handle_attention_backend(attn, forward_batch, backend_name):
    # Captured prefill (tc_piecewise or breakable) must keep a single attention
    # path: pin the absorbed MLA method — MHA one-shot/chunked shapes vary with
    # kv-len and cannot be captured.
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return AttnForwardMethod.MLA

    # Strategy CP gathers latent KV in the backend's absorbed MLA path;
    # normal MHA would write rank-local KV against full cache locations.
    if is_cp_active(forward_batch):
        return _dispatch_mla_subtype(attn, forward_batch)

    sum_extend_prefix_lens = _get_sum_extend_prefix_lens(forward_batch)
    disable_ragged = (backend_name in ["flashinfer", "flashmla"]) and (
        attn.flashinfer_mla_disable_ragged or attn.qk_rope_head_dim == 0
    )

    if (
        not disable_ragged
        and forward_batch.forward_mode.is_extend_without_speculative()
        and (
            sum_extend_prefix_lens == 0
            or _use_mha_for_cached_prefix(
                attn, forward_batch, backend_name, sum_extend_prefix_lens
            )
        )
    ):
        if _support_mha_one_shot(forward_batch, backend_name):
            return AttnForwardMethod.MHA_ONE_SHOT
        return AttnForwardMethod.MHA_CHUNKED_KV
    else:
        return _dispatch_mla_subtype(attn, forward_batch)


def handle_attention_flashinfer(attn, forward_batch):
    return _handle_attention_backend(attn, forward_batch, "flashinfer")


def handle_attention_fa3(attn, forward_batch):
    # when deterministic inference is enabled, use MLA
    if get_exec().deterministic.enable_deterministic_inference:
        return _dispatch_mla_subtype(attn, forward_batch)
    else:
        return _handle_attention_backend(attn, forward_batch, "fa3")


def handle_attention_flashmla(attn, forward_batch):
    return _handle_attention_backend(attn, forward_batch, "flashmla")


def handle_attention_fa4(attn, forward_batch):
    # FA4 absorbed MLA feeds q_nope through the qv argument, which
    # flash_attn.cute only implements on SM100/SM110 (not SM120); keep the
    # pre-existing MHA chunked-KV path elsewhere. Deterministic inference
    # requires MLA and rejects fa4 on other archs at startup (server_args).
    if not get_platform().is_sm100_or_sm110:
        return AttnForwardMethod.MHA_CHUNKED_KV
    if get_exec().deterministic.enable_deterministic_inference:
        return _dispatch_mla_subtype(attn, forward_batch)
    return _handle_attention_backend(attn, forward_batch, "fa4")


def handle_attention_trtllm_mla(attn, forward_batch):
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return AttnForwardMethod.MLA

    sum_extend_prefix_lens = _get_sum_extend_prefix_lens(forward_batch)
    if forward_batch.forward_mode.is_extend_without_speculative() and (
        not attn.disable_chunked_prefix_cache or sum_extend_prefix_lens == 0
    ):
        return AttnForwardMethod.MHA_CHUNKED_KV
    else:
        return _dispatch_mla_subtype(attn, forward_batch)


def handle_attention_aiter(attn, forward_batch):
    # During PCG/BCG capture on ROCm, aiter fp8 MLA prefill has no capture
    # kernels; route through the MHA path (radix_attention swaps attn_mqa for
    # its attn_mha companion) so capture/replay use valid head/dim metadata.
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return AttnForwardMethod.MHA
    if forward_batch.forward_mode.is_extend_without_speculative():
        if not _support_mha_one_shot(forward_batch, "aiter"):
            return AttnForwardMethod.MHA_CHUNKED_KV
        if get_parallel().dcp_enabled:
            return AttnForwardMethod.MHA_ONE_SHOT
        return AttnForwardMethod.MHA
    else:
        return AttnForwardMethod.MLA


def handle_attention_dsa(attn, forward_batch):
    """
    Dispatch logic is centralized in DeepseekSparseAttnBackend.set_dsa_prefill_impl and executed
    in init_forward_metadata. Read the decision from backend.use_mha.
    """

    backend = get_attn_backend().resolve(forward_batch.forward_mode)
    if hasattr(backend, "use_mha") and backend.use_mha:
        return AttnForwardMethod.MHA_ONE_SHOT
    return AttnForwardMethod.MLA


def _can_use_triton_dense_fp8_prefill(attn, forward_batch) -> bool:
    prefix_lens = forward_batch.extend_prefix_lens_cpu
    return (
        _is_hip
        and is_gfx95_supported()
        and envs.SGLANG_TRITON_FP8_PREFILL_ATTN.get()
        and attn.kv_cache_dtype == "fp8_e4m3"
        and attn.num_local_heads == 12
        and attn.qk_nope_head_dim == 128
        and attn.qk_rope_head_dim == 64
        and attn.v_head_dim == 128
        and attn.kv_lora_rank == 512
        and not get_parallel().dcp_enabled
        and forward_batch.forward_mode.is_extend_without_speculative()
        and forward_batch.bidir_blocks is None
        and prefix_lens is not None
        and any(prefix_lens)
    )


def handle_attention_triton(attn, forward_batch):
    if is_in_tc_piecewise_cuda_graph() or is_in_breakable_cuda_graph():
        return AttnForwardMethod.MLA

    # when deterministic inference is enabled, use MLA
    if get_exec().deterministic.enable_deterministic_inference:
        return _dispatch_mla_subtype(attn, forward_batch)

    # Kimi-K3 with an FP8 latent cache uses dense 192/128 K/V for cached
    # prefixes. Always select chunked-KV here: its fast path packs the prefix
    # once and fuses it with the current chunk in the normal extend kernel.
    if _can_use_triton_dense_fp8_prefill(attn, forward_batch):
        return AttnForwardMethod.MHA_CHUNKED_KV

    if (
        forward_batch.forward_mode.is_extend_without_speculative()
        and sum(forward_batch.extend_prefix_lens_cpu) == 0
    ):
        return AttnForwardMethod.MHA
    return _dispatch_mla_subtype(attn, forward_batch)


def handle_attention_intel_xpu(attn, forward_batch):
    if get_parallel().dcp_enabled and forward_batch.forward_mode.is_extend():
        # Absorbed MLA extend attends the DCP-sharded paged latent with no
        # cross-rank merge here; chunked-KV gathers the prefix instead. The shared
        # handler would pick absorbed MLA below chunked_prefix_cache_threshold.
        return AttnForwardMethod.MHA_CHUNKED_KV
    return _handle_attention_backend(attn, forward_batch, "intel_xpu")


def _get_mlu_chunked_prefix_cache_threshold(attn):
    if envs.SGLANG_CHUNKED_PREFIX_CACHE_THRESHOLD.is_set():
        return attn.chunked_prefix_cache_threshold
    # Use dense MHA for cached-prefix prefill on MLU by default.
    return 0


def handle_attention_mlu(attn, forward_batch):
    if attn.use_dsa:
        # Sparse selection addresses latent physical slots, not expanded MHA heads.
        return AttnForwardMethod.MLA

    # BCG must capture one projection path regardless of the runtime prefix.
    if is_in_breakable_cuda_graph():
        return AttnForwardMethod.MLA

    if forward_batch.forward_mode != ForwardMode.EXTEND:
        return AttnForwardMethod.MLA

    prefix_len = _get_sum_extend_prefix_lens(forward_batch)
    if prefix_len == 0:
        return AttnForwardMethod.MHA

    if (
        attn.disable_chunked_prefix_cache
        or prefix_len < _get_mlu_chunked_prefix_cache_threshold(attn)
    ):
        return AttnForwardMethod.MLA

    if forward_batch.seq_lens_sum <= forward_batch.get_max_chunk_capacity():
        return AttnForwardMethod.MHA_ONE_SHOT
    return AttnForwardMethod.MHA_CHUNKED_KV


AttentionBackendRegistry.register("ascend", handle_attention_ascend)
AttentionBackendRegistry.register("flashinfer", handle_attention_flashinfer)
AttentionBackendRegistry.register("fa3", handle_attention_fa3)
AttentionBackendRegistry.register("flashmla", handle_attention_flashmla)
AttentionBackendRegistry.register("fa4", handle_attention_fa4)
AttentionBackendRegistry.register("trtllm_mla", handle_attention_trtllm_mla)
# CuteDSL shares TRT-LLM's prefill implementation. Cached prefill must use
# expanded MHA heads, not the default handler's absorbed-MLA dimensions.
AttentionBackendRegistry.register("cutedsl_mla", handle_attention_trtllm_mla)
AttentionBackendRegistry.register("aiter", handle_attention_aiter)
AttentionBackendRegistry.register("dsa", handle_attention_dsa)
AttentionBackendRegistry.register("triton", handle_attention_triton)
AttentionBackendRegistry.register("intel_xpu", handle_attention_intel_xpu)
AttentionBackendRegistry.register("mlu", handle_attention_mlu)
