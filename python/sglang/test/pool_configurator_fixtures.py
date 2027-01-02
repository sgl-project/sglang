"""Shared fixtures for memory pool sizing tests."""

import contextlib
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.runtime_context import (
    get_context,
    get_parallel,
    get_schedule,
    get_server_args,
)


class _MockModelRunner(MagicMock):
    _draft_attn_tp_size_override = None

    @property
    def draft_attn_tp_size(self) -> int:
        if self._draft_attn_tp_size_override is not None:
            return self._draft_attn_tp_size_override
        return get_parallel().attn_tp_size

    @draft_attn_tp_size.setter
    def draft_attn_tp_size(self, value: int) -> None:
        self._draft_attn_tp_size_override = value


def make_draft_runner(
    target_runner,
    *,
    num_layers=1,
    swa_num_layers=0,
    model_config=None,
    kv_cache_dtype=None,
    kv_cache_dtype_str=None,
    use_mla_backend=None,
    spec_algorithm=None,
):
    """Build a stub live draft ModelRunner for pool configurator tests."""
    draft_mc = model_config if model_config is not None else target_runner.model_config
    draft_use_mla = (
        use_mla_backend
        if use_mla_backend is not None
        else getattr(draft_mc, "attention_arch", None) == AttentionArch.MLA
    )
    draft_is_hybrid_swa = swa_num_layers > 0 or bool(
        getattr(draft_mc, "is_hybrid_swa", False)
    )
    if swa_num_layers > 0:
        swa_ids = list(range(swa_num_layers))
        full_ids = list(range(swa_num_layers, num_layers))
    elif draft_is_hybrid_swa:
        swa_ids = []
        full_ids = list(range(num_layers))
    else:
        swa_ids = None
        full_ids = None
    if spec_algorithm is None:
        spec_algorithm = target_runner.spec_algorithm
    return SimpleNamespace(
        model_config=draft_mc,
        kv_cache_dtype=(
            target_runner.kv_cache_dtype if kv_cache_dtype is None else kv_cache_dtype
        ),
        kv_cache_dtype_str=(
            getattr(target_runner, "kv_cache_dtype_str", "auto")
            if kv_cache_dtype_str is None
            else kv_cache_dtype_str
        ),
        use_mla_backend=draft_use_mla,
        is_hybrid_swa=draft_is_hybrid_swa,
        sliding_window_size=None,
        draft_attention_backend=None,
        spec_algorithm=spec_algorithm,
        layer_info=SimpleNamespace(
            start_layer=0,
            end_layer=num_layers,
            num_effective_layers=num_layers,
            swa_attention_layer_ids=swa_ids,
            full_attention_layer_ids=full_ids,
            draft_owns_its_depth=False,
        ),
    )


@contextlib.contextmanager
def mock_cpu_env(kv_size=2, tp_size=1, swa_eviction_interval=4):
    """Mock GPU-dependent state; swa_eviction_interval is kept small so the
    chunk-cap formula stays hand-computable."""
    from sglang.srt.environ import envs

    with (
        patch("torch._utils._element_size", return_value=kv_size),
        get_parallel().override(
            tp_size=tp_size,
            attn_tp_size=tp_size,
            attn_dp_size=1,
            attn_cp_size=1,
            moe_ep_size=1,
            moe_ep_group=None,
            moe_dp_size=1,
            moe_tp_size=tp_size,
        ),
        envs.SGLANG_SWA_EVICTION_INTERVAL.override(swa_eviction_interval),
    ):
        yield


def publish_config(testcase, **fields):
    """Restored on the case's cleanup, so a failed case cannot leak a partial
    publish into a later file of a monolithic run."""
    override = get_context().override_server_args(**fields)
    override.install()
    testcase.addCleanup(override.restore)


def make_model_runner(
    testcase,
    *,
    num_kv_heads=4,
    head_dim=64,
    v_head_dim=64,
    num_layers=32,
    use_mla_backend=False,
    is_hybrid_swa=False,
    full_attention_layer_ids=None,
    swa_attention_layer_ids=None,
    swa_num_kv_heads=None,
    swa_head_dim=None,
    swa_v_head_dim=None,
    swa_full_tokens_ratio=0.5,
    page_size=1,
    mambaish_config=None,
    disable_radix_cache=False,
    chunked_prefill_size=None,
    disable_overlap_schedule=False,
    sliding_window_size=None,
    speculative_num_draft_tokens=None,
    speculative_algorithm=None,
    speculative_num_steps=None,
    speculative_eagle_topk=None,
    disaggregation_mode="null",
    max_running_requests=None,
    disaggregation_decode_extra_slots=0,
    enable_unified_memory=False,
    enable_hisparse=False,
    hisparse_host_to_device_ratio=1,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    swa_kv_lora_rank=128,
    swa_qk_rope_head_dim=32,
):
    """Create a mock ModelRunner with the fields configurators need."""
    mr = _MockModelRunner()

    mr.use_mla_backend = use_mla_backend
    mr.modelslim_cache_layout = None
    mr.is_draft_worker = False
    mr.sparse_kv_budget_plan = None
    mr.draft_runners = ()
    mr.kv_cache_dtype_str = "auto"
    mr.num_effective_layers = num_layers
    mr.start_layer = 0
    mr.end_layer = num_layers
    mr.dp_size = 1
    mr.page_size = page_size
    mr.mambaish_config = mambaish_config
    mr.is_hybrid_swa = is_hybrid_swa
    mr.sliding_window_size = sliding_window_size

    mc = SimpleNamespace()
    mc.head_dim = head_dim
    mc.num_attention_heads = 128
    mc.v_head_dim = v_head_dim
    mc.kv_lora_rank = kv_lora_rank
    mc.qk_rope_head_dim = qk_rope_head_dim
    mc.swa_kv_lora_rank = swa_kv_lora_rank
    mc.swa_qk_rope_head_dim = swa_qk_rope_head_dim
    mc.attention_arch = AttentionArch.MLA if use_mla_backend else AttentionArch.MHA
    mc.is_hybrid_swa = is_hybrid_swa
    mc.is_compressed_kv_arch = False
    mc.full_attention_layer_ids = (
        full_attention_layer_ids
        if full_attention_layer_ids is not None
        else list(range(num_layers))
    )
    mc.swa_attention_layer_ids = (
        swa_attention_layer_ids if swa_attention_layer_ids is not None else []
    )
    mc.swa_head_dim = swa_head_dim or head_dim
    mc.swa_v_head_dim = swa_v_head_dim or v_head_dim
    mc.get_num_kv_heads = lambda tp_size, dcp_size=1: num_kv_heads
    mc.get_swa_num_kv_heads = lambda tp_size: swa_num_kv_heads or num_kv_heads
    mc.hf_config = SimpleNamespace(architectures=["LlamaForCausalLM"])
    mc.hf_config.model_type = "llama"
    mc.hf_config.get_text_config = lambda: mc.hf_config
    mc.linear_attn_registry_result = None
    mc.context_len = 8192
    mc.is_draft_model = False
    mr.model_config = mc
    mr.kv_cache_dtype = "fake_bf16"

    # The configurator reads the published bags; mr.server_args still backs its
    # whole-object hand-offs.
    publish_config(
        testcase,
        max_total_tokens=None,
        swa_full_tokens_ratio=swa_full_tokens_ratio,
        page_size=page_size,
        disable_radix_cache=disable_radix_cache,
        chunked_prefill_size=chunked_prefill_size,
        disable_overlap_schedule=disable_overlap_schedule,
        speculative_num_draft_tokens=speculative_num_draft_tokens,
        speculative_algorithm=speculative_algorithm,
        speculative_num_steps=speculative_num_steps,
        speculative_eagle_topk=speculative_eagle_topk,
        disaggregation_mode=disaggregation_mode,
        max_running_requests=max_running_requests,
        disaggregation_decode_extra_slots=disaggregation_decode_extra_slots,
        enable_unified_memory=enable_unified_memory,
        enable_hisparse=enable_hisparse,
        hisparse_config=(
            f'{{"host_to_device_ratio": {hisparse_host_to_device_ratio}}}'
        ),
        enable_hierarchical_cache=False,
        enable_dsa_cache_layer_split=False,
        kv_cache_dtype="auto",
    )
    mr.server_args = get_server_args()

    spec = MagicMock()
    spec.is_eagle.return_value = False
    spec.is_standalone.return_value = False
    spec.is_dflash.return_value = False
    spec.is_dflash_family.return_value = False
    spec.is_dspark.return_value = False
    spec.is_none.return_value = True
    mr.spec_algorithm = spec

    # Single stage: the runner's local hybrid-SWA view is the whole model's split.
    mr.layer_info = SimpleNamespace(
        start_layer=0,
        end_layer=num_layers,
        num_effective_layers=num_layers,
        swa_attention_layer_ids=list(mc.swa_attention_layer_ids),
        full_attention_layer_ids=list(mc.full_attention_layer_ids),
        draft_owns_its_depth=False,
    )
    mr.attn_dp_size = 1
    mr.pp_size = 1
    mr.pp_group = SimpleNamespace(rank_in_group=0)
    # Fused draft KV is off unless a test opts in (a bare MagicMock return
    # would read as a truthy entry size and take the fused pricing branch).
    mr.fused_entry_bytes.return_value = None
    # FP8 DeepSeek-V4 main-KV rows unless a test opts in (a bare MagicMock
    # attribute would read as truthy and take the BF16 pricing branch).
    mr.dsv4_main_kv_bf16 = False
    mr._req_pool_pre_alloc_size.return_value = (
        disaggregation_decode_extra_slots if disaggregation_mode == "decode" else 0
    )
    mr._req_pool_rows.side_effect = lambda n: n

    return mr


def configure_dsa_model(model_runner):
    hf_config = model_runner.model_config.hf_config
    hf_config.architectures = ["GlmMoeDsaForCausalLM"]
    hf_config.index_topk = 2048
    hf_config.index_head_dim = 128
    hf_config.index_n_heads = 64
    model_runner.model_config.index_head_dim = 128


def make_sizing_configurator(cls, *, context_len, num_draft_pools=0):
    """Construct a dense target for sizing tests without allocating a KV pool."""
    import torch
    from transformers import PretrainedConfig

    from sglang.srt.speculative.spec_info import SpeculativeAlgorithm

    model_config = SimpleNamespace(
        context_len=context_len,
        hf_config=PretrainedConfig(architectures=["LlamaForCausalLM"]),
        linear_attn_registry_result=None,
        is_hybrid_swa=False,
    )
    return cls(
        device="cpu",
        gpu_id=0,
        attn_dp_size=1,
        pp_size=get_parallel().pp_size,
        pp_group=None,
        model=None,
        model_config=model_config,
        server_args=get_server_args(),
        kv_cache_dtype=torch.bfloat16,
        model_dtype=torch.bfloat16,
        page_size=get_schedule().page_size,
        sliding_window_size=None,
        spec_algorithm=SpeculativeAlgorithm.EAGLE
        if num_draft_pools
        else SpeculativeAlgorithm.NONE,
        is_draft_worker=False,
        post_capture_kv_active=False,
        draft_runners=tuple(
            SimpleNamespace(model_config=model_config) for _ in range(num_draft_pools)
        ),
        is_hybrid_swa=False,
        is_hybrid_swa_compress=False,
        use_mla_backend=False,
        layer_info=SimpleNamespace(draft_owns_its_depth=False),
        forward_stream=None,
        req_to_token_pool=None,
        sampling_params_pool=None,
        token_to_kv_pool_allocator=None,
        memory_pool_config=None,
    )
