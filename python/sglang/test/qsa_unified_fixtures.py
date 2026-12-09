"""Production QSA/NEXTN declarations shared by CPU lifecycle and CUDA tests."""

from contextlib import contextmanager
from functools import partial
from types import SimpleNamespace

import torch

from sglang.srt.configs.model_config import AttentionArch
from sglang.srt.layers.attention.qsa.config import parse_qsa_profile
from sglang.srt.mem_cache.kv.alloc.runner_ids import RunnerIds
from sglang.srt.mem_cache.kv.build import UnifiedBuildContext, build_kv_storage
from sglang.srt.mem_cache.kv.plan import plan_kv_storage
from sglang.srt.mem_cache.kv.sizing import KVSizingInputs, size_plan
from sglang.srt.mem_cache.kv_cache_configurator import KVCacheConfigurator
from sglang.srt.mem_cache.qsa_kv_pool import QSAUnifiedKVCache
from sglang.srt.mem_cache.unified_draft_pool import routed_draft_pool
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.spec_info import SpeculativeAlgorithm


@contextmanager
def qsa_configurator(compressed_dtype=torch.bfloat16):
    reset_context()
    args = ServerArgs(
        model_path="dummy",
        device="cpu",
        enable_unified_memory=True,
        speculative_algorithm="NEXTN",
        speculative_num_steps=3,
        speculative_eagle_topk=1,
        speculative_num_draft_tokens=4,
        speculative_draft_attention_backend="triton",
        speculative_draft_kv_cache_dtype="bf16",
        kv_cache_dtype="bf16",
        qsa_indexer_dtype="fp8_e4m3"
        if compressed_dtype == torch.float8_e4m3fn
        else "bfloat16",
        enable_linear_replayssm_spec=True,
        linear_replayssm_cache_len=16,
    )
    args._mamba_cache_chunk_size = 64
    publish(args, role="tokenizer")
    hf = SimpleNamespace(
        architectures=["Qwen4ExpForCausalLM"],
        indexer_n_heads=4,
        indexer_kv_heads=1,
        indexer_head_dim=128,
        indexer_budget=2048,
        indexer_compress_ratio=4,
        hidden_size=128,
    )
    hf.get_text_config = lambda: hf
    model = SimpleNamespace(
        hf_config=hf,
        hf_text_config=hf,
        linear_attn_registry_result=None,
        is_hybrid_swa=False,
        is_multi_layer_eagle=False,
        num_nextn_predict_layers=1,
        attention_arch=AttentionArch.MHA,
        get_num_kv_heads=lambda *args: 2,
        head_dim=128,
        v_head_dim=128,
        dtype=torch.bfloat16,
        model_path="qsa-nextn",
        revision=None,
    )
    cfg = KVCacheConfigurator.__new__(KVCacheConfigurator)
    cfg.model_config = model
    cfg.spec_aux_config = SimpleNamespace(
        draft_model_config=model, draft_kv_num_layers=1
    )
    cfg.spec_algorithm = SpeculativeAlgorithm.from_string("NEXTN")
    cfg.draft_parallel_layout = SimpleNamespace(attn_tp_size=1)
    cfg.is_draft_worker = cfg.is_hybrid_swa = cfg.use_mla_backend = False
    cfg.hybrid_gdn_config = SimpleNamespace()
    cfg.hybrid_kda_config = None
    cfg.layer_info = SimpleNamespace(start_layer=0, end_layer=3)
    cfg.mambaish_config = SimpleNamespace(
        full_attention_layer_ids=[0, 2],
        mamba2_cache_params=SimpleNamespace(
            layers=[1],
            is_kda=False,
            shape=SimpleNamespace(
                conv=[(3, 128)], temporal=(1, 128, 128), num_k_heads_per_tp=1
            ),
            dtype=SimpleNamespace(conv=torch.bfloat16, temporal=torch.float32),
        ),
    )
    cfg.page_size, cfg.kv_cache_dtype, cfg.kv_cache_dtype_str = (
        64,
        torch.bfloat16,
        "bf16",
    )
    try:
        yield cfg
    finally:
        reset_context()


def build_qsa_storage(cfg, device="cpu"):
    decision = cfg._fused_draft_decision()
    assert decision.placement is not None, decision.declined
    placement = decision.placement
    plan = plan_kv_storage(
        cfg._kv_layer_decls(fused_draft=placement),
        page_size=64,
        fused_draft=placement,
    )
    sized = size_plan(
        plan,
        KVSizingInputs(
            full_tokens=1024,
            state_slots=16,
            max_running_requests=4,
            context_len=256,
            req_to_token_row_width=256,
            alignment=1,
        ),
    )
    profile = parse_qsa_profile(cfg.model_config.hf_config)
    storage = build_kv_storage(
        plan,
        sized,
        UnifiedBuildContext(
            device=device,
            start_layer=0,
            end_layer=3,
            enable_memory_saver=False,
            need_sort=False,
            max_num_reqs=4,
            state_cache_params=cfg.mambaish_config.mamba2_cache_params,
            cache_factory=partial(QSAUnifiedKVCache, profile=profile),
        ),
    )
    draft = routed_draft_pool(
        arena=storage.allocator.arena,
        plan=plan,
        owner="full",
        page_size=64,
        lanes_by_host={"full": {0: 0}},
        cache_factory=partial(QSAUnifiedKVCache, profile=profile, draft_runner=0),
    )
    return storage, plan, (storage.allocator.get_kvcache(), draft)


def qsa_runner_ids(storage, cache, *, draft=False):
    return RunnerIds(
        req_to_token=storage.requests.req_to_token,
        token_to_kv_pool_allocator=storage.allocator,
        token_to_kv_pool=cache,
        page_size=64,
        device=storage.requests.req_to_token.device,
        is_draft_worker=draft,
    )


def relocate_qsa_requests(storage, plan, rows):
    """Use the same whole-unit move as allocator relief, forcing live rings to move."""
    name = plan.requests()[0].name
    band = storage.allocator.request_allocators[name]
    ids = storage.allocator.request_id_spaces()[name]
    before = ids.ids(rows).clone()
    lo, hi = band._region_bounds_pages()
    live = band._live_pages()
    first = hi - live if int(before.min()) < hi - live else lo
    assert band.relocate_into(first, first + live) > 0
    after = ids.ids(rows)
    assert not torch.equal(before, after)
    return after
