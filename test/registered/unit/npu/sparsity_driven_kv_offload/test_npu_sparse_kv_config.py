"""CPU contracts for NPU sparse-KV configuration."""

import sys
from types import SimpleNamespace

import pytest

from sglang.srt.environ import envs
from sglang.srt.hardware_backend.npu.sparsity_driven_kv_offload import config
from sglang.test.ci.ci_register import register_npu_ci

register_npu_ci(est_time=1, suite="extra-a-test-npu")

MODEL_CONFIG = SimpleNamespace(
    num_attention_heads=128,
    kv_lora_rank=512,
    qk_rope_head_dim=64,
    index_head_dim=128,
    hf_config=SimpleNamespace(
        architectures=["GlmMoeDsaForCausalLM"],
        index_head_dim=128,
        index_n_heads=64,
        index_topk=512,
    ),
)


@pytest.mark.parametrize(
    "heads,width,expected_heads,valid",
    [
        (-1, 1, -1, False),
        (0, 1, 0, False),
        (64, 1, 64, True),
        (65, 1, 128, True),
        (127, 1, 128, True),
        (128, 1, 128, True),
        (129, 1, 129, False),
        (64, -1, 64, False),
        (64, 0, 64, True),
        (64, 14, 64, True),
        (64, 15, 64, False),
    ],
)
def test_budget_validates_normalized_query_geometry(
    monkeypatch, heads, width, expected_heads, valid
):
    monkeypatch.setattr(config, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1))
    monkeypatch.setattr(
        config,
        "get_schedule",
        lambda: SimpleNamespace(
            page_size=128,
            prefill_max_requests=None,
            max_running_requests=2,
            max_total_tokens=None,
        ),
    )
    monkeypatch.setattr(
        config,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_mode="null", enable_pd_role_switch=False
        ),
    )
    monkeypatch.setattr(
        config, "get_spec", lambda: SimpleNamespace(speculative_num_draft_tokens=width)
    )
    model = SimpleNamespace(**vars(MODEL_CONFIG))
    model.hf_config = SimpleNamespace(**vars(MODEL_CONFIG.hf_config))
    model.hf_config.index_topk = 2048
    model.num_attention_heads = heads

    def make_plan():
        return config.get_sparse_kv_budget(
            model_config=model,
            available_bytes=1 << 30,
            index_k_and_draft_bytes_per_token=2 * 256,
            context_len=1024,
            num_layers=2,
            top_k=2048,
            kv_bytes_per_token=1152,
        )

    with (
        envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
        envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0),
    ):
        if valid:
            plan = make_plan()
            assert plan.copy_sfa_query_heads == expected_heads
            assert plan.max_query_width == (width or 1)
        else:
            with pytest.raises(ValueError, match="Invalid native LIM query geometry"):
                make_plan()


@pytest.mark.parametrize(
    "offload,fused,draft,expected_mode",
    [
        (False, False, False, None),
        (False, True, False, None),
        (True, False, False, "legacy"),
        (True, False, True, "legacy"),
        (True, True, False, "fused"),
        (True, True, True, None),
    ],
)
def test_sparse_kv_offload_mode(monkeypatch, offload, fused, draft, expected_mode):
    monkeypatch.setattr(config, "is_npu", lambda: True)
    monkeypatch.setattr(config, "is_deepseek_dsa", lambda _: True)
    monkeypatch.setattr(config, "attention_backends", lambda: ("ascend", "ascend"))
    monkeypatch.setattr(
        config,
        "get_schedule",
        lambda: SimpleNamespace(max_running_requests=4, page_size=128),
    )
    monkeypatch.setattr(
        config, "get_parallel", lambda: SimpleNamespace(pp_size=1, dcp_enabled=False)
    )
    monkeypatch.setattr(
        config, "get_spec", lambda: SimpleNamespace(speculative_algorithm="NONE")
    )
    monkeypatch.setattr(
        config,
        "get_disagg",
        lambda: SimpleNamespace(
            disaggregation_mode="null", enable_pd_role_switch=False
        ),
    )
    with (
        envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(offload),
        envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(fused),
    ):
        args = dict(model_config=MODEL_CONFIG, use_mla_backend=True)
        assert (
            config.get_sparse_kv_offload_mode(**args, is_draft_worker=draft)
            == expected_mode
        )
        assert config.is_fused_sparse_kv_offload_enabled(
            **args, is_draft_worker=draft
        ) == (expected_mode == "fused")
        assert config.is_sparsity_driven_kv_offload_enabled(**args) == offload


@pytest.fixture
def pd_budget(monkeypatch):
    schedule = SimpleNamespace(
        page_size=128,
        max_running_requests=40,
        max_total_tokens=750080,
        prefill_max_requests=1,
    )
    disagg = SimpleNamespace(
        disaggregation_mode="decode",
        disaggregation_decode_extra_slots=0,
    )
    monkeypatch.setattr(config, "get_schedule", lambda: schedule)
    monkeypatch.setattr(config, "get_disagg", lambda: disagg)
    monkeypatch.setattr(config, "get_parallel", lambda: SimpleNamespace(attn_tp_size=1))
    monkeypatch.setattr(
        config, "get_spec", lambda: SimpleNamespace(speculative_num_draft_tokens=4)
    )

    def make_plan(available_bytes=1 << 34):
        return config.get_sparse_kv_budget(
            model_config=MODEL_CONFIG,
            available_bytes=available_bytes,
            index_k_and_draft_bytes_per_token=512,
            context_len=2**20 + 135,
            num_layers=2,
            top_k=2048,
            kv_bytes_per_token=1152,
            attn_dp_size=8,
        )

    with envs.SGLANG_NPU_SPARSE_KV_CACHE_SIZE.override(0):
        yield schedule, disagg, make_plan


def test_pd_shared_budget_keeps_full_width_rows_below_context(pd_budget):
    schedule, disagg, make_plan = pd_budget
    plan = make_plan()
    assert plan.resident_rows == plan.request_rows == 6
    assert plan.adapter_buffers["block_table"].shape == (6, 8194)
    assert plan.resident_buffers["device_slot_map"].shape == (7, 1048832)
    disagg.disaggregation_decode_extra_slots = 2
    plan = make_plan()
    assert (plan.request_rows, plan.resident_rows) == (8, 6)
    schedule.max_total_tokens = 1318400
    assert make_plan().resident_rows == 6


def test_shared_budget_is_decode_only(pd_budget):
    schedule, disagg, make_plan = pd_budget
    disagg.disaggregation_mode = "null"
    with pytest.raises(RuntimeError, match="Cannot fit one sparse KV"):
        make_plan()
    schedule.max_total_tokens = 1318400
    assert make_plan().resident_rows == 2


def test_pd_shared_budget_includes_metadata_and_pool_padding(pd_budget):
    schedule, disagg, make_plan = pd_budget
    disagg.disaggregation_decode_extra_slots = 2
    plan = make_plan()
    expected = (
        sum(
            spec.nbytes
            for buffers in (
                plan.resident_buffers,
                plan.manager_buffers,
                plan.adapter_buffers,
            )
            for spec in buffers.values()
        )
        + schedule.page_size * 512
    )
    assert plan.managed_hbm_bytes == expected


def test_pd_shared_budget_auto_tokens_and_request_limit(pd_budget):
    schedule, _, make_plan = pd_budget
    schedule.max_total_tokens = None
    assert make_plan().resident_rows == 6
    schedule.max_running_requests = None
    with pytest.raises(ValueError, match="max_running_requests"):
        make_plan()


@pytest.mark.parametrize("mode", ["native", "null", "decode"])
def test_pd_sparse_receive_must_fit_the_shared_pool(pd_budget, mode):
    import torch

    from sglang.srt.hardware_backend.npu.allocator_npu import (
        NPUPagedTokenToKVPoolAllocator,
    )
    from sglang.srt.mem_cache.decode_prealloc import DecodePreallocator
    from sglang.srt.runtime_context import get_context
    from sglang.test.ascend.sparse_kv_offload.fixtures import (
        IndexPool,
        bind_budget,
        make_index_key,
    )

    schedule, disagg, make_plan = pd_budget
    if mode == "null":
        disagg.disaggregation_mode = "null"
        schedule.max_total_tokens = 1318400
    capacity, page = schedule.max_total_tokens, schedule.page_size
    pool = IndexPool(make_index_key(capacity // page + 1, device="meta"), num_layers=2)
    if mode != "native":
        bind_budget(make_plan(), pool)

    allocator = NPUPagedTokenToKVPoolAllocator(
        size=capacity,
        page_size=page,
        dtype=torch.bfloat16,
        device="cpu",
        kvcache=pool,
        need_sort=True,
    )
    with get_context().override_server_args(disable_radix_cache=True):
        prealloc = DecodePreallocator(
            None, allocator, reserve=513, bind_window_tails=False
        )
        limit = capacity - 5 * page
        req = SimpleNamespace(rid="cold", origin_input_ids=range(limit), output_ids=[])
        # Temporary pressure must not turn a request into a permanent rejection.
        allocator.alloc(page)
        assert prealloc.ceiling_error(req, capacity=capacity) is None
        # The next page plus reserve exceeds the usable pool by one token.
        req.origin_input_ids = range(limit + 1)
        error = prealloc.ceiling_error(req, capacity=capacity)
        if mode == "decode":
            assert error is not None and str(capacity + 1) in error
        else:
            assert error is None
            req.origin_input_ids = range(capacity + 1)
            assert prealloc.ceiling_error(req, capacity=capacity) is not None


def test_fused_draft_bypasses_target_validation(monkeypatch):
    def fail_if_target_validation_runs():
        raise AssertionError("draft worker must bypass target validation")

    monkeypatch.setattr(config, "attention_backends", fail_if_target_validation_runs)
    with (
        envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
        envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
    ):
        assert not config.is_fused_sparse_kv_offload_enabled(
            model_config=None, use_mla_backend=True, is_draft_worker=True
        )


def test_fused_draft_keeps_full_kv_cell_size(monkeypatch):
    monkeypatch.setattr(config, "is_npu", lambda: True)
    with (
        envs.SGLANG_NPU_ENABLE_SPARSE_KV_OFFLOAD.override(True),
        envs.SGLANG_NPU_ENABLE_FUSED_LIM_COPYSFA.override(True),
    ):
        assert (
            config.get_sparsity_driven_kv_offload_cell_size(
                model_config=None,
                use_mla_backend=True,
                num_layers=1,
                element_size=2,
                is_draft_worker=True,
            )
            is None
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
