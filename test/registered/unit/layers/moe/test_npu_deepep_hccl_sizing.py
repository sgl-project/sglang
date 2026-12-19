import os
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.srt.distributed import bootstrap, parallel_state
from sglang.srt.hardware_backend.npu import deepep_hccl
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")

ENV = {
    "DEEPEP_HCCL_BUFFSIZE",
    "HCCL_BUFFSIZE",
    "DEEP_USE_MODE",
    "HCCL_INTRA_PCIE_ENABLE",
    "HCCL_INTRA_ROCE_ENABLE",
    "SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK",
    "DEEPEP_NORMAL_LONG_SEQ_ROUND",
    "DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS",
    "DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ",
    "SGLANG_NPU_AUTOTUNE_DEEPEP_HCCL",
}


@pytest.fixture(autouse=True)
def clean_environment(monkeypatch):
    for name in ENV:
        monkeypatch.delenv(name, raising=False)


def size(
    mode="normal", chunk=8192, max_prefill=32768, hidden=4096, topk=8, redundant=0
):
    with (
        patch.object(deepep_hccl, "max_prefill_buffer_tokens", return_value=chunk),
        patch.object(
            deepep_hccl,
            "get_exec",
            return_value=SimpleNamespace(
                moe=SimpleNamespace(
                    moe_a2a_backend="deepep",
                    deepep_mode=mode,
                    ep_num_redundant_experts=redundant,
                )
            ),
        ),
        patch.object(
            deepep_hccl,
            "get_schedule",
            return_value=SimpleNamespace(
                max_prefill_tokens=max_prefill, chunked_prefill_size=chunk
            ),
        ),
        patch.object(
            deepep_hccl, "get_parallel", return_value=SimpleNamespace(moe_ep_size=8)
        ),
        patch.object(
            deepep_hccl,
            "model_config_of",
            return_value=SimpleNamespace(
                hf_text_config=SimpleNamespace(
                    hidden_size=hidden, num_experts_per_tok=topk, n_routed_experts=128
                )
            ),
        ),
    ):
        return deepep_hccl.get_deepep_hccl_buffer_size(None)


@pytest.mark.parametrize("mode", ["normal", "auto", "low_latency"])
def test_explicit_override_and_no_process_mutation(monkeypatch, mode):
    # 2 * (106 MiB + 8192 * 3 * 4096 * 8) + 20 MiB = 1768 MiB, aligned to 32 MiB.
    assert size(mode=mode) == (320 if mode == "low_latency" else 1792)
    assert "DEEPEP_HCCL_BUFFSIZE" not in os.environ
    for name in ("DEEPEP_HCCL_BUFFSIZE", "HCCL_BUFFSIZE"):
        with monkeypatch.context() as scoped:
            scoped.setenv(name, "256")
            assert size(mode=mode) is None


def test_low_latency_uses_dispatch_capacity_and_ignores_normal_streaming(monkeypatch):
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "invalid")
    monkeypatch.setenv("SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK", "256")
    # 128 physical experts and eight return rows need 576 MiB plus state.
    assert size(mode="low_latency", chunk=32768) == 608
    assert size(mode="low_latency", redundant=8) == 640
    monkeypatch.setenv("HCCL_INTRA_PCIE_ENABLE", "1")
    monkeypatch.setenv("HCCL_INTRA_ROCE_ENABLE", "0")
    assert size(mode="low_latency") == 1088


def test_auto_covers_larger_decode_window(monkeypatch):
    assert size(mode="auto", chunk=32) == 320
    monkeypatch.setenv("SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK", "0")
    with pytest.raises(ValueError, match="NUM_MAX_DISPATCH"):
        size(mode="auto")
    assert size(mode="normal", chunk=32) == 256


def test_token_bound_is_per_round_only_when_both_modes_stream(monkeypatch):
    # 32768 rows need 6376 MiB unstreamed. The documented bound, not the old
    # rows * 2 * hidden * topk estimate, decides the size.
    with pytest.raises(ValueError, match="6400 MiB"):
        size(chunk=32768)
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "8192")
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "4")
    # Streaming dispatch alone leaves the full prefill bound.
    with pytest.raises(ValueError, match="6400 MiB"):
        size(chunk=32768)
    monkeypatch.setenv("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", "0")
    with pytest.raises(ValueError, match="6400 MiB"):
        size(chunk=32768)
    monkeypatch.setenv("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", "1")
    assert size(chunk=32768) == 1792
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "4096")
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "8")
    assert size(chunk=32768) == 1024
    # A short prefill bound wins over a larger round.
    assert size(chunk=2048) == 640


def test_glm52_a3_geometry(monkeypatch):
    hidden, topk = 6144, 8
    with pytest.raises(ValueError, match="9472 MiB"):
        size(chunk=32768, hidden=hidden, topk=topk)
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "8192")
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "4")
    monkeypatch.setenv("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", "1")
    assert size(chunk=32768, hidden=hidden, topk=topk) == 2560


def test_streaming_configuration_validation(monkeypatch):
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "8192")
    with pytest.raises(ValueError, match="both"):
        size()
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "257")
    with pytest.raises(ValueError, match="Invalid DeepEP"):
        size()
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", "4")
    for tokens, rounds in (("31", "4"), ("8193", "4"), ("8192", "17"), ("4", "x")):
        with monkeypatch.context() as scoped:
            scoped.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", tokens)
            scoped.setenv("DEEPEP_NORMAL_LONG_SEQ_ROUND", rounds)
            with pytest.raises(ValueError, match="Invalid DeepEP"):
                size()
    # Rounds must cover the maximum prefill token bound.
    monkeypatch.setenv("DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS", "2048")
    with pytest.raises(ValueError, match="8192 tokens is below the 32768-token"):
        size(chunk=32768)
    assert size(chunk=8192) == 1792
    for combine in ("2", "-1", "true"):
        with monkeypatch.context() as scoped:
            scoped.setenv("DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ", combine)
            with pytest.raises(ValueError, match="0 or 1"):
                size()


def startup(autotune, backend="hccl"):
    """Run group startup and report what each step saw."""
    steps, visible, applied = [], {}, {}

    def seen(name):
        steps.append(name)
        visible[name] = (
            os.environ.get("DEEPEP_HCCL_BUFFSIZE"),
            os.environ.get("HCCL_BUFFSIZE"),
        )

    moe = SimpleNamespace(
        moe_a2a_backend="deepep",
        deepep_mode="normal",
        is_ep_joiner=False,
        is_ep_scale_joiner=False,
        is_ep_offset_joiner=False,
    )
    context = SimpleNamespace(moe=moe, comm=SimpleNamespace(enable_symm_mem=False))
    parallel_context = SimpleNamespace(
        tp_size=8,
        pp_size=1,
        tp_rank=0,
        pp_rank=0,
        ep_join_rank_offset=0,
        max_ep_size=None,
        elastic_ep_initial_size=None,
        dist_timeout=None,
        moe_ep_size=8,
    )
    model = SimpleNamespace(
        hf_text_config=SimpleNamespace(hidden_size=4096, num_experts_per_tok=8)
    )
    real_sizing = deepep_hccl.get_deepep_hccl_buffer_size

    def sizing(server_args):
        seen("calculate")
        return real_sizing(server_args)

    def record_model_parallel(**kwargs):
        seen("model_parallel")
        applied["model_parallel"] = kwargs["deepep_hccl_buffer_size"]

    if autotune:
        os.environ["SGLANG_NPU_AUTOTUNE_DEEPEP_HCCL"] = "1"
    with (
        patch.object(bootstrap, "get_parallel", return_value=parallel_context),
        patch.object(bootstrap, "get_exec", return_value=context),
        patch.object(
            bootstrap,
            "init_distributed_environment",
            side_effect=lambda **_: seen("world"),
        ),
        patch.object(
            bootstrap, "initialize_model_parallel", side_effect=record_model_parallel
        ),
        patch.object(
            bootstrap,
            "_tag_groups_for_flashinfer_allreduce_only",
            side_effect=lambda: seen("tag"),
        ),
        patch.object(
            bootstrap,
            "initialize_dp_attention",
            side_effect=lambda **_: seen("dp_attention"),
        ),
        patch.object(bootstrap, "is_npu", return_value=backend == "hccl"),
        patch.object(
            bootstrap, "register_sgl_tp_rank", side_effect=lambda _: seen("register")
        ),
        patch.object(deepep_hccl, "get_exec", return_value=SimpleNamespace(moe=moe)),
        patch.object(deepep_hccl, "get_parallel", return_value=parallel_context),
        patch.object(deepep_hccl, "max_prefill_buffer_tokens", return_value=8192),
        patch.object(deepep_hccl, "model_config_of", return_value=model),
        patch.object(deepep_hccl, "get_deepep_hccl_buffer_size", side_effect=sizing),
    ):
        bootstrap._init_parallel_groups(
            backend=backend, dist_init_method="env://", server_args=None, gpu_id=0
        )
    return steps, visible, applied


def test_group_startup_publishes_after_every_group():
    steps, visible, applied = startup(autotune=True)
    assert steps == [
        "calculate",
        "world",
        "model_parallel",
        "tag",
        "dp_attention",
        "register",
    ]
    # `moe_ep` gets the size through its options. No group, including WORLD,
    # sees the hint before every group exists. HCCL_BUFFSIZE is never written.
    assert set(visible.values()) == {(None, None)}
    assert applied == {"model_parallel": 1792}
    assert os.environ["DEEPEP_HCCL_BUFFSIZE"] == "1792"
    assert "HCCL_BUFFSIZE" not in os.environ


def test_group_startup_without_autotune_never_publishes():
    steps, visible, applied = startup(autotune=False)
    assert steps[0] == "world" and "calculate" not in steps
    assert set(visible.values()) == {(None, None)}
    assert applied == {"model_parallel": None}
    assert "DEEPEP_HCCL_BUFFSIZE" not in os.environ


def test_manual_overrides_win_and_are_never_rewritten():
    os.environ["DEEPEP_HCCL_BUFFSIZE"] = "2500"
    os.environ["HCCL_BUFFSIZE"] = "256"
    steps, visible, applied = startup(autotune=True)
    assert steps[0] == "calculate"
    # Every group, WORLD included, sees the user's explicit sizes unchanged.
    assert set(visible.values()) == {("2500", "256")}
    assert applied == {"model_parallel": None}
    assert os.environ["DEEPEP_HCCL_BUFFSIZE"] == "2500"
    assert os.environ["HCCL_BUFFSIZE"] == "256"


def test_non_hccl_backend_never_sizes_or_publishes():
    steps, visible, applied = startup(autotune=True, backend="gloo")
    assert steps == ["world", "model_parallel", "tag", "dp_attention"]
    assert set(visible.values()) == {(None, None)}
    assert applied == {"model_parallel": None}
    assert "DEEPEP_HCCL_BUFFSIZE" not in os.environ


def test_automatic_size_is_applied_to_the_requested_group_only(monkeypatch):
    torch_npu = ModuleType("torch_npu")
    torch_npu._C = SimpleNamespace(
        _distributed_c10d=SimpleNamespace(
            ProcessGroupHCCL=SimpleNamespace(Options=SimpleNamespace)
        )
    )
    with (
        patch.dict("sys.modules", {"torch_npu": torch_npu}),
        patch.object(parallel_state, "_is_npu", True),
    ):
        options = parallel_state.get_torch_distributed_pg_options(
            "moe_ep", hccl_buffer_size=1280
        )
        assert options.hccl_config["hccl_buffer_size"] == 1280
        assert parallel_state.get_torch_distributed_pg_options().hccl_config == {
            "hccl_buffer_size": 200
        }
        assert parallel_state.get_torch_distributed_pg_options("attn_tp") is None
        monkeypatch.setenv("HCCL_BUFFSIZE", "512")
        assert (
            parallel_state.get_torch_distributed_pg_options(
                "moe_ep", hccl_buffer_size=1280
            ).hccl_config["hccl_buffer_size"]
            == 512
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
