import logging
import sys
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from sglang.srt.model_executor.cpu_graph_runner import CPUGraphRunner
from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.srt.model_executor.model_runner_components.cuda_graph_setup import (
    has_standard_gqa_for_all_local_layers,
    index_attention_layers_by_global_id,
    release_graph_runners,
)
from sglang.srt.model_executor.runner import (
    DecodeCudaGraphRunner,
    EagerRunner,
    PrefillCudaGraphRunner,
)
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=2, suite="base-a-test-cpu")


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("gathered_buffer_required", [False, True])
@pytest.mark.parametrize(
    "cp_size,dispatch,overrides,model_overrides,expected",
    [
        (1, False, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (8, False, {}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (4, True, {}, {}, {1: [4, 8], 6: [2, 4, 8]}),
        (8, True, {"enable_lora": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_layernorm_sp": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {"enable_quant_communications": True}, {}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"q_lora_rank": None}, {1: [8], 6: [4, 8]}),
        (8, True, {}, {"index_topk": None}, {1: [8], 6: [4, 8]}),
    ],
)
def test_cp_decode_dispatch_capture_buckets(
    width,
    gathered_buffer_required,
    cp_size,
    dispatch,
    overrides,
    model_overrides,
    expected,
):
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    hf_config = SimpleNamespace(
        **{
            "architectures": ["GlmMoeDsaForCausalLM"],
            "index_topk": 2048,
            "q_lora_rank": 2048,
            **model_overrides,
        }
    )
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        req_to_token_pool=SimpleNamespace(size=8),
        server_args=SimpleNamespace(dllm_algorithm=None),
    )
    with get_context().override_server_args(
        tp_size=8,
        attn_cp_size=cp_size,
        enable_prefill_cp=cp_size > 1,
        cp_decode_attn_mode="tp" if dispatch else None,
        cp_strategy="interleave",
        device="cuda",
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 2, 4, 8])
        ),
        **overrides,
    ):
        capture_bs, compile_bs = get_batch_sizes_to_capture(
            model_runner, width, gathered_buffer_required=gathered_buffer_required
        )
        # A gather has its own row-alignment contract. Dispatch must not
        # relax it, even when attention alone could run an unpadded graph.
        assert capture_bs == (
            {1: [8], 6: [4, 8]}[width] if gathered_buffer_required else expected[width]
        )
        assert compile_bs == []
        # Only the decode bucket builder opts out. Other users, including
        # startup capacity alignment, retain the original CP requirement.
        assert (
            get_cuda_graph_batch_size_alignment(gathered_buffer_required=False)
            == cp_size
        )


@pytest.mark.parametrize("width", [1, 6])
@pytest.mark.parametrize("gathered_buffer_required", [None, False, True])
@pytest.mark.parametrize(
    "arch,cp_size,mode,overrides,expected",
    [
        # V4 CP sets moe_dense_tp_size=1, so its decode runners report a
        # gathered buffer; with the dispatch active that gather spans one rank.
        ("DeepseekV4ForCausalLM", 8, "tp", {}, {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]}),
        (
            "DeepseekV4ForCausalLMDSpark",
            8,
            "tp",
            {},
            {1: [1, 2, 4, 8], 6: [1, 2, 4, 8]},
        ),
        ("DeepseekV4ForCausalLM", 8, None, {}, {1: [8], 6: [4, 8]}),
        ("DeepseekV4ForCausalLM", 8, "dp", {}, {1: [8], 6: [4, 8]}),
        # The dispatch needs attn_cp_size == tp_size; at CP4 attention TP is 2,
        # so a gathered buffer keeps its attn_tp_size * cp_size alignment.
        ("DeepseekV4ForCausalLM", 4, "tp", {}, {1: [4, 8], 6: [2, 4, 8]}),
        ("DeepseekV4ForCausalLM", 8, "tp", {"enable_lora": True}, {1: [8], 6: [4, 8]}),
        (
            "DeepseekV4ForCausalLM",
            8,
            "tp",
            {"enable_layernorm_sp": True},
            {1: [8], 6: [4, 8]},
        ),
    ],
)
def test_cp_decode_dispatch_capture_buckets_deepseek_v4(
    width, gathered_buffer_required, arch, cp_size, mode, overrides, expected
):
    from sglang.srt.layers.dp_attention import get_cuda_graph_batch_size_alignment
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        get_batch_sizes_to_capture,
    )
    from sglang.srt.runtime_context import get_context

    # DeepSeek-V4.1 has neither q_lora_rank nor a DSA indexer config.
    hf_config = SimpleNamespace(
        architectures=[arch], model_type="deepseek_v41", q_lora_rank=None
    )
    model_runner = SimpleNamespace(
        model_config=SimpleNamespace(hf_config=hf_config),
        req_to_token_pool=SimpleNamespace(size=8),
        server_args=SimpleNamespace(dllm_algorithm=None),
    )
    with get_context().override_server_args(
        tp_size=8,
        attn_cp_size=cp_size,
        enable_prefill_cp=True,
        cp_decode_attn_mode=mode,
        cp_strategy="interleave",
        moe_dense_tp_size=1,
        device="cuda",
        enable_torch_compile=False,
        enable_two_batch_overlap=False,
        cuda_graph_config=SimpleNamespace(
            decode=SimpleNamespace(backend="default", bs=[1, 2, 4, 8])
        ),
        **overrides,
    ):
        capture_bs, compile_bs = get_batch_sizes_to_capture(
            model_runner, width, gathered_buffer_required=gathered_buffer_required
        )
        if cp_size != 8 and gathered_buffer_required is not False:
            # Outside the dispatch the gather contract is unchanged; None
            # resolves to required here (moe_dense_tp_size=1).
            expected = {1: [8], 6: [4, 8]}
        assert capture_bs == expected[width]
        assert compile_bs == []
        # Other users of the alignment keep the CP requirement.
        assert (
            get_cuda_graph_batch_size_alignment(gathered_buffer_required=False)
            == cp_size
        )


def test_standard_gqa_gate_uses_pipeline_local_layer_range():
    # PP rank owns layers [23, 46), while the full model has 92 layers.
    assert has_standard_gqa_for_all_local_layers(
        attention_layer_count=23, start_layer=23, end_layer=46
    )
    assert not has_standard_gqa_for_all_local_layers(
        attention_layer_count=22, start_layer=23, end_layer=46
    )


def test_pipeline_attention_metadata_is_indexed_by_global_layer_id():
    layer23 = SimpleNamespace(layer_id=23)
    layer24 = SimpleNamespace(layer_id=24)
    companion24 = object()

    attention, companions = index_attention_layers_by_global_id(
        [layer23, layer24], [None, companion24]
    )

    assert len(attention) == 25
    assert all(layer is None for layer in attention[:23])
    assert attention[23] is layer23
    assert attention[24] is layer24
    assert companions[23] is None
    assert companions[24] is companion24


def test_reuse_tables_pass_through_but_distinct_duplicates_raise():
    looped = SimpleNamespace(layer_id=1)
    companion = object()
    attention_in = [SimpleNamespace(layer_id=0), looped, looped]
    companions_in = [None, companion, companion]

    attention, companions = index_attention_layers_by_global_id(
        attention_in, companions_in
    )

    assert attention is attention_in
    assert companions is companions_in

    with pytest.raises(ValueError, match="duplicate attention layer_id: 2"):
        index_attention_layers_by_global_id(
            [SimpleNamespace(layer_id=2), SimpleNamespace(layer_id=2)], [None, None]
        )


def test_shared_kv_layers_keep_distinct_graph_entries():
    from sglang.srt.layers.radix_attention import RadixAttention

    owner = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    shared = RadixAttention(4, 16, 1.0, 2, layer_id=0, graph_layer_id=1)
    attention, companions = index_attention_layers_by_global_id(
        [owner, shared], [None, None]
    )
    assert attention == [owner, shared]
    assert companions == [None, None]
    assert shared.layer_id == owner.layer_id == 0

    duplicate = RadixAttention(4, 16, 1.0, 2, layer_id=0)
    with pytest.raises(ValueError, match="duplicate attention layer_id: 0"):
        index_attention_layers_by_global_id([owner, duplicate], [None, None])


def test_release_graph_runners_frees_only_graph_runners(monkeypatch, caplog):
    """Eager and CPU runners have no graph backend, each runner is freed once,
    and with nothing to free the device is left alone (shutdown calls this on
    every platform). Anything that is not a runner is reported: its graphs,
    if any, cannot be freed here."""
    events = []
    monkeypatch.setattr(
        cuda_graph_setup,
        "current_platform",
        SimpleNamespace(synchronize=lambda: events.append("synchronize")),
    )

    def graph_runner(runner_cls, name):
        return MagicMock(
            spec=runner_cls,
            backend=SimpleNamespace(cleanup=lambda: events.append(f"cleanup {name}")),
        )

    decode = graph_runner(DecodeCudaGraphRunner, "decode")
    released = release_graph_runners(
        runners=(
            graph_runner(PrefillCudaGraphRunner, "prefill"),
            None,
            decode,
            # A runner listed twice (an active adaptive state's) is freed once.
            decode,
        )
    )
    assert released == 2
    assert events == [
        "synchronize",
        "cleanup prefill",
        "cleanup decode",
        "synchronize",
    ]

    events.clear()
    with caplog.at_level(logging.WARNING, logger=cuda_graph_setup.logger.name):
        released = release_graph_runners(
            runners=(MagicMock(spec=EagerRunner), MagicMock(spec=CPUGraphRunner), None)
        )
        assert caplog.records == []
        released += release_graph_runners(runners=(SimpleNamespace(runners=[]),))
    assert released == 0
    assert events == []
    assert [r.getMessage() for r in caplog.records] == [
        "Not releasing graphs held by SimpleNamespace: not a graph runner"
    ]


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
