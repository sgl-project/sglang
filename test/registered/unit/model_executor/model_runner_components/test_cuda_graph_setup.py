import logging
import subprocess
import sys
from textwrap import dedent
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


def test_release_decode_runner_from_frozen_heap():
    script = dedent(
        """
        import gc
        import weakref
        from types import SimpleNamespace
        from unittest.mock import patch

        from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner.metadata_glue_graph import (
            MetadataGlueGraph,
        )
        from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend
        from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
            FullCudaGraphBackend,
        )
        from sglang.srt.runtime_context import get_resources

        class Resource:
            pass

        class Graph:
            def raw_cuda_graph(self):
                return 0

            def raw_cuda_graph_exec(self):
                return 0

            def reset(self):
                pass

        class Cycle:
            def __init__(self):
                self.ref = self

        def make_owner():
            runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
            backend = FullCudaGraphBackend.__new__(FullCudaGraphBackend)
            runner.backend = backend
            backend._cuda_graph_runner = runner
            backend._graphs = {"shape": Graph()}
            backend._outputs = {"shape": Resource()}
            backend._capture_inputs = {"shape": Resource()}
            backend._output_buffer = Resource()
            backend._pool = Resource()

            glue = MetadataGlueGraph("cuda")
            graph = Graph()
            metadata = Resource()
            metadata.page_table = Resource()
            glue._states["shape"] = {"graph": graph, "meta": [(None, metadata)]}
            runner._metadata_glue = glue
            refs = {
                "runner": weakref.ref(runner),
                "backend": weakref.ref(backend),
                "glue": weakref.ref(glue),
                "graph": weakref.ref(graph),
                "metadata": weakref.ref(metadata),
                "page_table": weakref.ref(metadata.page_table),
            }
            return SimpleNamespace(decode_cuda_graph_runner=runner), refs

        gc.enable()
        owner, refs = make_owner()
        unrelated = Cycle()
        unrelated_ref = weakref.ref(unrelated)
        gc.collect()
        gc.freeze()
        del unrelated

        platform = SimpleNamespace(synchronize=lambda: None)
        with (
            get_resources().override(
                graph_memory_pool=None,
                graph_memory_pool_holders=None,
                graph_pool_had_bcg_cleanup=False,
                graph_pool_borrow=None,
            ),
            patch.object(cuda_graph_setup, "current_platform", new=platform),
            patch.object(
                full_cuda_graph_backend, "sync_graph_pool_reader_events", new=lambda: None
            ),
        ):
            cuda_graph_setup.release_decode_cuda_graph(
                decode_runner=owner.decode_cuda_graph_runner, eager_runner=object()
            )
            owner.decode_cuda_graph_runner = None

        assert all(ref() is None for ref in refs.values()), refs
        gc.collect()
        assert unrelated_ref() is not None
        assert gc.isenabled()
        """
    )
    subprocess.run([sys.executable, "-c", script], check=True, timeout=60)


@pytest.mark.parametrize("disable_padding", [True, False])
def test_retired_decode_runner_falls_back_to_eager(monkeypatch, disable_padding):
    from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
    from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
        DecodeCudaGraphRunner,
    )
    from sglang.srt.model_executor.runner.shape_key import ShapeKey
    from sglang.srt.model_executor.runner_backend import full_cuda_graph_backend
    from sglang.srt.model_executor.runner_backend.full_cuda_graph_backend import (
        FullCudaGraphBackend,
    )

    class Graph:
        def raw_cuda_graph(self):
            return 0

        def raw_cuda_graph_exec(self):
            return 0

        def reset(self):
            pass

    def make_runner():
        runner = DecodeCudaGraphRunner.__new__(DecodeCudaGraphRunner)
        runner.model_runner = SimpleNamespace(
            model=SimpleNamespace(),
            spec_algorithm=SimpleNamespace(is_ngram=lambda: False),
        )
        runner.ragged_verify_mode = False
        runner.record_nolora_graph = False
        runner.require_mlp_tp_gather = False
        runner.require_mlp_sync = False
        runner.disable_padding = disable_padding
        runner.max_bs = 4
        runner.capture_bs = [2, 4]
        runner.attention_graph_variants = None
        runner._verify_logits_processor = None
        runner.is_encoder_decoder = False
        runner.enable_two_batch_overlap = False

        backend = FullCudaGraphBackend.__new__(FullCudaGraphBackend)
        backend._cuda_graph_runner = runner
        backend._graphs = {ShapeKey(2 if disable_padding else 4): Graph()}
        backend._outputs = {}
        backend._capture_inputs = {}
        backend._output_buffer = None
        backend._pool = None
        runner.backend = backend
        return runner

    monkeypatch.setattr(
        cuda_graph_setup, "current_platform", SimpleNamespace(synchronize=lambda: None)
    )
    monkeypatch.setattr(
        full_cuda_graph_backend, "sync_graph_pool_reader_events", lambda: None
    )
    forward_batch = SimpleNamespace(
        replace_embeds=None,
        spec_info=None,
        beam=None,
        batch_size=2 if disable_padding else 3,
    )
    active_owner = SimpleNamespace(decode_cuda_graph_runner=make_runner())
    saved_state = SimpleNamespace(
        decode_cuda_graph_runner=active_owner.decode_cuda_graph_runner
    )
    original_backend = active_owner.decode_cuda_graph_runner.backend
    assert active_owner.decode_cuda_graph_runner.can_run_graph(forward_batch)

    cuda_graph_setup.release_decode_cuda_graph(
        decode_runner=active_owner.decode_cuda_graph_runner, eager_runner=object()
    )
    active_owner.decode_cuda_graph_runner = None
    active_owner.decode_cuda_graph_runner = saved_state.decode_cuda_graph_runner
    saved_runner = active_owner.decode_cuda_graph_runner
    assert type(saved_runner) is DecodeCudaGraphRunner
    assert saved_runner.backend is original_backend
    assert original_backend._cuda_graph_runner is None
    assert not original_backend._graphs
    assert not saved_runner.can_run_graph(forward_batch)
    assert "can_run_graph" in saved_runner.__dict__
    fresh_runner = make_runner()
    assert "can_run_graph" not in fresh_runner.__dict__
    assert fresh_runner.can_run_graph.__func__ is DecodeCudaGraphRunner.can_run_graph
    assert fresh_runner.can_run_graph(forward_batch)

    cuda_graph_setup.release_decode_cuda_graph(
        decode_runner=saved_runner, eager_runner=object()
    )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
