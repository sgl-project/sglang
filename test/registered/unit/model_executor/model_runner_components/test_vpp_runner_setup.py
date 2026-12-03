from contextlib import nullcontext
from types import SimpleNamespace

import pytest
import torch

from sglang.srt.model_executor.model_runner_components import cuda_graph_setup
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def test_vpp_startup_keeps_workspaces_without_whole_model_warmup(monkeypatch):
    """A VPP model refuses forward(); startup must still prepare TP resources."""
    from sglang.srt.distributed.vpp_layout import VPPLayout
    from sglang.srt.model_executor import graph_shared_output
    from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
    from sglang.srt.model_executor.runner import base_runner
    from sglang.srt.model_executor.runner.vpp_runner import VPPStageRunner

    prepared = []
    mr = SimpleNamespace(
        device="cpu",
        dtype=torch.bfloat16,
        is_draft_worker=False,
        canary_manager=None,
        model=SimpleNamespace(
            vpp_layout=VPPLayout(12, 2),
            shared_experts_config=None,
            forward=lambda *a, **kw: pytest.fail(
                "whole-model forward during VPP startup"
            ),
            prepare_before_cuda_graph_capture=lambda runner: prepared.append("model"),
        ),
    )
    parallel = SimpleNamespace(
        num_dp_ranks=1,
        pp_size=2,
        attn_tp_size=1,
    )
    disabled = SimpleNamespace(backend="disabled")
    execution = SimpleNamespace(
        moe=SimpleNamespace(is_ep_scale_joiner=False),
        graph=SimpleNamespace(
            cuda_graph_config=SimpleNamespace(prefill=disabled, decode=disabled)
        ),
    )
    monkeypatch.setattr(cuda_graph_setup, "get_exec", lambda: execution)
    monkeypatch.setattr(graph_shared_output, "get_exec", lambda: execution)
    monkeypatch.setattr(base_runner, "get_exec", lambda: execution)
    monkeypatch.setattr(base_runner, "get_parallel", lambda: parallel)
    monkeypatch.setattr(
        base_runner,
        "get_server_return_hidden_states_mode",
        lambda: CaptureHiddenMode.NULL,
    )
    monkeypatch.setattr(base_runner, "TboCudaGraphRunnerPlugin", lambda: None)
    monkeypatch.setattr(
        base_runner,
        "get_model",
        lambda: SimpleNamespace(override=lambda **kw: nullcontext()),
    )
    for name, label in (
        ("_pre_initialize_flashinfer_allreduce_workspace", "allreduce"),
        ("_pre_initialize_fi_a2a_workspace", "a2a"),
        ("_pre_initialize_dcp_push_combine", "dcp"),
        ("_pre_initialize_pcie_ipc_workspace", "pcie"),
        ("_finalize_symm_workspaces", "symmetric"),
    ):
        monkeypatch.setattr(
            base_runner.BaseRunner,
            name,
            lambda self, label=label: prepared.append(label),
        )
    monkeypatch.setattr(
        base_runner, "prepare_megakernel", lambda runner: prepared.append("plugin")
    )
    monkeypatch.setattr(
        cuda_graph_setup, "refresh_deep_gemm_layout_memory_budget", lambda runner: None
    )
    monkeypatch.setattr(
        cuda_graph_setup, "finalize_cuda_graph_capture", lambda runner: None
    )
    monkeypatch.setattr(
        cuda_graph_setup,
        "EagerRunner",
        lambda *a, **kw: pytest.fail("shared eager inputs allocated"),
    )
    capture = cuda_graph_setup.capture_cuda_graphs(model_runner=mr)
    assert isinstance(capture.eager_runner, VPPStageRunner)
    assert prepared == [
        "allreduce",
        "a2a",
        "dcp",
        "pcie",
        "model",
        "plugin",
        "symmetric",
    ]
    assert capture.prefill.runner is None and capture.decode.runner is None
    assert set(capture.memory_usage.values()) == {0}
    batch = object()
    assert capture.eager_runner.load_batch(batch) is batch
    with pytest.raises(ValueError, match="explicit vpp_stage_id"):
        capture.eager_runner.execute(batch)


def test_nonuniform_layout_flows_from_loader_through_all_runner_stages(monkeypatch):
    """Exercise the loader, runner dispatch and worker sampling on a CPU model."""
    from sglang.srt.distributed.vpp_layout import VPPLayout
    from sglang.srt.managers.tp_worker import TpModelWorker
    from sglang.srt.model_executor.forward_batch_info import PPProxyTensors
    from sglang.srt.model_executor.forward_mode import ForwardMode
    from sglang.srt.model_executor.model_runner import ModelRunner
    from sglang.srt.model_executor.runner.vpp_runner import VPPStageRunner
    from sglang.srt.model_loader import loader
    from sglang.srt.runtime_context import get_context, get_parallel

    config = SimpleNamespace(
        hf_config=SimpleNamespace(
            architectures=["DeepseekV4ForCausalLM"], model_type="deepseek_v4"
        ),
        num_hidden_layers=8,
        is_generation=True,
        is_multimodal=False,
    )
    calls, samples = [], []

    class Model:
        def __init__(self, *, config, quant_config, vpp_layout):
            self.vpp_layout = vpp_layout
            self.vpp_stages = vpp_layout.stages_for_rank(get_parallel().pp_rank)
            self.shared_experts_config = None

        def forward_vpp_stage(self, stage_id, input_ids, positions, batch, **kwargs):
            calls.append(stage_id)
            proxy = kwargs["pp_proxy_tensors"]
            value = input_ids.float() if proxy is None else proxy["hidden_states"]
            for layer in self.vpp_layout.stage(stage_id).layer_ids:
                value = value + layer + 1
            if stage_id == 3:
                return SimpleNamespace(next_token_logits=value)
            return PPProxyTensors({"hidden_states": value})

    monkeypatch.setattr(loader, "get_model_architecture", lambda cfg: (Model, None))
    monkeypatch.setattr(loader, "resolve_shared_experts_config", lambda *args: None)
    monkeypatch.setattr(loader, "check_stage_producers", lambda model: None)
    batch = SimpleNamespace(
        input_ids=torch.tensor([1, 2]),
        positions=torch.tensor([0, 1]),
        forward_mode=ForwardMode.EXTEND,
        global_num_tokens_cpu=None,
        moe_num_token_non_padded=None,
        moe_dp_real_rows=None,
        input_embeds=None,
        replace_embeds=None,
        apply_deprecated_skip_attn_backend_init=lambda value: None,
        is_prefill_only=False,
    )
    with (
        get_context().override_server_args(),
        get_parallel().override(
            pp_size=2,
            pp_virtual_stages=2,
            pp_vpp_layer_partition=[1, 2, 2, 3],
        ),
    ):
        workers = []
        for rank in (0, 1):
            with get_parallel().override(pp_rank=rank):
                model = loader._initialize_model(
                    config, SimpleNamespace(draft_model_idx=None)
                )
            assert model.vpp_layout == VPPLayout(8, 2, partition=(1, 2, 2, 3))
            mr = object.__new__(ModelRunner)
            mr.__dict__.update(
                model=model,
                attn_backend=SimpleNamespace(init_forward_metadata=lambda batch: None),
                device_timer=None,
            )
            runner = object.__new__(VPPStageRunner)
            runner.model_runner = mr
            mr.eager_runner = runner

            def forward(batch, *, pp_proxy_tensors, vpp_stage_id, mr=mr):
                output = ModelRunner._forward_raw(
                    mr, batch, pp_proxy_tensors, vpp_stage_id=vpp_stage_id
                )
                output.expert_distribution_metrics = None
                output.routed_experts_output = None
                output.indexer_topk_output = None
                output.kv_weight_version_record = None
                return output

            worker = object.__new__(TpModelWorker)
            worker.__dict__.update(
                pp_group=SimpleNamespace(is_last_rank=rank == 1),
                is_dllm=lambda: False,
                sampling_barrier=None,
                _delays_sample=lambda batch: True,
                _maybe_finalize_elastic_cuda_graph_scale=lambda: None,
                _model_runner=SimpleNamespace(
                    model=model,
                    forward=forward,
                    sample=lambda logits, batch: (
                        samples.append(logits.next_token_logits.clone())
                        or torch.tensor([0, 0])
                    ),
                ),
            )
            workers.append(worker)
        proxy = None
        for stage_id in range(4):
            result = workers[stage_id % 2].forward_batch_generation(
                None,
                forward_batch=batch,
                pp_proxy_tensors=proxy,
                vpp_stage_id=stage_id,
            )
            proxy = result.pp_hidden_states_proxy_tensors
            assert len(samples) == int(stage_id == 3)
        assert calls == [0, 1, 2, 3]
        torch.testing.assert_close(samples[0], torch.tensor([37.0, 38.0]))


def test_scheduler_dispatch_selects_model_owned_vpp_entry():
    from sglang.srt.managers.scheduler import _dispatch_event_loop_once

    selected = []
    scheduler = SimpleNamespace(
        tp_worker=SimpleNamespace(
            model_runner=SimpleNamespace(model=SimpleNamespace(vpp_layout=object()))
        ),
        event_loop_vpp=lambda: selected.append("vpp"),
    )
    _dispatch_event_loop_once(scheduler)
    assert selected == ["vpp"]
