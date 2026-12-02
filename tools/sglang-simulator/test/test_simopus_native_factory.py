"""Public SDK factory wiring; source/cost and progress controls remain separate."""

import hashlib
import json
from types import SimpleNamespace as NS

import pytest
from sglang_simulator.time_predictor.base import PredictorError
from sglang_simulator.time_predictor.simopus_dspark import SimOpusDSparkTimePredictor
from test_native_public_sdk import public_adapter as public_adapter


def inputs(tmp_path):
    return dict(
        model=NS(vocab_size=999),
        hw=NS(name="mi355x"),
        config=NS(
            tp_size=2,
            dp_size=1,
            pp_size=1,
            ep_size=1,
            cp_size=1,
            backend_name="sglang",
            backend_version="0.5.22",
        ),
        model_id="deepseek-ai/DeepSeek-V4.1-Flash",
        model_revision="a" * 40,
        provider_revision="b" * 40,
        system="mi355x",
        systems_root=str(tmp_path),
        native_capture_profile={},
        progress_kind="empirical",
        progress_artifact={},
    )


@pytest.mark.parametrize(
    "changes,code",
    [
        ({"model_id": "other"}, "unsupported_model"),
        ({"provider_revision": "main"}, "provider_initialization_failed"),
        ({"model_revision": "main"}, "provider_initialization_failed"),
        ({"database_mode": "SOL"}, "provider_initialization_failed"),
        ({"database_mode": "HYBRID"}, "provider_initialization_failed"),
        ({"progress_kind": "implicit"}, "provider_initialization_failed"),
        ({"given_acceptance": {}}, "provider_initialization_failed"),
        ({"model_seed": 1}, "provider_initialization_failed"),
        ({"output_token_id": True}, "provider_initialization_failed"),
    ],
)
def test_invalid_factory_inputs_refuse_before_loading_assets(tmp_path, changes, code):
    args = inputs(tmp_path)
    args.update(changes)
    with pytest.raises(PredictorError) as error:
        SimOpusDSparkTimePredictor(**args)
    assert error.value.code == code


@pytest.mark.parametrize("cpu_detail", ["on", "off"])
def test_factory_loads_real_native_assets_and_public_umd(
    public_adapter, tmp_path, monkeypatch, cpu_detail
):
    import simopus
    from sglang_simulator.time_predictor import (
        dspark_progress,
        simopus_dspark,
    )
    from simopus import sdk

    adapter, database, options = public_adapter
    if cpu_detail == "off":
        monkeypatch.setenv("SGLANG_SIMULATOR_EVIDENCE_LEVEL", "metrics")
        monkeypatch.setenv("SGLANG_SIMULATOR_METRICS_CPU_DETAIL", "off")
    args = inputs(tmp_path)
    args["config"].tp_size = adapter.native_source_policy.tp_size
    args["provider_revision"] = simopus.__revision__
    args["model_revision"] = "main"
    # An exact pin is still required; the packaged model resource accepts its
    # declared checkpoint rather than arbitrary main for actual initialization.
    MODEL_REVISION = "5254448103b6254fc646dacbca1cbbf20e9216c1"

    args["model_revision"] = MODEL_REVISION
    raw = json.dumps(options["execution_profile"].to_dict()).encode()
    capture = tmp_path / "capture.json"
    capture.write_bytes(raw)
    progress = tmp_path / "progress.json"
    progress.write_text("{}")
    args.update(
        native_capture_profile=dict(
            path=str(capture), sha256=hashlib.sha256(raw).hexdigest()
        ),
        native_source_binding=options["source_binding"],
        progress_artifact=dict(
            path=str(progress), sha256=hashlib.sha256(b"{}").hexdigest()
        ),
    )
    monkeypatch.setattr(sdk, "PerfDB", lambda *a, **k: database, raising=False)
    monkeypatch.setattr(
        simopus_dspark,
        "_bind_local_model_config",
        lambda *a, **k: {"scope": "checkpoint binding independently tested"},
    )
    monkeypatch.setattr(simopus_dspark, "_geometry", lambda *a: None)
    monkeypatch.setattr(
        dspark_progress,
        "EmpiricalDSparkProgress",
        lambda *a, **k: NS(
            topology=(2, 1, 1), model_ref="explicit CPU progress double"
        ),
    )
    if args["config"].tp_size == 4:
        with pytest.raises(PredictorError, match="natural TP2"):
            SimOpusDSparkTimePredictor(**args)
        return
    load_assets = sdk.load_native_segment_assets
    asset_loads = []

    def load_once(*args, **kwargs):
        if asset_loads:
            raise FileExistsError("synthetic exclusive initialization receipt exists")
        assets = load_assets(*args, **kwargs)
        asset_loads.append(assets)
        return assets

    monkeypatch.setattr(sdk, "load_native_segment_assets", load_once)
    result = SimOpusDSparkTimePredictor(**args)
    assert len(asset_loads) == 1
    costs = result.dspark_runtime.session.cost_model
    assert costs.assets is asset_loads[0]
    assert costs.model.native_segment_assets is costs.assets
    assert result.dspark_runtime._draft_buffer_capacity == 0
    assert result.get_metrics()["simopus"]["committed_steps"] == 0
    assert result.dspark_runtime.reference_driver is not None
    if cpu_detail == "off":
        assert (
            result.dspark_runtime.session.cost_model.get_cost_metrics()[
                "evaluated_evidence"
            ]["full_native_cost_ledger_available"]
            is False
        )
    with pytest.raises(PredictorError, match="worker stage"):
        result.predict_infer_time(None)
    result.reset_metrics()
    assert result.dspark_runtime._forward_id == 0


def test_native_config_rejects_excluded_warm_and_joint_routes(monkeypatch):
    from sglang_simulator.simulation.manager.config import ConfigManager

    for field in (
        "native_initial_draft_buffer",
        "native_joint_source_binding",
        "proposal_profile_id",
        "cost_mode",
    ):
        monkeypatch.setattr(
            ConfigManager,
            "_raw_config",
            dict(
                predictor=dict(name="simopus", native_capture_profile={}, **{field: {}})
            ),
        )
        with pytest.raises(ValueError, match="unknown native SimOpus"):
            ConfigManager.get_inference_time_predictor(None, None, None)


@pytest.mark.parametrize("root", ["relative/source", "opaque-native-binding"])
def test_native_config_delegates_source_binding_to_sdk(monkeypatch, tmp_path, root):
    from sglang_simulator.simulation.manager.config import ConfigManager
    from sglang_simulator.simulation.manager.env import Envs
    from sglang_simulator.time_predictor import simopus_dspark, simopus_sdk

    binding = {"root": root, "profile": {"sha256": "a" * 64}}
    calls = []
    resolved = {"root": "SDK-resolved opaque identity"}

    def resolve(value, **kwargs):
        calls.append((value, kwargs))
        return resolved

    monkeypatch.setattr(
        simopus_sdk,
        "load_sdk",
        lambda: (None, NS(resolve_native_source_binding=resolve)),
    )
    monkeypatch.setattr(Envs, "config_path", lambda: str(tmp_path / "case.json"))
    monkeypatch.setattr(
        ConfigManager,
        "_raw_config",
        {
            "predictor": {
                "name": "simopus",
                "native_capture_profile": {},
                "native_source_binding": binding,
            }
        },
    )
    monkeypatch.setattr(
        simopus_dspark, "SimOpusDSparkTimePredictor", lambda *a, **kw: kw
    )
    result = ConfigManager.get_inference_time_predictor(None, None, None)
    assert result["native_source_binding"] is resolved
    assert calls == [(binding, {"base_dir": tmp_path})]


def native_config(monkeypatch, **fields):
    from sglang_simulator.simulation.manager.config import ConfigManager

    monkeypatch.setattr(
        ConfigManager,
        "_raw_config",
        {"predictor": {"name": "simopus", "native_capture_profile": {}, **fields}},
    )
    return ConfigManager


def test_native_config_hands_the_way_prompts_arrive_to_the_provider(monkeypatch):
    from sglang_simulator.time_predictor import simopus_dspark

    config = native_config(monkeypatch, prompt_kernel_source="sglang_generate")
    monkeypatch.setattr(
        simopus_dspark, "SimOpusDSparkTimePredictor", lambda *a, **kw: kw
    )
    result = config.get_inference_time_predictor(None, None, None)
    assert result["prompt_kernel_source"] == "sglang_generate"


def test_native_config_refuses_an_unknown_way_prompts_arrive(monkeypatch):
    config = native_config(monkeypatch, prompt_kernel_source="sglang_text")
    with pytest.raises(ValueError, match="prompt_kernel_source"):
        config.get_inference_time_predictor(None, None, None)


def prompt_predictor(monkeypatch, prompt_kernel_source, server_prompt):
    """The provider of a run as far as its prompt time reads it."""
    from sglang_simulator.time_predictor import simopus_sdk

    monkeypatch.setattr(
        simopus_sdk, "load_sdk", lambda: (None, NS(ServerPrompt=server_prompt))
    )
    predictor = SimOpusDSparkTimePredictor.__new__(SimOpusDSparkTimePredictor)
    predictor._prompt_kernel_source = prompt_kernel_source
    predictor._database = "the PerfDB of the run"
    predictor._identity = {"model_id": "deepseek-ai/DeepSeek-V4.1-Flash"}
    return predictor


def test_prompt_time_is_the_stored_cost_of_the_way_the_run_sends_prompts(monkeypatch):
    calls = []

    class ServerPrompt:
        def __init__(self, name, **key):
            calls.append((name, key))

        def query(self, database):
            calls.append(database)
            return 3.5

    predictor = prompt_predictor(monkeypatch, "sglang_chat", ServerPrompt)
    assert predictor.predict_prompt_ms(2, 4096) == 3.5
    assert calls == [
        (
            "prompt",
            dict(
                model_path="deepseek-ai/DeepSeek-V4.1-Flash",
                kernel_source="sglang_chat",
                batch_size=2,
                seq_len=4096,
            ),
        ),
        "the PerfDB of the run",
    ]


def test_run_that_does_not_say_how_prompts_arrive_holds_no_request(monkeypatch):
    def unexpected(*args, **kwargs):
        raise AssertionError("a run without the key reads no prompt cost")

    predictor = prompt_predictor(monkeypatch, None, unexpected)
    assert predictor.predict_prompt_ms(2, 4096) == 0.0


def test_missing_prompt_rows_fail_the_prediction(monkeypatch):
    class Missing(RuntimeError):
        code = "perf_data_not_available"

    class ServerPrompt:
        def __init__(self, name, **key):
            pass

        def query(self, database):
            raise Missing("no prompt reached it as sglang_chat")

    predictor = prompt_predictor(monkeypatch, "sglang_chat", ServerPrompt)
    with pytest.raises(PredictorError) as error:
        predictor.predict_prompt_ms(2, 4096)
    assert error.value.code == "perf_data_not_available"
