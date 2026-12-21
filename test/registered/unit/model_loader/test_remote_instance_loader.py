"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from torch import nn

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.managers.scheduler_components.internal_state import (
    SchedulerInternalStateController,
)
from sglang.srt.model_executor.model_runner_components.weight_exporter import (
    WeightExporter,
)
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    NCCL_PARAM_NAMES_DIGEST_KEY,
    RemoteInstanceWeightLoaderBackend,
    compute_nccl_param_names_digest,
)
from sglang.srt.runtime_context import publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=6, suite="base-a-test-cpu")

EXTRA_CONFIG = {"enable_multithread_load": True, "num_threads": 64}

# ServerArgs forwards the backend as a plain str, so every case covers both that
# and the enum member; the loader's comparison holds only via the str mixin.
MODELEXPRESS_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.MODELEXPRESS,
    "modelexpress",
)
OTHER_BACKENDS = (
    RemoteInstanceWeightLoaderBackend.NCCL,
    "nccl",
    RemoteInstanceWeightLoaderBackend.TRANSFER_ENGINE,
    "transfer_engine",
)
ALL_BACKENDS = MODELEXPRESS_BACKENDS + OTHER_BACKENDS


def _load_config(backend, extra_config=None):
    return LoadConfig(
        load_format=LoadFormat.REMOTE_INSTANCE,
        model_loader_extra_config=extra_config or {},
        remote_instance_weight_loader_backend=backend,
    )


class TestRemoteInstanceModelLoaderExtraConfig(CustomTestCase):
    def test_modelexpress_backend_rejects_unknown_extra_config_key(self):
        for backend in MODELEXPRESS_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, {"num_thread": 64})
                    )

    def test_other_backends_reject_extra_config(self):
        for backend in OTHER_BACKENDS:
            with self.subTest(backend=backend):
                with self.assertRaises(ValueError):
                    loader_mod.RemoteInstanceModelLoader(
                        _load_config(backend, EXTRA_CONFIG)
                    )


class _StopAtBuildGroup(Exception):
    pass


class _DummyVLM(nn.Module):
    vision_weight_prefixes = ("visual.",)

    def __init__(self, *, skip_vision: bool = False, attn_attr: str = "qkv"):
        super().__init__()
        layer = nn.Module()
        layer.attn = nn.Module()
        setattr(layer.attn, attn_attr, nn.Linear(4, 4, bias=True))
        self.llm = nn.Module()
        self.llm.layers = nn.ModuleList([layer])
        if not skip_vision:
            self.visual = nn.Linear(4, 4, bias=False)
        if attn_attr == "kvqr":
            self.post_remote_instance_nccl_recv_tensor = lambda *_: None


class TestRemoteInstanceNcclParamDigestGuard(CustomTestCase):
    def tearDown(self):
        reset_context()
        super().tearDown()

    def _run_precheck(
        self,
        client_model: nn.Module,
        server_info_payload: dict,
        *,
        status_code: int = 200,
    ) -> list[str]:
        events: list[str] = []
        loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend=RemoteInstanceWeightLoaderBackend.NCCL,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=[29500],
                tp_rank=0,
            )
        )

        def _stop(**_):
            events.append("build_group")
            raise _StopAtBuildGroup

        fake_client = SimpleNamespace(build_group=_stop)
        fake_resp = SimpleNamespace(
            status_code=status_code, json=lambda: server_info_payload
        )
        with (
            patch(
                "sglang.srt.model_loader.remote_instance_weight_loader_utils.requests.get",
                return_value=fake_resp,
            ),
            patch.object(
                loader_mod,
                "trigger_init_weights_send_group_for_remote_instance_request",
                side_effect=lambda *_: events.append("init_send_group"),
            ),
        ):
            try:
                loader.load_model_from_remote_instance_by_nccl(
                    client_model,
                    fake_client,
                    SimpleNamespace(dtype=torch.float32, is_lm_only=False),
                    SimpleNamespace(gpu_id=0),
                )
            except _StopAtBuildGroup:
                pass
            except Exception:
                self.assertEqual(events, [])
                raise
        return events

    def test_nccl_param_digest_matrix_before_build_group(self):
        key = NCCL_PARAM_NAMES_DIGEST_KEY
        full_d = compute_nccl_param_names_digest(_DummyVLM(skip_vision=False))
        skip_d = compute_nccl_param_names_digest(_DummyVLM(skip_vision=True))
        qkvr_full = compute_nccl_param_names_digest(
            _DummyVLM(skip_vision=False, attn_attr="qkvr")
        )
        kvqr_skip = compute_nccl_param_names_digest(
            _DummyVLM(skip_vision=True, attn_attr="kvqr")
        )

        def check(mode, skip_vision, state, ok, *, pp=1, attn="qkv", status=200):
            reset_context()
            publish(
                ServerArgs(model_path="dummy", disaggregation_mode=mode, pp_size=pp),
                role="test",
            )
            model = _DummyVLM(skip_vision=skip_vision, attn_attr=attn)
            payload = {"internal_states": [state]}
            if ok:
                self.assertIn(
                    "build_group",
                    self._run_precheck(model, payload, status_code=status),
                )
            else:
                with self.assertRaises(RuntimeError):
                    self._run_precheck(model, payload, status_code=status)

        check("decode", True, {}, False)
        check("decode", True, {key: full_d}, False)
        check("prefill", False, {key: skip_d}, False)
        check("prefill", False, {}, False, status=401)
        check("prefill", False, {key: full_d}, False, pp=2)
        check("prefill", False, {"pp_size": 2, key: full_d}, False)
        check("prefill", False, {key: kvqr_skip}, False, attn="kvqr")
        check("decode", True, {key: skip_d}, True)
        check("prefill", False, {}, True)
        check("prefill", False, {key: qkvr_full}, True, attn="kvqr")

    def test_exporter_caches_digest_and_internal_state_publishes_it(self):
        model = _DummyVLM(skip_vision=True)
        exporter = WeightExporter(
            tp_rank=0,
            tp_size=1,
            gpu_id=0,
            get_model_path=lambda: "",
            get_model=lambda: model,
        )
        with patch(
            "sglang.srt.model_executor.model_runner_components.weight_exporter.compute_nccl_param_names_digest",
            wraps=compute_nccl_param_names_digest,
        ) as spy:
            d1 = exporter.nccl_param_names_digest()
            self.assertEqual(d1, exporter.nccl_param_names_digest())
            self.assertEqual(spy.call_count, 1)

        state = {}
        SchedulerInternalStateController(
            scheduler=SimpleNamespace(
                tp_worker=SimpleNamespace(
                    nccl_param_names_digest=exporter.nccl_param_names_digest
                )
            ),
            record_step_time=False,
        )._add_weight_export(state)
        self.assertEqual(state[NCCL_PARAM_NAMES_DIGEST_KEY], d1)


if __name__ == "__main__":
    unittest.main()
