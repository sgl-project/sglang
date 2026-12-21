"""Unit tests for RemoteInstanceModelLoader construction - no server, no weights."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

import requests
import torch
from torch import nn

import sglang.srt.model_loader.loader as loader_mod
from sglang.srt.configs.load_config import LoadConfig, LoadFormat
from sglang.srt.managers.scheduler_components.weight_updater import (
    _merge_checksum_payloads,
)
from sglang.srt.model_executor.weight_checker import WeightChecker
from sglang.srt.model_loader.remote_instance_weight_loader_utils import (
    NCCL_PARAM_NAMES_DIGEST_KEY,
    RemoteInstanceWeightLoaderBackend,
    SeedParamDigestResult,
    compute_nccl_param_names_digest,
    get_remote_instance_nccl_param_names_digest,
)
from sglang.srt.runtime_context import get_parallel, publish, reset_context
from sglang.srt.server_args import ServerArgs
from sglang.srt.utils.auth import AUTH_LEVELS, AuthLevel
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase, published_topology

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
    def __init__(
        self,
        *,
        skip_vision: bool = False,
        attn_attr: str = "qkv",
        lora_wrapped: bool = False,
    ):
        super().__init__()
        linear = nn.Linear(4, 4, bias=True)
        if lora_wrapped:
            proj = nn.Module()
            proj.base_layer = linear
        else:
            proj = linear
        layer = nn.Module()
        layer.attn = nn.Module()
        setattr(layer.attn, attn_attr, proj)
        self.llm = nn.Module()
        self.llm.layers = nn.ModuleList([layer])
        if not skip_vision:
            self.visual = nn.Linear(4, 4, bias=False)
        if attn_attr == "kvqr":
            self.post_remote_instance_nccl_recv_tensor = lambda *_: None


def _tp_sharded_moe(tp_rank: int) -> nn.Module:
    model = nn.Module()
    model.experts = nn.ModuleList(
        [nn.Linear(4, 4, bias=False) if i // 4 == tp_rank else None for i in range(8)]
    )
    return model


def _weights_checker_payload(
    digests: tuple[str, ...], *, pp_size: int = 1, dp_size: int = 1
) -> dict:
    tp_size = len(digests)
    return {
        "success": True,
        "message": "Success.",
        "ranks": [
            {
                "checksums": {NCCL_PARAM_NAMES_DIGEST_KEY: digest},
                "per_gpu_checksum": "deadbeef",
                "parallelism_info": [
                    {
                        "role": "target",
                        "tp_rank": tp_rank,
                        "tp_size": tp_size,
                        "dp_rank": 0,
                        "dp_size": dp_size,
                        "pp_rank": 0,
                        "pp_size": pp_size,
                        "rank": tp_rank,
                        "size": tp_size,
                    }
                ],
            }
            for tp_rank, digest in enumerate(digests)
        ],
    }


_LEGACY_SEED_PAYLOAD = {
    "success": False,
    "message": f"Unsupported action={NCCL_PARAM_NAMES_DIGEST_KEY!r}",
}


class TestRemoteInstanceNcclParamDigestGuard(CustomTestCase):
    def tearDown(self):
        reset_context()
        super().tearDown()

    def _run_precheck(
        self,
        client_model: nn.Module,
        response_payload: object = None,
        *,
        status_code: int = 200,
        post_side_effect=None,
        tp_rank: int = 0,
        send_ports: list[int] | None = None,
    ) -> list[str]:
        events: list[str] = []
        loader = loader_mod.RemoteInstanceModelLoader(
            LoadConfig(
                load_format=LoadFormat.REMOTE_INSTANCE,
                remote_instance_weight_loader_backend=RemoteInstanceWeightLoaderBackend.NCCL,
                remote_instance_weight_loader_seed_instance_ip="127.0.0.1",
                remote_instance_weight_loader_seed_instance_service_port=30000,
                remote_instance_weight_loader_send_weights_group_ports=(
                    send_ports or [29500]
                ),
                tp_rank=tp_rank,
            )
        )

        def _stop(**_):
            events.append("build_group")
            raise _StopAtBuildGroup

        post_kwargs = (
            {"side_effect": post_side_effect}
            if post_side_effect is not None
            else {
                "return_value": SimpleNamespace(
                    status_code=status_code, json=lambda: response_payload
                )
            }
        )
        with (
            patch(
                "sglang.srt.model_loader.remote_instance_weight_loader_utils.requests.post",
                **post_kwargs,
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
                    SimpleNamespace(build_group=_stop),
                    SimpleNamespace(dtype=torch.float32),
                    SimpleNamespace(gpu_id=tp_rank),
                )
            except _StopAtBuildGroup:
                pass
            except Exception:
                self.assertEqual(events, [])
                raise
        return events

    def test_lora_and_inkling2_kvqr_canonicalization(self):
        plain = _DummyVLM(skip_vision=False, attn_attr="qkvr")
        lora_seed = _DummyVLM(skip_vision=False, attn_attr="qkvr", lora_wrapped=True)
        kvqr_client = _DummyVLM(skip_vision=False, attn_attr="kvqr")
        self.assertEqual(
            compute_nccl_param_names_digest(plain),
            compute_nccl_param_names_digest(lora_seed),
        )
        self.assertEqual(
            compute_nccl_param_names_digest(plain),
            compute_nccl_param_names_digest(kvqr_client),
        )

        top_plain = nn.Linear(4, 4, bias=False)
        top_lora = nn.Module()
        top_lora.base_layer = nn.Linear(4, 4, bias=False)
        self.assertEqual(
            compute_nccl_param_names_digest(top_plain),
            compute_nccl_param_names_digest(top_lora),
        )

        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        events = self._run_precheck(
            kvqr_client,
            _weights_checker_payload((compute_nccl_param_names_digest(lora_seed),)),
        )
        self.assertIn("build_group", events)

    def test_fail_closed_matrix_before_build_group(self):
        full_vlm = _DummyVLM(skip_vision=False)
        skip_vlm = _DummyVLM(skip_vision=True)
        full_d = compute_nccl_param_names_digest(full_vlm)
        skip_d = compute_nccl_param_names_digest(skip_vlm)

        reset_context()
        publish(ServerArgs(model_path="dummy"), role="test")
        with self.assertRaisesRegex(RuntimeError, "upgrade the seed instance"):
            self._run_precheck(full_vlm, _LEGACY_SEED_PAYLOAD, status_code=400)

        for mode, skip_vision, payload, status, post, pp, dp in (
            ("decode", True, _LEGACY_SEED_PAYLOAD, 400, None, 1, 1),
            ("decode", True, _weights_checker_payload((full_d,)), 200, None, 1, 1),
            ("prefill", False, _weights_checker_payload((skip_d,)), 200, None, 1, 1),
            ("prefill", False, {"error": "Unauthorized"}, 401, None, 1, 1),
            ("prefill", False, {"error": "Forbidden"}, 403, None, 1, 1),
            ("prefill", False, {"success": False, "message": "boom"}, 400, None, 1, 1),
            ("prefill", False, ["not-a-dict"], 200, None, 1, 1),
            ("prefill", False, {"success": True, "ranks": []}, 200, None, 1, 1),
            (
                "prefill",
                False,
                None,
                200,
                requests.ConnectionError("refused"),
                1,
                1,
            ),
            ("prefill", False, _weights_checker_payload((full_d,)), 200, None, 2, 1),
            ("prefill", False, _weights_checker_payload((full_d,)), 200, None, 1, 2),
            (
                "prefill",
                False,
                _weights_checker_payload((full_d,), pp_size=2),
                200,
                None,
                1,
                1,
            ),
            (
                "prefill",
                False,
                _weights_checker_payload((full_d,), dp_size=2),
                200,
                None,
                1,
                1,
            ),
            (
                "prefill",
                False,
                _weights_checker_payload((full_d, full_d)),
                200,
                None,
                1,
                1,
            ),
        ):
            reset_context()
            publish(
                ServerArgs(
                    model_path="dummy",
                    disaggregation_mode=mode,
                    pp_size=pp,
                    dp_size=dp,
                ),
                role="test",
            )
            with self.assertRaises(RuntimeError):
                self._run_precheck(
                    _DummyVLM(skip_vision=skip_vision),
                    payload,
                    status_code=status,
                    post_side_effect=post,
                )

        reset_context()
        publish(
            ServerArgs(model_path="dummy", disaggregation_mode="decode"), role="test"
        )
        with (
            get_parallel().override(dp_size=1, attn_dp_size=1, num_dp_ranks=2),
            self.assertRaisesRegex(RuntimeError, "dp_size=2"),
        ):
            self._run_precheck(skip_vlm, _weights_checker_payload((skip_d,)))
        self.assertIn(
            "build_group",
            self._run_precheck(skip_vlm, _weights_checker_payload((skip_d,))),
        )

    def test_tp_sharded_expert_param_names_match_and_mismatch(self):
        client_models = [_tp_sharded_moe(0), _tp_sharded_moe(1)]
        d0, d1 = [compute_nccl_param_names_digest(m) for m in client_models]
        self.assertNotEqual(d0, d1)

        def verify_rank(rank: int, seed_digests: tuple[str, str]):
            payload = _weights_checker_payload(seed_digests)
            seed_res = SeedParamDigestResult(seed_digests=seed_digests)
            peer_items = [(seed_res if i == 0 else None, [d0, d1][i]) for i in (0, 1)]
            fake_tp_group = SimpleNamespace(
                world_size=2,
                rank_in_group=rank,
                all_gather_object=lambda obj: [
                    obj if i == rank else peer_items[i] for i in (0, 1)
                ],
            )
            reset_context()
            publish(ServerArgs(model_path="dummy", tp_size=2), role="test")
            with (
                patch.object(
                    loader_mod, "model_parallel_is_initialized", return_value=True
                ),
                get_parallel().override(
                    tp_group=fake_tp_group,
                    pp_group=SimpleNamespace(world_size=1),
                    tp_rank=rank,
                ),
            ):
                return self._run_precheck(
                    client_models[rank],
                    payload,
                    tp_rank=rank,
                    send_ports=[29500, 29501],
                )

        for rank in (0, 1):
            self.assertIn("build_group", verify_rank(rank, (d0, d1)))
        other_d = compute_nccl_param_names_digest(_DummyVLM(skip_vision=True))
        for rank in (0, 1):
            with self.assertRaisesRegex(RuntimeError, "tp_rank=1"):
                verify_rank(rank, (d0, other_d))

    def test_admin_auth_headers_and_checker_digest_cache(self):
        self.assertEqual(AUTH_LEVELS["/weights_checker"], AuthLevel.ADMIN_FORCE)
        seed_model = _DummyVLM(skip_vision=False)
        with published_topology():
            checker = WeightChecker(get_model=lambda: seed_model)
            with patch(
                "sglang.srt.model_executor.weight_checker.compute_nccl_param_names_digest",
                wraps=compute_nccl_param_names_digest,
            ) as spy:
                rank_payload = checker.handle(
                    NCCL_PARAM_NAMES_DIGEST_KEY, role="target"
                )
                self.assertEqual(
                    rank_payload,
                    checker.handle(NCCL_PARAM_NAMES_DIGEST_KEY, role="target"),
                )
                self.assertEqual(spy.call_count, 1)

        seed_body = {
            "success": True,
            "message": "Success.",
            "ranks": [_merge_checksum_payloads([("target", rank_payload)])],
        }
        for client_api_key in (None, "client-serving-key"):
            reset_context()
            publish(
                ServerArgs(
                    model_path="dummy",
                    api_key=client_api_key,
                    admin_api_key="shared-admin-key",
                ),
                role="test",
            )
            with patch(
                "sglang.srt.model_loader.remote_instance_weight_loader_utils.requests.post",
                return_value=SimpleNamespace(status_code=200, json=lambda: seed_body),
            ) as mock_post:
                res = get_remote_instance_nccl_param_names_digest("127.0.0.1", 30000)
                self.assertEqual(
                    res.seed_digests, (compute_nccl_param_names_digest(seed_model),)
                )
                self.assertEqual(
                    mock_post.call_args.kwargs["headers"],
                    {"Authorization": "Bearer shared-admin-key"},
                )


if __name__ == "__main__":
    unittest.main()
