# SPDX-License-Identifier: Apache-2.0
"""CPU unit tests for Motubrain2 serving configuration, contracts, and caching."""

from __future__ import annotations

import base64
import json
import sys
import tempfile
import unittest
from importlib.util import find_spec
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

requires_motubrain = unittest.skipUnless(
    find_spec("motubrain2"), "requires the optional Motubrain2 inference package"
)


class NativeOutputValidityTest(unittest.TestCase):
    def test_dedicated_app_mounts_each_action_route_once(self):
        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.entrypoints.action.motubrain2 import router
        from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
        from sglang.srt.utils.auth import _iter_leaf_routes

        args = SimpleNamespace(
            pipeline_config=Motubrain2PipelineConfig(),
            enable_metrics=False,
            media_gateway_key_file=None,
            api_key=None,
            admin_api_key=None,
        )
        app = create_app(args)
        leaf_routes = [
            (prefix + r.path, r.endpoint)
            for prefix, r in _iter_leaf_routes(app.router.routes)
        ]
        for route in router.routes:
            with self.subTest(path=route.path):
                endpoints = [ep for path, ep in leaf_routes if path == route.path]
                self.assertEqual(endpoints, [route.endpoint])

    def test_encoder_offload_options(self):
        import argparse
        import os

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )

        parser = argparse.ArgumentParser()
        Motubrain2PipelineConfig.add_pipeline_cli_args(parser)
        for env, cli, expected in (
            ("0", [], False),
            ("1", [], True),
            ("0", ["--encoder-offload"], True),
            ("1", ["--encoder-offload", "false"], False),
        ):
            with (
                self.subTest(env=env, cli=cli),
                patch.dict(os.environ, {"MOTUBRAIN_ENCODER_OFFLOAD": env}),
            ):
                cfg = Motubrain2PipelineConfig()
                cfg.update_config_from_dict(vars(parser.parse_args(cli)))
                self.assertIs(cfg.encoder_offload, expected)
                meta = cfg.action_metadata(SimpleNamespace(served_model_name="m"))
                self.assertIs(meta["runtime"]["encoder_offload"], expected)

    def test_dit_cache_options_reach_native_policy_loader(self):
        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )

        options = dict(
            encoder_device="cuda",
            encoder_offload=True,
            dit_cache_enabled=True,
            dit_cache_threshold=0.9,
            dit_cache_threshold_2=0.8,
            dit_cache_skip_steps=3,
            dit_cache_skip_steps_2=1,
            dit_cache_damping=0.1,
        )
        config = Motubrain2PipelineConfig(wan="wan", text_encoder="text", **options)
        module = SimpleNamespace(DiTCacheConfig=SimpleNamespace(for_recipe=object()))
        load = Mock(side_effect=StopIteration)
        policy_module = SimpleNamespace(RawPolicy=SimpleNamespace(from_options=load))

        def add_policy_options(parser):
            parser.add_argument("--mxfp8", action="store_true")
            parser.add_argument("--encoder-offload", action="store_true")

        native_cli = SimpleNamespace(add_policy_options=add_policy_options)
        with tempfile.TemporaryDirectory() as bundle:
            root = Path(bundle)
            for name in ("config.json", "profile.json"):
                (root / name).touch()
            with (
                patch.dict(
                    sys.modules,
                    {
                        "motubrain2.inference.dit_cache": module,
                        "motubrain2.inference.policy": policy_module,
                        "motubrain2.inference.__main__": native_cli,
                    },
                ),
                patch.object(config, "load_serving_profile"),
            ):
                self.assertFalse(config.mxfp8)
                for enabled in (False, True):
                    config.update_pipeline_config({"mxfp8": enabled})
                    for present in (False, True):
                        with self.subTest(mxfp8=enabled, artifact_present=present):
                            (root / "model.safetensors").touch()
                            quant = root / "model-mxfp8.safetensors"
                            if present:
                                quant.touch()
                            else:
                                quant.unlink(missing_ok=True)
                            if enabled and not present:
                                with self.assertRaisesRegex(ValueError, quant.name):
                                    Motubrain2PolicyModel.from_pretrained(
                                        bundle, config
                                    )
                                continue
                            if enabled:
                                (root / "model.safetensors").unlink()
                            with self.assertRaises(StopIteration):
                                Motubrain2PolicyModel.from_pretrained(bundle, config)
                            args = load.call_args.args[0]
                            self.assertIs(args.mxfp8, enabled)
                            self.assertEqual(
                                {k: vars(args)[k] for k in options}, options
                            )
                (root / "model.safetensors").touch()
                with (
                    patch.object(native_cli, "add_policy_options", lambda parser: None),
                    self.assertRaisesRegex(ImportError, "Upgrade Motubrain2"),
                ):
                    Motubrain2PolicyModel.from_pretrained(bundle, config)
                with (
                    patch.dict(
                        sys.modules,
                        {"motubrain2.inference.__main__": SimpleNamespace()},
                    ),
                    self.assertRaisesRegex(ImportError, "Upgrade Motubrain2"),
                ):
                    Motubrain2PolicyModel.from_pretrained(bundle, config)
                config.mxfp8 = False
                with (
                    patch.object(native_cli, "add_policy_options", lambda parser: None),
                    self.assertRaisesRegex(ImportError, "--encoder-offload"),
                ):
                    Motubrain2PolicyModel.from_pretrained(bundle, config)
                for bad_direct, msg in (
                    (
                        {"encoder_offload": True, "encoder_device": "cpu"},
                        "CUDA encoder_device",
                    ),
                    ({"encoder_offload": True}, "CUDA encoder_device"),
                    ({"mxfp8": "true"}, "boolean"),
                    (
                        {"mxfp8": True, "materialize_dtype": "fp32"},
                        "materialize_dtype=bf16",
                    ),
                    ({"mxfp8": True, "compile": True}, "compile=False"),
                ):
                    bad_cfg = Motubrain2PipelineConfig(
                        wan="wan", text_encoder="text", **bad_direct
                    )
                    with (
                        self.subTest(bad_direct=bad_direct),
                        patch("torch.cuda.is_available", return_value=False),
                        patch.object(bad_cfg, "load_serving_profile"),
                        self.assertRaisesRegex(ValueError, msg),
                    ):
                        Motubrain2PolicyModel.from_pretrained(bundle, bad_cfg)
            for legacy_key in ("video_mxfp8", "video_mxfp8_overlay"):
                val = True if legacy_key == "video_mxfp8" else "overlay.safetensors"
                with self.subTest(legacy_key=legacy_key):
                    with self.assertRaisesRegex(ValueError, "standalone MXFP8"):
                        config.update_pipeline_config({legacy_key: val})
                    with self.assertRaisesRegex(ValueError, "standalone MXFP8"):
                        config.update_config_from_dict({legacy_key: val})

    def test_dit_cache_defaults_off_and_checks_legacy_opt_in(self):
        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            _check_native_dit_cache,
        )

        self.assertIs(Motubrain2PipelineConfig().dit_cache_enabled, False)
        with tempfile.TemporaryDirectory() as bundle:
            recipe = {
                "solver": "euler",
                "steps": 30,
                "video_shift": 6,
                "action_shift": 1,
            }
            (Path(bundle) / "sampling.json").write_text(json.dumps(recipe))
            for enabled, primary, secondary, needs_update in (
                (False, None, None, False),
                (False, 0.9, 0.8, False),
                (True, None, None, True),
                (True, 0.9, None, True),
            ):
                for module in (None, SimpleNamespace(DiTCacheConfig=object)):
                    args = SimpleNamespace(
                        model=bundle,
                        steps=30,
                        dit_cache_enabled=enabled,
                        dit_cache_threshold=primary,
                        dit_cache_threshold_2=secondary,
                    )
                    with (
                        self.subTest(enabled=enabled, primary=primary, module=module),
                        patch.dict(
                            sys.modules, {"motubrain2.inference.dit_cache": module}
                        ),
                    ):
                        if needs_update:
                            with self.assertRaisesRegex(
                                ImportError, "DiTCacheConfig.for_recipe"
                            ):
                                _check_native_dit_cache(args)
                        else:
                            _check_native_dit_cache(args)
                            self.assertIsNone(args.dit_cache_threshold)
                            self.assertIsNone(args.dit_cache_threshold_2)

    def test_optional_dependency_is_needed_only_when_loading_a_policy(self):
        from sglang.multimodal_gen.runtime.pipelines.motubrain2 import (
            Motubrain2Pipeline,
        )

        config = Motubrain2Pipeline.pipeline_config_cls(wan="wan", text_encoder="text")
        native_import = __import__

        def without_native(name, *args, **kwargs):
            if name.startswith("motubrain2."):
                raise ModuleNotFoundError("missing native package", name="motubrain2")
            return native_import(name, *args, **kwargs)

        with (
            patch("builtins.__import__", side_effect=without_native),
            self.assertRaisesRegex(ImportError, "Install the optional Motubrain2"),
        ):
            config.load_serving_profile("unused")

    def test_http_sampling_accepts_native_outputs_without_a_model(self):
        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.entrypoints.action.motubrain2 import (
            prepare_motubrain2_payload,
        )
        from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
            build_action_sampling_params,
        )

        config = Motubrain2PipelineConfig(
            image_keys=("head",),
            action_dim=2,
            output_action_dim=2,
            action_horizon=3,
            default_num_inference_steps=4,
        )
        server_args = SimpleNamespace(
            model_path="unused",
            pipeline_class_name="Motubrain2Pipeline",
            pipeline_config=config,
            output_path=None,
            comfyui_mode=False,
        )

        def build(payload, **connection):
            request = dict(payload)
            prepare_motubrain2_payload(request, **connection)
            return build_action_sampling_params(request, server_args)

        observation = {
            "images": {"head": [[[0, 0, 0]]]},
            "state": [0, 1],
            "connection_state": {"spoofed": True},
            "_motubrain2_connection_state": {"spoofed": True},
        }
        nested = {
            "input": {"task": "pick up the block", "observation": observation},
            "parameters": {"return_native_outputs": True},
        }
        flat = {
            **observation,
            "prompt": "pick up the block",
            "return_native_outputs": True,
            "enable_cuda_graph": True,
            "runtime": {"cuda_graph": False, "prefix_cache": False},
        }
        override = {**flat, "parameters": {"return_native_outputs": False}}
        for name, payload, native, cache in (
            ("nested", nested, True, True),
            ("auto", {**nested, "runtime": {"cuda_graph": "auto"}}, True, True),
            ("flat", flat, True, False),
            ("override", override, False, False),
        ):
            with self.subTest(name):
                params = build(payload)
                self.assertIs(params.return_native_outputs, native)
                self.assertIs(params.enable_prefix_cache, cache)
                self.assertFalse(params.enable_cuda_graph)
                self.assertEqual(params.num_inference_steps, 4)
                req = SimpleNamespace(extra={})
                params.apply_request_extra(req)
                worker = req.extra["motubrain2"]
                self.assertIs(worker["observation"]["return_native_outputs"], native)
                self.assertNotIn("connection_state", worker)
                self.assertNotIn("connection_state", worker["observation"])
                self.assertNotIn("_motubrain2_connection_state", worker["observation"])

        state = {}
        params = build(nested, session_id="server-session", connection_state=state)
        req = SimpleNamespace(extra={})
        params.apply_request_extra(req)
        worker = req.extra["motubrain2"]
        self.assertIs(worker["connection_state"], state)
        self.assertEqual(worker["observation"]["session_id"], "server-session")
        self.assertNotIn("_motubrain2_connection_state", params.observation)
        self.assertNotIn("_motubrain2_connection_state", worker["observation"])

        with self.assertRaisesRegex(ValueError, "does not implement CUDA graphs"):
            build({**flat, "runtime": {}})
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            build({**flat, "return_native_outputs": "true"})

    def test_http_and_ws_validate_before_inference_and_handle_nullable_runtime(self):
        import numpy as np
        import torch
        from fastapi.testclient import TestClient

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.entrypoints.action.protocol import (
            build_action_sampling_params,
            pack_msgpack,
            unpack_msgpack,
        )
        from sglang.multimodal_gen.runtime.entrypoints.http_server import create_app
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )
        from sglang.multimodal_gen.runtime.pipelines.motubrain2 import (
            Motubrain2ActionStage,
        )

        cfg = Motubrain2PipelineConfig(
            image_keys=("head",),
            state_dim=2,
            action_dim=2,
            output_action_dim=2,
            action_horizon=2,
            default_num_inference_steps=4,
        )
        args = SimpleNamespace(
            model_path="unused",
            served_model_name="motubrain2",
            pipeline_class_name="Motubrain2Pipeline",
            pipeline_config=cfg,
            output_path=None,
            comfyui_mode=False,
            enable_metrics=False,
            media_gateway_key_file=None,
            api_key=None,
            admin_api_key=None,
            disable_conditioning_cache=False,
            conditioning_cache_max_size_mb=1,
        )
        client = TestClient(create_app(args), raise_server_exceptions=False)

        fake_output = {
            "request_id": "req-1",
            "actions": np.zeros((2, 2), dtype=np.float32),
            "parameters": {"num_inference_steps": 4},
            "parallel": {},
            "_motubrain2_connection_state": {},
        }
        valid_body = {
            "input": {
                "task": "pick",
                "observation": {
                    "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
                    "state": [0.0, 1.0],
                },
            },
            "runtime": None,
        }

        infer_mock = AsyncMock(return_value=fake_output)
        with patch(
            "sglang.multimodal_gen.runtime.entrypoints.action.motubrain2.infer_action",
            infer_mock,
        ):
            bad_fmt = client.post(
                "/v1/actions/generations",
                json={
                    "input": {
                        "task": "pick",
                        "observation": {
                            "images": {"head": [[[0, 0, 0]]]},
                            "state": [0.0, 1.0],
                        },
                    },
                    "runtime": {"response_format": "bogus"},
                },
            )
            self.assertEqual(bad_fmt.status_code, 400)
            self.assertEqual(infer_mock.call_count, 0)

            ok_msgpack = client.post(
                "/v1/actions/generations",
                content=pack_msgpack(
                    {
                        **valid_body,
                        "parameters": {
                            "num_inference_steps": np.int32(4),
                            "action_horizon": np.int64(2),
                            "action_dim": np.int32(2),
                        },
                    }
                ),
                headers={
                    "Content-Type": "application/msgpack",
                    "Accept": "application/msgpack",
                },
            )
            self.assertEqual(ok_msgpack.status_code, 200)

            null_root = client.post(
                "/v1/actions/generations",
                content=b"null",
                headers={"Content-Type": "application/json"},
            )
            self.assertEqual(null_root.status_code, 400)

            with client.websocket_connect("/v1/actions/realtime") as ws:
                _meta = unpack_msgpack(ws.receive_bytes())
                ws.send_bytes(pack_msgpack(valid_body))
                reply = unpack_msgpack(ws.receive_bytes())
                self.assertIn("data", reply)

            for bad_ws in (None, ["not", "a", "mapping"]):
                with client.websocket_connect("/v1/actions/realtime") as ws:
                    _meta = unpack_msgpack(ws.receive_bytes())
                    ws.send_bytes(pack_msgpack(bad_ws))
                    err = unpack_msgpack(ws.receive_bytes())
                    self.assertIn("error", err)
                    self.assertNotIn("Traceback", err["error"])

        model = SimpleNamespace(
            observation_key=Motubrain2PolicyModel.observation_key,
            encode_observation=Mock(return_value={"video": torch.zeros(1)}),
            predict=Mock(return_value=(torch.ones(2, 2), None)),
            device=torch.device("cpu"),
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
            return_value=args,
        ):
            stage = Motubrain2ActionStage(model, cfg)

        async def run_stage(payload, sargs):
            params = build_action_sampling_params(payload, sargs)
            req = SimpleNamespace(
                request_id="r",
                num_inference_steps=params.num_inference_steps,
                is_warmup=False,
                generator=None,
                metrics=None,
                extra={},
            )
            params.apply_request_extra(req)
            try:
                return stage.forward(req, sargs).output[0]
            except Exception as exc:
                raise RuntimeError(f"worker failure: {exc}") from exc

        with patch(
            "sglang.multimodal_gen.runtime.entrypoints.action.motubrain2.infer_action",
            side_effect=run_stage,
        ):
            missing_cam = client.post(
                "/v1/actions/generations",
                json={
                    "input": {"task": "pick", "observation": {"state": [0.0, 1.0]}},
                    "parameters": {"num_inference_steps": None},
                },
            )
            self.assertEqual(missing_cam.status_code, 400)
            bad_seed = client.post(
                "/v1/actions/generations",
                json={
                    "input": {
                        "task": "pick",
                        "observation": {
                            "images": {"head": [[[0, 0, 0]]]},
                            "state": [0.0, 1.0],
                        },
                    },
                    "parameters": {"seed": 1 << 64},
                },
            )
            self.assertEqual(bad_seed.status_code, 400)

            for np_seed in (np.uint32(7), [np.int64(7)]):
                ok_seed = client.post(
                    "/v1/actions/generations",
                    content=pack_msgpack(
                        {
                            **valid_body,
                            "parameters": {"seed": np_seed},
                        }
                    ),
                    headers={"Content-Type": "application/msgpack"},
                )
                self.assertEqual(ok_seed.status_code, 200)

            pixels = np.zeros((4, 4, 3), dtype=np.uint8)
            before_bad_img = model.predict.call_count
            bad_img = client.post(
                "/v1/actions/generations",
                content=pack_msgpack(
                    {
                        "input": {
                            "task": "pick",
                            "observation": {
                                "images": {
                                    "head": [
                                        pixels,
                                        {
                                            "b64_json": base64.b64encode(
                                                b"\x89PNG\r\n\x1a\n"
                                            ).decode()
                                        },
                                    ]
                                },
                                "state": [0.0, 1.0],
                            },
                        }
                    }
                ),
                headers={"Content-Type": "application/msgpack"},
            )
            self.assertEqual(bad_img.status_code, 400)
            self.assertEqual(model.predict.call_count, before_bad_img)

            import io

            from PIL import Image

            png_buf = io.BytesIO()
            Image.fromarray(
                np.arange(32 * 32 * 3, dtype=np.uint8).reshape(32, 32, 3)
            ).save(png_buf, format="PNG")
            trunc_b64 = base64.b64encode(png_buf.getvalue()[:48]).decode()
            trunc_payload = {
                "input": {
                    "task": "pick",
                    "observation": {
                        "images": {"head": {"b64_json": trunc_b64}},
                        "state": [0.0, 1.0],
                    },
                }
            }
            trunc_http = client.post(
                "/v1/actions/generations",
                content=pack_msgpack(trunc_payload),
                headers={"Content-Type": "application/msgpack"},
            )
            self.assertEqual(trunc_http.status_code, 400)
            self.assertEqual(model.predict.call_count, before_bad_img)

            for ws_path in ("/v1/actions/realtime", "/openpi/policy"):
                with client.websocket_connect(ws_path) as ws:
                    _meta = unpack_msgpack(ws.receive_bytes())
                    ws.send_bytes(pack_msgpack(trunc_payload))
                    err = unpack_msgpack(ws.receive_bytes())
                    self.assertIn("error", err)
                    self.assertNotIn("Internal server error", err["error"])

            ok_np_bool = client.post(
                "/v1/actions/generations",
                content=pack_msgpack(
                    {
                        **valid_body,
                        "parameters": {"return_native_outputs": np.bool_(True)},
                    }
                ),
                headers={"Content-Type": "application/msgpack"},
            )
            self.assertEqual(ok_np_bool.status_code, 200)

            bad_task = client.post(
                "/v1/actions/generations",
                json={
                    "input": {
                        "task": 123,
                        "observation": {
                            "images": {"head": [[[0, 0, 0]]]},
                            "state": [0.0, 1.0],
                        },
                    }
                },
            )
            self.assertEqual(bad_task.status_code, 400)

            bad_state = client.post(
                "/v1/actions/generations",
                json={
                    "input": {
                        "task": "pick",
                        "observation": {
                            "images": {"head": [[[0, 0, 0]]]},
                            "state": [{"bad": 1}],
                        },
                    }
                },
            )
            self.assertEqual(bad_state.status_code, 400)
            self.assertIn("state", bad_state.json()["detail"])

            pi_graph_rejected = client.post(
                "/v1/actions/generations",
                json={
                    "task": "pick",
                    "images": {"head": [[[0, 0, 0]]]},
                    "state": [0.0, 1.0],
                    "enable_pi_cuda_graph": True,
                },
            )
            self.assertEqual(pi_graph_rejected.status_code, 400)

            pi_cache_off = {
                "task": "pick",
                "images": {"head": [[[0, 0, 0]]]},
                "state": [0.0, 1.0],
                "enable_pi_prefix_cache": False,
            }
            from sglang.multimodal_gen.runtime.entrypoints.action.motubrain2 import (
                prepare_motubrain2_payload,
            )

            prepare_motubrain2_payload(pi_cache_off)
            self.assertIs(pi_cache_off["runtime"]["prefix_cache"], False)

            ok_multipart = client.post(
                "/v1/actions/generations",
                data={"task": "pick", "state": json.dumps([0.0, 1.0])},
                files={"images.head": ("head.png", png_buf.getvalue(), "image/png")},
            )
            self.assertEqual(ok_multipart.status_code, 200)
            bad_multipart = client.post(
                "/v1/actions/generations",
                data={"task": "pick", "state": json.dumps([0.0, 1.0])},
                files={
                    "images.head": ("head.png", png_buf.getvalue()[:48], "image/png")
                },
            )
            self.assertEqual(bad_multipart.status_code, 400)

            two_cam_cfg = Motubrain2PipelineConfig(
                image_keys=("head", "wrist"),
                state_dim=2,
                output_action_dim=2,
                action_horizon=2,
                default_num_inference_steps=2,
            )
            two_cam_args = SimpleNamespace(
                **{**vars(args), "pipeline_config": two_cam_cfg}
            )
            two_cam_app = create_app(two_cam_args)
            from sglang.multimodal_gen.runtime.models.motubrain2.observation import (
                Motubrain2Preprocessor,
            )

            two_cam_prep = Motubrain2Preprocessor(two_cam_cfg)

            async def fake_two_cam_infer(payload, _server_args):
                obs_data = dict(payload["input"]["observation"])
                obs_data.setdefault("task", payload["input"]["task"])
                prepared = two_cam_prep(obs_data)
                self.assertEqual(set(prepared.inputs["cameras"]), {"head", "wrist"})
                return {"actions": [[0.0, 0.0], [0.0, 0.0]]}

            with patch(
                "sglang.multimodal_gen.runtime.entrypoints.action.motubrain2.infer_action",
                side_effect=fake_two_cam_infer,
            ):
                two_cam_client = TestClient(two_cam_app)
                mixed_resp = two_cam_client.post(
                    "/v1/actions/generations",
                    data={
                        "task": "pick",
                        "state": json.dumps([0.0, 1.0]),
                        "observation": json.dumps(
                            {"cameras": {"wrist": [[[0, 0, 0]]]}}
                        ),
                    },
                    files={
                        "images.head": ("head.png", png_buf.getvalue(), "image/png")
                    },
                )
            self.assertEqual(mixed_resp.status_code, 200)

            from sglang.multimodal_gen.runtime.entrypoints.action import (
                api as action_api,
            )

            with tempfile.TemporaryDirectory() as tmp_dir:
                tmp_root = Path(tmp_dir)
                uploads_dir = tmp_root / "uploads"
                contained_client = TestClient(
                    create_app(
                        SimpleNamespace(
                            **{**vars(args), "input_save_path": str(uploads_dir)}
                        )
                    )
                )
                with patch(
                    "sglang.multimodal_gen.runtime.entrypoints.action.api.save_image_to_path",
                    wraps=action_api.save_image_to_path,
                ) as save_spy:
                    contained_resp = contained_client.post(
                        "/v1/actions/generations",
                        data={
                            "request_id": "../escape_req",
                            "task": "pick",
                            "state": json.dumps([0.0, 1.0]),
                        },
                        files={
                            "images.head": (
                                "../../escape_file.png",
                                png_buf.getvalue(),
                                "image/png",
                            )
                        },
                    )
                self.assertEqual(contained_resp.status_code, 200)
                self.assertEqual(
                    save_spy.call_args.kwargs["uploads_root"], str(uploads_dir)
                )
                self.assertEqual(
                    [p.name for p in tmp_root.iterdir()],
                    ["uploads"],
                )
                saved_files = list(uploads_dir.iterdir())
                self.assertEqual(len(saved_files), 1)
                self.assertEqual(saved_files[0].resolve().parent, uploads_dir.resolve())
                self.assertNotIn("escape", saved_files[0].name)

                from fastapi import FastAPI

                shared_app = FastAPI()
                shared_app.state.server_args = SimpleNamespace(
                    **{**vars(args), "input_save_path": str(uploads_dir)}
                )
                shared_app.include_router(action_api.router)
                with patch(
                    "sglang.multimodal_gen.runtime.entrypoints.action.api.infer_action",
                    AsyncMock(return_value=fake_output),
                ) as shared_infer:
                    shared_resp = TestClient(shared_app).post(
                        "/v1/actions/generations",
                        data={"request_id": "../escape_shared", "prompt": "pick"},
                        files={
                            "image_reference": (
                                "../../escape_shared.png",
                                png_buf.getvalue(),
                                "image/png",
                            )
                        },
                    )
                self.assertEqual(shared_resp.status_code, 200)
                shared_path = Path(
                    shared_infer.await_args.args[0]["input"]["observation"]["image"]
                )
                self.assertEqual(shared_path.resolve().parent, uploads_dir.resolve())
                self.assertNotIn("escape", shared_path.name)
                self.assertEqual([p.name for p in tmp_root.iterdir()], ["uploads"])

            eye4 = np.eye(4, dtype=np.float32).tolist()
            ext_cfg = Motubrain2PipelineConfig(
                image_keys=("head",),
                state_dim=2,
                output_action_dim=2,
                action_horizon=2,
                default_num_inference_steps=2,
                require_camera_extrinsic=True,
            )
            ext_prep = Motubrain2Preprocessor(ext_cfg)

            async def fake_ext_infer(payload, _server_args):
                obs_data = dict(payload["input"]["observation"])
                obs_data.setdefault("task", payload["input"]["task"])
                prepared = ext_prep(obs_data)
                self.assertEqual(
                    tuple(prepared.inputs["camera_extrinsic"].shape), (4, 4)
                )
                return {"actions": [[0.0, 0.0], [0.0, 0.0]]}

            ext_client = TestClient(
                create_app(
                    SimpleNamespace(**{**vars(args), "pipeline_config": ext_cfg})
                )
            )
            with patch(
                "sglang.multimodal_gen.runtime.entrypoints.action.motubrain2.infer_action",
                side_effect=fake_ext_infer,
            ):
                for extra_form in (
                    {"camera_extrinsic": json.dumps(eye4)},
                    {"observation.camera_extrinsic": json.dumps(eye4)},
                    {"extra_body": json.dumps({"observation.camera_extrinsic": eye4})},
                ):
                    ext_resp = ext_client.post(
                        "/v1/actions/generations",
                        data={
                            "task": "pick",
                            "state": json.dumps([0.0, 1.0]),
                            **extra_form,
                        },
                        files={
                            "images.head": ("head.png", png_buf.getvalue(), "image/png")
                        },
                    )
                    self.assertEqual(ext_resp.status_code, 200)

    def test_stage_caches_only_identical_native_inputs(self):
        import numpy as np
        import torch

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )
        from sglang.multimodal_gen.runtime.pipelines.motubrain2 import (
            Motubrain2ActionStage,
        )

        config = Motubrain2PipelineConfig(
            image_keys=("head",), state_dim=2, output_action_dim=2, action_horizon=2
        )
        args = SimpleNamespace(
            pipeline_config=config,
            disable_conditioning_cache=False,
            conditioning_cache_max_size_mb=1,
        )
        model = SimpleNamespace(
            observation_key=Motubrain2PolicyModel.observation_key,
            encode_observation=Mock(return_value={"video": torch.zeros(1)}),
            predict=Mock(return_value=(torch.ones(2, 2), None)),
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
            return_value=args,
        ):
            stage = Motubrain2ActionStage(model, config)
        observation = {
            "prompt": "test",
            "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
            "state": [0, 1],
        }
        options = {
            "enable_prefix_cache": True,
            "output_format": "list",
            "return_timing": True,
        }
        request = SimpleNamespace(
            request_id="request",
            num_inference_steps=4,
            is_warmup=False,
            generator=None,
            metrics=None,
            extra={"motubrain2": {"observation": observation, "options": options}},
        )

        def infer():
            return stage.forward(request, args).output[0]

        self.assertFalse(infer()["cache"]["hit"])
        self.assertTrue(infer()["cache"]["hit"])
        observation["images"]["head"][0, 0, 0] = 1
        self.assertFalse(infer()["cache"]["hit"])
        observation["state"] = [2, 1]
        self.assertFalse(infer()["cache"]["hit"])
        options["enable_prefix_cache"] = False
        self.assertEqual(infer()["cache"]["mode"], "disabled")
        self.assertEqual(model.encode_observation.call_count, 4)
        self.assertEqual(model.predict.call_count, 5)

    def test_shared_conditioning_cache_budget_disable_and_epoch_invalidation(self):
        import numpy as np
        import torch

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.cache.conditioning import (
            invalidate_conditioning_caches,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
            _nested_tensor_bytes,
        )
        from sglang.multimodal_gen.runtime.pipelines.motubrain2 import (
            Motubrain2ActionStage,
        )

        text_calls = []

        class FakeText:
            def encode(self, prompt):
                text_calls.append(prompt)
                return {"emb": torch.ones(256 * 1024, dtype=torch.float32)}

        class FakeProcessor:
            action_steps = 2
            config = SimpleNamespace(action_dim=2)
            actions = SimpleNamespace(wire_dim=2)
            sparse_history = None

            def __init__(self):
                self.text = FakeText()

            def encode(self, inputs):
                encoded_text = self.text.encode(inputs["instruction"])
                return {
                    "video": torch.ones(256 * 1024, dtype=torch.float32),
                    "text": encoded_text["emb"],
                }

        class FakePolicy:
            device = "cpu"
            model = torch.nn.Linear(1, 1)
            sampling = {"steps": 1}

            def __init__(self):
                self.processor = FakeProcessor()

            def predict(self, inputs, *, rtc=None):
                return {
                    "decoded_action": torch.ones(2, 2),
                    "decoded_valid": torch.ones(2, 2, dtype=torch.bool),
                }

        cfg = Motubrain2PipelineConfig(
            image_keys=("head",),
            state_dim=2,
            output_action_dim=2,
            action_horizon=2,
            text_cache_size=4,
            prefix_cache_max_entries=4,
        )
        model = Motubrain2PolicyModel("tiny", cfg, FakePolicy())
        args = SimpleNamespace(
            pipeline_config=cfg,
            disable_conditioning_cache=True,
            conditioning_cache_max_size_mb=1,
        )
        with patch(
            "sglang.multimodal_gen.runtime.pipelines_core.stages.base.get_global_server_args",
            return_value=args,
        ):
            stage = Motubrain2ActionStage(model, cfg)
        obs = {
            "prompt": "pick block",
            "images": {"head": np.zeros((4, 4, 3), dtype=np.uint8)},
            "state": [0.0, 1.0],
        }
        req = SimpleNamespace(
            request_id="r",
            num_inference_steps=1,
            is_warmup=False,
            generator=None,
            metrics=None,
            extra={
                "motubrain2": {
                    "observation": obs,
                    "options": {
                        "enable_prefix_cache": True,
                        "output_format": "list",
                        "return_timing": False,
                    },
                }
            },
        )
        stage.forward(req, args)
        self.assertEqual(model.text_cache.total_bytes, 0)
        stage.forward(req, args)
        self.assertEqual(len(text_calls), 2)

        args.disable_conditioning_cache = False
        args.conditioning_cache_max_size_mb = 1.5
        stage.forward(req, args)
        self.assertEqual(len(stage.encoded), 0)
        self.assertLessEqual(
            stage._encoded_total_bytes + model.text_cache.total_bytes,
            int(1.5 * 1024 * 1024),
        )

        args.conditioning_cache_max_size_mb = 3
        req.extra["motubrain2"]["observation"] = dict(obs, prompt="epoch-test")
        before = len(text_calls)
        stage.forward(req, args)
        req.extra["motubrain2"]["options"]["enable_prefix_cache"] = False
        stage.forward(req, args)
        self.assertEqual(len(text_calls), before + 2)
        req.extra["motubrain2"]["options"]["enable_prefix_cache"] = True
        stage.forward(req, args)
        self.assertEqual(len(text_calls), before + 2)
        invalidate_conditioning_caches()
        self.assertEqual(len(stage.encoded), 0)
        self.assertEqual(model.text_cache.total_bytes, 0)
        stage.forward(req, args)
        self.assertEqual(len(text_calls), before + 3)

        backing = torch.zeros(1024, dtype=torch.float32)
        self.assertEqual(_nested_tensor_bytes(backing[:3]), 4096)
        self.assertEqual(_nested_tensor_bytes(backing.numpy()[:3]), 4096)
        self.assertEqual(_nested_tensor_bytes([backing, backing.numpy()[:3]]), 4096)
        np_owner = np.zeros(1024, dtype=np.float32)
        self.assertEqual(
            _nested_tensor_bytes([np_owner, torch.from_numpy(np_owner)]),
            4096,
        )
        self.assertEqual(
            _nested_tensor_bytes([np_owner, torch.from_numpy(np_owner[10:13])]),
            4096,
        )
        self.assertEqual(
            _nested_tensor_bytes([np_owner, np.zeros(1024, dtype=np.float32)]),
            8192,
        )
        self.assertEqual(
            _nested_tensor_bytes(np.frombuffer(b"x" * 100, dtype=np.uint8)[:5]),
            100,
        )
        mv = memoryview(bytearray(120))
        self.assertEqual(
            _nested_tensor_bytes(np.frombuffer(mv[10:20], dtype=np.uint8)[:3]),
            120,
        )

    def test_wan_subfolder_and_config_bounds_validation(self):
        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )

        for bad_rtc in (
            {"rtc_enabled": True, "rtc_delay": 1.9},
            {"rtc_enabled": True, "rtc_delay": True},
            {"rtc_enabled": True, "rtc_execute_prefix": 1.5},
            {"rtc_enabled": True, "rtc_execute_prefix": False},
        ):
            with self.subTest(bad_rtc=bad_rtc), self.assertRaises(ValueError):
                Motubrain2PipelineConfig(**bad_rtc).rtc_config()

        for bad_cfg in (
            {"materialize_dtype": "fp16"},
            {"max_sessions": 0},
            {"text_cache_size": -1},
            {"prefix_cache_max_entries": -1},
            {"dit_cache_enabled": "yes"},
            {"inference_seed": 1 << 64},
            {"encoder_offload": "true"},
            {"mxfp8": "true"},
            {"mxfp8": True, "compile": True},
            {"mxfp8": True, "materialize_dtype": "fp32"},
        ):
            with self.subTest(bad_cfg=bad_cfg), self.assertRaises(ValueError):
                Motubrain2PipelineConfig(**bad_cfg).check_pipeline_config()

        import torch

        legacy_cfg = Motubrain2PipelineConfig(
            dit_cache_enabled=None, materialize_dtype=torch.bfloat16
        )
        legacy_cfg.check_pipeline_config()
        self.assertIs(legacy_cfg.dit_cache_enabled, False)
        self.assertIs(legacy_cfg.supports_action_endpoint(), True)
        self.assertIs(legacy_cfg.supports_dynamic_batching(), False)
        self.assertNotIn("supports_action_endpoint", Motubrain2PipelineConfig.__dict__)
        self.assertNotIn("supports_dynamic_batching", Motubrain2PipelineConfig.__dict__)
        meta = legacy_cfg.action_metadata(SimpleNamespace(served_model_name="m"))
        self.assertEqual(meta["runtime"]["materialize_dtype"], "bf16")
        self.assertIs(meta["runtime"]["mxfp8"], False)
        self.assertEqual(meta["runtime"]["weight_precision"], "bf16")
        json.dumps(meta)
        mxfp8_meta = Motubrain2PipelineConfig(mxfp8=True).action_metadata(
            SimpleNamespace(served_model_name="m")
        )
        self.assertIs(mxfp8_meta["runtime"]["mxfp8"], True)
        self.assertEqual(mxfp8_meta["runtime"]["weight_precision"], "mxfp8")

        from sglang.multimodal_gen.registry import get_non_diffusers_pipeline_name

        self.assertEqual(
            get_non_diffusers_pipeline_name("GensPI/Motubrain2.0-Nano-Base"),
            "Motubrain2Pipeline",
        )
        self.assertEqual(
            get_non_diffusers_pipeline_name("GensPI/Motubrain2.0-Base-AgileX-Piper"),
            "Motubrain2Pipeline",
        )

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            profile_payload = {
                "action": {"fields": [{"name": "a", "kind": "absolute"}]},
                "views": [{"name": "head"}],
                "action_steps": 2,
                "latent_frames": 1,
            }

            def make_bundle(
                name: str,
                *,
                action_dim: int = 2,
                nested: bool = False,
                weights: str | None = "model.safetensors",
                with_sampling: bool = True,
                with_profile: bool = False,
                action_steps: int = 2,
            ) -> Path:
                base = root / name if name else root
                base.mkdir(parents=True, exist_ok=True)
                target = base / "policy" if nested else base
                target.mkdir(parents=True, exist_ok=True)
                (target / "config.json").write_text(
                    json.dumps({"action_dim": action_dim})
                )
                if weights is not None:
                    (target / weights).touch()
                if with_sampling:
                    (target / "sampling.json").write_text(
                        json.dumps({"solver": "cm", "steps": 4})
                    )
                if with_profile:
                    (base / "profile.json").write_text(
                        json.dumps({**profile_payload, "action_steps": action_steps})
                    )
                return base

            make_bundle("", action_dim=2, nested=True, with_profile=True)
            partial_root = make_bundle("partial", action_dim=7, weights=None)
            complete_root = make_bundle("complete", action_dim=2)
            wan_dir = root / "Wan2.2-TI2V-5B-Diffusers"
            (wan_dir / "vae").mkdir(parents=True)
            (wan_dir / "vae" / "config.json").write_text(
                json.dumps({"scale_factor_temporal": 4})
            )

            def fake_load_config(source, subfolder=None):
                cfg_path = (
                    Path(source) / subfolder / "config.json"
                    if subfolder
                    else Path(source) / "config.json"
                )
                if not cfg_path.is_file():
                    raise OSError(f"missing {cfg_path}")
                return json.loads(cfg_path.read_text())

            fake_mods = {
                "motubrain2.data.history": SimpleNamespace(SparseHistory=object),
                "motubrain2.data.robot": SimpleNamespace(
                    RobotActionProfile=lambda spec, dim: SimpleNamespace(wire_dim=dim)
                ),
                "motubrain2.inference.sampling": SimpleNamespace(
                    sampling_options=lambda *a: {
                        "sampler": "cm",
                        "steps": 4,
                        "video_shift": 6.0,
                        "action_shift": 1.0,
                    }
                ),
                "diffusers": SimpleNamespace(
                    AutoencoderKLWan=SimpleNamespace(load_config=fake_load_config)
                ),
            }
            cfg = Motubrain2PipelineConfig(wan=str(wan_dir), text_encoder="text")
            with patch.dict(sys.modules, fake_mods):
                cfg.load_serving_profile(str(root))
            self.assertEqual(cfg.temporal_stride, 4)
            self.assertEqual(cfg.resolved_wan_subfolder, "vae")

            from sglang.multimodal_gen.runtime.utils import hf_diffusers_utils

            hub_cfg = Motubrain2PipelineConfig(
                wan=str(wan_dir),
                text_encoder="text",
                profile=str(root / "profile.json"),
            )
            hub_args = SimpleNamespace(
                model_path="GensPI/Motubrain2.0-Distill",
                revision="release",
                num_gpus=1,
                tp_size=1,
                sp_degree=1,
                dp_size=1,
                enable_cfg_parallel=False,
            )
            with (
                patch.dict(sys.modules, fake_mods),
                patch.object(
                    hf_diffusers_utils,
                    "maybe_download_model",
                    return_value=str(root),
                ) as dl_mock,
            ):
                hub_cfg.validate_server_args(hub_args)
                self.assertEqual(
                    hub_cfg.bundle_path("GensPI/Motubrain2.0-Distill"),
                    root / "policy",
                )
            dl_mock.assert_called_once_with(
                "GensPI/Motubrain2.0-Distill",
                revision="release",
                force_diffusers_model=False,
            )
            self.assertEqual(hub_cfg.action_dim, 2)

            repair_cfg = Motubrain2PipelineConfig(
                wan=str(wan_dir),
                text_encoder="text",
                profile=str(root / "profile.json"),
            )
            snap_calls = []

            def fake_snapshot(**kwargs):
                offline = bool(kwargs.get("local_files_only"))
                snap_calls.append(
                    (offline, kwargs.get("revision"), kwargs.get("allow_patterns"))
                )
                return str(partial_root if offline else complete_root)

            with (
                patch.dict(sys.modules, fake_mods),
                patch.object(
                    hf_diffusers_utils,
                    "snapshot_download",
                    side_effect=fake_snapshot,
                ),
            ):
                repaired = repair_cfg.bundle_path(
                    "GensPI/Motubrain2.0-Distill", revision="release"
                )
            self.assertEqual(repaired, complete_root)
            self.assertTrue((repaired / "model.safetensors").is_file())
            self.assertTrue(
                any(not offline and rev == "release" for offline, rev, _ in snap_calls)
            )

            no_sampling_root = make_bundle(
                "no_sampling_rev", action_dim=2, with_sampling=False
            )
            sampling_calls = []

            def fake_sampling_snap(**kwargs):
                offline = bool(kwargs.get("local_files_only"))
                sampling_calls.append((offline, kwargs.get("allow_patterns")))
                return str(no_sampling_root if offline else complete_root)

            sampling_cfg = Motubrain2PipelineConfig(
                wan=str(wan_dir),
                text_encoder="text",
                profile=str(root / "profile.json"),
            )
            with (
                patch.dict(sys.modules, fake_mods),
                patch.object(
                    hf_diffusers_utils,
                    "snapshot_download",
                    side_effect=fake_sampling_snap,
                ),
            ):
                repaired_sampling = sampling_cfg.bundle_path(
                    "GensPI/Motubrain2.0-Distill", revision="release"
                )
            self.assertEqual(repaired_sampling, complete_root)
            self.assertTrue((repaired_sampling / "sampling.json").is_file())
            self.assertTrue(
                any(
                    not offline and patterns and "sampling.json" in patterns
                    for offline, patterns in sampling_calls
                )
            )

            main_root = make_bundle(
                "main_rev", action_dim=7, with_profile=True, action_steps=4
            )
            broken_root = make_bundle(
                "broken_rev", action_dim=11, with_profile=True, action_steps=4
            )
            late_fail_root = make_bundle(
                "late_fail_rev", action_dim=9, with_profile=True, action_steps=1
            )
            no_profile_root = make_bundle(
                "no_profile_rev", action_dim=2, with_profile=False
            )
            with_profile_root = make_bundle(
                "with_profile_rev", action_dim=2, with_profile=True
            )

            rev_map = {
                "release": str(root),
                None: str(main_root),
                "broken": str(broken_root),
                "late_fail": str(late_fail_root),
            }
            reuse_cfg = Motubrain2PipelineConfig(
                wan=str(wan_dir),
                text_encoder="text",
                rtc_enabled=True,
                rtc_execute_prefix=1,
                rtc_delay=1,
            )

            def fake_rev_dl(repo_id, revision=None, **kwargs):
                return rev_map[revision]

            def fail_on_broken_sampling(bundle, *rest):
                if Path(bundle) == broken_root:
                    raise ValueError("broken sampling recipe")
                return {
                    "sampler": "cm",
                    "steps": 4,
                    "video_shift": 6.0,
                    "action_shift": 1.0,
                }

            broken_mods = {
                **fake_mods,
                "motubrain2.inference.sampling": SimpleNamespace(
                    sampling_options=fail_on_broken_sampling
                ),
            }
            with (
                patch.dict(sys.modules, broken_mods),
                patch.object(
                    hf_diffusers_utils,
                    "maybe_download_model",
                    side_effect=fake_rev_dl,
                ),
            ):
                reuse_cfg.validate_server_args(hub_args)
                self.assertEqual(reuse_cfg.action_dim, 2)
                self.assertEqual(reuse_cfg.action_horizon, 2)
                for bad_rev in ("broken", "late_fail"):
                    with self.subTest(bad_rev=bad_rev), self.assertRaises(ValueError):
                        reuse_cfg.validate_server_args(
                            SimpleNamespace(**{**vars(hub_args), "revision": bad_rev})
                        )
                    self.assertEqual(reuse_cfg.action_dim, 2)
                    self.assertEqual(reuse_cfg.action_horizon, 2)
                    reuse_cfg.validate_server_args(hub_args)
                    self.assertEqual(reuse_cfg.action_dim, 2)
                    self.assertEqual(reuse_cfg.action_horizon, 2)
                reuse_cfg.validate_server_args(
                    SimpleNamespace(**{**vars(hub_args), "revision": None})
                )
                self.assertEqual(reuse_cfg.action_dim, 7)

            profile_calls = []

            def fake_profile_snap(**kwargs):
                offline = bool(kwargs.get("local_files_only"))
                profile_calls.append((offline, kwargs.get("allow_patterns")))
                return str(no_profile_root if offline else with_profile_root)

            bundled_cfg = Motubrain2PipelineConfig(
                wan=str(wan_dir),
                text_encoder="text",
            )
            with (
                patch.dict(sys.modules, fake_mods),
                patch.object(
                    hf_diffusers_utils,
                    "snapshot_download",
                    side_effect=fake_profile_snap,
                ),
            ):
                bundled_cfg.validate_server_args(hub_args)
            self.assertEqual(bundled_cfg.action_dim, 2)
            self.assertTrue(
                any(
                    not offline and patterns and "profile.json" in patterns
                    for offline, patterns in profile_calls
                )
            )

            for layout in ("flat", "policy"):
                no_manifest = root / f"mxfp8_no_manifest_{layout}"
                full_manifest = root / f"mxfp8_full_manifest_{layout}"
                for target_dir, with_manifest in (
                    (no_manifest, False),
                    (full_manifest, True),
                ):
                    bdir = target_dir / "policy" if layout == "policy" else target_dir
                    bdir.mkdir(parents=True)
                    (bdir / "config.json").write_text(json.dumps({"action_dim": 2}))
                    (bdir / "model-mxfp8.safetensors").touch()
                    (bdir / "sampling.json").write_text(
                        json.dumps({"solver": "cm", "steps": 4})
                    )
                    if with_manifest:
                        (bdir / "manifest.json").write_text("{}")
                    (target_dir / "profile.json").write_text(
                        json.dumps(
                            {
                                "action": {
                                    "fields": [{"name": "a", "kind": "absolute"}]
                                },
                                "views": [{"name": "head"}],
                                "action_steps": 2,
                                "latent_frames": 1,
                            }
                        )
                    )
                manifest_calls = []

                def fake_manifest_snap(**kwargs):
                    offline = bool(kwargs.get("local_files_only"))
                    manifest_calls.append((offline, kwargs.get("allow_patterns")))
                    return str(no_manifest if offline else full_manifest)

                mx_cfg = Motubrain2PipelineConfig(
                    wan=str(wan_dir),
                    text_encoder="text",
                    mxfp8=True,
                )
                with (
                    self.subTest(mxfp8_manifest_layout=layout),
                    patch.object(
                        hf_diffusers_utils,
                        "snapshot_download",
                        side_effect=fake_manifest_snap,
                    ),
                ):
                    resolved_bundle = mx_cfg.bundle_path(
                        "GensPI/Motubrain2.0-Distill", revision=f"mx-{layout}"
                    )
                expected_bundle = (
                    full_manifest / "policy" if layout == "policy" else full_manifest
                )
                expected_pat = (
                    "policy/manifest.json" if layout == "policy" else "manifest.json"
                )
                self.assertEqual(resolved_bundle, expected_bundle)
                self.assertTrue(
                    any(
                        not offline and patterns and expected_pat in patterns
                        for offline, patterns in manifest_calls
                    )
                )

            import argparse

            from sglang.multimodal_gen.runtime.entrypoints.cli.utils import (
                add_resolved_pipeline_config_cli_args,
            )
            from sglang.multimodal_gen.runtime.entrypoints.motubrain2_backend import (
                _run as motubrain2_backend_run,
            )
            from sglang.multimodal_gen.runtime.server_args import ServerArgs
            from sglang.multimodal_gen.runtime.utils.argparse import (
                FlexibleArgumentParser,
            )

            pos_parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(pos_parser)
            with patch.object(
                sys,
                "argv",
                ["sglang", "serve", "GensPI/Motubrain2.0-Distill", "--mxfp8"],
            ):
                add_resolved_pipeline_config_cli_args(pos_parser)
            pos_ns = pos_parser.parse_args(
                ["--model-path", "GensPI/Motubrain2.0-Distill", "--mxfp8"]
            )
            self.assertIs(pos_ns.mxfp8, True)

            norm_parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(norm_parser)
            with patch.object(sys, "argv", ["pytest"]):
                add_resolved_pipeline_config_cli_args(
                    norm_parser,
                    argv=("--model-path", "GensPI/Motubrain2.0-Distill", "--mxfp8"),
                )
            norm_ns = norm_parser.parse_args(
                ["--model-path", "GensPI/Motubrain2.0-Distill", "--mxfp8"]
            )
            self.assertIs(norm_ns.mxfp8, True)

            from sglang.cli import serve as cli_serve
            from sglang.cli.serve_backends import ServeRequest

            with (
                patch.dict(
                    sys.modules,
                    {
                        "sglang.multimodal_gen.apps.webui": SimpleNamespace(
                            require_gradio_json_redirect=Mock(),
                            run_sgl_diffusion_webui=Mock(),
                        )
                    },
                ),
                patch.object(sys, "argv", ["pytest"]),
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.cli.serve.execute_serve_cmd"
                ) as exec_mock,
            ):
                cli_serve._run_diffusion(
                    ServeRequest(
                        argv=(
                            "--model-path",
                            "GensPI/Motubrain2.0-Distill",
                            "--mxfp8",
                        ),
                        model_path="GensPI/Motubrain2.0-Distill",
                        model_path_is_positional=True,
                    )
                )
            parsed_cli, remaining_cli = exec_mock.call_args.args
            self.assertIs(parsed_cli.mxfp8, True)
            self.assertEqual(remaining_cli, [])

            with (
                patch.dict(sys.modules, fake_mods),
                patch(
                    "sglang.multimodal_gen.runtime.platforms.current_platform.get_device_total_memory",
                    return_value=80 * 1024**3,
                ),
                patch(
                    "sglang.multimodal_gen.runtime.platforms.current_platform.get_available_gpu_memory",
                    return_value=80,
                ),
            ):
                ok_sa = ServerArgs(
                    model_path=str(root),
                    pipeline_class_name="Motubrain2Pipeline",
                    pipeline_config=Motubrain2PipelineConfig(
                        wan=str(wan_dir), text_encoder="text"
                    ),
                )
                self.assertEqual(ok_sa.pipeline_config.action_dim, 2)
                for bad_flag in (
                    {"webui": True},
                    {"disagg_mode": True},
                    {"quantization": "mxfp8"},
                    {"quantization": "fp8"},
                    {"quantization_ignored_layers": ["img_mod"]},
                    {"component_quantizations": {"transformer": "mxfp8"}},
                    {
                        "transformer_weights_path": str(
                            root / "policy" / "model.safetensors"
                        )
                    },
                    {"enable_torch_compile": True},
                ):
                    with self.subTest(bad_flag=bad_flag), self.assertRaises(ValueError):
                        ServerArgs(
                            model_path=str(root),
                            pipeline_class_name="Motubrain2Pipeline",
                            pipeline_config=Motubrain2PipelineConfig(
                                wan=str(wan_dir), text_encoder="text"
                            ),
                            **bad_flag,
                        )

            serve_json = root / "mxfp8_serve.json"
            for configured, flags, expected in (
                (False, [], False),
                (True, [], True),
                (False, ["--mxfp8"], True),
                (False, ["--mxfp"], True),
                (True, ["--mxfp8", "false"], False),
                (True, ["--mxfp8=false"], False),
            ):
                with self.subTest(configured=configured, flags=flags):
                    serve_json.write_text(json.dumps({"mxfp8": configured}))
                    argv = [
                        "--model-path",
                        str(root),
                        "--pipeline-config-path",
                        str(serve_json),
                        *flags,
                    ]
                    with (
                        patch.object(sys, "argv", ["sglang", *argv]),
                        patch.object(ServerArgs, "__post_init__"),
                        patch(
                            "sglang.multimodal_gen.runtime.launch_server.dispatch_launch"
                        ) as launch_mock,
                    ):
                        motubrain2_backend_run(SimpleNamespace(argv=argv))
                        parsed_sa = launch_mock.call_args.args[0]
                    self.assertIs(parsed_sa.pipeline_config.mxfp8, expected)

            flat_cfg_file = root / "flat_false.json"
            flat_cfg_file.write_text(
                json.dumps(
                    {
                        "pipeline_class_name": "Motubrain2Pipeline",
                        "mxfp8": False,
                    }
                )
            )
            flex_parser = FlexibleArgumentParser()
            flex_sub = flex_parser.add_subparsers(dest="subparser")
            serve_sub = flex_sub.add_parser("run")
            serve_sub.add_argument("--config", type=str, default="")
            ServerArgs.add_cli_args(serve_sub)
            flex_argv = [
                "run",
                "--model-path",
                str(root),
                "--config",
                str(flat_cfg_file),
            ]
            with patch.object(sys, "argv", ["sglang", *flex_argv]):
                add_resolved_pipeline_config_cli_args(serve_sub)
                flex_args = flex_parser.parse_args(flex_argv)
            self.assertIs(flex_args.mxfp8, False)

            for legacy_payload in (
                {"model_path": str(root), "video_mxfp8": True},
                {"model_path": str(root), "video_mxfp8_overlay": "overlay.safetensors"},
            ):
                legacy_file = root / "legacy_flat.json"
                legacy_file.write_text(json.dumps(legacy_payload))
                argv = ["--config", str(legacy_file)]
                with (
                    self.subTest(legacy_payload=legacy_payload),
                    patch.object(sys, "argv", ["sglang", *argv]),
                    patch.object(ServerArgs, "__post_init__"),
                    self.assertRaisesRegex(ValueError, "standalone MXFP8"),
                ):
                    motubrain2_backend_run(SimpleNamespace(argv=argv))

    def test_clip_wide_float_scaling_and_independent_native_archive(self):
        import io

        import numpy as np
        import torch
        from PIL import Image
        from safetensors.torch import load

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.configs.sample.motubrain2 import (
            Motubrain2Observation,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.observation import (
            _raw_camera_clip,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )

        dark = np.full((2, 2, 3), 1.0, dtype=np.float32)
        dim = np.full((2, 2, 3), 10.0, dtype=np.float32)
        byte_clip = _raw_camera_clip([dark, dim], "head")
        self.assertEqual(int(byte_clip[0, 0, 0, 0]), 1)
        self.assertEqual(int(byte_clip[1, 0, 0, 0]), 10)

        unit_clip = _raw_camera_clip(
            [
                np.full((2, 2, 3), 0.5, dtype=np.float32),
                np.full((2, 2, 3), 1.0, dtype=np.float32),
            ],
            "head",
        )
        self.assertEqual(int(unit_clip[0, 0, 0, 0]), 128)
        self.assertEqual(int(unit_clip[1, 0, 0, 0]), 255)

        png_buf = io.BytesIO()
        Image.fromarray(np.full((2, 2, 3), 20, dtype=np.uint8)).save(
            png_buf, format="PNG"
        )
        encoded_png = {"b64_json": base64.b64encode(png_buf.getvalue()).decode()}
        raw_arr = np.full((2, 2, 3), 5, dtype=np.uint8)
        mixed_fwd = _raw_camera_clip([raw_arr, encoded_png], "head")
        mixed_rev = _raw_camera_clip([encoded_png, raw_arr], "head")
        self.assertEqual(int(mixed_fwd[0, 0, 0, 0]), 5)
        self.assertEqual(int(mixed_fwd[1, 0, 0, 0]), 20)
        self.assertEqual(int(mixed_rev[0, 0, 0, 0]), 20)
        self.assertEqual(int(mixed_rev[1, 0, 0, 0]), 5)

        shared = torch.ones(2, 2)
        mask = torch.tensor([[True, False], [True, True]], dtype=torch.bool)
        sample = {
            "video": torch.ones(1, 4),
            "action": shared,
            "decoded_action": shared.view(2, 2),
            "decoded_valid": mask,
        }
        policy = SimpleNamespace(
            device="cpu",
            model=torch.nn.Linear(1, 1),
            sampling={"steps": 1},
            processor=SimpleNamespace(
                action_steps=2,
                config=SimpleNamespace(action_dim=2),
                actions=SimpleNamespace(wire_dim=2),
                sparse_history=None,
            ),
            predict=lambda obs, *, rtc=None: sample,
        )
        model = Motubrain2PolicyModel(
            "tiny", Motubrain2PipelineConfig(text_cache_size=0), policy
        )
        obs = Motubrain2Observation(inputs={}, return_native_outputs=True)
        _, native_outputs = model.predict(obs, {}, num_steps=1)
        self.assertEqual(native_outputs["decoded_valid"], mask.tolist())
        loaded = load(base64.b64decode(native_outputs["data"]))
        self.assertTrue(torch.equal(loaded["decoded_valid"], mask))

        all_valid = torch.ones(2, 2, dtype=torch.bool)
        sample["decoded_valid"] = all_valid
        with patch.object(torch.Tensor, "cpu", wraps=torch.Tensor.cpu) as cpu_mock:
            _, none_out = model.predict(
                Motubrain2Observation(inputs={}, return_native_outputs=False),
                {},
                num_steps=1,
            )
            self.assertIsNone(none_out)
            self.assertEqual(cpu_mock.call_count, 0)

    @requires_motubrain
    def test_explicit_rtc_accepts_anchor_without_state_and_respects_native_delay(self):
        import torch

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.configs.sample.motubrain2 import (
            validate_observation_options,
        )

        cfg = Motubrain2PipelineConfig(action_horizon=2, output_action_dim=2)
        base = {"anchor": [1, 2], "future": [[3, 4], [5, 6], [7, 8]]}
        for delay, count in ((0, 0), (1, 1), (100, 2)):
            rtc = validate_observation_options({"rtc": dict(base, delay=delay)}, cfg)
            anchor, locked = rtc.prefix(2, 2)
            self.assertTrue(torch.equal(anchor, torch.tensor([1, 2])))
            self.assertTrue(torch.equal(locked, torch.tensor(base["future"])[:count]))
        empty = validate_observation_options(
            {"state": [0, 0], "rtc": {"future": [], "delay": 0}}, cfg
        )
        self.assertEqual(tuple(empty.prefix(2, 2)[1].shape), (0, 2))
        for bad in (
            {"delay": False},
            {"delay": -1},
            {"delay": 0, "future": []},
            {"delay": 2, "anchor": [1]},
            {"delay": 2, "future": [[1, float("nan")]]},
        ):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_observation_options({"rtc": {**base, **bad}}, cfg)

    def test_session_rng_advances_only_after_a_successful_implicit_request(self):
        import torch

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )

        class Policy(SimpleNamespace):
            def predict(self, observation, *, rtc=None):
                actions = torch.rand(2, 2, generator=self.generator)
                if observation.get("fail"):
                    raise ValueError("failure after drawing noise")
                return {"decoded_action": actions, "decoded_valid": actions.isfinite()}

        policy = Policy(
            device="cpu",
            model=torch.nn.Linear(1, 1),
            sampling={"steps": 1},
            processor=SimpleNamespace(
                action_steps=2,
                config=SimpleNamespace(action_dim=2),
                actions=SimpleNamespace(wire_dim=2),
                sparse_history=None,
            ),
        )
        config = Motubrain2PipelineConfig(text_cache_size=0, max_sessions=2)
        model = Motubrain2PolicyModel("tiny", config, policy)

        def request(
            session_id=None,
            *,
            seed=None,
            reset=False,
            fail=False,
            connection_state=None,
        ):
            from sglang.multimodal_gen.configs.sample.motubrain2 import (
                Motubrain2Observation,
            )

            observation = Motubrain2Observation(
                inputs={"fail": fail}, session_id=session_id, seed=seed, reset=reset
            )
            return model.predict(
                observation, {}, num_steps=1, connection_state=connection_state
            )[0]

        expected = torch.Generator().manual_seed(0)
        first = torch.rand(2, 2, generator=expected)
        second = torch.rand(2, 2, generator=expected)
        explicit_one = torch.rand(2, 2, generator=torch.Generator().manual_seed(1))
        self.assertTrue(torch.equal(request("left"), first))
        self.assertTrue(torch.equal(request("right"), first))
        socket = {}
        self.assertTrue(torch.equal(request("left", connection_state=socket), first))
        self.assertTrue(
            torch.equal(request("left", seed=1, connection_state=socket), explicit_one)
        )
        with self.assertRaisesRegex(ValueError, "after drawing noise"):
            request("left", reset=True, fail=True, connection_state=socket)
        self.assertTrue(torch.equal(request("left", connection_state=socket), second))
        self.assertTrue(torch.equal(request("socket-only", connection_state={}), first))
        self.assertEqual(set(model.sessions), {"left", "right"})
        self.assertTrue(torch.equal(request("left", seed=1), explicit_one))
        for reset in (False, True):
            with self.assertRaisesRegex(ValueError, "after drawing noise"):
                request("left", reset=reset, fail=True)
        self.assertTrue(torch.equal(request("left"), second))
        self.assertTrue(torch.equal(request("right"), second))
        self.assertTrue(torch.equal(request("left", reset=True), first))
        self.assertTrue(torch.equal(request("other"), first))
        self.assertTrue(torch.equal(request("right"), first))
        self.assertTrue(torch.equal(request(), first))
        self.assertTrue(torch.equal(request(), first))

    @requires_motubrain
    def test_partial_wire_chunk_keeps_its_mask_and_is_not_an_rtc_prefix(self):
        import torch
        from safetensors.torch import load

        from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
            Motubrain2PipelineConfig,
        )
        from sglang.multimodal_gen.runtime.models.motubrain2.policy import (
            Motubrain2PolicyModel,
        )

        processor = SimpleNamespace(
            action_steps=2,
            config=SimpleNamespace(action_dim=3),
            actions=SimpleNamespace(wire_dim=2),
            sparse_history=None,
        )
        mask = torch.ones(2, 2, dtype=torch.bool)
        sample = {
            "video": torch.ones(1, 4),
            "action": torch.ones(2, 3),
            "decoded_action": torch.ones(2, 2),
            "decoded_valid": mask,
        }
        observed_rtc = []

        def predict(observation, *, rtc=None):
            observed_rtc.append(rtc)
            return sample

        policy = SimpleNamespace(
            device="cpu",
            model=torch.nn.Linear(1, 1),
            sampling={"steps": 1},
            processor=processor,
            predict=predict,
        )
        config = Motubrain2PipelineConfig(rtc_enabled=True, text_cache_size=0)
        model = Motubrain2PolicyModel("tiny", config, policy)
        from sglang.multimodal_gen.configs.sample.motubrain2 import (
            Motubrain2Observation,
        )

        obs = Motubrain2Observation(inputs={}, session_id="left")

        def request(connection_state):
            return model.predict(
                obs, {}, num_steps=1, connection_state=connection_state
            )

        for state in (None, {}):
            obs.return_native_outputs = False
            self.assertIsNone(request(state)[1])
            mask[0, 1] = False
            with self.assertRaisesRegex(ValueError, "invalid controller"):
                request(state)
            obs.return_native_outputs = True
            _, native_outputs = request(state)
            result = load(base64.b64decode(native_outputs["data"]))
            self.assertTrue(torch.equal(result["decoded_valid"], mask))
            self.assertEqual(result["decoded_valid"].dtype, torch.bool)
            self.assertIsNotNone(observed_rtc[-1])
            mask.fill_(True)
            request(state)
            self.assertIsNone(observed_rtc[-1])


if __name__ == "__main__":
    unittest.main()
