# SPDX-License-Identifier: Apache-2.0

import base64
import dataclasses
import http.server
import json
import os
import tempfile
import threading
import unittest
import warnings
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.configs.sample.sampling_params import (
    MediaFieldSpec,
    SamplingParams,
)
from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    admit_media,
    request_media_scope,
)
from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.media_input import (
    save_image_to_path,
)
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import (
    build_sampling_params,
)
from sglang.srt.multimodal.media_budget import MediaBudgetExceeded, media_budget
from sglang.srt.multimodal.media_io import configure_media_url_security


@dataclasses.dataclass
class _CustomStructuredMediaParams(SamplingParams):
    custom_refs: list[dict[str, str]] | str | None = None

    @classmethod
    def video_request_extra_fields(cls) -> frozenset[str]:
        return frozenset({"custom_refs"})

    @classmethod
    def request_media_fields(cls) -> dict[str, MediaFieldSpec]:
        return {
            **super().request_media_fields(),
            "custom_refs": MediaFieldSpec(
                keys=frozenset({"image_path", "audio_path"}),
                localize=True,
            ),
        }


class TestLocalMediaPolicy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.files = tempfile.TemporaryDirectory()
        self.addCleanup(self.files.cleanup)
        self.addCleanup(configure_media_url_security)
        self.root = Path(self.files.name)
        self.allowed = self.root / "allowed"
        self.allowed.mkdir()
        self.image = self.allowed / "frame.png"
        Image.new("RGB", (2, 3)).save(self.image)

    async def test_vertex_request_uses_admitted_image(self):
        configure_media_url_security(allowed_local_media_paths=[str(self.allowed)])
        app = FastAPI()
        app.add_middleware(http_server._ServingHTTPMiddleware)
        app.include_router(http_server.vertex_router)
        snapshot_paths = []
        model_asset = self.root / "operator-image.png"
        Image.new("RGB", (1, 1)).save(model_asset)

        async def inspect_request(req, sampling):
            snapshot_paths.append(Path(sampling.image_path))
            with Image.open(sampling.image_path) as image:
                return list(image.size)

        args = SimpleNamespace(output_path=None, allow_request_lora_paths=False)
        with (
            patch.object(http_server, "get_global_server_args", return_value=args),
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                return_value=args,
            ),
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                side_effect=lambda **kw: SimpleNamespace(
                    **({"image_path": str(model_asset)} | kw)
                ),
            ),
            patch.object(
                http_server,
                "prepare_request",
                side_effect=lambda args, sampling_params: SimpleNamespace(
                    sampling_params=sampling_params
                ),
            ),
            patch.object(
                http_server,
                "forward_to_scheduler",
                AsyncMock(side_effect=inspect_request),
            ),
            patch.object(http_server, "async_scheduler_client", failure_reason=None),
            TestClient(app) as client,
        ):
            args.model_path = "synthetic"

            def post(path):
                return client.post(
                    http_server.VERTEX_ROUTE, json={"instances": [{"image": path}]}
                )

            self.assertEqual(post(str(self.image)).json(), {"predictions": [[2, 3]]})
            self.assertEqual(post(str(model_asset)).status_code, 400)
            self.assertEqual(post(None).json(), {"predictions": [[1, 1]]})
        self.assertEqual(snapshot_paths[1:], [model_asset])
        self.assertNotEqual(snapshot_paths[0], self.image)
        self.assertFalse(snapshot_paths[0].exists())

    async def test_uploaded_file_is_private_to_its_request(self):
        configure_media_url_security(allow_local_files=False)
        with request_media_scope():
            upload = await save_image_to_path(
                self.image.read_bytes(),
                str(self.root / "upload.png"),
                uploads_root=str(self.root),
            )
            self.assertEqual(admit_media(upload), upload)
            with Image.open(upload) as image:
                self.assertEqual(image.size, (2, 3))
            with request_media_scope(), self.assertRaises(HTTPException):
                admit_media(upload)

    async def test_video_job_owns_admitted_clip(self):
        source = self.allowed / "clip.mp4"
        source.write_bytes(b"synthetic clip for a mocked video reader")
        configure_media_url_security(allowed_local_media_paths=[str(source)])
        app = FastAPI()
        app.include_router(video_api.router)
        args = SimpleNamespace(
            model_path="synthetic",
            served_model_name="synthetic",
            output_path=None,
            input_save_path=None,
            pipeline_config=Mock(),
        )
        contract = Mock(prompt_optional=False)
        contract.video_request_extra_fields.return_value = frozenset()
        contract.lower_video_request_kwargs.side_effect = lambda req, kw: kw

        def sampling(**kwargs):
            item = Mock(**kwargs)
            item.expand_video_request_outputs_for_queue.return_value = None
            item.project_video_queued_job_fields.return_value = {}
            return item

        def prepare(**kwargs):
            return SimpleNamespace(
                num_outputs_per_prompt=1, sampling_params=kwargs["sampling_params"]
            )

        with ExitStack() as stack:

            def replace(target, **kwargs):
                return stack.enter_context(patch.object(video_api, target, **kwargs))

            replace("resolve_sampling_params_cls", return_value=contract)
            replace("get_global_server_args", return_value=args)
            replace("request_model_kwargs", return_value={})
            replace("generate_request_id", return_value="synthetic-job")
            replace("maybe_enhance_prompt", new=AsyncMock(return_value="test"))
            replace("prepare_request", side_effect=prepare)
            replace("_video_job_from_sampling", return_value={"id": "synthetic-job"})
            replace("VIDEO_STORE", new=AsyncMock())
            replace("VIDEO_PROGRESS")
            replace("_start_video_job")
            handoff = replace("_dispatch_job_async", new=Mock())
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                    return_value=args,
                )
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                    side_effect=sampling,
                )
            )
            client = stack.enter_context(TestClient(app))

            def post(path):
                return client.post(
                    "/v1/videos", json={"prompt": "test", "video_path": str(path)}
                )

            self.assertEqual(post(self.image).status_code, 400)
            handoff.assert_not_called()
            response = post(source)
            self.assertEqual(response.status_code, 200, response.text)
            self.assertEqual(response.json()["status"], "queued")
            snapshot = Path(handoff.call_args.args[1].sampling_params.video_path)
            try:
                source.write_bytes(b"changed after admission")
                self.assertEqual(
                    snapshot.read_bytes(), b"synthetic clip for a mocked video reader"
                )
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            self.assertFalse(snapshot.exists())

            configure_media_url_security(allow_local_files=False)
            upload = client.post(
                "/v1/videos",
                data={"prompt": "test"},
                files={
                    "video_reference": ("frame.mp4", b"uploaded test clip", "video/mp4")
                },
            )
            self.assertEqual(upload.status_code, 200, upload.text)
            saved = Path(handoff.call_args.args[1].sampling_params.video_path)
            try:
                self.assertEqual(saved.read_bytes(), b"uploaded test clip")
                self.assertEqual(post(saved).status_code, 400)
            finally:
                await handoff.call_args.kwargs["resources"].aclose()

    async def test_default_and_deny_policies(self):
        configure_media_url_security()
        with request_media_scope():
            self.assertEqual(
                Path(admit_media(str(self.image))).read_bytes(), self.image.read_bytes()
            )
        for config in (
            {"allowed_local_media_paths": []},
            {"allowed_media_domains": ["example.test"]},
            {
                "allow_local_files": False,
                "allowed_local_media_paths": [str(self.allowed)],
            },
        ):
            configure_media_url_security(**config)
            with request_media_scope(), self.assertRaises(HTTPException):
                admit_media(str(self.image))

    async def test_declarative_structured_media_admission_and_ssrf_checks(self):
        disallowed = self.root / "secret.png"
        Image.new("RGB", (1, 1)).save(disallowed)
        configure_media_url_security(allowed_local_media_paths=[str(self.allowed)])
        args = SimpleNamespace(
            model_path="synthetic",
            output_path=None,
            disagg_mode=False,
            stage_deployment=None,
        )

        def build(custom_refs):
            return build_sampling_params(
                "req-1",
                sampling_params_cls=_CustomStructuredMediaParams,
                prompt="test",
                custom_refs=custom_refs,
            )

        with (
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                return_value=args,
            ),
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                side_effect=lambda **kw: _CustomStructuredMediaParams(
                    custom_refs=kw.get("custom_refs")
                ),
            ),
            ExitStack() as resources,
        ):
            with request_media_scope(resources):
                admitted = build([{"image_path": str(self.image)}])
                snapshot = Path(admitted.custom_refs[0]["image_path"])
                self.assertNotEqual(snapshot, self.image)
                self.assertEqual(snapshot.read_bytes(), self.image.read_bytes())

                # Disallowed local path rejected both as a list and as a JSON string.
                with self.assertRaises(HTTPException) as err:
                    build([{"image_path": str(disallowed)}])
                self.assertEqual(err.exception.status_code, 400)
                with self.assertRaises(HTTPException) as err:
                    build(json.dumps([{"image_path": str(disallowed)}]))
                self.assertEqual(err.exception.status_code, 400)

                # Private URLs, non-http schemes, and unregistered upload refs rejected.
                for bad in (
                    "http://127.0.0.1:8080/internal.png",
                    "file:///etc/passwd",
                    "upload://missing",
                ):
                    with self.assertRaises(HTTPException) as err:
                        build([{"image_path": bad}])
                    self.assertEqual(err.exception.status_code, 400)

                # Public URLs and data URIs pass admission without event-loop I/O.
                public_url = "https://93.184.216.34/actor.png"
                data_uri = (
                    "data:image/png;base64,"
                    + base64.b64encode(self.image.read_bytes()).decode()
                )
                deferred = build([{"image_path": public_url, "audio_path": data_uri}])
                self.assertEqual(deferred.custom_refs[0]["image_path"], public_url)
                self.assertEqual(deferred.custom_refs[0]["audio_path"], data_uri)
        self.assertFalse(snapshot.exists())

    async def test_localize_structured_media_http_base64_dedup_and_cleanup(self):
        image_bytes = self.image.read_bytes()
        hits = {"actor": 0}

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                if self.path.startswith("/actor.png"):
                    hits["actor"] += 1
                    self.send_response(200)
                    self.send_header("Content-Type", "image/png")
                    self.send_header("Content-Length", str(len(image_bytes)))
                    self.end_headers()
                    self.wfile.write(image_bytes)
                    return
                if self.path == "/playlist.m3u8":
                    self.send_response(200)
                    self.send_header("Content-Type", "application/octet-stream")
                    self.end_headers()
                    self.wfile.write(b"raw-bytes")
                    return
                if self.path.startswith("/redirect-private"):
                    self.send_response(302)
                    self.send_header(
                        "Location",
                        f"http://localhost:{self.server.server_port}/actor.png",
                    )
                    self.end_headers()
                    return
                self.send_response(404)
                self.end_headers()

            def log_message(self, *_):
                pass

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        self.addCleanup(thread.join)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        port = server.server_port

        configure_media_url_security(
            allowed_media_domains=["127.0.0.1"], allow_local_files=False
        )
        scrubbed_env = {
            k: v
            for k, v in os.environ.items()
            if k.lower() not in {"http_proxy", "https_proxy", "all_proxy", "no_proxy"}
        }
        actor_url = f"http://127.0.0.1:{port}/actor.png?X-Amz-Signature=secret-token"
        playlist_url = f"http://127.0.0.1:{port}/playlist.m3u8"
        redirect_url = f"http://127.0.0.1:{port}/redirect-private?sig=secret-marker"
        data_uri = "data:image/png;base64," + base64.b64encode(image_bytes).decode()

        with patch.dict(os.environ, scrubbed_env, clear=True), ExitStack() as resources:
            with media_budget(), request_media_scope(resources):
                params = _CustomStructuredMediaParams(
                    custom_refs=[
                        {"image_path": actor_url, "audio_path": actor_url},
                        {"image_path": data_uri},
                        {"image_path": playlist_url},
                    ]
                )
                req = SimpleNamespace(extra={})
                params.prepare_video_request_for_queue(req)

                self.assertEqual(hits["actor"], 1)
                first_img = Path(params.custom_refs[0]["image_path"])
                first_aud = Path(params.custom_refs[0]["audio_path"])
                decoded_img = Path(params.custom_refs[1]["image_path"])
                playlist_local = Path(params.custom_refs[2]["image_path"])

                self.assertEqual(first_img, first_aud)
                self.assertEqual(first_img.suffix, ".png")
                self.assertEqual(first_img.read_bytes(), image_bytes)
                self.assertEqual(decoded_img.suffix, ".png")
                self.assertEqual(decoded_img.read_bytes(), image_bytes)
                self.assertFalse(playlist_local.name.endswith(".m3u8"))

                # Redirect to non-allowlisted host fails without leaking the URL.
                bad_params = _CustomStructuredMediaParams(
                    custom_refs=[{"image_path": redirect_url}]
                )
                with self.assertRaises(ValueError) as err:
                    bad_params.prepare_video_request_for_queue(
                        SimpleNamespace(extra={})
                    )
                self.assertNotIn("secret-marker", str(err.exception))

            with media_budget(limit=8), request_media_scope(resources):
                oversized = _CustomStructuredMediaParams(
                    custom_refs=[{"image_path": data_uri}]
                )
                with self.assertRaises(MediaBudgetExceeded):
                    oversized.prepare_video_request_for_queue(SimpleNamespace(extra={}))

        for path in (first_img, decoded_img, playlist_local):
            self.assertFalse(path.exists())

    async def test_multipart_media_files_and_named_upload_slots(self):
        configure_media_url_security(allow_local_files=False)
        app = FastAPI()
        app.include_router(video_api.router)
        args = SimpleNamespace(
            model_path="synthetic",
            served_model_name="synthetic",
            output_path=None,
            input_save_path=None,
            disagg_mode=False,
            stage_deployment=None,
            pipeline_config=Mock(),
        )

        def build_params(**kwargs):
            return _CustomStructuredMediaParams(
                custom_refs=kwargs.get("custom_refs"),
                prompt=kwargs.get("prompt", "test"),
            )

        def prepare(**kwargs):
            return SimpleNamespace(
                num_outputs_per_prompt=1,
                sampling_params=kwargs["sampling_params"],
                extra={},
            )

        with ExitStack() as stack:

            def replace(target, **kwargs):
                return stack.enter_context(patch.object(video_api, target, **kwargs))

            replace(
                "resolve_sampling_params_cls", return_value=_CustomStructuredMediaParams
            )
            replace("get_global_server_args", return_value=args)
            replace("generate_request_id", return_value="multipart-job")
            replace("maybe_enhance_prompt", new=AsyncMock(return_value="test"))
            replace("prepare_request", side_effect=prepare)
            replace("_video_job_from_sampling", return_value={"id": "multipart-job"})
            replace("VIDEO_STORE", new=AsyncMock())
            replace("VIDEO_PROGRESS")
            replace("_start_video_job")
            handoff = replace("_dispatch_job_async", new=Mock())
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                    return_value=args,
                )
            )
            stack.enter_context(
                patch(
                    "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                    side_effect=build_params,
                )
            )
            client = stack.enter_context(TestClient(app))

            refs = [
                {"image_path": "upload://actor.png"},
                {"image_path": "upload://1", "audio_path": "upload://voice"},
            ]
            resp = client.post(
                "/v1/videos",
                data={"prompt": "test", "custom_refs": json.dumps(refs)},
                files=[
                    ("media_files", ("actor.png", b"actor-bytes", "image/png")),
                    ("media_files", ("scene.png", b"scene-bytes", "image/png")),
                    ("voice", ("voice.wav", b"voice-bytes", "audio/wav")),
                ],
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            admitted = handoff.call_args.args[1].sampling_params.custom_refs
            p0 = Path(admitted[0]["image_path"])
            p1 = Path(admitted[1]["image_path"])
            p_voice = Path(admitted[1]["audio_path"])
            try:
                self.assertEqual(p0.read_bytes(), b"actor-bytes")
                self.assertEqual(p1.read_bytes(), b"scene-bytes")
                self.assertEqual(p_voice.read_bytes(), b"voice-bytes")
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            self.assertFalse(p0.exists())
            self.assertFalse(p1.exists())
            self.assertFalse(p_voice.exists())

            # Duplicate basename in media_files must reject ambiguous filename lookup.
            dup = client.post(
                "/v1/videos",
                data={
                    "prompt": "test",
                    "custom_refs": json.dumps([{"image_path": "upload://dup.png"}]),
                },
                files=[
                    ("media_files", ("dup.png", b"first", "image/png")),
                    ("media_files", ("dup.png", b"second", "image/png")),
                ],
            )
            self.assertEqual(dup.status_code, 400)
            self.assertIn("Ambiguous upload reference", dup.text)

            # JSON request referencing upload:// fails with 400.
            bad_json = client.post(
                "/v1/videos",
                json={
                    "prompt": "test",
                    "custom_refs": [{"image_path": "upload://actor.png"}],
                },
            )
            self.assertEqual(bad_json.status_code, 400)

            # Undeclared fields (e.g. response field name num_outputs) fail fast with 400.
            for bad_request in (
                {"json": {"prompt": "test", "num_outputs": 2}},
                {"json": {"prompt": "test", "extra_body": {"num_outputs": 2}}},
                {"files": {"prompt": (None, "test"), "num_outputs": (None, "2")}},
                {
                    "files": {
                        "prompt": (None, "test"),
                        "extra_body": (None, json.dumps({"num_outputs": 2})),
                    }
                },
            ):
                bad_field = client.post("/v1/videos", **bad_request)
                self.assertEqual(bad_field.status_code, 400, bad_field.text)
                self.assertIn("num_outputs", bad_field.text)

    def test_health_router_openapi_has_no_duplicate_operation_ids(self):
        app = FastAPI()
        app.include_router(http_server.health_router)
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            schema = app.openapi()
        dup_warnings = [
            str(w.message) for w in caught if "Duplicate Operation ID" in str(w.message)
        ]
        self.assertEqual(dup_warnings, [])
        for path in ("/start_profile", "/stop_profile"):
            self.assertIn("get", schema["paths"][path])
            self.assertIn("post", schema["paths"][path])
