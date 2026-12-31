# SPDX-License-Identifier: Apache-2.0
"""Live constraints for HTTP local-media admission, localization, and multipart uploads."""

import base64
import http.server
import io
import json
import os
import tempfile
import threading
import unittest
import urllib.parse
import warnings
import wave
from contextlib import ExitStack, contextmanager
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.configs.sample.cosmos3 import Cosmos3SamplingParams
from sglang.multimodal_gen.configs.sample.cosmos3_multiview import (
    Cosmos3MultiviewSamplingParams,
    validate_multiview_request,
)
from sglang.multimodal_gen.configs.sample.joy_echo import JoyEchoSamplingParams
from sglang.multimodal_gen.configs.sample.longlive2 import LongLive2SamplingParams
from sglang.multimodal_gen.configs.sample.ltx_2 import (
    LTX2SamplingParams,
    LTX23HQSamplingParams,
    LTX23SamplingParams,
)
from sglang.multimodal_gen.configs.sample.magi2 import Magi2SamplingParams
from sglang.multimodal_gen.configs.sample.minimax_h3 import MiniMaxH3SamplingParams
from sglang.multimodal_gen.configs.sample.sampling_params import SamplingParams
from sglang.multimodal_gen.configs.sample.vidu_s3 import ViduS3SamplingParams
from sglang.multimodal_gen.configs.sample.wan import Wan2_2_S2V_14B_SamplingParam
from sglang.multimodal_gen.configs.task_type import ModelTaskType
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
    _validate_remote_media_paths,
    build_sampling_params,
)
from sglang.multimodal_gen.runtime.pipelines_core.schedule_batch import Req
from sglang.srt.multimodal.media_budget import MediaBudgetExceeded, media_budget
from sglang.srt.multimodal.media_io import configure_media_url_security


def _make_wav_bytes(seconds: float = 1.0, sample_rate: int = 8000) -> bytes:
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wav:
        wav.setnchannels(1)
        wav.setsampwidth(2)
        wav.setframerate(sample_rate)
        wav.writeframes(b"\x00\x00" * round(sample_rate * seconds))
    return buf.getvalue()


class TestLocalMediaPolicy(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        self.files = tempfile.TemporaryDirectory()
        self.addCleanup(self.files.cleanup)
        self.addCleanup(configure_media_url_security)
        self.root = Path(self.files.name)
        self.allowed = self.root / "allowed"
        self.allowed.mkdir()
        self.image = self.allowed / "frame.png"
        Image.new("RGB", (64, 64)).save(self.image)

    @contextmanager
    def _video_client(
        self,
        *,
        sampling_params_cls,
        build_params,
        input_save_path: str | None = None,
        prepare_fn=None,
    ):
        app = FastAPI()
        app.include_router(video_api.router)
        args = SimpleNamespace(
            model_path="synthetic",
            served_model_name="synthetic",
            output_path=None,
            input_save_path=input_save_path,
            disagg_mode=False,
            stage_deployment=None,
            pipeline_config=Mock(),
        )

        def default_prepare(**kwargs):
            sp = kwargs["sampling_params"]
            if isinstance(sp, SamplingParams):
                return Req(sampling_params=sp)
            return SimpleNamespace(
                num_outputs_per_prompt=1,
                sampling_params=sp,
                prompt=getattr(sp, "prompt", "test"),
                seed=getattr(sp, "seed", 42),
                image_path=getattr(sp, "image_path", None),
                video_path=getattr(sp, "video_path", None),
                audio_path=getattr(sp, "audio_path", None),
                pose_video_path=getattr(sp, "pose_video_path", None),
                reference_images=getattr(sp, "reference_images", []),
                reference_timeline=getattr(sp, "reference_timeline", None),
                extra={},
            )

        with ExitStack() as stack:

            def replace(target, **kwargs):
                return stack.enter_context(patch.object(video_api, target, **kwargs))

            replace("resolve_sampling_params_cls", return_value=sampling_params_cls)
            replace("get_global_server_args", return_value=args)
            replace("generate_request_id", return_value="synthetic-job")
            replace("maybe_enhance_prompt", new=AsyncMock(return_value="test"))
            replace("prepare_request", side_effect=prepare_fn or default_prepare)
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
                    side_effect=build_params,
                )
            )
            client = stack.enter_context(TestClient(app))
            yield client, handoff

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

            self.assertEqual(post(str(self.image)).json(), {"predictions": [[64, 64]]})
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
                self.assertEqual(image.size, (64, 64))
            with request_media_scope(), self.assertRaises(HTTPException):
                admit_media(upload)

    async def test_video_job_owns_admitted_clip(self):
        source = self.allowed / "clip.mp4"
        source.write_bytes(b"synthetic clip for a mocked video reader")
        configure_media_url_security(allowed_local_media_paths=[str(source)])
        contract = Mock(prompt_optional=False)
        contract.video_request_extra_fields.return_value = frozenset()
        contract.lower_video_request_kwargs.side_effect = lambda req, kw: kw

        def sampling(**kwargs):
            item = Mock(**kwargs)
            item.expand_video_request_outputs_for_queue.return_value = None
            item.project_video_queued_job_fields.return_value = {}
            return item

        with (
            patch.object(video_api, "request_model_kwargs", return_value={}),
            self._video_client(sampling_params_cls=contract, build_params=sampling) as (
                client,
                handoff,
            ),
        ):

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

    async def test_minimax_h3_file_uri_and_structured_ssrf_through_video_endpoint(self):
        """MiniMax-H3 file:// URIs must pass when allowlisted and fail 400 when denied."""
        disallowed = self.root / "secret.png"
        Image.new("RGB", (1, 1)).save(disallowed)
        configure_media_url_security(allowed_local_media_paths=[str(self.allowed)])

        def build_h3(**kwargs):
            sp = MiniMaxH3SamplingParams(
                prompt=kwargs.get("prompt", "test"),
                task=kwargs.get("task"),
                conditions=kwargs.get("conditions"),
                target=kwargs.get("target"),
            )
            sp.prepare_video_request_for_queue = Mock()
            sp.expand_video_request_outputs_for_queue = Mock(return_value=None)
            sp.project_video_queued_job_fields = Mock(return_value={})
            return sp

        with self._video_client(
            sampling_params_cls=MiniMaxH3SamplingParams, build_params=build_h3
        ) as (client, handoff):

            def post_h3(conditions):
                return client.post(
                    "/v1/videos",
                    json={
                        "prompt": "test",
                        "task": "fl2va",
                        "conditions": conditions,
                        "target": {
                            "short_edge": 512,
                            "aspect_ratio": "16:9",
                            "duration_seconds": 5.0,
                        },
                    },
                )

            # Allowlisted file:// URI succeeds and is snapshotted to a local temp file.
            ok = post_h3(
                [
                    {
                        "type": "image",
                        "role": "first_frame",
                        "uri": f"file://{self.image}",
                    }
                ]
            )
            self.assertEqual(ok.status_code, 200, ok.text)
            snapshot = Path(
                handoff.call_args.args[1].sampling_params.conditions[0]["uri"]
            )
            try:
                self.assertNotEqual(snapshot, self.image)
                self.assertEqual(snapshot.read_bytes(), self.image.read_bytes())
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            self.assertFalse(snapshot.exists())

            # Denied local file:// URIs, remote-host file:// URIs, private URLs,
            # and disallowed JSON-string structured values all fail with 400.
            for bad_conditions in (
                [
                    {
                        "type": "image",
                        "role": "first_frame",
                        "uri": f"file://{disallowed}",
                    }
                ],
                [{"type": "image", "role": "first_frame", "uri": "file:///etc/passwd"}],
                [
                    {
                        "type": "image",
                        "role": "first_frame",
                        "uri": "file://remote.example/frame.png",
                    }
                ],
                [
                    {
                        "type": "image",
                        "role": "first_frame",
                        "uri": "http://127.0.0.1:8080/internal.png",
                    }
                ],
                [{"type": "image", "role": "first_frame", "uri": "upload://missing"}],
                json.dumps(
                    [{"type": "image", "role": "first_frame", "uri": str(disallowed)}]
                ),
            ):
                resp = post_h3(bad_conditions)
                self.assertEqual(resp.status_code, 400, resp.text)

    def test_inline_media_validation_does_not_populate_url_parser_cache(self):
        """Inline data/base64 media must not be retained in urllib.parse caches."""
        urllib.parse.clear_cache()
        if hasattr(urllib.parse.urlsplit, "cache_clear"):
            urllib.parse.urlsplit.cache_clear()
        payload = base64.b64encode(b"x" * 2048).decode()
        data_uri = f"data:image/png;base64,{payload}"
        base64_uri = f"base64://{payload}"

        _validate_remote_media_paths(
            {
                "image_path": data_uri,
                "video_path": "iVBORw0KGgo" + payload,
                "conditions": [
                    {"uri": data_uri},
                    {"uri": base64_uri},
                ],
            },
            media_fields=MiniMaxH3SamplingParams.request_media_fields(),
        )

        if hasattr(urllib.parse.urlsplit, "cache_info"):
            self.assertEqual(urllib.parse.urlsplit.cache_info().currsize, 0)
        self.assertEqual(len(getattr(urllib.parse, "_parse_cache", {})), 0)

    def test_structured_media_admission_preserves_json_text_in_non_media_fields(self):
        """JSON text inside non-media fields like multiview.views[].prompt must stay a str."""
        control = self.allowed / "control.mp4"
        control.write_bytes(b"fake-control-video")
        configure_media_url_security(allowed_local_media_paths=[str(self.allowed)])
        args = SimpleNamespace(
            model_path="synthetic",
            output_path=None,
            disagg_mode=False,
            stage_deployment=None,
        )
        json_prompt = '{"scene": "a tree-lined road"}'
        raw_multiview = {
            "views": [
                {
                    "camera_key": "front",
                    "control_path": str(control),
                    "prompt": json_prompt,
                }
            ]
        }

        with (
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.get_global_server_args",
                return_value=args,
            ),
            patch(
                "sglang.multimodal_gen.runtime.entrypoints.openai.utils.SamplingParams.from_user_sampling_params_args",
                side_effect=lambda **kw: Cosmos3MultiviewSamplingParams(
                    multiview=kw.get("multiview")
                ),
            ),
            ExitStack() as resources,
            request_media_scope(resources),
        ):
            for candidate in (raw_multiview, json.dumps(raw_multiview)):
                params = build_sampling_params(
                    "req-mv",
                    sampling_params_cls=Cosmos3MultiviewSamplingParams,
                    multiview=candidate,
                )
                views = validate_multiview_request(params.multiview)
                self.assertEqual(views[0]["prompt"], json_prompt)
                self.assertIsInstance(views[0]["prompt"], str)
                self.assertNotEqual(views[0]["control_path"], str(control))

    async def test_vidu_s3_avatar_localizes_remote_timeline_and_cleans_up(self):
        """Vidu S3 Avatar must localize remote HTTP/inline media before probing local files."""
        image_bytes = self.image.read_bytes()
        wav_bytes = _make_wav_bytes(1.0)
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
                    self.wfile.write(image_bytes)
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
        audio_uri = "data:audio/wav;base64," + base64.b64encode(wav_bytes).decode()

        def build_vidu(**kwargs):
            return ViduS3SamplingParams(
                task_type=ModelTaskType.S2V,
                prompt=kwargs.get("prompt", "talk"),
                image_path=kwargs.get("image_path"),
                audio_path=kwargs.get("audio_path"),
                reference_timeline=kwargs.get("reference_timeline"),
                num_frames=25,
            )

        with (
            patch.dict(os.environ, scrubbed_env, clear=True),
            self._video_client(
                sampling_params_cls=ViduS3SamplingParams, build_params=build_vidu
            ) as (client, handoff),
        ):
            resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "talk",
                    "input_reference": actor_url,
                    "audio_path": audio_uri,
                    "reference_timeline": [
                        {"start": 0, "images": [actor_url, playlist_url]}
                    ],
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(hits["actor"], 1)
            batch = handoff.call_args.args[1]
            sp = batch.sampling_params
            portrait_local = Path(sp.image_path)
            audio_local = Path(sp.audio_path)
            timeline_imgs = [Path(p) for p in sp.reference_timeline[0]["images"]]
            try:
                self.assertEqual(portrait_local, timeline_imgs[0])
                self.assertEqual(portrait_local.suffix, ".png")
                self.assertEqual(portrait_local.read_bytes(), image_bytes)
                self.assertEqual(audio_local.suffix, ".wav")
                self.assertEqual(audio_local.read_bytes(), wav_bytes)
                self.assertFalse(timeline_imgs[1].name.endswith(".m3u8"))
                self.assertEqual(len(batch.extra["avatar_reference_changes"]), 1)
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            for path in (portrait_local, audio_local, timeline_imgs[1]):
                self.assertFalse(path.exists())

            # Redirect to non-allowlisted host fails without leaking the URL.
            bad_resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "talk",
                    "input_reference": redirect_url,
                    "audio_path": audio_uri,
                },
            )
            self.assertEqual(bad_resp.status_code, 400)
            self.assertNotIn("secret-marker", bad_resp.text)

        # Oversized inline base64 trips media_budget.
        with (
            patch.dict(os.environ, scrubbed_env, clear=True),
            ExitStack() as resources,
            media_budget(limit=8),
            request_media_scope(resources),
        ):
            oversized = build_vidu(
                image_path=str(self.image),
                audio_path=audio_uri,
            )
            with self.assertRaises(MediaBudgetExceeded):
                oversized.prepare_video_request_for_queue(
                    SimpleNamespace(extra={}, prompt="talk")
                )

    async def test_wan_s2v_inline_media_named_upload_and_reference_url_alias(self):
        """Wan S2V must localize inline data URIs and preserve upload:// over UploadFile."""
        configure_media_url_security(allow_local_files=False)
        image_bytes = self.image.read_bytes()
        wav_bytes = _make_wav_bytes(0.5)
        pose_bytes = b"fake-pose-mp4"
        persistent_inputs = self.root / "persistent_inputs"
        persistent_inputs.mkdir()

        def build_wan(**kwargs):
            return Wan2_2_S2V_14B_SamplingParam(
                prompt=kwargs.get("prompt", "speak"),
                image_path=kwargs.get("image_path"),
                audio_path=kwargs.get("audio_path"),
                pose_video_path=kwargs.get("pose_video_path"),
            )

        with self._video_client(
            sampling_params_cls=Wan2_2_S2V_14B_SamplingParam,
            build_params=build_wan,
            input_save_path=str(persistent_inputs),
        ) as (client, handoff):
            # 1. Inline data: audio and pose video are materialized to local files.
            inline_resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "speak",
                    "input_reference": "data:image/png;base64,"
                    + base64.b64encode(image_bytes).decode(),
                    "audio_path": "data:audio/wav;base64,"
                    + base64.b64encode(wav_bytes).decode(),
                    "pose_video_path": "data:video/mp4;base64,"
                    + base64.b64encode(pose_bytes).decode(),
                },
            )
            self.assertEqual(inline_resp.status_code, 200, inline_resp.text)
            batch = handoff.call_args.args[1]
            img_p = Path(batch.image_path)
            aud_p = Path(batch.audio_path)
            pose_p = Path(batch.pose_video_path)
            try:
                self.assertEqual(img_p.read_bytes(), image_bytes)
                self.assertEqual(aud_p.read_bytes(), wav_bytes)
                self.assertEqual(pose_p.read_bytes(), pose_bytes)
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            self.assertFalse(img_p.exists())
            self.assertFalse(aud_p.exists())
            self.assertFalse(pose_p.exists())
            self.assertEqual(list(persistent_inputs.iterdir()), [])

            # 2. Named upload matching declared field (pose_video_path) resolves
            # upload://pose_video_path to a str path (not UploadFile), reference_url
            # accepts upload://portrait.png, and unreferenced attachments never leak
            # into persistent input_save_path.
            mp_resp = client.post(
                "/v1/videos",
                data={
                    "prompt": "speak",
                    "reference_url": "upload://portrait.png",
                    "extra_params": json.dumps(
                        {
                            "audio_path": "upload://1",
                            "pose_video_path": "upload://pose_video_path",
                        }
                    ),
                },
                files=[
                    ("media_files", ("portrait.png", image_bytes, "image/png")),
                    ("media_files", ("speech.wav", wav_bytes, "audio/wav")),
                    ("pose_video_path", ("pose.mp4", pose_bytes, "video/mp4")),
                    (
                        "unused_typo",
                        ("junk.bin", b"unreferenced", "application/octet-stream"),
                    ),
                ],
            )
            self.assertEqual(mp_resp.status_code, 200, mp_resp.text)
            batch = handoff.call_args.args[1]
            self.assertIsInstance(batch.sampling_params.pose_video_path, str)
            p_img = Path(batch.sampling_params.image_path)
            p_aud = Path(batch.sampling_params.audio_path)
            p_pose = Path(batch.sampling_params.pose_video_path)
            try:
                self.assertEqual(p_img.read_bytes(), image_bytes)
                self.assertEqual(p_aud.read_bytes(), wav_bytes)
                self.assertEqual(p_pose.read_bytes(), pose_bytes)
                # Nothing written into persistent input_save_path.
                self.assertEqual(list(persistent_inputs.iterdir()), [])
            finally:
                await handoff.call_args.kwargs["resources"].aclose()
            self.assertFalse(p_img.exists())
            self.assertFalse(p_aud.exists())
            self.assertFalse(p_pose.exists())

            # 3. Duplicate basename in media_files rejects ambiguous lookup and
            # leaves no files in persistent input_save_path.
            dup = client.post(
                "/v1/videos",
                data={
                    "prompt": "speak",
                    "reference_url": "upload://dup.png",
                },
                files=[
                    ("media_files", ("dup.png", b"first", "image/png")),
                    ("media_files", ("dup.png", b"second", "image/png")),
                ],
            )
            self.assertEqual(dup.status_code, 400)
            self.assertIn("Ambiguous upload reference", dup.text)
            self.assertEqual(list(persistent_inputs.iterdir()), [])

            # 4. Rejected request after staging attachments leaves no files behind.
            rejected = client.post(
                "/v1/videos",
                data={
                    "prompt": "speak",
                    "reference_url": "upload://portrait.png",
                    "width": "-1",
                },
                files=[
                    ("media_files", ("portrait.png", image_bytes, "image/png")),
                ],
            )
            self.assertEqual(rejected.status_code, 400)
            self.assertEqual(list(persistent_inputs.iterdir()), [])

            # 5. JSON request referencing upload:// fails with 400.
            bad_json = client.post(
                "/v1/videos",
                json={"prompt": "speak", "audio_path": "upload://portrait.png"},
            )
            self.assertEqual(bad_json.status_code, 400)

            # 6. Undeclared fields and unsupported multipart extra containers fail 400.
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
                {
                    "files": {
                        "prompt": (None, "test"),
                        "extra_json": (None, json.dumps({"num_outputs": 2})),
                    }
                },
            ):
                bad_field = client.post("/v1/videos", **bad_request)
                self.assertEqual(bad_field.status_code, 400, bad_field.text)

    async def test_video_endpoint_forwards_declared_subclass_fields_and_rejects_unknown(
        self,
    ):
        """Video requests must accept and forward declared subclass fields while rejecting undeclared ones."""

        def build_joy_echo(**kwargs):
            return JoyEchoSamplingParams(
                prompt=kwargs.get("prompt", "test"),
                enable_memory_bank=kwargs.get("enable_memory_bank", True),
            )

        with self._video_client(
            sampling_params_cls=JoyEchoSamplingParams, build_params=build_joy_echo
        ) as (client, handoff):
            for request_kwargs in (
                {"json": {"prompt": "test", "enable_memory_bank": False}},
                {
                    "files": {
                        "prompt": (None, "test"),
                        "enable_memory_bank": (None, "false"),
                    }
                },
            ):
                resp = client.post("/v1/videos", **request_kwargs)
                self.assertEqual(resp.status_code, 200, resp.text)
                sp = handoff.call_args.args[1].sampling_params
                self.assertIs(sp.enable_memory_bank, False)
                await handoff.call_args.kwargs["resources"].aclose()

            for forbidden in (
                {"prompt": "test", "reset_memory_bank": False},
                {"prompt": "test", "enable_memory_banks": False},
            ):
                rejected = client.post("/v1/videos", json=forbidden)
                self.assertEqual(rejected.status_code, 400, rejected.text)

            bad_type = client.post(
                "/v1/videos", json={"prompt": "test", "enable_memory_bank": "nope"}
            )
            self.assertEqual(bad_type.status_code, 400, bad_type.text)

        def build_magi2(**kwargs):
            return Magi2SamplingParams(
                prompt=kwargs.get("prompt", "test"),
                generate_audio=kwargs.get("generate_audio", True),
                refiner_num_inference_steps=kwargs.get(
                    "refiner_num_inference_steps", 5
                ),
            )

        with self._video_client(
            sampling_params_cls=Magi2SamplingParams, build_params=build_magi2
        ) as (client, handoff):
            resp = client.post(
                "/v1/videos",
                json={
                    "prompt": "test",
                    "generate_audio": False,
                    "refiner_num_inference_steps": 1,
                },
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            batch = handoff.call_args.args[1]
            self.assertEqual(batch.sampling_params.refiner_num_inference_steps, 1)
            self.assertIs(batch.generate_audio, False)
            await handoff.call_args.kwargs["resources"].aclose()

            bad_audio = client.post(
                "/v1/videos", json={"prompt": "test", "generate_audio": "nope"}
            )
            self.assertEqual(bad_audio.status_code, 400, bad_audio.text)

            wrong_model = client.post(
                "/v1/videos", json={"prompt": "test", "enable_memory_bank": False}
            )
            self.assertEqual(wrong_model.status_code, 400, wrong_model.text)
            self.assertIn("enable_memory_bank", wrong_model.text)

        with self._video_client(
            sampling_params_cls=SamplingParams,
            build_params=lambda **kw: SamplingParams(prompt=kw.get("prompt", "test")),
        ) as (client, _):
            for field_name, value in (
                ("enable_memory_bank", False),
                ("use_diffusion_decoder", True),
            ):
                rejected = client.post(
                    "/v1/videos", json={"prompt": "test", field_name: value}
                )
                self.assertEqual(rejected.status_code, 400, rejected.text)
                self.assertIn(field_name, rejected.text)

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

    async def test_ltx2_admission_and_multipart_typed_list_parsing(self):
        """LTX-2 must reject unsupported audio/skip-step values, and multipart name[] fields must honor declared element types."""
        with self.assertRaises(ValueError):
            LTX2SamplingParams(generate_audio=False)
        for bad_strength in (float("nan"), float("inf"), True):
            with self.assertRaises(ValueError):
                LTX23HQSamplingParams(distilled_lora_strength_stage_1=bad_strength)
            with self.assertRaises(ValueError):
                LTX23HQSamplingParams(distilled_lora_strength_stage_2=bad_strength)

        def build_ltx23(**kwargs):
            return LTX23SamplingParams(
                prompt=kwargs.get("prompt", "test"),
                video_skip_step=kwargs.get("video_skip_step", 0),
                audio_skip_step=kwargs.get("audio_skip_step", 0),
                video_stg_blocks=kwargs.get("video_stg_blocks", [28]),
                audio_stg_blocks=kwargs.get("audio_stg_blocks", [28]),
            )

        with self._video_client(
            sampling_params_cls=LTX23SamplingParams, build_params=build_ltx23
        ) as (client, handoff):
            resp = client.post(
                "/v1/videos",
                files=[
                    ("prompt", (None, "test")),
                    ("video_stg_blocks[]", (None, "28")),
                    ("video_stg_blocks[]", (None, "30")),
                    ("video_skip_step", (None, "2")),
                ],
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            sp = handoff.call_args.args[1].sampling_params
            self.assertEqual(sp.video_stg_blocks, [28, 30])
            self.assertEqual(sp.video_skip_step, 2)
            await handoff.call_args.kwargs["resources"].aclose()

            for payload in (
                {"prompt": "test", "generate_audio": False},
                {"prompt": "test", "video_skip_step": -1},
                {"prompt": "test", "audio_skip_step": -1},
                {"prompt": "test", "video_skip_step": 1.5},
                {"prompt": "test", "audio_skip_step": True},
                {"prompt": "test", "video_stg_blocks": [-1]},
            ):
                bad = client.post("/v1/videos", json=payload)
                self.assertEqual(bad.status_code, 400, bad.text)

            for bad_item in ("abc", "true", "28.5"):
                bad_mp = client.post(
                    "/v1/videos",
                    files=[
                        ("prompt", (None, "test")),
                        ("video_stg_blocks[]", (None, bad_item)),
                    ],
                )
                self.assertEqual(bad_mp.status_code, 400, bad_mp.text)

        def build_longlive2(**kwargs):
            return LongLive2SamplingParams(
                prompt=kwargs.get("prompt", "test"),
                shot_prompts=kwargs.get("shot_prompts"),
                shot_durations=kwargs.get("shot_durations"),
            )

        with self._video_client(
            sampling_params_cls=LongLive2SamplingParams, build_params=build_longlive2
        ) as (client, handoff):
            resp = client.post(
                "/v1/videos",
                files=[
                    ("prompt", (None, "test")),
                    ("shot_prompts[]", (None, "1984")),
                    ("shot_prompts[]", (None, '{"scene": "rain"}')),
                    ("shot_durations[]", (None, "2")),
                    ("shot_durations[]", (None, "3")),
                ],
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            sp = handoff.call_args.args[1].sampling_params
            self.assertEqual(sp.shot_prompts, ["1984", '{"scene": "rain"}'])
            self.assertEqual(sp.shot_durations, [2, 3])
            await handoff.call_args.kwargs["resources"].aclose()

        def build_cosmos3(**kwargs):
            return Cosmos3SamplingParams(
                prompt=kwargs.get("prompt", "test"),
                guidance_interval=kwargs.get("guidance_interval"),
            )

        with self._video_client(
            sampling_params_cls=Cosmos3SamplingParams, build_params=build_cosmos3
        ) as (client, handoff):
            resp = client.post(
                "/v1/videos",
                files=[
                    ("prompt", (None, "test")),
                    ("guidance_interval[]", (None, "400")),
                    ("guidance_interval[]", (None, "1000")),
                ],
            )
            self.assertEqual(resp.status_code, 200, resp.text)
            self.assertEqual(
                handoff.call_args.args[1].sampling_params.guidance_interval,
                [400.0, 1000.0],
            )
            await handoff.call_args.kwargs["resources"].aclose()
