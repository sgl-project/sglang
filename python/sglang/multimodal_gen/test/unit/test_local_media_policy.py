# SPDX-License-Identifier: Apache-2.0

import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from fastapi import FastAPI, HTTPException
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.runtime.entrypoints import http_server
from sglang.multimodal_gen.runtime.entrypoints.local_media import (
    admit_media,
    request_media_scope,
)
from sglang.multimodal_gen.runtime.entrypoints.openai import video_api
from sglang.multimodal_gen.runtime.entrypoints.openai.utils import save_image_to_path
from sglang.srt.multimodal.media_io import configure_media_url_security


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
        configure_media_url_security(
            allow_local_files=True, allowed_local_media_paths=[str(self.allowed)]
        )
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
        configure_media_url_security(
            allow_local_files=True, allowed_local_media_paths=[str(source)]
        )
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

    async def test_local_access_and_deny_policies(self):
        configure_media_url_security(allow_local_files=True)
        with request_media_scope():
            self.assertEqual(
                Path(admit_media(str(self.image))).read_bytes(), self.image.read_bytes()
            )
        for config in (
            {"allow_local_files": True, "allowed_local_media_paths": []},
            {"allow_local_files": True, "allowed_media_domains": ["example.test"]},
            {
                "allow_local_files": False,
                "allowed_local_media_paths": [str(self.allowed)],
            },
        ):
            configure_media_url_security(**config)
            with request_media_scope(), self.assertRaises(HTTPException):
                admit_media(str(self.image))
