# SPDX-License-Identifier: Apache-2.0

import base64
import io
import unittest
from unittest.mock import patch

from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from sglang.multimodal_gen.runtime.entrypoints.action import motubrain2, protocol
from sglang.srt.multimodal import media_budget


class TestActionMediaBudget(unittest.TestCase):
    def test_json_observation_budget(self):
        buffer = io.BytesIO()
        Image.new("RGB", (2, 2)).save(buffer, format="PNG")
        frame = {"base64": base64.b64encode(buffer.getvalue()).decode()}
        app = FastAPI()
        app.include_router(motubrain2.router)
        app.state.server_args = object()

        async def inspect_images(payload, server_args):
            images = protocol._action_request_to_observation(payload)["images"]
            return {"sizes": [list(image.size) for image in images.values()]}

        with (
            TestClient(app) as client,
            patch.object(motubrain2, "infer_action", inspect_images),
            patch.object(
                motubrain2, "action_generation_response", lambda out, *args, **kw: out
            ),
        ):

            def post(images):
                return client.post(
                    "/v1/actions/generations", json={"input": {"images": images}}
                )

            with media_budget.media_budget(len(buffer.getvalue())):
                self.assertEqual(post({"head": frame}).status_code, 200)
            with media_budget.media_budget(len(buffer.getvalue())):
                response = post({"head": frame, "wrist": frame})
                self.assertEqual(response.status_code, 400)
                self.assertIn("request byte budget", response.json()["detail"])
            with patch.object(media_budget, "MAX_DECODED_BYTES", 11):
                self.assertEqual(post({"head": frame}).status_code, 400)
