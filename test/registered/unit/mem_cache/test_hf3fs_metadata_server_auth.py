"""Unit tests for API-key authentication on the HF3FS metadata server.

Pure CPU tests: no 3FS deployment, model, or GPU required.
Run with:
    python3 -m pytest test/registered/unit/mem_cache/test_hf3fs_metadata_server_auth.py -v
"""

from unittest.mock import MagicMock, patch

from fastapi.testclient import TestClient

from sglang.srt.mem_cache.storage.hf3fs.mini_3fs_metadata_server import (
    Hf3fsGlobalMetadataClient,
    Hf3fsMetadataServer,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

API_KEY = "test-metadata-api-key"
AUTH_HEADERS = {"Authorization": f"Bearer {API_KEY}"}

INITIALIZE_PAYLOAD = {"num_pages": 2, "namespace": "audit"}
CONFIRM_WRITE_PAYLOAD = {
    "written_keys_to_confirm": [["canary", 1]],
    "pages_to_release": [],
    "namespace": "audit",
}


class TestHf3fsMetadataServerAuth(CustomTestCase):
    METADATA_ROUTES = [
        ("/0/initialize", INITIALIZE_PAYLOAD, 204),
        ("/0/confirm_write", CONFIRM_WRITE_PAYLOAD, 204),
        (
            "/0/exists",
            {"keys": ["canary", "missing"], "namespace": "audit"},
            200,
        ),
        (
            "/0/reserve_and_allocate_page_indices",
            {"keys": [["new-key", ""]], "namespace": "audit"},
            200,
        ),
        (
            "/0/get_page_indices",
            {"keys": ["canary"], "namespace": "audit"},
            200,
        ),
        ("/0/delete_keys", {"keys": ["canary"], "namespace": "audit"}, 204),
        ("/0/clear", {"namespace": "audit"}, 204),
    ]

    def _assert_all_routes_rejected(self, client, headers=None):
        for path, payload, _ in self.METADATA_ROUTES:
            response = client.post(path, json=payload, headers=headers)
            self.assertEqual(response.status_code, 401, path)

    def _assert_metadata_flow_works(self, client, headers=None):
        for path, payload, expected_status in self.METADATA_ROUTES:
            response = client.post(path, json=payload, headers=headers)
            self.assertEqual(response.status_code, expected_status, path)

        response = client.post(
            "/0/exists",
            json={"keys": ["canary", "missing"], "namespace": "audit"},
            headers=headers,
        )
        self.assertEqual(response.json(), {"exists": [False, False]})

    def test_server_without_api_key_keeps_working(self):
        client = TestClient(Hf3fsMetadataServer().app)
        self._assert_metadata_flow_works(client)

    def test_all_routes_require_configured_api_key(self):
        client = TestClient(Hf3fsMetadataServer(api_key=API_KEY).app)

        self._assert_all_routes_rejected(client)
        self._assert_all_routes_rejected(
            client, headers={"Authorization": "Bearer wrong-key"}
        )
        self._assert_all_routes_rejected(
            client, headers={"Authorization": f"Basic {API_KEY}"}
        )
        self._assert_all_routes_rejected(
            client, headers={"Authorization": "Bearer "}
        )

        # With the matching bearer token all operations succeed.
        self._assert_metadata_flow_works(client, headers=AUTH_HEADERS)

    def test_client_sends_bearer_token_only_when_configured(self):
        for api_key, expect_header in [(API_KEY, True), (None, False)]:
            with self.subTest(api_key=api_key):
                client = Hf3fsGlobalMetadataClient(
                    "http://127.0.0.1:18000", api_key=api_key
                )
                response = MagicMock(status_code=204, content=b"")
                with patch.object(
                    client._session, "post", return_value=response
                ) as post:
                    client.initialize(0, 2)

                headers = post.call_args.kwargs["headers"]
                if expect_header:
                    self.assertEqual(headers["Authorization"], f"Bearer {API_KEY}")
                else:
                    self.assertNotIn("Authorization", headers)


if __name__ == "__main__":
    import unittest

    unittest.main()
