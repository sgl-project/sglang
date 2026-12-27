"""Unit tests for srt/connector/redis.py credential handling"""

import sys
import types
import unittest
from unittest.mock import MagicMock, patch

from sglang.srt.connector.redis import RedisConnector
from sglang.srt.utils.common import redact_url_credentials
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=3, suite="base-a-test-cpu")


def _fake_base_init(self, url):
    """Minimal stand-in for BaseConnector.__init__: skip the temp
    directory and signal-handler registration. Marking the connector
    closed makes __del__ a no-op (the connection is a mock anyway)."""
    self.closed = True


def _make_connector(url):
    """Build a RedisConnector with a fake redis module injected into
    sys.modules (redis is an optional dependency, so the tests must not
    import it); returns (connector, mock Redis constructor)."""
    fake_redis = MagicMock()
    with patch(
        "sglang.srt.connector.base_connector.BaseConnector.__init__",
        _fake_base_init,
    ):
        with patch.dict(sys.modules, {"redis": fake_redis}):
            connector = RedisConnector(url)
    return connector, fake_redis.Redis


class TestRedisCredentials(CustomTestCase):
    def test_password_is_passed_to_the_client(self):
        """redis://:password@host is the standard way to pass an AUTH
        password (empty username)."""
        _, client = _make_connector("redis://:secret@localhost:6379/model")

        self.assertEqual(client.call_args.kwargs["password"], "secret")
        self.assertIsNone(client.call_args.kwargs["username"])

    def test_username_and_password_are_passed_to_the_client(self):
        """ACL credentials (Redis 6+) travel as username:password."""
        _, client = _make_connector("redis://alice:secret@localhost:6379/model")

        self.assertEqual(client.call_args.kwargs["username"], "alice")
        self.assertEqual(client.call_args.kwargs["password"], "secret")

    def test_credentials_are_percent_decoded(self):
        """urlparse does not decode credentials; special characters such
        as "@" or ":" must be percent-encoded in the URL and decoded
        before reaching the client, matching redis-py's from_url."""
        _, client = _make_connector(
            "redis://%40lice:p%40ss%3Aword@localhost:6379/model"
        )

        self.assertEqual(client.call_args.kwargs["username"], "@lice")
        self.assertEqual(client.call_args.kwargs["password"], "p@ss:word")

    def test_urls_without_credentials_pass_none(self):
        """Backwards compatibility: bare URLs must not authenticate."""
        connector, client = _make_connector("redis://localhost:6379/model")

        self.assertIsNone(client.call_args.kwargs["username"])
        self.assertIsNone(client.call_args.kwargs["password"])
        self.assertEqual(connector.model_name, "model")

    def test_host_port_and_model_name_are_unchanged(self):
        """Credentials must not disturb the host, port, or the model
        namespace taken from the URL path."""
        connector, client = _make_connector(
            "redis://alice:secret@localhost:6379/my-model"
        )

        self.assertEqual(client.call_args.kwargs["host"], "localhost")
        self.assertEqual(client.call_args.kwargs["port"], 6379)
        self.assertEqual(connector.model_name, "my-model")


class TestURLCredentialRedaction(CustomTestCase):
    """The redaction used by every display of a connector URL: the
    credentials stay with the connector, the userinfo does not travel."""

    def test_strips_username_and_password(self):
        self.assertEqual(
            redact_url_credentials("redis://alice:secret@localhost:6379/model"),
            "redis://localhost:6379/model",
        )

    def test_strips_password_only(self):
        self.assertEqual(
            redact_url_credentials("redis://:secret@localhost:6379/model"),
            "redis://localhost:6379/model",
        )

    def test_strips_username_only(self):
        self.assertEqual(
            redact_url_credentials("redis://alice@localhost:6379/model"),
            "redis://localhost:6379/model",
        )

    def test_keeps_query_fragment_and_ipv6_host(self):
        self.assertEqual(
            redact_url_credentials("redis://alice:secret@[::1]:6379/model?x=1#f"),
            "redis://[::1]:6379/model?x=1#f",
        )

    def test_encoded_characters_are_not_decoded(self):
        """The userinfo is dropped, and the rest of the URL is passed
        through without percent-decoding."""
        self.assertEqual(
            redact_url_credentials("redis://%40lice:p%40ss@localhost:6379/model"),
            "redis://localhost:6379/model",
        )

    def test_values_without_userinfo_are_unchanged(self):
        for value in (
            "redis://localhost:6379/model",
            "s3://bucket/model",
            "meta-llama/Llama-3-8B-Instruct",
            "/local/path/to/model",
            "D:\\models\\llama",
            "",
        ):
            self.assertEqual(redact_url_credentials(value), value)

    def test_non_string_values_pass_through(self):
        self.assertIsNone(redact_url_credentials(None))

    def test_malformed_urls_do_not_raise(self):
        """urlparse rejects e.g. a mistyped IPv6 literal; a display surface
        must not go down because of it, and the userinfo is still stripped
        by the textual fallback."""
        with_password = "redis://alice:secret@[::1:6379/model"
        self.assertEqual(
            redact_url_credentials(with_password),
            "redis://[::1:6379/model",
        )
        without_password = "redis://[::1/model"
        self.assertEqual(redact_url_credentials(without_password), "redis://[::1/model")

    def test_malformed_url_strips_through_the_last_at(self):
        """The textual fallback strips through the LAST '@' of the
        authority: userinfo that itself contains '@' -- an email-style
        username, or a password with '@' -- must not survive into a log."""
        self.assertEqual(
            redact_url_credentials("redis://alice@corp.com:p@ss@[::1:6379/model"),
            "redis://[::1:6379/model",
        )


class TestSaveRemoteModelLog(CustomTestCase):
    """`save_remote_model` logs the destination without the userinfo while
    the connector still receives the raw URL."""

    def test_log_line_strips_credentials(self):
        from sglang.srt.model_executor.model_runner_components.weight_exporter import (
            WeightExporter,
        )

        fake_loader = types.ModuleType("sglang.srt.model_loader.loader")
        fake_loader.RemoteModelLoader = MagicMock()
        with patch.dict(sys.modules, {"sglang.srt.model_loader.loader": fake_loader}):
            with self.assertLogs(
                "sglang.srt.model_executor.model_runner_components.weight_exporter",
                level="INFO",
            ) as logs:
                WeightExporter.save_remote_model(
                    MagicMock(), "redis://alice:secret@localhost:6379/model"
                )

        self.assertEqual(len(logs.output), 1)
        self.assertIn("Saving model to redis://localhost:6379/model", logs.output[0])
        self.assertNotIn("alice:secret", logs.output[0])
        # The raw URL still reaches the connector.
        fake_loader.RemoteModelLoader.save_model.assert_called_once()
        self.assertEqual(
            fake_loader.RemoteModelLoader.save_model.call_args.args[-1],
            "redis://alice:secret@localhost:6379/model",
        )


if __name__ == "__main__":
    unittest.main()
