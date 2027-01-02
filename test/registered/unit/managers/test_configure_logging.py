import asyncio
import os
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from sglang.srt.entrypoints import http_server
from sglang.srt.managers.configure_logging import _build_payload, _parse_args
from sglang.srt.managers.io_struct import ConfigureLoggingReq
from sglang.srt.managers.tokenizer_manager import TokenizerManager
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=0, suite="base-a-test-cpu")


class TestConfigureLoggingPayload(unittest.TestCase):
    def test_sends_only_the_options_passed(self):
        """The server applies every key it receives, so a key the user did not
        pass must not be sent: changing the log level once also turned off
        --log-requests and started dumping request contents to /tmp."""
        self.assertEqual(
            _build_payload(_parse_args(["--log-level", "debug"])),
            {"log_level": "debug"},
        )
        self.assertEqual(
            _build_payload(_parse_args(["--no-log-requests"])),
            {"log_requests": False},
        )


def _make_stub_tokenizer_manager() -> TokenizerManager:
    tm = TokenizerManager.__new__(TokenizerManager)
    tm.request_logger = MagicMock()
    tm.dump_requests_folder = "/existing/initial_dump"
    tm.dump_requests_threshold = 100
    tm.dump_requests_exclude_meta_keys = []
    tm.crash_dump_folder = "/existing/initial_crash"
    tm._dispatch_to_scheduler = MagicMock()
    return tm


class TestConfigureLoggingDumpFolderValidation(unittest.TestCase):
    def test_accepts_existing_directory_and_empty_string_to_disable(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            real_dir = os.path.realpath(tmpdir)
            tm = _make_stub_tokenizer_manager()

            tm.configure_logging(
                ConfigureLoggingReq(
                    dump_requests_folder=tmpdir,
                    crash_dump_folder=tmpdir,
                )
            )
            self.assertEqual(tm.dump_requests_folder, real_dir)
            self.assertEqual(tm.crash_dump_folder, real_dir)

            tm.configure_logging(
                ConfigureLoggingReq(
                    dump_requests_folder="",
                    crash_dump_folder="",
                )
            )
            self.assertEqual(tm.dump_requests_folder, "")
            self.assertEqual(tm.crash_dump_folder, "")

    def test_rejects_invalid_dump_folders_atomically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "not_a_dir.txt")
            with open(file_path, "w") as f:
                f.write("x")
            nonexistent = os.path.join(tmpdir, "does_not_exist")
            traversal = os.path.join(tmpdir, "..", os.path.basename(tmpdir))

            bad_paths = [
                ("relative", "relative/dump_dir"),
                ("traversal", traversal),
                ("nonexistent", nonexistent),
                ("regular_file", file_path),
                ("nul_byte", f"{tmpdir}\x00evil"),
            ]

            for field in ("dump_requests_folder", "crash_dump_folder"):
                for label, bad_path in bad_paths:
                    with self.subTest(field=field, case=label):
                        tm = _make_stub_tokenizer_manager()
                        req = ConfigureLoggingReq(
                            log_requests=True,
                            **{field: bad_path},
                        )
                        with self.assertRaises(ValueError):
                            tm.configure_logging(req)
                        # State must remain untouched on validation failure.
                        tm.request_logger.configure.assert_not_called()
                        self.assertEqual(
                            tm.dump_requests_folder, "/existing/initial_dump"
                        )
                        self.assertEqual(
                            tm.crash_dump_folder, "/existing/initial_crash"
                        )
                        self.assertFalse(os.path.exists(nonexistent))

    def test_rejects_second_invalid_folder_without_mutating_first(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tm = _make_stub_tokenizer_manager()
            req = ConfigureLoggingReq(
                dump_requests_folder=tmpdir,
                crash_dump_folder=os.path.join(tmpdir, "missing_crash_dir"),
            )
            with self.assertRaises(ValueError):
                tm.configure_logging(req)
            tm.request_logger.configure.assert_not_called()
            self.assertEqual(tm.dump_requests_folder, "/existing/initial_dump")
            self.assertEqual(tm.crash_dump_folder, "/existing/initial_crash")

    def test_rejects_unwritable_directory_atomically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tm = _make_stub_tokenizer_manager()
            with patch("os.access", return_value=False):
                with self.assertRaises(ValueError):
                    tm.configure_logging(
                        ConfigureLoggingReq(
                            log_requests=True,
                            dump_requests_folder=tmpdir,
                        )
                    )
            tm.request_logger.configure.assert_not_called()
            self.assertEqual(tm.dump_requests_folder, "/existing/initial_dump")

    def test_rejects_invalid_log_level_atomically(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tm = _make_stub_tokenizer_manager()
            req = ConfigureLoggingReq(
                log_requests=True,
                dump_requests_folder=tmpdir,
                crash_dump_folder=tmpdir,
                log_level="NOT_A_VALID_LEVEL",
            )
            with self.assertRaises(ValueError):
                tm.configure_logging(req)
            tm.request_logger.configure.assert_not_called()
            tm._dispatch_to_scheduler.assert_not_called()
            self.assertEqual(tm.dump_requests_folder, "/existing/initial_dump")
            self.assertEqual(tm.crash_dump_folder, "/existing/initial_crash")

    def test_http_endpoint_returns_400_on_invalid_folder_and_200_on_valid(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            tm = _make_stub_tokenizer_manager()
            fake_state = SimpleNamespace(tokenizer_manager=tm)

            with patch.object(http_server, "_global_state", fake_state):
                bad_resp = asyncio.run(
                    http_server.configure_logging(
                        ConfigureLoggingReq(
                            dump_requests_folder=os.path.join(tmpdir, "missing")
                        ),
                        request=MagicMock(),
                    )
                )
                self.assertEqual(bad_resp.status_code, 400)
                self.assertEqual(tm.dump_requests_folder, "/existing/initial_dump")

                ok_resp = asyncio.run(
                    http_server.configure_logging(
                        ConfigureLoggingReq(dump_requests_folder=tmpdir),
                        request=MagicMock(),
                    )
                )
                self.assertEqual(ok_resp.status_code, 200)
                self.assertEqual(tm.dump_requests_folder, os.path.realpath(tmpdir))


if __name__ == "__main__":
    unittest.main()
