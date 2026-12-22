"""Security tests for client-supplied remote and local multimodal media."""

import gzip
import http.server
import ipaddress
import os
import socket
import ssl
import subprocess
import tempfile
import threading
import time
import unittest
import zlib
from unittest.mock import patch

import requests

from sglang.srt.multimodal.media_io import (
    _body_decoder,
    _normalize_video_input,
    configure_media_url_security,
    download_remote_media,
    get_image_bytes,
    load_audio,
    load_image,
    media_url_security_config,
    read_local_media_file,
    validate_remote_media_url,
)
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _MediaHandler(http.server.BaseHTTPRequestHandler):
    def do_CONNECT(self):
        self.server.connect_targets.append((self.path, self.headers.get("Host")))
        if self.server.tls_context is None or self.path.startswith("["):
            self.send_error(502)
            return
        self.send_response_only(200)
        self.end_headers()
        with self.server.tls_context.wrap_socket(
            self.connection, server_side=True
        ) as tls:
            _MediaHandler(tls, self.client_address, self.server)

    def do_GET(self):
        if self.path == "/media":
            self.server.media_host = self.headers["Host"]
            self.server.media_hits += 1
            payload = b"remote-media"
            self.send_response(200)
            self.send_header("Content-Length", str(len(payload)))
            self.end_headers()
            self.wfile.write(payload)
            return

        if self.path == "/same-host-redirect":
            self.send_response(302)
            self.send_header("Location", "/media")
            self.end_headers()
            return

        if self.path == "/other-host-redirect":
            self.send_response(302)
            self.send_header(
                "Location",
                f"http://localhost:{self.server.server_port}/redirect-target",
            )
            self.end_headers()
            return

        if self.path == "/redirect-target":
            self.server.redirect_target_reached = True
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"must-not-be-fetched")
            return

        if self.path == "/oversized":
            self.send_response(200)
            self.send_header("Content-Length", str(2 * 1024 * 1024))
            self.end_headers()
            return

        if self.path == "/chunked-oversized":
            self.send_response(200)
            self.end_headers()
            self.wfile.write(b"x" * (1024 * 1024 + 1))
            return

        if self.path == "/slow-drip":
            # One byte every 0.3 s: each read finishes inside a per-read timeout.
            self.send_response(200)
            self.send_header("Content-Length", "100")
            self.end_headers()
            try:
                for _ in range(100):
                    self.wfile.write(b"x")
                    time.sleep(0.3)
            except OSError:
                pass
            return

        if self.path == "/gzip":
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(gzip.compress(b"gzip-media" * 200000))
            return

        if self.path == "/gzip-truncated":
            full = gzip.compress(os.urandom(200000))
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            self.wfile.write(full[: len(full) // 2])
            return

        if self.path == "/gzip-drip":
            # Stored deflate blocks that decode to nothing: no decoded byte ever
            # reaches the client, but the socket keeps seeing data.
            self.send_response(200)
            self.send_header("Content-Encoding", "gzip")
            self.end_headers()
            compressor = zlib.compressobj(wbits=16 + zlib.MAX_WBITS)
            try:
                self.wfile.write(
                    compressor.compress(b"") + compressor.flush(zlib.Z_SYNC_FLUSH)
                )
                for _ in range(200):
                    self.wfile.write(b"\x00\x00\x00\xff\xff")
                    self.wfile.flush()
                    time.sleep(0.2)
            except OSError:
                pass
            return

        if self.path == "/br":
            self.send_response(200)
            self.send_header("Content-Encoding", "br")
            self.end_headers()
            self.wfile.write(b"not-brotli")
            return

        if self.path == "/redirect-loop":
            self.send_response(302)
            self.send_header("Location", "/redirect-loop")
            self.end_headers()
            return

        self.send_response(404)
        self.end_headers()

    def log_message(self, *_):
        pass


class TestMediaURLSecurity(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _MediaHandler)
        cls.server.redirect_target_reached = False
        cls.server.media_hits = 0
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()
        cls.port = cls.server.server_port

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.server.redirect_target_reached = False
        self.server.media_hits = 0
        self.server.connect_targets = []
        self.server.tls_context = None
        configure_media_url_security([], max_file_size_mb=64)

    def tearDown(self):
        configure_media_url_security([], max_file_size_mb=64)

    def _url(self, path, host="127.0.0.1"):
        return f"http://{host}:{self.port}{path}"

    def test_https_proxy_uses_validated_connect_authority(self):
        url = "https://media.test/sample.png"
        proxy = self._url("")
        with patch.dict(
            os.environ, {"https_proxy": proxy, "no_proxy": "", "NO_PROXY": ""}
        ):
            for ip in ("93.184.216.34", "2606:4700:4700::1111"):
                with (
                    self.subTest(ip=ip),
                    patch(
                        "sglang.srt.multimodal.media_io._resolve_host_ips",
                        return_value=[ipaddress.ip_address(ip)],
                    ),
                    self.assertRaisesRegex(requests.exceptions.ProxyError, "502"),
                ):
                    download_remote_media(url, timeout=5)

        self.assertEqual(
            self.server.connect_targets,
            [
                ("93.184.216.34:443", "93.184.216.34:443"),
                ("[2606:4700:4700::1111]:443", "[2606:4700:4700::1111]:443"),
            ],
        )

    def test_https_proxy_falls_back_to_next_approved_address(self):
        """An IPv4-only proxy can still reach a dual-stack HTTPS origin."""
        with tempfile.TemporaryDirectory() as directory:
            cert = os.path.join(directory, "cert.pem")
            key = os.path.join(directory, "key.pem")
            subprocess.run(
                "openssl req -x509 -newkey rsa:2048 -nodes -days 1 "
                "-subj /CN=media.test -addext subjectAltName=DNS:media.test".split()
                + ["-keyout", key, "-out", cert],
                check=True,
                capture_output=True,
            )
            names = []
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            ctx.set_servername_callback(lambda sock, name, context: names.append(name))
            self.server.tls_context = ctx
            addresses = [
                ipaddress.ip_address(ip)
                for ip in ("2606:4700:4700::1111", "93.184.216.34")
            ]
            with (
                patch.dict(
                    os.environ,
                    https_proxy=self._url(""),
                    no_proxy="",
                    NO_PROXY="",
                    REQUESTS_CA_BUNDLE=cert,
                ),
                patch(
                    "sglang.srt.multimodal.media_io._resolve_host_ips",
                    return_value=addresses,
                ),
            ):
                body = download_remote_media("https://media.test/media", timeout=5)

        self.assertEqual(body, b"remote-media")
        self.assertEqual(
            [target for target, _ in self.server.connect_targets],
            ["[2606:4700:4700::1111]:443", "93.184.216.34:443"],
        )
        self.assertEqual(names, ["media.test"])
        self.assertEqual(self.server.media_host, "media.test")

    def test_https_proxy_checks_dns_before_tunneling(self):
        with (
            patch.dict(
                os.environ,
                {"https_proxy": self._url(""), "no_proxy": "", "NO_PROXY": ""},
            ),
            patch(
                "sglang.srt.multimodal.media_io._resolve_host_ips",
                side_effect=[
                    [ipaddress.ip_address("93.184.216.34")],
                    [ipaddress.ip_address("127.0.0.1")],
                ],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "non-public IP"):
                download_remote_media("https://media.test/sample.png", timeout=5)
        self.assertEqual(self.server.connect_targets, [])

    def test_http_proxy_forwarding_remains_blocked(self):
        url = "http://media.test/sample.png"
        with (
            patch.dict(
                os.environ,
                {"http_proxy": self._url(""), "no_proxy": "", "NO_PROXY": ""},
            ),
            patch(
                "sglang.srt.multimodal.media_io._resolve_host_ips",
                return_value=[ipaddress.ip_address("93.184.216.34")],
            ),
            self.assertRaisesRegex(ValueError, "require a direct route"),
        ):
            download_remote_media(url, timeout=5)

    def test_private_ip_urls_are_blocked_by_default(self):
        for url in (
            self._url("/media"),
            self._url("/media", host="localhost"),
            "http://169.254.169.254/latest/meta-data",
            "http://10.0.0.5/media",
            "http://192.168.1.1/media",
        ):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "non-public IP"):
                    download_remote_media(url, timeout=5)
        # Validation happens before any connection is made.
        self.assertEqual(self.server.media_hits, 0)

    def test_allow_private_media_hosts_opt_in_restores_local_downloads(self):
        configure_media_url_security(
            [], max_file_size_mb=64, allow_private_media_hosts=True
        )
        self.assertEqual(
            download_remote_media(self._url("/media", host="localhost"), timeout=5),
            b"remote-media",
        )

    def test_ipv6_loopback_and_mapped_addresses_are_blocked(self):
        for url in (
            "http://[::1]/media",
            "http://[::ffff:127.0.0.1]/media",
            "http://[fe80::1]/media",
            "http://[::]/media",
        ):
            with self.subTest(url=url):
                with self.assertRaisesRegex(ValueError, "non-public IP"):
                    validate_remote_media_url(url)

    def test_public_literal_ip_is_allowed(self):
        # A literal public IP needs no DNS lookup, so this needs no network.
        validate_remote_media_url("http://93.184.216.34/media")

    def test_exact_domain_allowlist(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        self.assertEqual(
            download_remote_media(self._url("/media"), timeout=5), b"remote-media"
        )
        with self.assertRaisesRegex(ValueError, "not allowed"):
            download_remote_media(self._url("/media", host="localhost"), timeout=5)
        with self.assertRaisesRegex(ValueError, "not allowed") as blocked:
            download_remote_media("http://169.254.169.254/latest/meta-data", timeout=5)
        # The message may reach the client; the operator's allowlist stays out of it.
        self.assertNotIn("127.0.0.1", str(blocked.exception))

    def test_rebound_host_is_rejected_at_connect(self):
        # A rebinding resolver: public when first asked, loopback afterwards.
        answers = iter(["93.184.216.34", "127.0.0.1"])
        looked_up = []
        real_getaddrinfo = socket.getaddrinfo

        def getaddrinfo(host, port, *args, **kwargs):
            looked_up.append(host)
            if host == "rebind.test":
                address = (next(answers), port or 0)
                return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", address)]
            return real_getaddrinfo(host, port, *args, **kwargs)

        with (
            patch.dict(os.environ, {"no_proxy": "*"}),
            patch("socket.getaddrinfo", getaddrinfo),
        ):
            with self.assertRaisesRegex(ValueError, "non-public IP"):
                download_remote_media(
                    f"http://rebind.test:{self.port}/media", timeout=5
                )
        self.assertEqual(self.server.media_hits, 0)
        self.assertEqual(looked_up, ["rebind.test", "rebind.test"])

    def test_redirect_destination_is_checked_before_fetch(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        with self.assertRaisesRegex(ValueError, "not allowed"):
            download_remote_media(self._url("/other-host-redirect"), timeout=5)
        self.assertFalse(self.server.redirect_target_reached)

    def test_same_domain_redirect_is_allowed(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        self.assertEqual(
            download_remote_media(self._url("/same-host-redirect"), timeout=5),
            b"remote-media",
        )

    def test_redirect_count_is_bounded(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        with self.assertRaises(requests.exceptions.TooManyRedirects):
            download_remote_media(self._url("/redirect-loop"), timeout=5)

    def test_declared_oversized_response_is_rejected(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=1)
        with self.assertRaisesRegex(ValueError, "download limit"):
            download_remote_media(self._url("/oversized"), timeout=5)

    def test_streamed_oversized_response_is_rejected(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=1)
        with self.assertRaisesRegex(ValueError, "download limit"):
            download_remote_media(self._url("/chunked-oversized"), timeout=5)

    def test_slow_drip_body_stops_at_the_total_deadline(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        start = time.monotonic()
        with self.assertRaises(requests.exceptions.Timeout):
            download_remote_media(self._url("/slow-drip"), timeout=1.0)
        self.assertLess(time.monotonic() - start, 1.5)

    def test_gzip_body_is_decoded(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        body = download_remote_media(self._url("/gzip"), timeout=5)
        self.assertEqual(body, b"gzip-media" * 200000)

    def test_decoded_gzip_body_is_capped(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=1)
        with self.assertRaisesRegex(ValueError, "download limit"):
            download_remote_media(self._url("/gzip"), timeout=5)

    def test_truncated_gzip_body_is_rejected(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        with self.assertRaises(requests.exceptions.ContentDecodingError):
            download_remote_media(self._url("/gzip-truncated"), timeout=5)

    def test_zlib_deflate_body_fed_one_byte_at_a_time(self):
        payload = b"deflate-media" * 1000
        body = zlib.compress(payload)
        decode = _body_decoder("deflate")
        out = b"".join(b"".join(decode(body[i : i + 1])) for i in range(len(body)))
        out += b"".join(decode.finish())
        self.assertEqual(out, payload)

    def test_unsupported_content_encoding_is_rejected(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        with self.assertRaises(requests.exceptions.ContentDecodingError):
            download_remote_media(self._url("/br"), timeout=5)

    def test_invalid_allowlist_entries_are_rejected(self):
        for domain in (
            "https://media.example.com",
            "media.example.com/path",
            "media.example.com:443",
            "",
        ):
            with self.subTest(domain=domain):
                with self.assertRaises(ValueError):
                    configure_media_url_security([domain], max_file_size_mb=64)

    def test_backslash_userinfo_parser_confusion_cannot_bypass_allowlist(self):
        configure_media_url_security(["safe.example.org"], max_file_size_mb=64)
        with self.assertRaisesRegex(ValueError, "not allowed"):
            download_remote_media(
                r"https://evil.example\@safe.example.org/media", timeout=5
            )

    def test_local_media_disabled_when_domain_allowlist_configured(self):
        configure_media_url_security(["127.0.0.1"], max_file_size_mb=64)
        for input_target in ("/etc/hosts", "file:///etc/hosts"):
            with self.subTest(target=input_target):
                with self.assertRaisesRegex(
                    ValueError, "Local media access is disabled"
                ):
                    get_image_bytes(input_target)
                with self.assertRaisesRegex(
                    ValueError, "Local media access is disabled"
                ):
                    _normalize_video_input(input_target)

    def test_default_local_policy_retains_worker_config_shape(self):
        configure_media_url_security(["example.com"], 7, 3.0, False)
        self.assertEqual(
            media_url_security_config(), (["example.com"], 7, 3.0, False, False)
        )

    def test_allowed_local_media_paths_permits_whitelisted_files(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            file_path = os.path.join(tmpdir, "sample.png")
            with open(file_path, "wb") as f:
                f.write(b"sample-image-content")

            configure_media_url_security(
                allowed_local_media_paths=[tmpdir], max_file_size_mb=64
            )
            configure_media_url_security(*media_url_security_config())
            self.assertEqual(get_image_bytes(file_path), b"sample-image-content")
            self.assertEqual(
                get_image_bytes(f"file://{file_path}"), b"sample-image-content"
            )
            self.assertEqual(read_local_media_file(file_path), b"sample-image-content")
            self.assertEqual(
                _normalize_video_input(f"file://{file_path}"),
                b"sample-image-content",
            )

    def test_allowed_local_media_paths_rejects_unwhitelisted_and_traversal(self):
        with (
            tempfile.TemporaryDirectory() as tmpdir1,
            tempfile.TemporaryDirectory() as tmpdir2,
        ):
            safe_file = os.path.join(tmpdir1, "allowed.png")
            with open(safe_file, "wb") as f:
                f.write(b"allowed")

            secret_file = os.path.join(tmpdir2, "secret.png")
            with open(secret_file, "wb") as f:
                f.write(b"secret")

            symlink_file = os.path.join(tmpdir1, "symlink_to_secret.png")
            try:
                os.symlink(secret_file, symlink_file)
            except OSError:
                symlink_file = None

            configure_media_url_security(
                allowed_local_media_paths=[tmpdir1], max_file_size_mb=64
            )

            with self.assertRaisesRegex(ValueError, "not within allowed paths"):
                get_image_bytes(secret_file)

            traversal_path = os.path.join(
                tmpdir1, "..", os.path.basename(tmpdir2), "secret.png"
            )
            with self.assertRaisesRegex(ValueError, "not within allowed paths"):
                get_image_bytes(traversal_path)

            if symlink_file is not None:
                with self.assertRaisesRegex(ValueError, "not within allowed paths"):
                    get_image_bytes(symlink_file)

    def test_local_media_rejects_special_device_files_and_directories(self):
        configure_media_url_security([], max_file_size_mb=64)
        for special_target in ("/dev/zero", "/dev/null", "file:///dev/zero", "/tmp"):
            if not os.path.exists(special_target):
                continue
            with self.subTest(target=special_target):
                with self.assertRaisesRegex(
                    ValueError, "not a regular file|Is a directory"
                ):
                    get_image_bytes(special_target)

    def test_local_media_file_size_limit(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            oversized_file = os.path.join(tmpdir, "large.bin")
            with open(oversized_file, "wb") as f:
                f.write(b"x" * (1024 * 1024 + 1))

            configure_media_url_security(
                allowed_local_media_paths=[tmpdir], max_file_size_mb=1
            )
            with self.assertRaisesRegex(ValueError, "limit"):
                get_image_bytes(oversized_file)

    def test_empty_allowed_local_media_paths_blocks_all(self):
        with tempfile.TemporaryDirectory() as tmpdir:
            test_file = os.path.join(tmpdir, "test.png")
            with open(test_file, "wb") as f:
                f.write(b"test")

            configure_media_url_security(allowed_local_media_paths=[])
            with self.assertRaisesRegex(ValueError, "not within allowed paths"):
                get_image_bytes(test_file)

    def test_load_image_and_audio_enforce_local_security(self):
        from PIL import Image

        with tempfile.TemporaryDirectory() as tmpdir:
            img_path = os.path.join(tmpdir, "valid.png")
            Image.new("RGB", (10, 10), color="blue").save(img_path)

            configure_media_url_security(allowed_local_media_paths=[tmpdir])
            loaded_img, _ = load_image(img_path)
            self.assertEqual((loaded_img.width, loaded_img.height), (10, 10))
            loaded_img2, _ = load_image(f"file://{img_path}")
            self.assertEqual((loaded_img2.width, loaded_img2.height), (10, 10))

            configure_media_url_security(allowed_media_domains=["example.com"])
            with self.assertRaisesRegex(ValueError, "Local media access is disabled"):
                load_image(img_path)
            with self.assertRaisesRegex(ValueError, "Local media access is disabled"):
                load_image(f"file://{img_path}")
            with self.assertRaisesRegex(ValueError, "Local media access is disabled"):
                load_audio("/etc/hosts")


if __name__ == "__main__":
    unittest.main()
