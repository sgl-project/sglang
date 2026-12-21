"""--enable-mm-global-cache over the Mooncake store on Intel XPU.

The encoder must stage its XPU-resident ViT output into the host pool, publish
it to the Mooncake cluster, and serve a repeated image from the pool instead
of running the ViT again. A refused staging call is caught by the encoder and
recomputed, so the answer alone cannot show it; the assertions read the
encoder log.

Requirements:
    A mooncake-transfer-engine built with -DUSE_XPU=ON -DUSE_TENT=ON and
    -DWITH_STORE=ON, plus mooncake_master and mooncake_client on PATH (all from
    docker/xpu.Dockerfile).
"""

import importlib
import os
import tempfile
import time
import unittest

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.mooncake_utils import MooncakeTestServices
from sglang.test.test_utils import (
    DEFAULT_IMAGE_URL,
    DEFAULT_SMALL_VLM_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
)

register_xpu_ci(est_time=360, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
_SKIP_REASON = f"mm global cache on XPU needs 2 XPUs, found {_XPU_DEVICE_COUNT}"
# Outside CI, skip when fewer than 2 XPUs are visible; in CI the class runs and
# setUpClass fails, so a runner with a missing card is not silently green.
_requires_two_xpus = unittest.skipUnless(
    _XPU_DEVICE_COUNT >= 2 or is_in_ci(), _SKIP_REASON
)

_STORE_REFUSAL_LOG = "store_to_pool_async expects"
_STORED_LOG = "Mooncake PUT Finished: Stored 1/1"
_LOCAL_HIT_LOG = "Local Hits: 1"


@_requires_two_xpus
class TestEPDMooncakeXpuGlobalCache(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.process_encode = None
        cls.process_language = None
        # The encoder's (stdout, stderr), copied to files so the test can read
        # whether staging was refused.
        cls.encode_logs = []
        if _XPU_DEVICE_COUNT < 2:
            raise RuntimeError(_SKIP_REASON)
        # Fail rather than skip, so a CI image missing the Mooncake build from
        # docker/xpu.Dockerfile shows up red instead of silently green.
        importlib.import_module("mooncake.engine")
        importlib.import_module("mooncake.store")

        cls.model = DEFAULT_SMALL_VLM_MODEL_NAME_FOR_TEST
        host, port = DEFAULT_URL_FOR_TEST.rsplit(":", 1)
        cls.base_url = f"{host}:{int(port) + 420}"
        encode_url = f"{host}:{int(port) + 421}"

        services = MooncakeTestServices(protocol="tcp", store_segment_size=1024**3)
        cls.addClassCleanup(services.stop)
        services.start()
        server_env = {
            **services.server_env(),
            "MC_USE_TENT": "1",
            # Workaround: on torch 2.14+xpu inductor's static Triton launcher
            # segfaults in load_kernel on the compiled vision attention;
            # likely pytorch/pytorch#199511, drop once the XPU torch pin
            # includes that fix.
            "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "0",
        }
        transfer_args = ["--encoder-transfer-backend", "mooncake"]

        cls.encode_logs = [
            tempfile.NamedTemporaryFile("w", suffix=".log", delete=False)
            for _ in range(2)
        ]
        cls.process_encode = popen_launch_server(
            cls.model,
            encode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--encoder-only",
                "--tp",
                "1",
                "--enable-mm-global-cache",
            ]
            + transfer_args,
            env=server_env,
            return_stdout_stderr=tuple(cls.encode_logs),
        )
        cls.process_language = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=[
                "--trust-remote-code",
                "--language-only",
                "--encoder-urls",
                encode_url,
                "--tp",
                "1",
                "--base-gpu-id",
                "1",
            ]
            + transfer_args,
            env=server_env,
        )

    @classmethod
    def tearDownClass(cls):
        for process in (cls.process_language, cls.process_encode):
            if process is not None:
                terminate_and_kill_process_tree(process)
        for log in cls.encode_logs:
            log.close()
            os.remove(log.name)

    def _read_encode_log(self):
        text = ""
        for log in self.encode_logs:
            with open(log.name) as f:
                text += f.read()
        return text

    def _ask_about_the_image(self):
        response = requests.post(
            self.base_url + "/v1/chat/completions",
            json={
                "model": self.model,
                "temperature": 0,
                "max_tokens": 48,
                "messages": [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {"url": DEFAULT_IMAGE_URL},
                            },
                            {
                                "type": "text",
                                "text": "Describe this image in one sentence.",
                            },
                        ],
                    }
                ],
            },
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        return response.json()["choices"][0]["message"]["content"]

    def _wait_for_encode_log(self, marker, timeout=30):
        # The server writes logs from a pipe-reader thread, and the Mooncake PUT
        # finishes on the insert thread after the request returns.
        deadline = time.monotonic() + timeout
        while True:
            encode_log = self._read_encode_log()
            if marker in encode_log or time.monotonic() > deadline:
                return encode_log
            time.sleep(0.5)

    def test_global_cache_stores_and_reuses_xpu_embeddings(self):
        """The encoder must stage and publish its XPU ViT output, then serve the
        same image again from the host pool into an XPU buffer."""
        answer = self._ask_about_the_image()
        # The image shows a man ironing on the back of a taxi.
        self.assertTrue(
            any(word in answer.lower() for word in ("iron", "taxi")),
            f"Unexpected description: {answer!r}",
        )

        encode_log = self._wait_for_encode_log(_STORED_LOG)
        # assertTrue/False keep the encoder log out of the failure message.
        self.assertFalse(
            _STORE_REFUSAL_LOG in encode_log,
            "The global cache refused the encoder's XPU tensor, so it staged "
            "nothing and the ViT ran again",
        )
        self.assertTrue(
            _STORED_LOG in encode_log,
            "The encoder did not store the embedding in the Mooncake cluster",
        )

        self.assertEqual(self._ask_about_the_image(), answer)
        encode_log = self._wait_for_encode_log(_LOCAL_HIT_LOG)
        self.assertTrue(
            _LOCAL_HIT_LOG in encode_log,
            "The repeated image was not served from the encoder's host pool",
        )


if __name__ == "__main__":
    unittest.main()
