"""
Elastic EP with Mooncake on Intel XPU: the XPU counterpart of
test_mooncake_ep_small.py, with the same classes and accuracy bar.

Mooncake runs EP all-to-all and the elastic process group over its TENT engine,
which copies card to card through Level Zero IPC on one node, so no RDMA NIC is
needed.

Requirements:
    A Mooncake built from source with -DUSE_XPU=ON -DUSE_TENT=ON -DWITH_EP=ON
    that includes the XPU process group (kvcache-ai/Mooncake#6170).
"""

import importlib.util
import subprocess
import unittest
from types import SimpleNamespace

import requests
import torch

from sglang.test.ci.ci_register import register_xpu_ci
from sglang.test.kits.eval_accuracy_kit import GSM8KMixin
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
    try_cached_model,
)

register_xpu_ci(
    est_time=600,
    suite="nightly-kernel-main-test-4-gpu-xpu",
    nightly=True,
    disabled=(
        "Needs #46730 with its XPU scope check accepting --elastic-ep-backend, "
        "and #56727 for --attn-dp-size"
    ),
)

# The CUDA test's DeepSeek-V3 CI checkpoint is private; Moonlight is a public
# DeepSeek-V3 model that fits four 24 GiB cards.
MODEL = "moonshotai/Moonlight-16B-A3B-Instruct"

_XPU_DEVICE_COUNT = torch.xpu.device_count() if torch.xpu.is_available() else 0
# Outside CI, skip when fewer than 4 XPUs are visible; in CI the class runs and
# setUpClass fails, so a runner with a missing card is not silently green.
_requires_four_xpus = unittest.skipUnless(
    _XPU_DEVICE_COUNT >= 4 or is_in_ci(),
    f"Elastic EP on XPU needs 4 XPUs, found {_XPU_DEVICE_COUNT}",
)


def _mooncake_image_missing_reason():
    """In CI, why the image predates an XPU Mooncake EP build, or None if it has one.

    docker/xpu.Dockerfile builds the transfer engine without EP, so until the image
    ships Mooncake EP and the XPU process group the test skips there.
    """
    if not is_in_ci():
        return None
    # mooncake/ep.py ships even with WITH_EP=OFF, so look for the native module it
    # loads. Importing would also skip a present but broken build.
    try:
        has_ep = importlib.util.find_spec("mooncake._ep") is not None
        has_pg = importlib.util.find_spec("mooncake.pg") is not None
    except ModuleNotFoundError:
        has_ep = has_pg = False
    if has_ep and has_pg:
        from mooncake import ep as mooncake_ep

        # mooncake.ep.DEVICE_TYPE is absent before Mooncake v0.3.14.
        if getattr(mooncake_ep, "DEVICE_TYPE", None) == "xpu":
            return None
    return (
        "CI image has no XPU Mooncake EP and process group; waiting for "
        "intel/sglang-dev to be rebuilt with them"
    )


@_requires_four_xpus
class TestTP(GSM8KMixin, CustomTestCase):
    extra_args = []

    gsm8k_backend = "sgl_eval"
    gsm8k_score_threshold = 0.70
    gsm8k_num_examples = 200

    @classmethod
    def setUpClass(cls):
        missing = _mooncake_image_missing_reason()
        if missing is not None:
            raise unittest.SkipTest(missing)
        cls.model = try_cached_model(MODEL)
        cls.base_url = DEFAULT_URL_FOR_TEST
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            env={
                # XPU support lives in Mooncake's TENT engine.
                "MC_USE_TENT": "1",
                # Workaround: on torch 2.14+xpu inductor's static Triton launcher
                # segfaults in load_kernel on the first request; likely
                # pytorch/pytorch#199511, drop once the XPU torch pin includes that fix.
                "TORCHINDUCTOR_USE_STATIC_CUDA_LAUNCHER": "0",
            },
            other_args=[
                "--trust-remote-code",
                "--tp",
                "4",
                "--elastic-ep-backend",
                "mooncake",
                "--moe-a2a-backend",
                "mooncake",
                "--deepep-mode",
                "low_latency",
                "--moe-dense-tp-size",
                "1",
                "--enable-dp-lm-head",
                "--disable-custom-all-reduce",
                "--enable-eplb",
                # 72 redundant experts, as on CUDA, would add about 8.5 GiB of
                # expert copies per 24 GiB card and leave no room for the KV cache.
                "--ep-num-redundant-experts",
                "32",
                "--chunked-prefill-size",
                "512",
                # Mooncake EP replays a stale event inside captured graphs on XPU.
                "--disable-decode-cuda-graph",
                "--disable-prefill-cuda-graph",
                "--max-running-requests",
                "512",
                "--mem-fraction-static",
                "0.8",
                *cls.extra_args,
            ],
        )

    @classmethod
    def tearDownClass(cls):
        if getattr(cls, "process", None) is not None:
            terminate_and_kill_process_tree(cls.process)


class TestPureDP(TestTP):
    extra_args = [
        "--attn-dp-size",
        "4",
    ]

    pkill_process_1 = "sglang::scheduler_DP1_TP1_EP1"

    def _kill_and_bootstrap(self, process_name: str) -> None:
        subprocess.run(["pkill", "-f", process_name], check=True)
        # Bootstrap one forward on a survivor so the controller learns the
        # post-fault active-rank mask before dispatching concurrent requests.
        response = requests.post(
            f"{self.base_url}/generate",
            json={
                "text": "Hello",
                "sampling_params": {"max_new_tokens": 1},
                "routed_dp_rank": 0,
            },
            timeout=120,
        )
        self.assertEqual(response.status_code, 200, response.text)

    @unittest.skipIf(
        is_in_ci(),
        "About 1 in 5 rank kills hangs the survivors in a Mooncake PG collective",
    )
    def test_gsm8k_fault_1(self):
        """
        Kill one rank and the system should remain operational.
        """
        self._kill_and_bootstrap(self.pkill_process_1)
        # Not GSM8KMixin.test_gsm8k: its /flush_cache waits for every DP rank,
        # so with one killed it never returns.
        metrics = run_sgl_eval(
            SimpleNamespace(
                eval_name="gsm8k",
                base_url=self.base_url,
                model=self.model,
                num_examples=self.gsm8k_num_examples,
                num_threads=self.gsm8k_num_threads,
                max_tokens=None,
                temperature=None,
                top_p=None,
                chat_template_kwargs=None,
            )
        )
        self.assertGreater(metrics["score"], self.gsm8k_score_threshold)


if __name__ == "__main__":
    unittest.main()
