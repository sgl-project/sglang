import re
import time
import unittest
from types import SimpleNamespace

import requests

from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    popen_launch_pd_server,
    try_cached_model,
)

register_cuda_ci(est_time=624, stage="extra-b", runner_config="8-gpu-h20")


class TestDisaggregationPrefillPPDynamicChunkAccuracy(PDDisaggregationServerBase):
    capture_per_side_logs = True

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)

        # Non blocking start servers
        cls.start_prefill()
        cls.start_decode()

        # Block until both
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)

        cls.launch_lb()

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "1",
            "--pp-size",
            "4",
            "--disable-overlap-schedule",
            "--enable-dynamic-chunking",
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(4))
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            return_stdout_stderr=(cls._prefill_stdout_buf, cls._prefill_stderr_buf),
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "2",
            "--base-gpu-id",
            "4",
        ]
        decode_args += cls.transfer_backend + cls.rdma_devices_for(range(4, 6))
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
        )

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_sgl_eval(args)
        print(f"{metrics=}")

        self.assertGreater(metrics["score"], 0.6)
        # Early send is on by default: fail if the path never engaged.
        info = requests.get(self.prefill_url + "/server_info", timeout=30).json()
        self.assertGreater(info["internal_states"][0]["pp_pd_prefill_early_sends"], 0)
        self.assert_prefill_uses_copy_engine()
        # Wait a little bit so that the memory check happens.
        time.sleep(5)


class TestDisaggregationPrefillPPHybridAccuracy(PDDisaggregationServerBase):
    """Prefill TP=2 x PP=2 on a GDN-hybrid model: every stage sends its layers'
    recurrent state with its last KV chunk when its own forward ends."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_HYBRID_GDN_SMALL_MODEL_NAME_FOR_TEST)

        # Non blocking start servers
        cls.start_prefill()
        cls.start_decode()

        # Block until both
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)

        cls.launch_lb()

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "2",
            "--pp-size",
            "2",
            "--disable-overlap-schedule",
            # One attention backend on both roles: on SM100 the defaults differ
            # (this prefill's no_buffer state cache excludes trtllm_mha), and
            # with them the page sizes.
            "--attention-backend",
            "triton",
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(4))
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "2",
            "--base-gpu-id",
            "4",
            "--attention-backend",
            "triton",
        ]
        decode_args += cls.transfer_backend + cls.rdma_devices_for(range(4, 6))
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
        )

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
            # Qwen3.5 thinks by default; 512 tokens fit only a direct answer.
            chat_template_kwargs={"enable_thinking": False},
        )
        metrics = run_sgl_eval(args)
        print(f"{metrics=}")

        # Measured 0.66 on the H200 CI runner.
        self.assertGreater(metrics["score"], 0.58)
        # Early send is on by default: fail if Mamba state kept the result path.
        info = requests.get(self.prefill_url + "/server_info", timeout=30).json()
        self.assertGreater(info["internal_states"][0]["pp_pd_prefill_early_sends"], 0)
        # Wait a little bit so that the memory check happens.
        time.sleep(5)


class TestDisaggregationDecodePPAccuracy(PDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)

        # Non blocking start servers
        cls.start_prefill()
        cls.start_decode()

        # Block until both
        cls.wait_server_ready(cls.prefill_url + "/health", process=cls.process_prefill)
        cls.wait_server_ready(cls.decode_url + "/health", process=cls.process_decode)

        cls.launch_lb()

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "2",
            "--pp-size",
            "2",
            "--disable-overlap-schedule",
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(4))
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp-size",
            "2",
            "--pp-size",
            "2",
            "--base-gpu-id",
            "4",
        ]
        decode_args += cls.transfer_backend + cls.rdma_devices_for(range(4, 8))
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
        )

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_sgl_eval(args)
        print(f"{metrics=}")

        self.assertGreater(metrics["score"], 0.24)
        # Wait a little bit so that the memory check happens.
        time.sleep(5)


class TestDisaggregationStagingPrefillPPDecodeLargerTP(PDDisaggregationServerBase):
    """Prefill TP1 PP2 -> decode TP2 through the staging buffer (MHA model): each
    prefill stage must stage its layers into the decode's slots for them."""

    capture_per_side_logs = True
    decode_tp_size = 2
    decode_base_gpu_id = 2
    extra_prefill_env = {"SGLANG_DISAGG_STAGING_BUFFER": "1"}
    extra_decode_env = {"SGLANG_DISAGG_STAGING_BUFFER": "1"}

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)
        cls.launch_all()

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--nccl-port",
            cls.prefill_nccl_port,
            "--tp-size",
            "1",
            "--pp-size",
            "2",
        ]
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(range(2))
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            env=dict(cls.extra_prefill_env),
            return_stdout_stderr=(cls._prefill_stdout_buf, cls._prefill_stderr_buf),
        )

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
        )
        metrics = run_sgl_eval(args)
        print(f"{metrics=}")

        self.assertGreater(metrics["score"], 0.6)
        self.assert_prefill_uses_copy_engine()
        # mooncake/conn.py logs this once per process after a staged send; a
        # transfer that skipped staging would go through the slice path instead.
        log = self._prefill_stdout_buf.getvalue() + self._prefill_stderr_buf.getvalue()
        for stage in ("PP0", "PP1"):
            # Assumes prefill TP1: with TP > 1 the prefix is "PP<rank> TP<rank> PID".
            pattern = rf"{stage} PID\d+\] \[Staging\] Sending KV through"
            self.assertTrue(re.search(pattern, log), f"{stage} sent no staged KV")
        # Wait a little bit so that the memory check happens.
        time.sleep(5)


if __name__ == "__main__":
    unittest.main()
