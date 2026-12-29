"""A5 (Atlas 350) single-node 1P1D PD disaggregation test using Mooncake.

One 4-card A5 standard-card machine runs a 2-card prefill worker (cards 0-1)
and a 2-card decode worker (cards 2-3) with Qwen3.6-35B-A3B-FP8 (matching the
A5 block-FP8 case's ``QWEN36_FP8_MODEL_PATH`` convention). KV cache is handed
off with the Mooncake backend over TENT + MemFabric, and sgl-router fronts
both workers so requests exercise the prefill -> decode transfer.

The Mooncake/TENT environment uses the A5-documented MemFabric device_urma
transport by default: ``MC_USE_TENT=1``, ``MF_PROTOCOL=device_urma``,
``ASCEND_MF_TRANSFER_PROTOCOL=device_urma``, ``MF_HYBM_USE_VMM_SEGMENT=1``,
``MF_TRANSFER_TIMEOUT=10000``, ``SGLANG_MOONCAKE_TRANSFER_ENGINE=te``,
``MOONCAKE_LOCAL_HOSTNAME`` set to this host's IP, and ``MC_TENT_CONF`` pointing
at the MemFabric TENT config.

Set ``SGLANG_MF_PROTOCOL=host_rdma`` on hosts that expose RDMA NICs (the A5
Atlas 350 sample's host-RDMA path); that mode writes the MemFabric ``nic_url``
into ``MC_TENT_CONF`` and honours ``SGLANG_HOST_IP`` and ``PD_HCA``.
"""

import json
import os
import shutil
import tempfile
import time
import unittest

import requests

from sglang.srt.utils.network import get_local_ip_auto
from sglang.test.ascend.disaggregation_utils import TestDisaggregationBase
from sglang.test.ascend.test_ascend_utils import (
    append_ld_library_path,
    resolve_local_ip,
    write_memfabric_tent_conf,
)
from sglang.test.ci.ci_register import register_npu_ci
from sglang.test.test_utils import popen_launch_pd_server

register_npu_ci(
    est_time=2400,
    suite="nightly-acc-test-4-npu-a5",
    nightly=True,
)

# Transport overrides cleared by the A5 sample script so stale settings cannot
# leak into the Mooncake TENT run.
CLEARED_ENV_VARS = (
    "MC_FORCE_TCP",
    "MC_FORCE_SHM",
    "MC_USE_TEV1",
    "MC_TE_FILTERS",
    "MC_CUSTOM_TOPO_JSON",
    "MOONCAKE_PROTOCOL",
    "MF_DATA_OP_TYPE",
    "SGLANG_MF_SPLIT_PROTOCOLS",
)

# MemFabric nic_url port from the A5 Atlas 350 sample.
TENT_MEMFABRIC_NIC_PORT = 20000


def _resolve_host_ip() -> str:
    return get_local_ip_auto(fallback=resolve_local_ip())


def _write_tent_conf(path: str, host_ip: str, *, with_nic_url: bool) -> str:
    """Write the TENT config; host_rdma mode adds the sample's nic_url."""
    conf_path = write_memfabric_tent_conf(path)
    with open(conf_path, encoding="utf-8") as f:
        conf = json.load(f)
    conf["rpc_server_hostname"] = host_ip
    if with_nic_url:
        conf["transports"]["memfabric"]["nic_url"] = (
            f"tcp://{host_ip}:{TENT_MEMFABRIC_NIC_PORT}"
        )
    with open(conf_path, "w", encoding="utf-8") as f:
        json.dump(conf, f, indent=4)
    return conf_path


class TestNpuPDDisaggregationMooncakeA5(TestDisaggregationBase):
    """A5 standard-card 1P1D (2P+2D) Mooncake PD transfer smoke test."""

    model = os.environ.get("QWEN36_FP8_MODEL_PATH", "Qwen/Qwen3.6-35B-A3B-FP8")
    prefill_tp_size = 2
    decode_tp_size = 2
    prefill_base_gpu_id = 0
    decode_base_gpu_id = 2
    # Both workers load 41 checkpoint shards from shared NFS concurrently, so
    # the 600s default launch budget expires while weights are still loading.
    server_launch_timeout = 3600

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        base_port = int(cls.lb_port)
        cls.bootstrap_port = str(base_port + 500)
        cls.prefill_nccl_port = str(base_port + 300)
        cls.decode_nccl_port = str(base_port + 400)

        cls.host_ip = _resolve_host_ip()
        # The A5 CI runner container has no host RDMA devices, so default to
        # the A5-documented device_urma transport; host_rdma is opt-in.
        cls.mf_protocol = os.environ.get("SGLANG_MF_PROTOCOL", "device_urma")
        cls.temp_dir = tempfile.mkdtemp(prefix="a5_pd_mooncake_")
        cls.tent_conf = _write_tent_conf(
            os.path.join(cls.temp_dir, "memfabric_tent.json"),
            cls.host_ip,
            with_nic_url=cls.mf_protocol == "host_rdma",
        )

        cls._cleared_env = {
            name: os.environ.pop(name)
            for name in CLEARED_ENV_VARS
            if name in os.environ
        }
        cls.extra_env = {
            "SGLANG_HOST_IP": cls.host_ip,
            "PYTORCH_NPU_ALLOC_CONF": "expandable_segments:True",
            "SGLANG_SET_CPU_AFFINITY": "1",
            "STREAMS_PER_DEVICE": "32",
            "ACL_DEVICE_SYNC_TIMEOUT": "3000",
            "HCCL_CONNECT_TIMEOUT": "3000",
            # Qwen3.6-35B-A3B on A5 (same envs as the A5 block-FP8 case).
            "ASCEND_USE_FIA": "1",
            "HCCL_OP_EXPANSION_MODE": "AIV",
            "SGLANG_ENABLE_OVERLAP_PLAN_STREAM": "1",
            "SGLANG_NPU_FORWARD_NATIVE_GEMMA_RMS_NORM": "1",
            # Both workers run on one host, so their TP rendezvous uses loopback.
            "HCCL_SOCKET_IFNAME": "lo",
            "GLOO_SOCKET_IFNAME": "lo",
            # The prefill -> decode bootstrap handshake can outlast the default.
            "SGLANG_DISAGGREGATION_BOOTSTRAP_TIMEOUT": "1800",
            "SGLANG_DISAGGREGATION_WAITING_TIMEOUT": "1800",
            # Mooncake + TENT + MemFabric (A5 device_urma by default).
            "SGLANG_MOONCAKE_TRANSFER_ENGINE": "te",
            "ENABLE_ASCEND_TRANSFER_WITH_MOONCAKE": "1",
            "MC_USE_TENT": "1",
            "MF_PROTOCOL": cls.mf_protocol,
            "MF_HYBM_USE_VMM_SEGMENT": "1",
            "MF_LOG_LEVEL": "2",
            "MF_TRANSFER_TIMEOUT": "10000",
            "MOONCAKE_LOCAL_HOSTNAME": cls.host_ip,
            "MC_TENT_CONF": cls.tent_conf,
            "LD_LIBRARY_PATH": append_ld_library_path(
                ("memfabric_hybrid", "lib"), ("mooncake", None)
            ),
        }
        if cls.mf_protocol == "device_urma":
            cls.extra_env["ASCEND_MF_TRANSFER_PROTOCOL"] = "device_urma"

        cls.start_prefill()
        cls.start_decode()
        cls.wait_server_ready(
            cls.prefill_url + "/health",
            timeout=cls.server_launch_timeout,
            process=cls.process_prefill,
        )
        cls.wait_server_ready(
            cls.decode_url + "/health",
            timeout=cls.server_launch_timeout,
            process=cls.process_decode,
        )
        cls.launch_lb()

    @classmethod
    def _common_args(cls, tp_size):
        return [
            "--trust-remote-code",
            "--device",
            "npu",
            "--attention-backend",
            "ascend",
            "--disaggregation-transfer-backend",
            "mooncake",
            "--tp-size",
            str(tp_size),
            "--dtype",
            "bfloat16",
            "--mamba-ssm-dtype",
            "bfloat16",
            "--enable-multimodal",
            "--mm-attention-backend",
            "ascend_attn",
            "--weight-loader-prefetch-checkpoints",
            "--weight-loader-prefetch-num-threads",
            "8",
            "--model-loader-extra-config",
            '{"enable_multithread_load": true}',
            "--mem-fraction-static",
            "0.8",
            "--disable-decode-cuda-graph",
            "--disable-prefill-cuda-graph",
            "--max-running-requests",
            "16",
            # Keep watchdog diagnostics from firing during the long cold load.
            "--watchdog-timeout",
            "9000",
            "--soft-watchdog-timeout",
            "9000",
        ]

    @classmethod
    def start_prefill(cls):
        prefill_args = [
            *cls._common_args(cls.prefill_tp_size),
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--nccl-port",
            cls.prefill_nccl_port,
            "--base-gpu-id",
            str(cls.prefill_base_gpu_id),
        ]
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=cls.server_launch_timeout,
            other_args=prefill_args,
            env=dict(cls.extra_env),
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            *cls._common_args(cls.decode_tp_size),
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--nccl-port",
            cls.decode_nccl_port,
            "--base-gpu-id",
            str(cls.decode_base_gpu_id),
        ]
        decode_hca = os.environ.get("PD_HCA")
        if decode_hca:
            decode_args += ["--disaggregation-ib-device", decode_hca]
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=cls.server_launch_timeout,
            other_args=decode_args,
            env=dict(cls.extra_env),
        )

    @classmethod
    def wait_server_ready(cls, url, timeout=None, process=None):
        timeout = timeout or cls.server_launch_timeout
        deadline = time.time() + timeout
        while True:
            if process is not None and process.poll() is not None:
                raise RuntimeError(
                    f"Server process exited with code {process.returncode} "
                    f"while waiting for {url}"
                )
            try:
                if requests.get(url, timeout=5).status_code == 200:
                    print(f"Server {url} is ready")
                    return
            except requests.RequestException:
                pass
            if time.time() > deadline:
                raise TimeoutError(f"Server {url} did not become ready in time")
            time.sleep(1)

    @classmethod
    def tearDownClass(cls):
        super().tearDownClass()
        if cls.temp_dir and os.path.exists(cls.temp_dir):
            shutil.rmtree(cls.temp_dir, ignore_errors=True)
        os.environ.update(cls._cleared_env)

    def test_server_info_reports_mooncake_pd_roles(self):
        for url, expected_mode in (
            (self.prefill_url, "prefill"),
            (self.decode_url, "decode"),
        ):
            response = requests.get(url + "/server_info", timeout=30)
            self.assertEqual(response.status_code, 200, response.text)
            info = response.json()
            self.assertEqual(info["disaggregation_mode"], expected_mode)
            self.assertEqual(info["disaggregation_transfer_backend"], "mooncake")

    def test_generate_via_router(self):
        response = requests.post(
            f"{self.lb_url}/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {
                    "temperature": 0.0,
                    "max_new_tokens": 32,
                    "ignore_eos": True,
                },
            },
            timeout=300,
        )
        self.assertEqual(response.status_code, 200, response.text)
        result = response.json()
        self.assertEqual(result["meta_info"]["completion_tokens"], 32)
        self.assertEqual(result["meta_info"]["finish_reason"]["type"], "length")
        self.assertTrue(result["text"])


if __name__ == "__main__":
    unittest.main()
