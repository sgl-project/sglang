"""Test loading weights from remote instance.

This test suite simulates loading weights from a remote instance.
Rank 0 represents the seed instance, while ranks 1 represents the
new instance that needs to loading weights from the seed instance.

Seed instance must be started in `Server` mode, while the dst instance
can be either `Engine` mode or `Server` mode.

Seed instance does not support concurrently serving multiple dst instances.
User has to guarantee that there is only one dst instance trying to load
weights from the seed instance at any time.

"""

import gc
import io
import os
import random
import unittest

import msgspec
import numpy as np
import requests
import torch.multiprocessing as mp

import sglang as sgl
from sglang.srt.utils.device import get_device_count, get_device_module, is_cuda, is_xpu
from sglang.test.ci.ci_register import (
    register_amd_ci,
    register_cuda_ci,
    register_xpu_ci,
)
from sglang.test.test_utils import (
    ADMIN_API_KEY_FOR_TEST,
    ADMIN_HEADERS_FOR_TEST,
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_PORT_FOR_SRT_TEST_RUNNER,
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    find_available_port,
    is_in_ci,
    popen_launch_server,
    terminate_and_kill_process_tree,
)
from sglang.utils import terminate_process

mp.set_start_method("spawn", force=True)

register_cuda_ci(est_time=300, stage="extra-a", runner_config="2-gpu-large")
register_amd_ci(est_time=190, stage="extra-a", runner_config="2-gpu-large-amd")
# backend-specific: torch.xpu allocator snapshot and Mooncake TENT, reached only on XPU
register_xpu_ci(est_time=300, suite="nightly-kernel-main-test-2-gpu-xpu", nightly=True)


def verify_params_close(params1, params2, error_msg):
    """Verify if two parameter arrays are close enough."""
    try:
        assert np.allclose(np.array(params1), np.array(params2)), error_msg
    except Exception as e:
        print(f"Parameters not close for {error_msg}")
        print("Params1:", np.array(params1))
        print("Params2:", np.array(params2))
        raise e


def init_process(
    rank,
    param_queue,
    truncate_size,
    tp_size,
    model_name,
    backends,
    checking_parameters,
    seed_instance_ip,
    seed_instance_service_port,
    seed_instance_group_base_port,
    event_seed_ready,
    event_dst_ready_list,
    remote_instance_loader_backend,
):
    if is_xpu():
        os.environ["MC_USE_TENT"] = "1"
    get_device_module().set_device(rank)

    if rank == 0:
        init_process_seed(
            rank,
            param_queue,
            truncate_size,
            model_name,
            checking_parameters,
            tp_size,
            event_seed_ready,
            event_dst_ready_list,
        )
    elif rank in [1, 2]:
        init_process_dst(
            rank,
            param_queue,
            truncate_size,
            model_name,
            seed_instance_ip,
            seed_instance_service_port,
            seed_instance_group_base_port,
            checking_parameters,
            backends[rank - 1],
            tp_size,
            event_seed_ready,
            event_dst_ready_list,
            remote_instance_loader_backend,
        )


def init_process_seed(
    rank,
    param_queue,
    truncate_size,
    model_name,
    checking_parameters,
    tp_size,
    event_seed_ready,
    event_dst_ready_list,
):
    # These two environment variables are very important
    # to avoid unexpected behaviors of CUDA and NCCL.
    os.environ["NCCL_CUMEM_ENABLE"] = "0"
    os.environ["NCCL_NVLS_ENABLE"] = "0"

    # Load model and get parameters
    get_device_module().set_device(rank)
    get_device_module().synchronize()

    url = DEFAULT_URL_FOR_TEST
    process = popen_launch_server(
        model_name,
        url,
        timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
        other_args=(
            "--base-gpu-id",
            str(rank),
            "--tp-size",
            str(tp_size),
            "--remote-instance-weight-loader-start-seed-via-transfer-engine",
            *ADMIN_LAUNCH_ARGS_FOR_TEST,
        ),
    )
    get_device_module().synchronize()

    seed_params = []
    # Get the weights of seed instance for correctness check.
    for parameter_name in checking_parameters:
        seed_params.append(
            requests.get(
                f"{url}/get_weights_by_name",
                json={
                    "name": parameter_name,
                    "truncate_size": truncate_size,
                },
                headers=ADMIN_HEADERS_FOR_TEST,
            ).json()
        )
    param_queue.put((f"seed_params", seed_params))

    event_seed_ready.set()
    for i in range(len(event_dst_ready_list)):
        event_dst_ready_list[i].wait()
    terminate_process(process)


def init_process_dst(
    rank,
    param_queue,
    truncate_size,
    model_name,
    seed_instance_ip,
    seed_instance_service_port,
    seed_instance_group_base_port,
    checking_parameters,
    backend,
    tp_size,
    event_seed_ready,
    event_dst_ready_list,
    remote_instance_loader_backend,
):
    get_device_module().set_device(rank * tp_size)
    get_device_module().synchronize()
    base_gpu_id = rank * tp_size

    event_seed_ready.wait()
    print(f"rank {rank}, seed ready")
    for i in range(rank - 1):
        print(f"rank {rank}, wait dst {i}")
        event_dst_ready_list[i].wait()

    ports = []
    for i in range(tp_size):
        ports.append(seed_instance_group_base_port + (rank - 1) * tp_size + i)

    if backend == "Engine":
        print(f"[sgl] rank {rank} init engine")
        engine = sgl.Engine(
            model_path=model_name,
            base_gpu_id=base_gpu_id,
            tp_size=tp_size,
            cuda_graph_max_bs_decode=2,
            tokenizer_path=model_name,
            remote_instance_weight_loader_seed_instance_ip=seed_instance_ip,
            remote_instance_weight_loader_seed_instance_service_port=seed_instance_service_port,
            remote_instance_weight_loader_send_weights_group_ports=ports,
            load_format="remote_instance",
            remote_instance_weight_loader_backend=remote_instance_loader_backend,
            remote_instance_weight_loader_start_seed_via_transfer_engine=False,
            admin_api_key=ADMIN_API_KEY_FOR_TEST,
        )
    else:
        host, _, port = DEFAULT_URL_FOR_TEST.rpartition(":")
        url = ":".join([host, str(int(port) + 10000 + rank)])

        print(f"[sgl] rank {rank} init server on url: {url}")
        process = popen_launch_server(
            model_name,
            url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                "--base-gpu-id",
                str(base_gpu_id),
                "--tp-size",
                str(tp_size),
                "--cuda-graph-max-bs-decode",
                2,
                "--tokenizer-path",
                model_name,
                "--remote-instance-weight-loader-seed-instance-ip",
                seed_instance_ip,
                "--remote-instance-weight-loader-seed-instance-service-port",
                seed_instance_service_port,
                "--remote-instance-weight-loader-send-weights-group-ports",
                f"[{','.join(str(port) for port in ports)}]",
                "--load-format",
                "remote_instance",
                "--remote-instance-weight-loader-backend",
                remote_instance_loader_backend,
                "--remote-instance-weight-loader-start-seed-via-transfer-engine",
                "--engine-info-bootstrap-port",
                str(6789 + rank),
                *ADMIN_LAUNCH_ARGS_FOR_TEST,
            ),
        )
    get_device_module().synchronize()

    event_dst_ready_list[rank - 1].set()

    # Get weights of destination instance loaded from remote instance.
    dst_params = []
    for parameter_name in checking_parameters:
        dst_params.append(
            engine.get_weights_by_name(parameter_name, truncate_size)
            if backend == "Engine"
            else requests.get(
                f"{url}/get_weights_by_name",
                json={"name": parameter_name, "truncate_size": truncate_size},
                headers=ADMIN_HEADERS_FOR_TEST,
            ).json()
        )

    param_queue.put((f"sgl_dp_{rank}_dst_params", dst_params))

    # Shutdown the engine or terminate the server process.
    if backend == "Engine":
        engine.shutdown()
    else:
        terminate_process(process)


def _run_load_weights_from_remote_instance(
    tp_size,
    dp_size,
    model_name,
    backends,
    truncate_size,
    checking_parameters,
    seed_instance_ip,
    seed_instance_service_port,
    seed_instance_group_base_port,
    remote_instance_loader_backend,
):
    print(
        f"Testing model: {model_name} tp_size: {tp_size}, dp_size: {dp_size} backend: {backends} remote_instance_loader_backend: {remote_instance_loader_backend}"
    )
    param_queue = mp.Queue()
    results = {}
    event_seed_ready = mp.Event()
    event_dst_ready_list = []
    for i in range(dp_size):
        event_dst_ready = mp.Event()
        event_dst_ready_list.append(event_dst_ready)

    context = mp.spawn(
        init_process,
        args=(
            param_queue,
            truncate_size,
            tp_size,
            model_name,
            backends,
            checking_parameters,
            seed_instance_ip,
            seed_instance_service_port,
            seed_instance_group_base_port,
            event_seed_ready,
            event_dst_ready_list,
            remote_instance_loader_backend,
        ),
        nprocs=1 + dp_size,
        join=False,
    )

    while len(results) < (1 + dp_size):
        try:
            key, value = param_queue.get(timeout=5)
            results[key] = value
        except Exception:
            if all(not p.is_alive() for p in context.processes):
                break

    context.join()

    if len(results) != (1 + dp_size):
        raise RuntimeError(
            f"Expected {(1 + dp_size)} parameters but got {len(results)}"
        )

    params = {
        "seed": results.get("seed_params"),
        "sgl_dp_1_dest": results.get("sgl_dp_1_dst_params"),
    }

    if dp_size == 2:
        dp2_params = {
            "sgl_dp_2_dest": results.get("sgl_dp_2_dst_params"),
        }
        assert all(v is not None for v in dp2_params.values())
        params.update(dp2_params)

    # Check the correctness of weights loaded from remote instance
    # by verifying the weights of seed instance and destination instance.
    for i in range(len(params["seed"])):
        verify_params_close(
            params["seed"][i],
            params["sgl_dp_1_dest"][i],
            f"sgl_dp_1_dst_params rank {i}",
        )

        if dp_size == 2:
            verify_params_close(
                params["seed"][i],
                params["sgl_dp_2_dest"][i],
                f"sgl_dp_2_dst_params rank {i}",
            )

    # Delete the context and close the parameter queue.
    del context
    param_queue.close()
    param_queue.join_thread()
    gc.collect()
    get_device_module().empty_cache()


class TestLoadWeightsFromRemoteInstance(CustomTestCase):
    @unittest.skipUnless(is_cuda(), "Peer snapshots require CUDA")
    def test_qwen3_peer_snapshot(self):
        self._check_peer_snapshot(
            "transfer_engine", {"MOONCAKE_PROTOCOL": "tcp", "MC_FORCE_TCP": "1"}
        )

    @unittest.skipUnless(is_cuda(), "Peer snapshots require CUDA")
    def test_qwen3_nixl_snapshot(self):
        self._check_peer_snapshot("nixl", {})

    def _check_peer_snapshot(self, backend, env):
        seed_url = DEFAULT_URL_FOR_TEST
        host, port = seed_url.rsplit(":", 1)
        reader_url = f"{host}:{find_available_port(int(port))}"
        args = [
            "--remote-instance-weight-loader-backend",
            backend,
            "--dtype",
            "bfloat16",
            "--mem-fraction-static",
            "0.35",
            "--cuda-graph-max-bs-decode",
            "4",
            "--cuda-graph-backend-prefill",
            "disabled",
            "--disable-flashinfer-autotune",
            *ADMIN_LAUNCH_ARGS_FOR_TEST,
        ]

        def launch(url, extra, logs=None):
            return popen_launch_server(
                "Qwen/Qwen3-0.6B",
                url,
                timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
                other_args=[*args, *extra],
                env=env,
                return_stdout_stderr=(logs, logs) if logs is not None else None,
            )

        def generate(url):
            response = requests.post(
                f"{url}/generate",
                json={
                    "text": "The capital of France is",
                    "sampling_params": {"temperature": 0, "max_new_tokens": 16},
                },
                timeout=60,
            )
            response.raise_for_status()
            return response.json()["output_ids"]

        seed = launch(seed_url, ["--remote-instance-weight-loader-start-seed"])
        try:
            response = requests.get(
                f"{seed_url}/remote_instance_snapshot",
                headers=ADMIN_HEADERS_FOR_TEST,
                timeout=10,
            )
            response.raise_for_status()
            advertised, version = msgspec.msgpack.decode(
                response.content, type=tuple[str, str]
            )
            self.assertEqual(advertised, backend)
            expected = generate(seed_url)
            self.assertTrue(expected)
            logs = io.StringIO()
            reader = launch(
                reader_url,
                [
                    "--base-gpu-id",
                    "1",
                    "--load-format",
                    "remote_instance",
                    "--remote-instance-weight-loader-seed-instance-ip",
                    "127.0.0.1",
                    "--remote-instance-weight-loader-seed-instance-service-port",
                    port,
                ],
                logs,
            )
            self.addCleanup(terminate_and_kill_process_tree, reader)
            self.assertIn(f"Loaded model from peer snapshot {version}", logs.getvalue())
        finally:
            terminate_and_kill_process_tree(seed)
        self.assertEqual(generate(reader_url), expected)

    def test_load_weights_from_remote_instance(self):

        assert get_device_count() >= 2, "At least 2 GPUs are required"
        backends = ["transfer_engine"] if is_xpu() else ["nccl", "transfer_engine"]
        # test_suits : tp, dp, model_name, backend, dst_instance_id
        if is_in_ci():
            # FIXME: refactor this test to have less random behavior
            mode = random.choice(["Engine", "Server"])
            remote_instance_loader_backend = random.choice(backends)
            test_suits = [
                (
                    1,
                    1,
                    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
                    [mode],
                    remote_instance_loader_backend,
                ),
            ]
        else:
            model = DEFAULT_SMALL_MODEL_NAME_FOR_TEST
            test_suits = [
                (tp, tp, model, modes, backend)
                for backend in backends
                for tp, modes in (
                    (1, ["Engine"]),
                    (1, ["Server"]),
                    (2, ["Engine", "Server"]),
                )
            ]

        truncate_size = 10
        checking_parameters = [
            "model.embed_tokens.weight",
            "model.layers.0.input_layernorm.weight",
            "model.layers.1.self_attn.q_proj.weight",
            "model.layers.2.self_attn.k_proj.weight",
            "model.layers.3.self_attn.v_proj.weight",
            "model.layers.4.self_attn.o_proj.weight",
            "model.layers.5.mlp.gate_proj.weight",
            "model.layers.6.mlp.up_proj.weight",
            "model.layers.7.mlp.down_proj.weight",
            "model.layers.8.post_attention_layernorm.weight",
            "model.norm.weight",
        ]

        for (
            tp_size,
            dp_size,
            model_name,
            backends,
            remote_instance_loader_backend,
        ) in test_suits:
            _run_load_weights_from_remote_instance(
                tp_size,
                dp_size,
                model_name,
                backends,
                truncate_size,
                checking_parameters,
                "127.0.0.1",
                DEFAULT_PORT_FOR_SRT_TEST_RUNNER + 1000,
                60000,
                remote_instance_loader_backend,
            )


if __name__ == "__main__":
    unittest.main()
