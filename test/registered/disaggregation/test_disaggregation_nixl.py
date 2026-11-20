import json
import math
import os
import unittest
import uuid
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import requests

from sglang.srt.environ import envs
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.server_fixtures.disaggregation_fixture import (
    PDDisaggregationServerBase,
    assert_process_healthy,
    configure_nixl_pd_backend,
)
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    is_in_ci,
    popen_launch_pd_server,
    try_cached_model,
)

register_cuda_ci(est_time=331, stage="extra-b", runner_config="8-gpu-h20")
# base-c 8-GPU runner is required for TP4 prefill + TP4 decode.

NIXL_PREFILL_TP_SIZE = 4
NIXL_DECODE_TP_SIZE = 4
NIXL_DECODE_BASE_GPU_ID = 4
NIXL_PREFILL_UCX_NUM_THREADS = 2

# This is a PD transfer functional gate, not the standalone model-quality gate.
# The standalone Llama-3.1-8B GSM8K threshold is 0.80, while existing PD
# disaggregation coverage gates at 0.62. Keep NIXL above catastrophic transfer
# failure while leaving margin for PD/router/evaluator variance on 200 examples.
NIXL_GSM8K_SCORE_THRESHOLD = 0.62


def _nixl_backend_config(
    backend,
    backend_params_json,
    ucx_num_threads=NIXL_PREFILL_UCX_NUM_THREADS,
):
    backend_params = json.loads(backend_params_json)
    if not isinstance(backend_params, dict) or not all(
        isinstance(key, str) and isinstance(value, str)
        for key, value in backend_params.items()
    ):
        raise ValueError(
            "SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS must be a JSON object "
            "with string keys and string values"
        )

    if backend == "UCX":
        backend_params["num_threads"] = str(ucx_num_threads)
    elif backend == "OBJ":
        backend_params.setdefault("num_threads", "8")
    elif backend == "GDS_MT":
        backend_params.setdefault("thread_count", "8")
    elif backend == "UCCL":
        backend_params.setdefault("num_cpus", "8")

    return backend, backend_params


def _nixl_prefill_ucx_backend_env():
    backend = envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get()
    if backend != "UCX":
        return {}

    _, backend_params = _nixl_backend_config(
        backend,
        envs.SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS.get(),
        ucx_num_threads=NIXL_PREFILL_UCX_NUM_THREADS,
    )
    return {"SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS": json.dumps(backend_params)}


def _get_configured_nixl_backend_probe_error():
    backend = envs.SGLANG_DISAGGREGATION_NIXL_BACKEND.get()
    backend_params_json = envs.SGLANG_DISAGGREGATION_NIXL_BACKEND_PARAMS.get()

    try:
        from nixl._api import nixl_agent, nixl_agent_config, nixl_thread_sync_t
    except ImportError as e:
        return f"NIXL import failed: {e}"

    try:
        backend, backend_params = _nixl_backend_config(backend, backend_params_json)
    except (json.JSONDecodeError, ValueError) as e:
        return str(e)

    try:
        probe_num_threads = NIXL_PREFILL_UCX_NUM_THREADS if backend == "UCX" else 8
        agent_config = nixl_agent_config(
            backends=[],
            num_threads=probe_num_threads,
            sync_mode=nixl_thread_sync_t.NIXL_THREAD_SYNC_STRICT,
        )
        agent = nixl_agent(f"sglang_nixl_probe_{uuid.uuid4()}", agent_config)
        available_plugins = agent.get_plugin_list()
        if backend not in available_plugins:
            return (
                f"NIXL backend {backend!r} not found. "
                f"Available plugins: {available_plugins}."
            )
        agent.create_backend(backend, backend_params)
    except Exception as e:
        return f"NIXL backend probe failed: {e}"

    return None


def _has_configured_nixl_backend():
    return _get_configured_nixl_backend_probe_error() is None


def _require_configured_nixl_backend():
    error = _get_configured_nixl_backend_probe_error()
    if error is not None:
        raise RuntimeError(error)


def _clear_disagg_failure_env():
    # Failure injection is scoped to the failure test; clear inherited env so
    # Basic/Accuracy cannot run with injected transfer failures.
    os.environ.pop("SGLANG_TEST_DISAGG_FAILURE_PROB", None)


_HAS_CONFIGURED_NIXL_BACKEND = is_in_ci() or _has_configured_nixl_backend()


class NixlPDDisaggregationServerBase(PDDisaggregationServerBase):
    prefill_tp_size = NIXL_PREFILL_TP_SIZE
    decode_tp_size = NIXL_DECODE_TP_SIZE
    decode_base_gpu_id = NIXL_DECODE_BASE_GPU_ID

    @classmethod
    def start_prefill(cls):
        prefill_env = {
            **cls.extra_prefill_env,
            **_nixl_prefill_ucx_backend_env(),
        }
        prefill_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "prefill",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            str(cls.prefill_tp_size),
        ] + list(cls.extra_prefill_args)
        prefill_args += cls.transfer_backend + cls.rdma_devices_for(
            range(cls.prefill_tp_size)
        )
        cls.process_prefill = popen_launch_pd_server(
            cls.model,
            cls.prefill_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=prefill_args,
            env=prefill_env,
            return_stdout_stderr=(
                (cls._prefill_stdout_buf, cls._prefill_stderr_buf)
                if cls.capture_per_side_logs
                else None
            ),
        )

    @classmethod
    def start_decode(cls):
        decode_args = [
            "--trust-remote-code",
            "--disaggregation-mode",
            "decode",
            "--disaggregation-bootstrap-port",
            cls.bootstrap_port,
            "--tp",
            str(cls.decode_tp_size),
            "--base-gpu-id",
            str(cls.decode_base_gpu_id),
        ] + list(cls.extra_decode_args)
        decode_args += cls.transfer_backend + cls.rdma_devices_for(
            range(cls.decode_base_gpu_id, cls.decode_base_gpu_id + cls.decode_tp_size)
        )
        cls.process_decode = popen_launch_pd_server(
            cls.model,
            cls.decode_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=decode_args,
            env=cls.extra_decode_env,
            return_stdout_stderr=(
                (cls._decode_stdout_buf, cls._decode_stderr_buf)
                if cls.capture_per_side_logs
                else None
            ),
        )


@unittest.skipUnless(
    _HAS_CONFIGURED_NIXL_BACKEND,
    "NIXL with the configured backend is required for this test.",
)
class TestDisaggregationNixlBasic(NixlPDDisaggregationServerBase):
    """Mooncake owns the broad disaggregation functional matrix in
    test_disaggregation_basic.py; this is the NIXL-only subset.
    """

    @classmethod
    def setUpClass(cls):
        _require_configured_nixl_backend()
        _clear_disagg_failure_env()
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)
        configure_nixl_pd_backend(cls)
        cls.launch_all()

    def test_completion_returns_text_and_workers_stay_alive(self):
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of France is",
                "sampling_params": {"temperature": 0, "max_new_tokens": 16},
            },
            timeout=60,
        )
        self.assertEqual(response.status_code, 200, response.text)

        data = response.json()
        self.assertIn("text", data, f"Unexpected response shape: {data}")
        self.assertGreater(len(data["text"]), 0, "Generated text should not be empty")

        assert_process_healthy(self, "load balancer", self.process_lb, self.lb_url)
        assert_process_healthy(self, "prefill", self.process_prefill, self.prefill_url)
        assert_process_healthy(self, "decode", self.process_decode, self.decode_url)

    def test_logprob(self):
        response = requests.post(
            self.lb_url + "/generate",
            json={
                "text": "The capital of france is ",
                "sampling_params": {"temperature": 0},
                "return_logprob": True,
                "return_input_logprob": True,
                "logprob_start_len": 0,
            },
            timeout=60,
        )
        self.assertEqual(response.status_code, 200, response.text)

        meta_info = response.json()["meta_info"]
        completion_tokens = meta_info["completion_tokens"]
        input_logprobs = meta_info["input_token_logprobs"]
        output_logprobs = meta_info["output_token_logprobs"]

        self.assertEqual(len(output_logprobs), completion_tokens)
        self.assertGreater(len(input_logprobs), 0)

    def test_gsm8k_accuracy(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=200,
            num_threads=128,
            temperature=0.0,
        )

        metrics = run_sgl_eval(args)
        print(f"Evaluation metrics: {metrics}")
        self.assertGreater(
            metrics["score"],
            NIXL_GSM8K_SCORE_THRESHOLD,
            f"Expected NIXL PD transfer to preserve GSM8K accuracy, got {metrics}",
        )

        assert_process_healthy(self, "load balancer", self.process_lb, self.lb_url)
        assert_process_healthy(self, "prefill", self.process_prefill, self.prefill_url)
        assert_process_healthy(self, "decode", self.process_decode, self.decode_url)


@unittest.skipUnless(
    _HAS_CONFIGURED_NIXL_BACKEND,
    "NIXL with the configured backend is required for this test.",
)
class TestDisaggregationNixlSamplingMask(NixlPDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        _require_configured_nixl_backend()
        _clear_disagg_failure_env()
        super().setUpClass()
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)
        configure_nixl_pd_backend(cls)
        cls.extra_prefill_env = cls.extra_decode_env = {
            "SGLANG_ENABLE_DISAGG_SAMPLING_MASK": "1"
        }
        cls.extra_prefill_args = cls.extra_decode_args = [
            "--sampling-mask-max-tokens",
            "2",
            "--sampling-backend",
            "flashinfer",
        ]
        cls.launch_all()

    def test_sampling_mask_across_prefill_and_decode(self):
        def generate(url, biased_ids, mask, tokens, top_k=2, bootstrap=None):
            # Equal float32 logits give a known distribution on both workers.
            payload = {
                "text": "The capital of France is",
                "sampling_params": {
                    **({"top_k": top_k} if top_k is not None else {}),
                    "top_p": 0.95,
                    "ignore_eos": True,
                    "max_new_tokens": tokens,
                    "logit_bias": {str(i): 1e20 for i in biased_ids},
                },
                "return_sampling_mask": mask,
                "return_sampling_logprobs": True,
            }
            if bootstrap is not None:
                payload.update(bootstrap)
            return requests.post(url + "/generate", json=payload, timeout=90)

        for top_k in (2, None):
            # Both finite-k cutoff ties and top-p-only retain all three equal
            # probabilities. Neither can fit through a two-entry wire row.
            direct = generate(self.prefill_url, [10, 11, 12], True, 1, top_k=top_k)
            self.assertEqual(direct.status_code, 400, direct.text)
            self.assertIn("Sampling support exceeds", direct.text)
            # Pair prefill and decode directly so each leg's response is checked
            # without racing through the router's first-error short-circuit.
            bootstrap = {
                "bootstrap_host": self.base_host,
                "bootstrap_port": int(self.bootstrap_port),
                "bootstrap_room": uuid.uuid4().int & ((1 << 63) - 1),
            }
            with ThreadPoolExecutor(max_workers=2) as pool:
                prefill_future = pool.submit(
                    generate,
                    self.prefill_url,
                    [10, 11, 12],
                    True,
                    3,
                    top_k=top_k,
                    bootstrap=bootstrap,
                )
                decode_future = pool.submit(
                    generate,
                    self.decode_url,
                    [10, 11, 12],
                    True,
                    3,
                    top_k=top_k,
                    bootstrap=bootstrap,
                )
                prefill_overflow = prefill_future.result()
                decode_overflow = decode_future.result()
            self.assertEqual(prefill_overflow.status_code, 400, prefill_overflow.text)
            self.assertIn("Sampling support exceeds", prefill_overflow.text)
            self.assertNotIn("output_sampling_mask_logprobs", prefill_overflow.text)
            self.assertEqual(decode_overflow.status_code, 500, decode_overflow.text)
            self.assertNotIn("output_sampling_mask_logprobs", decode_overflow.text)

            for mask in (False, True):
                with self.subTest(mask=mask, top_k=top_k):
                    response = generate(self.lb_url, [10, 11], mask, 3, top_k=top_k)
                    self.assertEqual(response.status_code, 200, response.text)
                    result = response.json()
                    self.assertEqual(len(result["output_ids"]), 3)
                    meta = result["meta_info"]
                    for token, logprob in zip(
                        result["output_ids"],
                        meta["output_token_sampling_logprobs"],
                        strict=True,
                    ):
                        self.assertIn(token, [10, 11])
                        self.assertAlmostEqual(logprob, -math.log(2), places=5)
                    if not mask:
                        self.assertNotIn("output_sampling_mask_logprobs", meta)
                        continue
                    rows = meta["output_sampling_mask_logprobs"]
                    self.assertEqual(len(rows), 3)
                    for row in rows:
                        self.assertCountEqual([tid for _, tid in row], [10, 11])
                        for value, _ in row:
                            self.assertAlmostEqual(value, -math.log(2), places=5)


@unittest.skipUnless(
    _HAS_CONFIGURED_NIXL_BACKEND,
    "NIXL with the configured backend is required for this test.",
)
class TestDisaggregationNixlFailure(NixlPDDisaggregationServerBase):
    @classmethod
    def setUpClass(cls):
        _require_configured_nixl_backend()
        super().setUpClass()
        # 0.2, not the mooncake twin's 0.05: this test never inspects the eval
        # result, so the rate alone decides how much of the failure path runs;
        # over 50 requests 0.05 would leave an 8% chance of exercising none.
        os.environ["SGLANG_TEST_DISAGG_FAILURE_PROB"] = "0.2"
        cls.model = try_cached_model(DEFAULT_MODEL_NAME_FOR_TEST)
        configure_nixl_pd_backend(cls)
        cls.launch_all()

    @classmethod
    def tearDownClass(cls):
        os.environ.pop("SGLANG_TEST_DISAGG_FAILURE_PROB", None)
        super().tearDownClass()

    def test_gsm8k(self):
        args = SimpleNamespace(
            base_url=f"http://{self.base_host}:{self.lb_port}",
            eval_name="gsm8k",
            max_tokens=512,
            num_examples=50,
            num_threads=128,
        )

        # Tolerate eval/request errors; the gate is that workers stay healthy
        # after the injected transfer failures, not the score itself.
        try:
            metrics = run_sgl_eval(args)
            print(f"Evaluation metrics: {metrics}")
        except Exception as e:
            print(f"Test encountered expected errors: {e}")

        assert_process_healthy(self, "load balancer", self.process_lb, self.lb_url)
        assert_process_healthy(
            self, "prefill", self.process_prefill, self.prefill_url, "/health_generate"
        )
        assert_process_healthy(
            self, "decode", self.process_decode, self.decode_url, "/health_generate"
        )


if __name__ == "__main__":
    unittest.main()
