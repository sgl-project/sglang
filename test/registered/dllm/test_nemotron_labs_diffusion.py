import math
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

import requests
import torch

from sglang.kernels.ops.sampling import nemotron_diffusion_step
from sglang.srt.dllm.algorithm.nemotron_fast_diffuser import NemotronFastDiffuser
from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.test_utils import (
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=360, stage="base-b", runner_config="1-gpu-large")


class TestNemotronLabsDiffusion(CustomTestCase):
    def test_ar_and_diffusion_serve_distinct_concurrent_requests(self):
        with self.subTest("cuda_step_parity"):
            mask_id, block_size, vocab_size = 100, 32, 131072
            init_ids = torch.ones(block_size, dtype=torch.int64)
            init_ids[1:3] = mask_id
            for k, mask_high in ((25, True), (28, True), (1, False)):
                gap = k / 16.0
                row = torch.full((vocab_size,), -128.0)
                row[mask_id], row[17], row[18], row[19] = (
                    (gap, 0.0, -gap, -2 * gap)
                    if mask_high
                    else (-gap, 0.0, -2 * gap, -3 * gap)
                )
                mx = row.max().item()
                p = math.exp(-mx) / math.fsum(
                    map(math.exp, (row.double() - mx).tolist())
                )
                logits = torch.full((block_size, vocab_size), -128.0)
                logits[:, 17] = 0.0
                logits[1] = row
                for thr in (math.nextafter(p, 0.0), p, math.nextafter(p, 1.0)):
                    cfg = SimpleNamespace(
                        algorithm_config={"threshold": thr},
                        block_size=block_size,
                        mask_id=mask_id,
                        first_done_first_out_mode=True,
                    )
                    algo = NemotronFastDiffuser(cfg)
                    cpu_ids = init_ids.clone()
                    cuda_ids = init_ids.cuda()
                    cpu_done = algo.step(
                        SimpleNamespace(input_ids=cpu_ids), logits, [{}]
                    )
                    cuda_done = algo.step(
                        SimpleNamespace(input_ids=cuda_ids), logits.cuda(), [{}]
                    )
                    self.assertEqual(cuda_done, cpu_done)
                    self.assertEqual(cuda_ids.cpu().tolist(), cpu_ids.tolist())
            dense_logits = torch.full((block_size, vocab_size), -0.125)
            dense_logits[:, 17] = 0.0
            for dense_thr in (
                float.fromhex("0x1.2215f10b80f1bp-17"),
                float.fromhex("0x1.2215f10b80f1cp-17"),
            ):
                dense_algo = NemotronFastDiffuser(
                    SimpleNamespace(
                        algorithm_config={"threshold": dense_thr},
                        block_size=block_size,
                        mask_id=mask_id,
                        first_done_first_out_mode=True,
                    )
                )
                cpu_ids = init_ids.clone()
                cuda_ids = init_ids.cuda()
                cpu_done = dense_algo.step(
                    SimpleNamespace(input_ids=cpu_ids), dense_logits, [{}]
                )
                cuda_done = dense_algo.step(
                    SimpleNamespace(input_ids=cuda_ids), dense_logits.cuda(), [{}]
                )
                self.assertEqual(cuda_done, cpu_done)
                self.assertEqual(cuda_ids.cpu().tolist(), cpu_ids.tolist())
            ninf_logits = torch.full((block_size, vocab_size), -float("inf"))
            ninf_logits[:, 17], ninf_logits[:, 18] = 0.0, 0.0
            ninf_logits[1, 19] = -32.0
            ninf_algo = NemotronFastDiffuser(
                SimpleNamespace(
                    algorithm_config={"threshold": 0.9},
                    block_size=block_size,
                    mask_id=mask_id,
                    first_done_first_out_mode=True,
                )
            )
            cpu_ids = init_ids.clone()
            cuda_ids = init_ids.cuda()
            cpu_done = ninf_algo.step(
                SimpleNamespace(input_ids=cpu_ids), ninf_logits, [{}]
            )
            cuda_done = ninf_algo.step(
                SimpleNamespace(input_ids=cuda_ids), ninf_logits.cuda(), [{}]
            )
            self.assertEqual(cuda_done, cpu_done)
            self.assertEqual(cuda_ids.cpu().tolist(), cpu_ids.tolist())
            tmd_logits = torch.full((block_size, vocab_size), -128.0)
            tmd_logits[:, 17] = 0.0
            tmd_logits[1, mask_id] = -0.1435546875
            tmd_logits[2, 17], tmd_logits[2, 18] = -128.0, 0.0
            for tmd_thr, tmd_extra in (
                (0.9, -36.25),
                (float.fromhex("0x1.1257f03441b1ep-1"), -128.0),
            ):
                tmd_logits[1, 19] = tmd_extra
                tmd_logits[2, mask_id] = (
                    -128.0 if tmd_extra == -128.0 else -0.1435546875
                )
                tmd_algo = NemotronFastDiffuser(
                    SimpleNamespace(
                        algorithm_config={"threshold": tmd_thr},
                        block_size=block_size,
                        mask_id=mask_id,
                        first_done_first_out_mode=True,
                    )
                )
                cpu_ids = init_ids.clone()
                cuda_ids = init_ids.cuda()
                strided_ids = init_ids.cuda()
                strided_logits = torch.stack(
                    [tmd_logits.cuda(), tmd_logits.cuda()], dim=-1
                )[:, :, 0]
                cpu_done = tmd_algo.step(
                    SimpleNamespace(input_ids=cpu_ids), tmd_logits, [{}]
                )
                cuda_done = tmd_algo.step(
                    SimpleNamespace(input_ids=cuda_ids), tmd_logits.cuda(), [{}]
                )
                strided_done = tmd_algo.step(
                    SimpleNamespace(input_ids=strided_ids), strided_logits, [{}]
                )
                self.assertEqual(cuda_done, cpu_done)
                self.assertEqual(cuda_ids.cpu().tolist(), cpu_ids.tolist())
                self.assertEqual(strided_done, cpu_done)
                self.assertEqual(strided_ids.cpu().tolist(), cpu_ids.tolist())
            wide_size = 1025
            wide_ids = torch.ones(wide_size, dtype=torch.int64)
            wide_ids[1], wide_ids[-1] = mask_id, mask_id
            wide_logits = torch.full((wide_size, vocab_size), -10.0)
            wide_logits[:, 17] = 20.0
            wide_algo = NemotronFastDiffuser(
                SimpleNamespace(
                    algorithm_config={"threshold": 0.9},
                    block_size=wide_size,
                    mask_id=mask_id,
                    first_done_first_out_mode=True,
                )
            )
            wide_cpu = wide_ids.clone()
            wide_cuda = wide_ids.cuda()
            wide_cpu_done = wide_algo.step(
                SimpleNamespace(input_ids=wide_cpu), wide_logits, [{}]
            )
            with patch(
                "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.nemotron_diffusion_step",
                wraps=nemotron_diffusion_step,
            ) as wide_step:
                wide_cuda_done = wide_algo.step(
                    SimpleNamespace(input_ids=wide_cuda), wide_logits.cuda(), [{}]
                )
            self.assertEqual(wide_step.call_count, 1)
            self.assertEqual(wide_cuda_done, wide_cpu_done)
            self.assertEqual(wide_cuda.cpu().tolist(), wide_cpu.tolist())
            ninf0_logits = torch.full((block_size, vocab_size), -torch.inf)
            ninf0_logits[:, 0] = 0.0
            ninf0_init = torch.full((block_size,), 2, dtype=torch.int64)
            ninf0_init[1:3] = 0
            for ninf0_thr, exp_done, exp_head in (
                (0.0, [True], [2, 1, 1, 2]),
                (0.9, [False], [2, 1, 0, 2]),
            ):
                ninf0_algo = NemotronFastDiffuser(
                    SimpleNamespace(
                        algorithm_config={"threshold": ninf0_thr},
                        block_size=block_size,
                        mask_id=0,
                        first_done_first_out_mode=True,
                    )
                )
                c_ids = ninf0_init.clone()
                g_ids = ninf0_init.cuda()
                s_ids = ninf0_init.cuda()
                s_logits = torch.stack(
                    [ninf0_logits.cuda(), ninf0_logits.cuda()], dim=-1
                )[:, :, 0]
                c_done = ninf0_algo.step(
                    SimpleNamespace(input_ids=c_ids), ninf0_logits, [{}]
                )
                g_done = ninf0_algo.step(
                    SimpleNamespace(input_ids=g_ids), ninf0_logits.cuda(), [{}]
                )
                s_done = ninf0_algo.step(
                    SimpleNamespace(input_ids=s_ids), s_logits, [{}]
                )
                self.assertEqual(c_done, exp_done)
                self.assertEqual(c_ids[:4].tolist(), exp_head)
                self.assertEqual(g_done, exp_done)
                self.assertEqual(g_ids.cpu()[:4].tolist(), exp_head)
                self.assertEqual(s_done, exp_done)
                self.assertEqual(s_ids.cpu()[:4].tolist(), exp_head)
            sub_logits = torch.full((block_size, vocab_size), -100.0)
            sub_logits[:, 17] = 0.0
            sub_logits[:, mask_id] = 710.0
            for sub_thr, exp_done, exp_head in (
                (float.fromhex("0x0.33802fd28b3c2p-1022"), [True], [1, 17, 17, 1]),
                (float.fromhex("0x0.33802fd28b3c4p-1022"), [False], [1, 17, 100, 1]),
            ):
                sub_algo = NemotronFastDiffuser(
                    SimpleNamespace(
                        algorithm_config={"threshold": sub_thr},
                        block_size=block_size,
                        mask_id=mask_id,
                        first_done_first_out_mode=True,
                    )
                )
                c_ids = init_ids.clone()
                g_ids = init_ids.cuda()
                s_ids = init_ids.cuda()
                s_logits = torch.stack([sub_logits.cuda(), sub_logits.cuda()], dim=-1)[
                    :, :, 0
                ]
                c_done = sub_algo.step(
                    SimpleNamespace(input_ids=c_ids), sub_logits, [{}]
                )
                g_done = sub_algo.step(
                    SimpleNamespace(input_ids=g_ids), sub_logits.cuda(), [{}]
                )
                s_done = sub_algo.step(SimpleNamespace(input_ids=s_ids), s_logits, [{}])
                self.assertEqual(c_done, exp_done)
                self.assertEqual(c_ids[:4].tolist(), exp_head)
                self.assertEqual(g_done, exp_done)
                self.assertEqual(g_ids.cpu()[:4].tolist(), exp_head)
                self.assertEqual(s_done, exp_done)
                self.assertEqual(s_ids.cpu()[:4].tolist(), exp_head)
            forced_ids = torch.full((block_size,), mask_id, dtype=torch.int64)
            forced_ids[0] = 1
            forced_logits = torch.full((block_size, vocab_size), -20.0)
            forced_logits[:, :20] = 0.0
            forced_algo = NemotronFastDiffuser(
                SimpleNamespace(
                    algorithm_config={"threshold": 0.9},
                    block_size=block_size,
                    mask_id=mask_id,
                    first_done_first_out_mode=True,
                )
            )
            cpu_ids = forced_ids.clone()
            cuda_ids = forced_ids.cuda()
            cpu_done = forced_algo.step(
                SimpleNamespace(input_ids=cpu_ids), forced_logits, [{}]
            )
            cuda_done = forced_algo.step(
                SimpleNamespace(input_ids=cuda_ids), forced_logits.cuda(), [{}]
            )
            self.assertEqual(cuda_done, cpu_done)
            self.assertEqual(cuda_ids.cpu().tolist(), cpu_ids.tolist())
            nf_logits = torch.full((block_size, vocab_size), -10.0)
            nf_logits[:, 11] = 10.0
            nf_logits[1, 11] = -10.0
            nf_logits[1, 2] = -2.0
            nf_logits[1, 6] = -2.0
            nf_logits[1, 7] = -2.0
            nf_logits[2, 11] = -10.0
            nf_logits[2, 3] = float("nan")
            nf_logits[3, 11] = -10.0
            nf_logits[3, 5] = 0.0
            nf_logits[3, 6] = -1.0
            nf_init = torch.full((block_size,), 11, dtype=torch.int64)
            nf_init[1:4] = mask_id
            nf_c, nf_g, nf_s, nf_f64 = (
                nf_init.clone(),
                nf_init.cuda(),
                nf_init.cuda(),
                nf_init.cuda(),
            )
            nf_slg = torch.stack([nf_logits.cuda(), nf_logits.cuda()], dim=-1)[:, :, 0]
            self.assertEqual(
                (
                    forced_algo.step(SimpleNamespace(input_ids=nf_c), nf_logits, [{}]),
                    nf_c[:5].tolist(),
                ),
                ([False], [11, mask_id, mask_id, 5, 11]),
            )
            self.assertEqual(
                (
                    forced_algo.step(
                        SimpleNamespace(input_ids=nf_g), nf_logits.cuda(), [{}]
                    ),
                    nf_g.cpu()[:5].tolist(),
                ),
                ([False], [11, mask_id, mask_id, 5, 11]),
            )
            with patch(
                "sglang.srt.dllm.algorithm.nemotron_fast_diffuser.nemotron_diffusion_step",
                wraps=nemotron_diffusion_step,
            ) as strided_step:
                nf_s_done = forced_algo.step(
                    SimpleNamespace(input_ids=nf_s), nf_slg, [{}]
                )
            self.assertEqual(strided_step.call_count, 1)
            self.assertEqual(
                (nf_s_done, nf_s.cpu()[:5].tolist()),
                ([False], [11, mask_id, mask_id, 5, 11]),
            )
            self.assertEqual(
                (
                    forced_algo.step(
                        SimpleNamespace(input_ids=nf_f64),
                        nf_logits.double().cuda(),
                        [{}],
                    ),
                    nf_f64.cpu()[:5].tolist(),
                ),
                ([False], [11, mask_id, mask_id, 5, 11]),
            )

        model = "nvidia/Nemotron-Labs-Diffusion-8B"
        url = DEFAULT_URL_FOR_TEST
        cases = [
            ("Reply with just the answer. What is 15% of 240?", "36"),
            ("Reply with just the name. What is the capital of France?", "Paris"),
            ("Translate to French: The cat is sleeping.", "chat"),
            ("Explain in one short sentence why ice floats on water.", "less dense"),
        ]
        ar_output_ids = {}
        for algorithm in (None, "NemotronFastDiffuser", "NemotronLinearSpec"):
            args = [
                "--context-length",
                "4096",
                "--max-running-requests",
                "4",
                "--max-total-tokens",
                "8192",
                "--cuda-graph-bs-decode",
                "1",
                "2",
                "4",
            ]
            if algorithm is not None:
                args += ["--dllm-algorithm", algorithm]
            process = popen_launch_server(
                model, url, timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH, other_args=args
            )
            try:

                def generate(case):
                    question, answer = case
                    response = requests.post(
                        url + "/v1/chat/completions",
                        json={
                            "model": model,
                            "messages": [{"role": "user", "content": question}],
                            "temperature": 0,
                            "max_tokens": 256,
                        },
                        timeout=180,
                    )
                    response.raise_for_status()
                    text = response.json()["choices"][0]["message"]["content"]
                    self.assertIn(answer, text)
                    return text

                with self.subTest(algorithm=algorithm):
                    for case in cases:
                        generate(case)
                    for concurrency in (2, 3, 4):
                        with ThreadPoolExecutor(max_workers=concurrency) as pool:
                            list(pool.map(generate, cases[:concurrency]))
                    for limit in (1, 31, 33):
                        response = requests.post(
                            url + "/generate",
                            json={
                                "text": "Count from one to one hundred:",
                                "sampling_params": {
                                    "temperature": 0,
                                    "max_new_tokens": limit,
                                    "ignore_eos": True,
                                },
                            },
                            timeout=180,
                        )
                        response.raise_for_status()
                        data = response.json()
                        self.assertEqual(data["meta_info"]["completion_tokens"], limit)
                        self.assertNotIn(100, data["output_ids"])
                        if algorithm is None:
                            ar_output_ids[limit] = data["output_ids"]
                        elif algorithm == "NemotronLinearSpec":
                            self.assertEqual(
                                data["output_ids"],
                                ar_output_ids[limit],
                                f"Self-speculation differs from AR at limit {limit}",
                            )
                    if algorithm is not None:
                        for unsupported in (
                            {"temperature": 1},
                            {"frequency_penalty": 0.5},
                            {"logprobs": True},
                        ):
                            with self.subTest(unsupported=unsupported):
                                response = requests.post(
                                    url + "/v1/chat/completions",
                                    json={
                                        "model": model,
                                        "messages": [
                                            {"role": "user", "content": cases[0][0]}
                                        ],
                                        "temperature": 0,
                                        "max_tokens": 32,
                                        **unsupported,
                                    },
                                    timeout=180,
                                )
                                self.assertEqual(response.status_code, 400)
                                self.assertIn(
                                    f"{algorithm} supports greedy decoding",
                                    response.text,
                                )
                        readout = requests.post(
                            url + "/generate",
                            json={
                                "text": cases[0][0],
                                "sampling_params": {
                                    "temperature": 0,
                                    "max_new_tokens": 0,
                                },
                                "token_indices_to_pool": [0],
                            },
                            timeout=180,
                        )
                        self.assertEqual(readout.status_code, 400)
                        self.assertIn(
                            f"{algorithm} supports greedy decoding",
                            readout.text,
                        )
                        generate(cases[0])
                        sid = requests.post(
                            url + "/open_session",
                            json={"capacity_of_str_len": 1024},
                            timeout=60,
                        ).json()
                        try:
                            s0 = requests.post(
                                url + "/generate",
                                json={
                                    "input_ids": [10, 11, 12],
                                    "sampling_params": {
                                        "temperature": 0,
                                        "max_new_tokens": 4,
                                        "ignore_eos": True,
                                    },
                                    "session_params": {"id": sid},
                                },
                                timeout=60,
                            )
                            s0.raise_for_status()
                            s0_data = s0.json()
                            self.assertEqual(
                                s0_data["meta_info"]["completion_tokens"], 4
                            )
                            s1 = requests.post(
                                url + "/generate",
                                json={
                                    "input_ids": [13],
                                    "sampling_params": {
                                        "temperature": 0,
                                        "max_new_tokens": 4,
                                        "ignore_eos": True,
                                    },
                                    "session_params": {
                                        "id": sid,
                                        "rid": s0_data["meta_info"]["id"],
                                    },
                                },
                                timeout=60,
                            )
                            s1.raise_for_status()
                            self.assertEqual(
                                s1.json()["meta_info"]["completion_tokens"], 4
                            )
                            stop_id = s0_data["output_ids"][0]
                            s_stop = requests.post(
                                url + "/generate",
                                json={
                                    "input_ids": [10, 11, 12],
                                    "sampling_params": {
                                        "temperature": 0,
                                        "max_new_tokens": 32,
                                        "stop_token_ids": [stop_id],
                                    },
                                    "session_params": {"id": sid},
                                },
                                timeout=60,
                            )
                            s_stop.raise_for_status()
                            s_stop_data = s_stop.json()
                            self.assertEqual(
                                s_stop_data["meta_info"]["completion_tokens"], 1
                            )
                            s_cont = requests.post(
                                url + "/generate",
                                json={
                                    "input_ids": [13],
                                    "sampling_params": {
                                        "temperature": 0,
                                        "max_new_tokens": 4,
                                        "ignore_eos": True,
                                    },
                                    "session_params": {
                                        "id": sid,
                                        "rid": s_stop_data["meta_info"]["id"],
                                    },
                                },
                                timeout=60,
                            )
                            s_cont.raise_for_status()
                            s_cont_data = s_cont.json()
                            self.assertEqual(
                                s_cont_data["meta_info"]["prompt_tokens"], 5
                            )
                            self.assertEqual(
                                s_cont_data["meta_info"]["completion_tokens"], 4
                            )
                            for suffix, extra, expected_err in (
                                (
                                    "penalty",
                                    {
                                        "sampling_params": {
                                            "temperature": 0,
                                            "frequency_penalty": 0.5,
                                            "max_new_tokens": 4,
                                        }
                                    },
                                    f"{algorithm} supports greedy decoding",
                                ),
                                (
                                    "logprob",
                                    {
                                        "return_logprob": True,
                                        "sampling_params": {
                                            "temperature": 0,
                                            "max_new_tokens": 4,
                                        },
                                    },
                                    f"{algorithm} supports greedy decoding",
                                ),
                                (
                                    "routed_experts",
                                    {
                                        "return_routed_experts": True,
                                        "routed_experts_start_len": 99,
                                        "sampling_params": {
                                            "temperature": 0,
                                            "max_new_tokens": 4,
                                        },
                                    },
                                    "routed_experts_start_len",
                                ),
                            ):
                                bad_rid = f"{sid}-rejected-{suffix}"
                                s_bad = requests.post(
                                    url + "/generate",
                                    json={
                                        "rid": bad_rid,
                                        "input_ids": [14, 15, 16],
                                        "session_params": {"id": sid},
                                        **extra,
                                    },
                                    timeout=60,
                                )
                                self.assertEqual(s_bad.status_code, 400)
                                self.assertIn(expected_err, s_bad.text)
                                s_bad_child = requests.post(
                                    url + "/generate",
                                    json={
                                        "input_ids": [17],
                                        "sampling_params": {
                                            "temperature": 0,
                                            "max_new_tokens": 4,
                                        },
                                        "session_params": {"id": sid, "rid": bad_rid},
                                    },
                                    timeout=60,
                                )
                                self.assertEqual(s_bad_child.status_code, 400)
                                self.assertIn(
                                    "Invalid request session id", s_bad_child.text
                                )
                        finally:
                            requests.post(
                                url + "/close_session",
                                json={"session_id": sid},
                                timeout=60,
                            )
                        bad_stream_open = requests.post(
                            url + "/open_session",
                            json={"capacity_of_str_len": 1024, "streaming": True},
                            timeout=60,
                        )
                        self.assertEqual(bad_stream_open.status_code, 400)
                        bad_stream_msg = bad_stream_open.json()["error"]["message"]
                        self.assertIn("ordinary session", bad_stream_msg)
                        self.assertNotIn("--enable-streaming-session", bad_stream_msg)
            finally:
                kill_process_tree(process.pid)


if __name__ == "__main__":
    unittest.main()
