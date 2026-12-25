# Comprehensive test for hybrid parallelism (DP/TP attention, DP/TP Dense FFN, TP/EP Sparse FFN, DP/VP LM head) plus speculative decoding.

import unittest
from types import SimpleNamespace

from parameterized import parameterized_class

from sglang.srt.utils import kill_process_tree
from sglang.test.ci.ci_register import register_cuda_ci
from sglang.test.sgl_eval_utils import run_sgl_eval
from sglang.test.test_utils import (
    DEFAULT_DEEPEP_MODEL_NAME_FOR_TEST,
    DEFAULT_MLA_MODEL_NAME_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    DEFAULT_URL_FOR_TEST,
    CustomTestCase,
    popen_launch_server,
)

register_cuda_ci(est_time=8160, stage="weekly", runner_config="8-gpu-h200")

_DP4 = ("--attn-dp-size", "4")
_DP8 = ("--attn-dp-size", "8")
_DENSE = ("--moe-dense-tp-size", "1")
_LM_HEAD = ("--enable-dp-lm-head",)
_EP = ("--ep", "8")
_DEEPEP = ("--moe-a2a-backend", "deepep")
_MTP = (
    "--speculative-algo",
    "EAGLE",
    "--speculative-draft-model-path",
    "lmsys/DeepSeek-V3-0324-NextN",
    "--speculative-num-steps",
    "2",
    "--speculative-eagle-topk",
    "4",
    "--speculative-num-draft-tokens",
    "4",
)

# Keep the order stable for CI reruns of Test00 through Test59.
_LAYOUTS = (
    (),
    _DP4,
    _DP8,
    _DENSE,
    _DP4 + _DENSE,
    _DP8 + _DENSE,
    _DP4 + _LM_HEAD,
    _DP8 + _LM_HEAD,
    _DP4 + _DENSE + _LM_HEAD,
    _DP8 + _DENSE + _LM_HEAD,
)
_BACKENDS = (
    (DEFAULT_MLA_MODEL_NAME_FOR_TEST, ()),
    (
        DEFAULT_DEEPEP_MODEL_NAME_FOR_TEST,
        _DEEPEP + ("--cuda-graph-max-bs-decode", "128"),
    ),
    (DEFAULT_MLA_MODEL_NAME_FOR_TEST, _EP),
    (DEFAULT_DEEPEP_MODEL_NAME_FOR_TEST, _MTP),
    (
        DEFAULT_DEEPEP_MODEL_NAME_FOR_TEST,
        _DEEPEP
        + ("--cuda-graph-max-bs-decode", "32", "--max-running-requests", "32")
        + _MTP,
    ),
    (DEFAULT_DEEPEP_MODEL_NAME_FOR_TEST, _EP + _MTP),
)


@parameterized_class(
    ("model", "extra_args"),
    [(model, layout + backend) for model, backend in _BACKENDS for layout in _LAYOUTS],
    class_name_func=lambda cls, index, params: f"Test{index:02d}",
)
class TestHybridParallelism(CustomTestCase):
    @classmethod
    def setUpClass(cls):
        cls.base_url = DEFAULT_URL_FOR_TEST
        args = ["--trust-remote-code", "--tp", "8", *cls.extra_args]
        if cls.extra_args == _DENSE:
            args.extend(["--flashinfer-allreduce-fusion-backend", "auto"])
        cls.process = popen_launch_server(
            cls.model,
            cls.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=args,
        )

    @classmethod
    def tearDownClass(cls):
        kill_process_tree(cls.process.pid)

    def test_mmlu(self):
        args = SimpleNamespace(
            base_url=self.base_url,
            model=self.model,
            eval_name="mmlu",
            num_examples=64,
            num_threads=32,
        )

        metrics = run_sgl_eval(args)
        print(f"{metrics=}")
        self.assertGreater(metrics["score"], 0.48)


if __name__ == "__main__":
    unittest.main()
