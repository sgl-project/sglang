from sglang.test.ci.ci_register import register_amd_ci

register_amd_ci(
    est_time=400,
    suite="nightly-test-1-gpu-amd-mi35x",
    nightly=True,
    disabled="gpt-oss is batch-invariant on ROCm only with #50080 and #55945",
)

import unittest

from test_update_weights_from_disk_blackwell import UpdateWeightsFromDiskBase

from sglang.test.test_utils import (
    ADMIN_LAUNCH_ARGS_FOR_TEST,
    DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
    CustomTestCase,
    popen_launch_server,
)


class TestServerUpdateWeightsFromDiskAiterMXFP4(
    UpdateWeightsFromDiskBase, CustomTestCase
):
    """A same-checkpoint reload of MXFP4 MoE weights served by aiter must succeed
    and leave the decode logprobs unchanged. Deterministic inference, because in
    normal mode the same greedy request does not repeat its logprobs on ROCm."""

    model = "openai/gpt-oss-20b"
    backend_test_suites = (
        # gpt-oss on ROCm disables prefill CUDA graphs by default.
        {
            "name": "aiter_mxfp4",
            "prefill_cuda_graph": False,
            "other_args": (
                "--enable-deterministic-inference",
                "--attention-backend",
                "triton",
            ),
        },
    )

    # torch_memory_saver is not available on ROCm: reload without offloading.
    def _launch_server(self, backend_test_suite):
        return popen_launch_server(
            self.model,
            self.base_url,
            timeout=DEFAULT_TIMEOUT_FOR_SERVER_LAUNCH,
            other_args=(
                *backend_test_suite.get("other_args", ()),
                *ADMIN_LAUNCH_ARGS_FOR_TEST,
            ),
            env=self.launch_env,
        )

    def _offload_engine_and_resume_weights(self):
        pass

    def _resume_kv_cache_and_cuda_graph(self):
        pass


if __name__ == "__main__":
    unittest.main()
