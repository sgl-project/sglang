"""MI35x InferenceX AgentX curve for Qwen3.8-Flash-Next MXFP4 with NEXTN MTP, one
point per run.

Runs the point AGENTX_POINT (``tp1-c1``, ``tp1-c12``, ``tp1-c80``, ...) of
InferenceX's ``qwen3.8next-fp4-mi355x-sglang-agentic-mtp`` row against this
checkout; see ``sglang.test.agentx_common``. Every point is one TP1 server: c1
and c2 run the AMD monokernel, c12 and c24 serve from GPU KV, and c48 and c80
offload KV to host DRAM with HiCache. InferenceX runs this row on a dated rocm10
nightly image and this nightly on the day's CI image, so the sglang builds differ.

amd/Qwen3.8-Flash-Next-Quark-MXFP4-AttnFP8-PLEFP8 (~125 GB) must already be in
the node's HF cache: a cold download may not finish within the server start
timeout.

Registry: nightly-perf-test-8-gpu-amd-mi35x-qwen38-flash-next-agentx suite
"""

import unittest

from sglang.test.agentx_common import POINT, run_point
from sglang.test.ci.ci_register import register_amd_ci

# The DRAM KV-offload pool of the HiCache points (c48, c80). The AgentX client
# refuses a dram point that does not declare it (InferenceX #5435), and this row's
# recipe does not: it is the recipe's hicache-size, 298 GB for the one TP rank.
KV_OFFLOAD_DRAM_SIZE = "298GB"

# Register for AMD CI - one AgentX point: model load, then InferenceX's one-hour
# measurement window (this row has no warmup grace).
register_amd_ci(
    est_time=9000,
    suite="nightly-perf-test-8-gpu-amd-mi35x-qwen38-flash-next-agentx",
    nightly=True,
)


# Not CustomTestCase: its CI retry would rerun a failed two-hour point and report
# the second attempt's numbers as a pass.
@unittest.skipUnless(POINT, "AGENTX_POINT is not set")
class TestQwen38FlashNextAgentXMI35x(unittest.TestCase):
    def test_agentx_point(self):
        run_point(
            self,
            config_key="qwen3.8next-fp4-mi355x-sglang-agentic-mtp",
            title="Qwen3.8-Flash-Next MXFP4 MTP",
            kv_offload_dram_size=KV_OFFLOAD_DRAM_SIZE,
        )


if __name__ == "__main__":
    unittest.main()
