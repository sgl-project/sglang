# SPDX-License-Identifier: Apache-2.0
"""Two disjoint trainer processes send alternating checkpoint parameters.

Uses one short-lived NCCL group per source within one begin/end update session.
This differs from vLLM's shared multi-source communicator. TP1 requires 3 GPUs;
TP2 requires 4. Each trainer reads checkpoint shards but sends only its owned
parameters. Verify the union/disjointness using the per-source JSON reports.
"""

from rlhf_http import main

if __name__ == "__main__":
    main("nccl", external_trainer=True, sources=2)
