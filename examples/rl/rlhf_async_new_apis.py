# SPDX-License-Identifier: Apache-2.0
"""Stream a rollout while a trainer synchronizes weights through SGLang HTTP.

Uses retract mode to recompute KV state after the update. The report retains
stream events; acceptance compares a fresh post-update rollout with disk-loaded
weights. It does not claim token-by-token equivalence of the mixed-weight stream.
"""

from rlhf_http import main

if __name__ == "__main__":
    main("nccl", async_rollout=True)
