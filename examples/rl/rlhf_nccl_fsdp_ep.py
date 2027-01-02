# SPDX-License-Identifier: Apache-2.0
"""FSDP2 trainer to an externally managed SGLang TP/EP HTTP server.

Run under torchrun with --checkpoint, --url, --tp (inference world size),
--device (first trainer CUDA ordinal). Use a matching local MoE checkpoint and
configure EP on the inference server to exercise expert-parallel loading.
Every trainer rank all-gathers; rank zero broadcasts each checkpoint tensor.
The dense-model smoke test does not establish MoE/EP correctness.
"""

import sys

from standalone_trainer import main

if __name__ == "__main__":
    sys.argv.append("--fsdp")
    main("nccl")
