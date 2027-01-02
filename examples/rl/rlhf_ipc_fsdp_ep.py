# SPDX-License-Identifier: Apache-2.0
"""FSDP2 IPC trainer, colocated with a matching TP/EP inference server.

Use torchrun with trainer world size equal to inference TP and identical CUDA
visible-device mappings. Each rank materializes on its own GPU; rank zero gathers
IPC handles and submits one payload per inference rank. A local MoE checkpoint
and EP-enabled server are needed to validate expert parallelism.
"""

import sys

from standalone_trainer import main

if __name__ == "__main__":
    sys.argv.append("--fsdp")
    main("ipc")
