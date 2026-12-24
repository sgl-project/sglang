#!/usr/bin/env bash
# Manual only. The single-device PPU workflow does not run this suite.
# Run inside a SAIL environment with eight visible devices and the matching
# SGLANG_TEST_MINIMAX_M31_FLASH_{FP8,INT8}_MODEL checkpoint mounted.
set -euo pipefail

cd "$(dirname "${BASH_SOURCE[0]}")/../../.."
python3 - <<'PY'
import sgl_eval  # Required for GSM8K. Fail before starting the server if missing.
import torch
from sglang.srt.utils import is_sail

if not is_sail() or torch.cuda.device_count() < 8:
    raise SystemExit("MiniMax MSA requires eight visible SAIL devices")
if not any(board in torch.cuda.get_device_name() for board in ("M890", "810E")):
    raise SystemExit("MiniMax MSA requires M890 or 810E")
PY

exec python3 test/run_suite.py --hw ppu --suite nightly-test-8-gpu-ppu --timeout-per-file 7200
