"""Run the registered weight cache tests against a local checkpoint.

python test/manual/test_weight_cache_e2e.py --model-path /models/Qwen3-0.6B --tp-size 2
python test/manual/test_weight_cache_e2e.py --model-path /models/Qwen3-30B-A3B --expect-raw
"""

import argparse
import sys
import unittest
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--model-path", required=True)
    parser.add_argument("--tp-size", type=int, default=1)
    parser.add_argument("--pp-size", type=int, default=1)
    parser.add_argument("--load-format", default="auto")
    parser.add_argument("--dtype", default="auto")
    parser.add_argument("--quantization")
    parser.add_argument("--trust-remote-code", action="store_true")
    parser.add_argument("--timeout", type=int, default=1800)
    parser.add_argument(
        "--weight-cache-transport",
        choices=["auto", "vmm_fd", "torch_ipc"],
        default="auto",
    )
    parser.add_argument(
        "--expect-raw",
        action="store_true",
        help="Check an empty daemon and raw checkpoint load for unsupported models or formats.",
    )
    args = parser.parse_args()
    if min(args.tp_size, args.pp_size, args.timeout) < 1:
        parser.error("TP size, PP size and timeout must be positive")

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from registered.model_loading import test_weight_cache_daemon as suite

    raw = (
        args.expect_raw
        or args.weight_cache_transport == "torch_ipc"
        or args.pp_size > 1
        or args.quantization is not None
        or args.dtype not in ("auto", "bfloat16", "bf16")
    )
    if raw:
        cls = suite.TestWeightCacheDaemonRawFallback
    elif args.tp_size == 2:
        cls = suite.TestWeightCacheDaemonTP2VmmFd
    else:
        cls = suite.TestWeightCacheDaemonTP1SmokeVmmFd
    suite.DEFAULT_MODEL = args.model_path
    cls.tp_size = args.tp_size
    cls.pp_size = args.pp_size
    cls.timeout = args.timeout
    cls.server_args = [
        "--weight-cache-transport",
        args.weight_cache_transport,
        "--load-format",
        args.load_format,
        "--dtype",
        args.dtype,
    ]
    if args.quantization:
        cls.server_args.extend(["--quantization", args.quantization])
    if args.trust_remote_code:
        cls.server_args.append("--trust-remote-code")
    cls.daemon_args = cls.server_args.copy()

    tests = unittest.defaultTestLoader.loadTestsFromTestCase(cls)
    result = unittest.TextTestRunner(verbosity=2).run(tests)
    return 0 if result.wasSuccessful() and result.testsRun and not result.skipped else 1


if __name__ == "__main__":
    sys.exit(main())
