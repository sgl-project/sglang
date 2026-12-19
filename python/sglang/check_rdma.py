"""Check local InfiniBand/RoCE prerequisites for PD disaggregation."""

import argparse
import importlib
import os
import resource
import subprocess
from pathlib import Path


def _run(command):
    try:
        result = subprocess.run(
            command, capture_output=True, text=True, check=True, timeout=10
        )
        return result.stdout
    except (subprocess.SubprocessError, OSError) as error:
        print(f"  Unable to run {' '.join(command)}: {error}")
        return None


def _check_backend(backend):
    if backend == "nixl":
        module_name = "nixl._api"
        symbols = ("nixl_agent", "nixl_agent_config", "nixl_thread_sync_t")
    elif os.environ.get("SGLANG_MOONCAKE_TRANSFER_ENGINE") == "tent":
        module_name = "tent"
        symbols = ("TransferEngine", "TentException")
    else:
        module_name = "mooncake.engine"
        symbols = ("TransferEngine",)

    try:
        try:
            module = importlib.import_module(module_name)
        except ImportError:
            if module_name != "tent":
                raise
            # Match the worker's fallback for packaged TENT bindings.
            module_name = "mooncake.tent"
            module = importlib.import_module(module_name)
        for symbol in symbols:
            getattr(module, symbol)
    except (ImportError, OSError, RuntimeError, AttributeError) as error:
        print(f"Transfer backend {backend}: unable to load {module_name}: {error}")
        return False

    print(f"Transfer backend {backend}: {module_name} bindings importable")
    return True


def check_rdma(backend, ib_devices):
    print("RDMA device access:")
    has_uverbs = any(Path("/dev/infiniband").glob("uverbs*"))
    if not has_uverbs:
        print("  No uverbs devices found. Expose /dev/infiniband to the container.")

    output = _run(["ibv_devinfo", "-l"])
    visible = output.splitlines()[1:] if output else []
    visible = [line.strip() for line in visible if line.strip()]
    print(f"  Visible HCAs: {', '.join(visible) or 'none'}")

    devices = ib_devices or visible
    active = []
    for device in devices:
        if device not in visible:
            print(f"  {device}: not visible")
            continue
        detail = _run(["ibv_devinfo", "-d", device])
        if detail is None:
            continue
        states = [
            line.split(":", 1)[1].strip()
            for line in detail.splitlines()
            if line.strip().startswith("state:")
        ]
        print(f"  {device}: {', '.join(states) or 'unknown port state'}")
        if any(state.startswith("PORT_ACTIVE") for state in states):
            active.append(device)

    if ib_devices:
        rdma_ready = all(device in active for device in ib_devices)
    else:
        rdma_ready = bool(active)
    if not rdma_ready:
        print(
            "  Check for an active port on each selected HCA, or at least one HCA "
            "if no devices are selected."
        )

    print("Memory lock limit:")
    soft, hard = resource.getrlimit(resource.RLIMIT_MEMLOCK)
    for name, limit in (("soft", soft), ("hard", hard)):
        value = "unlimited" if limit == resource.RLIM_INFINITY else f"{limit} bytes"
        print(f"  {name}: {value}")
    if soft != resource.RLIM_INFINITY:
        print("  Verify the limit is sufficient for RDMA memory registration.")

    available = _check_backend(backend)

    print("Network settings:")
    for name in (
        "NCCL_IB_DISABLE",
        "NCCL_IB_HCA",
        "NCCL_SOCKET_IFNAME",
        "UCX_NET_DEVICES",
        "NIXL_UCX_NET_DEVICES",
        "MOONCAKE_PROTOCOL",
        "SGLANG_MOONCAKE_TRANSFER_ENGINE",
        "SGLANG_DISAGGREGATION_NIXL_BACKEND",
    ):
        print(f"  {name}={os.environ.get(name, '<unset>')}")
    if os.environ.get("NCCL_IB_DISABLE") == "1":
        print("  NCCL InfiniBand/RoCE transport is disabled.")
    print("  NCCL and the KV transfer backend may select different devices.")

    try:
        import torch

        print(f"NCCL version: {torch.cuda.nccl.version()}")
    except (ImportError, AttributeError, RuntimeError, OSError) as error:
        print(f"NCCL version unavailable: {error}")

    if backend == "nixl":
        ucx_version = _run(["ucx_info", "-v"])
        if ucx_version:
            print(f"UCX: {ucx_version.splitlines()[0]}")

    ready = has_uverbs and rdma_ready and available
    print(f"Local RDMA checks: {'PASS' if ready else 'FAIL'}")
    print("Peer connectivity and actual KV transfers require a separate test.")
    return 0 if ready else 1


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--backend", choices=("mooncake", "nixl"), default="mooncake")
    parser.add_argument(
        "--ib-device",
        help="Comma-separated HCA names, such as mlx5_0,mlx5_1.",
    )
    args = parser.parse_args()
    devices = []
    if args.ib_device is not None:
        devices = [device.strip() for device in args.ib_device.split(",")]
        if not all(devices):
            parser.error("--ib-device requires a comma-separated list of HCA names")
    return check_rdma(args.backend, devices)


if __name__ == "__main__":
    raise SystemExit(main())
