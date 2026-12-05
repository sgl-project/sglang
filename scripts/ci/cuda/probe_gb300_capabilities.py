"""Verify Python/header and binary-media equivalents used by rootless GB300 CI."""

import argparse
import ctypes
import importlib.metadata
import json
import os
import platform
import shutil
import subprocess
import sys
import sysconfig
import tempfile
from pathlib import Path


def check_python_headers():
    import ensurepip
    import venv

    assert sys.version_info[:2] == (3, 12), sys.version
    assert hasattr(os, "memfd_create"), "Managed Python lacks os.memfd_create"
    include = Path(sysconfig.get_path("include"))
    assert (include / "Python.h").is_file(), include
    compiler = shutil.which("cc")
    assert compiler, "C compiler is unavailable"
    subprocess.run(
        [compiler, "-fsyntax-only", "-x", "c", f"-I{include}", "-"],
        input="#include <Python.h>\nint main(void) { return 0; }\n",
        text=True,
        check=True,
        timeout=30,
    )
    print("Python:", sys.executable, sys.version)
    print("Python.h compiled:", include)
    print("venv:", venv.__file__, "ensurepip:", ensurepip.version())


def check_media():
    import av
    import numpy as np
    from decord import VideoReader, cpu

    for package in ("av", "decord2", "numpy"):
        print(package, importlib.metadata.version(package))
    assert av.__version__ == "16.1.0", av.__version__
    print("PyAV FFmpeg libraries:", av.library_versions)
    originals = np.zeros((3, 32, 32, 3), dtype=np.uint8)
    for index, frame in enumerate(originals):
        frame[:] = (index * 60, 64, 128)
    with tempfile.TemporaryDirectory(prefix="sglang-media-") as directory:
        path = Path(directory) / "probe.mp4"
        with av.open(str(path), mode="w") as output:
            stream = output.add_stream("mpeg4", rate=3)
            stream.width = 32
            stream.height = 32
            stream.pix_fmt = "yuv420p"
            for original in originals:
                frame = av.VideoFrame.from_ndarray(original, format="rgb24")
                for packet in stream.encode(frame):
                    output.mux(packet)
            for packet in stream.encode():
                output.mux(packet)
        with av.open(str(path)) as source:
            decoded_av = np.stack(
                [frame.to_ndarray(format="rgb24") for frame in source.decode(video=0)]
            )
        reader = VideoReader(str(path), ctx=cpu(0), num_threads=1)
        assert len(reader) == len(originals), len(reader)
        decoded_decord = reader.get_batch(list(range(len(reader)))).asnumpy()
        for name, decoded in (("PyAV", decoded_av), ("Decord2", decoded_decord)):
            assert decoded.shape == originals.shape, (name, decoded.shape)
            error = np.abs(decoded.astype(float) - originals.astype(float)).mean()
            assert error < 8, (name, error)
            print(
                f"{name}: three frames decoded, shape={decoded.shape}, error={error:.3f}"
            )


def check_topology():
    """Check image prerequisites; the unchanged native tests prove behavior."""
    import pynvml

    for library in ("libnuma.so.1", "libibverbs.so.1", "libgdrapi.so"):
        ctypes.CDLL(library)
    numa = None
    if shutil.which("numactl"):
        numa = subprocess.run(
            ["numactl", "--hardware"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    pynvml.nvmlInit()
    try:
        count = pynvml.nvmlDeviceGetCount()
        names = []
        for index in range(count):
            name = pynvml.nvmlDeviceGetName(pynvml.nvmlDeviceGetHandleByIndex(index))
            names.append(name.decode() if isinstance(name, bytes) else name)
        # Native NUMA hardware coverage is conditional on this NVML identity.
        # Fail a mismatched pool instead of accepting an unexpected skip.
        assert count == 4 and all("GB300" in name for name in names), names
    finally:
        pynvml.nvmlShutdown()
    print(
        json.dumps(
            {
                "nvml_gpu_count": count,
                "nvml_gpu_names": names,
                "numactl_hardware": (
                    numa.stdout
                    if numa
                    else "numactl absent; native NUMA behavior remains under test"
                ),
                "rdma_sysfs_devices": sorted(
                    path.name for path in Path("/sys/class/infiniband").glob("*")
                ),
                "rdma_device_nodes": sorted(
                    path.name for path in Path("/dev/infiniband").glob("*")
                ),
                "interpretation": "Prerequisites only; native VMM fabric/POSIX and NUMA assertions remain required.",
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capability", choices=("python", "media", "topology"))
    args = parser.parse_args()
    assert os.getuid() == 1001, "Rootless verification must run under UID 1001"
    assert platform.system() == "Linux" and platform.machine() == "aarch64"
    {"python": check_python_headers, "media": check_media, "topology": check_topology}[
        args.capability
    ]()
