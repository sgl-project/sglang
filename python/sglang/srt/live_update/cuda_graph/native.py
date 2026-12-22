"""Optional host-only CUDA driver accelerator. No compilation during graph updates."""

from __future__ import annotations

import ctypes
import functools
import importlib.util
import logging
import os
import subprocess
import sysconfig
import tempfile
from pathlib import Path

from sglang.srt.live_update.cuda_graph import driver


@functools.lru_cache(maxsize=1)
def load_boundary():
    """Optional fast path for local monitoring; no PyTorch headers or nvcc."""
    cuda = Path(os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda")
    try:
        with tempfile.TemporaryDirectory(prefix="sglang-boundary-") as tmp:
            lib = Path(tmp) / "_sgl_boundary.so"
            subprocess.run(
                [
                    os.getenv("CXX") or "c++",
                    "-std=c++17",
                    "-O2",
                    "-fPIC",
                    "-shared",
                    f"-I{cuda / 'include'}",
                    f"-I{sysconfig.get_path('include')}",
                    str(Path(__file__).with_name("boundary.cpp")),
                    "-l:libcuda.so.1",
                    "-o",
                    str(lib),
                ],
                check=True,
                timeout=30,
            )
            spec = importlib.util.spec_from_file_location("_sgl_boundary", lib)
            module = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(module)
            return module
    except (OSError, subprocess.SubprocessError, ImportError) as exc:
        logging.getLogger(__name__).warning("Using Python CUDA capture probes: %s", exc)
        return None


@functools.lru_cache(maxsize=1)
def load_splicer():
    """Build once, explicitly at updater construction, outside capture/latency windows."""
    cuda = Path(os.getenv("CUDA_HOME") or os.getenv("CUDA_PATH") or "/usr/local/cuda")
    with tempfile.TemporaryDirectory(prefix="sglang-graph-") as tmp:
        lib = Path(tmp) / "splice.so"
        subprocess.run(
            [
                os.getenv("CXX") or "c++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                f"-I{cuda / 'include'}",
                str(Path(__file__).with_name("splice.cpp")),
                "-l:libcuda.so.1",
                "-o",
                str(lib),
            ],
            check=True,
            timeout=90,
        )
        fn = ctypes.CDLL(str(lib)).sgl_splice
    fn.restype = ctypes.c_int
    fn.argtypes = [
        ctypes.c_void_p,
        ctypes.POINTER(ctypes.c_size_t),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_void_p),
        ctypes.c_size_t,
        ctypes.POINTER(ctypes.c_char_p),
    ]
    return fn


def splice(fn, graph, replacements):
    """Return None only BEFORE mutation for unsupported chains, never after a CUDA error."""
    words, count = [], 0
    for original, chain in replacements:
        words.extend((len(original), len(chain)))
        words.extend(map(int, original))
        for node in chain:
            if (
                node.kind != "kernel"
                or node.incoming_pdl is not None
                or node.src_node is None
            ):
                return None
            words.extend((int(node.src_node), node.args_buf.address))
        count += len(chain)
    packed = (ctypes.c_size_t * len(words))(*words)
    result = (ctypes.c_void_p * count)()
    where = ctypes.c_char_p()
    status = fn(int(graph), packed, len(words), result, count, ctypes.byref(where))
    if status < 0:
        raise ValueError(f"native graph splice rejected batch ({status})")
    if status:
        raise RuntimeError(f"native graph splice: {where.value!r}: CUDA error {status}")
    nodes = iter(driver.cu.CUgraphNode(x) for x in result)
    return [[next(nodes) for _ in chain] for _, chain in replacements]
