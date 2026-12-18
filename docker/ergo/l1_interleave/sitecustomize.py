# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""Host-KV NUMA placement hook for the Ergo VR image. Stdlib only; inert unless HOSTMEM_L1_INTERLEAVE is set.

Goal: keep the SGLang tokenizer workers (and the server's other non-scheduler processes) off a single NUMA node,
while the schedulers keep their GPU-local membind, so a larger HiCache host pool fits.

How it works. Python imports `sitecustomize` during interpreter start, before the main module runs and before any other
thread exists. The image puts this directory first on PYTHONPATH; a recipe sets HOSTMEM_L1_INTERLEAVE=<nodes>
(e.g. "0,1", the CPU-bearing nodes of a VR node; not "all", which could include GPU-memory NUMA nodes). Then:
  * a process whose memory policy is MPOL_DEFAULT (the `python3 -m sglang.launch_server` main process, started by
    srt-slurm with srun --mem-bind=none) switches to MPOL_INTERLEAVE over <nodes>, the same kernel state as
    `numactl --interleave=<nodes>`. Every thread and child created afterwards inherits it: the tokenizer workers,
    the detokenizer, helpers.
  * a process that already has a policy keeps it. SGLANG_NUMA_BIND_V2 starts each scheduler through
    `exec numactl --cpunodebind=N --membind=N <python>` (numa_utils._create_numactl_executable), so the scheduler
    begins life with MPOL_BIND to its GPU-local node: set_mempolicy(2) in numactl replaces the inherited interleave
    policy, exec(2) keeps the new one, and this hook sees BIND and does nothing. The pinned HiCache pools stay membound.
  * children that inherit INTERLEAVE also do nothing.
Then the next `sitecustomize` on sys.path (for example the distribution's) is loaded, so this file only adds
behaviour. Every decision is one line on stderr: "[l1-interleave] pid ... mode ... -> ...".
"""
import os
import sys


def _l1_interleave():
    nodes = os.environ.get("HOSTMEM_L1_INTERLEAVE", "")
    if not nodes:
        return
    import ctypes

    try:
        lib = ctypes.CDLL("libnuma.so.1")
    except OSError as e:
        print(f"[l1-interleave] pid {os.getpid()}: no libnuma ({e}); policy unchanged", file=sys.stderr, flush=True)
        return
    if lib.numa_available() < 0:
        print(f"[l1-interleave] pid {os.getpid()}: numa_available < 0; policy unchanged", file=sys.stderr, flush=True)
        return
    mode = ctypes.c_int(-1)
    if lib.get_mempolicy(ctypes.byref(mode), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0)) != 0:
        print(f"[l1-interleave] pid {os.getpid()}: get_mempolicy failed; policy unchanged", file=sys.stderr, flush=True)
        return
    names = {0: "DEFAULT", 1: "PREFERRED", 2: "BIND", 3: "INTERLEAVE", 4: "LOCAL", 5: "PREFERRED_MANY", 6: "WEIGHTED_INTERLEAVE"}
    argv = " ".join(sys.argv[:3])[:120] if hasattr(sys, "argv") else ""
    if mode.value != 0:
        print(f"[l1-interleave] pid {os.getpid()} ppid {os.getppid()}: keeps {names.get(mode.value, mode.value)}"
              f" {argv}", file=sys.stderr, flush=True)
        return
    lib.numa_parse_nodestring.restype = ctypes.c_void_p
    lib.numa_parse_nodestring.argtypes = [ctypes.c_char_p]
    lib.numa_set_interleave_mask.argtypes = [ctypes.c_void_p]
    lib.numa_bitmask_free.argtypes = [ctypes.c_void_p]
    mask = lib.numa_parse_nodestring(nodes.encode())
    if not mask:
        print(f"[l1-interleave] pid {os.getpid()}: bad node string {nodes!r}; policy unchanged", file=sys.stderr, flush=True)
        return
    try:
        lib.numa_set_interleave_mask(mask)
    finally:
        lib.numa_bitmask_free(mask)
    after = ctypes.c_int(-1)
    lib.get_mempolicy(ctypes.byref(after), None, ctypes.c_ulong(0), None, ctypes.c_ulong(0))
    print(f"[l1-interleave] pid {os.getpid()} ppid {os.getppid()}: DEFAULT -> {names.get(after.value, after.value)}"
          f" nodes {nodes} {argv}", file=sys.stderr, flush=True)


def _chain_next_sitecustomize():
    import importlib.machinery
    import importlib.util

    here = os.path.dirname(os.path.abspath(__file__))
    rest = [p for p in sys.path if os.path.abspath(p or os.curdir) != here]
    spec = importlib.machinery.PathFinder.find_spec("sitecustomize", rest)
    if spec is None or spec.loader is None:
        return
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    sys.modules["_l1_chained_sitecustomize"] = mod


try:
    _l1_interleave()
except Exception as e:  # never break interpreter start-up
    print(f"[l1-interleave] pid {os.getpid()}: error {e!r}; policy unchanged", file=sys.stderr, flush=True)
try:
    _chain_next_sitecustomize()
except Exception as e:
    print(f"[l1-interleave] pid {os.getpid()}: chained sitecustomize raised {e!r}", file=sys.stderr, flush=True)
