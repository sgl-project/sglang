# Contains short excerpts of DeepGEMM (https://github.com/deepseek-ai/DeepGEMM) used as patch
# anchors: deep_gemm/include/deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh and
# deep_gemm/include/deep_gemm/scheduler/mega_moe.cuh of sgl-deep-gemm 0.2.9
# (sgl-project/DeepGEMM d66c3ada77), and adds the fences of deepseek-ai/DeepGEMM#525
# (09e7d8e7ed). DeepGEMM is licensed under the MIT License, Copyright (c) 2025 DeepSeek.
"""DeepGEMM #525 MegaMoE acquire -> TMA fences for sgl-deep-gemm 0.2.9 (image v2).

Upstream DeepGEMM #525 (09e7d8e7ed) adds ``fence.proxy.async.global`` after the
acquire spins whose released data is then read by the async (TMA) proxy:

  1. Linear1: ``while (ld_acq(l1_full_count) != expected)`` before the TMA load of
     the dispatched activations;
  2. SharedLinear2: ``while (ld_acq(shared_l2_full_count) != expected)``;
  3. combine: the peer-ready wait before ``tma_load_1d`` of the peer's L2 output;
  4. ``L2KBlockDependency::wait`` (the L1 -> L2 intermediate readiness mask).

It also turns the expert receive-count poll from ``ld.volatile`` into
``ld.acquire.sys``. sgl-deep-gemm 0.2.9 (the image's DeepGEMM, byte-identical to
sgl-project/DeepGEMM v0.2.9 d66c3ada77) has none of them.

The MegaMoE kernel is JIT-compiled from the headers under
``deep_gemm/include``. This module writes a private, per-process include tree
under a temporary directory: every installed file is symlinked, and the two
MegaMoE headers are written with the fences added. It then re-roots DeepGEMM's
JIT (``deep_gemm._C.init``) on that tree before the first kernel is compiled.
DeepJIT keys its cache by the content of every ``deep_gemm/`` include, so a
fenced kernel can never reuse an unfenced cache entry. Nothing is persisted:
the tree lives in the process's temp dir and is rebuilt on every start.

The fences only order memory between the generic and async proxies; no
arithmetic, data type or tile shape changes.
"""

from __future__ import annotations

import hashlib
import logging
import os
import tempfile
from typing import Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

_FENCE = 'asm volatile("fence.proxy.async.global;" ::: "memory");'

_IMPLS = "deep_gemm/impls/sm100_fp8_fp4_mega_moe.cuh"
_SCHED = "deep_gemm/scheduler/mega_moe.cuh"

# sha256 of the headers shipped by sgl-deep-gemm 0.2.9 (image v2). Any other
# DeepGEMM build is left untouched (the rules below are exact-text rules).
_EXPECTED_SHA256 = {
    _IMPLS: "990d6ae8563fec1f88cea25a4ee1652993fa9a11075d8eb13678bb38a1c13aec",
    _SCHED: "ff588434e7371cae4ad1fec0a3750af3103aca22d8d24658d7db3f2ddde54c6a",
}

# (header, old, new, site name). Every ``old`` occurs exactly once in its header.
_RULES: List[Tuple[str, str, str, str]] = [
    (
        _IMPLS,
        "                while (ptx::ld_acq(ptr) != num_expected_tokens);\n",
        "                while (ptx::ld_acq(ptr) != num_expected_tokens);\n"
        f"                {_FENCE}  // ARIA DG#525: Linear1 acquire -> TMA\n",
        "l1_full",
    ),
    (
        _IMPLS,
        "                while (ptx::ld_acq(ptr) != num_expected_blocks);\n",
        "                while (ptx::ld_acq(ptr) != num_expected_blocks);\n"
        f"                {_FENCE}  // ARIA DG#525: SharedLinear2 acquire -> TMA\n",
        "shared_l2_full",
    ),
    (
        _IMPLS,
        "                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or "
        "ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },\n"
        "                                 print_peers_timeout);\n",
        "                comm::wait_until([&]() { return __all_sync(0xffffffff, not is_routed or "
        "ptx::ld_acq_sys(peer_ready_ptr) == grid_idx); },\n"
        "                                 print_peers_timeout);\n"
        f"                {_FENCE}  // ARIA DG#525: combine peer-ready -> TMA\n",
        "combine_all_peers",
    ),
    (
        _IMPLS,
        "                        if constexpr (kWaitPerSlot)\n"
        "                            wait_slot_ready(slot_idx);\n",
        "                        if constexpr (kWaitPerSlot) {\n"
        "                            wait_slot_ready(slot_idx);\n"
        f"                            {_FENCE}  // ARIA DG#525: combine per-slot peer-ready -> TMA\n"
        "                        }\n",
        "combine_per_slot",
    ),
    (
        _SCHED,
        "        while (pending_mask & k_block_mask)\n"
        "            pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;\n",
        "        if (pending_mask & k_block_mask) {\n"
        "            do {\n"
        "                pending_mask = ptx::ld_acq_gpu(mask_ptr) ^ expected_mask;\n"
        "            } while (pending_mask & k_block_mask);\n"
        f"            {_FENCE}  // ARIA DG#525: L2 K-block mask acquire -> TMA\n"
        "        }\n",
        "l2_k_block_mask",
    ),
    (
        _SCHED,
        "            while (ptx::ld_acq_gpu(count_ptr) < expected_count) {}\n",
        "            while (ptx::ld_acq_gpu(count_ptr) < expected_count) {}\n"
        f"            {_FENCE}  // ARIA DG#525: L2 K-block count acquire -> TMA\n",
        "l2_k_block_count",
    ),
    (
        _SCHED,
        "value = ptx::ld_volatile(workspace.get_expert_recv_count_sum_ptr(expert_idx));",
        "value = ptx::ld_acq_sys(workspace.get_expert_recv_count_sum_ptr(expert_idx));"
        "  // ARIA DG#525: acquire the receive counts",
        "expert_recv_count_acquire",
    ),
]

_state: Dict[str, object] = {}


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def patch_headers(sources: Dict[str, str]) -> Tuple[Dict[str, str], List[str]]:
    """Apply the #525 rules to ``{relative header path: text}``; returns the patched texts and the site names."""
    out = dict(sources)
    sites = []
    for header, old, new, site in _RULES:
        text = out[header]
        count = text.count(old)
        if count != 1:
            raise RuntimeError(f"DG#525 rule {site!r}: anchor found {count} times in {header}")
        out[header] = text.replace(old, new)
        sites.append(site)
    return out, sites


def _build_tree(pkg_dir: str, dest_root: str) -> Dict[str, str]:
    """Mirror ``pkg_dir`` into ``dest_root`` with symlinks; write the two patched headers as real files."""
    include_src = os.path.join(pkg_dir, "include")
    for name in os.listdir(pkg_dir):
        if name in ("include", "__pycache__"):
            continue
        os.symlink(os.path.join(pkg_dir, name), os.path.join(dest_root, name))
    originals = {}
    for rel in (_IMPLS, _SCHED):
        with open(os.path.join(include_src, rel), "rb") as f:
            data = f.read()
        if _sha256(data) != _EXPECTED_SHA256[rel]:
            raise RuntimeError(
                f"DG#525: {rel} sha256 {_sha256(data)} is not sgl-deep-gemm 0.2.9's; not patching"
            )
        originals[rel] = data.decode()
    patched, sites = patch_headers(originals)
    for dirpath, dirnames, filenames in os.walk(include_src):
        rel_dir = os.path.relpath(dirpath, include_src)
        dst_dir = os.path.normpath(os.path.join(dest_root, "include", rel_dir))
        os.makedirs(dst_dir, exist_ok=True)
        for fn in filenames:
            rel = os.path.normpath(os.path.join(rel_dir, fn))
            dst = os.path.join(dst_dir, fn)
            if rel in patched:
                with open(dst, "w") as f:
                    f.write(patched[rel])
            else:
                os.symlink(os.path.join(dirpath, fn), dst)
    return {
        "sites": ",".join(sites),
        **{f"sha256:{rel}": _sha256(patched[rel].encode()) for rel in patched},
    }


def enable_megamoe_525_fences() -> Optional[str]:
    """Re-root DeepGEMM's JIT on a fenced include tree (idempotent per process).

    Must run before the first DeepGEMM kernel is JIT-compiled in this process.
    Returns the new library root, or None when DeepGEMM is not the 0.2.9 build.
    """
    if "root" in _state:
        return _state["root"]  # type: ignore[return-value]
    import deep_gemm
    from deep_gemm.cuda_helpers import find_cuda_home

    pkg_dir = os.path.dirname(os.path.abspath(deep_gemm.__file__))
    version = getattr(deep_gemm, "__version__", "?")
    try:
        with open(os.path.join(pkg_dir, "include", _IMPLS), "rb") as f:
            installed = _sha256(f.read())
    except OSError:
        installed = None
    if installed != _EXPECTED_SHA256[_IMPLS]:
        logger.warning(
            "DG#525 fences: deep_gemm %s at %s is not the sgl-deep-gemm 0.2.9 build "
            "(impls sha256 %s); leaving its JIT root unchanged",
            version,
            pkg_dir,
            installed,
        )
        _state["root"] = None
        return None
    dest_root = tempfile.mkdtemp(prefix=f"aria-dg525-{os.getpid()}-")
    info = _build_tree(pkg_dir, dest_root)
    deep_gemm._C.init(dest_root, find_cuda_home())
    _state["root"] = dest_root
    _state["info"] = info
    logger.info(
        "DG#525 fences on: DeepGEMM %s JIT root %s -> %s; sites=%s; %s",
        version,
        pkg_dir,
        dest_root,
        info["sites"],
        " ".join(f"{k}={v[:12]}" for k, v in info.items() if k.startswith("sha256:")),
    )
    return dest_root
