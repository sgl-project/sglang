# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
"""K-only BF16Q/FP8KV transform on trtllm-gen's generation kernels: host-side V TMA fix and self-test.

FlashInfer's trtllm-gen host code (``include/flashinfer/trtllm/fmha/kernelParams.h``,
``setKernelParams``; unchanged from 0.7.4 through 0.7.7 and 0.7.8rc3) builds the K and V TMA descriptors with one ``swizzleKv`` flag, which is
false whenever K/V are transformed (dtype K != dtype Q). The K-only transform cubins
(``bf16q_fp8kv_transform_mode="k_only"``: K converted to BF16 in SMEM for BMM1, the softmax P in
FP8 E4M3 against the untransformed FP8 V in BMM2) read V as a non-transformed operand, i.e.
swizzled, so with the unswizzled V box every odd 16-byte chunk group of a V row is read from the
wrong column (GB300 L0: rel L2 1.3 vs an fp32 reference at every shape, token
mapping intact, head-dim 16-B chunks permuted per row). The fix keeps the V descriptor swizzled
when the selected kernel enables the K-only transform; the separate-K/V and all other kernels get
the same descriptors as before.

The fix is applied without touching the installed package: a private include root mirrors
FlashInfer's ``data/include`` (symlinks) with a patched copy of the ``trtllm/fmha`` headers, and
the trtllm-gen FMHA JIT module is built under its own name (so a cached unpatched ``fmha_gen``
library in a shared JIT cache is never loaded for it). ``ensure_konly_fmha()`` then runs a
one-page self-test (one-hot attention onto each of 8 rows of a structured FP8 V) and raises if
the K-only kernel does not return the selected V row exactly: a run that would silently compute
wrong attention never starts.
"""

from __future__ import annotations

import functools
import hashlib
import logging
import os
import shutil
import tempfile
from pathlib import Path

import torch

logger = logging.getLogger(__name__)

_MODULE_NAME = "fmha_gen_sgl_konly1"
_ANCHOR_SWIZZLE = (
    "    bool const swizzleKv{storeTransformedKvInTmem || !transformsKv};\n"
)
_ADD_SWIZZLE_V = (
    "    // sglang K-only fix: V is not transformed under the K-only BF16Q/FP8KV transform\n"
    "    // (FP8 P x FP8 V BMM2), so its TMA box keeps the swizzle of a non-transformed operand.\n"
    "    bool const swizzleV{swizzleKv || kernelMeta.mEnablesBf16QFp8KvKOnlyTransform};\n"
)
_ANCHOR_RESHAPE = "options.mHeadDimQk == options.mHeadDimV && !swizzleKv &&"
_ANCHOR_TMA_V = (
    "    params.tmaV_ = buildNdTmaDescriptor(\n"
    "        options, kernelMeta.mDataTypeV, shapeV, strideV, tileShapeV, const_cast<void*>(vPtr),\n"
    "        /*swizzled = */ swizzleKv, /*unpack4b = */ storeTransformedKvInTmem);"
)


def _patched_kernel_params(text: str) -> str | None:
    """kernelParams.h with the K-only V swizzle fix, or None when the anchors are absent
    (another FlashInfer: no patch, the self-test decides)."""
    if "swizzleV" in text:
        return text
    if (
        text.count(_ANCHOR_SWIZZLE) != 1
        or text.count(_ANCHOR_RESHAPE) != 1
        or text.count(_ANCHOR_TMA_V) != 1
    ):
        return None
    text = text.replace(_ANCHOR_SWIZZLE, _ANCHOR_SWIZZLE + _ADD_SWIZZLE_V)
    text = text.replace(
        _ANCHOR_RESHAPE,
        "options.mHeadDimQk == options.mHeadDimV && !swizzleKv && !swizzleV &&",
    )
    return text.replace(
        _ANCHOR_TMA_V,
        _ANCHOR_TMA_V.replace("/*swizzled = */ swizzleKv", "/*swizzled = */ swizzleV"),
    )


def _build_include_root(src_root: Path, base: Path) -> Path | None:
    """Private include root: ``src_root`` mirrored by symlinks, with real copies of
    ``flashinfer/trtllm/fmha/*`` and the patched kernelParams.h. Content-addressed and created
    atomically (tensor-parallel ranks race here)."""
    fmha = src_root / "flashinfer" / "trtllm" / "fmha"
    patched = _patched_kernel_params((fmha / "kernelParams.h").read_text())
    if patched is None:
        return None
    digest = hashlib.sha256(
        patched.encode() + str(src_root.resolve()).encode()
    ).hexdigest()[:16]
    dst = base / f"include_{digest}"
    if (dst / "flashinfer" / "trtllm" / "fmha" / "kernelParams.h").is_file():
        return dst
    base.mkdir(parents=True, exist_ok=True)
    tmp = Path(tempfile.mkdtemp(prefix="tmp_include_", dir=base))
    try:

        def mirror(src: Path, dst_dir: Path, keep: str | None) -> None:
            dst_dir.mkdir(parents=True, exist_ok=True)
            for entry in os.listdir(src):
                if entry == keep:
                    continue
                os.symlink(src / entry, dst_dir / entry)

        mirror(src_root, tmp, "flashinfer")
        mirror(src_root / "flashinfer", tmp / "flashinfer", "trtllm")
        mirror(
            src_root / "flashinfer" / "trtllm", tmp / "flashinfer" / "trtllm", "fmha"
        )
        out = tmp / "flashinfer" / "trtllm" / "fmha"
        out.mkdir(parents=True, exist_ok=True)
        for entry in os.listdir(fmha):
            s = fmha / entry
            if s.is_dir():
                os.symlink(s, out / entry)
            elif entry != "kernelParams.h":
                shutil.copy2(s, out / entry)
        (out / "kernelParams.h").write_text(patched)
        try:
            os.rename(tmp, dst)
        except OSError:
            if not (
                dst / "flashinfer" / "trtllm" / "fmha" / "kernelParams.h"
            ).is_file():
                raise
    finally:
        if tmp.exists():
            shutil.rmtree(tmp, ignore_errors=True)
    return dst


@functools.lru_cache(maxsize=1)
def _install() -> str:
    """Route FlashInfer's trtllm-gen FMHA JIT module through the patched include root.
    Returns a short description for the log."""
    import flashinfer.decode as fi_decode
    import flashinfer.jit as fi_jit
    import flashinfer.jit.attention.modules as fi_modules
    import flashinfer.prefill as fi_prefill
    from flashinfer.jit import env as jit_env

    root = _build_include_root(
        Path(jit_env.FLASHINFER_INCLUDE_DIR),
        Path(jit_env.FLASHINFER_JIT_DIR) / "sgl_konly_fix",
    )
    if root is None:
        return (
            "FlashInfer kernelParams.h anchors absent: not patched (self-test decides)"
        )
    orig = fi_modules.gen_trtllm_gen_fmha_module
    if getattr(orig, "_sgl_konly_fix", False):
        return f"already installed ({root})"

    def gen_trtllm_gen_fmha_module():
        spec = orig()
        spec.name = _MODULE_NAME
        spec.extra_include_dirs = [root] + list(spec.extra_include_dirs or [])
        return spec

    gen_trtllm_gen_fmha_module._sgl_konly_fix = True
    for mod in (fi_modules, fi_jit, fi_decode, fi_prefill):
        if hasattr(mod, "gen_trtllm_gen_fmha_module"):
            setattr(mod, "gen_trtllm_gen_fmha_module", gen_trtllm_gen_fmha_module)
    for mod in (fi_decode, fi_prefill):
        getter = getattr(mod, "get_trtllm_gen_fmha_module", None)
        if getter is not None and hasattr(getter, "cache_clear"):
            getter.cache_clear()
    return f"trtllm-gen FMHA JIT module {_MODULE_NAME} with include root {root}"


def _self_test(device: torch.device) -> None:
    """One 64-token page, 8 query heads / 1 KV head, head dim 128: for each of rows 0-7 and 37,
    attention one-hot onto that row must return that row of a structured FP8 V exactly (V values
    +-1..16, exact in E4M3; P of the selected row is 1.0 and the others underflow to 0)."""
    import flashinfer

    hd, page, fp8 = 128, 64, torch.float8_e4m3fn
    ws = torch.zeros(16 << 20, dtype=torch.uint8, device=device)
    cnt = torch.zeros(1 << 16, dtype=torch.int32, device=device)
    d = torch.arange(hd, device=device)
    t = torch.arange(page, device=device)
    # head dims in 16 groups of 8 (values 1..16) and the row parity in the sign: exact in E4M3
    v = ((d // 8 + 1)[None, :] * (1 - 2 * (t % 2))[:, None]).float()
    v = v.view(1, 1, page, hd).to(fp8)
    q = torch.zeros(1, 8, hd, device=device)
    q[:, :, 0] = 8.0
    q = q.to(torch.bfloat16)
    table = torch.zeros(1, 1, dtype=torch.int32, device=device)
    seq = torch.full((1,), page, dtype=torch.int32, device=device)
    for row in (0, 1, 2, 3, 4, 5, 6, 7, 37):
        k = torch.zeros(1, 1, page, hd, device=device)
        k[0, 0, row, 0] = 8.0
        o = flashinfer.decode.trtllm_batch_decode_with_kv_cache(
            query=q,
            kv_cache=(k.to(fp8), v),
            workspace_buffer=ws,
            block_tables=table,
            seq_lens=seq,
            max_seq_len=page,
            bmm1_scale=hd**-0.5 * 16,
            bmm2_scale=1.0,
            window_left=-1,
            out_dtype=torch.bfloat16,
            q_len_per_req=1,
            multi_ctas_kv_counter_buffer=cnt,
            bf16q_fp8kv_transform_mode="k_only",
        )
        want = v[0, 0, row].float()
        got = o.float()[0]
        if not torch.equal(got, want.expand_as(got)):
            bad = (got[0] != want).nonzero().flatten()[:8].tolist()
            raise RuntimeError(
                "trtllm-gen K-only BF16Q/FP8KV self-test failed (attention onto V row "
                f"{row} returned other V columns at head dims {bad}): the loaded "
                "trtllm-gen FMHA module reads V with the wrong TMA swizzle. Use "
                "SGLANG_ATTN_BF16Q_FP8KV_TRANSFORM=separate_kv or fix the FlashInfer JIT "
                "cache."
            )
    torch.cuda.synchronize(device)


_checked: set = set()


def ensure_konly_fmha(device: torch.device) -> str:
    """Install the K-only V-swizzle fix and self-test it on ``device`` (once per device)."""
    desc = _install()
    key = str(device)
    if key not in _checked:
        _self_test(device)
        _checked.add(key)
        logger.info("trtllm-gen K-only BF16Q/FP8KV transform: %s; self-test PASS", desc)
    return desc
