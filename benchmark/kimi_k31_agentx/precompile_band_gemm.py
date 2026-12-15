"""Build Kimi K3.1 AITER band-stream GEMMs on CPU before an MI355X run.

Use the serving image, compiler flags and AITER revision for the run. For C48,
from the repository root, with a fresh output directory, run

    python benchmark/kimi_k31_agentx/precompile_band_gemm.py ./band-cache --max-rows 48

Set FLYDSL_RUNTIME_CACHE_DIR to the absolute path of that directory before
server startup to use the generated cache. The server will still need its
other kernels. To check coverage of an existing cache without changing it,
add --reference /path/to/cache. The report distinguishes byte-identical
artifacts from key matches with different contents and missing keys.

Prefill can select a BF16 GEMM for an arbitrary number of new sequences,
including widths absent from graph capture. This covers the two supported
gfx950 band-stream projections at each requested width. Actual dispatch
depends on tuning and input shapes. Run outside the measured interval.
"""

import argparse
import hashlib
import json
import os
import time
from collections import Counter
from pathlib import Path


def _build(m, n, k):
    import flydsl.compiler as flyc
    import flydsl.expr as fx
    from aiter.ops.flydsl.gemm_a16w16_band import _BANDS, band_stream_config
    from aiter.ops.flydsl.kernels.gemm_a16w16_band_gfx950 import build_band_stream

    # Match gemm_a16w16_band without allocating device tensors. AITER keeps
    # the store policy and partial-wave flag in the band table only.
    config = band_stream_config(m, n, k)
    if config is None:
        raise ValueError(f"No band-stream configuration for M={m}, N={n}, K={k}")
    _, bm, bn, stages, wm, wn, stagger, policy, skip = next(
        row for row in _BANDS if m <= row[0]
    )
    tile = (bm, bn, stages, wm, wn, stagger)
    keys = ("block_m", "block_n", "stages", "m_waves", "n_waves", "k_stagger")
    if tile != tuple(config[key] for key in keys):
        raise RuntimeError("AITER band table and selected tile disagree")
    launch = build_band_stream(m, n, k, *tile, policy, skip)
    pointers = [flyc.from_c_void_p(fx.BFloat16, 0) for _ in range(3)]
    launch._compile_only(*pointers, fx.Stream(None))


def _digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("output", type=Path, help="New FlyDSL cache directory")
    parser.add_argument(
        "--reference", type=Path, help="Optional existing FlyDSL cache to compare"
    )
    parser.add_argument(
        "--max-rows", type=int, required=True, choices=range(1, 129), metavar="1..128"
    )
    args = parser.parse_args()
    out = args.output.resolve()
    reference = args.reference.resolve() if args.reference else None
    if out.exists():
        parser.error("Choose a new output directory")
    if reference and (
        not (reference / "launch").is_dir() or out.is_relative_to(reference)
    ):
        parser.error(
            "Provide a reference containing launch/ and a separate output directory"
        )
    # Hide devices before importing AITER, torch or FlyDSL.
    os.environ.update(
        HIP_VISIBLE_DEVICES="",
        ROCR_VISIBLE_DEVICES="",
        CUDA_VISIBLE_DEVICES="",
        ARCH="gfx950",
        FLYDSL_GPU_ARCH="gfx950",
        FLYDSL_COMPILE_ONLY="1",
        FLYDSL_RUNTIME_CACHE_DIR=str(out),
        FLYDSL_RUNTIME_ENABLE_CACHE="1",
    )
    out.mkdir()
    import torch
    from flydsl.compiler.backends import get_backend

    if get_backend().target.arch != "gfx950" or torch.cuda.is_initialized():
        raise RuntimeError("Expected CPU compilation targeting gfx950")
    records = []
    seen = set()
    start = time.perf_counter()
    for n, k in ((20480, 7168), (18432, 1536)):
        for m in range(1, args.max_rows + 1):
            _build(m, n, k)
            files = set((out / "launch").glob("*.pkl"))
            new = files - seen
            if len(new) != 1:
                raise RuntimeError(
                    f"Expected one new artifact for M={m}, N={n}, K={k}, found {len(new)}"
                )
            artifact = new.pop()
            seen = files
            digest = _digest(artifact)
            status = "unchecked"
            if reference:
                old = reference / "launch" / artifact.name
                status = "missing"
                if old.is_file():
                    status = "identical" if _digest(old) == digest else "different"
            records.append(
                dict(m=m, n=n, k=k, key=artifact.name, sha256=digest, reference=status)
            )

    if torch.cuda.is_initialized():
        raise RuntimeError("Unexpected GPU initialization")
    report = dict(seconds=time.perf_counter() - start, artifacts=records)
    manifest = out / "band.json"
    manifest.write_text(json.dumps(report, indent=2) + "\n")
    print(
        f"{len(records)} CPU builds in {report['seconds']:.2f}s. Manifest at {manifest}"
    )
    if reference:
        print(dict(Counter(r["reference"] for r in records)))


if __name__ == "__main__":
    main()
