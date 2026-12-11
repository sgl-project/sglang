"""Admission checks precede the donor; export only identifiers and numerical receipts."""

import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "hq_h100"))
from support import load, native_failure, pytest_status, require  # noqa: E402

CASE = "wan2_1_i2v_14b_720P_2gpu"
CLASS = "TestDiffusionServerTwoGpu"
HIST = {
    # Archived measured MP4s: native jobs 148069898547 and run 47926427669.
    "A": "23de584f8bd0d916bc20b5569036bb86cda3419d235e976c7b4721c261134143",
    "B": "455443fab9d1ad3cfc985f631d44bb32ffc94a4a71b69666aac93e0034fb0e6d",
}


def save(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def devices(root):
    import torch

    require(torch.cuda.device_count() == 2, "two assigned CUDA devices required")
    props = [torch.cuda.get_device_properties(i) for i in range(2)]
    require(
        all(p.name == "NVIDIA H100 80GB HBM3" for p in props), "not a matched H100 pair"
    )
    ids = ["GPU-" + str(p.uuid).lower().removeprefix("gpu-") for p in props]
    require(
        len(set(ids)) == 2 and all(re.fullmatch(r"GPU-[0-9a-f-]{36}", u) for u in ids),
        "bad allocation",
    )
    mask = os.environ.get("CUDA_VISIBLE_DEVICES", "") or "0,1"
    if not re.fullmatch(r"\d+,\d+", mask):
        # Preserve the actual physical boards selected by the runner UUID mask.
        lines = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=index,uuid", "--format=csv,noheader"], text=True
        )
        rows = dict(
            (u.lower(), i) for i, u in (s.split(", ") for s in lines.splitlines())
        )
        mask = ",".join(rows[u.lower()] for u in ids)
    for u in ids:
        pids = subprocess.check_output(
            [
                "nvidia-smi",
                "-i",
                u,
                "--query-compute-apps=pid",
                "--format=csv,noheader,nounits",
            ],
            text=True,
        )
        require(set(pids.split()) <= {str(os.getpid())}, "allocated GPU busy")
    (root / "preflight/uuids").write_text(",".join(ids) + "\n")
    (root / "preflight/ordinals").write_text(mask + "\n")


def arm(root, label, rc):
    work = root / "arms" / label
    public = root / "report" / (label + ".json")
    digestfile = work / "response.sha256"
    got = digestfile.read_text().strip() if digestfile.is_file() else None
    require(
        got is None or re.fullmatch(r"[0-9a-f]{64}", got), "invalid response digest"
    )
    row = dict(
        arm=label,
        checkout=subprocess.check_output(
            ["git", "-C", HERE, "rev-parse", "HEAD"], text=True
        ).strip(),
        pytest_exit=int(rc),
        mp4=got,
        historical=HIST.get(label),
    )
    save(public, row)
    require(
        got is not None and digest(work / "response.mp4") == got,
        "bad measured response",
    )
    require(int(rc) in (0, 1), "native pytest did not execute normally")
    row["pytest_status"] = pytest_status(
        work / "junit.xml",
        int(rc),
        load(work / "artifacts/diffusion-test-summary.json"),
        case=CASE,
        cls=CLASS,
    )
    log = (work / "pytest.log").read_text(errors="replace")
    row["warmup"] = bool(
        re.search(r"server warmup req \(624x624x17f, 2/50 steps\)", log)
    )
    row["measured"] = "BEGIN request 1/1: " + CASE in log
    row["rank_files"] = {
        str(r): digest(work / f"r{r}.json")
        for r in (0, 1)
        if (work / f"r{r}.json").is_file()
    }
    save(public, row)
    require(
        row["warmup"] and row["measured"] and len(row["rank_files"]) == 2 and got,
        "missing measurement",
    )
    if label in HIST:
        require(
            got == HIST[label], f"{label}: historic native H100 MP4 was not reproduced"
        )


def media_scores(root):
    import math
    import tempfile

    import cv2
    import numpy as np

    sys.path.insert(0, str(HERE.parents[3] / "python"))
    from sglang.multimodal_gen.test.test_utils import (
        compute_mean_abs_diff,
        compute_psnr,
        compute_ssim,
        extract_key_frames_from_video,
    )

    tempfile.tempdir = str(root / "state/tmp")
    frames = {}
    for arm in ("A", "B", "D"):
        path = root / "arms" / arm / "response.mp4"
        cap = cv2.VideoCapture(str(path))
        try:
            require(
                cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 25,
                "unexpected native frame count",
            )
        finally:
            cap.release()
        frames[arm] = extract_key_frames_from_video(path.read_bytes())
        require(
            len(frames[arm]) == 3
            and all(
                v.shape == (960, 960, 3) and v.dtype == np.uint8 for v in frames[arm]
            ),
            "unexpected scored frames",
        )
    out = {}
    for k in ("A", "D"):
        scores = []
        for u, v in zip(frames[k], frames["B"], strict=True):
            p = compute_psnr(u, v)
            scores.append(
                dict(
                    exact=bool(np.array_equal(u, v)),
                    ssim=compute_ssim(u, v),
                    psnr=p if math.isfinite(p) else "inf",
                    mad=compute_mean_abs_diff(u, v),
                )
            )
        out[k + "_vs_B"] = scores
    return out


def status(root, phase, rc):
    data = dict(phase=phase, exit=int(rc))
    if phase in ("A", "B", "D") and int(rc):
        work = root / "arms" / phase
        native_failure(work, data, f"::{CLASS}::test_diffusion_generation[{CASE}]")
        data["workers"] = {}
        for r in (0, 1):
            p = work / f"r{r}.json"
            if p.is_file() and p.stat().st_size:
                trace = load(p)
                stage = trace.get("stage")
                detail = {
                    "call_count": len(trace["calls"]),
                    "finished_stages": len(trace["stages"]),
                    "stage": stage
                    if stage and re.fullmatch(r"[A-Za-z0-9]+Stage", stage)
                    else None,
                }
                error = trace.get("error")
                if error and re.fullmatch(r"[A-Za-z]{1,40}(?:Error|Exception)", error):
                    detail["exception"] = error
                # Only our probe's own fixed messages are eligible for publication.
                reason = trace.get("reason")
                if (
                    error == "ProbeError"
                    and isinstance(reason, str)
                    and re.fullmatch(r"[A-Za-z0-9 /-]{1,80}", reason)
                ):
                    detail["probe_reason"] = reason
                data["workers"][str(r)] = detail
        # Diagnostics only: never export a traceback, paths, prompt or model responses.
        p = work / "pytest.log"
        if p.is_file():
            txt = p.read_text(errors="replace")
            pats = {
                "oom": r"CUDA out of memory|OutOfMemoryError",
                "worker_exit": r"worker.*exit code|Server process exited",
                "read_timeout": r"ReadTimeout|TimeoutError",
                "missing_model": r"LocalEntryNotFoundError|snapshot.+not found",
                "bad_device": r"invalid device ordinal|CUDA error:.*device",
                "bad_import": r"ImportError:|ModuleNotFoundError:",
            }
            data["log_indicators"] = [
                k for k, v in pats.items() if re.search(v, txt, re.I)
            ]
    if phase in ("setup-A", "setup-B", "seed") and int(rc):
        p = root / "state" / (phase + ".log")
        if p.is_file():
            txt = p.read_text(errors="replace")
            pats = {
                "disk": r"No space left|disk guard",
                "missing_wheel": r"No solution found|No matching distribution",
                "network": r"timed out|Connection reset|ConnectionError",
                "hub_access": r"401|403|GatedRepoError",
                "missing_pin": r"RevisionNotFoundError|EntryNotFoundError",
                "mismatch": r"checksum|digest mismatch|invalid pinned",
            }
            data["log_indicators"] = [
                k for k, v in pats.items() if re.search(v, txt, re.I)
            ]
    save(root / "report/status.json", data)


if __name__ == "__main__":
    cmd, root, *args = sys.argv[1:]
    root = Path(root)
    if cmd in ("controls", "compare"):
        sys.path.insert(0, str(HERE))
        from compare_traces import conclude, controls

        if cmd == "controls":
            controls(root)
        else:
            result = conclude(root)
            result["served_first_middle_last_vs_upgraded"] = media_scores(root)
            save(root / "report/comparison.json", result)
    else:
        {"devices": devices, "arm": arm, "status": status}[cmd](root, *args)
