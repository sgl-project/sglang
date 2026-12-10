"""Private provisioning and fail-closed bookkeeping for run.sh (not the endpoint oracle)."""

import hashlib
import importlib.metadata as md
import json
import os
import re
import shutil
import subprocess
import sys
import tomllib
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
CASE = "ltx_2_3_hq_pipeline"
CORE = (
    "torch torchvision torchaudio torchcodec triton flashinfer-python flashinfer-cubin "
    "flashinfer-jit-cache flashinfer-jit-cache-sm90a sglang-kernel nvidia-cublas nvidia-cudnn-cu13 "
    "nvidia-nccl-cu13 transformers diffusers cache-dit numpy pillow av pytest"
).split()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    with path.open("x") as f:
        json.dump(data, f, sort_keys=True)
        f.write("\n")


def pins(side, repo, out):
    lines = (HERE / "ci-versions.tsv").read_text().splitlines()
    versions = {}
    for line in lines:
        if line.startswith("#"):
            continue
        name, a, b = line.split()
        version = a if side == "A" else b
        if version != "-":
            versions[name] = version
    project = tomllib.loads((Path(repo) / "python/pyproject.toml").read_text())[
        "project"
    ]
    # This is not a full CI reinstall. Use the registered server's base/diffusion
    # dependency roots and the historical override table, not dev/eval/train extras.
    roots = {
        "pytest",
        "accelerate",
        "bitsandbytes",
        "nvidia-cutlass-dsl-libs-cu13",
        "nvidia-nccl-cu13",
        "nvidia-cublas",
        "nvidia-cudnn-cu13",
    }
    for req in project["dependencies"] + project["optional-dependencies"]["diffusion"]:
        root = re.match(r"[A-Za-z0-9_.-]+", req)[0].lower().replace("_", "-")
        # Platform/toolchain-only optional integrations aren't used by the HQ case.
        if root in versions and root not in {
            "sglang-kernel",
            "sglang",
            "vsa",
            "st-attn",
        }:
            roots.add(root)
    (Path(out) / f"{side}.pins").write_text(
        "".join(f"{k}=={v}\n" for k, v in versions.items())
    )
    (Path(out) / f"{side}.requirements").write_text(
        "".join(f"{k}=={versions[k]}\n" for k in sorted(roots))
    )


def verify(side, repo, pins_path, device):
    import torch

    import sglang

    require(
        Path(sglang.__file__).resolve().is_relative_to(Path(repo) / "python"),
        "wrong checkout",
    )
    require(
        sys.prefix == os.environ["VIRTUAL_ENV"] and sys.prefix != sys.base_prefix,
        "wrong Python",
    )
    wanted = dict(row.split("==") for row in Path(pins_path).read_text().splitlines())
    got = {}
    for k in CORE:
        dist = md.distribution(k)
        require(
            Path(dist.locate_file("")).resolve().is_relative_to(sys.prefix),
            f"external package: {k}",
        )
        got[k] = dist.version
        require(got[k] == wanted[k], f"wrong {k}: {got[k]} vs {wanted[k]}")
    require(
        torch.__version__ == wanted["torch"] and torch.cuda.device_count() == 1,
        "wrong Torch/visibility",
    )
    require(torch.cuda.get_device_name() == "NVIDIA H100 80GB HBM3", "wrong GPU")
    require(
        str(torch.cuda.get_device_properties(0).uuid).lower().removeprefix("gpu-")
        == device.lower().removeprefix("gpu-"),
        "CUDA ordinal does not select the allocated physical board",
    )
    print(json.dumps(got, sort_keys=True))


def checksum(file, oid, size):
    with file.open("rb") as f:
        if len(oid) == 64:
            return hashlib.file_digest(f, "sha256").hexdigest()
        h = hashlib.sha1(f"blob {size}\0".encode())
        while block := f.read(8 << 20):
            h.update(block)
        return h.hexdigest()


def space(path, needed):
    free = shutil.disk_usage(path).free
    require(
        free >= needed, f"disk guard: need {needed >> 30} GiB, have {free >> 30} GiB"
    )


def snapshot_specs():
    # gpu_cases constructs the two-GPU MOVA case while importing the one-GPU
    # suite, before pytest filters by node ID. Only its public index is needed.
    return [
        *load(HERE / "hf-snapshots.json"),
        {
            "id": "OpenMOSS-Team/MOVA-360p",
            "rev": "eab4aa91d6d5eb515e259a0c8533c90062b117a5",
            "files": [
                ("model_index.json", 874, "c66a1919267bc821aac6cdc0bf3d0ea214f1dd2d")
            ],
        },
    ]


def seed():
    # No hub client ever sees the shared directory. Copy/reflink only verified
    # regular files under the named model cache. Never link to a runner inode.
    shared = Path(os.environ["HQ_INPUT_HUB"]).resolve()
    hub = Path(os.environ["HF_HUB_CACHE"])
    hub.mkdir(parents=True)
    models = snapshot_specs()
    space(hub, sum(size for m in models for _, size, _ in m["files"]) + (110 << 30))
    for m in models:
        name = "models--" + m["id"].replace("/", "--")
        src = shared / name
        dest = hub / name
        local = downloads = 0
        for rel, size, oid in m["files"]:
            # Match the native metadata allow_patterns; .gitattributes would
            # change SGLang's overlay fingerprint and its materialized cache key.
            if rel == ".gitattributes":
                continue
            dest_file = dest / "snapshots" / m["rev"] / rel
            original = next(
                (
                    p.resolve()
                    for p in (src / "blobs" / oid, src / "snapshots" / m["rev"] / rel)
                    if p.resolve().is_relative_to(src)
                    and p.is_file()
                    and p.stat().st_size == size
                ),
                None,
            )
            if original:
                dest_file.parent.mkdir(parents=True, exist_ok=True)
                subprocess.run(
                    ["cp", "--reflink=auto", "--", original, dest_file], check=True
                )
                local += 1
            else:
                require(
                    os.environ["HQ_OFFLINE"] != "1",
                    f"missing pinned local input: {m['id']}/{rel}",
                )
                from huggingface_hub import hf_hub_download

                hf_hub_download(
                    m["id"], rel, revision=m["rev"], cache_dir=hub, token=False
                )
                downloads += 1
            require(
                dest_file.resolve().is_relative_to(hub)
                and dest_file.stat().st_size == size
                and checksum(dest_file, oid, size) == oid,
                f"invalid pinned input: {m['id']}/{rel}",
            )
            dest_file.chmod(0o400)
        (dest / "refs").mkdir(exist_ok=True)
        (dest / "refs/main").write_text(m["rev"])
        print(
            f"{m['id']}@{m['rev']}: copied={local}, downloaded={downloads}", flush=True
        )


def view(src, dst, allowed):
    # Every arm gets its own metadata, refs, locks and materialization marker.
    # Only verified, job-private, read-only weights are referenced between arms.
    for root, dirs, files in os.walk(src):
        dest = dst / Path(root).relative_to(src)
        dest.mkdir(parents=True, exist_ok=True)
        for d in dirs:
            require(not (Path(root) / d).is_symlink(), "unexpected directory link")
        for f in files:
            p = (Path(root) / f).resolve(strict=True)
            require(
                p.is_relative_to(allowed) and p.is_file(), "non-private cache entry"
            )
            if f.endswith(".safetensors") or p.stat().st_size > (32 << 20):
                p.chmod(0o400)
                (dest / f).symlink_to(p)
            else:
                shutil.copyfile(p, dest / f)


def arm_hub(root):
    src = root / "state/hf/hub"
    target = Path(os.environ["HF_HUB_CACHE"])
    for m in snapshot_specs():
        model = "models--" + m["id"].replace("/", "--")
        for sub in ("refs", "snapshots"):
            view(src / model / sub, target / model / sub, src)


def arm_cache(root, label):
    root = Path(root)
    arm_hub(root)
    if label != "A":
        materialized = root / "state/work/A/diffusion/materialized_models"
        candidates = list(materialized.glob("Lightricks__LTX-2.3-*"))
        require(
            len(candidates) == 1
            and (candidates[0] / ".sglang_overlay_materialized.json").is_file(),
            "missing completed native A materialization",
        )
        view(
            candidates[0],
            Path(os.environ["SGLANG_DIFFUSION_CACHE_ROOT"])
            / "materialized_models"
            / candidates[0].name,
            root / "state",
        )


def pytest_status(xml, rc, phases=None):
    tree = ET.parse(xml)
    cases = tree.findall(".//testcase")
    require(
        len(cases) == 1
        and cases[0].get("name") == f"test_diffusion_generation[{CASE}]"
        and cases[0].get("classname", "").endswith("TestDiffusionServerOneGpu"),
        "not exactly the native HQ node",
    )
    require(
        not tree.findall(".//skipped") and not tree.findall(".//error"),
        "setup/teardown error or skipped HQ case",
    )
    failures = tree.findall(".//failure")
    if phases is not None:
        expected_node = (
            f"::TestDiffusionServerOneGpu::test_diffusion_generation[{CASE}]"
        )
        require(
            [(r["phase"], r["status"]) for r in phases]
            == [
                ("setup", "passed"),
                ("call", "failed" if rc else "passed"),
                ("teardown", "passed"),
            ]
            and all(r["testcase"].endswith(expected_node) for r in phases),
            "unexpected native pytest phases",
        )
    if rc == 0 and not failures:
        return "passed"
    require(rc == 1 and len(failures) == 1, "unexpected pytest exit or failure count")
    msg = failures[0].get("message", "")
    # pytest's junitxml uses reprcrash.message (sometimes just its first line).
    # Only use the terminal failure body, never matching traceback source text.
    body = (failures[0].text or "").strip()
    detail = re.search(r"(?:^|\n)(?:Failed: )?(\[request 1/1\].*)", body, re.S)
    if detail:
        msg = detail[1]
    if phases is not None:
        require(
            phases[1]["error_type"] in ("Failed", "PerformanceValidationError"),
            "unexpected test exception",
        )
        msg = phases[1]["error"]
    msg = re.sub(r"^(?:Failed|(?:[\w.]+\.)?PerformanceValidationError): ", "", msg)
    head = f"[request 1/1] Diffusion testcase '{CASE}' failed "
    consistency = f"Consistency check failed for {CASE}:"
    perf = r"Validation failed for '[^'\n]+'\."
    categories = re.findall(r"(?:^|\n|(?<=\[request 1/1\]) )\[([^\]\n]+)\]", msg)
    require(
        set(categories) <= {"request 1/1", "consistency", "performance"},
        "unrecognized pytest failure category",
    )
    gt = (
        msg.startswith(head + "1 check(s):")
        and "\n[consistency]" in msg
        and consistency in msg
        and "Failed frames:" in msg
        and "Metrics:" in msg
    )
    timing = (
        re.search(r"\[performance\]\s+(?:AssertionError: )?" + perf, msg) is not None
    )
    if gt and not timing and "[performance]" not in msg:
        return "known_gt_failure"
    if timing and (
        gt
        or msg.startswith("[request 1/1] [performance]")
        or (
            msg.startswith("[request 1/1] [consistency]")
            and consistency in msg
            and "Failed frames:" in msg
        )
    ):
        return "gt_and_performance" if consistency in msg else "performance"
    raise ValueError("unexpected native failure; see private junit.xml")


def verdict(root, label, trace, rc, revision, uuid):
    root = Path(root)
    work = root / "state/work" / label
    rc = int(rc)
    phases = work / "artifacts/diffusion-test-summary.json"
    if rc not in (0, 1) or not phases.is_file() or not (work / "junit.xml").is_file():
        raise SystemExit(rc or 1)
    records = load(phases)
    require(isinstance(records, list), "expected native pytest phase records")
    status = pytest_status(
        work / "junit.xml",
        rc,
        records,
    )
    p = root / "private" / trace
    summary, worker = load(p / "summary.json"), load(p / "worker.json")
    require(
        summary["mode"] == ("capture" if trace in ("A", "B") else "replay")
        and summary["stages"] == len((p / "stages").read_text().splitlines()) == 15
        and summary["events"] == len((p / "trace.jsonl").read_bytes().splitlines()) > 0,
        "incomplete measured trace",
    )
    for f in ("request.json", "worker.json", "trace.jsonl", "stages", "cache.json"):
        require(
            hashlib.sha256((p / f).read_bytes()).hexdigest() == summary["hashes"][f],
            "trace digest mismatch",
        )
    require(
        worker["uuid"].lower().removeprefix("gpu-")
        == uuid.lower().removeprefix("gpu-"),
        "wrong worker UUID",
    )
    endpoint = root / "endpoints" / (label + ".mp4")
    data = endpoint.read_bytes()
    require(len(data) > 32 and data[4:8] == b"ftyp", "missing MP4")
    log = (work / "pytest.log").read_text(errors="replace")
    require(
        "Warmup requests: 1/1 server warmup req (832x448x17f, 2/15 steps)" in log
        and f"BEGIN request 1/1: {CASE}" in log,
        "missing native warmup/measurement",
    )
    save(
        root / "report" / f"driver-{label}.json",
        dict(
            arm=label,
            checkout=revision,
            pytest_exit=int(rc),
            pytest_status=status,
            torch=worker["torch"],
            mp4_bytes=len(data),
            mp4_sha256=hashlib.sha256(data).hexdigest(),
            board_sha256=hashlib.sha256(uuid.encode()).hexdigest(),
            trace_events=summary["events"],
            warmup=True,
        ),
    )


def failure(root, phase, rc):
    # No raw log lines: resolver output can contain URLs, credentials, paths,
    # command lines and test inputs. Emit a small typed record even on setup failure.
    root = Path(root)
    log = root / "state" / (phase + ".log")
    category, package = "execution_failed", ""
    if log.is_file():
        with log.open("rb") as f:
            f.seek(max(0, log.stat().st_size - 16384))
            tail = f.read().decode(errors="replace").lower()
        for pattern, label in [
            ("disk guard:", "insufficient_private_disk"),
            ("no space left", "insufficient_private_disk"),
            ("missing pinned local input", "offline_snapshot_missing"),
            ("invalid pinned input", "checkpoint_digest"),
            ("no solution found", "dependency_resolution"),
            ("no matching distribution", "wheel_unavailable"),
            ("failed to download", "download_failed"),
            ("timed out", "timeout"),
            ("failed to build", "build_failed"),
            ("permission denied", "permission_denied"),
        ]:
            if pattern in tail:
                category = label
                break
        names = {
            r.split()[0]
            for r in (HERE / "ci-versions.tsv").read_text().splitlines()
            if not r.startswith("#")
        }
        hits = re.findall(r"(?<![\w./-])([a-z0-9][a-z0-9-]+)==[0-9]", tail)
        package = next((n for n in reversed(hits) if n in names), "")
    data = dict(phase=phase, exit=int(rc), category=category, package_hint=package)
    if phase in {"A", "B", "B-replay", "A-from-B"}:
        work = root / "state/work" / phase
        status = work / "pytest.exit"
        if status.is_file() and re.fullmatch(r"[0-9]{1,3}\n?", status.read_text()):
            pytest_rc = int(status.read_text())
            phases = (work / "artifacts/diffusion-test-summary.json").is_file()
            junit = (work / "junit.xml").is_file()
            data.update(
                pytest_exit=pytest_rc, phases_present=phases, junit_present=junit
            )
            data["category"] = {
                2: "pytest_interrupted",
                3: "pytest_internal_error",
                4: "pytest_usage_or_collection",
                5: "pytest_no_tests",
            }.get(pytest_rc, "pytest_evidence_rejected")
            data["detail_id"] = (
                "missing_phase_summary" if not phases else "unclassified"
            )
            log = work / "pytest.log"
            if log.is_file():
                with log.open("rb") as f:
                    f.seek(max(0, log.stat().st_size - 65536))
                    tail = f.read().decode(errors="replace")
                if re.search(
                    r"^E\s+ValueError:[^\n]*OpenMOSS-Team/MOVA-360p[^\n]*download=False",
                    tail,
                    re.M,
                ):
                    data["detail_id"] = "offline_mova_index_missing"
                elif re.search(
                    r"^E\s+ValueError: invalid literal for int\(\) with base 10: 'G'$",
                    tail,
                    re.M,
                ):
                    data["detail_id"] = "native_port_requires_numeric_device"
    save(root / "report" / "driver-failure.json", data)
    print("HQ failure: " + json.dumps(data), file=sys.stderr)


if __name__ == "__main__":
    {
        "pins": pins,
        "verify": verify,
        "seed": seed,
        "arm-cache": arm_cache,
        "verdict": verdict,
        "failure": failure,
    }[sys.argv[1]](*sys.argv[2:])
