"""The versions of what an AMD CI job runs on: the image and the components
docker/rocm.Dockerfile pins in it. Run as a script it prints them, which
amd_ci_install_dependency.sh does for every job's log; the fixed-length bench
puts the same list in its report. Standard library only.
"""

import importlib.metadata
import json
import os
import subprocess
from pathlib import Path

# What docker/rocm.Dockerfile pins for the MI35x image: name, GitHub repo,
# and the pip distribution or git checkout its version is read from.
COMPONENTS = (
    ("ROCm SDK", "", "rocm-sdk-core"),
    ("torch", "", "torch"),
    ("torchvision", "", "torchvision"),
    ("torchaudio", "", "torchaudio"),
    ("triton", "triton-lang/triton", "triton"),
    ("triton-ext", "triton-lang/triton-ext", "/sgl-workspace/triton-ext"),
    ("aiter", "ROCm/aiter", "/sgl-workspace/aiter"),
    ("sgl-amd-mono", "sgl-project/sgl-amd-mono", "sgl-amd-mono"),
    ("mori", "ROCm/mori", "/sgl-workspace/mori"),
    ("Mooncake", "kvcache-ai/Mooncake", "/sgl-workspace/Mooncake"),
    ("tilelang", "tile-ai/tilelang", "/opt/tilelang"),
    (
        "fast-hadamard-transform",
        "jeffdaily/fast-hadamard-transform",
        "/sgl-workspace/fast-hadamard-transform",
    ),
    ("ucx", "openucx/ucx", "/sgl-workspace/ucx"),
    ("nixl", "ai-dynamo/nixl", "/sgl-workspace/nixl"),
)
NOT_INSTALLED = "not installed"
# Images before ROCm 10 install ROCm from system packages, not from pip.
ROCM_VERSION_FILE = Path("/opt/rocm/.info/version")


def git_commit(path: Path) -> str:
    try:
        result = subprocess.run(
            ["git", "-c", "safe.directory=*", "-C", str(path), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
        )
    except OSError:
        return ""
    return result.stdout.strip()


def component_version(source: str) -> str:
    """Of a git checkout (a path), its commit; of a pip distribution, the
    commit it was installed from, else its version. NOT_INSTALLED when the
    image does not have it, empty when it could not be read."""
    if source.startswith("/"):
        return git_commit(Path(source)) if Path(source).exists() else NOT_INSTALLED
    # Any failure is "unknown": a version must not stop a run.
    try:
        dist = importlib.metadata.distribution(source)
        direct_url = json.loads(dist.read_text("direct_url.json") or "{}")
        if "vcs_info" in direct_url:
            return direct_url["vcs_info"]["commit_id"]
        # An editable install: the commit of the checkout it points at.
        if direct_url.get("url", "").startswith("file://"):
            checkout = Path(direct_url["url"].removeprefix("file://"))
            return git_commit(checkout) or dist.version
        return dist.version
    except importlib.metadata.PackageNotFoundError:
        if source == "rocm-sdk-core" and ROCM_VERSION_FILE.exists():
            return ROCM_VERSION_FILE.read_text().strip()
        return NOT_INSTALLED
    except Exception:
        return ""


if __name__ == "__main__":
    rows = [("image", os.environ.get("CI_IMAGE", ""), "")]
    rows.append(("sglang", git_commit(Path(__file__).parent), "sgl-project/sglang"))
    rows += [
        (name, component_version(source), repo) for name, repo, source in COMPONENTS
    ]
    lines = []
    for name, version, repo in rows:
        is_commit = bool(repo) and len(version) == 40
        link = f"  https://github.com/{repo}/commit/{version}" if is_commit else ""
        lines.append(
            f"{name:<24} {version[:10] if is_commit else version or '?'}{link}"
        )
    print("\n".join(["=== AMD CI environment ===", *lines]), flush=True)
