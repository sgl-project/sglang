#!/usr/bin/env python3
"""Cache the image-edit inputs before NPU CI starts loading models."""

import argparse
import hashlib
import os
import subprocess
import tempfile
from pathlib import Path

# (env var exported to the test step, URL, SHA-256, via GitHub proxy)
INPUTS = (
    (
        "SGLANG_TEST_TI2I_INPUT_IMAGE",
        "https://github.com/lm-sys/lm-sys.github.io/releases/download/test/TI2I_Qwen_Image_Edit_Input.jpg",
        "0d56a63fca6ef8fe2a0ca27a0774c2bada9b2a198aeedbfdfb23bec09d0d3901",
        True,
    ),
    (
        "SGLANG_TEST_MULTI_IMAGE_INPUT_IMAGE_1",
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_1.jpg",
        "c91431b29ff9c5050e3570f3d957c179b98d42e074d780b8f3df0aca0fa5d774",
        False,
    ),
    (
        "SGLANG_TEST_MULTI_IMAGE_INPUT_IMAGE_2",
        "https://qianwen-res.oss-cn-beijing.aliyuncs.com/Qwen-Image/edit2509/edit2509_2.jpg",
        "4c081d9beaee2c775946a40839f94df9622ff6cd02ea17ea3d00f26d1a18e085",
        False,
    ),
)


def prefetch(cache_root: Path, url: str, sha256: str, via_proxy: bool) -> Path:
    cache_dir = cache_root.expanduser().resolve() / sha256
    cache_dir.mkdir(parents=True, exist_ok=True)
    image = cache_dir / url.rsplit("/", 1)[-1]
    if image.is_file() and hashlib.sha256(image.read_bytes()).hexdigest() == sha256:
        return image

    # Unique staging files and atomic replacement allow concurrent partitions.
    with tempfile.TemporaryDirectory(prefix="download-", dir=cache_dir) as staging:
        downloaded = Path(staging) / image.name
        proxy = os.environ.get("GITHUB_PROXY_URL", "") if via_proxy else ""
        subprocess.run(
            [
                "curl",
                "--fail",
                "--location",
                "--retry",
                "2",
                "--connect-timeout",
                "30",
                "--max-time",
                "120",
                "--output",
                str(downloaded),
                proxy + url,
            ],
            check=True,
            timeout=400,
        )
        if hashlib.sha256(downloaded.read_bytes()).hexdigest() != sha256:
            raise ValueError(f"SHA-256 mismatch for {url}")
        downloaded.replace(image)
    return image


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--cache-root", type=Path, default=Path("~/.cache/sglang/inputs")
    )
    args = parser.parse_args()

    lines = []
    for env_name, url, sha256, via_proxy in INPUTS:
        image = prefetch(args.cache_root, url, sha256, via_proxy)
        lines.append(f"{env_name}={image}")

    if github_env := os.environ.get("GITHUB_ENV"):
        with open(github_env, "a", encoding="utf-8") as output:
            output.write("\n".join(lines) + "\n")
    for line in lines:
        print(line)


if __name__ == "__main__":
    main()
