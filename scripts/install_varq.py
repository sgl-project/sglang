# SPDX-License-Identifier: Apache-2.0
"""Build the pinned VAR-Q codec against the active PyTorch and install it editable."""

import argparse
import hashlib
import io
import os
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

import torch

REVISION = "93f7f3f6021f66f10831d26a683b2f8653a91472"
VARQ_URL = f"https://codeload.github.com/lujiaji/VAR-Q/tar.gz/{REVISION}"
VARQ_SHA256 = "72ad0add556654be3e86cd9e2703cb10f637b5e62bb96f8c0ded683a053194ce"
FLASH_URL = "https://files.pythonhosted.org/packages/81/f5/59b0727da8c041c0e5eb9feba068e27c88b2cead0e03083c5c6d444d004b/flash_attn-2.7.3.tar.gz"
FLASH_SHA256 = "9078cf92355c4e3f77f01626ece8c71aad26bdbfa827c2af8c6ac5632cc1cc58"


def extract(url: str, checksum: str, dest: Path) -> None:
    with urllib.request.urlopen(url, timeout=120) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != checksum:
        raise ValueError(f"Unexpected source archive: {url}")
    with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
        tar.extractall(dest, filter="data")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "directory", type=Path, help="New directory to keep the codec in"
    )
    dest = parser.parse_args().directory.resolve()
    if not os.environ.get("VARQ_CUDA_ARCH_LIST"):
        major, minor = torch.cuda.get_device_capability()
        os.environ["VARQ_CUDA_ARCH_LIST"] = f"{major}.{minor}"
    dest.mkdir(parents=True, exist_ok=False)
    extract(VARQ_URL, VARQ_SHA256, dest)
    root = dest / f"VAR-Q-{REVISION}"
    build = root / "VAR_Q/csrc/fused_flash/build_extension.py"
    # This revision overrides torch's required C++20 with C++17 for both compilers.
    build.write_text(build.read_text().replace("-std=c++17", "-std=c++20"))
    with tempfile.TemporaryDirectory() as tmp:
        extract(FLASH_URL, FLASH_SHA256, Path(tmp))
        subprocess.run(
            [sys.executable, str(build), "--flash-attn-src", f"{tmp}/flash_attn-2.7.3"],
            check=True,
        )
    # The loader resolves build/ relative to the installed package's source.
    subprocess.run(
        [
            "uv",
            "pip",
            "install",
            "--python",
            sys.executable,
            "--no-deps",
            "-e",
            str(root),
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
