"""Install QVG 0.1.0 without its old torch pin or invalid Triton autotune keys."""

import hashlib
import io
import subprocess
import sys
import tarfile
import tempfile
import urllib.request
from pathlib import Path

URL = "https://files.pythonhosted.org/packages/74/50/ab8cdea9dc0602fbc88daf9cc99d9885d35ad3c885f68602a90d6be03e2b/quant_videogen-0.1.0.tar.gz"
SHA256 = "41fa8814c7e8ffd548be7887e12e1271a94e2b75cfb2614cd54dac97dcd4fead"


def main():
    with urllib.request.urlopen(URL, timeout=60) as response:
        archive = response.read()
    if hashlib.sha256(archive).hexdigest() != SHA256:
        raise ValueError("Unexpected quant-videogen source distribution")
    with tempfile.TemporaryDirectory() as tmp:
        with tarfile.open(fileobj=io.BytesIO(archive), mode="r:gz") as tar:
            tar.extractall(tmp, filter="data")
        root = Path(tmp) / "quant_videogen-0.1.0"
        # Triton <3.9 ignored nonexistent arguments. Preserve exactly those
        # effective keys, without monkeypatching Triton in the serving process.
        for module in ("real/smooth", "real/quant_pack", "kmeans/euclid_assign"):
            path = root / "quant_videogen" / f"{module}.py"
            src = path.read_text()
            if src.count('key=["N", ') != 1:
                raise ValueError(f"Unexpected autotune decorator in {path}")
            path.write_text(src.replace('key=["N", ', "key=["))
        subprocess.run(
            [
                "uv",
                "pip",
                "install",
                "--python",
                sys.executable,
                "--no-deps",
                str(root),
            ],
            check=True,
        )


if __name__ == "__main__":
    main()
