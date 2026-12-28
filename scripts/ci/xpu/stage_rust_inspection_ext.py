"""Build the test-only Rust TreeCore inspection extension and stage it in the installed sglang.

The XPU lane installs sglang non-editably, so the installed package has no rust/
workspace next to it and SGLANG_RUST_BUILD_MODE=never cannot build the inspection
variant the radix-cache fixtures load. Build it from this checkout instead and copy it
beside the installed production extension, where the loader imports it directly.
"""

import os
import shutil
import subprocess
import sys
import sysconfig
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]


def installed_tree_core_dir() -> Path:
    # -I keeps the checkout off sys.path; find_spec does not run the package.
    location = subprocess.check_output(
        [
            sys.executable,
            "-I",
            "-c",
            "import importlib.util; "
            "print(importlib.util.find_spec('sglang').submodule_search_locations[0])",
        ],
        text=True,
    ).strip()
    return Path(location) / "srt" / "mem_cache" / "rust_tree_core"


def main() -> None:
    target = installed_tree_core_dir()
    # The checkout has no prebuilt extensions; auto builds them with cargo.
    os.environ["SGLANG_RUST_BUILD_MODE"] = "auto"
    sys.path.insert(0, str(REPO / "python"))
    from sglang.srt.mem_cache.rust_tree_core import extension

    built = extension.load_tree_core_extension(inspection=True)
    staged = target / f"mem_cache_inspection{sysconfig.get_config_var('EXT_SUFFIX')}"
    shutil.copy2(built.__file__, staged)
    print(f"staged {built.__file__} -> {staged}")


if __name__ == "__main__":
    main()
