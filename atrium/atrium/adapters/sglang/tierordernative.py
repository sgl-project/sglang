# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Build the scheduler-owned value/SID index at tier startup, before allocation or copying begins."""
import hashlib
import importlib.util
import os
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile

from atrium import prebuilt

from .settings import NicSettings

_MODULE = None


def native_module():
    global _MODULE
    if _MODULE is None:
        source = Path(__file__).with_name("_tierorder.cpp")
        abi = sysconfig.get_config_var("SOABI")
        digest = hashlib.sha256(source.read_bytes() + str(abi).encode()).hexdigest()[:12]
        directory = Path(NicSettings.read("native_dir") or Path.home() / ".cache" / "atrium")
        directory.mkdir(parents=True, exist_ok=True)
        name = f"atrium_tierorder_{digest}.so"
        library = Path(prebuilt.find(name) or directory / name)
        if not library.exists():
            fd, temporary = tempfile.mkstemp(suffix=".so", dir=directory)
            os.close(fd)
            try:
                compiler = shlex.split(sysconfig.get_config_var("CXX") or "c++")
                subprocess.run([*compiler, "-O2", "-std=c++17", "-shared", "-fPIC",
                    "-I" + sysconfig.get_path("include"), str(source), "-o", temporary],
                    check=True, capture_output=True, text=True, timeout=120)
                os.replace(temporary, library)
            finally:
                Path(temporary).unlink(missing_ok=True)
        spec = importlib.util.spec_from_file_location("atrium.adapters.sglang._tierorder", library)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        _MODULE = module
    return _MODULE
