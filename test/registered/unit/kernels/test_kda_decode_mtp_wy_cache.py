"""CPU unit tests for the KDA MTP verify (WY) kernel's persistent CuTe DSL cache key."""

import importlib
import importlib.util
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_WY_MODULE = "sglang.kernels.ops.attention.kda_decode_mtp_wy"
_WY_CACHE_NAME = "kimi_k3_kda_mtp_verify_wy"


def _wy_source_paths():
    """Import the WY kernel module afresh and return its cache's source_paths."""
    import sglang.kernels.jit.cute_aot_cache as cute_aot_cache
    import sglang.kernels.ops.attention as attention_pkg

    calls = {}
    real_get_jit_cache = cute_aot_cache.get_jit_cache

    def spy(name, *args, **kwargs):
        calls[name] = kwargs
        return real_get_jit_cache(name, *args, **kwargs)

    with (
        mock.patch.dict(sys.modules),
        mock.patch.object(cute_aot_cache, "get_jit_cache", spy),
        mock.patch.object(attention_pkg, "kda_decode_mtp_wy", create=True),
    ):
        sys.modules.pop(_WY_MODULE, None)
        importlib.import_module(_WY_MODULE)
    return calls[_WY_CACHE_NAME]["source_paths"]


@unittest.skipUnless(
    importlib.util.find_spec("cutlass") is not None, "nvidia-cutlass-dsl required"
)
class TestKdaDecodeMtpWyCache(CustomTestCase):
    def test_source_paths_cover_cute_tensor_helper(self):
        """The WY kernel compiles its arguments with kda_decode_mtp._cute_tensor."""
        from sglang.kernels.ops.attention import kda_decode_mtp

        source_paths = {Path(p).resolve() for p in _wy_source_paths()}
        self.assertIn(Path(kda_decode_mtp.__file__).resolve(), source_paths)

    def test_helper_edit_changes_fingerprint(self):
        """An edit to _cute_tensor's from_dlpack options moves the WY kernel's cache."""
        from sglang.kernels.jit.cute_aot_cache import _compute_source_fingerprint
        from sglang.kernels.ops.attention import kda_decode_mtp

        helper = Path(kda_decode_mtp.__file__).resolve()
        with tempfile.TemporaryDirectory() as tmp:
            copies = []
            for index, path in enumerate(_wy_source_paths()):
                path = Path(path).resolve()
                copy = Path(tmp) / str(index) / path.name
                copy.parent.mkdir()
                shutil.copy(path, copy)
                copies.append((path, copy))
            paths = tuple(str(copy) for _, copy in copies)

            def fingerprint():
                _compute_source_fingerprint.cache_clear()
                return _compute_source_fingerprint(paths, False, "sm_100a")

            before = fingerprint()
            for path, copy in copies:
                if path == helper:
                    source = copy.read_text()
                    self.assertIn("assumed_align=16", source)
                    copy.write_text(
                        source.replace("assumed_align=16", "assumed_align=8")
                    )
            self.assertNotEqual(before, fingerprint())
        _compute_source_fingerprint.cache_clear()


if __name__ == "__main__":
    unittest.main()
