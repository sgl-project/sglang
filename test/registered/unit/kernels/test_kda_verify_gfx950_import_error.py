"""The gfx950 FlyDSL KDA verify module must not pin its importer's frames."""

import subprocess
import sys
import textwrap

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=10, suite="base-a-test-cpu")

# Kimi-K3 imports the KDA backend, and so this module, from inside load_weights.
# A stored ImportError kept that frame, and every weight it referenced, alive.
_PROBE = textwrap.dedent("""
    import gc
    import weakref

    class Weights:
        pass

    def load_weights():
        weights = Weights()
        import sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl as m
        return weakref.ref(weights), m

    ref, module = load_weights()
    gc.collect()
    assert not isinstance(module._import_error, BaseException), module._import_error
    assert ref() is None, "the importing frame is still alive"
    print("ok")
""")


def test_import_does_not_pin_the_importing_frame():
    result = subprocess.run(
        [sys.executable, "-c", _PROBE], capture_output=True, text=True, timeout=300
    )
    assert result.returncode == 0, result.stdout + result.stderr
    assert result.stdout.strip().endswith("ok")


if __name__ == "__main__":
    test_import_does_not_pin_the_importing_frame()
    print("passed")
