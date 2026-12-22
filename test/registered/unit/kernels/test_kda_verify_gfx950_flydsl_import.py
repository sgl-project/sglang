"""A failed FlyDSL import must not keep the frames that imported the module alive (no GPU)."""

import gc
import importlib
import weakref

import pytest

import sglang.kernels.ops.attention.linear.kda_verify_gfx950_flydsl as flydsl_verify
from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")


class _Local:
    pass


def _import_holding_a_local(refs: list) -> None:
    # Stands in for a caller such as a model's load_weights, whose locals (its
    # params dict) must be freed when it returns.
    local = _Local()
    refs.append(weakref.ref(local))
    importlib.reload(flydsl_verify)


def test_failed_import_does_not_pin_the_importing_frames():
    if flydsl_verify._import_error is None:
        pytest.skip("FlyDSL imports on this host; there is no import error to keep")
    refs = []
    _import_holding_a_local(refs)
    gc.collect()
    assert refs[0]() is None, "the stored import error keeps the importer's frame alive"
