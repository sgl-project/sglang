# SPDX-License-Identifier: Apache-2.0
"""Unit tests for lazy environment variable resolution in multimodal_gen.envs."""

import os
from unittest import mock

from sglang.multimodal_gen import envs


def test_envs_lazy_lookup_tracks_os_environ_after_teardown(monkeypatch):
    """Updating os.environ via monkeypatch/patch.dict must keep envs.__getattr__ live."""
    groups_var = "SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS"
    serialize_var = "SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN"

    monkeypatch.delenv(groups_var, raising=False)
    monkeypatch.delenv(serialize_var, raising=False)
    assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS == -1
    assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN is None

    with mock.patch.dict(os.environ, {groups_var: "4", serialize_var: "1"}):
        assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS == 4
        assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN is True

    assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS == -1
    assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_SERIALIZE_ATTN is None

    monkeypatch.setenv(groups_var, "2")
    assert envs.SGLANG_DIFFUSION_ULYSSES_PIPELINE_GROUPS == 2
    assert groups_var not in vars(envs)
    assert serialize_var not in vars(envs)


def test_no_registered_env_var_shadows_module_getattr():
    """Patching envs.<VAR> directly inserts it into envs.__dict__ on teardown,
    permanently shadowing __getattr__ for later tests in the same process."""
    leaked = sorted(set(vars(envs)) & set(envs.environment_variables))
    assert leaked == [], (
        "Registered variables were written into sglang.multimodal_gen.envs.__dict__ "
        f"(use monkeypatch.setenv / mock.patch.dict(os.environ, ...) instead): {leaked}"
    )
