"""Keep runtime-only dependencies off the public frontend import path."""

import asyncio
import subprocess
import sys
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=3, stage="base-a", runner_config="cpu")


@pytest.mark.parametrize(
    "statement",
    [
        "import sglang",
        "from sglang import Runtime, RuntimeEndpoint",
        "from sglang.lang.backend.runtime_endpoint import Runtime, RuntimeEndpoint",
    ],
)
def test_frontend_imports_without_runtime_dependencies(statement):
    # Block imports in a fresh process, independent of pytest's loaded modules.
    code = (
        "import sys; sys.modules['aiohttp'] = sys.modules['msgspec'] = None; "
        + statement
    )
    result = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert result.returncode == 0, result.stderr


@pytest.mark.parametrize("method", ["async_generate", "get_server_info"])
def test_async_methods_resolve_http_client(method):
    from sglang.lang.backend.runtime_endpoint import Runtime

    runtime = SimpleNamespace(server_args=SimpleNamespace(skip_tokenizer_init=False))

    async def call():
        if method == "async_generate":
            await anext(Runtime.async_generate(runtime, "prompt"))
        else:
            await Runtime.get_server_info(runtime)

    # Stop at client construction: only verify that the deferred import resolves.
    with patch("aiohttp.ClientSession", side_effect=RuntimeError("client reached")):
        with pytest.raises(RuntimeError, match="client reached"):
            asyncio.run(call())


if __name__ == "__main__":
    sys.exit(pytest.main([__file__]))
