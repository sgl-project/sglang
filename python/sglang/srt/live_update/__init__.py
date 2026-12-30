"""Lifecycle and wire contracts for the optional sglang-live-update package."""


def launch_from_copy(argv, *, module="sglang.launch_server"):
    from importlib.util import find_spec

    if find_spec("sglang_live_update") is None:
        raise RuntimeError(
            "--enable-live-update requires the development package. "
            "Run 'python -m pip install -e ./tools/live_update' from the SGLang repository root."
        )
    from sglang_live_update.bootstrap import launch_from_copy as launch

    launch(argv, module=module)
