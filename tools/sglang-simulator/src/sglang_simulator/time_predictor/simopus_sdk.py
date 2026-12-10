"""Load the required SimOpus SDK without alternate installations."""

from importlib import import_module


def load_sdk():
    """Missing or broken SDK installations fail at their original cause."""
    package = import_module("simopus")
    return package, import_module("simopus.sdk")


def open_database(sdk, system, backend_version, *, database_mode):
    """Open the SimOpus performance data of one GPU and SGLang version.

    ``PerfDB`` is the read scope of the SDK. It finds the PerfDB as every SimOpus
    command does: the directory ``SIMOPUS_PERFDB_DIR`` names, else the installed one.
    """
    return sdk.PerfDB(
        system,
        backend="sglang",
        version=backend_version,
        database_mode=database_mode,
    )
