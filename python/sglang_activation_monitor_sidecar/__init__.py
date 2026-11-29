"""Portable activation-monitor feature contract and asynchronous sidecar."""

DEFAULT_RECURRENT_BYTES = 8 << 30
DEFAULT_INPUT_SCORE_CACHE_BYTES = 1 << 30
DEFAULT_STATE_STORE_BYTES = DEFAULT_RECURRENT_BYTES + DEFAULT_INPUT_SCORE_CACHE_BYTES
DEFAULT_REQUEST_STATE_BYTES = 2 << 30


def main(argv=None):
    from .__main__ import main as run

    return run(argv)
