import argparse
import json
from contextlib import nullcontext

import httpx

from . import (
    DEFAULT_TIMEOUT_S,
    HotReloadClient,
    hot_reload_forward,
    pause_retract,
    restore_forward,
    set_recapture_shapes,
)


def _sizes(value):
    return [int(size) for size in value.split(",")]


def main(argv=None):
    parser = argparse.ArgumentParser(prog="python -m sglang_forward_hot_reload")
    commands = parser.add_subparsers(required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--socket", required=True)
    common.add_argument(
        "--timeout-s",
        type=float,
        default=DEFAULT_TIMEOUT_S,
        help="Unix socket I/O timeout in seconds (default: %(default)s)",
    )
    common.add_argument(
        "--pause-retract",
        metavar="HTTP_BASE_URL",
        help="Retract requests via the same server's admin HTTP API, "
        "then resume after the socket operation",
    )
    common.add_argument("--admin-api-key")

    reload = commands.add_parser("reload", parents=[common])
    reload.set_defaults(action=hot_reload_forward)
    reload.add_argument("path")
    reload.add_argument("--prefill-graphs", action="store_true")
    reload.add_argument("--sha256")
    reload.add_argument("--build-timeout-s", type=float)
    restore = commands.add_parser("restore", parents=[common])
    restore.set_defaults(action=restore_forward)
    shapes = commands.add_parser("shapes", parents=[common])
    shapes.set_defaults(action=set_recapture_shapes)
    shapes.add_argument("--decode-bs", type=_sizes)
    shapes.add_argument("--prefill-tokens", type=_sizes)

    args = vars(parser.parse_args(argv))
    action = args.pop("action")
    url = args.pop("pause_retract")
    key = args.pop("admin_api_key")
    try:
        client = HotReloadClient.from_socket(
            args.pop("socket"), timeout_s=args.pop("timeout_s")
        )
        with pause_retract(url, admin_api_key=key) if url else nullcontext():
            print(json.dumps(action(client, **args)))
    except (
        RuntimeError,
        OSError,
        ValueError,
        OverflowError,
        httpx.HTTPError,
        httpx.InvalidURL,
    ) as exc:
        parser.exit(1, f"{parser.prog}: {exc}\n")


if __name__ == "__main__":
    main()
