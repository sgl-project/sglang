"""Standalone entrypoint; also accepted by SGLang's --sidecar launcher."""

import argparse
import logging
import sys
from pathlib import Path

from .routing import DEFAULT_REPLICA_FILE, ScoreRoute

from . import DEFAULT_REQUEST_STATE_BYTES, DEFAULT_STATE_STORE_BYTES


def log_capacity(service, engine_cacheable_tokens):
    capacity = service.store.capacity_tokens(service.scorers.values())
    logger = logging.getLogger(__name__)
    logger.info(
        "History store capacity: %d tokens (%d bytes)",
        capacity,
        service.store.max_bytes,
    )
    if engine_cacheable_tokens is None:
        logger.warning(
            "Engine cache capacity unknown; set --engine-cacheable-tokens to GPU KV plus HiCache host tokens"
        )
    elif capacity < engine_cacheable_tokens:
        logger.warning(
            "History store capacity %d tokens is below engine cache capacity %d tokens; prefix reuse can lose scores",
            capacity,
            engine_cacheable_tokens,
        )


def argument_parser():
    parser = argparse.ArgumentParser(
        description="Asynchronous stateful activation probe service"
    )
    parser.add_argument(
        "--monitor", action="append", required=True, metavar="NAME=CHECKPOINT"
    )
    parser.add_argument("--feature-endpoint", default="tcp://127.0.0.1:5557")
    parser.add_argument("--host")
    parser.add_argument("--port", type=int, default=8001)
    parser.add_argument(
        "--advertise-address",
        metavar="IP:PORT",
        help="Private scorer address reachable by other replicas",
    )
    parser.add_argument(
        "--replica-file",
        type=Path,
        help=f"Deployment-managed scorer addresses, one IP:port per line (default {DEFAULT_REPLICA_FILE})",
    )
    parser.add_argument("--device", default="cpu")
    parser.add_argument(
        "--input-score-cache-bytes",
        type=int,
        help="Reserve bytes for cached input logits (default: up to 1 GiB above 8 GiB of recurrent history). Set to 0 to disable.",
    )
    parser.add_argument(
        "--state-store-bytes", type=int, default=DEFAULT_STATE_STORE_BYTES
    )
    parser.add_argument(
        "--state-store-protected-fraction",
        type=float,
        default=0.5,
        help="Maximum history fraction for restart snapshots; 0 selects plain LRU",
    )
    parser.add_argument(
        "--engine-cacheable-tokens",
        type=int,
        help="GPU KV token capacity plus HiCache host token capacity (not TP-summed)",
    )
    parser.add_argument("--pending-bytes", type=int, default=64 << 20)
    parser.add_argument(
        "--request-state-bytes", type=int, default=DEFAULT_REQUEST_STATE_BYTES
    )
    parser.add_argument(
        "--wait-seconds",
        type=float,
        default=5.0,
        help="No scoring-progress timeout for missing prefix/feature rows",
    )
    parser.add_argument("--retain-seconds", type=float, default=300.0)
    parser.add_argument("--idle-seconds", type=float, default=300.0)
    parser.add_argument("--max-batch-rows", type=int, default=16384)
    parser.add_argument("--tick-seconds", type=float, default=0.01)
    parser.add_argument(
        "--max-score-streams", type=int, default=256, help="Maximum active SSE streams"
    )
    parser.add_argument(
        "--max-snapshot-operations",
        type=int,
        default=64,
        help="Maximum concurrent non-streaming score snapshots",
    )
    return parser


def resolve_launch_routing(argv):
    # The launcher also accepts its own lifecycle flags in this list.
    args, _ = argument_parser().parse_known_args(argv)
    route = ScoreRoute.from_listener(
        args.host, args.port, args.replica_file, args.advertise_address
    )
    if route is None:
        return None, argv
    if args.replica_file is None:
        argv = [*argv, "--replica-file", str(route.replica_file)]
    if args.advertise_address is None:
        argv = [*argv, "--advertise-address", str(route.address)]
    return route.owner, argv


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv[:1] == ["recover"]:
        from .recover import main as recover

        return recover(argv[1:])
    parser = argument_parser()
    args = parser.parse_args(argv)
    if args.engine_cacheable_tokens is not None and args.engine_cacheable_tokens < 0:
        parser.error("--engine-cacheable-tokens must be nonnegative")
    if not 0 <= args.state_store_protected_fraction <= 1:
        parser.error("--state-store-protected-fraction must be between 0 and 1")
    if args.tick_seconds <= 0:
        parser.error("--tick-seconds must be positive")
    if args.max_score_streams <= 0 or args.max_snapshot_operations <= 0:
        parser.error(
            "--max-score-streams and --max-snapshot-operations must be positive"
        )
    route = ScoreRoute.from_listener(
        args.host, args.port, args.replica_file, args.advertise_address
    )
    monitors = {}
    for value in args.monitor:
        name, separator, checkpoint = value.partition("=")
        if not separator or not name or not checkpoint or name in monitors:
            parser.error("Each --monitor must have a unique NAME=CHECKPOINT")
        monitors[name] = checkpoint

    import uvicorn

    from .scorers import build_scorer
    from .service import Sidecar, create_app

    service = Sidecar(
        {name: build_scorer(path, args.device) for name, path in monitors.items()},
        state_store_bytes=args.state_store_bytes,
        input_score_cache_bytes=args.input_score_cache_bytes,
        state_store_protected_fraction=args.state_store_protected_fraction,
        pending_bytes=args.pending_bytes,
        request_state_bytes=args.request_state_bytes,
        wait_seconds=args.wait_seconds,
        retain_seconds=args.retain_seconds,
        max_batch_rows=args.max_batch_rows,
        idle_seconds=args.idle_seconds,
    )
    logging.basicConfig(level=logging.INFO)
    logging.getLogger(__name__).info("scorer_instance_id=%s", service.instance_id)
    if route is not None:
        route.check_local_membership()
    log_capacity(service, args.engine_cacheable_tokens)
    uvicorn.run(
        create_app(
            service,
            endpoint=args.feature_endpoint,
            tick_seconds=args.tick_seconds,
            max_score_streams=args.max_score_streams,
            max_snapshot_operations=args.max_snapshot_operations,
            score_route=route,
        ),
        host=args.host or (route.wildcard_host if route else "127.0.0.1"),
        port=args.port,
    )


if __name__ == "__main__":
    main()
