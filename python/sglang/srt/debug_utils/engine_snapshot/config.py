"""Same-environment replay. Only declarations go back into ServerArgs."""

import msgspec

# Only non-execution options can differ. Pool geometry is checked separately.
_IGNORED = {
    "port",
    "enable_engine_snapshot",
    "engine_snapshot_dir",
    "engine_snapshot_steps",
    "engine_snapshot_kv_interval",
    "debug_tensor_dump_output_folder",
    "debug_tensor_dump_layers",
}


def _sanitize(values):
    from sglang.srt.sampling.watermarking.redaction import WATERMARK_SECRET_FIELD_NAMES
    from sglang.srt.server_args import (
        SERVER_ARGS_SECRET_FIELD_NAMES,
        redact_server_args_secrets,
    )

    # Do not feed redaction placeholders back to the launcher as credentials.
    hidden = SERVER_ARGS_SECRET_FIELD_NAMES | WATERMARK_SECRET_FIELD_NAMES
    clean = {
        key: value
        for key, value in redact_server_args_secrets(values).items()
        if key not in hidden
    }
    return msgspec.json.decode(msgspec.json.encode(clean))


def capture_config(args):
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig

    # ServerArgs stores the original parsed fields (also for the Engine API).
    # Resolution writes to a separate overlay. Never serialize the raw CLI.
    original = args._raw_input.copy()
    if isinstance(original.get("cuda_graph_config"), CudaGraphConfig):
        original["cuda_graph_config"] = original["cuda_graph_config"].to_dict()
    return {
        "original": _sanitize(original),
        "resolved": _sanitize(args.resolved_dict()),
    }


def replay_kwargs(config):
    original = config["original"].copy()
    original["enable_engine_snapshot"] = False
    # The default is picked randomly on every invocation of the resolver.
    if original.get("random_seed") is None:
        original["random_seed"] = config["resolved"]["random_seed"]
    return original


def validate_config(expected, actual):
    keys = (expected.keys() | actual.keys()) - _IGNORED
    changed = sorted(
        k
        for k in keys
        if k not in expected or k not in actual or expected[k] != actual[k]
    )
    if changed:
        raise ValueError(f"Resolved server settings differ: {', '.join(changed)}")


def check_scope(cfg):
    if any(cfg[k] != 1 for k in ("tp_size", "pp_size", "dp_size", "ep_size", "nnodes")):
        raise ValueError("Engine snapshot requires one GPU")
    if cfg["device"] != "cuda" or cfg["speculative_algorithm"] is not None:
        raise ValueError("Engine snapshot requires CUDA without speculative decoding")
    for option in (
        "enable_two_batch_overlap",
        "enable_unified_memory",
        "enable_hierarchical_cache",
        "enable_lora",
        "enable_lmcache",
        "enable_page_major_kv_layout",
    ):
        if cfg.get(option):
            raise ValueError(f"Engine snapshot does not support {option}")
    if cfg["disaggregation_mode"] != "null":
        raise ValueError("Engine snapshot requires a non-disaggregated server")


def _disable_graph_capture(context):
    from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase

    # Keep the recorded sizing and the original ServerArgs used for validation.
    graphs = context.config_leaf("cuda_graph_config")
    for phase in Phase.ALL:
        graphs = with_phase(graphs, phase, backend=Backend.DISABLED)
    context.override("engine_snapshot.force_eager", cuda_graph_config=graphs)


def initialize(config, *, force_eager=False):
    """Follow the native launcher through Scheduler construction, without serving."""
    from sglang.srt.entrypoints.engine import _set_envs_and_config
    from sglang.srt.environ import envs
    from sglang.srt.managers.scheduler import Scheduler
    from sglang.srt.parser.template_detection import resolve_auto_parsers
    from sglang.srt.plugins import load_plugins
    from sglang.srt.runtime_context import SpawnRanks, publish
    from sglang.srt.server_args import PortArgs, ServerArgs
    from sglang.srt.utils.foundry_adapter import activate_foundry

    if envs.SGLANG_RUST_SERVER.get():
        raise ValueError("Unset SGLANG_RUST_SERVER for offline replay")
    load_plugins()
    args = ServerArgs(**replay_kwargs(config))
    args.resolve_once()
    _set_envs_and_config(args)
    args.check_server_args()
    resolve_auto_parsers(args)
    actual = _sanitize(args.resolved_dict())
    check_scope(actual)
    ports = PortArgs.init_new(args)
    activate_foundry(args)
    context = publish(
        args, role="scheduler", ranks=SpawnRanks(world_rank=0, gpu_id=args.base_gpu_id)
    )
    if force_eager:
        _disable_graph_capture(context)
    scheduler = Scheduler(args, ports)
    validate_config(config["resolved"], _sanitize(args.resolved_dict()))
    return scheduler
