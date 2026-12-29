"""Record generation steps before launch and after CPU result processing."""

import logging
import os
import re
from importlib.metadata import PackageNotFoundError, version

import msgspec

from sglang.srt.environ import envs, exportable_env_vars

logger = logging.getLogger(__name__)

_LIBRARY_ENV_PREFIXES = (
    "TORCH_",
    "TORCHINDUCTOR_",
    "TORCHDYNAMO_",
    "PYTORCH_",
    "CUBLAS",
    "CUDNN_",
    "CUDA_",
    "TRITON_",
    "FLASHINFER_",
    "NVIDIA_",
    "CUTLASS_",
    "CUTE_DSL_",
    "TILELANG_",
    "HUMMING_",
)
_SENSITIVE_ENV = re.compile(
    r"(?:KEY|TOKEN)(?:_|$)|SECRET|PASSWORD|PASSWD|CREDENTIAL|AUTH|COOKIE|INJECTION",
    re.I,
)


def is_library_env_var(name):
    # Registered fields, including secrets, are handled by SGLang's registry.
    return (
        name.startswith(_LIBRARY_ENV_PREFIXES)
        and not hasattr(envs, name)
        and not _SENSITIVE_ENV.search(name)
    )


def execution_env():
    return exportable_env_vars() | {
        name: value for name, value in os.environ.items() if is_library_env_var(name)
    }


def clean_settings(values):
    from sglang.srt.sampling.watermarking.redaction import WATERMARK_SECRET_FIELD_NAMES
    from sglang.srt.server_args import (
        SERVER_ARGS_SECRET_FIELD_NAMES,
        redact_server_args_secrets,
    )

    # Never pass credential placeholders back to ServerArgs. Replay also must
    # not open the recording file for writing.
    clean = redact_server_args_secrets(values)
    for key in (
        SERVER_ARGS_SECRET_FIELD_NAMES
        | WATERMARK_SECRET_FIELD_NAMES
        | {"engine_step_trace"}
    ):
        clean.pop(key, None)
    return msgspec.json.decode(msgspec.json.encode(clean))


def library_versions():
    import torch

    from sglang.version import __version__

    packages = {}
    for name in ("flashinfer-python", "triton"):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    return {
        **packages,
        "sglang": __version__,
        "torch": str(torch.__version__),
        "cuda": torch.version.cuda,
    }


def resolved_settings(args, gpu_id=None):
    import torch

    # Query the device only after native launch setup has configured CUDA.
    return {
        **clean_settings(args.resolved_dict()),
        "gpu": torch.cuda.get_device_name(gpu_id)
        if torch.cuda.is_available()
        else None,
    }


def runtime_settings(scheduler):
    from sglang.srt.model_executor.runner import (
        DecodeCudaGraphRunner,
        PrefillCudaGraphRunner,
    )
    from sglang.srt.runtime_context import get_context

    runner = scheduler.tp_worker.model_runner
    prefill = runner.prefill_cuda_graph_runner
    decode = runner.decode_cuda_graph_runner
    # A disabled graph can leave the eager runner in its place.
    has_prefill = isinstance(prefill, PrefillCudaGraphRunner)
    has_decode = isinstance(decode, DecodeCudaGraphRunner)
    return {
        # Capture overrides made while loading the model and building its pools.
        **execution_env(),
        **clean_settings(get_context().resolved_server_args_dict(base={})),
        "random_seed": scheduler.random_seed,
        "dtype": str(runner.dtype),
        "kv_cache_dtype": str(runner.kv_cache_dtype),
        "quantization": runner.model_config.quantization,
        "prefill_attention_backend": runner.prefill_attention_backend_str,
        "decode_attention_backend": runner.decode_attention_backend_str,
        "attention": type(runner.attn_backend).__name__,
        "sampler": type(runner.sampler).__name__,
        "prefill_graph": type(prefill.backend if has_prefill else None).__name__,
        "decode_graph": type(decode.backend if has_decode else None).__name__,
        "prefill_buckets": list(prefill.capture_num_tokens) if has_prefill else [],
        "decode_buckets": list(decode.capture_bs) if has_decode else [],
    }


def trace_config(scheduler):
    from sglang.srt.model_executor.cuda_graph_config import CudaGraphConfig

    args = scheduler.server_args
    original = args._raw_input.copy()
    if isinstance(graphs := original.get("cuda_graph_config"), CudaGraphConfig):
        original["cuda_graph_config"] = graphs.to_dict()
    return {
        "original": clean_settings(original),
        "launch_env": args._step_trace_launch_env,
        "versions": library_versions(),
        "resolved": resolved_settings(args),
        "runtime": runtime_settings(scheduler),
    }


class StepTrace:
    def __init__(self, path, config):
        self.file = open(
            path, "xb", buffering=0, opener=lambda p, flags: os.open(p, flags, 0o600)
        )
        self._write(config)

    def close(self):
        self.file.close()

    def _write(self, record):
        if self.file.closed:
            return
        try:
            line = msgspec.json.encode(record) + b"\n"
            if self.file.write(line) != len(line):
                raise OSError("Incomplete trace write")
        except (OSError, TypeError):
            logger.exception("Stopping engine step tracing")
            self.close()

    def request(self, req, *, has_lora=False):
        if has_lora:
            return self._write({"rid": req.rid, "unsupported": "LoRA"})
        if req.mm_inputs is not None or req.input_ids is None:
            return self._write(
                {"rid": req.rid, "unsupported": "multimodal or embedded inputs"}
            )
        if req.sampling_params.watermark is not None:
            return self._write({"rid": req.rid, "unsupported": "watermark"})
        if req.custom_logit_processor is not None:
            return self._write(
                {"rid": req.rid, "unsupported": "custom logit processor"}
            )
        self._write(
            {
                "rid": req.rid,
                "input_ids": list(req.input_ids),
                "sampling_params": msgspec.structs.asdict(req.sampling_params),
                "filler_seed": req.filler_seed,
                "return_logprob": req.return_logprob,
            }
        )

    def start(self, batch):
        # Publish before forward. With overlap the previous result may still be pending.
        record = {
            "step": batch.forward_iter,
            "mode": batch.forward_mode.name,
            "rids": [req.rid for req in batch.reqs],
            "seq_lens": batch.seq_lens_cpu[: len(batch.reqs)].tolist(),
        }
        if batch.forward_mode.name == "EXTEND":
            record["prefix_lens"] = batch.prefix_lens
        self._write(record)

    def finish(self, batch, graph_size):
        # Overlap may run an extra forward for a finished request. Only record
        # the token committed at this position, never the previous step's token.
        lengths = batch.seq_lens_cpu[: len(batch.reqs)].tolist()
        tokens = []
        for req, length in zip(batch.reqs, lengths):
            i = length - len(req.origin_input_ids)
            tokens.append(req.output_ids[i] if 0 <= i < len(req.output_ids) else None)
        self._write(
            {"step": batch.forward_iter, "tokens": tokens, "graph_size": graph_size}
        )
