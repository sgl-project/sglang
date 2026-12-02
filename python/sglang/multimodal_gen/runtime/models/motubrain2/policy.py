# SPDX-License-Identifier: Apache-2.0
"""SGLang VLA stages backed by the released Motubrain2 raw observation policy."""

from __future__ import annotations

import argparse
import base64
import hashlib
import os
import threading
from collections import OrderedDict
from collections.abc import Callable
from contextlib import contextmanager, nullcontext
from copy import copy
from types import SimpleNamespace
from typing import Any

import msgspec
import numpy as np
import torch
import torch.nn as nn

from sglang.multimodal_gen.configs.pipeline_configs.motubrain2 import (
    _UNSET_REVISION,
)
from sglang.multimodal_gen.configs.sample.motubrain2 import Motubrain2Observation
from sglang.multimodal_gen.runtime.cache.conditioning import (
    _live_caches,
    conditioning_weights_epoch,
)
from sglang.multimodal_gen.runtime.utils.logging_utils import init_logger

logger = init_logger(__name__)


def _tensor_fingerprint(tensor: torch.Tensor) -> str:
    tensor = tensor.detach().cpu().contiguous()
    digest = hashlib.sha256()
    digest.update(str(tuple(tensor.shape)).encode("ascii"))
    digest.update(str(tensor.dtype).encode("ascii"))
    digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


def _collect_tensor_spans(
    value: Any,
    spans: dict[str, list[tuple[int, int]]],
    foreign_objs: dict[int, int],
) -> None:
    if isinstance(value, torch.Tensor):
        storage = value.untyped_storage()
        nbytes = int(storage.nbytes())
        if nbytes > 0:
            ptr = int(storage.data_ptr())
            space = "cpu" if value.device.type == "cpu" else str(value.device)
            spans.setdefault(space, []).append((ptr, ptr + nbytes))
        return
    if isinstance(value, np.ndarray):
        base = value
        while isinstance(base.base, np.ndarray):
            base = base.base
        owner = base.base
        while isinstance(owner, memoryview) and owner.obj is not None:
            owner = owner.obj
        if isinstance(owner, (torch.Tensor, np.ndarray)) and owner is not base:
            _collect_tensor_spans(owner, spans, foreign_objs)
            return
        if owner is not None:
            if isinstance(owner, (bytes, bytearray, memoryview)):
                size = (
                    int(owner.nbytes) if isinstance(owner, memoryview) else len(owner)
                )
                if size > 0:
                    ptr = int(base.ctypes.data)
                    if isinstance(owner, (bytes, bytearray)):
                        ptr = int(np.frombuffer(owner, dtype=np.uint8).ctypes.data)
                    spans.setdefault("cpu", []).append((ptr, ptr + size))
                return
            foreign_objs.setdefault(id(owner), int(base.nbytes))
            return
        nbytes = int(base.nbytes)
        if nbytes > 0:
            ptr = int(base.ctypes.data)
            spans.setdefault("cpu", []).append((ptr, ptr + nbytes))
        return
    if isinstance(value, dict):
        for item in value.values():
            _collect_tensor_spans(item, spans, foreign_objs)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_tensor_spans(item, spans, foreign_objs)


def _nested_tensor_bytes(value: Any) -> int:
    spans: dict[str, list[tuple[int, int]]] = {}
    foreign_objs: dict[int, int] = {}
    _collect_tensor_spans(value, spans, foreign_objs)
    total = sum(foreign_objs.values())
    for intervals in spans.values():
        intervals.sort()
        cur_start, cur_end = intervals[0]
        for start, end in intervals[1:]:
            if start <= cur_end:
                if end > cur_end:
                    cur_end = end
            else:
                total += cur_end - cur_start
                cur_start, cur_end = start, end
        total += cur_end - cur_start
    return total


def _native_attention(device: torch.device):
    if device.type != "cuda":
        return nullcontext()
    from sglang.multimodal_gen.runtime.layers.attention.backends.sdpa import (
        torch_default_sdpa_backends,
    )

    # SGLang disables cuDNN SDPA globally. RawPolicy uses PyTorch's native
    # selection for both the frozen encoders and the joint denoiser.
    return torch_default_sdpa_backends()


class _PreparedProcessor:
    """Pass the exact prefix-cache result to RawPolicy.predict without re-encoding."""

    def __init__(self, processor, example):
        self.processor = processor
        self.example = example

    def encode(self, observation):
        return self.example

    def __getattr__(self, name):
        return getattr(self.processor, name)


class _CachedTextEncoder:
    """LRU cache for instruction embeddings shared by one policy."""

    def __init__(self, inner: Any, max_entries: int = 64):
        if type(max_entries) is not int or max_entries < 0:
            raise ValueError("text_cache_size must be a nonnegative integer")
        self.inner = inner
        self.max_entries = max_entries
        self._cache: OrderedDict[str, tuple[dict[str, Any], int]] = OrderedDict()
        self._total_bytes = 0
        self._epoch = conditioning_weights_epoch()
        self._enabled = True
        self._max_bytes: int | None = None
        self._peer_bytes: Callable[[], int] | None = None
        self._evict_peer: Callable[[int], bool] | None = None
        self._lock = threading.Lock()
        _live_caches.add(self)

    def invalidate(self, parameters: set[int] | None = None) -> None:
        del parameters
        with self._lock:
            self._cache.clear()
            self._total_bytes = 0
            self._epoch = conditioning_weights_epoch()

    def __getattr__(self, name: str) -> Any:
        if name == "inner":
            raise AttributeError(name)
        return getattr(self.inner, name)

    @property
    def total_bytes(self) -> int:
        with self._lock:
            return self._total_bytes

    def clear(self) -> None:
        with self._lock:
            self._cache.clear()
            self._total_bytes = 0

    def evict_oldest(self) -> bool:
        with self._lock:
            if not self._cache:
                return False
            _, (_, entry_bytes) = self._cache.popitem(last=False)
            self._total_bytes -= entry_bytes
            return True

    def sync_epoch(self, epoch: int) -> None:
        with self._lock:
            if epoch != self._epoch:
                self._cache.clear()
                self._total_bytes = 0
                self._epoch = epoch

    @contextmanager
    def budget_scope(
        self,
        *,
        enabled: bool,
        epoch: int,
        max_bytes: int | None,
        peer_bytes: Callable[[], int] | None = None,
        evict_peer: Callable[[int], bool] | None = None,
    ):
        self.sync_epoch(epoch)
        prev = (self._enabled, self._max_bytes, self._peer_bytes, self._evict_peer)
        self._enabled = enabled
        self._max_bytes = max_bytes
        self._peer_bytes = peer_bytes
        self._evict_peer = evict_peer
        try:
            yield
        finally:
            self._enabled, self._max_bytes, self._peer_bytes, self._evict_peer = prev

    def encode(self, prompt: str) -> dict[str, Any]:
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        self.sync_epoch(conditioning_weights_epoch())
        if not self._enabled or self.max_entries == 0 or self._max_bytes == 0:
            return self.inner.encode(prompt)
        with self._lock:
            entry = self._cache.get(prompt)
            if entry is not None:
                self._cache.move_to_end(prompt)
                cached = entry[0]
            else:
                cached = None
        if cached is None:
            cached = self.inner.encode(prompt)
            entry_bytes = _nested_tensor_bytes(cached)
            max_bytes = self._max_bytes
            if max_bytes is None or entry_bytes <= max_bytes:
                with self._lock:
                    existing = self._cache.pop(prompt, None)
                    if existing is not None:
                        self._total_bytes -= existing[1]
                    while max_bytes is not None and (
                        self._total_bytes
                        + (self._peer_bytes() if self._peer_bytes is not None else 0)
                        + entry_bytes
                        > max_bytes
                    ):
                        if self._cache:
                            _, (_, old_bytes) = self._cache.popitem(last=False)
                            self._total_bytes -= old_bytes
                        elif self._evict_peer is not None and self._evict_peer(
                            entry_bytes
                        ):
                            continue
                        else:
                            break
                    combined = self._total_bytes + (
                        self._peer_bytes() if self._peer_bytes is not None else 0
                    )
                    if max_bytes is None or combined + entry_bytes <= max_bytes:
                        self._cache[prompt] = (cached, entry_bytes)
                        self._total_bytes += entry_bytes
                        while len(self._cache) > self.max_entries:
                            _, (_, old_bytes) = self._cache.popitem(last=False)
                            self._total_bytes -= old_bytes
        return {
            key: value.clone() if torch.is_tensor(value) else value
            for key, value in cached.items()
        }


def _validate_rtc_config(config: Any, action_steps: int) -> dict[str, Any] | None:
    if config is None:
        return None
    if not isinstance(config, dict):
        raise TypeError("rtc must be a mapping")
    if not bool(config.get("enabled", False)):
        return None
    execute_prefix = config.get("execute_prefix", 1)
    if type(execute_prefix) is not int or execute_prefix < 0:
        raise ValueError("rtc.execute_prefix must be a nonnegative integer")
    if execute_prefix >= action_steps:
        raise ValueError("rtc.execute_prefix must be smaller than the action horizon")
    delay = config.get("delay", action_steps - execute_prefix)
    if type(delay) is not int or delay < 1:
        raise ValueError("rtc.delay must be a positive integer")
    return {
        "enabled": True,
        "execute_prefix": execute_prefix,
        "delay": int(delay),
    }


def _build_rtc(last_action: torch.Tensor, config: dict[str, Any]):
    from motubrain2.inference.rtc import TrainRTC

    start = config["execute_prefix"]
    future = last_action[start : start + config["delay"]]
    return TrainRTC(anchor=None, future=future, delay=len(future))


class _SessionState(msgspec.Struct, frozen=True):
    action: torch.Tensor | None = None
    rng_state: torch.Tensor | None = None

    @classmethod
    def from_arrays(cls, arrays: dict) -> _SessionState:
        return cls(
            torch.from_numpy(arrays["action"]) if "action" in arrays else None,
            torch.from_numpy(arrays["rng_state"]) if "rng_state" in arrays else None,
        )

    def to_arrays(self) -> dict:
        arrays = {}
        if self.action is not None:
            arrays["action"] = self.action.numpy()
        if self.rng_state is not None:
            arrays["rng_state"] = self.rng_state.numpy()
        return arrays


def _check_native_dit_cache(args: SimpleNamespace) -> None:
    try:
        from motubrain2.inference.dit_cache import DiTCacheConfig
    except ImportError as exc:
        if exc.name != "motubrain2.inference.dit_cache":
            raise
    else:
        if hasattr(DiTCacheConfig, "for_recipe"):
            return

    if not args.dit_cache_enabled:
        args.dit_cache_threshold = args.dit_cache_threshold_2 = None
        return

    raise ImportError(
        "This cache configuration requires a Motubrain2 installation with "
        "DiTCacheConfig.for_recipe. Upgrade Motubrain2 or explicitly disable "
        "the cache with dit_cache_enabled=false."
    )


class Motubrain2PolicyModel(nn.Module):
    """SGLang worker model backed by the native Motubrain policy."""

    runtime_role = "monolithic"

    def __init__(self, model_path: str, config: Any, policy: Any):
        super().__init__()
        self.model_path = str(model_path)
        self.config = config
        self.policy = policy
        # Text caching is local to this adapter. Keep the supplied RawPolicy intact.
        self.processor = copy(policy.processor)

        self._device = torch.device(policy.device)
        model = policy.model
        if model is not None:
            # Register the denoiser so framework tooling sees its parameters.
            self.model = model
            try:
                parameter = next(model.parameters())
                self._dtype = parameter.dtype
            except StopIteration:  # pragma: no cover - defensive
                self._dtype = torch.float32
        else:  # pragma: no cover - native policy always has a model
            self._dtype = torch.float32

        self.action_horizon = int(self.processor.action_steps)
        self.canonical_action_dim = int(self.processor.config.action_dim)
        self.wire_dim = int(self.processor.actions.wire_dim)
        self.camera_keys = list(config.image_keys)

        cache_size = int(config.text_cache_size)
        self.text_cache: _CachedTextEncoder | None = None
        if cache_size:
            self.text_cache = _CachedTextEncoder(self.processor.text, cache_size)
            self.processor.text = self.text_cache

        self.rtc_config = _validate_rtc_config(
            config.rtc_config(),
            self.action_horizon,
        )
        self.max_sessions = config.max_sessions
        if type(self.max_sessions) is not int or self.max_sessions < 1:
            raise ValueError("max_sessions must be a positive integer")
        self.sessions: OrderedDict[str, _SessionState] = OrderedDict()
        self._lock = threading.Lock()

        if self.processor.sparse_history is not None:
            logger.warning(
                "Motubrain2 sparse history is enabled; each observation must "
                "carry 'history_cameras' with %d RGB frames per camera",
                self.processor.sparse_history.rgb_frames,
            )
        logger.info(
            "Motubrain2PolicyModel ready: device=%s dtype=%s cameras=%s horizon=%d "
            "canonical_dim=%d wire_dim=%d sampler=%s steps=%s rtc=%s",
            self._device,
            self._dtype,
            self.camera_keys,
            self.action_horizon,
            self.canonical_action_dim,
            self.wire_dim,
            policy.sampling.get("sampler"),
            policy.sampling.get("steps"),
            self.rtc_config is not None,
        )

    def __repr__(self) -> str:
        return (
            f"Motubrain2PolicyModel(model_path={self.model_path!r}, "
            f"cameras={self.camera_keys}, horizon={self.action_horizon}, "
            f"wire_dim={self.wire_dim})"
        )

    @property
    def device(self) -> torch.device:
        return self._device

    @property
    def dtype(self) -> torch.dtype:
        return self._dtype

    # ------------------------------------------------------------- loading
    @classmethod
    def from_pretrained(
        cls, model_path: str, config: Any, revision: Any = _UNSET_REVISION
    ) -> Motubrain2PolicyModel:
        config.load_serving_profile(model_path, revision=revision)
        from motubrain2.inference.policy import RawPolicy

        if bool(config.deterministic):
            torch.use_deterministic_algorithms(True, warn_only=True)
            torch.backends.cudnn.benchmark = False
        bundle = str(config.bundle_path(model_path, revision=revision))
        profile = str(config.profile_path(model_path, revision=revision))
        if not os.path.isdir(bundle):
            raise ValueError(f"Motubrain2 bundle directory not found: {bundle}")
        if type(config.mxfp8) is not bool:
            raise ValueError("mxfp8 must be a boolean")
        weights = "model-mxfp8.safetensors" if config.mxfp8 else "model.safetensors"
        for name in ("config.json", weights):
            if not os.path.isfile(os.path.join(bundle, name)):
                raise ValueError(f"Motubrain2 bundle is missing {name}: {bundle}")
        if not os.path.isfile(profile):
            raise ValueError(f"Motubrain2 robot profile not found: {profile}")

        device = _resolve_device()
        if (
            config.encoder_offload
            and torch.device(config.encoder_device or device).type != "cuda"
        ):
            raise ValueError("encoder_offload requires a CUDA encoder_device")
        dtype = _materialize_dtype(config.materialize_dtype)
        bf16 = dtype == torch.bfloat16
        if config.mxfp8:
            if not bf16:
                raise ValueError("mxfp8 requires materialize_dtype=bf16")
            if config.compile:
                raise ValueError("mxfp8 requires eager execution with compile=False")
        if config.mxfp8 or config.encoder_offload:
            try:
                from motubrain2.inference.__main__ import add_policy_options
            except ImportError as exc:
                raise ImportError(
                    "Upgrade Motubrain2 for MXFP8 or encoder offload support"
                ) from exc

            native_options = argparse.ArgumentParser(add_help=False)
            add_policy_options(native_options)
            if config.mxfp8 and native_options.get_default("mxfp8") is None:
                raise ImportError("Upgrade Motubrain2 to load standalone MXFP8 weights")
            if (
                config.encoder_offload
                and native_options.get_default("encoder_offload") is None
            ):
                raise ImportError("Upgrade Motubrain2 to use --encoder-offload")
        wan_subfolder = (
            config.resolved_wan_subfolder
            if config.resolved_wan_subfolder is not None
            else config.wan_subfolder
        )
        args = SimpleNamespace(
            model=bundle,
            profile=profile,
            wan=config.wan,
            wan_subfolder=wan_subfolder,
            wan_config=config.wan_config,
            text_encoder=config.text_encoder,
            da3=config.da3,
            da3_config=config.da3_config,
            action_stats=config.action_stats,
            encoder_device=config.encoder_device,
            encoder_offload=config.encoder_offload,
            device=str(device),
            bf16=bf16,
            seed=int(config.inference_seed),
            compile=bool(config.compile),
            multistream=str(config.multistream),
            async_io=False,
            mxfp8=config.mxfp8,
            sampler=config.native_sampler_override(),
            steps=config.steps_override,
            video_shift=config.video_shift_override,
            action_shift=config.action_shift_override,
            dit_cache_enabled=config.dit_cache_enabled,
            dit_cache_threshold=config.dit_cache_threshold,
            dit_cache_threshold_2=config.dit_cache_threshold_2,
            dit_cache_skip_steps=config.dit_cache_skip_steps,
            dit_cache_skip_steps_2=config.dit_cache_skip_steps_2,
            dit_cache_damping=config.dit_cache_damping,
        )
        _check_native_dit_cache(args)
        logger.info(
            "Loading Motubrain2 policy: bundle=%s profile=%s device=%s bf16=%s mxfp8=%s",
            bundle,
            profile,
            device,
            bf16,
            config.mxfp8,
        )
        policy = RawPolicy.from_options(args)
        # RawPolicy retains the checkpoint dtype when bf16 is disabled.
        if dtype == torch.float32 and any(
            p.is_floating_point() and p.dtype != dtype
            for p in policy.model.parameters()
        ):
            policy.model.float()
            if policy.streams is not None:
                from motubrain2.inference.streams import InferenceStreams

                # The native stream scheduler registers each parameter's storage.
                with torch.inference_mode():
                    policy.streams = InferenceStreams(
                        policy.model, policy.device, args.multistream
                    )
        config.validate_loaded_profile(policy.processor, policy.sampling)
        return cls(model_path, config, policy)

    @torch.inference_mode()
    def encode_observation(self, observation: Motubrain2Observation):
        with _native_attention(self.device):
            return self.processor.encode(observation.inputs)

    @staticmethod
    def observation_key(observation: Motubrain2Observation) -> tuple:
        inputs = observation.inputs
        return (
            inputs["instruction"],
            tuple(
                (name, _tensor_fingerprint(clip))
                for name, clip in inputs["cameras"].items()
            ),
            tuple(
                (name, _tensor_fingerprint(clip))
                for name, clip in inputs.get("history_cameras", {}).items()
            ),
            tuple(
                (name, _tensor_fingerprint(inputs[name]))
                for name in ("state", "camera_extrinsic")
                if name in inputs
            ),
        )

    def _resolve_generator(
        self,
        generator: Any,
        seed: int | None,
    ) -> torch.Generator:
        if isinstance(generator, (list, tuple)):
            generator = generator[0] if generator else None
        if isinstance(generator, torch.Generator):
            if torch.device(generator.device) == self.device:
                return generator
            moved = torch.Generator(device=self.device)
            moved.manual_seed(int(generator.initial_seed()))
            return moved
        return torch.Generator(device=self.device).manual_seed(
            self.config.inference_seed if seed is None else int(seed)
        )

    @torch.inference_mode()
    def predict(
        self,
        observation: Motubrain2Observation,
        example: dict[str, Any],
        *,
        num_steps: int,
        generator: Any = None,
        connection_state: dict | None = None,
    ) -> tuple[torch.Tensor, dict | None]:
        session_id = observation.session_id
        if self.rtc_config is not None and (
            not isinstance(session_id, str) or not session_id.strip()
        ):
            raise ValueError("RTC requires a nonempty string session_id")
        seed = observation.seed

        with (
            self._lock,
            _native_attention(self.device),
            torch.compiler.set_stance("force_eager")
            if self.config.enforce_eager
            else nullcontext(),
        ):
            if observation.reset:
                previous = _SessionState()
            elif connection_state is not None:
                previous = _SessionState.from_arrays(connection_state)
            else:
                previous = self.sessions.get(session_id, _SessionState())
            gen = self._resolve_generator(None if seed is None else generator, seed)
            if seed is None and previous.rng_state is not None:
                gen.set_state(previous.rng_state)
            rtc = observation.rtc
            if (
                rtc is None
                and self.rtc_config is not None
                and previous.action is not None
            ):
                rtc = _build_rtc(previous.action, self.rtc_config)
            request_policy = copy(self.policy)
            request_policy.generator = gen
            request_policy.sampling = {**self.policy.sampling, "steps": int(num_steps)}
            request_policy.processor = _PreparedProcessor(self.processor, example)
            result = request_policy.predict(observation.inputs, rtc=rtc)
            decoded, valid = result["decoded_action"], result["decoded_valid"]
            return_native = observation.return_native_outputs
            native_outputs = None
            if valid.dtype != torch.bool or valid.shape != decoded.shape:
                raise ValueError("native validity mask does not match decoded actions")
            fully_valid = bool(valid.all())
            if not return_native and not fully_valid:
                raise ValueError(
                    "policy produced invalid controller action coordinates"
                )
            actions = decoded.detach().float()
            if tuple(actions.shape) != (self.action_horizon, self.wire_dim):
                raise ValueError(
                    f"policy produced actions shaped {tuple(actions.shape)}, expected "
                    f"{(self.action_horizon, self.wire_dim)}"
                )
            if fully_valid:
                if not torch.isfinite(actions).all():
                    raise ValueError("policy produced non-finite actions")
            else:
                if not torch.isfinite(actions[valid]).all():
                    raise ValueError("policy produced non-finite valid actions")
                if not torch.isfinite(actions).all():
                    actions = torch.where(valid, actions, torch.zeros_like(actions))
            if return_native:
                from safetensors.torch import save

                tensors = {
                    name: result[name].detach().contiguous().clone()
                    for name in ("video", "action", "decoded_action", "decoded_valid")
                }
                native_outputs = {
                    "format": "safetensors",
                    "encoding": "base64",
                    "data": base64.b64encode(save(tensors)).decode("ascii"),
                    "decoded_valid": valid.detach().cpu().tolist(),
                }
            if session_id is not None or connection_state is not None:
                # Publish both pieces of state only after successful validation and
                # serialization. A failed draw or reset leaves the episode retryable.
                rng_state = gen.get_state() if seed is None else previous.rng_state
                prefix = (
                    actions.cpu().clone() if self.rtc_config and fully_valid else None
                )
                next_state = _SessionState(prefix, rng_state)
                if connection_state is not None:
                    arrays = next_state.to_arrays()
                    connection_state.clear()
                    connection_state.update(arrays)
                elif prefix is None and rng_state is None:
                    self.sessions.pop(session_id, None)
                else:
                    self.sessions[session_id] = next_state
                    self.sessions.move_to_end(session_id)
                    if len(self.sessions) > self.max_sessions:
                        self.sessions.popitem(last=False)
        return actions, native_outputs


def _resolve_device() -> torch.device:
    if torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return torch.device("cpu")


def _materialize_dtype(dtype: str | torch.dtype) -> torch.dtype:
    if dtype == torch.bfloat16 or str(dtype).lower() in ("bf16", "bfloat16"):
        return torch.bfloat16
    if dtype == torch.float32 or str(dtype).lower() in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"Unsupported Motubrain2 materialize_dtype: {dtype!r}")
