# Copyright 2023-2026 SGLang Team
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Breakable CUDA graph (BCG) runner for diffusion DiT transformers.

A runner wraps a callable ``nn.Module`` and turns it into an *eager runner* that
transparently proxies every attribute to the wrapped module and, when called,
replays a previously captured graph for the input signature — or runs the
module eagerly when no graph was captured for that signature. Capture is an
explicit, idempotent ``capture()`` call (driven at warmup) so that serving never
triggers a fresh capture.

This file is intentionally local to ``multimodal_gen``: diffusion reuses the
low-level SRT BCG primitives, but the capture/replay runner owns diffusion DiT
signature handling, static tensor buffers, prompt-bucket warmup, and fallback
behavior.
"""

from __future__ import annotations

import contextlib
import logging
import weakref
from dataclasses import dataclass, field, fields, is_dataclass, replace
from typing import Any, ClassVar

import msgspec
import torch
import torch.nn as nn

from sglang.multimodal_gen import envs
from sglang.multimodal_gen.runtime.breakable_cuda_graph.replay_token import (
    get_request_lora_graph_key,
    replay_token_scope,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.breakable_cuda_graph import (
    BreakableCUDAGraph,
    BreakableCUDAGraphCapture,
)
from sglang.srt.model_executor.runner_backend_utils.breakable_cuda_graph.context import (
    enable_breakable_cuda_graph,
)

# Log under the multimodal_gen namespace so the diffusion server's logging
# config surfaces the "[Diffusion BCG] captured ..." lines.
logger = logging.getLogger(__name__)


def in_warmup_forward() -> bool:
    try:
        from sglang.multimodal_gen.runtime.managers.forward_context import (
            get_forward_context,
        )

        forward_batch = get_forward_context().forward_batch
    except Exception:
        return False
    return bool(getattr(forward_batch, "is_warmup", False))


def _is_frozen_msgspec_struct(obj: Any) -> bool:
    return isinstance(obj, msgspec.Struct) and bool(obj.__struct_config__.frozen)


def _map_tensors(obj, fn):
    """Rebuild ``obj`` applying ``fn`` to every tensor leaf, recursing into
    list/tuple/dict containers; everything else passes through unchanged."""
    if torch.is_tensor(obj):
        return fn(obj)
    if isinstance(obj, tuple):
        mapped = [_map_tensors(o, fn) for o in obj]
        return type(obj)(*mapped) if hasattr(obj, "_fields") else tuple(mapped)
    if isinstance(obj, list):
        return [_map_tensors(o, fn) for o in obj]
    if isinstance(obj, dict):
        return {k: _map_tensors(v, fn) for k, v in obj.items()}
    if is_dataclass(obj) and not isinstance(obj, type):
        return replace(
            obj,
            **{
                field.name: _map_tensors(getattr(obj, field.name), fn)
                for field in fields(obj)
            },
        )
    if _is_frozen_msgspec_struct(obj):
        return msgspec.structs.replace(
            obj,
            **{
                name: _map_tensors(getattr(obj, name), fn)
                for name in obj.__struct_fields__
            },
        )
    return obj


def _flatten_tensors(obj, out: list):
    """Depth-first collect every tensor leaf into ``out`` (deterministic order:
    dicts traversed in sorted-key order to match across calls)."""
    if torch.is_tensor(obj):
        out.append(obj)
    elif isinstance(obj, (list, tuple)):
        for o in obj:
            _flatten_tensors(o, out)
    elif isinstance(obj, dict):
        for k in sorted(obj):
            _flatten_tensors(obj[k], out)
    elif is_dataclass(obj) and not isinstance(obj, type):
        for field in fields(obj):
            _flatten_tensors(getattr(obj, field.name), out)
    elif _is_frozen_msgspec_struct(obj):
        for name in obj.__struct_fields__:
            _flatten_tensors(getattr(obj, name), out)


# not a valid kwarg name, so it cannot collide with a captured input
_REQUEST_LORA_KEY = "<request_lora>"


def _flatten_kwargs(kwargs: dict[str, Any]) -> list[torch.Tensor]:
    out: list[torch.Tensor] = []
    for name in sorted(kwargs):
        _flatten_tensors(kwargs[name], out)
    return out


def _signature_leaf(obj: Any) -> Any:
    if torch.is_tensor(obj):
        return ("tensor", tuple(obj.shape), str(obj.dtype))
    if isinstance(obj, tuple):
        return ("tuple", tuple(_signature_leaf(o) for o in obj))
    if isinstance(obj, list):
        return ("list", tuple(_signature_leaf(o) for o in obj))
    if isinstance(obj, dict):
        return (
            "dict",
            tuple((k, _signature_leaf(obj[k])) for k in sorted(obj)),
        )
    if is_dataclass(obj) and not isinstance(obj, type):
        return (
            "dataclass",
            type(obj).__module__,
            type(obj).__qualname__,
            tuple(
                (field.name, _signature_leaf(getattr(obj, field.name)))
                for field in fields(obj)
            ),
        )
    if _is_frozen_msgspec_struct(obj):
        return (
            "msgspec_struct",
            type(obj).__module__,
            type(obj).__qualname__,
            tuple(
                (name, _signature_leaf(getattr(obj, name)))
                for name in obj.__struct_fields__
            ),
        )
    if obj is None or isinstance(obj, (bool, int, float, str)):
        return ("const", obj)
    return ("object", type(obj).__module__, type(obj).__qualname__, id(obj))


def _signature_kwargs(kwargs: dict[str, Any]) -> tuple:
    return tuple((name, _signature_leaf(kwargs[name])) for name in sorted(kwargs))


def _signature_summary_leaf(sig: Any, *, depth: int = 0) -> Any:
    if not isinstance(sig, tuple) or not sig:
        return sig

    tag = sig[0]
    if tag == "tensor":
        return sig
    if tag == "const":
        value = sig[1]
        if isinstance(value, str) and len(value) > 64:
            value = value[:61] + "..."
        return (tag, value)
    if tag == "object":
        return sig[:3]
    if depth >= 2:
        return (tag, "...")
    if tag in ("tuple", "list"):
        items = sig[1]
        preview = tuple(
            _signature_summary_leaf(item, depth=depth + 1) for item in items[:4]
        )
        if len(items) > 4:
            preview += (("...", len(items) - 4),)
        return (tag, len(items), preview)
    if tag == "dict":
        items = sig[1]
        preview = tuple(
            (key, _signature_summary_leaf(value, depth=depth + 1))
            for key, value in items[:4]
        )
        if len(items) > 4:
            preview += (("...", len(items) - 4),)
        return (tag, len(items), preview)
    if tag in ("dataclass", "msgspec_struct"):
        items = sig[3]
        preview = tuple(
            (name, _signature_summary_leaf(value, depth=depth + 1))
            for name, value in items[:4]
        )
        if len(items) > 4:
            preview += (("...", len(items) - 4),)
        return (tag, sig[2], preview)
    return sig


def _signature_summary(key: tuple) -> tuple:
    return tuple((name, _signature_summary_leaf(value)) for name, value in key[:16]) + (
        (("...", len(key) - 16),) if len(key) > 16 else ()
    )


@dataclass
class _CaptureEntry:
    graph: BreakableCUDAGraph
    # full captured kwargs with persistent static buffers at every tensor leaf
    static_kwargs: dict[str, Any]
    # the same static buffers, flattened in _flatten_kwargs order (replay copies
    # live tensors into these positionally)
    static_leaves: list[torch.Tensor]
    output: Any
    num_segments: int
    offload_keepalive: list[Any] = field(default_factory=list)
    # Static buffer id -> last request tensor (weak), version and data address.
    # The model must own the source and never write to the captured buffer.
    readonly: dict[int, tuple[weakref.ReferenceType, int, int] | None] = field(
        default_factory=dict
    )


class _CaptureRejected(RuntimeError):
    pass


class BaseBreakableCudaGraphRunner:
    """Eager runner around ``transformer`` with an explicit capture/replay API.

    The capture/replay contract:

    * :meth:`capture` captures a BCG graph for the given input signature, once
      (idempotent). It is intended to be driven at warmup so that every
      signature served later is already captured.
    * :meth:`replay` copies live inputs into the captured static buffers and
      replays the graph, returning a clone of the captured output.
    * :meth:`__call__` is the *eager runner*: it replays when a graph exists for
      the signature and otherwise runs ``transformer`` eagerly. It never
      captures, so serving never pays a capture cost.

    Any attribute not defined on the runner is proxied to ``transformer`` so the
    runner can stand in for the wrapped module ("other functions directly
    pass").
    """

    # Graphs captured in this process across all runners; read after warmup.
    num_captures: ClassVar[int] = 0
    _miss_logged = False

    def __init__(
        self,
        transformer: nn.Module,
        device: torch.device,
        pool=None,
    ) -> None:
        self.transformer = transformer
        self.device = device
        self.device_module = torch.get_device_module(device)
        # One shared mempool across all captured graphs/segments so per-block
        # intermediates can be reclaimed and weak-ref'd safely.
        self._pool = (
            pool if pool is not None else self.device_module.graph_pool_handle()
        )
        self._capture_stream = self.device_module.Stream(device=device)
        self.entries: dict[tuple, _CaptureEntry] = {}
        # Signatures we have given up capturing (capture raised); run eager.
        self._blocked: set[tuple] = set()
        self._disabled_reason: str | None = None
        self.max_entries = max(0, envs.SGLANG_DIFFUSION_BCG_MAX_ENTRIES)
        self.max_segments = max(0, envs.SGLANG_DIFFUSION_BCG_MAX_SEGMENTS)

    def __getattr__(self, name: str) -> Any:
        # Only reached for attributes the runner itself does not define; proxy
        # them to the wrapped transformer so callers can treat the runner as a
        # transparent stand-in. Use __dict__ to avoid recursing through
        # __getattr__ before ``transformer`` is assigned in __init__.
        try:
            transformer = self.__dict__["transformer"]
        except KeyError as e:  # pragma: no cover - during/ before __init__
            raise AttributeError(name) from e
        return getattr(transformer, name)

    # ------------------------------------------------------------------ #
    # Public capture / replay API
    # ------------------------------------------------------------------ #
    @torch.no_grad()
    def capture(self, **kwargs) -> bool:
        """Capture a graph for ``kwargs``'s signature if not already captured.

        Idempotent: returns ``True`` when a graph is available for the
        signature afterwards (already captured or newly captured), ``False``
        when capture is disabled/blocked or failed (the caller then runs eager).
        """
        # graphs belong to the server's own adapters; request adapters run eager
        if self._disabled_reason is not None or get_request_lora_graph_key():
            return False
        key = self._signature(kwargs)
        if key in self._blocked:
            return False
        if key in self.entries:
            return True
        try:
            entry = self._capture(kwargs, key)
        except Exception as e:  # noqa: BLE001 — never break generation on capture
            logger.warning(
                "[Diffusion BCG] capture failed for signature %s (%s); "
                "this signature will run eager.",
                _signature_summary(key),
                e,
            )
            self._blocked.add(key)
            if not self.entries:
                # Reusing a pool handle whose owning graphs were all dropped
                # trips NPU allocator use_count > 0 assertions on next capture.
                self._pool = None
            return False
        self.entries[key] = entry
        self._evict_entries_if_needed()
        return True

    def _should_capture_on_call(self, key: tuple) -> bool:
        """Whether ``__call__`` may lazily capture an unseen signature.

        Base runners only ever capture through the explicit :meth:`capture`
        API, so this returns ``False``: serving never records a fresh graph.
        Subclasses gate lazy capture on a warmup window (see the diffusion
        runner) so warmup can capture by simply driving the forward as usual.
        """
        return False

    @torch.no_grad()
    def __call__(self, **kwargs) -> Any:
        """Eager runner: replay a captured graph, else run ``transformer``.

        While serving this never captures, so no new graph is recorded once
        warmup is over. During the warmup window subclasses opt into lazy
        capture via :meth:`_should_capture_on_call`.
        """
        if self._disabled_reason is not None:
            return self.transformer(**kwargs)
        key = self._signature(kwargs)
        entry = self.entries.get(key)
        if entry is None:
            if not self._should_capture_on_call(key):
                self._log_signature_miss(key)
                return self.transformer(**kwargs)
            if not self.capture(**kwargs):
                return self.transformer(**kwargs)
            entry = self.entries[key]
        return self.replay(entry, kwargs)

    def _log_signature_miss(self, key: tuple) -> None:
        """One-shot diagnostic: serving signature missed every captured graph."""
        # warmup captures only the server's own adapters; request adapters run eager
        if self._miss_logged or not self.entries or dict(key)[_REQUEST_LORA_KEY]:
            return
        self._miss_logged = True
        key_d = dict(key)
        logger.warning(
            "[Diffusion BCG] serving signature MISSED %d captured graph(s); "
            "running eager.",
            len(self.entries),
        )
        for captured_key in self.entries:
            cap_d = dict(captured_key)
            names = sorted(set(key_d) | set(cap_d))
            diffs = [
                (
                    n,
                    _signature_summary_leaf(key_d.get(n, "<absent>")),
                    _signature_summary_leaf(cap_d.get(n, "<absent>")),
                )
                for n in names
                if key_d.get(n, "<absent>") != cap_d.get(n, "<absent>")
            ]
            logger.warning(
                "[Diffusion BCG]   differing fields (serving vs captured): %s",
                diffs[:8],
            )
        temporal_miss = self._has_temporal_shape_miss(key)
        if temporal_miss:
            logger.warning(
                "[Diffusion BCG] hint: the ``hidden_states`` temporal (frame) "
                "dimension differs between serving and the captured graph. "
                "Breakable CUDA graphs replay only the exact frame count "
                "captured at warmup; the warmup frame count defaults to the "
                "model sampling default, which can differ from the frames you "
                "actually serve -- declare it explicitly, e.g. "
                "--warmup-num-frames 17 (and --warmup-resolutions WxH)."
            )
        else:
            logger.warning(
                "[Diffusion BCG] hint: graphs replay only for the exact shapes "
                "captured at warmup. A ``hidden_states`` difference above means "
                "the request resolution was never captured (the auto-derived "
                "warmup resolution is the model default, which can differ from "
                "the resolutions you actually serve) -- declare every served "
                "resolution explicitly, e.g. --warmup-resolutions 1024x1024."
            )

    def _has_temporal_shape_miss(self, key: tuple) -> bool:
        """True when a captured ``hidden_states`` differs only in its temporal dim.

        Video latents are shaped ``[B, C, F, H, W]``; a mismatch in ``F`` (not
        ``H``/``W``) points to a frame-count gap rather than a resolution gap.
        """

        def _hidden_shape(k: tuple) -> tuple | None:
            for name, leaf in k:
                if name != "hidden_states":
                    continue
                # tensor leaf: ("tensor", shape, dtype)
                if (
                    isinstance(leaf, tuple)
                    and len(leaf) == 3
                    and leaf[0] == "tensor"
                    and isinstance(leaf[1], tuple)
                    and len(leaf[1]) == 5
                ):
                    return leaf[1]
            return None

        serving = _hidden_shape(key)
        if serving is None:
            return False
        for captured_key in self.entries:
            cap = _hidden_shape(captured_key)
            if cap is None:
                continue
            same_spatial = (
                serving[0] == cap[0]
                and serving[1] == cap[1]
                and serving[3] == cap[3]
                and serving[4] == cap[4]
            )
            if same_spatial and serving[2] != cap[2]:
                return True
        return False

    def replay(self, entry: _CaptureEntry, kwargs: dict[str, Any]) -> Any:
        live_leaves = _flatten_kwargs(kwargs)
        if len(live_leaves) != len(entry.static_leaves):
            # Structure changed under a matching shape key — should not happen;
            # fall back to eager rather than copy mismatched buffers.
            return self.transformer(**kwargs)
        if not entry.readonly:
            for buf, live in zip(entry.static_leaves, live_leaves):
                buf.copy_(live, non_blocking=True)
        else:
            for buf, live in zip(entry.static_leaves, live_leaves):
                if id(buf) not in entry.readonly:
                    # A host scalar is consumed immediately by an eager break.
                    buf.copy_(live, non_blocking=buf.device.type != "cpu")
                    continue
                owned = not live.is_inference() and self.transformer._bcg_owns_input(
                    live
                )
                previous = entry.readonly[id(buf)]
                if (
                    owned
                    and previous is not None
                    and previous[0]() is live
                    and previous[1] == live._version
                    and previous[2] == live.data_ptr()
                ):
                    continue
                # A failed refresh must not leave the previous owner valid.
                entry.readonly[id(buf)] = None
                buf.copy_(live, non_blocking=True)
                if owned:
                    entry.readonly[id(buf)] = (
                        weakref.ref(live),
                        live._version,
                        live.data_ptr(),
                    )
        with replay_token_scope():
            entry.graph.replay()
        # Clone so the caller can hold the result across the next replay / the
        # other CFG branch (which shares this static output buffer when shapes
        # match). The clone is one cheap DtoD copy relative to the full DiT.
        return _map_tensors(entry.output, torch.Tensor.clone)

    # ------------------------------------------------------------------ #
    # Internals
    # ------------------------------------------------------------------ #
    def _signature(self, kwargs: dict[str, Any]) -> tuple:
        """Capture key for tensor leaves and non-tensor control values.

        Tensor leaves are keyed by shape+dtype so their values can change per
        replay. Non-tensor leaves are baked into the captured Python control
        flow, so simple constants must be part of the key as well. Mutable
        objects are keyed by identity to avoid replaying a graph whose eager
        break points still reference a previous request's state object.
        """
        return _signature_kwargs(kwargs) + (
            (_REQUEST_LORA_KEY, get_request_lora_graph_key()),
        )

    @contextlib.contextmanager
    def _tp_graph_capture(self):
        """Enter the tensor-parallel group's graph-capture context around capture."""

        from sglang.multimodal_gen.runtime.distributed.group_coordinator import (
            GraphCaptureContext,
        )
        from sglang.multimodal_gen.runtime.distributed.parallel_state import (
            get_tp_group,
            model_parallel_is_initialized,
        )

        if not model_parallel_is_initialized() or get_tp_group().world_size <= 1:
            yield
            return

        with get_tp_group().graph_capture(GraphCaptureContext(self._capture_stream)):
            yield

    def _empty_cache(self) -> None:
        empty_cache = getattr(self.device_module, "empty_cache", None)
        if callable(empty_cache):
            empty_cache()

    @staticmethod
    def _drop_entry(entry: _CaptureEntry) -> None:
        entry.graph._break_fns.clear()
        entry.graph._segments.clear()
        entry.static_kwargs.clear()
        entry.static_leaves.clear()
        entry.readonly.clear()
        entry.output = None
        entry.offload_keepalive.clear()

    def reset(self, *, disabled_reason: str | None = None) -> None:
        for entry in self.entries.values():
            self._drop_entry(entry)
        self.entries.clear()
        self._blocked.clear()
        self._pool = None
        self._empty_cache()
        if disabled_reason is not None:
            self._disabled_reason = disabled_reason

    def _capture_limit_reason(self, entry: _CaptureEntry) -> str | None:
        if self.max_segments and entry.num_segments > self.max_segments:
            return (
                f"captured {entry.num_segments} segments, above "
                f"SGLANG_DIFFUSION_BCG_MAX_SEGMENTS={self.max_segments}"
            )
        return None

    def _evict_entries_if_needed(self) -> None:
        if not self.max_entries:
            return
        while len(self.entries) > self.max_entries:
            evicted_key = next(iter(self.entries))
            entry = self.entries.pop(evicted_key)
            self._drop_entry(entry)
            logger.info(
                "[Diffusion BCG] evicted oldest capture for signature %s "
                "(SGLANG_DIFFUSION_BCG_MAX_ENTRIES=%d)",
                _signature_summary(evicted_key),
                self.max_entries,
            )
        if not self.entries:
            self._pool = None
        self._empty_cache()

    def _input_policy(self) -> tuple[tuple[str, ...], tuple[str, ...]]:
        # Only opt in on the declaring class. Hooks may change or consume inputs.
        model = self.transformer
        declared = vars(type(model))
        host = declared.get("_bcg_host_inputs", ())
        readonly = declared.get("_bcg_readonly_inputs", ())
        if (
            not readonly
            or "_bcg_owns_input" not in declared
            or nn.modules.module._global_forward_hooks
            or nn.modules.module._global_forward_pre_hooks
            or any(m._forward_hooks or m._forward_pre_hooks for m in model.modules())
        ):
            return (), ()
        return host, readonly

    def _capture(self, kwargs: dict[str, Any], key: tuple) -> _CaptureEntry:
        if self._pool is None:
            self._pool = self.device_module.graph_pool_handle()

        # Persistent static buffers at every tensor leaf; bake non-tensors.
        def _to_static(t: torch.Tensor) -> torch.Tensor:
            # Static buffers live on the capture device. A CPU input (e.g. a
            # scalar timestep/sigma or an index tensor built on the host)
            # would otherwise force a CPU->CUDA copy inside the captured
            # region, which is illegal; place its buffer on the device so the
            # only host->device copy happens here, before capture, and replay
            # is device-to-device.
            if t.device.type == "cpu":
                buf = torch.empty(t.shape, dtype=t.dtype, device=self.device)
            else:
                buf = torch.empty_like(t)
            buf.copy_(t)
            return buf

        host, readonly = self._input_policy()
        if not any(torch.is_tensor(kwargs.get(name)) for name in readonly):
            host = ()
        static_kwargs = {
            name: (
                value.clone()
                if name in host
                and torch.is_tensor(value)
                and value.device.type == "cpu"
                else _map_tensors(value, _to_static)
            )
            for name, value in kwargs.items()
        }
        static_leaves = _flatten_kwargs(static_kwargs)

        # Warm up on the capture stream so cuBLAS/cuDNN/Triton workspaces and
        # any lazy JIT are materialized before capture (mirrors the LLM runner
        # and torch.cuda.make_graphed_callables). The BCG flag makes the warmup
        # take the branches the capture records.
        self.device_module.synchronize()
        with (
            self.device_module.stream(self._capture_stream),
            enable_breakable_cuda_graph(),
        ):
            for _ in range(2):
                self.transformer(**static_kwargs)
        self._capture_stream.synchronize()
        self.device_module.synchronize()

        from sglang.multimodal_gen.runtime.managers.memory_managers.layerwise.manager import (
            capture_layerwise_offload,
        )
        from sglang.multimodal_gen.runtime.managers.scheduler_components.request_gc import (
            request_gc,
        )

        graph = BreakableCUDAGraph()
        with request_gc.defer():
            with capture_layerwise_offload(
                self.transformer, self._capture_stream
            ) as offload_keepalive:
                with self._tp_graph_capture():
                    with enable_breakable_cuda_graph():
                        with BreakableCUDAGraphCapture(
                            cuda_graph=graph,
                            pool=self._pool,
                            stream=self._capture_stream,
                        ):
                            output = self.transformer(**static_kwargs)
        self.device_module.synchronize()

        logger.info(
            "[Diffusion BCG] captured %d segment(s), %d tensor input(s) for "
            "signature %s",
            len(graph._segments),
            len(static_leaves),
            _signature_summary(key),
        )
        entry = _CaptureEntry(
            graph=graph,
            static_kwargs=static_kwargs,
            static_leaves=static_leaves,
            output=output,
            num_segments=len(graph._segments),
            offload_keepalive=offload_keepalive,
            readonly={
                id(static_kwargs[name]): None
                for name in readonly
                if torch.is_tensor(static_kwargs.get(name))
            },
        )
        limit_reason = self._capture_limit_reason(entry)
        if limit_reason is not None:
            self._drop_entry(entry)
            self.reset(disabled_reason=limit_reason)
            raise _CaptureRejected(
                f"{limit_reason}; disabling this BCG runner and using eager"
            )
        BaseBreakableCudaGraphRunner.num_captures += 1
        return entry


class DiffusionBreakableCudaGraphRunner(BaseBreakableCudaGraphRunner):
    """Capture/replay a diffusion DiT ``transformer`` with BCG.

    Unknown attributes proxy to the wrapped transformer, so the runner can
    stand in for the module while only intercepting ``forward`` calls.
    """

    def _should_capture_on_call(self, key) -> bool:
        return in_warmup_forward()
