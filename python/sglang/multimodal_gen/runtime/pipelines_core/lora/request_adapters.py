# SPDX-License-Identifier: Apache-2.0
"""Which adapters requests may select, and which loaded ones may be evicted."""

from collections import OrderedDict
from collections.abc import Collection, Mapping, Sequence

from sglang.multimodal_gen.configs.sample.lora import LoRAAdapterRequest


class RequestLoRARegistry:
    """Name -> path bindings and LRU order of request-loaded adapters.

    Adapters the server loaded itself (``--lora-path``, ``/v1/set_lora``) are
    never tracked here, so they are never evicted.
    """

    def __init__(
        self,
        registered: Mapping[str, str],
        capacity: int,
        allow_unregistered_paths: bool = False,
    ) -> None:
        self._registered = dict(registered)
        # name -> path of unregistered adapters requests loaded by path
        self._learned: dict[str, str] = {}
        # request-loaded adapters, least recently used first
        self._lru: OrderedDict[str, None] = OrderedDict()
        self.capacity = capacity
        self.allow_unregistered_paths = allow_unregistered_paths

    def is_request_loaded(self, name: str) -> bool:
        return name in self._lru

    def request_loaded(self) -> list[str]:
        return list(self._lru)

    def resolve(
        self, adapter: LoRAAdapterRequest, server_paths: Mapping[str, str]
    ) -> tuple[str, str]:
        """(name, path) ``adapter`` loads as; one name never means two paths.

        Requests select adapters the server knows (``--lora-paths``, its own);
        other paths load only with ``--allow-request-lora-paths``, since loading
        one otherwise takes the admin key ``/v1/set_lora`` requires.
        """
        bindings = {**self._learned, **self._registered, **server_paths}
        known = bindings.get(adapter.name)
        if adapter.path is None:
            if known is None:
                raise ValueError(
                    f"Unknown LoRA adapter {adapter.name!r}: register it with "
                    "--lora-paths"
                )
            return adapter.name, known
        if known is not None:
            if known != adapter.path:
                raise ValueError(
                    f"LoRA adapter name {adapter.name!r} already refers to "
                    f"{known!r}; use another name for a different path"
                )
            return adapter.name, known
        for name, path in bindings.items():
            if path == adapter.path:
                return name, path
        if not self.allow_unregistered_paths:
            raise ValueError(
                f"LoRA path {adapter.path!r} is not registered: register it with "
                "--lora-paths, or start the server with --allow-request-lora-paths"
            )
        return adapter.name, adapter.path

    def record_load(self, name: str, path: str) -> None:
        if name not in self._registered:
            self._learned.setdefault(name, path)
        self._lru[name] = None
        self._lru.move_to_end(name)

    def touch(self, name: str) -> None:
        if name in self._lru:
            self._lru.move_to_end(name)

    def pin(self, names: Sequence[str]) -> None:
        """The server now owns ``names``; they are no longer evictable."""
        for name in names:
            self._lru.pop(name, None)

    def forget(self, name: str) -> None:
        self._lru.pop(name, None)

    def evictions(self, loaded: Collection[str], needed: Sequence[str]) -> list[str]:
        """Request adapters to unload so every name in ``needed`` fits."""
        excess = len(loaded) + sum(name not in loaded for name in needed)
        excess -= self.capacity
        if excess <= 0:
            return []
        evictable = [n for n in self._lru if n in loaded and n not in needed]
        victims = evictable[:excess]
        if len(victims) < excess:
            raise ValueError(
                f"Cannot load LoRA adapter(s) {[n for n in needed if n not in loaded]}: "
                f"{len(loaded)} adapter(s) are loaded (--max-loaded-loras="
                f"{self.capacity}) and only {len(victims)} can be evicted"
            )
        return victims
