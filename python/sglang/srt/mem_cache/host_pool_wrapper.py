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

"""Host-mirror composition declared by the device pool that owns it.

A device pool class that mixes in :class:`HostPoolWrapperMixin` decides how its
HiCache host mirror is composed: ``build_kv_host_pool`` calls
``get_host_pool_wrapper`` with the native host pool it just built and uses the
result in its place. ``PageInterleaveKVPoolMixin`` is the in-tree user -- its
mirror is the owner-classed slot facade of ``PageInterleaveHostPool`` -- and a
vendor tier that keeps hot pages in on-device memory over host DRAM composes
the same way, without the assembler learning about it.

The wrapper must answer the whole host-pool contract, not only the transfer
calls. ``HostPoolGroup`` reads layout/page/size attributes off the anchor while
it is being built (``pool_host/group.py``), and ``destroy()`` is the only
teardown it performs -- so a wrapper that adds memory of its own has to release
it there. :func:`require_host_pool_contract` checks that surface where the
vendor wrote the wrapper, instead of leaving the first failure to an
``AttributeError`` inside pool-group construction.

This module imports nothing from sglang on purpose: device pools
(``memory_pool.py``), host assembly and out-of-tree platform plugins all depend
on it, and any sglang import here would close an import cycle through
``page_interleave_pool``, which imports ``memory_pool``.

The hook covers what ``build_kv_host_pool`` assembles -- the KV anchor, the SWA
sub-pool and the Mamba KV child. Sidecar (indexer), draft, DeepSeek-V4 paged and
unified page-envelope host pools are built elsewhere and are not composable this
way yet.
"""

from __future__ import annotations

from typing import Any, Final, Optional

# Read off the anchor as soon as HostPoolGroup is built, or by the controller
# before the first transfer. Keep in step with pool_host/group.py.
_REQUIRED_ATTRS: Final = (
    "layout",
    "page_size",
    "device",
    "size",
    "logical_size",
    "pin_memory",
    "size_per_token",
    "can_use_write_back_jit",
)
_REQUIRED_CALLS: Final = (
    "alloc",
    "free",
    "available_size",
    "clear",
    "destroy",
    "init_kv_buffer",
    "get_data_page",
    "get_dummy_flat_data_page",
    "set_from_flat_data_page",
    "backup_from_device_all_layer",
    "load_to_device_per_layer",
)


class HostPoolWrapperMixin:
    """Declare how this device pool's HiCache host mirror is composed.

    ``build_kv_host_pool`` calls ``get_host_pool_wrapper`` with the host pool it
    just built and returns the result as-is, so a pool -- not the assembler --
    owns the composition. Return ``None`` to keep the native pool for this
    instance, which lets an implementation gate on configuration.

    Buffers, kernels and slot lifecycle stay with the native pool inside the
    wrapper, and the wrapper forwards the whole host-pool contract. Memory the
    wrapper adds itself is its own to release: ``HostPoolGroup.destroy()`` calls
    the wrapper's ``destroy()`` and reaches no further.
    """

    def get_host_pool_wrapper(self, native_pool: Any) -> Optional[Any]:
        """Return the host pool to use in place of ``native_pool``, or None."""
        return None


def require_host_pool_contract(pool: Any, *, device_pool: Any) -> None:
    """Assert ``pool`` answers what the host-pool consumers read.

    A wrapper takes the native pool's place in ``HostPoolGroup`` and in the
    controller, so it has to expose the same attributes and calls. Raising here
    names the pool that composed it and what is missing.
    """
    missing = [name for name in _REQUIRED_ATTRS if not hasattr(pool, name)]
    missing += [
        name for name in _REQUIRED_CALLS if not callable(getattr(pool, name, None))
    ]
    if missing:
        raise TypeError(
            f"{type(device_pool).__name__}.get_host_pool_wrapper returned "
            f"{type(pool).__name__}, which does not answer the host-pool "
            f"contract: missing {', '.join(missing)}"
        )
