"""The LoRA adapters a scheduler knows, in three parts that stay equal across
ranks in three different ways.

- Name table (name -> id, source, pinned): changed only by load and unload
  requests, which every rank applies in the same order.
- Cache (which adapters have weights on CPU): changed only by catalog steps.
  Each step is planned from the request lists and applied alike on every rank
  that shares them; under PP the first stage plans it and the later stages
  apply it at the same point of the request stream.
- In-use (which requests hold an id): read from the request lists. Under
  attention DP, where groups hold different requests, a free waits for a vote
  in which no rank holds the adapter.

An explicit unload stops new requests from naming the adapter at once; its
weights are freed by the first step in which no request holds it.
"""

from __future__ import annotations

import logging
from collections import OrderedDict
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Set, Tuple, Union
from uuid import NAMESPACE_URL, uuid5

import msgspec

from sglang.srt.lora.lora_ref import LoRARef
from sglang.srt.managers.io_struct import (
    TENSOR_LORA_PATH,
    LoadLoRAAdapterFromTensorsReqInput,
    LoadLoRAAdapterReqInput,
    LoRAUpdateOutput,
    UnloadLoRAAdapterReqInput,
)
from sglang.srt.managers.scheduler_components.request_list import ListKind
from sglang.srt.utils.log_utils import rank0_log

logger = logging.getLogger(__name__)

LoadRequest = Union[LoadLoRAAdapterReqInput, LoadLoRAAdapterFromTensorsReqInput]

# The lists whose requests are done computing: they no longer read adapter
# weights. Every other kind holds its requests' adapters.
NOT_HOLDING_KINDS = frozenset(
    {
        ListKind.PD_SENDING,
        ListKind.PD_RELEASING,
        ListKind.PD_OFFLOADING,
        ListKind.DEFERRED,
    }
)


def lora_ids_in_use(
    request_lists: Mapping[ListKind, Iterable], inflight_reqs: Iterable
) -> Set[Optional[str]]:
    """The adapter ids the live requests and the launched batches hold."""
    ids = {req.lora_id for req in inflight_reqs}
    for kind, request_list in request_lists.items():
        if kind not in NOT_HOLDING_KINDS:
            ids.update(req.lora_id for req in request_list)
    return ids


class LoRACatalogStep(msgspec.Struct, frozen=True, kw_only=True):
    """One catalog step, applied in order with the requests around it."""

    # Adapters an unload or a replacing load retired, freed now.
    free: List[str]
    # (name, id) of adapters whose CPU weights are dropped.
    evict: List[Tuple[str, str]]
    # Adapters whose weights are read back to CPU for the requests waiting.
    read_back: List[str]


class _Retiring(msgspec.Struct):
    ref: LoRARef
    # The unload request answered once the adapter is freed.
    reply_to: Optional[UnloadLoRAAdapterReqInput]


class LoRACatalog:
    def __init__(
        self,
        *,
        lora_paths: Optional[List[LoRARef]],
        max_host_loras: Optional[int],
        frees_by_vote: bool,
        load_weights: Callable[[LoadRequest], LoRAUpdateOutput],
        unload_weights: Callable[[UnloadLoRAAdapterReqInput], LoRAUpdateOutput],
        ids_in_use: Callable[[], Set[Optional[str]]],
        abort_requests: Callable[[str, str], None],
        send_output: Callable[[LoRAUpdateOutput, UnloadLoRAAdapterReqInput], None],
    ) -> None:
        self._max_host_loras = max_host_loras
        # Attention DP: this rank's request lists do not show every holder.
        self._frees_by_vote = frees_by_vote
        # Run on every rank; return the result merged across ranks.
        self._load_weights = load_weights
        self._unload_weights = unload_weights
        self._ids_in_use = ids_in_use
        self._abort_requests = abort_requests
        self._send_output = send_output

        # The name table, least recently used first. The order is read only
        # where steps are planned.
        self._table: OrderedDict[str, LoRARef] = OrderedDict()
        # Adapters no name resolves to any more, by id, freed once unheld.
        self._retiring: Dict[str, _Retiring] = {}
        # The ids whose weights are on CPU, retiring ones included.
        self._on_cpu: Set[str] = set()
        # The ids requests named since the last step: a step planned before
        # they were named must not evict them.
        self._named: Set[str] = set()
        # A request named an adapter whose weights are not on CPU.
        self._wants_read_back = False
        # The retiring ids of this rank's last vote, and those no rank held.
        self._voted: List[str] = []
        self._unheld: Set[str] = set()

        for ref in lora_paths or ():
            self._table[ref.lora_name] = ref
            self._on_cpu.add(ref.lora_id)

    def adapters(self) -> Dict[str, LoRARef]:
        """The adapters a request may name: what /v1/models lists."""
        return dict(self._table)

    def is_on_cpu(self, lora_id: Optional[str]) -> bool:
        return lora_id is None or lora_id in self._on_cpu

    def resolve(self, lora_name: str) -> Tuple[Optional[str], Optional[str]]:
        """The id a request naming `lora_name` runs with, or the error that
        rejects it. Its request waits in the queue until the weights are on
        CPU."""
        ref = self._table.get(lora_name)
        if ref is None:
            return None, (
                f"LoRA adapter {lora_name} is not loaded. "
                f"Loaded adapters: {list(self._table)}."
            )
        self._named.add(ref.lora_id)
        if ref.lora_id not in self._on_cpu:
            self._wants_read_back = True
        return ref.lora_id, None

    def load(self, req: LoadRequest) -> LoRAUpdateOutput:
        """Load the weights on every rank and add the name. A loaded name is
        refused; an evicted one is replaced, and requests waiting on the old
        copy still run on it."""
        old = self._table.get(req.lora_name)
        if old is not None and old.lora_id in self._on_cpu:
            return LoRAUpdateOutput(
                success=False,
                error_message=(
                    f"Failed to load LoRA adapter {req.lora_name} because it is "
                    "already loaded"
                ),
            )
        result = self._load_weights(req)
        if not result.success:
            # Some rank may hold a partial copy.
            self._drop(req.to_ref())
            return result
        if old is not None:
            del self._table[old.lora_name]
            self._retiring[old.lora_id] = _Retiring(ref=old, reply_to=None)
        self._table[req.lora_name] = req.to_ref()
        self._on_cpu.add(req.lora_id)
        return self._with_loaded_adapters(result)

    def unload(self, req: UnloadLoRAAdapterReqInput) -> Optional[LoRAUpdateOutput]:
        """Remove the name now; the adapter is freed, and the request answered,
        once no request holds it. Returns the reply if it is refused."""
        ref = self._table.pop(req.lora_name, None)
        if ref is None:
            return LoRAUpdateOutput(
                success=False,
                error_message=(
                    f"LoRA with name {req.lora_name} does not exist. "
                    f"Loaded LoRAs: {list(self._table)}"
                ),
            )
        self._retiring[ref.lora_id] = _Retiring(ref=ref, reply_to=req)
        return None

    def vote(self) -> bool:
        """This rank's attention-DP vote: it holds an adapter waiting to be
        freed. Every rank votes on the same retiring adapters."""
        self._voted = list(self._retiring)
        if not self._voted:
            return False
        in_use = self._ids_in_use()
        return any(lora_id in in_use for lora_id in self._voted)

    def take_vote(self, held_anywhere: bool) -> None:
        self._unheld = set() if held_anywhere else set(self._voted)

    def step(self) -> None:
        """Plan a step and apply it here: for ranks that share one stream."""
        step = self.plan_step()
        if step is not None:
            self.apply_step(step)

    def plan_step(self) -> Optional[LoRACatalogStep]:
        """The frees, evictions and read-backs the request lists call for now,
        or None if there are none."""
        if not (self._retiring or self._wants_read_back or self._over_cap()):
            return None
        in_use = self._ids_in_use()
        if self._frees_by_vote:
            free = [lora_id for lora_id in self._retiring if lora_id in self._unheld]
            self._unheld = set()
        else:
            free = [lora_id for lora_id in self._retiring if lora_id not in in_use]

        # LRU by step: the adapters held now become the most recently used.
        for name in [n for n, ref in self._table.items() if ref.lora_id in in_use]:
            self._table.move_to_end(name)
        wanted = [
            ref
            for ref in (
                *(r.ref for r in self._retiring.values()),
                *self._table.values(),
            )
            if ref.lora_id in in_use and ref.lora_id not in self._on_cpu
        ]
        self._wants_read_back = bool(wanted)
        read_back = [ref for ref in wanted if ref.lora_id in self._retiring]
        named = [ref for ref in wanted if ref.lora_id not in self._retiring]
        evict = []
        if self._max_host_loras is None:
            read_back += named
        else:
            victims = [
                ref
                for ref in self._table.values()
                if ref.lora_id in self._on_cpu
                and not ref.pinned
                and ref.lora_id not in in_use
            ]
            room = self._max_host_loras - self._num_cached()
            evict = victims[: max(0, len(named) - room)]
            read_back += named[: max(0, room + len(evict))]

        if not (free or evict or read_back):
            return None
        return LoRACatalogStep(
            free=free,
            evict=[(ref.lora_name, ref.lora_id) for ref in evict],
            read_back=[ref.lora_id for ref in read_back],
        )

    def apply_step(self, step: LoRACatalogStep) -> None:
        """Apply a step planned on this rank or, under PP, on the first stage.
        Every check reads state all ranks share, so a step held behind a pause
        or planned twice changes nothing more."""
        for lora_id in step.free:
            retiring = self._retiring.pop(lora_id, None)
            if retiring is not None:
                self._free(retiring)
        for lora_name, lora_id in step.evict:
            ref = self._table.get(lora_name)
            if (
                ref is not None
                and ref.lora_id == lora_id
                and lora_id in self._on_cpu
                and lora_id not in self._named
            ):
                self._evict(ref)
        for lora_id in step.read_back:
            ref = self._ref_of(lora_id)
            if ref is not None and lora_id not in self._on_cpu and self._has_room(ref):
                self._read_back(ref)
        self._named.clear()

    def _over_cap(self) -> bool:
        return (
            self._max_host_loras is not None
            and self._num_cached() > self._max_host_loras
        )

    def _num_cached(self) -> int:
        """The named adapters on CPU: what --max-host-loras caps."""
        return sum(ref.lora_id in self._on_cpu for ref in self._table.values())

    def _has_room(self, ref: LoRARef) -> bool:
        return (
            ref.lora_id in self._retiring
            or self._max_host_loras is None
            or self._num_cached() < self._max_host_loras
        )

    def _ref_of(self, lora_id: str) -> Optional[LoRARef]:
        retiring = self._retiring.get(lora_id)
        if retiring is not None:
            return retiring.ref
        return next((r for r in self._table.values() if r.lora_id == lora_id), None)

    def _free(self, retiring: _Retiring) -> None:
        result = LoRAUpdateOutput(success=True)
        if retiring.ref.lora_id in self._on_cpu:
            result = self._drop(retiring.ref)
        if retiring.reply_to is not None:
            self._send_output(self._with_loaded_adapters(result), retiring.reply_to)

    def _evict(self, ref: LoRARef) -> None:
        rank0_log(
            f"Evicting least recently used LoRA adapter '{ref.lora_name}' from CPU "
            f"(max allowed: {self._max_host_loras})"
        )
        self._drop(ref)
        if ref.lora_path == TENSOR_LORA_PATH:
            # Nothing to read it back from.
            del self._table[ref.lora_name]
            return
        # A new id: the prefix cache of the dropped copy must not serve the
        # weights read back later.
        self._table[ref.lora_name] = msgspec.structs.replace(
            ref, lora_id=uuid5(NAMESPACE_URL, ref.lora_id).hex
        )

    def _read_back(self, ref: LoRARef) -> None:
        rank0_log(f"Loading evicted LoRA adapter '{ref.lora_name}' back to CPU")
        result = self._load_weights(
            LoadLoRAAdapterReqInput(
                lora_name=ref.lora_name,
                lora_path=ref.lora_path,
                pinned=bool(ref.pinned),
                lora_id=ref.lora_id,
            )
        )
        if result.success:
            self._on_cpu.add(ref.lora_id)
            return
        self._drop(ref)
        self._abort_requests(
            ref.lora_id,
            f"Failed to load LoRA adapter {ref.lora_name} back to CPU: "
            f"{result.error_message}",
        )

    def _drop(self, ref: LoRARef) -> LoRAUpdateOutput:
        """Drop the adapter's weights on every rank; a rank without them has
        nothing to do."""
        result = self._unload_weights(
            UnloadLoRAAdapterReqInput(lora_name=ref.lora_name, lora_id=ref.lora_id)
        )
        self._on_cpu.discard(ref.lora_id)
        if not result.success:
            logger.error(
                f"Failed to free LoRA adapter '{ref.lora_name}': {result.error_message}"
            )
        return result

    def _with_loaded_adapters(self, result: LoRAUpdateOutput) -> LoRAUpdateOutput:
        """A successful reply lists the named adapters on CPU."""
        if result.success:
            result.loaded_adapters = {
                ref.lora_name: ref.lora_path
                for ref in self._table.values()
                if ref.lora_id in self._on_cpu
            }
        return result
