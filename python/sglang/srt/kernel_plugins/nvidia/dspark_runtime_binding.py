"""Whole-round DSpark binding and graph ownership for a megakernel runtime."""

from __future__ import annotations

import logging
import pkgutil
from collections.abc import Callable, Hashable, Mapping
from functools import wraps
from typing import TYPE_CHECKING, Any, ClassVar, Optional, Protocol

import msgspec
import torch

from sglang.kernels.plugin_kernels.nvidia.spec import FLAG, SupportsDSparkRuntime
from sglang.srt.kernel_plugins.nvidia.binding import (
    built_megakernel,
    megakernel_agree,
    megakernel_enabled,
)
from sglang.srt.managers.overlap_utils import FutureRelayBuffers
from sglang.srt.model_executor.forward_mode import ForwardMode
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.speculative.dspark_components.dspark_worker_v2 import DSparkWorkerV2

logger = logging.getLogger(__name__)


ADMISSION_FEATURES = frozenset(
    {
        "mixed_sampling",
        "truncation",
        "logits_processing",
        "grammar",
        "seeded",
        "logprobs",
        "sampling_masks",
        "coordination",
    }
)


class DSparkAdmission(msgspec.Struct, frozen=True):
    """Rank-agreed build capabilities; only scheduler facts decide each round."""

    batch_sizes: frozenset[int] = frozenset()
    sampled_batch_sizes: frozenset[int] = frozenset()
    features: frozenset[str] = frozenset()
    require_cuda_graph: bool = False

    def admits(self, batch: ScheduleBatch, *, coordinated: bool = False) -> bool:
        if batch.forward_mode != ForwardMode.DECODE:
            return False
        facts = batch.sampling_info.facts
        sizes = self.batch_sizes if facts.all_greedy else self.sampled_batch_sizes
        if batch.batch_size() not in sizes:
            return False
        if self.require_cuda_graph and not batch.can_run_decode_cuda_graph:
            return False
        needed = (
            ("mixed_sampling", facts.any_greedy and not facts.all_greedy),
            ("truncation", facts.truncates and not facts.all_greedy),
            ("logits_processing", facts.edits_logits),
            ("grammar", batch.has_grammar),
            ("seeded", facts.seeded),
            ("logprobs", batch.return_logprob),
            (
                "sampling_masks",
                batch.sampling_info.sampling_mask_batch_indices is not None,
            ),
            ("coordination", coordinated),
        )
        return all(not active or name in self.features for name, active in needed)


class GraphKey(msgspec.Struct, frozen=True):
    runner: int
    role: str
    key: Hashable
    variant: str = ""


class GraphMetadataView(msgspec.Struct, frozen=True):
    buffer_registry: Any
    buffers: Any
    capture_bs: tuple[int, ...]
    captured_req_width: int
    raw_bs: int
    padded_bs: int
    attention_variant: Optional[str]
    glue_key: Hashable
    build_replay_view: Callable[[], Any]
    prepare_metadata: Callable[[], None]
    record_metadata_done: Callable[[], None]


class GraphMetadataPhase(msgspec.Struct, frozen=True):
    key: GraphKey
    backend: Any
    forward_batch: Any
    install_metadata: Callable[..., None]
    runner: Optional[GraphMetadataView] = None


class GraphReplayPreparation(msgspec.Struct, frozen=True):
    skip_slots: frozenset[str] = frozenset()
    metadata_ready: bool = False
    early_staged: bool = False
    prepare_metadata: Optional[Callable[[], None]] = None


class GraphMetadataPhaseAdapter:
    """Whole metadata phases; the default preserves the runner's stock work."""

    def capture(self, phase: GraphMetadataPhase, stock: Callable[[], Any]) -> Any:
        return stock()

    def record(self, phase: GraphMetadataPhase, stock: Callable[[], Any]) -> Any:
        return stock()

    def post_warmup(self, phase: GraphMetadataPhase, stock: Callable[[], Any]) -> Any:
        return stock()

    def replay_prepare(
        self, phase: GraphMetadataPhase, stock: Callable[[], Any]
    ) -> Any:
        return stock()

    def reset(self) -> None:
        pass


class GraphOwner(msgspec.Struct, frozen=True):
    name: str
    tail: Optional[Callable]
    metadata: GraphMetadataPhaseAdapter


def _hidden_identity(hidden: Any) -> Any:
    if isinstance(hidden, torch.Tensor):
        return (
            hidden.device,
            hidden.dtype,
            hidden.data_ptr(),
            tuple(hidden.shape),
            tuple(hidden.stride()),
        )
    return id(hidden)


class GraphOwnerRegistry:
    """One immutable tail/metadata pair per graph, with a per-round commit ledger."""

    def __init__(
        self,
        before_effect: Optional[Callable[[], None]] = None,
        *,
        agree: Optional[Callable[..., None]] = None,
    ) -> None:
        self.active_owner = "stock"
        self._before_effect = before_effect
        self._agree = agree
        self._owners: dict[GraphKey, GraphOwner] = {}
        self._selected: set[GraphKey] = set()
        self._hidden: dict[GraphKey, Any] = {}
        self._replayed: set[GraphKey] = set()
        self._committed: set[GraphKey] = set()
        self._stock_tails: dict[str, Callable] = {}
        self._factories: dict[str, Callable[[GraphKey], Optional[GraphOwner]]] = {}
        self._private_inputs: dict[str, frozenset[str]] = {}
        self._input_roles: set[str] = set()

    def reserve_inputs(self, role: str, slots: frozenset[str]) -> None:
        if role in self._input_roles:
            raise RuntimeError("DSpark graph input sharing is already fixed")
        self._private_inputs[role] = self._private_inputs.get(role, frozenset()) | slots

    def private_input_slots(self, role: str) -> frozenset[str]:
        slots = self._private_inputs.get(role, frozenset())
        if role not in self._input_roles and self._agree is not None:
            self._agree((role, sorted(slots)), what="DSPARK private graph inputs")
        self._input_roles.add(role)
        return slots

    def set_owner_factory(
        self, role: str, factory: Callable[[GraphKey], Optional[GraphOwner]]
    ) -> None:
        if role in self._factories or any(key.role == role for key in self._selected):
            raise RuntimeError(f"DSpark graph owner factory already fixed for {role!r}")
        self._factories[role] = factory

    def set_stock_tail(self, role: str, tail: Callable) -> None:
        self._stock_tails[role] = tail

    def stock_tail(self, role: str) -> Optional[Callable]:
        return self._stock_tails.get(role)

    def register(self, key: GraphKey, owner: GraphOwner) -> None:
        if key in self._owners:
            raise RuntimeError(f"DSpark graph owner already registered for {key}")
        if not isinstance(owner, GraphOwner):
            raise TypeError("DSpark graph owner must be a GraphOwner")
        if owner.tail is not None and not callable(owner.tail):
            raise TypeError("DSpark graph tail must be callable")
        if not isinstance(owner.metadata, GraphMetadataPhaseAdapter):
            raise TypeError("DSpark graph metadata must be a GraphMetadataPhaseAdapter")
        self._owners[key] = owner

    def select(
        self,
        key: GraphKey,
        *,
        stock_tail: Optional[Callable] = None,
        stock_metadata: Optional[GraphMetadataPhaseAdapter] = None,
    ) -> GraphOwner:
        if key not in self._owners:
            factory = self._factories.get(key.role)
            owner = factory(key) if factory is not None else None
            self.register(
                key,
                owner
                if owner is not None
                else GraphOwner(
                    "stock",
                    stock_tail if stock_tail is not None else self.stock_tail(key.role),
                    stock_metadata or GraphMetadataPhaseAdapter(),
                ),
            )
        if key not in self._selected and self._agree is not None:
            self._agree(
                (key.role, key.key, key.variant, self._owners[key].name),
                what="DSPARK graph owner",
            )
        self._selected.add(key)
        return self._owners[key]

    def captured(self, key: GraphKey, hidden: Any) -> None:
        if key not in self._selected:
            raise RuntimeError("DSpark graph capture requires an owner selection")
        if self._owners[key].name != "stock" and hidden is None:
            raise RuntimeError("DSpark plugin capture requires stable hidden output")
        identity = _hidden_identity(hidden)
        if key in self._hidden and self._hidden[key] != identity:
            raise RuntimeError("DSpark captured graph hidden identity changed")
        self._hidden[key] = identity

    def can_replay(self, key: GraphKey, *, owner: Optional[str] = None) -> bool:
        expected = self.active_owner if owner is None else owner
        return key in self._hidden and self._owners[key].name == expected

    def validate_replay(
        self, key: GraphKey, hidden: Any, *, owner: Optional[str] = None
    ) -> GraphOwner:
        if not self.can_replay(key, owner=owner):
            raise RuntimeError("DSpark replay graph key or owner does not match")
        if self._hidden[key] != _hidden_identity(hidden):
            raise RuntimeError("DSpark replay hidden identity does not match capture")
        if self._owners[key].name != "stock":
            if key in self._replayed:
                raise RuntimeError("DSpark plugin graph already replayed in this round")
            if self._before_effect is not None:
                self._before_effect()
        return self._owners[key]

    def replay(
        self, key: GraphKey, hidden: Any, *, owner: Optional[str] = None
    ) -> GraphOwner:
        selected = self.validate_replay(key, hidden, owner=owner)
        self._replayed.add(key)
        return selected

    def commit(self, key: GraphKey, hidden: Any, callback: Callable[[], Any]) -> Any:
        if key not in self._replayed:
            raise RuntimeError("DSpark commit requires a matching graph replay")
        if self._hidden[key] != _hidden_identity(hidden):
            raise RuntimeError("DSpark commit hidden identity does not match capture")
        if key in self._committed:
            raise RuntimeError("DSpark graph commit already happened in this round")
        self._committed.add(key)
        return callback()

    def begin_round(self) -> None:
        self.active_owner = "stock"
        self._replayed.clear()
        self._committed.clear()

    def reset(self) -> None:
        adapters = {
            id(owner.metadata): owner.metadata for owner in self._owners.values()
        }
        for adapter in adapters.values():
            adapter.reset()
        self.begin_round()


class DSparkRuntime(Protocol):
    bindings: ClassVar[frozenset[str]]
    guards: ClassVar[Mapping[str, Any]]
    admission: DSparkAdmission
    before_draft_forward: Optional[Callable]

    def __init__(self, binding: DSparkBinding, built: Any) -> None: ...

    def capture_draft_graphs(
        self, capture_stock: Callable[..., None], *, capture_decode_cuda_graph: bool
    ) -> None: ...

    def decode_round(
        self,
        batch: ScheduleBatch,
        *,
        on_publish: Optional[Callable[..., None]],
        grammar_barrier: Optional[Callable[[], Any]],
        coordination_plan: Any = None,
    ) -> Optional[GenerationBatchResult]:
        """An admitted round must start explicitly and return its completed result."""

    def finish_previous_round(self) -> None:
        """Join owned writes on the caller's stream before KV reuse or a new round."""
        ...

    def reset_cache(self) -> None: ...


class WorkerMember(msgspec.Struct, frozen=True):
    attr: Optional[str]
    type: Any


BINDINGS: dict[str, WorkerMember] = {
    "device": WorkerMember("device", (str, torch.device)),
    "gamma": WorkerMember("gamma", int),
    "verify_num_draft_tokens": WorkerMember("verify_num_draft_tokens", int),
    "query_token_num": WorkerMember("query_token_num", int),
    "mask_token_id": WorkerMember("_mask_token_id", int),
    "draft_parallel_layout": WorkerMember("draft_parallel_layout", object),
    "draft_block_spec_info": WorkerMember("_draft_block_spec_info", object),
    "random_seed": WorkerMember("_target_worker.random_seed", int),
    "simulated_correct_len": WorkerMember(
        "_simulated_correct_len", (torch.Tensor, type(None))
    ),
    "simulated_acc_len_rng": WorkerMember(
        "_verify_executor._simulated_acc_len_rng", (torch.Generator, type(None))
    ),
    "target_worker": WorkerMember("_target_worker", object),
    "target_model_runner": WorkerMember("model_runner", object),
    "draft_model_runner": WorkerMember("draft_model_runner", object),
    "draft_model": WorkerMember("draft_model", torch.nn.Module),
    "kv_injector": WorkerMember("_kv_injector", object),
    "tp_sync": WorkerMember("_tp_sync", object),
    "draft_context": WorkerMember("_draft_context", Callable),
    "propose": WorkerMember("_proposer.propose", Callable),
    "draft_block_ids_view": WorkerMember("_proposer.draft_block_ids_view", Callable),
    "draft_sampler": WorkerMember("_draft_sampler", object),
    "run_target_non_compact": WorkerMember(
        "_verify_executor.run_non_compact", Callable
    ),
    "run_target_compact": WorkerMember("_verify_executor.run_compact", Callable),
    "accept_and_finalize": WorkerMember(
        "_verify_executor.accept_and_finalize", Callable
    ),
    "commit_hidden": WorkerMember("_verify_executor.commit_hidden", Callable),
    "commit_target_mamba_states": WorkerMember(
        "_commit_target_mamba_states_after_verify", Callable
    ),
    "verify_planner": WorkerMember("_verify_planner", object),
    "observers": WorkerMember("_observers", object),
    "observe_acceptance": WorkerMember("_observe_acceptance", Callable),
    "need_mamba_verify_commit": WorkerMember("_need_mamba_verify_commit", bool),
    "graph_owners": WorkerMember(None, GraphOwnerRegistry),
    "relay_lease": WorkerMember(None, Callable),
    "publish_acceptance": WorkerMember(None, Callable),
}

GUARDS: dict[str, Callable[[DSparkWorkerV2], Any]] = {}


class DSparkBinding:
    """Declared worker reads and admission before an effectful whole round."""

    def __init__(self, worker: DSparkWorkerV2, names: frozenset[str]) -> None:
        if unknown := sorted(names - BINDINGS.keys()):
            raise RuntimeError(f"{FLAG}: the DSPARK binding has no name {unknown}")
        self._worker = worker
        self._names = names
        self.graph_owners = GraphOwnerRegistry(
            self._require_started, agree=megakernel_agree
        )
        self._in_round = False
        self._started = False
        self.future_relay: Optional[FutureRelayBuffers] = None

    def pull(self, name: str) -> Any:
        if name not in self._names:
            raise KeyError(f"the DSPARK runtime pulls {name!r} without declaring it")
        member = BINDINGS[name]
        if member.attr is None:
            value = {
                "graph_owners": self.graph_owners,
                "relay_lease": self._lease_relay,
                "publish_acceptance": self._publish_acceptance,
            }[name]
        else:
            first, *rest = member.attr.split(".")
            value = object.__getattribute__(self._worker, first)
            for attr in rest:
                value = getattr(value, attr)
        if not isinstance(value, member.type):
            raise TypeError(
                f"DSPARK binding {name!r} is {type(value).__name__}, not {member.type}"
            )
        if (
            member.attr is not None
            and member.type is Callable
            and name != "draft_context"
        ):

            @wraps(value)
            def phase(*args, **kwargs):
                self._require_started()
                return value(*args, **kwargs)

            return phase
        return value

    def _lease_relay(self) -> FutureRelayBuffers:
        if self._in_round or self.graph_owners._selected:
            raise RuntimeError("DSpark relay must be leased before graph capture")
        if self.future_relay is None:
            self.future_relay = FutureRelayBuffers(
                req_pool_size=self._worker.model_runner.req_to_token_pool.req_to_token.shape[
                    0
                ],
                device=self._worker.device,
            )
        return self.future_relay

    def _publish_acceptance(
        self,
        new_seq_lens,
        *,
        on_publish,
        bonus_tokens=None,
        confidence=None,
        relayed: bool = False,
    ) -> None:
        self._require_started()
        relay = self.future_relay
        if relayed:
            if relay is None or not relay.adopted:
                raise RuntimeError("DSpark publication requires an adopted relay lease")
        if relay is not None:
            relay.published_seq_lens = new_seq_lens if relayed else None
            relay.published_bonus = bonus_tokens if relayed else None
        if on_publish is not None:
            if confidence is None:
                on_publish(new_seq_lens)
            else:
                on_publish(new_seq_lens, confidence=confidence)

    def _clear_publication(self) -> None:
        if self.future_relay is not None:
            self.future_relay.published_seq_lens = None
            self.future_relay.published_bonus = None

    def start_round(self) -> None:
        """Start an already admitted round without a collective or device readback."""
        if not self._in_round:
            raise RuntimeError("DSpark round effects require decode_round dispatch")
        self._started = True
        self.graph_owners.active_owner = "plugin"

    def _require_started(self) -> None:
        if not self._in_round or not self._started:
            raise RuntimeError(
                "DSpark round effects require explicit start_round admission"
            )


class DSparkDispatch:
    """Host lifecycle and decline contract around the plugin's whole phases."""

    def __init__(self, runtime: DSparkRuntime, binding: DSparkBinding) -> None:
        self.runtime = runtime
        self.binding = binding
        self.graph_owners = binding.graph_owners
        self.before_draft_forward = getattr(runtime, "before_draft_forward", None)
        admission = getattr(runtime, "admission", DSparkAdmission())
        if not isinstance(admission, DSparkAdmission):
            raise TypeError("DSpark admission must be a DSparkAdmission")
        self.admission = msgspec.convert(
            msgspec.structs.asdict(admission), type=DSparkAdmission
        )
        if unknown := self.admission.features - ADMISSION_FEATURES:
            raise ValueError(f"Unknown DSpark admission features: {sorted(unknown)}")
        self._decline_logged = False

    def capture_draft_graphs(
        self, capture_stock: Callable[..., None], *, capture_decode_cuda_graph: bool
    ) -> None:
        self.runtime.capture_draft_graphs(
            capture_stock, capture_decode_cuda_graph=capture_decode_cuda_graph
        )

    def decode_round(
        self,
        batch: ScheduleBatch,
        *,
        on_publish: Optional[Callable[..., None]] = None,
        grammar_barrier: Optional[Callable[[], Any]] = None,
        coordination_plan: Any = None,
    ) -> Optional[GenerationBatchResult]:
        self.graph_owners.begin_round()
        self.binding._clear_publication()
        if not self.admission.admits(batch, coordinated=coordination_plan is not None):
            if not self._decline_logged and get_parallel().tp_rank == 0:
                logger.info("%s: DSpark runtime declined; the round runs stock", FLAG)
                self._decline_logged = True
            return None
        self.binding._in_round = True
        self.binding._started = False
        try:
            result = self.runtime.decode_round(
                batch,
                on_publish=on_publish,
                grammar_barrier=grammar_barrier,
                coordination_plan=coordination_plan,
            )
            if result is None:
                raise RuntimeError("DSPARK runtime declined an admitted round")
            elif not self.binding._started:
                raise RuntimeError("DSPARK runtime returned a round without admission")
            return result
        finally:
            self.binding._in_round = False
            self.graph_owners.active_owner = "stock"

    def finish_previous_round(self) -> None:
        self.runtime.finish_previous_round()

    def reset_cache(self) -> None:
        self.finish_previous_round()
        self.runtime.reset_cache()
        self.graph_owners.reset()
        self.binding._clear_publication()


def bind_dspark_runtime(
    worker: DSparkWorkerV2, target_model: torch.nn.Module
) -> Optional[DSparkDispatch]:
    if not megakernel_enabled():
        return None
    built = built_megakernel(target_model)
    offers = isinstance(built, SupportsDSparkRuntime)
    path = built.dspark_runtime if offers else ""
    megakernel_agree(path, what="DSPARK runtime")
    if built is not None and not offers and get_parallel().tp_rank == 0:
        logger.warning(
            "%s: the megakernel offers no DSpark runtime; phases run stock", FLAG
        )
    if not path:
        return None
    megakernel_agree(get_parallel().attn_dp_enabled, what="DSPARK attention DP")
    if get_parallel().attn_dp_enabled:
        return None
    runtime_cls = pkgutil.resolve_name(path)
    binding = DSparkBinding(worker, frozenset(runtime_cls.bindings))
    if unknown := sorted(runtime_cls.guards.keys() - GUARDS.keys()):
        raise RuntimeError(f"{FLAG}: the DSPARK guard has no key {unknown}")
    actual = {key: GUARDS[key](worker) for key in runtime_cls.guards}
    megakernel_agree(list(actual.items()), what="DSPARK guard values")
    if actual != dict(runtime_cls.guards):
        return None
    dispatch = DSparkDispatch(runtime_cls(binding, built), binding)
    megakernel_agree(dispatch.admission, what="DSPARK admission")
    return dispatch
