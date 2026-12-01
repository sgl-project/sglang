from __future__ import annotations

import asyncio
import copy
import hashlib
import logging
import time
import uuid
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Tuple

import fastapi
import msgspec

from sglang.srt.disaggregation.mode import DisaggregationMode
from sglang.srt.lora.lora_registry import LoRARef
from sglang.srt.managers.communicator import FanOutCommunicator
from sglang.srt.managers.io_struct import (
    AddExternalCorpusReqInput,
    AddExternalCorpusReqOutput,
    AttachHiCacheStorageReqInput,
    AttachHiCacheStorageReqOutput,
    BeginWeightUpdateReqInput,
    BeginWeightUpdateReqOutput,
    ChecksumInfo,
    CheckWeightsReqInput,
    CheckWeightsReqOutput,
    ClearHiCacheReqInput,
    ClearHiCacheReqOutput,
    CloseSessionReqInput,
    DestroyWeightsUpdateGroupReqInput,
    DestroyWeightsUpdateGroupReqOutput,
    DetachHiCacheStorageReqInput,
    DetachHiCacheStorageReqOutput,
    DumperControlReqInput,
    DumperControlReqOutput,
    EndWeightUpdateReqInput,
    EndWeightUpdateReqOutput,
    ExpertDistributionReq,
    ExpertDistributionReqOutput,
    ExpertDistributionReqType,
    FlushCacheReqInput,
    FlushCacheReqOutput,
    GetHiCacheL3LayoutReq,
    GetHiCacheL3LayoutReqOutput,
    GetInternalStateReq,
    GetInternalStateReqOutput,
    GetWeightsByNameReqInput,
    GetWeightsByNameReqOutput,
    InitWeightsSendGroupForRemoteInstanceReqInput,
    InitWeightsSendGroupForRemoteInstanceReqOutput,
    InitWeightsUpdateGroupReqInput,
    InitWeightsUpdateGroupReqOutput,
    ListExternalCorporaReqInput,
    ListExternalCorporaReqOutput,
    LoadLoRAAdapterReqInput,
    LoadLoRAAdapterReqOutput,
    LoRAUpdateOutput,
    OpenSessionReqInput,
    PdRoleSwitchReqInput,
    PdRoleSwitchReqOutput,
    PluginWeightUpdateReqInput,
    PluginWeightUpdateReqOutput,
    ProfileReq,
    ProfileReqOutput,
    ProfileReqType,
    PullWeightsReqInput,
    PullWeightsReqOutput,
    RegisterLoRAAdapterReqInput,
    RegisterLoRAAdapterReqOutput,
    ReleaseMemoryOccupationReqInput,
    ReleaseMemoryOccupationReqOutput,
    ReleaseUocrDocReqInput,
    RemoveExternalCorpusReqInput,
    RemoveExternalCorpusReqOutput,
    ResumeMemoryOccupationReqInput,
    ResumeMemoryOccupationReqOutput,
    SaveShardedModelReqInput,
    SaveShardedModelReqOutput,
    ScaleElasticEPReqOutput,
    SendWeightsToRemoteInstanceReqInput,
    SendWeightsToRemoteInstanceReqOutput,
    SetInternalStateReq,
    SetInternalStateReqOutput,
    SlowDownReqInput,
    SlowDownReqOutput,
    UnloadLoRAAdapterReqInput,
    UnloadLoRAAdapterReqOutput,
    UpdateWeightsFromDistributedReqInput,
    UpdateWeightsFromDistributedReqOutput,
    UpdateWeightsFromIPCReqInput,
    UpdateWeightsFromIPCReqOutput,
    UpdateWeightsFromTensorReqInput,
    UpdateWeightsFromTensorReqOutput,
    UpdateWeightVersionReqInput,
    UpdateWeightVersionReqOutput,
)
from sglang.srt.managers.load_snapshot import LoadSnapshot
from sglang.srt.platforms import current_platform
from sglang.srt.runtime_context import (
    get_disagg,
    get_exec,
    get_lora,
    get_parallel,
    get_serving,
    get_spec,
)
from sglang.srt.utils import (
    get_bool_env_var,
    normalize_serialized_named_tensor_payloads,
)
from sglang.srt.utils.common import TypeBasedDispatcher
from sglang.srt.utils.msgspec_utils import msgspec_to_builtins

if TYPE_CHECKING:
    from sglang.srt.managers.tokenizer_manager import TokenizerManager

logger = logging.getLogger(__name__)

# Declarative spec: (attr_name_prefix, response_type[, mode])
# Each entry creates self.{prefix}_communicator and registers
# response_type -> communicator.handle_recv in the dispatch table.
_COMMUNICATOR_SPECS = [
    ("init_weights_update_group", InitWeightsUpdateGroupReqOutput),
    ("destroy_weights_update_group", DestroyWeightsUpdateGroupReqOutput),
    ("update_weights_from_distributed", UpdateWeightsFromDistributedReqOutput),
    (
        "init_weights_send_group_for_remote_instance",
        InitWeightsSendGroupForRemoteInstanceReqOutput,
    ),
    ("send_weights_to_remote_instance", SendWeightsToRemoteInstanceReqOutput),
    ("update_weights_from_tensor", UpdateWeightsFromTensorReqOutput),
    ("update_weights_from_ipc", UpdateWeightsFromIPCReqOutput),
    ("update_weight_version", UpdateWeightVersionReqOutput),
    ("get_weights_by_name", GetWeightsByNameReqOutput),
    ("release_memory_occupation", ReleaseMemoryOccupationReqOutput),
    ("resume_memory_occupation", ResumeMemoryOccupationReqOutput),
    ("check_weights", CheckWeightsReqOutput),
    ("pull_weights", PullWeightsReqOutput),
    ("save_sharded_model", SaveShardedModelReqOutput),
    ("slow_down", SlowDownReqOutput),
    ("pd_role_switch", PdRoleSwitchReqOutput),
    ("flush_cache", FlushCacheReqOutput),
    ("add_external_corpus", AddExternalCorpusReqOutput),
    ("remove_external_corpus", RemoveExternalCorpusReqOutput),
    ("list_external_corpora", ListExternalCorporaReqOutput),
    ("clear_hicache_storage", ClearHiCacheReqOutput),
    ("attach_hicache_storage", AttachHiCacheStorageReqOutput),
    ("detach_hicache_storage", DetachHiCacheStorageReqOutput),
    ("profile", ProfileReqOutput),
    ("get_internal_state", GetInternalStateReqOutput),
    ("set_internal_state", SetInternalStateReqOutput),
    ("get_hicache_l3_cache_layout", GetHiCacheL3LayoutReqOutput),
    ("expert_distribution", ExpertDistributionReqOutput),
    ("begin_weight_update", BeginWeightUpdateReqOutput),
    ("end_weight_update", EndWeightUpdateReqOutput),
    ("plugin_weight_update", PluginWeightUpdateReqOutput),
    ("update_lora_adapter", LoRAUpdateOutput),
    ("dumper_control", DumperControlReqOutput),
    ("scale_elastic_ep", ScaleElasticEPReqOutput),
]


def _merge_lora_update_results(results: List[LoRAUpdateOutput]) -> LoRAUpdateOutput:
    """Merge the per-rank replies of a LoRA load/unload fan-out into one result.

    The operation succeeded only if every rank succeeded. Reporting a partial
    failure as success would let the tokenizer-side LoRA registry drift from
    the ranks that failed, so failures win: their deduplicated error messages
    are joined, and loaded_adapters reflects the first failed rank.
    """
    failed = [r for r in results if not r.success]
    if not failed:
        return results[0]
    error_messages = list(
        dict.fromkeys(r.error_message for r in failed if r.error_message)
    )
    return LoRAUpdateOutput(
        success=False,
        error_message=" | ".join(error_messages),
        loaded_adapters=failed[0].loaded_adapters,
    )


def _save_sharded_model_unsupported_reason(
    *, quantization: Optional[str]
) -> Optional[str]:
    # A save is valid only if a fresh engine launched with the same flags and
    # --load-format sharded_state rebuilds the same per-rank weights.
    parallel = get_parallel()
    moe = get_exec().moe
    # ShardedStateLoader names files by tp_rank only, so these ranks would collide.
    if parallel.pp_size > 1:
        return "save_sharded_model does not support pipeline parallelism (pp_size > 1)."
    if parallel.dp_size > 1:
        return (
            "save_sharded_model does not support data-parallel replicas (dp_size > 1)."
        )
    # Each attention-DP leader gets the request on its own here, so the gather
    # over the full TP group would mismatch other ranks' collectives.
    if (
        parallel.attn_dp_enabled
        and parallel.enable_dp_attention_local_control_broadcast
    ):
        return (
            "save_sharded_model does not support local DP-attention control broadcast."
        )
    # The files keep the current physical expert slots, which a reload does not rebuild.
    if (
        moe.enable_eplb
        or moe.ep_num_redundant_experts > 0
        or moe.init_expert_location != "trivial"
        or moe.elastic_ep_backend is not None
    ):
        return (
            "save_sharded_model does not support non-trivial expert placement "
            "(--enable-eplb, --ep-num-redundant-experts, --init-expert-location, "
            "--elastic-ep-backend)."
        )
    # Only the resident expert slots are model parameters; the rest live in a host store.
    if moe.enable_paged_experts:
        return "save_sharded_model does not support --enable-paged-experts."
    # Loaded adapters and the draft model are not part of the saved state.
    if get_lora().enable_lora:
        return "save_sharded_model does not support LoRA (--enable-lora)."
    if get_spec().speculative_algorithm is not None:
        return "save_sharded_model does not support speculative decoding."
    # The loader re-runs process_weights_after_loading on empty parameters before
    # copying the saved ones, so value-dependent quantized state is rebuilt wrong.
    if quantization is not None:
        return f"save_sharded_model does not support quantized models (quantization={quantization})."
    return None


def _lora_load_needs_cleanup(results: List[LoRAUpdateOutput], lora_name: str) -> bool:
    # Rank replies include pre-existing adapters, not only the attempted ID.
    # Callers must exclude registered names before checking for partial loads.
    return any(
        result.success or lora_name in (result.loaded_adapters or {})
        for result in results
    )


class TokenizerControlMixin:
    """Mixin for TokenizerManager's control-plane operations (weights, cache, lora,
    profile, internal state, etc.) -- everything that talks to the scheduler via
    FanOutCommunicator, as opposed to data-plane inference requests multiplexed by rid.
    """

    def init_communicators(self: TokenizerManager):
        dispatch_pairs = []
        for spec in _COMMUNICATOR_SPECS:
            name, resp_type = spec[0], spec[1]
            mode = spec[2] if len(spec) > 2 else "queueing"
            comm = FanOutCommunicator(
                self._dispatch_to_scheduler,
                get_parallel().num_dp_ranks,
                mode,
            )
            setattr(self, f"{name}_communicator", comm)
            dispatch_pairs.append((resp_type, comm.handle_recv))
        self._result_dispatcher += TypeBasedDispatcher(dispatch_pairs)

    def update_control_communicator_fan_out(self: TokenizerManager, worker_count: int):
        primary_group_control = (
            get_parallel().attn_dp_enabled
            and not get_parallel().enable_dp_attention_local_control_broadcast
        )
        if primary_group_control:
            control_fan_out = (
                worker_count + get_parallel().tp_size - 1
            ) // get_parallel().tp_size
        else:
            control_fan_out = worker_count

        for spec in _COMMUNICATOR_SPECS:
            getattr(self, f"{spec[0]}_communicator").set_fan_out(worker_count)

        self.get_internal_state_communicator.set_fan_out(control_fan_out)

    async def add_external_corpus(
        self: TokenizerManager, obj: AddExternalCorpusReqInput
    ) -> AddExternalCorpusReqOutput:
        self.auto_create_handle_loop()
        if get_spec().speculative_algorithm != "NGRAM":
            return AddExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        truncated = False
        try:
            if not obj.corpus_id:
                import uuid

                obj.corpus_id = uuid.uuid4().hex
            if obj.file_path is not None:
                from sglang.srt.speculative.cpp_ngram.external_corpus import (
                    iter_external_corpus_chunks,
                )

                max_tokens = get_spec().speculative_ngram_external_corpus_max_tokens
                obj.token_chunks = list(
                    iter_external_corpus_chunks(
                        obj.file_path, self.tokenizer, max_tokens
                    )
                )
            elif obj.documents is not None:
                from sglang.srt.speculative.cpp_ngram.external_corpus import (
                    SEPARATOR_TOKEN,
                )

                max_tokens = get_spec().speculative_ngram_external_corpus_max_tokens
                token_chunks = []
                total_tokens = 0
                has_prev = False
                for doc in obj.documents:
                    if not doc:
                        continue
                    token_ids = list(
                        self.tokenizer.encode(doc, add_special_tokens=False)
                    )
                    if not token_ids:
                        continue
                    if has_prev:
                        token_ids = [SEPARATOR_TOKEN] + token_ids
                    if total_tokens + len(token_ids) > max_tokens:
                        truncated = True
                        break
                    token_chunks.append(token_ids)
                    total_tokens += len(token_ids)
                    has_prev = True
                obj.token_chunks = token_chunks
            else:
                return AddExternalCorpusReqOutput(
                    success=False,
                    message="Either file_path or documents must be provided.",
                )
            obj.file_path = None
            obj.documents = None
            results = await self.add_external_corpus_communicator(obj)
            all_success, all_message = FanOutCommunicator.merge_results(results)
            if truncated and all_success:
                all_message += f" (truncated: exceeded {max_tokens} token limit)"
            return AddExternalCorpusReqOutput(
                success=all_success,
                corpus_id=results[0].corpus_id if all_success else "",
                message=all_message,
                loaded_token_count=results[0].loaded_token_count if all_success else 0,
            )
        except Exception as e:
            return AddExternalCorpusReqOutput(success=False, message=str(e))

    async def remove_external_corpus(
        self: TokenizerManager, corpus_id: str
    ) -> RemoveExternalCorpusReqOutput:
        self.auto_create_handle_loop()
        if get_spec().speculative_algorithm != "NGRAM":
            return RemoveExternalCorpusReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        results = await self.remove_external_corpus_communicator(
            RemoveExternalCorpusReqInput(corpus_id=corpus_id)
        )
        all_success, all_message = FanOutCommunicator.merge_results(results)
        return RemoveExternalCorpusReqOutput(success=all_success, message=all_message)

    async def list_external_corpora(
        self: TokenizerManager,
    ) -> ListExternalCorporaReqOutput:
        self.auto_create_handle_loop()
        if get_spec().speculative_algorithm != "NGRAM":
            return ListExternalCorporaReqOutput(
                success=False,
                message="Ngram speculative decoding is not enabled.",
            )
        results = await self.list_external_corpora_communicator(
            ListExternalCorporaReqInput()
        )
        all_success, all_message = FanOutCommunicator.merge_results(results)
        # Merge corpus token counts from all DP ranks (each rank loads the same set).
        corpus_token_counts = results[0].corpus_token_counts if all_success else {}
        return ListExternalCorporaReqOutput(
            success=all_success,
            corpus_token_counts=corpus_token_counts,
            message=all_message,
        )

    async def flush_cache(
        self: TokenizerManager, timeout_s: Optional[float] = None
    ) -> FlushCacheReqOutput:
        self.auto_create_handle_loop()
        result = (
            await self.flush_cache_communicator(FlushCacheReqInput(timeout_s=timeout_s))
        )[0]
        if result.success and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        return result

    async def clear_hicache_storage(self: TokenizerManager) -> ClearHiCacheReqOutput:
        """Clear the hierarchical cache storage."""
        self.auto_create_handle_loop()
        # Delegate to the scheduler to handle HiCacheStorage clearing
        return (await self.clear_hicache_storage_communicator(ClearHiCacheReqInput()))[
            0
        ]

    async def attach_hicache_storage(
        self: TokenizerManager,
        hicache_storage_backend: str,
        hicache_storage_backend_extra_config_json: Optional[str] = None,
        hicache_storage_prefetch_policy: Optional[str] = None,
        hicache_write_policy: Optional[str] = None,
    ) -> AttachHiCacheStorageReqOutput:
        """Attach (enable) HiCache storage backend at runtime."""
        self.auto_create_handle_loop()
        results = await self.attach_hicache_storage_communicator(
            AttachHiCacheStorageReqInput(
                hicache_storage_backend=hicache_storage_backend,
                hicache_storage_backend_extra_config_json=hicache_storage_backend_extra_config_json,
                hicache_storage_prefetch_policy=hicache_storage_prefetch_policy,
                hicache_write_policy=hicache_write_policy,
            )
        )

        all_success, all_message = FanOutCommunicator.merge_results(results)
        out = AttachHiCacheStorageReqOutput(success=all_success, message=all_message)
        # TODO: partial rollback if failed
        if all_success:
            # Keep tokenizer side server_info consistent with scheduler side.
            hicache_fields = {"hicache_storage_backend": hicache_storage_backend}
            if hicache_storage_backend_extra_config_json is not None:
                hicache_fields["hicache_storage_backend_extra_config"] = (
                    hicache_storage_backend_extra_config_json
                )
            if hicache_storage_prefetch_policy is not None:
                hicache_fields["hicache_storage_prefetch_policy"] = (
                    hicache_storage_prefetch_policy
                )
            if hicache_write_policy is not None:
                hicache_fields["hicache_write_policy"] = hicache_write_policy
            self.record_config_updates("tokenizer.attach_hicache", **hicache_fields)
        return out

    async def detach_hicache_storage(
        self: TokenizerManager,
    ) -> DetachHiCacheStorageReqOutput:
        """Detach (disable) HiCache storage backend at runtime."""
        self.auto_create_handle_loop()
        results = await self.detach_hicache_storage_communicator(
            DetachHiCacheStorageReqInput()
        )

        all_success, all_message = FanOutCommunicator.merge_results(results)
        out = DetachHiCacheStorageReqOutput(success=all_success, message=all_message)
        # TODO: partial rollback if failed
        if all_success:
            self.record_config_updates(
                "tokenizer.detach_hicache",
                hicache_storage_backend=None,
                hicache_storage_backend_extra_config=None,
            )
        return out

    async def start_profile(
        self: TokenizerManager,
        req: Optional[ProfileReq] = None,
    ):
        self.auto_create_handle_loop()
        req = req or ProfileReq()
        req.req_type = ProfileReqType.START_PROFILE
        current_platform.apply_profile_request_defaults(req)
        env_with_stack: bool = get_bool_env_var("SGLANG_PROFILE_WITH_STACK", "true")
        req.with_stack = (
            False if req.with_stack is False or env_with_stack is False else True
        )
        env_record_shapes: bool = get_bool_env_var(
            "SGLANG_PROFILE_RECORD_SHAPES", "true"
        )
        req.record_shapes = (req.record_shapes is not False) and env_record_shapes
        req.profile_id = req.profile_id or str(time.time())
        return await self._execute_profile(req)

    async def stop_profile(self: TokenizerManager):
        self.auto_create_handle_loop()
        req = ProfileReq(req_type=ProfileReqType.STOP_PROFILE)
        return await self._execute_profile(req)

    async def _execute_profile(self: TokenizerManager, req: ProfileReq):
        result = (await self.profile_communicator(req))[0]
        if not result.success:
            raise RuntimeError(result.message)
        return result

    async def start_expert_distribution_record(self: TokenizerManager):
        self.auto_create_handle_loop()
        req = ExpertDistributionReq(action=ExpertDistributionReqType.START_RECORD)
        await self.expert_distribution_communicator(req)

    async def stop_expert_distribution_record(self: TokenizerManager):
        self.auto_create_handle_loop()
        req = ExpertDistributionReq(action=ExpertDistributionReqType.STOP_RECORD)
        await self.expert_distribution_communicator(req)

    async def dump_expert_distribution_record(self: TokenizerManager):
        self.auto_create_handle_loop()
        req = ExpertDistributionReq(action=ExpertDistributionReqType.DUMP_RECORD)
        await self.expert_distribution_communicator(req)

    async def init_weights_update_group(
        self: TokenizerManager,
        obj: InitWeightsUpdateGroupReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        assert get_parallel().dp_size == 1, (
            "data-parallel replicas are not supported for update weights from distributed"
        )

        results = await self.init_weights_update_group_communicator(obj)
        return FanOutCommunicator.merge_results(results)

    async def destroy_weights_update_group(
        self: TokenizerManager,
        obj: DestroyWeightsUpdateGroupReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        assert get_parallel().dp_size == 1, (
            "data-parallel replicas are not supported for destroy parameter update group"
        )

        results = await self.destroy_weights_update_group_communicator(obj)
        return FanOutCommunicator.merge_results(results)

    async def _weight_update_session_call(
        self: TokenizerManager, communicator, obj, staged: bool = False
    ) -> Tuple[bool, str]:
        results = await self._weight_update_session_replies(
            communicator, obj, staged=staged
        )
        return FanOutCommunicator.merge_results(results)

    async def _weight_update_session_replies(
        self: TokenizerManager, communicator, obj, staged: bool = False
    ) -> list:
        """Run one weight-update RPC with pause-aware locking (a paused engine
        admits no new requests). A staged session takes the reader lock
        and runs alongside generation: deferred names are not servable and base
        tensors are rejected; other sessions keep the writer lock."""
        self.auto_create_handle_loop()
        async with self.is_pause_cond:
            is_paused = self.is_pause
            # Paused requests hold reader locks until continue, so the writer lock
            # would deadlock; holding is_pause_cond keeps continue and new requests out.
            if is_paused:
                results = await communicator(obj)
        if not is_paused:
            lock = (
                self.model_update_lock.reader_lock
                if staged
                else self.model_update_lock.writer_lock
            )
            async with lock:
                results = await communicator(obj)
        return results

    def _staged_serving_state_error(self: TokenizerManager, obj) -> Optional[str]:
        # the reader lock gave up exclusivity; serving-state mutations need the writer lock
        if self._weight_update_staged_session and (
            obj.flush_cache or obj.abort_all_requests or obj.weight_version is not None
        ):
            return "a staged adapter session cannot change serving state"
        return None

    async def begin_weight_update(
        self: TokenizerManager,
        obj: BeginWeightUpdateReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        staged = not obj.sync_base and bool(self._pending_lora_publications)
        success, message = await self._weight_update_session_call(
            self.begin_weight_update_communicator, obj, staged=staged
        )
        if success:
            self._weight_update_session_open = True
            self._weight_update_staged_session = staged
            self._weight_update_pending_version = None
        return success, message

    async def end_weight_update(
        self: TokenizerManager,
        obj: EndWeightUpdateReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        pending = dict(self._pending_lora_publications)
        # fail closed: without a full manifest a lost bucket would publish an incomplete adapter
        missing = (
            set()
            if obj.abort
            else set(pending) - set(obj.expected_lora_checksums or {})
        )
        obj.abort = obj.abort or bool(missing)
        success, message = await self._weight_update_session_call(
            self.end_weight_update_communicator,
            obj,
            staged=self._weight_update_staged_session,
        )
        self._weight_update_session_open = False
        self._weight_update_staged_session = False
        if success and not obj.abort:
            self._update_weight_version_if_provided(self._weight_update_pending_version)
        self._weight_update_pending_version = None
        if obj.abort or not success:
            await self._discard_pending_publications()
        elif pending:
            await self._publish_pending_adapters()
        if missing:
            return (
                False,
                f"deferred adapters {sorted(missing)} have no checksum manifest; session aborted",
            )
        return success, message

    async def _discard_pending_publications(self: TokenizerManager) -> None:
        """Drop deferred publications after an aborted or failed session: the
        backends must forget the zeroed identities the names never served."""
        pending, self._pending_lora_publications = self._pending_lora_publications, {}
        async with self.lora_update_lock:
            for ref in pending.values():
                self.pending_lora_unloads[ref.lora_name] = ref.lora_id
                result = _merge_lora_update_results(
                    await self.update_lora_adapter_communicator(
                        UnloadLoRAAdapterReqInput(
                            lora_name=ref.lora_name, lora_id=ref.lora_id
                        )
                    )
                )
                if result.success:
                    self.pending_lora_unloads.pop(ref.lora_name)
                else:
                    logger.warning(
                        "Failed to discard unpublished LoRA adapter %r: %s",
                        ref.lora_name,
                        result.error_message,
                    )

    async def _publish_pending_adapters(self: TokenizerManager) -> None:
        """Commit deferred publications: the names become servable atomically."""
        pending, self._pending_lora_publications = self._pending_lora_publications, {}
        async with self.lora_update_lock:
            for name, ref in pending.items():
                await self.lora_registry.register(ref)
                self.lora_ref_cache[name] = ref
            try:
                await self._evict_lru_over_cap()
            except ValueError:
                # The publish is already committed; an unevictable over-cap
                # pool is a capacity problem, not a publication failure.
                logger.exception("LRU eviction after LoRA publication failed")

    async def plugin_weight_update(
        self: TokenizerManager,
        obj: PluginWeightUpdateReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> PluginWeightUpdateReqOutput:
        self.auto_create_handle_loop()
        assert get_parallel().dp_size == 1, (
            "data-parallel replicas are not supported for plugin weight updates"
        )

        if obj.abort_all_requests:
            self.abort_request(abort_all=True)

        # one reply per attention-DP leader, as for update_weights_from_distributed
        reply = PluginWeightUpdateReqOutput.merged(
            await self._weight_update_session_replies(
                self.plugin_weight_update_communicator, obj
            )
        )
        if reply.success and obj.flush_cache and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        if reply.success and obj.weight_version is not None:
            self._update_weight_version_if_provided(obj.weight_version)
        return reply

    async def update_weights_from_distributed(
        self: TokenizerManager,
        obj: UpdateWeightsFromDistributedReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        assert get_parallel().dp_size == 1, (
            "data-parallel replicas are not supported for update weights from distributed"
        )

        if error := self._staged_serving_state_error(obj):
            return False, error
        if obj.abort_all_requests:
            self.abort_request(abort_all=True)

        success, message = await self._weight_update_session_call(
            self.update_weights_from_distributed_communicator,
            obj,
            staged=self._weight_update_staged_session,
        )
        if success and obj.flush_cache and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        if success and obj.weight_version is not None:
            self._update_weight_version_if_provided(obj.weight_version)
            message += f" Weight version updated to {obj.weight_version}."

        return success, message

    async def init_weights_send_group_for_remote_instance(
        self: TokenizerManager,
        obj: InitWeightsSendGroupForRemoteInstanceReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        # TODO: support DP
        assert get_parallel().num_dp_ranks == 1, (
            "init_weights_send_group_for_remote_instance requires a single DP rank"
        )
        result = (
            await self.init_weights_send_group_for_remote_instance_communicator(obj)
        )[0]
        return result.success, result.message

    async def send_weights_to_remote_instance(
        self: TokenizerManager,
        obj: SendWeightsToRemoteInstanceReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        # TODO: support DP
        assert get_parallel().num_dp_ranks == 1, (
            "send_weights_to_remote_instance requires a single DP rank"
        )
        result = (await self.send_weights_to_remote_instance_communicator(obj))[0]
        return result.success, result.message

    async def update_weights_from_tensor(
        self: TokenizerManager,
        obj: UpdateWeightsFromTensorReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        assert get_parallel().dp_size == 1, (
            "data-parallel replicas are not supported for update weights from tensor"
        )

        if error := self._staged_serving_state_error(obj):
            return False, error
        if obj.abort_all_requests:
            self.abort_request(abort_all=True)

        obj.serialized_named_tensors = normalize_serialized_named_tensor_payloads(
            obj.serialized_named_tensors
        )

        success, message = await self._weight_update_session_call(
            self.update_weights_from_tensor_communicator,
            obj,
            staged=self._weight_update_staged_session,
        )
        if success and obj.flush_cache and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        if success and obj.weight_version is not None:
            self._update_weight_version_if_provided(obj.weight_version)
            message += f" Weight version updated to {obj.weight_version}."

        return success, message

    async def update_weights_from_ipc(
        self: TokenizerManager,
        obj: UpdateWeightsFromIPCReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        """Update weights via IPC for checkpoint-engine integration."""
        self.auto_create_handle_loop()
        try:
            # For now, we only support single data parallel instance
            assert get_parallel().dp_size == 1, (
                "data-parallel replicas are not supported for update weights from IPC"
            )
            logger.info("Starting IPC weight update")

            async with self.is_pause_cond:
                is_paused = self.is_pause
                if is_paused:
                    results = await self.update_weights_from_ipc_communicator(obj)

            if not is_paused:
                async with self.model_update_lock.writer_lock:
                    results = await self.update_weights_from_ipc_communicator(obj)
            success, message = FanOutCommunicator.merge_results(results)
        except Exception as e:
            error_msg = f"IPC weight update failed: {str(e)}"
            logger.error(error_msg)
            success, message = False, error_msg

        if success and obj.flush_cache and self.mm_processor is not None:
            self.mm_processor.clear_preprocess_cache()
        if success and obj.weight_version is not None:
            self._update_weight_version_if_provided(obj.weight_version)
            message += f" Weight version updated to {obj.weight_version}."

        return success, message

    async def _unload_lora_adapter_locked(
        self: TokenizerManager,
        obj: UnloadLoRAAdapterReqInput,
    ) -> UnloadLoRAAdapterReqOutput:
        assert self.lora_update_lock.locked(), (
            "self.lora_update_lock must be locked in order for self._unload_lora_adapter_locked() to be called"
        )

        lora_id = self.pending_lora_unloads.get(obj.lora_name)
        if lora_id is None:
            # Stop new requests from using this adapter before unloading it.
            lora_id = await self.lora_registry.unregister(obj.lora_name)
            self.pending_lora_unloads[obj.lora_name] = lora_id
        obj.lora_id = lora_id

        # Initiate the actual unloading operation at the backend processes only after all
        # ongoing requests using this LoRA adapter are finished.
        await self.lora_registry.wait_for_unload(lora_id)
        result = _merge_lora_update_results(
            await self.update_lora_adapter_communicator(obj)
        )
        if result.success:
            self.pending_lora_unloads.pop(obj.lora_name)
        return result

    async def load_lora_adapter(
        self: TokenizerManager,
        obj: LoadLoRAAdapterReqInput,
        _: Optional[fastapi.Request] = None,
    ) -> LoadLoRAAdapterReqOutput:
        self.auto_create_handle_loop()

        try:
            if not get_lora().enable_lora:
                raise ValueError(
                    "LoRA is not enabled. Please set `--enable-lora` to enable LoRA."
                )

            assert get_parallel().dp_size == 1, (
                "data-parallel replicas are not supported for dynamic lora loading"
            )
            logger.info(
                "Start load Lora adapter. Lora name=%s, path=%s",
                obj.lora_name,
                obj.lora_path,
            )

            async with self.lora_update_lock:
                if obj.lora_name in self.pending_lora_unloads:
                    raise ValueError(
                        f"LoRA adapter '{obj.lora_name}' has an incomplete unload. "
                        "Retry the unload before loading it again."
                    )

                if obj.upsert:
                    self._validate_lora_upsert_supported()
                    if obj.lora_name in self._pending_lora_publications:
                        raise ValueError(
                            f"LoRA adapter '{obj.lora_name}' is awaiting publication; "
                            "commit or abort its session before loading over it."
                        )
                # A same-name adapter keeps its lora_id under upsert; otherwise
                # the ref mints a new one.
                new_adapter, reused = await self.lora_registry.register_or_reuse(
                    LoRARef(
                        lora_name=obj.lora_name,
                        lora_path=obj.lora_path,
                        pinned=obj.pinned,
                    ),
                    upsert=obj.upsert,
                )

                # Trigger the actual loading operation at the backend processes.
                obj.lora_id = new_adapter.lora_id
                # A fresh name uses ordinary load-failure cleanup; it has no
                # readers whose weights could disagree across ranks.
                obj.upsert = reused
                if reused and get_parallel().pp_size > 1:
                    raise ValueError(
                        "LoRA path upsert is not supported with pipeline parallelism"
                    )
                rank_results = await self.update_lora_adapter_communicator(obj)
                result = _merge_lora_update_results(rank_results)
                if result.success:
                    if reused:
                        await self.lora_registry.refresh(new_adapter)
                    else:
                        await self.lora_registry.register(new_adapter)
                    self.lora_ref_cache[obj.lora_name] = new_adapter
                elif (
                    not reused
                    and obj.lora_name not in self.lora_registry.get_all_adapters()
                    and _lora_load_needs_cleanup(rank_results, obj.lora_name)
                ):
                    self.pending_lora_unloads[obj.lora_name] = new_adapter.lora_id

                for evicted in await self._evict_lru_over_cap():
                    del result.loaded_adapters[evicted]

                return result
        except ValueError as e:
            return LoadLoRAAdapterReqOutput(
                success=False,
                error_message=str(e),
            )

    async def _evict_lru_over_cap(self: TokenizerManager) -> list:
        """Unload LRU adapters until the registry is back under
        --max-loaded-loras; returns the evicted names. Caller must hold
        lora_update_lock."""
        evicted = []
        if get_lora().max_loaded_loras is None:
            return evicted
        while self.lora_registry.num_registered_loras > get_lora().max_loaded_loras:
            lru_lora_name = await self.lora_registry.lru_lora_name(exclude_pinned=True)
            if lru_lora_name is None:
                raise ValueError(
                    "Didn't find any LoRA adapters when trying to evict LRU LoRA adapter. "
                    f"LoRA registry is: {self.lora_registry._registry}"
                )

            logger.info(
                f"Unloading least recently used LoRA adapter '{lru_lora_name}' "
                f"(current number of adapters: {self.lora_registry.num_registered_loras}, "
                f"max allowed: {get_lora().max_loaded_loras})"
            )

            unload_result = await self._unload_lora_adapter_locked(
                UnloadLoRAAdapterReqInput(lora_name=lru_lora_name)
            )
            if not unload_result.success:
                raise ValueError(
                    f"Error while unloading LRU LoRA adapter '{lru_lora_name}': "
                    f"{unload_result.error_message}"
                )
            evicted.append(lru_lora_name)
        return evicted

    def _validate_lora_upsert_supported(self: TokenizerManager) -> None:
        """Upsert resolves lora_name -> lora_id through this process's registry.

        With multiple tokenizer workers each HTTP worker process holds its own
        registry, so the resolution depends on which worker the router picks:
        a worker that never served the original load would mint a fresh id and
        die on the backend duplicate check. Fail loudly instead.
        """
        if get_serving().tokenizer_worker_num > 1:
            raise ValueError(
                "LoRA upsert is not supported with tokenizer_worker_num > 1: "
                "each HTTP worker resolves lora_name against its own registry, "
                "making upsert nondeterministic across workers."
            )

    async def register_lora_adapter(
        self: TokenizerManager,
        obj: RegisterLoRAAdapterReqInput,
        _: Optional[fastapi.Request] = None,
    ) -> RegisterLoRAAdapterReqOutput:
        """Create-or-refresh an adapter's identity and config (control plane)."""
        self.auto_create_handle_loop()

        try:
            if not get_lora().enable_lora:
                raise ValueError(
                    "LoRA is not enabled. Please set `--enable-lora` to enable LoRA."
                )

            assert get_parallel().dp_size == 1, (
                "data-parallel replicas are not supported for dynamic lora loading"
            )
            if ":" in obj.lora_name:
                raise ValueError(
                    f"LoRA adapter name '{obj.lora_name}' must not contain ':': the "
                    "character separates the adapter name from the tensor key in "
                    "streamed weight updates."
                )
            async with self.lora_update_lock:
                if obj.lora_name in self.pending_lora_unloads:
                    raise ValueError(
                        f"LoRA adapter '{obj.lora_name}' has an incomplete unload. "
                        "Retry the unload before loading it again."
                    )
                self._validate_lora_upsert_supported()
                ref = LoRARef(
                    lora_name=obj.lora_name,
                    lora_path=obj.lora_path or "__stream__",
                    pinned=obj.pinned,
                    reloadable=obj.lora_path is not None,
                )
                if obj.lora_name in self._pending_lora_publications:
                    raise ValueError(
                        f"LoRA adapter '{obj.lora_name}' is awaiting publication; "
                        "commit or abort its session before registering it again."
                    )
                if obj.defer_publish:
                    if await self.lora_registry.get_lora_id(obj.lora_name) is not None:
                        raise ValueError(
                            f"defer_publish requires a fresh adapter name, but "
                            f"'{obj.lora_name}' is already registered: a published "
                            "name has readers and must not be staged over."
                        )
                    new_adapter, reused = ref, False
                else:
                    new_adapter, reused = await self.lora_registry.register_or_reuse(
                        ref, upsert=True
                    )
                # No path to reload a streamed adapter from: eviction would lose the
                # only engine-side copy, so the cap rejects new non-reloadable names
                # instead. Reloadable names resolve over-cap by LRU eviction.
                if (
                    not reused
                    and not new_adapter.reloadable
                    and get_lora().max_loaded_loras is not None
                    and self.lora_registry.num_registered_loras
                    >= get_lora().max_loaded_loras
                ):
                    raise ValueError(
                        f"Cannot register streamed LoRA adapter '{obj.lora_name}': "
                        f"{self.lora_registry.num_registered_loras} adapters already "
                        f"registered (--max-loaded-loras="
                        f"{get_lora().max_loaded_loras}). Streamed adapters are "
                        "never evicted; unload one or raise the cap."
                    )
                obj.lora_id = new_adapter.lora_id
                rank_results = await self.update_lora_adapter_communicator(obj)
                result = _merge_lora_update_results(rank_results)

                if result.success:
                    if obj.defer_publish:
                        self._pending_lora_publications[obj.lora_name] = new_adapter
                        result = msgspec.structs.replace(result, pending=True)
                    else:
                        if reused:
                            await self.lora_registry.refresh(new_adapter)
                        else:
                            await self.lora_registry.register(new_adapter)
                        self.lora_ref_cache[obj.lora_name] = new_adapter
                        for evicted in await self._evict_lru_over_cap():
                            del result.loaded_adapters[evicted]
                elif not reused and _lora_load_needs_cleanup(
                    rank_results, obj.lora_name
                ):
                    self.pending_lora_unloads[obj.lora_name] = new_adapter.lora_id
                return result
        except ValueError as e:
            return RegisterLoRAAdapterReqOutput(
                success=False,
                error_message=str(e),
            )

    async def unload_lora_adapter(
        self: TokenizerManager,
        obj: UnloadLoRAAdapterReqInput,
        _: Optional[fastapi.Request] = None,
    ) -> UnloadLoRAAdapterReqOutput:
        self.auto_create_handle_loop()

        try:
            if not get_lora().enable_lora:
                raise ValueError(
                    "LoRA is not enabled. Please set `--enable-lora` to enable LoRA."
                )

            assert obj.lora_name is not None, (
                "lora_name must be provided to unload LoRA adapter"
            )

            assert get_parallel().dp_size == 1, (
                "data-parallel replicas are not supported for dynamic lora loading"
            )
            logger.info(
                "Start unload Lora adapter. Lora name=%s",
                obj.lora_name,
            )
            if obj.lora_name in self._pending_lora_publications:
                raise ValueError(
                    f"LoRA adapter '{obj.lora_name}' is awaiting publication; "
                    "abort its weight-update session instead of unloading it."
                )

            async with self.lora_update_lock:
                result = await self._unload_lora_adapter_locked(obj)
                # Explicit unload is a DELETE: drop the reload-catalog entry too.
                # The max_loaded_loras LRU loop calls _unload_lora_adapter_locked
                # directly — an EVICT — and must keep the entry so disk-backed
                # adapters can be implicitly reloaded later.
                if result.success:
                    self.lora_ref_cache.pop(obj.lora_name, None)
                return result
        except ValueError as e:
            return UnloadLoRAAdapterReqOutput(success=False, error_message=str(e))

    async def get_weights_by_name(
        self: TokenizerManager,
        obj: GetWeightsByNameReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        results = await self.get_weights_by_name_communicator(obj)
        all_parameters = [r.parameter for r in results]
        if get_parallel().num_dp_ranks == 1:
            return all_parameters[0]
        else:
            return all_parameters

    async def release_memory_occupation(
        self: TokenizerManager,
        obj: ReleaseMemoryOccupationReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        results = await self.release_memory_occupation_communicator(obj)
        success, message = FanOutCommunicator.merge_results(results)
        if not success:
            raise RuntimeError(message)

    async def resume_memory_occupation(
        self: TokenizerManager,
        obj: ResumeMemoryOccupationReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        await self.resume_memory_occupation_communicator(obj)

    async def pull_weights(
        self: TokenizerManager,
        obj: PullWeightsReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        results = await self.pull_weights_communicator(obj)
        return FanOutCommunicator.merge_results(results)

    async def save_sharded_model(
        self: TokenizerManager,
        obj: SaveShardedModelReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str]:
        self.auto_create_handle_loop()
        if error := _save_sharded_model_unsupported_reason(
            quantization=self.model_config.quantization
        ):
            return False, error
        if obj.max_size is not None and obj.max_size <= 0:
            return False, f"max_size must be positive, got {obj.max_size}."

        async def first_reply(req: SaveShardedModelReqInput):
            # Every replying rank holds the same TP-group-wide gathered result.
            return (await self.save_sharded_model_communicator(req))[:1]

        return await self._weight_update_session_call(first_reply, obj)

    async def check_weights(
        self: TokenizerManager,
        obj: CheckWeightsReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> Tuple[bool, str, Optional[List[Dict]], Optional[str]]:
        self.auto_create_handle_loop()
        results = await self.check_weights_communicator(obj)
        success, message = FanOutCommunicator.merge_results(results)
        ranks: Optional[List[Dict]] = None
        per_engine_checksum: Optional[str] = None
        if any(r.payload is not None for r in results):
            rank_infos: List[ChecksumInfo] = []
            for r in results:
                if r.payload is not None:
                    rank_infos.extend(r.payload)
            h = hashlib.sha256()
            for info in rank_infos:
                h.update(info.per_gpu_checksum.encode())
            per_engine_checksum = h.hexdigest()
            ranks = [msgspec_to_builtins(info) for info in rank_infos]
        return success, message, ranks, per_engine_checksum

    async def slow_down(
        self: TokenizerManager,
        obj: SlowDownReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        await self.slow_down_communicator(obj)

    async def pd_role_switch(
        self: TokenizerManager,
        obj: PdRoleSwitchReqInput,
        request: Optional[fastapi.Request] = None,
    ) -> PdRoleSwitchReqOutput:
        self.auto_create_handle_loop()
        if not self.server_args.enable_pd_role_switch:
            return PdRoleSwitchReqOutput(
                success=False,
                message="--enable-pd-role-switch is not set on this server",
                old_role=get_disagg().disaggregation_mode,
                new_role=obj.new_role,
                safe_to_restore=True,
            )
        # The caller must drain ingress and serialize role-switch requests.
        # Check every DP worker before allowing any of them to tear down.
        if get_parallel().num_dp_ranks > 1:
            prepare_req = copy.copy(obj)
            prepare_req.prepare_only = True
            results = await self.pd_role_switch_communicator(prepare_req)
            if results and all(r.success for r in results) and not obj.prepare_only:
                results = await self.pd_role_switch_communicator(obj)
        else:
            results = await self.pd_role_switch_communicator(obj)
        all_success = bool(results) and all(r.success for r in results)
        safe_to_restore = bool(results) and all(r.safe_to_restore for r in results)
        if all_success and not obj.prepare_only:
            # Keep the tokenizer-manager's view of the role in sync so future
            # control ops and bootstrap routing behave consistently.
            self.record_config_updates(
                "tokenizer.pd_role_switch", disaggregation_mode=obj.new_role
            )
            self.disaggregation_mode = DisaggregationMode(obj.new_role)
            msg = "ok"
        elif all_success:
            msg = "ready"
        else:
            # Surface only the failing workers' messages.
            msg = "; ".join(r.message for r in results if not r.success)
        return PdRoleSwitchReqOutput(
            success=all_success,
            message=msg,
            old_role=results[0].old_role if results else "",
            new_role=obj.new_role,
            safe_to_restore=safe_to_restore,
        )

    async def get_internal_state(self: TokenizerManager) -> List[Dict[Any, Any]]:
        self.auto_create_handle_loop()
        req = GetInternalStateReq()
        responses: List[
            GetInternalStateReqOutput
        ] = await self.get_internal_state_communicator(req)
        # Many DP ranks
        return [res.internal_state for res in responses]

    async def get_hicache_l3_cache_layout(
        self: TokenizerManager,
    ) -> List[Dict[Any, Any]]:
        self.auto_create_handle_loop()
        req = GetHiCacheL3LayoutReq()
        responses: List[
            GetHiCacheL3LayoutReqOutput
        ] = await self.get_hicache_l3_cache_layout_communicator(req)
        return [res.layout for res in responses]

    async def set_internal_state(
        self: TokenizerManager, obj: SetInternalStateReq
    ) -> List[bool]:
        self.auto_create_handle_loop()
        responses: List[
            SetInternalStateReqOutput
        ] = await self.set_internal_state_communicator(obj)
        return [res.updated for res in responses]

    async def dumper_control(
        self: TokenizerManager, obj: DumperControlReqInput
    ) -> List[DumperControlReqOutput]:
        self.auto_create_handle_loop()
        return await self.dumper_control_communicator(obj)

    async def get_loads(
        self: TokenizerManager,
        include: Optional[List[str]] = None,
        dp_rank: Optional[int] = None,
    ) -> List[LoadSnapshot]:
        """
        Get load snapshots for /v1/loads endpoint.

        Args:
            include: List of sections to include. Options: core, memory, spec, lora, disagg, queues, all
            dp_rank: Optional filter for specific DP rank

        Returns:
            List of LoadSnapshot, one per scheduler (filtered by dp_rank if specified)
        """
        self.auto_create_handle_loop()
        if dp_rank is not None and (
            dp_rank < 0 or dp_rank >= self.elastic_worker_count
        ):
            return []

        reader = self.load_snapshot_reader
        if dp_rank is not None:
            load = reader.read(dp_rank)
            results = [load] if load is not None else []
        else:
            results = reader.read_all()

        return results

    async def open_session(
        self: TokenizerManager,
        obj: OpenSessionReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        self.auto_create_handle_loop()
        if obj.streaming:
            if not get_serving().enable_streaming_session:
                raise ValueError(
                    "Streaming sessions are disabled. "
                    "Please relaunch with --enable-streaming-session."
                )

        if obj.session_id is None:
            obj.session_id = uuid.uuid4().hex
        elif obj.session_id in self.session_futures:
            return None

        future = asyncio.Future()
        self.session_futures[obj.session_id] = future
        self._dispatch_to_scheduler(obj)

        try:
            return await future
        finally:
            self.session_futures.pop(obj.session_id, None)

    async def close_session(
        self: TokenizerManager,
        obj: CloseSessionReqInput,
        request: Optional[fastapi.Request] = None,
    ):
        await self._async_dispatch_to_scheduler(obj)

    def release_uocr_doc(self: TokenizerManager, doc_id: str) -> None:
        """Tell the scheduler to free a split document's retained window.

        Sync because it is also called from a `finally` while the handler is
        being cancelled.
        """
        self._dispatch_to_scheduler(ReleaseUocrDocReqInput(doc_id=doc_id))

    async def update_weight_version(
        self: TokenizerManager, obj: UpdateWeightVersionReqInput
    ) -> None:
        self.auto_create_handle_loop()
        await self.update_weight_version_communicator(obj)
        self._update_weight_version_if_provided(obj.new_version)

    def _update_weight_version_if_provided(
        self: TokenizerManager, weight_version: Optional[str]
    ) -> None:
        """Update weight version if provided; inside a weight-update session the
        version is held until end_weight_update commits."""
        if weight_version is None:
            return
        if self._weight_update_session_open:
            self._weight_update_pending_version = weight_version
            return
        self.record_config_updates(
            "tokenizer.weight_version", weight_version=weight_version
        )
