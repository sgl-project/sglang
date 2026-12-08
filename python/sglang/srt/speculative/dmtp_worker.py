"""DMTP extension of the upstream DFlash verifier and commit pipeline."""

import json
import logging
import os
import time
from copy import deepcopy
from pathlib import Path

import torch

from sglang.srt.runtime_context import get_exec, get_parallel, get_schedule
from sglang.srt.speculative.dflash_worker_v2 import DFlashWorkerV2
from sglang.srt.speculative.dmtp_runtime import scoped_config, validate_recipe

logger = logging.getLogger(__name__)


class GraphPhaseProfiler:
    def __init__(self, owner, directory):
        self.path = Path(directory) / f"rank{get_parallel().tp_rank}.jsonl"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.pending = []
        self.current = None
        self.serial = 0
        self._wrap(
            owner.target_worker,
            "forward_batch_generation",
            lambda args, kwargs: (
                "target_verify" if kwargs.get("is_verify") else "target_prefill"
            ),
        )
        self._wrap(owner.draft_model_runner, "forward", "dflash_draft")
        controller = owner._mtp_first
        self._wrap(controller, "t1", "t1_prepare")
        self._wrap(controller, "proposal", "df_proposal")
        self._wrap(controller.native.bridge, "commit", "native_commit_total")
        self._wrap(
            controller.native.worker.model_runner, "forward", "native_mtp_forward"
        )
        self._wrap(
            owner,
            "_append_target_hidden_to_draft_kv_by_loc",
            "dflash_kv_append",
        )

    def _wrap(self, owner, name, label):
        original = getattr(owner, name)

        def wrapped(*args, **kwargs):
            phase = label(args, kwargs) if callable(label) else label
            return self.invoke(phase, original, args, kwargs)

        setattr(owner, name, wrapped)

    def invoke(self, label, original, args, kwargs):
        stream = torch.npu.current_stream()
        start = torch.npu.Event(enable_timing=True)
        end = torch.npu.Event(enable_timing=True)
        wall = time.perf_counter()
        start.record(stream)
        try:
            return original(*args, **kwargs)
        finally:
            end.record(stream)
            if self.current is not None:
                self.current["events"].append(
                    {
                        "label": label,
                        "start": start,
                        "end": end,
                        "cpu_ms": (time.perf_counter() - wall) * 1000,
                    }
                )

    def start_round(self, mode, forward_mode, batch_size):
        self.flush()
        self.serial += 1
        self.current = {
            "serial": self.serial,
            "mode": mode,
            "forward_mode": forward_mode,
            "batch_size": batch_size,
            "events": [],
        }
        stream = torch.npu.current_stream()
        self.round_start = torch.npu.Event(enable_timing=True)
        self.round_wall = time.perf_counter()
        self.round_start.record(stream)

    def finish_round(self):
        end = torch.npu.Event(enable_timing=True)
        end.record(torch.npu.current_stream())
        self.current["events"].append(
            {
                "label": "round",
                "start": self.round_start,
                "end": end,
                "cpu_ms": (time.perf_counter() - self.round_wall) * 1000,
            }
        )
        self.pending.append(self.current)
        self.current = None
        self.flush(wait=True)

    def flush(self, wait=False):
        if wait and self.pending:
            torch.npu.synchronize()
        pending = []
        for record in self.pending:
            if not all(event["end"].query() for event in record["events"]):
                pending.append(record)
                continue
            result = {**record}
            result["events"] = [
                {
                    "label": event["label"],
                    "npu_ms": event["start"].elapsed_time(event["end"]),
                    "cpu_ms": event["cpu_ms"],
                }
                for event in record["events"]
            ]
            with self.path.open("a") as handle:
                handle.write(json.dumps(result) + "\n")
        self.pending = pending


class DMTPWorkerV2(DFlashWorkerV2):
    def __init__(self, *args, **kwargs):
        parallel = get_parallel()
        if (
            parallel.pp_size != 1
            or parallel.attn_dp_enabled
            or parallel.attn_cp_size != 1
        ):
            raise ValueError("DMTP currently requires PP1 without attention DP/CP")
        validate_recipe()
        super().__init__(*args, **kwargs)
        self._dflash2_selector = self.selector is not None
        if (
            not hasattr(self.draft_model, "mtp_prefix_conditioner")
            or self.lilicorr is not None
            or self._is_domino
            or self.block_size != 8
            or self.use_compact_draft_cache
        ):
            raise ValueError(
                "DMTP requires a T1-residual checkpoint, seven proposals and shared-index DF KV"
            )
        import os

        cfg = self.draft_model.config.dflash_config
        if (
            cfg.get("mtp_injection_mode") != "t1_residual"
            or cfg.get("known_prefix_tokens") != 2
            or cfg.get("mtp_drop_anchor", False)
        ):
            raise ValueError("Only double-anchor residual at T1 is supported")
        if os.getenv("SGLANG_MTP_PREFIX_TARGET_ONLY", "0") != "0":
            raise ValueError("T1 residual requires native sampled-q verification")
        if os.getenv("SGLANG_MTP_PREFIX_HEAD_GRAPH", "0") != "0":
            raise ValueError("Legacy greedy head graphs are not supported")
        if os.getenv("SGLANG_MTP_PREFIX_HEAD_CONDITIONER_GRAPH", "0") not in ("0", "1"):
            raise ValueError("Sampled head-conditioner graph switch must be 0 or 1")
        self._single_anchor = False
        slots = 8
        self.draft_model.set_block_size(slots)
        from sglang.srt.speculative.draft_worker_common import (
            make_draft_block_spec_info,
        )

        self._draft_block_spec_info = make_draft_block_spec_info(
            draft_token_num=slots, device=self.device
        )
        self._dflash_native_mtp_target_kv = False
        from sglang.srt.speculative.mtp_first_controller import MTPFirstController

        self._mtp_first = MTPFirstController(self)
        self._dmtp_controller = self._mtp_first
        logger.info(
            "DMTP upstream adapter: DF slots=%d, Target slots=8, proposals=7", slots
        )

    @property
    def tp_rank(self):
        return get_parallel().tp_rank

    def weight_update_runners(self):
        if self._mtp_first.two_graphs:
            raise NotImplementedError(
                "DMTP prefetched proposals require restart for weight updates"
            )
        return [
            *super().weight_update_runners(),
            ("dmtp_mtp", self._mtp_first.native.worker.model_runner),
        ]

    @property
    def spec_v2_attn_backends(self):
        return (
            *super().spec_v2_attn_backends,
            self._mtp_first.native.worker.model_runner.attn_backend,
        )

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
    ):
        super().alloc_memory_pool(
            memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
        )
        if (
            self.model_runner.runner_ids.is_translating
            or self.draft_model_runner.runner_ids.is_translating
        ):
            raise ValueError(
                "DMTP unified/translated KV pools are not validated; use the static pool"
            )
        self._mtp_first.native.alloc_memory_pool(
            memory_pool_config, req_to_token_pool, token_to_kv_pool_allocator
        )
        self._mtp_first.alloc_hidden_cache()

    def init_attention_backends(self):
        super().init_attention_backends()
        backend = self.draft_model_runner.attn_backend
        backend.speculative_num_draft_tokens = self._mtp_first.draft_slots
        self._mtp_first.configure_attention(backend, self._mtp_first.window)
        self._mtp_first.native.init_attention_backends()

    def _maybe_build_draft_sampler(self):
        # The native sampler would treat T1 as a DF proposal. DMTP's controller
        # keeps the explicit MTP T1 and samples only the six MASK hidden rows.
        return self._mtp_first.df_tail if self._mtp_first.two_graphs else None

    def _graph_experiment_mode(self):
        mode = self.__dict__.get("_graph_experiment_selected_mode")
        if mode is not None:
            return mode
        if os.getenv("DMTP_GRAPH_CONTROL_FILE") is not None:
            raise ValueError(
                "DMTP_GRAPH_CONTROL_FILE was removed; use DMTP_GRAPH_MODE on every rank"
            )
        mode = os.getenv("DMTP_GRAPH_MODE", "on")
        if mode not in ("on", "off", "target", "draft"):
            raise ValueError(f"Unknown DMTP graph experiment mode: {mode}")
        self._graph_experiment_selected_mode = mode
        return mode

    def graph_part_enabled(self, part):
        return part in self.__dict__.get("_graph_enabled_parts", set())

    def _install_graph_experiment(self):
        if self.__dict__.get("_graph_experiment_installed", False):
            return
        requested = any(
            os.getenv(f"SGLANG_DMTP_ASCEND_{part.upper()}_GRAPH", "0") == "1"
            for part in ("target", "draft")
        )
        if not requested:
            return
        mode = self._graph_experiment_mode()
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.model_executor.runner.eager_runner import EagerRunner

        enabled_parts = set()
        for part in ("target", "draft"):
            model_runner = (
                self.target_worker.model_runner
                if part == "target"
                else self.draft_model_runner
            )
            prefill_runner = model_runner.prefill_cuda_graph_runner
            if prefill_runner is not None and not isinstance(prefill_runner, EagerRunner):
                raise ValueError(f"Ascend DMTP requires eager {part} prefill")
            if part == "target" and not isinstance(prefill_runner, EagerRunner):
                raise ValueError("Ascend DMTP requires an eager target prefill runner")
            runner = model_runner.decode_cuda_graph_runner
            enabled = (
                os.getenv(f"SGLANG_DMTP_ASCEND_{part.upper()}_GRAPH", "0") == "1"
                and mode in ("on", part)
            )
            if enabled:
                if not isinstance(runner, DecodeCudaGraphRunner):
                    raise ValueError(
                        f"Ascend DMTP {part} graph requires full decode graph capture; "
                        f"got {type(runner).__name__}"
                    )
                if not callable(getattr(runner.backend, "replay", None)):
                    raise ValueError(f"Ascend DMTP {part} graph backend cannot replay")
                enabled_parts.add(part)
            else:
                if not isinstance(runner, (EagerRunner, DecodeCudaGraphRunner)):
                    raise ValueError(
                        f"Unknown Ascend DMTP {part} decode runner: {type(runner).__name__}"
                    )
                runner.can_run_graph = lambda batch: False
                continue
            original_replay = runner.backend.replay
            replay_counts = {}
            setattr(self, f"_{part}_replay_counts", replay_counts)
            marker = f"DMTP_{part.upper()}_GRAPH_REPLAY"

            def audited_replay(
                *args,
                _original=original_replay,
                _counts=replay_counts,
                _marker=marker,
                **kwargs,
            ):
                bs = getattr(args[1], "batch_size", None) if len(args) > 1 else None
                key = (mode, bs)
                count = _counts.get(key, 0) + 1
                _counts[key] = count
                if count == 1:
                    logger.info("%s mode=%s B=%s count=1", _marker, mode, bs)
                return _original(*args, **kwargs)

            runner.backend.replay = audited_replay
        self._graph_enabled_parts = frozenset(enabled_parts)
        self._graph_experiment_installed = True
        logger.info("DMTP_GRAPH_MODE mode=%s enabled=%s", mode, sorted(enabled_parts))

    def init_cuda_graphs(self):
        controller = self._mtp_first
        if controller.two_graphs:
            from sglang.srt.speculative.dmtp_graph_tails import DMTPGraphSamplingTail

            controller.mtp_tail = DMTPGraphSamplingTail(controller, t1=True)
            controller.df_tail = DMTPGraphSamplingTail(
                controller, t1=False, scored_start=2
            )
            controller.df_checked = set()
            controller.native.tail = controller.mtp_tail
        config = deepcopy(get_exec().graph.cuda_graph_config)
        config.decode.bs = list(range(1, get_schedule().max_running_requests + 1))
        with scoped_config(
            speculative_num_draft_tokens=self._mtp_first.draft_slots,
            cuda_graph_config=config,
        ):
            super().init_cuda_graphs()
        if controller.two_graphs:
            controller.df_tail.freeze_outputs()
        runner = self.draft_model_runner.decode_cuda_graph_runner
        captured_width = getattr(runner, "captured_req_width", None)
        if captured_width is not None:
            widths = (
                captured_width,
                self._draft_block_spec_info.draft_token_num,
                self._draft_block_spec_info.num_tokens_per_req,
                self._draft_block_spec_info.num_tokens_for_logprob_per_req,
            )
            if any(width != self._mtp_first.draft_slots for width in widths):
                raise RuntimeError(f"DMTP DF capture/metadata width mismatch: {widths}")
        backend = self.draft_model_runner.attn_backend
        anchor = getattr(backend, "mtp_anchor_fa3", None) or getattr(
            backend, "mtp_anchor_ascend", None
        )
        if captured_width is not None and (
            anchor is None or anchor.capture_calls < 1
        ):
            raise RuntimeError("DMTP anchor-relative attention adapter was not captured")
        self._mtp_first.native.init_cuda_graphs()
        self._mtp_first.init_graphs()
        self._install_graph_experiment()

    def _validate_phase1_sampling_support(self, batch):
        if not batch.forward_mode.is_idle():
            self._mtp_first.validate_sampling(batch)
        if batch.return_logprob or batch.has_grammar:
            raise ValueError("DMTP logprobs/grammar are not validated")
