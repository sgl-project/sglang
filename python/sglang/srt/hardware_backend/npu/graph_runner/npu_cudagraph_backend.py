"""NPUCudaGraphBackend — Ascend NPU full-graph capture (torch.npu.NPUGraph).

Mirrors FullCudaGraphBackend with two differences:
  - Captures via torch.npu.graph(...) into torch.npu.NPUGraph.
  - replay_with_input_update(shape_key, seq_lens, attr_name) rebinds
    the recorded graph's input bindings for variable seq_lens at replay
    time (NPU's NPUGraph.update(...) API).

torch.npu is imported lazily inside methods so the module loads on
non-NPU hosts.
"""

from __future__ import annotations

import logging
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import AbstractContextManager, contextmanager
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

import numpy as np
import torch

from sglang.srt.configs.model_config import is_deepseek_dsa, is_deepseek_v4
from sglang.srt.constants import GPU_MEMORY_TYPE_CUDA_GRAPH
from sglang.srt.distributed.device_communicators.pynccl_allocator import (
    set_graph_pool_id,
)
from sglang.srt.environ import envs
from sglang.srt.eplb.expert_distribution import get_global_expert_distribution_recorder
from sglang.srt.hardware_backend.npu.attention.dcp import get_mla_dcp_backend
from sglang.srt.model_executor.runner.shape_key import ShapeKey
from sglang.srt.model_executor.runner_backend.base_graph_backend import (
    BaseGraphBackend,
)
from sglang.srt.runtime_context import get_forward, get_parallel
from sglang.srt.utils import empty_context, get_bool_env_var, get_compiler_backend
from sglang.srt.utils.torch_memory_saver_adapter import TorchMemorySaverAdapter

if TYPE_CHECKING:
    from sglang.srt.model_executor.forward_batch_info import ForwardBatch
    from sglang.srt.model_executor.runner.base_cuda_graph_runner import (
        BaseCudaGraphRunner,
    )


logger = logging.getLogger(__name__)


class _DSparkReplayOrder:
    """The worker submits both graphs serially, possibly on different streams."""

    def __init__(self):
        self.last_stream = None

    def enter(self, stream):
        if self.last_stream is not None and stream != self.last_stream:
            stream.wait_stream(self.last_stream)
        self.last_stream = stream


class NPUCudaGraphBackend(BaseGraphBackend):
    """One torch.npu.NPUGraph per shape; attention metadata captured
    inside the graph. replay_with_input_update substitutes fresh
    seq_lens without re-recording."""

    def __init__(
        self,
        cuda_graph_runner: BaseCudaGraphRunner,
        *,
        enable_memory_saver: bool = False,
    ) -> None:
        self._decode_runner = cuda_graph_runner
        self._graphs: Dict[Any, Any] = {}
        self._replayed_graph_keys: set[ShapeKey] = set()
        self._outputs: Dict[Any, Any] = {}
        self._pool = None
        self._replay_order: _DSparkReplayOrder | None = None
        self._device_module = cuda_graph_runner.device_module
        self._device_id = self._device_module.current_device()
        self._tp_group = get_parallel().tp_group
        self._capture_stream = None
        self._has_warmed_up = False
        self._memory_saver_adapter: Optional[Any] = TorchMemorySaverAdapter.create(
            enable=enable_memory_saver
            and get_bool_env_var("SGLANG_MEMORY_SAVER_CUDA_GRAPH")
        )
        # Reuse one device-bound worker for graph input updates.
        self._update_executor = ThreadPoolExecutor(
            max_workers=1,
            thread_name_prefix="npu-graph-update",
            initializer=self._device_module.set_device,
            initargs=(self._device_id,),
        )
        # Event of the last replay; the next rebind waits on it so the device is
        # done reading the host-side seq_lens array before we rewrite it.
        self._rebind_fence = None

    @property
    def supports_shared_read_events(self) -> bool:
        # Preserve the legacy NPUGraphRunner replay behavior.
        return False

    @property
    def cache_loc_dtype(self):
        return torch.int32

    def get_update_attr_name(self):
        """Preserve each runner's existing captured attention update protocol."""
        from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
            DecodeCudaGraphRunner,
        )
        from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
            EAGLEDraftCudaGraphRunner,
        )
        from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
            EAGLEDraftExtendCudaGraphRunner,
        )
        from sglang.srt.speculative.multi_layer_eagle_draft_extend_cuda_graph_runner import (
            MultiLayerEagleDraftExtendCudaGraphRunner,
        )

        if self._decode_runner.model_runner.modelslim_cache_layout is not None:
            return "actual_seq_kvlen"

        # FIA V1 uses actual_seq_lengths_kv; FIA V2 uses actual_seq_kvlen.
        # Check specialized runners before their common decode base class.
        runner_update_attrs = (
            (MultiLayerEagleDraftExtendCudaGraphRunner, "actual_seq_kvlen"),
            (EAGLEDraftExtendCudaGraphRunner, "actual_seq_lengths_kv"),
            (EAGLEDraftCudaGraphRunner, "actual_seq_lengths_kv"),
        )
        for runner_type, attr_name in runner_update_attrs:
            if isinstance(self._decode_runner, runner_type):
                return attr_name
        if isinstance(self._decode_runner, DecodeCudaGraphRunner):
            return self._decode_update_attr_name()
        raise TypeError(
            f"Unsupported NPU graph update runner: {type(self._decode_runner).__name__}"
        )

    def _decode_update_attr_name(self):
        runner = self._decode_runner
        architectures = runner.model_runner.model_config.hf_config.architectures or []
        use_v2 = any(
            arch
            in ("MiMoV2ForCausalLM", "MiMoV2FlashForCausalLM", "Step3p5ForCausalLM")
            for arch in architectures
        ) or (
            envs.SGLANG_NPU_USE_FIAS_V2_BSND.get()
            and runner.model_runner.spec_algorithm.is_dspark()
            and runner.capture_forward_mode.is_target_verify()
            and not getattr(
                get_mla_dcp_backend(getattr(runner, "attn_backend", None)),
                "dense_mla_dcp_target",
                False,
            )
        )
        return "actual_seq_kvlen" if use_v2 else "actual_seq_lengths_kv"

    def _decode_update_lengths(self, forward_batch):
        runner = self._decode_runner
        mla_backend = get_mla_dcp_backend(getattr(runner, "attn_backend", None))
        if getattr(mla_backend, "dense_mla_dcp_target", False):
            seq_lens = list(
                mla_backend.forward_metadata.seq_lens_cpu_list[: runner.raw_bs]
            )
            return seq_lens + [0] * (runner.bs - len(seq_lens))
        if forward_batch.forward_mode.is_target_verify() or (
            forward_batch.forward_mode.is_idle()
            and runner.model_runner.spec_algorithm.is_dflash()
        ):
            # DFlash and NGRAM refresh forward_metadata.seq_lens_cpu_list at
            # replay; other algorithms keep the capture-time list, so
            # recompute from the live batch as before — reading the
            # backend list there would replay stale capture-time lengths.
            # The IDLE arm covers a dflash idle rank replaying the verify
            # graph with an empty live batch; graph.update must carry the
            # planned (non-zero) lengths.
            if (
                runner.model_runner.spec_algorithm.is_dflash()
                or runner.model_runner.spec_algorithm.is_ngram()
            ):
                _attn = runner.attn_backend
                _meta = getattr(_attn, "forward_metadata", None)
                _meta_list = getattr(_meta, "seq_lens_cpu_list", None)
            else:
                _meta_list = None
            if _meta_list is not None:
                # graph.update must carry the exact KV length already
                # computed in forward_metadata.seq_lens_cpu_list (it
                # already includes the draft block); do not
                # recompute and double-add here.
                seq_lens = list(_meta_list)
            else:
                # Hybrid attention wrappers may not expose replay metadata.
                # Prefer the live CPU mirror to avoid a blocking D2H copy;
                # fall back to device lengths when the mirror is unavailable.
                if forward_batch.seq_lens_cpu is not None:
                    seq_lens_cpu = forward_batch.seq_lens_cpu[: runner.raw_bs]
                    # DFlash/DSpark publish CPU mirrors including the verify
                    # block. Adding it again lets FIA see future candidates.
                    if not runner.model_runner.spec_algorithm.is_dflash_family():
                        seq_lens_cpu = seq_lens_cpu + runner.captured_req_width
                else:
                    seq_lens_cpu = (
                        forward_batch.seq_lens.cpu() + runner.captured_req_width
                    )
                seq_lens = seq_lens_cpu.tolist() + [0] * (runner.bs - runner.raw_bs)
        else:
            # Reuse the live CPU mirror when available to avoid
            # a blocking D2H copy.
            if forward_batch.seq_lens_cpu is not None:
                seq_lens = forward_batch.seq_lens_cpu[: runner.raw_bs].tolist() + [
                    0
                ] * (runner.bs - runner.raw_bs)
            else:
                seq_lens = forward_batch.seq_lens.cpu().tolist() + [0] * (
                    runner.bs - runner.raw_bs
                )
        return self._clamp_ring_swa_lengths(seq_lens, forward_batch, runner)

    def _clamp_ring_swa_lengths(self, seq_lens, forward_batch, runner):
        """Ring layout: FIA must see prompt + one window, not the full history."""
        attn = getattr(runner, "attn_backend", None)
        if not getattr(attn, "ring_swa", False):
            return seq_lens
        if not forward_batch.forward_mode.is_decode_or_idle():
            return seq_lens
        references = attn.reference_lens
        # Reuse the metadata pass's host rows when they came from this step.
        indices = None
        rows_ptr = getattr(attn, "_ring_rows_src", None)
        if rows_ptr == forward_batch.req_pool_indices.data_ptr():
            indices = getattr(attn, "ring_rows_host", None)
        if indices is None:
            indices = forward_batch.req_pool_indices.cpu().tolist()
        window = attn.sliding_window_size
        out = list(seq_lens)
        for i in range(min(len(indices), len(out))):
            out[i] = min(out[i], int(references[indices[i]]) + window)
        return out

    def prepare_replay(self, forward_batch):
        runner = self._decode_runner
        if runner is None or forward_batch.needs_forward_metadata_init():
            return False
        if not runner.model_runner.spec_algorithm.is_dflash():
            # Preserve the NPU pre-planned path without refreshing metadata
            # or running the common load_batch preparation.
            runner.buffers.input_ids[: runner.raw_num_token].copy_(
                forward_batch.input_ids
            )
            runner.buffers.positions[: runner.raw_num_token].copy_(
                forward_batch.positions
            )
            if (
                envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get()
                and forward_batch.mrope_positions is not None
            ):
                runner.buffers.mrope_positions[:, : runner.raw_num_token].copy_(
                    forward_batch.mrope_positions
                )
        else:
            from sglang.srt.model_executor.forward_batch_info import (
                compute_local_num_token_non_padded_cpu,
                enable_num_token_non_padded,
            )
            from sglang.srt.model_executor.runner.decode_cuda_graph_runner import (
                build_replay_fb_view,
            )

            # NPU skips the DFLASH verify pre-planning, so load_batch may
            # never have recorded the padded batch shapes; recompute them
            # on every batch (the verify batch size varies with
            # concurrency).
            raw_bs = forward_batch.batch_size
            if runner.require_mlp_tp_gather:
                bs = runner._pad_to_bucket(
                    runner._max_dp_batch_size(forward_batch), runner.capture_bs
                )
            else:
                bs = runner._pad_to_bucket(raw_bs, runner.capture_bs)
            runner.raw_bs = raw_bs
            runner.raw_num_token = raw_bs * runner.captured_req_width
            runner.bs = bs
            # Restore the DeepEP dispatch mode recorded at capture time
            # (mirrors load_batch); an interleaved eager extend may have
            # switched it.
            runner.deepep_adapter.replay()
            # Refresh the static DP token buffers bound by the captured
            # graph (stale values misalign dp-gather segments across
            # ranks); mirror the capture-side uniform
            # [padded_num_tokens] * num_dp_ranks.
            if runner.require_mlp_tp_gather:
                _padded_num_tokens = bs * runner.captured_req_width
                runner.buffers.global_num_tokens_gpu.fill_(_padded_num_tokens)
                runner.buffers.global_num_tokens_for_logprob_gpu.fill_(
                    _padded_num_tokens
                )
            if (
                enable_num_token_non_padded()
                and runner.require_gathered_buffer
                and not runner.enable_prefill_cp
            ):
                runner.buffers.num_token_non_padded.fill_(
                    compute_local_num_token_non_padded_cpu(
                        global_num_token_non_padded=(
                            forward_batch.global_num_token_non_padded_cpu
                        ),
                        num_tokens_per_dp=bs * runner.captured_req_width,
                        sharded=runner.model_runner.attn_tp_sequence_sharded(
                            bs * runner.captured_req_width
                        ),
                    )
                )
            runner.buffers.input_ids[: runner.raw_num_token].copy_(
                forward_batch.input_ids
            )
            runner.buffers.positions[: runner.raw_num_token].copy_(
                forward_batch.positions
            )
            if (
                runner.model_runner.is_draft_worker
                and forward_batch.input_embeds is not None
            ):
                runner.buffers.input_embeds[: runner.raw_num_token].copy_(
                    forward_batch.input_embeds
                )
            if (
                envs.SGLANG_ENABLE_OVERLAP_PLAN_STREAM.get()
                and forward_batch.mrope_positions is not None
            ):
                runner.buffers.mrope_positions[:, : runner.raw_num_token].copy_(
                    forward_batch.mrope_positions
                )

            # The pre-planned path skipped init_forward_metadata_out_graph;
            # refresh attention metadata so replay reads correct KV pages.
            runner.buffers.seq_lens[: runner.raw_bs].copy_(
                forward_batch.seq_lens_cpu[: runner.raw_bs]
            )
            runner.buffers.seq_lens[runner.raw_bs : runner.bs].fill_(
                runner.seq_len_fill_value
            )
            runner.buffers.seq_lens_cpu[: runner.raw_bs].copy_(
                forward_batch.seq_lens_cpu[: runner.raw_bs]
            )
            runner.buffers.seq_lens_cpu[runner.raw_bs : runner.bs].fill_(
                runner.seq_len_fill_value
            )
            runner.buffers.req_pool_indices[: runner.raw_bs].copy_(
                forward_batch.req_pool_indices[: runner.raw_bs]
            )
            runner.buffers.req_pool_indices[runner.raw_bs : runner.bs].fill_(0)
            # Refresh the static out_cache_loc bound by the captured graph
            # for full-pool KV writes in save_kv_cache (replay would
            # otherwise write verify KV to stale capture-time slots).
            if forward_batch.out_cache_loc is not None:
                _padded_num_token = runner.bs * runner.captured_req_width
                _n = min(runner.raw_num_token, forward_batch.out_cache_loc.shape[0])
                runner.buffers.out_cache_loc[:_n].copy_(
                    forward_batch.out_cache_loc[:_n]
                )
                runner.buffers.out_cache_loc[_n:_padded_num_token].zero_()
            fb_view = build_replay_fb_view(
                forward_batch=forward_batch,
                buffers=runner.buffers,
                bs=runner.bs,
                raw_bs=runner.raw_bs,
                num_tokens=runner.bs * runner.captured_req_width,
                global_num_tokens_cpu=runner._global_num_tokens_for_graph(
                    runner.bs * runner.captured_req_width
                ),
                seq_len_fill_value=runner.seq_len_fill_value,
                capture_forward_mode=runner.capture_forward_mode,
                is_encoder_decoder=runner.is_encoder_decoder,
            )
            runner.attn_backend.init_forward_metadata_out_graph(fb_view)
        # Preserve the legacy NPU pre-planned replay key.
        runner._replay_graph_key = runner._make_graph_key(runner.bs)
        return True

    @contextmanager
    def prepare_capture_forward(self, model, enable_compile, **kwargs):
        """Yield the capture forward callable; restore temporary state on exit."""
        prev = self._capturing_compiled_forward
        self._capturing_compiled_forward = bool(enable_compile)
        try:
            if enable_compile:
                # fullgraph=False: holding it would mean reworking the msgspec
                # state objects on the shared model execution path, which Dynamo
                # cannot construct, for +0.07%..+1.25%.
                yield torch.compile(
                    torch.no_grad()(model.forward),
                    fullgraph=False,
                    dynamic=False,
                    backend=get_compiler_backend("npugraph_ex"),
                )
            else:
                yield model.forward
        finally:
            self._capturing_compiled_forward = prev

    def finish_capture_profile(self, options, profile_context):
        # NPU exports traces through its profiler handler.
        pass

    def capture_profile_context(self, options):
        import torch_npu
        from torch_npu.profiler import ProfilerActivity, profile

        output_dir = os.path.join(
            os.getenv("SGLANG_TORCH_PROFILER_DIR", "/tmp"), "graph_capture_profile"
        )
        if not Path(output_dir).exists():
            Path(output_dir).mkdir(parents=True, exist_ok=True)
        logger.info(
            f"Profiling starts for graph capture for NPU. Traces will be saved to: {output_dir}"
        )
        experimental_config = torch_npu.profiler._ExperimentalConfig(
            export_type=[torch_npu.profiler.ExportType.Text],
            profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        )
        profile_context = profile(
            activities=[ProfilerActivity.CPU, ProfilerActivity.NPU],
            record_shapes=True,
            profile_memory=True,
            on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(
                output_dir, async_mode=True
            ),
            experimental_config=experimental_config,
        )
        return profile_context

    def _shared_draft_backend(self, stream):
        pair = get_forward().npu_dspark_graph_pair
        if pair is not None:
            draft, target_runner = pair
            draft_runner = draft.decode_cuda_graph_runner
            backend = draft_runner.backend if draft_runner is not None else None
            if (
                self._decode_runner.model_runner is target_runner
                and not target_runner.is_draft_worker
                and draft.is_draft_worker
                and self._decode_runner.capture_forward_mode.is_target_verify()
                and isinstance(backend, NPUCudaGraphBackend)
                and backend._pool is not None
                and backend._device_id == self._device_id
                and draft_runner.stream == stream
                and draft_runner.capture_forward_mode.is_target_verify()
                and not self._uses_memory_saver()
                and not backend._uses_memory_saver()
            ):
                return backend
            logger.warning("DSpark NPU graph pool incompatible, using a private pool.")
        return None

    def _uses_memory_saver(self) -> bool:
        return (
            self._memory_saver_adapter is not None
            and self._memory_saver_adapter.enabled
        )

    @contextmanager
    def capture_session(self, stream):
        # A failed session may have replaced some previously captured shapes.
        graphs, outputs = self._graphs.copy(), self._outputs.copy()
        pool = self._pool
        draft = None
        try:
            if pool is None:
                draft = self._shared_draft_backend(stream)
                self._pool = (
                    draft._pool
                    if draft is not None
                    else self._device_module.graph_pool_handle()
                )
            set_graph_pool_id(self._pool)
            self._capture_stream = stream
            yield
        except BaseException:
            self._graphs, self._outputs = graphs, outputs
            self._pool = pool
            raise
        else:
            if draft is not None:
                if draft._replay_order is None:
                    draft._replay_order = _DSparkReplayOrder()
                self._replay_order = draft._replay_order
                logger.info("DSpark target shares the draft NPU graph pool.")
        finally:
            self._capture_stream = None

    def capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        capture_inputs: Optional[Any] = None,
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        # Some capture callbacks call the model directly, bypassing
        # ModelRunner.forward and its recording context. Guard both warmups and
        # capture here, including calls that do not enter capture_session.
        record_ctx = (
            get_global_expert_distribution_recorder().disable_this_region()
            if self._decode_runner.model_runner.is_draft_worker
            else empty_context()
        )
        with record_ctx:
            self._capture_one(shape_key, forward_fn, post_warmup_hook)

    def _capture_one(
        self,
        shape_key: ShapeKey,
        forward_fn: Callable[[], Any],
        post_warmup_hook: Optional[Callable[[], None]] = None,
    ) -> None:
        import torch_npu  # noqa: F401  (verifies NPU availability)

        # Warm up so kernels are loaded and one-time setup is paid before capture.
        # post_warmup_hook lets the attention backend reset state that warmup mutated.
        for _ in range(self._num_warmups_before_capture()):
            self._device_module.synchronize()
            self._tp_group.barrier()
            forward_fn()
            if post_warmup_hook is not None:
                post_warmup_hook()
        self._has_warmed_up = True

        graph = torch.npu.NPUGraph()

        graph_ctx: Callable[..., AbstractContextManager]
        if self._uses_memory_saver():
            graph_ctx = partial(
                self._memory_saver_adapter.cuda_graph,
                tag=GPU_MEMORY_TYPE_CUDA_GRAPH,
            )
        else:
            graph_ctx = torch.npu.graph

        with graph_ctx(
            graph,
            pool=self._pool,
            stream=self._capture_stream,
            auto_dispatch_capture=(
                # [NPU QSA block path] QSA updates lengths in place before replay,
                # so capture can skip the setup for CPU calls to graph.update().
                not self._uses_npu_qsa_block_path()
            ),
        ):
            out = forward_fn()

        self._graphs[shape_key] = graph
        self._replayed_graph_keys.discard(shape_key)
        self._outputs[shape_key] = out

    def _uses_npu_qsa_block_path(self) -> bool:
        """Check whether the full-attention backend uses the NPU QSA block path."""
        backend = getattr(self._decode_runner, "attn_backend", None)
        full_attention = getattr(backend, "full_attn_backend", backend)
        return getattr(full_attention, "use_npu_qsa_block_path", False)

    def can_run(self, forward_batch: ForwardBatch, shape_key: ShapeKey) -> bool:
        return shape_key in self._graphs

    @contextmanager
    def replay_session(self):
        if self._replay_order is not None:
            self._replay_order.enter(self._device_module.current_stream())
        yield

    def replay(
        self,
        shape_key: ShapeKey,
        static_forward_batch: ForwardBatch,
        **kwargs,
    ) -> Any:
        runner = self._decode_runner
        if runner is not None and (
            # [NPU QSA block path] The Triton fast path writes this batch's lengths
            # in place. The fallback fills the same buffers. Skip the CPU update.
            not self._uses_npu_qsa_block_path()
        ):
            from sglang.srt.speculative import (
                multi_layer_eagle_draft_extend_cuda_graph_runner as multi_layer,
            )

            is_multi_layer_draft_extend = isinstance(
                runner, multi_layer.MultiLayerEagleDraftExtendCudaGraphRunner
            )
            if (
                is_multi_layer_draft_extend
                and static_forward_batch.seq_lens_cpu is None
            ):
                # The shared runner propagates a missing live mirror as None.
                # Its device buffer may include stale rows beyond this bucket.
                raise ValueError(
                    "Multi-layer draft-extend NPU graph replay requires current "
                    "CPU sequence lengths."
                )
            hf_config = runner.model_runner.model_config.hf_config
            attn_backend = getattr(runner, "attn_backend", None)
            full_attn_backend = getattr(attn_backend, "full_attn_backend", attn_backend)
            needs_cpu_seq_lens = getattr(attn_backend, "needs_cpu_seq_lens", True)
            # QFA needs no FIA host rebinding even when GDN needs CPU lengths.
            if getattr(full_attn_backend, "use_quant_flash_attn", False):
                needs_cpu_seq_lens = False
            # Backends whose graph has no FIA node can opt out of the
            # host-side actual_seq_lengths_kv rebind.
            if getattr(full_attn_backend, "npu_graph_skips_length_update", False):
                needs_cpu_seq_lens = False
            # The old multi-layer runner always updated Host lengths. Preserve
            # that contract independently of the generic DSA/V4 opt-out.
            if is_multi_layer_draft_extend or (
                needs_cpu_seq_lens
                and not (is_deepseek_dsa(hf_config) or is_deepseek_v4(hf_config))
            ):
                # The EAGLE draft check must precede the decode fallback:
                # EAGLEDraftCudaGraphRunner also subclasses
                # DecodeCudaGraphRunner.
                from sglang.srt.speculative.eagle_draft_cuda_graph_runner import (
                    EAGLEDraftCudaGraphRunner,
                )
                from sglang.srt.speculative.eagle_draft_extend_cuda_graph_runner import (
                    EAGLEDraftExtendCudaGraphRunner,
                )

                if isinstance(runner, EAGLEDraftExtendCudaGraphRunner):
                    cpu_update_input = self._eagle_draft_extend_update_lengths(
                        runner, static_forward_batch
                    )
                    return self.replay_with_input_update(
                        shape_key, seq_lens=None, cpu_update_input=cpu_update_input
                    )
                if isinstance(runner, EAGLEDraftCudaGraphRunner):
                    cpu_update_input = self._build_eagle_draft_update_payload(
                        static_forward_batch
                    )
                    return self.replay_with_input_update(
                        shape_key, seq_lens=None, cpu_update_input=cpu_update_input
                    )
                return self.replay_with_input_update(
                    shape_key,
                    seq_lens=self._decode_update_lengths(static_forward_batch),
                    attr_name=self.get_update_attr_name(),
                    attr_type=[],
                )
        self._graphs[shape_key].replay()
        return self._outputs[shape_key]

    def _eagle_draft_extend_update_lengths(self, runner, forward_batch):
        seq_lens = forward_batch.seq_lens_cpu.tolist() + [0] * (
            runner.bs - runner.raw_bs
        )
        return [{self.get_update_attr_name(): seq_lens}]

    def _build_eagle_draft_update_payload(self, forward_batch):
        runner = self._decode_runner
        # One {attr_name: seq_lens} dict per speculative draft step: the
        # kth draft forward reads KV lengths seq_len + 1 + k (one draft token
        # is written to KV per step); padding rows carry 0 so attention
        # skips them.
        attr_name = self.get_update_attr_name()
        cpu_update_input = []
        for step in range(runner.speculative_num_steps - 1):
            seq_lens_cpu = forward_batch.seq_lens_cpu[: runner.raw_bs] + step + 1
            seq_lens = seq_lens_cpu.tolist() + [0] * (runner.bs - runner.raw_bs)
            cpu_update_input.append({attr_name: seq_lens})
        return cpu_update_input

    def replay_with_input_update(
        self,
        shape_key: ShapeKey,
        seq_lens: Any,
        attr_name: str = None,
        attr_type: Any = None,
        cpu_update_input: list = None,
    ) -> Any:
        """Rebind seq_lens on the recorded NPU graph, then replay.

        The first replay waits for host updates to avoid a startup race.
        Later replays overlap host updates with device execution, whose
        captured external events guard consumption of the updated KV lengths.
        Used when the model is not deepseek-nsa.

        Two calling conventions:
        1. (legacy) seq_lens + attr_name + attr_type:
           Constructs cpu_update_input=[{attr_name: seq_lens}] internally.
        2. cpu_update_input: A list of {attr_name: seq_lens} dicts,
           one per speculative step.  Used by EAGLE draft runners.
        """
        if cpu_update_input is None:
            if isinstance(attr_type, torch.Tensor):
                seq_lens = torch.from_numpy(np.array(seq_lens).astype(np.int32))
            cpu_update_input = [{attr_name: seq_lens}]

        graph = self._graphs[shape_key]

        if self._rebind_fence is not None:
            self._rebind_fence.synchronize()

        update_future = self._update_executor.submit(
            graph.update, cpu_update_input=cpu_update_input
        )
        if shape_key not in self._replayed_graph_keys:
            # Finish the host update before the first replay of this graph.
            update_future.result()
            graph.replay()
            self._replayed_graph_keys.add(shape_key)
        else:
            graph.replay()
            update_future.result()

        fence = self._device_module.Event()
        fence.record()
        self._rebind_fence = fence
        return self._outputs[shape_key]

    def cleanup(self) -> None:
        self._update_executor.shutdown(wait=True, cancel_futures=True)
        if self._rebind_fence is not None:
            self._rebind_fence.synchronize()
            self._rebind_fence = None
        self._graphs.clear()
        self._replayed_graph_keys.clear()
        self._outputs.clear()
        self._has_warmed_up = False
        self._pool = None
        self._replay_order = None
        self._decode_runner = None
