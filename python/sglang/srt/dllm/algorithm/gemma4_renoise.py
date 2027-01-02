from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, List, Optional

import torch

from sglang.srt.arg_groups.model_override_base import (
    attention_backends_of,
    model_config_of,
    resolving_view,
)
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.distributed import tensor_model_parallel_all_reduce
from sglang.srt.dllm.algorithm.base import DllmAlgorithm, DllmRunOutput
from sglang.srt.dllm.config import DllmConfig
from sglang.srt.dllm.overlap import DllmBlock
from sglang.srt.layers.vocab_parallel_embedding import VocabParallelEmbedding
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.model_runner import ModelRunner
from sglang.srt.runtime_context import get_parallel

if TYPE_CHECKING:
    from sglang.srt.managers.req import Req
    from sglang.srt.managers.schedule_batch import ScheduleBatch
    from sglang.srt.managers.utils import GenerationBatchResult
    from sglang.srt.server_args import ServerArgs


def _denoiser_statistics(logits: torch.Tensor, temperatures: torch.Tensor):
    processed_logits = logits / temperatures[:, None, None]
    log_probabilities = torch.log_softmax(processed_logits, dim=-1, dtype=torch.float32)
    probabilities = log_probabilities.exp()
    token_entropies = -(log_probabilities * probabilities).sum(dim=-1)
    return probabilities, token_entropies, logits.argmax(dim=-1)


_compiled_denoiser_statistics = torch.compile(_denoiser_statistics, dynamic=True)
# A smaller rank-local batch can make Inductor halve its reduction tile. That
# changes rounding in the soft signal fed back into the next denoising step.
_compiled_shard_statistics = torch.compile(
    _denoiser_statistics, dynamic=True, options={"dynamic_scale_rblock": False}
)


def _shard_statistics(logits, temperatures):
    # Keep the multi-row reduction even when this rank owns only one canvas.
    # Split the position dimension, never the vocabulary reduction dimension.
    n, width, vocab = logits.shape
    probs, entropy, ids = _compiled_shard_statistics(
        logits.view(2 * n, width // 2, vocab), temperatures.repeat_interleave(2)
    )
    return probs.view_as(logits), entropy.view(n, width), ids.view(n, width)


def _use_split_denoiser_statistics(logits, temperatures):
    return (
        logits.dtype == temperatures.dtype == torch.float32
        and logits.is_contiguous()
        and temperatures.is_contiguous()
        and logits.shape[-1] >= 65536
        and logits.shape[0] * logits.shape[1] >= 32
        and torch.cuda.get_device_capability(logits.device)[0] == 10
    )


def _denoiser_statistics_cuda(logits, temperatures, *, write_soft=False):
    soft_probabilities = None
    if _use_split_denoiser_statistics(logits, temperatures):
        from sglang.kernels.ops.sampling.denoiser_statistics import denoiser_statistics

        if write_soft:
            soft_probabilities = torch.empty_like(logits, dtype=torch.bfloat16)
        result = denoiser_statistics(logits, temperatures, soft_probabilities)
    else:
        result = _compiled_denoiser_statistics(logits, temperatures)
    return *result, soft_probabilities


def _sample_denoiser(probabilities: torch.Tensor, generator: torch.Generator):
    # The exponential-race formulation samples the same categorical distribution
    # as multinomial. Probabilities come from softmax, so multinomial's repeated
    # validation and device-to-host synchronization are unnecessary here.
    noise = torch.empty_like(probabilities).exponential_(1.0, generator=generator)
    if probabilities.is_cuda:
        from sglang.kernels.ops.speculative.row_argmax import div_argmax

        return div_argmax(probabilities, noise)
    return (probabilities / noise).argmax(dim=-1)


class _CanvasExchange:
    """Transpose vocabulary shards to whole canvases, then back for the embedding."""

    def __init__(self, states, group):
        self.group = group
        owners = [[] for _ in range(group.world_size)]
        # A generator belongs to one rank for the lifetime of its canvas.
        fresh = []
        for i, state in enumerate(states):
            if "sample_rank" in state:
                owners[state["sample_rank"]].append(i)
            else:
                fresh.append(i)
        # Assign contiguous runs to avoid two large copies on fresh batches.
        sizes = list(map(len, owners))
        for _ in fresh:
            sizes[sizes.index(min(sizes))] += 1
        rows = iter(fresh)
        for rank, part in enumerate(owners):
            for _ in range(sizes[rank] - len(part)):
                i = next(rows)
                states[i]["sample_rank"] = rank
                part.append(i)
            part.sort()
        self.rows = owners[group.rank_in_group]
        self.counts = sizes
        self.order = [i for part in owners for i in part]
        self.undo = sorted(range(len(states)), key=self.order.__getitem__)
        self.in_order = self.order == list(range(len(states)))

    def gather_logits(self, logits, softcap=None):
        # [batch, block, local_vocab] -> [owned, block, full_vocab].
        tp = self.group.world_size
        _, width, shard = logits.shape
        k = len(self.rows)
        packed = (
            logits if self.in_order else torch.stack([logits[i] for i in self.order])
        )
        received = logits.new_empty((tp * k, width, shard))
        torch.distributed.all_to_all_single(
            received, packed, [k] * tp, self.counts, group=self.group.device_group
        )
        if logits.is_cuda:
            from sglang.kernels.ops.activation.softcap import gathered_softcap_logits

            out = logits.new_empty((k * width, tp * shard), dtype=torch.float32)
            if k:
                gathered_softcap_logits(
                    received.view(tp, k * width, shard), softcap, out
                )
            return out.view(k, width, tp * shard)
        return (
            received.view(tp, k, width, shard)
            .permute(1, 2, 0, 3)
            .reshape(k, width, tp * shard)
        )

    def scatter_probs(self, probs, dtype):
        # Restore the original batch order and the local vocabulary slice
        # before the unchanged BF16 projection and TP reduction.
        tp = self.group.world_size
        k, width, vocab = probs.shape
        shard = vocab // tp
        packed = (
            probs.view(k, width, tp, shard)
            .permute(2, 0, 1, 3)
            .to(dtype=dtype, memory_format=torch.contiguous_format, copy=True)
            .reshape(tp * k, width, shard)
        )
        received = packed.new_empty((len(self.order), width, shard))
        torch.distributed.all_to_all_single(
            received, packed, self.counts, [k] * tp, group=self.group.device_group
        )
        return (
            received if self.in_order else torch.stack([received[i] for i in self.undo])
        )

    def replicate(self, values, *, partitioned=True):
        # Small tensors only. A rank with zero rows still participates.
        out = values.new_zeros((len(self.order), *values.shape[1:]))
        for i, row in enumerate(self.rows):
            out[row].copy_(values[i if partitioned else row])
        return tensor_model_parallel_all_reduce(out)


class _RenoiseBlock(DllmBlock):
    """A request owns its canvas until the final argmax IDs commit."""

    canvas: Optional[dict[str, Any]] = None

    def consume(self, req: Req, tokens: list[int], done: bool) -> bool:
        if not done or not super().consume(req, tokens, done):
            return False
        self.canvas = None
        return True


class Gemma4Renoise(DllmAlgorithm):
    requires_separate_context_encoding = True
    supported_architectures = ("DiffusionGemmaForBlockDiffusion",)
    required_attention_backend = "triton"
    reuse_forward_metadata = True
    supported_attention_backends = ("triton", "fa4")
    capture_input_preparation = True

    @classmethod
    def configure_server_args(cls, server_args: ServerArgs) -> None:
        cfg = resolving_view(server_args)
        if cfg.device not in ("cuda", "xpu"):
            raise ValueError(
                "DiffusionGemma currently supports CUDA/ROCm and Intel XPU GPU "
                "execution only"
            )

        model_config = model_config_of(server_args)
        hf_config = model_config.hf_config
        if cfg.pp_size > 1:
            raise ValueError("DiffusionGemma does not support pipeline parallelism")
        if cfg.dcp_size > 1 or cfg.attn_cp_size > 1:
            raise ValueError("DiffusionGemma does not support context parallelism")
        if model_config.quantization is not None:
            raise ValueError("DiffusionGemma does not support quantized loading")
        if not (
            getattr(hf_config, "tie_word_embeddings", False)
            and getattr(hf_config.text_config, "tie_word_embeddings", False)
        ):
            raise ValueError("DiffusionGemma requires tied word embeddings")

        graph_config = cfg.cuda_graph_config
        if graph_config.prefill.backend == Backend.FULL:
            prefill_backend, _ = attention_backends_of(cfg)
            if prefill_backend != "fa4":
                raise ValueError(
                    "Gemma4Renoise FULL prefill CUDA graphs require prefill "
                    f"backend 'fa4'; got '{prefill_backend}'."
                )
        else:
            graph_config = with_phase(
                graph_config, Phase.PREFILL, backend=Backend.DISABLED
            )
        declare_resolution(
            server_args,
            cls.__name__,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            cuda_graph_config=graph_config,
        )

    @classmethod
    def validate_request(cls, req: Req) -> Optional[str]:
        sp = req.sampling_params
        unsupported = [
            name
            for name, value, default in (
                ("frequency_penalty", sp.frequency_penalty, 0.0),
                ("presence_penalty", sp.presence_penalty, 0.0),
                ("repetition_penalty", sp.repetition_penalty, 1.0),
                ("min_new_tokens", sp.min_new_tokens, 0),
                ("min_p", sp.min_p, 0.0),
                ("sampling_seed", sp.sampling_seed, None),
            )
            if value != default
        ]
        if sp.logit_bias:
            unsupported.append("logit_bias")
        unsupported.extend(
            name
            for name in ("json_schema", "regex", "ebnf", "structural_tag")
            if getattr(sp, name) is not None
        )
        unsupported.extend(
            name
            for name, value in (
                ("return_logprob", req.return_logprob),
                ("top_logprobs_num", req.logprob.top_logprobs_num),
                ("token_ids_logprob", req.logprob.token_ids_logprob),
                (
                    "return_flat_raw_top_logprobs",
                    req.return_flat_raw_top_logprobs,
                ),
                ("custom_logit_processor", req.custom_logit_processor),
                ("return_sampling_mask", req.return_sampling_mask),
            )
            if value
        )
        if not unsupported:
            return None
        return (
            "DiffusionGemma with Gemma4Renoise does not support request-level "
            + ", ".join(unsupported)
            + "; sampling is governed by the renoise schedule."
        )

    def __init__(self, config: DllmConfig):
        super().__init__(config)
        algorithm_config = config.algorithm_config or {}
        if not isinstance(algorithm_config, dict):
            raise ValueError("Gemma4Renoise configuration must be a mapping")

        def section(name: str) -> dict:
            value = algorithm_config.get(name) or {}
            if not isinstance(value, dict):
                raise ValueError(f"{name} must be a mapping")
            return value

        self.max_denoising_steps = algorithm_config.get("max_denoising_steps", 48)
        sampler_config = section("sampler_config")
        self.entropy_bound = sampler_config.get("entropy_bound", 0.1)
        temperature_config = section("temperature_schedule")
        self.t_min = temperature_config.get("t_min", algorithm_config.get("t_min", 0.4))
        self.t_max = temperature_config.get("t_max", algorithm_config.get("t_max", 0.8))
        stopping_config = section("stopping_config")
        # Zero disables adaptive convergence: entropy cannot be negative.
        self.confidence_threshold = stopping_config.get(
            "confidence_threshold",
            algorithm_config.get("confidence_threshold", 0.005),
        )
        self.stability_threshold = stopping_config.get(
            "stability_threshold", algorithm_config.get("stability_threshold", 1)
        )
        self.seed = algorithm_config.get("seed")
        self.vocab_size = None
        self.embed_tokens = None
        self.softcap = None
        self.shard_rows = False
        self._temperature_tables = {}
        self._temperature_buffers = {}
        self._zero_signals = {}
        self.use_temperature_table = algorithm_config.get("use_temperature_table", True)
        self.use_graph_input_preparation = config.capture_input_preparation

        if (
            not isinstance(self.max_denoising_steps, int)
            or self.max_denoising_steps < 1
        ):
            raise ValueError("max_denoising_steps must be at least 1")
        if self.entropy_bound <= 0:
            raise ValueError("entropy_bound must be positive")
        if self.t_min < 0 or self.t_max <= self.t_min:
            raise ValueError("temperature_schedule must satisfy 0 <= t_min < t_max")
        if (
            not isinstance(self.stability_threshold, int)
            or self.stability_threshold < 0
            or self.confidence_threshold < 0
        ):
            raise ValueError("invalid stopping_config")
        if self.seed is not None and not isinstance(self.seed, int):
            raise ValueError("seed must be an integer")

    def run(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        algo_states: Optional[List[Any]] = None,
    ) -> DllmRunOutput:
        if not forward_batch.forward_mode.is_dllm_extend():
            if forward_batch.input_ids.numel() == 0:
                return None, [], None, None, False
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            return out.logits_output, [], None, None, out.can_run_graph

        self._bind_model(model_runner)
        return super().run(model_runner, forward_batch, algo_states)

    def _bind_model(self, model_runner: ModelRunner) -> None:
        self.vocab_size = model_runner.model_config.hf_config.text_config.vocab_size
        self.embed_tokens = model_runner.model.get_input_embeddings()
        processor = getattr(model_runner.model, "logits_processor", None)
        self.softcap = getattr(processor, "final_logit_softcapping", None)
        self.shard_rows = getattr(processor, "shard_renoise_rows", False) is True

    def run_overlap(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        batch: ScheduleBatch,
    ) -> GenerationBatchResult:
        """Keep the noisy canvas with its request until its argmax can commit."""
        from sglang.srt.managers.utils import GenerationBatchResult

        if not forward_batch.forward_mode.is_dllm_extend():
            # A causal context pass only populates KV for the next canvas.
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            for req in batch.reqs:
                req.dllm_block = DllmBlock(done=True)
            return GenerationBatchResult(
                logits_output=out.logits_output,
                next_token_ids=forward_batch.input_ids.new_empty(0),
                dllm_blocks=(),
                can_run_cuda_graph=out.can_run_graph,
            )

        self._bind_model(model_runner)
        blocks = []
        states = []
        for i, req in enumerate(batch.reqs):
            block = req.dllm_block
            if block is None:
                req.dllm_incomplete_ids = req.get_extend_ids()
                req.dllm_block = block = _RenoiseBlock(
                    canvas=self._new_state(forward_batch, i)
                )
            state = block.canvas
            # The proof is valid for this input only. Re-evaluate it every step.
            block.may_finish = state["step"] <= 1 or (
                self.confidence_threshold > 0
                and len(state["history"]) >= self.stability_threshold
            )
            blocks.append(block)
            states.append(state)
        self.prepare_inputs(model_runner, forward_batch, states)
        out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
        done, tokens, ready = self._denoise(
            forward_batch, out.logits_output.full_logits, states, overlap=True
        )
        return GenerationBatchResult(
            logits_output=out.logits_output,
            next_token_ids=tokens,
            dllm_blocks=tuple(blocks),
            dllm_block_done=done,
            dllm_output_ready=ready,
            can_run_cuda_graph=out.can_run_graph,
        )

    def _block_start_list(self, forward_batch: ForwardBatch) -> List[int]:
        return [0] * forward_batch.batch_size

    def max_steps(self, block_size: int) -> int:
        return self.max_denoising_steps

    def _temperature(self, step: int) -> float:
        return self.t_min + (self.t_max - self.t_min) * (
            step / self.max_denoising_steps
        )

    def _request_seed(self, forward_batch: ForwardBatch, index: int) -> int:
        if self.seed is not None:
            return self.seed
        rid = forward_batch.rids[index] if forward_batch.rids else str(index)
        return int.from_bytes(
            hashlib.blake2b(rid.encode(), digest_size=8).digest(), "little"
        )

    def init_step_state(self, forward_batch: ForwardBatch) -> List[Any]:
        return [
            self._new_state(forward_batch, i) for i in range(forward_batch.batch_size)
        ]

    def _new_state(self, forward_batch: ForwardBatch, index: int) -> dict[str, Any]:
        device = forward_batch.input_ids.device
        generator = torch.Generator(device=device)
        generator.manual_seed(self._request_seed(forward_batch, index))
        current = torch.randint(
            self.vocab_size,
            (self.block_size,),
            device=device,
            generator=generator,
        )
        return {
            "step": self.max_denoising_steps,
            "current": current,
            "argmax": current,
            "history": [],
            "self_conditioning": None,
            "generator": generator,
            "finished": False,
        }

    @torch.no_grad()
    def prepare_inputs(
        self,
        model_runner: ModelRunner,
        forward_batch: ForwardBatch,
        states: List[Any],
    ) -> None:
        if self.fdfo or all(
            state["step"] == self.max_denoising_steps for state in states
        ):
            self._write_input_ids(forward_batch, states)

        signals = [state["self_conditioning"] for state in states]
        signal = next((value for value in signals if value is not None), None)
        if signal is not None or self.use_graph_input_preparation:
            weight = self.embed_tokens.weight
            key = (weight.device, weight.dtype, weight.shape[-1])
            if key not in self._zero_signals:
                self._zero_signals[key] = weight.new_zeros(
                    self.block_size, weight.shape[-1]
                )
            zero = self._zero_signals[key]
            shape = (len(states) * self.block_size, weight.shape[-1])
            batched = forward_batch.dllm_input_preparation_state
            if batched is None or batched.shape != shape:
                batched = weight.new_empty(shape)
            torch.stack(
                [zero if value is None else value for value in signals],
                out=batched.view(len(states), self.block_size, -1),
            )
            forward_batch.dllm_input_preparation_state = batched
            signal = batched

        if self.use_graph_input_preparation:
            forward_batch.input_embeds = None
        else:
            forward_batch.input_embeds = model_runner.model.prepare_dllm_input_embeds(
                forward_batch.input_ids, signal
            )

    @staticmethod
    def prepare_graph_inputs(model, input_ids, state):
        return model.prepare_dllm_input_embeds(input_ids, state)

    def _temperatures(self, logits, states):
        if not self.use_temperature_table:
            return logits.new_tensor(
                [self._temperature(state["step"]) for state in states]
            )
        key = (logits.device, logits.dtype)
        if key not in self._temperature_tables:
            self._temperature_tables[key] = logits.new_tensor(
                [
                    self._temperature(step)
                    for step in range(self.max_denoising_steps + 1)
                ]
            )
        table = self._temperature_tables[key]
        if len(states) == 1:
            step = states[0]["step"]
            return table[step : step + 1]
        buffer_key = (*key, len(states))
        if buffer_key not in self._temperature_buffers:
            self._temperature_buffers[buffer_key] = logits.new_empty(len(states))
        return torch.stack(
            [table[state["step"]] for state in states],
            out=self._temperature_buffers[buffer_key],
        )

    def _write_input_ids(self, forward_batch: ForwardBatch, states: List[Any]) -> None:
        torch.stack(
            [state["current"] for state in states],
            out=forward_batch.input_ids.view(len(states), self.block_size),
        )

    def _soft_embeddings(self, probabilities: torch.Tensor) -> torch.Tensor:
        weight = self.embed_tokens.weight
        sharded = isinstance(self.embed_tokens, VocabParallelEmbedding)
        if sharded:
            shard = self.embed_tokens.shard_indices
            start, end = shard.org_vocab_start_index, shard.org_vocab_end_index
            # Slice before casting: only materialize this rank's vocabulary.
            if probabilities.shape[-1] == self.vocab_size:
                probabilities = probabilities[..., start:end]
            weight = weight[: end - start]
        probabilities = probabilities.to(weight.dtype)
        soft_embeds = torch.matmul(probabilities, weight)
        if sharded and self.embed_tokens.tp_size > 1:
            soft_embeds = tensor_model_parallel_all_reduce(soft_embeds)
        scale = torch.as_tensor(
            self.embed_tokens.embed_scale, dtype=weight.dtype, device=weight.device
        )
        return soft_embeds * scale

    def _statistics(self, logits, states, batch_size):
        if not states:
            # A rank with no local rows still joins the following collectives.
            empty = logits.new_empty(logits.shape[:2])
            return logits, empty, empty.long(), None
        temperatures = self._temperatures(logits, states)
        if not logits.is_cuda:
            return (*_denoiser_statistics(logits, temperatures), None)
        if (
            self.shard_rows
            and batch_size > 1
            and self.block_size % 2 == 0
            and not _use_split_denoiser_statistics(logits, temperatures)
        ):
            return (*_shard_statistics(logits, temperatures), None)
        return _denoiser_statistics_cuda(
            logits,
            temperatures,
            write_soft=(
                self.embed_tokens.weight.dtype == torch.bfloat16
                and getattr(self.embed_tokens, "tp_size", 1) == 1
            ),
        )

    def step(
        self,
        forward_batch: ForwardBatch,
        full_logits: torch.Tensor,
        states: List[Any],
    ) -> List[bool]:
        if all(state["finished"] for state in states):
            self._write_input_ids(forward_batch, states)
            return [True] * len(states)

        return self._denoise(forward_batch, full_logits, states, overlap=False)

    def _denoise(self, forward_batch, logits, states, *, overlap):
        logits = logits.view(len(states), self.block_size, -1)
        layout = (
            _CanvasExchange(states, get_parallel().tp_group)
            if self.shard_rows
            else None
        )
        partitioned = layout is not None and logits.shape[-1] != self.vocab_size
        local_states = states
        if partitioned:
            logits = layout.gather_logits(logits, self.softcap)
            local_states = [states[i] for i in layout.rows]
        probabilities, token_entropies, argmax_tokens, soft_probabilities = (
            self._statistics(logits, local_states, len(states))
        )
        mean_entropy = token_entropies.mean(dim=-1)
        if layout is not None:
            # Keep one authority for each stop decision even after a gather.
            # A divergent stop would desynchronize subsequent collectives.
            mean_entropy = layout.replicate(mean_entropy, partitioned=partitioned)
            argmax_tokens = layout.replicate(argmax_tokens, partitioned=partitioned)
        confident = mean_entropy < self.confidence_threshold
        finished = []
        active = []
        for index, state in enumerate(states):
            if state["finished"]:
                continue
            active.append(index)
            argmax = argmax_tokens[index]
            history = state["history"]
            if self.stability_threshold == 0:
                stable = torch.ones((), dtype=torch.bool, device=logits.device)
            elif len(history) == self.stability_threshold:
                previous = history[0] if len(history) == 1 else torch.stack(history)
                stable = (previous == argmax).all()
            else:
                stable = torch.zeros((), dtype=torch.bool, device=logits.device)
            history.append(argmax)
            if len(history) > self.stability_threshold:
                history.pop(0)
            state["step"] -= 1
            state["argmax"] = argmax
            finished.append((stable & confident[index]) | (state["step"] == 0))

        # Only argmax IDs can commit. Read them and the stop bits on the
        # copy stream while the forward stream builds the next noisy canvas.
        ready = None
        if overlap:
            done_device = torch.stack(finished)
            if logits.is_cuda:
                ready = torch.cuda.Event()
                ready.record()
            # All ranks enqueue the same collectives, even for rows that may
            # finish. A later host decision only controls the next admission.
            needs_signal = any(row["step"] > 0 for row in states)
            if not needs_signal:
                return done_device, argmax_tokens, ready

        self._sample_canvas(
            states, token_entropies, probabilities, layout, partitioned=partitioned
        )
        if not overlap:
            done = [state["finished"] for state in states]
            for index, value in zip(active, torch.stack(finished).tolist()):
                states[index]["finished"] = value
                done[index] = value
            needs_signal = not all(done)

        soft_embeds = None
        if needs_signal:
            if partitioned:
                soft_probabilities = layout.scatter_probs(
                    probabilities, self.embed_tokens.weight.dtype
                )
            soft = (
                soft_probabilities if soft_probabilities is not None else probabilities
            )
            soft_embeds = self._soft_embeddings(soft.flatten(0, 1)).view(
                len(states), self.block_size, -1
            )
        for index in active:
            state = states[index]
            if state["finished"]:
                state["current"] = state["argmax"]
                state["self_conditioning"] = None
            elif soft_embeds is not None:
                state["self_conditioning"] = soft_embeds[index]
        if overlap:
            return done_device, argmax_tokens, ready
        self._write_input_ids(forward_batch, states)
        return done

    def _sample_canvas(
        self, states, token_entropies, probabilities, layout=None, *, partitioned=False
    ):
        sorted_entropy, indices = torch.sort(token_entropies, dim=-1)
        cumulative_entropy = torch.cumsum(sorted_entropy, dim=-1)
        sorted_selected = cumulative_entropy - sorted_entropy <= self.entropy_bound
        selected = torch.zeros_like(sorted_selected).scatter(
            -1, indices, sorted_selected
        )
        # Only the owner advances a request's RNG. After a small-batch gather,
        # it must still draw exactly once even if the batch changed order.
        rows = layout.rows if layout is not None else range(len(states))
        if layout is not None:
            ids = selected.new_zeros((len(rows), self.block_size), dtype=torch.long)
        for i, row in enumerate(rows):
            state = states[row]
            if state["finished"]:
                continue
            index = i if partitioned else row
            generator = state["generator"]
            denoiser = _sample_denoiser(probabilities[index], generator)
            random_canvas = torch.randint(
                self.vocab_size,
                (self.block_size,),
                device=probabilities.device,
                generator=generator,
            )
            sampled = torch.where(selected[index], denoiser, random_canvas)
            if layout is None:
                state["current"] = sampled
            else:
                ids[i].copy_(sampled)
        if layout is not None:
            ids = layout.replicate(ids)
            for state, row in zip(states, ids.unbind(), strict=True):
                # Finished rows skipped sampling and have only zeros in ids.
                if not state["finished"]:
                    state["current"] = row


Algorithm = Gemma4Renoise
