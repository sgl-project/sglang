"""Greedy one-call drafting and causal verification for distilled Sigma."""

from dataclasses import replace

import torch

from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.dllm.algorithm.sigma import (
    sigma_noise_generators,
    validate_sigma_config_keys,
    validate_sigma_request,
)
from sglang.srt.model_executor.cuda_graph_config import Backend, Phase, with_phase
from sglang.srt.model_executor.forward_mode import ForwardMode


def accept_sigma_drafts(drafts, first_predictions, verify_predictions):
    """Return each matching draft prefix and the next greedy AR token."""
    predictions = torch.cat((first_predictions[:, None], verify_predictions), dim=1)
    accepted = drafts.eq(predictions[:, :-1]).cumprod(dim=1).sum(dim=1, keepdim=True)
    tokens = torch.cat((drafts, predictions[:, -1:]), dim=1)
    tokens.scatter_(1, accepted, predictions.gather(1, accepted))
    lengths = accepted.squeeze(1).tolist()
    return [
        row[: count + 1] for row, count in zip(tokens, lengths, strict=True)
    ], lengths


class SigmaSelfSpec(DllmAlgorithm):
    supported_architectures = ("NemotronLabsSigmaModel",)
    requires_separate_context_encoding = True
    commits_verified_prefix = True
    required_attention_backend = "triton"

    @classmethod
    def configure_server_args(cls, server_args):
        args = resolving_view(server_args)
        model = model_config_of(server_args)
        config, generation = model.hf_config, model.hf_generation_config
        if (
            not getattr(config, "include_ar_head", False)
            or getattr(config, "native_family", None) != "phased_dmd"
            or getattr(config, "block_size", None) != 32
            or getattr(generation, "decoding", None) != "self_speculative"
            or getattr(generation, "draft_width", None) != 32
            or getattr(generation, "diffusion_calls_per_round", None) != 1
        ):
            raise ValueError(
                "SigmaSelfSpec requires a 32-position, one-call self-spec checkpoint"
            )
        if args.tp_size != 1 or args.pp_size != 1 or model.dtype != torch.bfloat16:
            raise ValueError("SigmaSelfSpec requires TP1, PP1 and BF16")
        if (
            args.max_running_requests is not None
            and not 1 <= args.max_running_requests <= 4
        ):
            raise ValueError("SigmaSelfSpec supports one to four running requests")
        if args.speculative_algorithm is not None:
            raise ValueError("SigmaSelfSpec provides its own speculative decoding")

        graphs = with_phase(
            args.cuda_graph_config, Phase.DECODE, backend=Backend.DISABLED
        )
        declare_resolution(
            server_args,
            cls.__name__,
            dllm_fdfo=False,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
            cuda_graph_config=with_phase(
                graphs, Phase.PREFILL, backend=Backend.DISABLED
            ),
        )

    @classmethod
    def validate_algorithm_config(cls, options):
        flags = ("fuse_bonus_draft", "draft_cuda_graphs", "verify_cuda_graphs")
        validate_sigma_config_keys(
            cls.__name__, options, (*flags, "graph_cache_limit", "radix_prefix_reuse")
        )
        if options.get("radix_prefix_reuse", False) is not False:
            raise ValueError("SigmaSelfSpec requires radix_prefix_reuse=false")
        for key in flags:
            if type(options.get(key, False)) is not bool:
                raise ValueError(f"SigmaSelfSpec {key} must be a boolean")
        limit = options.get("graph_cache_limit", 24)
        if type(limit) is not int or not 1 <= limit <= 32:
            raise ValueError(
                "SigmaSelfSpec graph_cache_limit must be an integer in [1, 32]"
            )

    @classmethod
    def validate_request(cls, req):
        error = validate_sigma_request(req, cls.__name__)
        if error is not None:
            return error
        if req.sampling_params.top_k != 1:
            return "SigmaSelfSpec requires greedy sampling (temperature=0 or top_k=1)."
        if (
            not req.origin_input_ids
            or req.input_embeds is not None
            or req.positional_embed_overrides is not None
            or req.bidir_prefix_len >= 0
            or req.return_hidden_states
        ):
            return "SigmaSelfSpec requires a nonempty causal token prompt and returns token IDs."
        return None

    def __init__(self, config):
        super().__init__(config)
        self.validate_algorithm_config(config.algorithm_config)
        self.fuse_bonus_draft = config.fuse_bonus_draft
        self.draft_cuda_graphs = config.algorithm_config.get("draft_cuda_graphs", False)
        self.verify_cuda_graphs = config.algorithm_config.get(
            "verify_cuda_graphs", False
        )
        if type(self.block_size) is not int or self.block_size != 32:
            raise ValueError(
                "SigmaSelfSpec requires block_size=32 and radix prefix reuse off"
            )

    def run(self, model_runner, batch, algo_states=None):
        if not batch.input_ids.numel():
            return None, [], None, None, False

        model = model_runner.model
        if not batch.forward_mode.is_dllm_extend():
            output = model_runner.forward(batch).logits_output
            tails = output.hidden_states.index_select(
                0, batch.extend_seq_lens.cumsum(0) - 1
            )
            predictions = model.ar_head(tails).argmax(-1)
            states = list(
                zip(batch.seq_lens_cpu.tolist(), predictions.unbind(), strict=True)
            )
            return None, [], None, states, False

        width = batch.extend_seq_lens_cpu[0]
        fused = self.fuse_bonus_draft and width == self.block_size + 1
        if width != self.block_size + int(fused) or any(
            length != width for length in batch.extend_seq_lens_cpu
        ):
            raise RuntimeError("SigmaSelfSpec requires equal draft widths in a batch")
        if not fused:
            if not algo_states or any(
                state is None or state[0] != prefix_len
                for state, prefix_len in zip(
                    algo_states, batch.extend_prefix_lens_cpu, strict=True
                )
            ):
                raise RuntimeError(
                    "SigmaSelfSpec requires an AR prediction for its clean prefix"
                )
            first_predictions = torch.stack([state[1] for state in algo_states])
        z = torch.stack(
            [
                torch.randn(
                    (self.block_size, model.config.embed_dim),
                    dtype=torch.float64,
                    device=batch.input_ids.device,
                    generator=generator,
                )
                for generator in sigma_noise_generators(batch, prefix_offset=int(fused))
            ]
        )
        gamma = model.gamma_bounds[1].double()
        embeddings, _ = model.prepare_latents(z, gamma, None)
        if self.draft_cuda_graphs or self.verify_cuda_graphs:
            model.begin_sigma_block(False)
        draft_batch = replace(
            batch,
            input_embeds=embeddings.flatten(0, 1),
            sigma_self_spec_graph="draft" if self.draft_cuda_graphs else None,
        )
        if fused:
            bonus_ids = batch.input_ids.view(-1, width)[:, :1]
            draft_batch.input_embeds = torch.cat(
                (model.embed_tokens(bonus_ids), embeddings), dim=1
            ).flatten(0, 1)
            # The bonus is causal. Only the 32 draft queries see the full block.
            draft_batch.forward_mode = ForwardMode.EXTEND
            draft_batch.bidir_blocks = [
                (prefix + 1, prefix + width) for prefix in batch.extend_prefix_lens_cpu
            ]
        hidden = model_runner.forward(draft_batch).logits_output.hidden_states
        if fused:
            hidden = hidden.view(batch.batch_size, width, -1)
            first_predictions = model.ar_head(hidden[:, 0]).argmax(-1)
            hidden = hidden[:, 1:].flatten(0, 1)
        logits, _ = model.readout(hidden, z.flatten(0, 1), gamma, output_mode="logits")
        drafts = logits.argmax(-1).view(batch.batch_size, self.block_size)

        # The causal pass overwrites the noisy draft KV at the same slots.
        verify_batch = replace(
            batch,
            forward_mode=ForwardMode.EXTEND,
            input_ids=drafts.flatten(),
            sigma_self_spec_graph="verify" if self.verify_cuda_graphs else None,
        )
        if fused:
            # The bonus is now part of the clean prefix and is never overwritten.
            verify_batch.positions = batch.positions.view(-1, width)[:, 1:].reshape(-1)
            verify_batch.extend_prefix_lens = batch.extend_prefix_lens + 1
            verify_batch.extend_prefix_lens_cpu = [
                n + 1 for n in batch.extend_prefix_lens_cpu
            ]
            verify_batch.extend_seq_lens = batch.extend_seq_lens - 1
            verify_batch.extend_seq_lens_cpu = [self.block_size] * batch.batch_size
            verify_batch.extend_start_loc = (
                torch.arange(batch.batch_size, dtype=torch.int32, device=drafts.device)
                * self.block_size
            )
            verify_batch.extend_num_tokens = drafts.numel()
            verify_batch._init_num_token_non_padded(
                device=drafts.device, is_draft_worker=False
            )
            batch.iteration_ids.bind(
                verify_batch, model_runner.runner_ids, cols=slice(1, None)
            )
        hidden = model_runner.forward(verify_batch).logits_output.hidden_states
        verify_predictions = model.ar_head(hidden).argmax(-1).view_as(drafts)
        tokens, accepted = accept_sigma_drafts(
            drafts, first_predictions, verify_predictions
        )
        return None, tokens, accepted, None, False


Algorithm = SigmaSelfSpec
