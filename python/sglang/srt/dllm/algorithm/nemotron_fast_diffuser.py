# Copyright 2026 SGLang Team
# Licensed under the Apache License, Version 2.0.
"""Greedy block diffusion with a causal next-token seed."""

import math
from decimal import Decimal, localcontext

import torch

from sglang.kernels.ops.sampling import nemotron_diffusion_step
from sglang.srt.arg_groups.model_override_base import model_config_of, resolving_view
from sglang.srt.arg_groups.overrides import declare_resolution
from sglang.srt.dllm.algorithm.base import DllmAlgorithm
from sglang.srt.runtime_context import attn_dp_enabled_of, get_platform
from sglang.srt.utils.device import get_device_sm, local_worker_gpu_id

_INV_LN2 = 1.4426950408889634
_LN2_HI = 0.6931471805599453
_LN2_LO = 2.3190468138462996e-17
_EXP_UNDERFLOW = -745.1332191019412
_DEKKER = 134217729.0
_EXP_TAIL_C = (
    1.5619206968586225e-16,
    2.8114572543455206e-15,
    4.779477332387385e-14,
    7.647163731819816e-13,
    1.1470745597729725e-11,
    1.6059043836821613e-10,
    2.08767569878681e-09,
)
_EXP_DD_C = (
    (2.505210838544172e-08, -1.448814070935912e-24),
    (2.755731922398589e-07, 2.3767714622250297e-23),
    (2.7557319223985893e-06, -1.858393274046472e-22),
    (2.48015873015873e-05, 2.1511947866775882e-23),
    (0.0001984126984126984, 1.7209558293420705e-22),
    (0.001388888888888889, -5.300543954373577e-20),
    (0.008333333333333333, 1.1564823173178714e-19),
    (0.041666666666666664, 2.3129646346357427e-18),
    (0.16666666666666666, 9.25185853854297e-18),
    (0.5, 0.0),
    (1.0, 0.0),
    (1.0, 0.0),
)


def _two_sum_t(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    s = a + b
    v = s - a
    e = (a - (s - v)) + (b - v)
    return s, e


def _two_prod_t(a: torch.Tensor, b: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    p = a * b
    ca = _DEKKER * a
    ah = ca - (ca - a)
    al = a - ah
    cb = _DEKKER * b
    bh = cb - (cb - b)
    bl = b - bh
    e = ((ah * bh - p) + ah * bl + al * bh) + al * bl
    return p, e


def _dd_add_t(a_hi, a_lo, b_hi, b_lo):
    s, e0 = _two_sum_t(a_hi, b_hi)
    e = e0 + a_lo + b_lo
    hi = s + e
    lo = e - (hi - s)
    return hi, lo


def _dd_mul_t(a_hi, a_lo, b_hi, b_lo):
    p, e0 = _two_prod_t(a_hi, b_hi)
    e = e0 + a_hi * b_lo + a_lo * b_hi
    hi = p + e
    lo = e - (hi - p)
    return hi, lo


def _dd_exp_cpu(d: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(d)
    one = torch.ones_like(d)
    underflow = d < _EXP_UNDERFLOW
    zero_in = d == 0.0
    dc = torch.where(underflow | zero_in, z, d)

    k_f = torch.round(dc * _INV_LN2)
    p_hi, p_e = _two_prod_t(k_f, torch.full_like(dc, _LN2_HI))
    p_lo = p_e + k_f * _LN2_LO
    r_hi, r_lo = _dd_add_t(dc, z, -p_hi, -p_lo)

    tail = torch.full_like(r_hi, _EXP_TAIL_C[0])
    for c in _EXP_TAIL_C[1:]:
        tail = tail * r_hi + c

    acc_hi = tail
    acc_lo = z
    for c_hi, c_lo in _EXP_DD_C:
        acc_hi, acc_lo = _dd_mul_t(acc_hi, acc_lo, r_hi, r_lo)
        acc_hi, acc_lo = _dd_add_t(acc_hi, acc_lo, c_hi, c_lo)

    k_i = k_f.to(torch.int32)
    is_sub = (k_i <= -1022) & torch.isfinite(dc)
    k_norm = torch.where(is_sub, k_i + 54, k_i)
    scale = torch.ldexp(one, k_norm)
    res = (acc_hi + acc_lo) * scale
    if is_sub.any():
        with localcontext() as ctx:
            ctx.prec = 50
            for idx in torch.nonzero(is_sub, as_tuple=False).flatten().tolist():
                res[idx] = float(Decimal.from_float(float(d[idx].item())).exp())
    return torch.where(zero_in, one, torch.where(underflow, z, res))


def _exact_exp_f64(x: float) -> float:
    if math.isnan(x):
        return math.nan
    if x == 0.0:
        return 1.0
    if x < _EXP_UNDERFLOW:
        return 0.0
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal.from_float(x).exp())


def _exact_log_f64(x: float) -> float:
    if x == math.inf:
        return math.inf
    if not math.isfinite(x) or x <= 0.0:
        return math.nan
    with localcontext() as ctx:
        ctx.prec = 50
        return float(Decimal.from_float(x).ln())


class NemotronFastDiffuser(DllmAlgorithm):
    supported_architectures = ("NemotronLabsDiffusionModel",)
    requires_separate_context_encoding = True
    required_attention_backend = "flashinfer"
    supported_attention_backends = ("flashinfer", "fa4")
    STREAMING_SESSION_UNSUPPORTED_MSG = (
        "NemotronFastDiffuser does not support streaming sessions. "
        "Open an ordinary session (streaming=false) for multi-turn state, "
        "or omit the session and pass stream=true for streamed output."
    )

    @staticmethod
    def _assigned_gpu_ids(cfg) -> list[int]:
        tp_per_node = max(cfg.tp_size // cfg.nnodes, 1)
        dp_stride = cfg.tp_size * cfg.pp_size * cfg.gpu_id_step
        return [
            local_worker_gpu_id(
                cfg.base_gpu_id,
                cfg.gpu_id_step,
                tp_per_node,
                tp_rank,
                dp_gpu_offset=dp_rank * dp_stride,
            )
            for dp_rank in range(cfg.dp_size)
            for tp_rank in range(tp_per_node)
        ]

    @classmethod
    def validate_worker_device(cls, server_args, gpu_id: int):
        platform = get_platform()
        if not platform.is_cuda or platform.is_hip or platform.is_sail:
            raise ValueError("NemotronFastDiffuser requires an NVIDIA CUDA GPU")
        cfg = resolving_view(server_args)
        effective_backend = cfg.prefill_attention_backend or cfg.attention_backend
        if effective_backend == "fa4":
            check_id = (
                0
                if cfg.use_ray
                and torch.cuda.is_available()
                and gpu_id >= torch.cuda.device_count() == 1
                else gpu_id
            )
            if get_device_sm(check_id) < 90:
                raise ValueError(
                    "NemotronFastDiffuser with FA4 requires Hopper (SM90) or newer GPUs. "
                    "Use --attention-backend flashinfer on older CUDA GPUs"
                )

    @classmethod
    def configure_server_args(cls, server_args):
        cfg = resolving_view(server_args)
        platform = get_platform()
        if (
            cfg.device != "cuda"
            or platform.is_hip
            or platform.is_sail
            or (not platform.is_cuda and not cfg.use_ray)
        ):
            raise ValueError("NemotronFastDiffuser requires an NVIDIA CUDA GPU")
        if not cfg.dllm_fdfo:
            raise ValueError("NemotronFastDiffuser requires FDFO scheduling")
        if cfg.pp_size > 1 or cfg.dcp_size > 1 or cfg.attn_cp_size > 1:
            raise ValueError("NemotronFastDiffuser does not support PP or CP")
        if attn_dp_enabled_of(cfg):
            raise ValueError("NemotronFastDiffuser does not support attention DP")
        if cfg.enable_lora or model_config_of(server_args).quantization is not None:
            raise ValueError(
                "NemotronFastDiffuser does not support LoRA or quantized weights"
            )
        if cfg.speculative_algorithm is not None or cfg.enable_two_batch_overlap:
            raise ValueError(
                "NemotronFastDiffuser does not support speculative or two-batch overlap decoding"
            )
        if cfg.enable_strict_thinking:
            raise ValueError(
                "NemotronFastDiffuser does not support --enable-strict-thinking "
                "because it does not support grammar decoding"
            )
        effective_backend = cfg.prefill_attention_backend or cfg.attention_backend
        if cfg.decode_attention_backend not in (None, effective_backend):
            raise ValueError(
                "NemotronFastDiffuser denoises with the prefill attention backend. "
                "Use --attention-backend or --prefill-attention-backend to choose it"
            )
        if effective_backend == "fa4" and not cfg.use_ray:
            device_sms = [
                get_device_sm(gpu_id) for gpu_id in cls._assigned_gpu_ids(cfg)
            ]
            if any(sm < 90 for sm in device_sms):
                raise ValueError(
                    "NemotronFastDiffuser with FA4 requires Hopper (SM90) or newer GPUs. "
                    "Use --attention-backend flashinfer on older CUDA GPUs"
                )
        declare_resolution(
            server_args,
            cls.__name__,
            disable_radix_cache=True,
            chunked_prefill_size=-1,
        )

    @classmethod
    def validate_request(cls, req):
        if req.session is not None and req.session.streaming:
            return cls.STREAMING_SESSION_UNSUPPORTED_MSG
        sp = req.sampling_params
        if (
            sp.top_k != 1
            or sp.frequency_penalty != 0
            or sp.presence_penalty != 0
            or sp.repetition_penalty != 1
            or sp.min_new_tokens != 0
            or sp.min_p != 0
            or sp.logit_bias
            or sp.json_schema is not None
            or sp.regex is not None
            or sp.ebnf is not None
            or sp.structural_tag is not None
            or req.grammar is not None
            or req.custom_logit_processor
            or req.return_logprob
            or req.return_sampling_mask
            or req.return_hidden_states
            or req.token_indices_to_pool is not None
            or req.multi_item_delimiter_indices is not None
        ):
            return "NemotronFastDiffuser supports greedy decoding without penalties, grammars, custom processors, logprobs, prompt readouts or hidden states. Use temperature=0"
        return None

    @staticmethod
    def validate_algorithm_config(options):
        if not isinstance(options, dict):
            raise ValueError("The dLLM algorithm config must be a YAML mapping")
        unknown = options.keys() - {"block_size", "threshold"}
        if unknown:
            raise ValueError(
                f"Unknown NemotronFastDiffuser options: {sorted(str(k) for k in unknown)}"
            )
        threshold = options.get("threshold", 0.9)
        if (
            isinstance(threshold, bool)
            or not isinstance(threshold, (int, float))
            or not 0 <= threshold <= 1
            or not math.isfinite(threshold)
        ):
            raise ValueError("threshold must be between 0 and 1")
        return threshold

    def __init__(self, config):
        super().__init__(config)
        self.threshold = self.validate_algorithm_config(config.algorithm_config)
        if (
            isinstance(self.mask_id, bool)
            or not isinstance(self.mask_id, int)
            or self.mask_id < 0
        ):
            raise ValueError("NemotronFastDiffuser mask_id must be an integer >= 0")
        if (
            isinstance(self.block_size, bool)
            or not isinstance(self.block_size, int)
            or self.block_size < 2
        ):
            raise ValueError("NemotronFastDiffuser block_size must be an integer >= 2")

    def run(self, model_runner, forward_batch, algo_states=None):
        if not forward_batch.forward_mode.is_dllm_extend():
            out = model_runner.forward(forward_batch, pp_proxy_tensors=None)
            next_logits = out.logits_output.next_token_logits
            if next_logits is None:
                raise RuntimeError(
                    "NemotronFastDiffuser context pass did not return next_token_logits"
                )
            seeds = next_logits.argmax(dim=-1)
            states = [{"seed": seed, "started": False} for seed in seeds]
            return out.logits_output, [], None, states, out.can_run_graph
        if algo_states is None or any(state is None for state in algo_states):
            raise RuntimeError(
                "NemotronFastDiffuser is missing its causal context seed"
            )
        return super().run(model_runner, forward_batch, algo_states)

    def prepare_inputs(self, model_runner, forward_batch, states):
        blocks = forward_batch.input_ids.view(-1, self.block_size)
        for block, state in zip(blocks, states):
            if not state["started"]:
                block.fill_(self.mask_id)
                block[0] = state["seed"]
                state["started"] = True

        forward_batch.input_embeds = model_runner.model.get_input_embeddings()(
            forward_batch.input_ids
        )

    def _exact_slot_fp64(self, row_logits):
        row = row_logits.to(device="cpu", dtype=torch.float64, copy=True)
        mask_logit = float(row[self.mask_id].item())
        row[self.mask_id] = -torch.inf
        best_val, pred = row.max(dim=-1)
        pred_id = int(pred.item())
        if pred_id == self.mask_id:
            pred_id = 1 if self.mask_id == 0 else 0
        best_logit = float(best_val.item())
        if math.isnan(best_logit) or math.isnan(mask_logit):
            max_logit = math.nan
        else:
            max_logit = best_logit if best_logit >= mask_logit else mask_logit
        row[self.mask_id] = mask_logit
        row.sub_(max_logit)
        sum_exp = math.fsum(_dd_exp_cpu(row).tolist())
        gap = best_logit - max_logit
        log_conf = gap - _exact_log_f64(sum_exp)
        if self.threshold >= torch.finfo(torch.float64).tiny:
            above = (_exact_exp_f64(gap) / sum_exp) >= self.threshold
        elif gap <= -746.0 or not math.isfinite(gap) or not math.isfinite(sum_exp):
            above = False
        else:
            with localcontext() as ctx:
                ctx.prec = 50
                above = Decimal.from_float(gap).exp() >= (
                    Decimal.from_float(self.threshold) * Decimal.from_float(sum_exp)
                )
        return pred_id, log_conf, above

    def _step_row_exact_or_cpu(
        self,
        row_logits,
        row_blk,
        row_pred,
        row_prob,
        lo,
        hi,
        half_hi,
        eps,
    ):
        best_pos = -1
        best_p = -1.0
        second_p = -1.0
        clear_commits = []
        exact_slots = []
        for j, (tok, pr, p) in enumerate(zip(row_blk, row_pred, row_prob)):
            if tok != self.mask_id:
                continue
            if (
                pr == self.mask_id
                or not math.isfinite(p)
                or p < 0.0
                or p > 1.0
                or lo <= p <= hi
            ):
                exact_slots.append(j)
                continue
            if p > hi:
                clear_commits.append(j)
            if p > best_p:
                second_p = best_p
                best_p = p
                best_pos = j
            elif p > second_p:
                second_p = p

        resolved_clear = []
        fallback_all = False
        for j in clear_commits:
            pr = row_pred[j]
            if row_prob[j] <= half_hi:
                pr = int(row_logits[j].argmax().item())
                if pr == self.mask_id:
                    exact_slots.append(j)
                    continue
            resolved_clear.append((j, pr))

        if resolved_clear:
            for j, pr in resolved_clear:
                row_blk[j] = pr
            for j in exact_slots:
                pr, _, above = self._exact_slot_fp64(row_logits[j])
                if above:
                    row_blk[j] = pr
            return self.mask_id not in row_blk

        if not exact_slots and best_pos >= 0 and (best_p - second_p) > 2.0 * eps:
            pr = row_pred[best_pos]
            if best_p <= half_hi:
                pr = int(row_logits[best_pos].argmax().item())
                if pr == self.mask_id:
                    fallback_all = True
            if not fallback_all:
                row_blk[best_pos] = pr
                return self.mask_id not in row_blk

        if exact_slots or best_pos >= 0:
            exact_set = set(exact_slots)
            first_masked = next(
                j for j, tok in enumerate(row_blk) if tok == self.mask_id
            )
            candidates = [
                j
                for j, tok in enumerate(row_blk)
                if tok == self.mask_id
                and (
                    fallback_all
                    or best_pos < 0
                    or j in exact_set
                    or row_prob[j] >= best_p - 2.0 * eps
                )
            ]
            first_is_nan = False
            first_pred = -1
            forced_pos = -1
            forced_pred = -1
            forced_score = -math.inf
            any_above = False
            for j in candidates:
                pr, log_conf, above = self._exact_slot_fp64(row_logits[j])
                score = (
                    -torch.finfo(torch.float64).max
                    if log_conf == -math.inf
                    else log_conf
                )
                if j == first_masked and math.isnan(score):
                    first_is_nan = True
                    first_pred = pr
                elif not math.isnan(score) and (forced_pos < 0 or score > forced_score):
                    forced_pos = j
                    forced_pred = pr
                    forced_score = score
                if above:
                    row_blk[j] = pr
                    any_above = True
            if not any_above:
                if first_is_nan:
                    row_blk[first_masked] = first_pred
                elif forced_pos >= 0:
                    row_blk[forced_pos] = forced_pred
        return self.mask_id not in row_blk

    def step(self, forward_batch, full_logits, states):
        blocks = forward_batch.input_ids.view(-1, self.block_size)
        vocab_size = full_logits.shape[-1]
        logits = full_logits.view(-1, self.block_size, vocab_size)
        # Committing the mask token would leave its slot masked indefinitely.
        if self.threshold == 0:
            masked_logits = logits.clone()
            masked_logits[..., self.mask_id] = -torch.inf
            _, predictions = masked_logits.max(dim=-1)
            fallback_id = 1 if self.mask_id == 0 else 0
            predictions = torch.where(
                predictions == self.mask_id, fallback_id, predictions
            )
            blocks.copy_(torch.where(blocks == self.mask_id, predictions, blocks))
            return (blocks != self.mask_id).all(dim=-1).tolist()

        logits_2d = full_logits.view(-1, vocab_size)
        if (
            blocks.is_cuda
            and blocks.is_contiguous()
            and logits_2d.is_cuda
            and logits_2d.dtype in (torch.float16, torch.bfloat16, torch.float32)
        ):
            status_list = nemotron_diffusion_step(
                blocks, logits_2d, self.mask_id, self.threshold
            )
            return [s == 1 for s in status_list]

        confidence, predictions = logits.softmax(dim=-1).max(dim=-1)
        u_acc = torch.finfo(torch.float32).eps
        u_out = torch.finfo(logits.dtype).eps
        raw = (vocab_size + 4) * (0.5 * u_acc)
        eps = (raw / (1.0 - 2.0 * raw) + u_out + 2.0 * u_acc) if raw < 0.25 else 1.0
        lo = self.threshold - eps
        hi = self.threshold + eps
        half_hi = 0.5 + eps
        blocks_cpu = blocks.tolist()
        preds_cpu = predictions.tolist()
        probs_cpu = confidence.tolist()
        done = [
            self._step_row_exact_or_cpu(
                logits[i], row_blk, row_pred, row_prob, lo, hi, half_hi, eps
            )
            for i, (row_blk, row_pred, row_prob) in enumerate(
                zip(blocks_cpu, preds_cpu, probs_cpu)
            )
        ]
        blocks.copy_(torch.tensor(blocks_cpu, dtype=blocks.dtype))
        return done


Algorithm = NemotronFastDiffuser
