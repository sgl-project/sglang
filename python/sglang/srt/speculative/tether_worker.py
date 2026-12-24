# SPDX-License-Identifier: Apache-2.0
"""Qwen4 Tether block verification using the target’s KV and GDN pools."""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F
import triton
import triton.language as tl
from safetensors.torch import load_file

from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    _prepare_dflash_mamba_commit,
    compute_dflash_correct_drafts_and_bonus,
)
from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.environ import envs
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_batch_info import ForwardBatch
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import (
    get_exec,
    get_parallel,
    get_schedule,
    get_spec,
    mamba_track_grid,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.dflash_utils import (
    apply_dflash_simulated_acceptance,
    block_accept_tokens,
    compute_dflash_sampling_correct_drafts_and_bonus,
    is_dflash_sampling_verify_available,
)
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.speculative.spec_utils import (
    SIMULATE_ACC_LEN,
    SIMULATE_ACC_METHOD,
    SIMULATE_ACC_TOKEN_MODE,
    check_simulate_acc_token_mode,
    simulated_acc_len_generator,
)
from sglang.srt.speculative.tether_model import (
    Qwen4TetherConfig,
    Qwen4TetherModel,
    compute_qwen4_ple_ngram_ids,
)
from sglang.srt.utils import async_h2d, is_cuda

logger = logging.getLogger(__name__)


@triton.jit
def _dequant_fp4_e2m1_nibble(code_byte, is_high, scale_byte):
    nib = tl.where(is_high, code_byte >> 4, code_byte & 15).to(tl.int32)
    e = (nib >> 1) & 3
    man = (nib & 1).to(tl.float32)
    mag = tl.where(
        e == 0,
        man * 0.5,
        (1.0 + man * 0.5) * tl.exp2((e - 1).to(tl.float32)),
    )
    scale = scale_byte.to(tl.float8e4nv, bitcast=True).to(tl.float32)
    return tl.where((nib & 8) != 0, -mag, mag) * scale


@triton.jit
def _build_tether_window_mask_kernel(
    req_slots_ptr,
    prefix_lens_ptr,
    req_to_token_ptr,
    bmask_out_ptr,
    req_to_token_stride: tl.int64,
    max_req_slots: tl.int64,
    max_kv_slots: tl.int64,
    ACTIVE_K: tl.constexpr,
    WIN: tl.constexpr,
    SINK: tl.constexpr = 0,
):
    bw = tl.program_id(0).to(tl.int64)
    b = bw // WIN
    w = bw % WIN

    req_idx = tl.load(req_slots_ptr + b).to(tl.int64)
    plen = tl.load(prefix_lens_ptr + b).to(tl.int64)
    anc = tl.maximum(plen - 1, 0)
    if SINK > 0:
        local_w = WIN - SINK
        win_pos = tl.where(w < SINK, w, anc - (local_w - 1) + (w - SINK))
        pos_ok = tl.where(
            w < SINK, win_pos <= anc, (win_pos >= SINK) & (win_pos <= anc)
        )
        guard_col = w == 0
    else:
        win_pos = anc - (WIN - 1) + w
        pos_ok = (win_pos >= 0) & (win_pos <= anc)
        guard_col = w == (WIN - 1)

    in_range = (
        (req_idx > 0)
        & (req_idx < max_req_slots)
        & (plen > 0)
        & pos_ok
        & (win_pos < req_to_token_stride)
    )
    safe_req = tl.where((req_idx >= 0) & (req_idx < max_req_slots), req_idx, 0)
    safe_pos = tl.where(in_range, win_pos, 0)
    kv_slot = tl.load(req_to_token_ptr + safe_req * req_to_token_stride + safe_pos).to(
        tl.int64
    )

    valid = (in_range & (kv_slot > 0) & (kv_slot < max_kv_slots)) | guard_col
    row_base = b * (ACTIVE_K * WIN) + w
    for k in tl.static_range(ACTIVE_K):
        tl.store(bmask_out_ptr + row_base + k * WIN, valid)


@triton.jit
def _gather_dequant_fp4_kv_window_kernel(
    req_slots_ptr,
    prefix_lens_ptr,
    req_to_token_ptr,
    k_codes_ptr,
    k_scales_ptr,
    v_codes_ptr,
    v_scales_ptr,
    k_out_ptr,
    v_out_ptr,
    req_to_token_stride: tl.int64,
    max_req_slots: tl.int64,
    max_kv_slots: tl.int64,
    H_KV: tl.constexpr,
    WIN: tl.constexpr,
    HEAD_DIM: tl.constexpr,
    SINK: tl.constexpr = 0,
):
    bw = tl.program_id(0).to(tl.int64)
    h = tl.program_id(1).to(tl.int64)
    b = bw // WIN
    w = bw % WIN

    req_idx = tl.load(req_slots_ptr + b).to(tl.int64)
    plen = tl.load(prefix_lens_ptr + b).to(tl.int64)
    anc = tl.maximum(plen - 1, 0)
    if SINK > 0:
        local_w = WIN - SINK
        win_pos = tl.where(w < SINK, w, anc - (local_w - 1) + (w - SINK))
        pos_ok = tl.where(
            w < SINK, win_pos <= anc, (win_pos >= SINK) & (win_pos <= anc)
        )
    else:
        win_pos = anc - (WIN - 1) + w
        pos_ok = (win_pos >= 0) & (win_pos <= anc)

    in_range = (
        (req_idx > 0)
        & (req_idx < max_req_slots)
        & (plen > 0)
        & pos_ok
        & (win_pos < req_to_token_stride)
    )
    safe_req = tl.where((req_idx >= 0) & (req_idx < max_req_slots), req_idx, 0)
    safe_pos = tl.where(in_range, win_pos, 0)
    kv_slot = tl.load(req_to_token_ptr + safe_req * req_to_token_stride + safe_pos).to(
        tl.int64
    )
    valid = in_range & (kv_slot > 0) & (kv_slot < max_kv_slots)
    safe_slot = tl.where(valid, kv_slot, 0)

    elem_idx = tl.arange(0, HEAD_DIM)
    byte_idx = elem_idx >> 1
    is_high = (elem_idx & 1) != 0
    scale_idx = elem_idx >> 4

    code_base = (safe_slot * H_KV + h) * (HEAD_DIM // 2)
    scale_base = (safe_slot * H_KV + h) * (HEAD_DIM // 16)

    kb = tl.load(k_codes_ptr + code_base + byte_idx)
    ks = tl.load(k_scales_ptr + scale_base + scale_idx)
    vb = tl.load(v_codes_ptr + code_base + byte_idx)
    vs = tl.load(v_scales_ptr + scale_base + scale_idx)

    k_val = tl.where(valid, _dequant_fp4_e2m1_nibble(kb, is_high, ks), 0.0).to(
        tl.bfloat16
    )
    v_val = tl.where(valid, _dequant_fp4_e2m1_nibble(vb, is_high, vs), 0.0).to(
        tl.bfloat16
    )

    out_base = ((b * H_KV + h) * WIN + w) * HEAD_DIM
    tl.store(k_out_ptr + out_base + elem_idx, k_val)
    tl.store(v_out_ptr + out_base + elem_idx, v_val)


def accepted_history(candidates, accept_lens, previous_tokens):
    """The verification input starts with the previous bonus. Its last
    accepted row is the anchor, not the newly sampled bonus.
    """
    width = candidates.shape[1]
    rows = torch.arange(0, candidates.numel(), width, device=candidates.device)
    rows = rows + accept_lens - 1
    flat = candidates.flatten()
    predecessor = torch.where(
        accept_lens > 1, flat[(rows - 1).clamp_min(0)], previous_tokens
    )
    return rows, flat[rows], predecessor


@dataclass
class _CapturedSGLangTetherGraph:
    bucket_b: int
    active_k: int
    pool_sig: tuple[int, ...]
    graph: torch.cuda.CUDAGraph
    req_slots: torch.Tensor
    bonus_ids: torch.Tensor
    prefix_lens: torch.Tensor
    out_tokens: torch.Tensor


class TetherSpecWorkerV2(BaseSpecWorker):
    """Verify a Tether block and retain only the accepted anchor per request."""

    _hosts_draft: bool = True
    _runtime = None

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        nccl_port: int,
        target_worker: TpModelWorker,
    ) -> None:
        super().__init__()
        del nccl_port
        self.server_args = server_args
        self.gpu_id = gpu_id
        self._target_worker = target_worker
        self._draft_worker = None
        self.draft_model_runner = None
        self.draft_model = None
        self.model_runner = target_worker.model_runner
        self.device = target_worker.device
        self.page_size = get_schedule().page_size
        self._need_mamba_verify_commit = False
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._hosts_draft = get_parallel().pp_group.is_last_rank

        self.ckpt_path = Path(get_spec().speculative_draft_model_path)
        if self.model_runner.model_config.hf_config.model_type not in (
            "qwen4_moe",
            "qwen4_exp",
        ):
            raise ValueError("TETHER requires Qwen4-35B-A3B")
        self.tether_cfg = Qwen4TetherConfig.from_pretrained(self.ckpt_path)

        t0 = time.perf_counter()
        self.tether = (
            Qwen4TetherModel(self.tether_cfg)
            .to(device=self.device, dtype=torch.bfloat16)
            .eval()
        )
        sd = load_file(str(self.ckpt_path / "model.safetensors"))
        self.tether.load_state_dict(sd, strict=True)
        self._tether_load_time = time.perf_counter() - t0
        self._tether_weights_bytes = sum(
            p.numel() * p.element_size() for p in self.tether.parameters()
        ) + sum(b.numel() * b.element_size() for b in self.tether.buffers())

        self.block_size = int(get_spec().speculative_num_draft_tokens)
        self.num_draft_steps = self.block_size - 1
        self._block_offsets = torch.arange(self.block_size, device=self.device)
        check_simulate_acc_token_mode()
        self._simulated_acc_len_rng = (
            simulated_acc_len_generator(target_worker.random_seed)
            if SIMULATE_ACC_LEN > 0
            else None
        )
        self.speculative_num_draft_tokens = self.block_size
        self.kv_window_size = self.tether_cfg.kv_window_size
        self._kv_sink = self.tether_cfg.kv_sink_tokens
        self.use_cudagraph = (
            get_exec().graph.cuda_graph_config.decode.backend != Backend.DISABLED
        )
        self.anchor_hidden_dim = self.tether_cfg.hc_count * self.tether_cfg.hidden_size
        self._ple_emb: Any = None
        self._qsa_rad_attns: list[nn.Module] = []
        self._bind_target_model()

        self.req_to_token_pool = None
        self.token_to_kv_pool_allocator = None
        self._anchor_hidden_pool: Optional[torch.Tensor] = None
        self._prev1_token_pool: Optional[torch.Tensor] = None
        self._prev2_token_pool: Optional[torch.Tensor] = None
        self._graphs: dict[tuple[int, int], _CapturedSGLangTetherGraph] = {}

        self._use_commit_metadata = (
            is_cuda() and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        )
        self._mamba_commit_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        win = self.kv_window_size
        sink = self._kv_sink
        self._win_offsets = torch.arange(win, device=self.device, dtype=torch.int64)
        self._last_col_mask = (self._win_offsets == (win - 1)).unsqueeze(0)
        self._first_col_mask = (self._win_offsets == 0).unsqueeze(0)
        self._sink_offsets = (
            torch.arange(sink, device=self.device, dtype=torch.int64)
            if sink > 0
            else torch.empty((0,), device=self.device, dtype=torch.int64)
        )
        self._local_offsets = (
            torch.arange(win - sink, device=self.device, dtype=torch.int64)
            if sink > 0
            else self._win_offsets
        )

    def _bind_target_model(self) -> None:
        target_model = self._target_worker.model_runner.model
        embed_mod = unwrap_lora_layer(target_model.get_input_embeddings())
        lm_head_mod = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if embed_mod is None or lm_head_mod is None:
            raise RuntimeError("Target model must expose input embeddings and lm_head.")
        v_lim = int(self.tether_cfg.vocab_size)
        self._embed_weight = embed_mod.weight[:v_lim]
        self._lm_head_weight = lm_head_mod.weight[:v_lim]
        self.max_tok_id = (
            min(
                v_lim,
                int(self._embed_weight.shape[0]),
                int(self._lm_head_weight.shape[0]),
            )
            - 1
        )

        if self._lm_head_weight.dtype != torch.bfloat16:
            raise ValueError("TETHER requires a BF16 target vocabulary projection")
        backbone = getattr(target_model, "model", target_model)
        layers = getattr(backbone, "layers", None)
        self._qsa_rad_attns = []
        self._ple_emb = None
        if layers is not None:
            for lid in self.tether_cfg.target_kv_layer_ids:
                layer_mod = layers[lid]
                rad = getattr(layer_mod, "attn", None)
                if rad is None and hasattr(layer_mod, "self_attn"):
                    rad = getattr(layer_mod.self_attn, "attn", None)
                self._qsa_rad_attns.append(rad)
            if getattr(self.tether_cfg, "use_ple_ngram", False):
                for t_layer in layers:
                    ple_mod = getattr(t_layer, "ple", None)
                    ple_e = (
                        getattr(ple_mod, "ple_embedding", None)
                        if ple_mod is not None
                        else None
                    )
                    if ple_e is not None:
                        ng = getattr(ple_e, "ngram_embedding", None)
                        # Allow both GPU-resident PLE and CPU-pinned UVA PLE (`--ple-offload-embedding`);
                        # skip only SSD/file-backed mmap offload (`_file_prefetcher is not None`).
                        if (
                            ng is not None
                            and getattr(ng, "_file_prefetcher", None) is None
                            and not hasattr(ng, "_rows")
                        ):
                            self._ple_emb = ple_e
                        break

    def _draft_lm_head(self, h: torch.Tensor) -> torch.Tensor:
        # Omit padding beyond the last valid Qwen4 token.
        return F.linear(h, self._lm_head_weight[:248077])

    def _lookup_ple_gpu(
        self,
        prev2_ids: torch.Tensor,
        prev1_ids: torch.Tensor,
        curr_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        ple = self._ple_emb
        if ple is None:
            return None
        ngram_ids = compute_qwen4_ple_ngram_ids(
            prev2_ids,
            prev1_ids,
            curr_ids,
            ple.layer_multipliers,
            ple.ngram_heads_vocab_sizes,
            ple.ngram_heads_offsets,
            eos_token_id=int(ple.eos_token_id),
            heads_per_ngram=int(ple.heads_per_ngram),
        )
        lead_shape = curr_ids.shape
        flat_ids = ngram_ids.reshape(-1, ngram_ids.shape[-1])
        ng = ple.ngram_embedding
        emb = ng(flat_ids) * ng.weight_scale
        return emb.to(torch.bfloat16).reshape(*lead_shape, -1)

    @property
    def has_bound_runtime(self) -> bool:
        return False

    @property
    def weight_load_time(self) -> float:
        return self._tether_load_time

    @property
    def preloaded_weights_bytes(self) -> int:
        return self._tether_weights_bytes

    def weight_update_runners(self):
        return []

    def _draft_model_runners(self):
        return ()

    def alloc_memory_pool(
        self,
        memory_pool_config=None,
        req_to_token_pool=None,
        token_to_kv_pool_allocator=None,
        sampling_params_pool=None,
    ) -> None:
        del memory_pool_config, sampling_params_pool
        self.req_to_token_pool = (
            req_to_token_pool
            if req_to_token_pool is not None
            else self.model_runner.req_to_token_pool
        )
        self.token_to_kv_pool_allocator = (
            token_to_kv_pool_allocator
            if token_to_kv_pool_allocator is not None
            else self.model_runner.token_to_kv_pool_allocator
        )
        req_rows = int(self.req_to_token_pool.req_to_token.shape[0])
        self._anchor_hidden_pool = torch.zeros(
            (req_rows, self.anchor_hidden_dim),
            dtype=torch.bfloat16,
            device=self.device,
        )
        eos_id = int(getattr(self.tether_cfg, "eos_token_id", 248044))
        self._prev1_token_pool = torch.full(
            (req_rows,), eos_id, dtype=torch.int64, device=self.device
        )
        self._prev2_token_pool = torch.full(
            (req_rows,), eos_id, dtype=torch.int64, device=self.device
        )
        pool = self.model_runner.token_to_kv_pool
        full_map = getattr(pool, "full_attention_layer_id_mapping", None)
        if full_map is not None:
            missing = [
                lid
                for lid in self.tether_cfg.target_kv_layer_ids
                if lid not in full_map
            ]
            if missing:
                raise ValueError(
                    f"Qwen4Tether target_kv_layer_ids {missing} are not in target "
                    f"full_attention_layer_id_mapping={sorted(full_map.keys())}."
                )

    def init_attention_backends(self) -> None:
        self._need_mamba_verify_commit = mambaish_config(
            self.model_runner.model_config
        ) is not None and hasattr(
            self.model_runner.attn_backend,
            "update_mamba_state_after_mtp_verify",
        )

    def init_cuda_graphs(self) -> None:
        if not self._hosts_draft or not self.use_cudagraph:
            return
        if get_exec().graph.cuda_graph_config.decode.backend == Backend.DISABLED:
            return
        if getattr(self.model_runner.token_to_kv_pool, "post_capture_active", False):
            return
        self._capture_draft_graphs()

    def _capture_draft_graphs(self):
        max_bs = int(
            max(
                get_exec().graph.cuda_graph_config.decode.bs
                or [self.model_runner.max_running_requests or 32]
            )
        )
        req_cap = int(self.req_to_token_pool.req_to_token.shape[0]) - 1
        if req_cap > 0:
            max_bs = min(max_bs, req_cap)
        buckets = sorted(
            {
                self._bucket_size(b, max_bs)
                for b in (1, 2, 4, 8, 16, 32, 64, 128)
                if b <= max(1, max_bs)
            }
        )
        t0 = time.perf_counter()
        for b in buckets:
            self._get_or_capture_graph(b, self.num_draft_steps)
        if get_parallel().tp_rank == 0:
            logger.info(
                "Captured %d Zero-KV Qwen4-Tether CUDA graphs in %.2fs (buckets=%s).",
                len(self._graphs),
                time.perf_counter() - t0,
                buckets,
            )

    def __getattr__(self, name: str) -> Any:
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self._target_worker, name)

    @staticmethod
    def _bucket_size(num_reqs: int, max_reqs: int) -> int:
        for b in (1, 2, 4, 8, 16, 32, 64, 128):
            if num_reqs <= b:
                return min(b, max(num_reqs, max_reqs))
        return num_reqs

    def _current_pool_signature(self) -> tuple[int, ...]:
        pool = self.model_runner.token_to_kv_pool
        full_pool = getattr(pool, "full_kv_pool", pool)
        r2t_ptr = int(self.req_to_token_pool.req_to_token.data_ptr())
        k0_ptr = (
            int(full_pool.k_buffer[0].data_ptr())
            if getattr(full_pool, "k_buffer", None)
            else 0
        )
        anc_ptr = (
            int(self._anchor_hidden_pool.data_ptr())
            if self._anchor_hidden_pool is not None
            else 0
        )
        mamba_ptr = 0
        if self.tether_cfg.use_gdn_state_readout:
            mp = getattr(self.req_to_token_pool, "mamba_pool", None)
            if mp is not None and getattr(mp, "mamba_cache", None) is not None:
                mamba_ptr = int(mp.mamba_cache.temporal.data_ptr())
        return (r2t_ptr, k0_ptr, anc_ptr, mamba_ptr)

    def _gather_window_kv_into(
        self,
        bucket_b: int,
        active_k: int,
        req_slots: torch.Tensor,
        prefix_lens: torch.Tensor,
        kv_buffers: list[tuple[torch.Tensor, torch.Tensor]],
        bmask_buf: torch.Tensor,
    ) -> None:
        pool = self.model_runner.token_to_kv_pool
        full_pool = getattr(pool, "full_kv_pool", pool)
        r2t = self.req_to_token_pool.req_to_token
        max_req_slots = int(r2t.shape[0])
        r2t_stride = int(r2t.shape[1])
        win = self.kv_window_size
        n_kv = int(self.tether_cfg.target_num_kv_heads)
        d_h = int(self.tether_cfg.target_head_dim)

        is_fp4_block16 = (
            bool(getattr(full_pool, "is_quantized_kv_cache", False))
            and getattr(full_pool, "k_scale_buffer", None) is not None
            and full_pool.k_buffer[0].shape[-1] == d_h // 2
        )
        if is_fp4_block16:
            max_kv_slots = int(full_pool.k_buffer[0].shape[0])
            sink = self._kv_sink
            _build_tether_window_mask_kernel[(bucket_b * win,)](
                req_slots,
                prefix_lens,
                r2t,
                bmask_buf,
                r2t_stride,
                max_req_slots,
                max_kv_slots,
                ACTIVE_K=active_k,
                WIN=win,
                SINK=sink,
            )
            full_map = getattr(pool, "full_attention_layer_id_mapping", None)
            start_layer = int(getattr(full_pool, "start_layer", 0))
            for idx, lid in enumerate(self.tether_cfg.target_kv_layer_ids):
                local_lid = (
                    full_map[lid] if full_map is not None else (lid - start_layer)
                )
                k_codes = full_pool.k_buffer[local_lid]
                v_codes = full_pool.v_buffer[local_lid]
                k_scales = full_pool.k_scale_buffer[local_lid].view(torch.uint8)
                v_scales = full_pool.v_scale_buffer[local_lid].view(torch.uint8)
                kb, vb = kv_buffers[idx]
                _gather_dequant_fp4_kv_window_kernel[(bucket_b * win, n_kv)](
                    req_slots,
                    prefix_lens,
                    r2t,
                    k_codes,
                    k_scales,
                    v_codes,
                    v_scales,
                    kb,
                    vb,
                    r2t_stride,
                    max_req_slots,
                    max_kv_slots,
                    H_KV=n_kv,
                    WIN=win,
                    HEAD_DIM=d_h,
                    SINK=sink,
                )
            return

        # Fallback zero-sync gather for BF16 / FP16 / FP8 KV pools
        anc = (prefix_lens - 1).clamp_min(0)
        sink = self._kv_sink
        if sink > 0:
            local_w = win - sink
            sink_pos = self._sink_offsets.unsqueeze(0).expand(bucket_b, sink)
            local_pos = (
                anc.unsqueeze(1) - (local_w - 1) + self._local_offsets.unsqueeze(0)
            )
            win_pos = torch.cat((sink_pos, local_pos), dim=1)
            pos_ok = torch.cat(
                (
                    sink_pos <= anc.unsqueeze(1),
                    (local_pos >= sink) & (local_pos <= anc.unsqueeze(1)),
                ),
                dim=1,
            )
            guard_mask = self._first_col_mask
        else:
            win_pos = anc.unsqueeze(1) - (win - 1) + self._win_offsets.unsqueeze(0)
            pos_ok = (win_pos >= 0) & (win_pos <= anc.unsqueeze(1))
            guard_mask = self._last_col_mask
        in_range = (
            (req_slots.unsqueeze(1) > 0)
            & (req_slots.unsqueeze(1) < max_req_slots)
            & (prefix_lens.unsqueeze(1) > 0)
            & pos_ok
            & (win_pos < r2t_stride)
        )
        safe_req = req_slots.clamp(min=0, max=max_req_slots - 1)
        safe_pos = torch.where(in_range, win_pos, torch.zeros_like(win_pos)).clamp(
            min=0, max=max(0, r2t_stride - 1)
        )
        kv_loc = r2t[safe_req[:, None], safe_pos].to(torch.int64)

        first_k, _ = pool.get_kv_buffer(self.tether_cfg.target_kv_layer_ids[0])
        if first_k.ndim == 4:
            max_kv_slots = int(first_k.shape[0]) * int(full_pool.page_size)
        else:
            max_kv_slots = int(first_k.shape[0])
        valid_kv = in_range & (kv_loc > 0) & (kv_loc < max_kv_slots)
        safe_loc = torch.where(valid_kv, kv_loc, torch.zeros_like(kv_loc))
        mask_cols = valid_kv | guard_mask
        bmask_buf.copy_(
            mask_cols.view(bucket_b, 1, 1, win).expand(bucket_b, 1, active_k, win)
        )

        flat_loc = safe_loc.reshape(-1)
        valid_4d = valid_kv.permute(0, 1).view(bucket_b, 1, win, 1)
        for idx, lid in enumerate(self.tether_cfg.target_kv_layer_ids):
            k_buf, v_buf = pool.get_kv_buffer(lid)
            if k_buf.ndim == 4:
                ps = int(full_pool.page_size)
                p_idx = (flat_loc // ps).clamp(min=0, max=k_buf.shape[0] - 1)
                p_off = flat_loc % ps
                k_rows = k_buf[p_idx, :, p_off, :]
                v_rows = v_buf[p_idx, :, p_off, :]
            else:
                k_rows = k_buf.index_select(0, flat_loc)
                v_rows = v_buf.index_select(0, flat_loc)
            k_ctx = (
                k_rows.to(torch.bfloat16)
                .view(bucket_b, win, n_kv, d_h)
                .permute(0, 2, 1, 3)
            )
            v_ctx = (
                v_rows.to(torch.bfloat16)
                .view(bucket_b, win, n_kv, d_h)
                .permute(0, 2, 1, 3)
            )
            rad = self._qsa_rad_attns[idx] if idx < len(self._qsa_rad_attns) else None
            if rad is not None:
                ks = getattr(rad, "k_scale", None)
                vs = getattr(rad, "v_scale", None)
                if ks is not None:
                    k_ctx = k_ctx * ks
                if vs is not None:
                    v_ctx = v_ctx * vs
            k_ctx = torch.where(valid_4d, k_ctx, torch.zeros_like(k_ctx))
            v_ctx = torch.where(valid_4d, v_ctx, torch.zeros_like(v_ctx))
            kb, vb = kv_buffers[idx]
            kb.copy_(k_ctx)
            vb.copy_(v_ctx)

    def _get_gdn_pools_and_fill_slots(
        self,
        req_slots: torch.Tensor,
        slot_out: torch.Tensor,
    ) -> Optional[list[torch.Tensor]]:
        if not self.tether_cfg.use_gdn_state_readout:
            return None
        r2t_pool = self.req_to_token_pool
        mamba_pool = getattr(r2t_pool, "mamba_pool", None)
        mamba_map = getattr(r2t_pool, "mamba_map", None)
        idx_map = getattr(r2t_pool, "req_index_to_mamba_index_mapping", None)
        if mamba_pool is None or mamba_map is None or idx_map is None:
            slot_out.fill_(-1)
            return None
        temporal = mamba_pool.mamba_cache.temporal
        max_req = int(idx_map.shape[0])
        safe_req = req_slots.clamp(min=0, max=max_req - 1)
        mamba_slots = idx_map.index_select(0, safe_req).to(torch.int64)
        valid = (
            (req_slots > 0)
            & (req_slots < max_req)
            & (mamba_slots > 0)
            & (mamba_slots < temporal.shape[1])
        )
        slot_out.copy_(
            torch.where(valid, mamba_slots, torch.full_like(mamba_slots, -1))
        )
        return [
            temporal[mamba_map[lid]] for lid in self.tether_cfg.target_gdn_layer_ids
        ]

    def _store_anchor_hidden(self, slots, hidden):
        self._anchor_hidden_pool.index_copy_(0, slots.long(), hidden.to(torch.bfloat16))

    def _draft(self, req_slots, bonus_ids, prefix_lens):
        batch = req_slots.shape[0]
        width = self.num_draft_steps
        cfg = self.tether_cfg
        shape = (
            batch,
            cfg.target_num_kv_heads,
            cfg.kv_window_size,
            cfg.target_head_dim,
        )
        kv = [
            tuple(
                torch.empty(shape, dtype=torch.bfloat16, device=self.device)
                for _ in range(2)
            )
            for _ in cfg.target_kv_layer_ids
        ]
        mask = torch.empty(
            (batch, 1, width, cfg.kv_window_size), dtype=torch.bool, device=self.device
        )
        self._gather_window_kv_into(batch, width, req_slots, prefix_lens, kv, mask)
        slots = torch.empty_like(req_slots)
        pools = self._get_gdn_pools_and_fill_slots(req_slots, slots)
        if pools is None:
            raise RuntimeError("Tether requires target recurrent state pools")
        hidden = self._anchor_hidden_pool.index_select(0, req_slots)
        tokens, _ = self.tether.draft_greedy(
            bonus_ids,
            hidden,
            kv,
            (prefix_lens - 1).clamp_min(0),
            embed_fn=lambda ids: F.embedding(ids, self._embed_weight),
            lm_head_fn=self._draft_lm_head,
            prev2_token_ids=self._prev2_token_pool.index_select(0, req_slots),
            prev1_token_ids=self._prev1_token_pool.index_select(0, req_slots),
            ple_lookup_fn=self._lookup_ple_gpu if self._ple_emb is not None else None,
            gdn_pools=pools,
            gdn_slot_ids=slots,
            block_size=width,
            bool_attn_mask=mask,
        )
        return tokens

    def _get_or_capture_graph(
        self,
        bucket_b: int,
        active_k: int,
    ) -> _CapturedSGLangTetherGraph:
        sig = self._current_pool_signature()
        key = (bucket_b, active_k)
        cached = self._graphs.get(key)
        if cached is not None and cached.pool_sig == sig:
            return cached
        if cached is not None and cached.pool_sig != sig:
            self._graphs.clear()

        req = torch.zeros(bucket_b, dtype=torch.long, device=self.device)
        bonus = torch.zeros_like(req)
        lengths = torch.ones_like(req)
        stream = torch.cuda.Stream(device=self.device)
        current = torch.cuda.current_stream(device=self.device)
        stream.wait_stream(current)
        with torch.inference_mode(), torch.cuda.stream(stream):
            for _ in range(3):
                self._draft(req, bonus, lengths)
        current.wait_stream(stream)
        graph = torch.cuda.CUDAGraph()
        with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
            tokens = self._draft(req, bonus, lengths)
        current.wait_stream(stream)
        entry = _CapturedSGLangTetherGraph(
            bucket_b, active_k, sig, graph, req, bonus, lengths, tokens
        )
        self._graphs[key] = entry
        return entry

    def _propose_draft_tokens(self, req_slots, bonus_tokens, prefix_lens):
        bs = len(prefix_lens)
        if not self.use_cudagraph:
            return self._draft(
                req_slots.long(), bonus_tokens.long(), prefix_lens.long()
            )
        bucket = self._bucket_size(bs, self.model_runner.max_running_requests or bs)
        cg = self._get_or_capture_graph(bucket, self.num_draft_steps)
        cg.req_slots[bs:].zero_()
        cg.bonus_ids[bs:].zero_()
        cg.prefix_lens[bs:].fill_(1)
        cg.req_slots[:bs].copy_(req_slots)
        cg.bonus_ids[:bs].copy_(bonus_tokens)
        cg.prefix_lens[:bs].copy_(prefix_lens)
        cg.graph.replay()
        return cg.out_tokens[:bs]

    def _update_target_mamba_state_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Commit Mamba intermediate states for accepted verify steps.

        During TARGET_VERIFY, Mamba kernels run with `disable_state_update=True` and
        cache per-step intermediate states. After acceptance, we need to commit the
        state corresponding to each request's last accepted step.
        """
        if not self._need_mamba_verify_commit:
            return
        attn_backend = self.target_worker.model_runner.attn_backend

        mamba_steps_to_track = None
        if self._use_commit_metadata:
            bs = commit_lens.numel()
            if (
                self._mamba_commit_buffers is None
                or self._mamba_commit_buffers[0].numel() < bs
            ):
                self._mamba_commit_buffers = tuple(
                    torch.empty_like(commit_lens, dtype=torch.int64) for _ in range(2)
                )
            last_buf, track_buf = self._mamba_commit_buffers
            last_correct_step_indices = last_buf[:bs]
            has_track = batch.mamba_track_indices is not None
            _prepare_dflash_mamba_commit(
                seq_lens_pre_verify,
                commit_lens,
                last_correct_step_indices,
                track_buf[:bs],
                mamba_track_grid(batch.tree_cache.page_size) if has_track else 1,
                has_track,
            )
            if has_track:
                mamba_steps_to_track = track_buf[:bs]
        else:
            last_correct_step_indices = commit_lens.to(torch.int64) - 1
            if batch.mamba_track_indices is not None:
                mamba_track_interval = mamba_track_grid(batch.tree_cache.page_size)
                to_track_mask = (
                    seq_lens_pre_verify // mamba_track_interval
                    != seq_lens_post_verify // mamba_track_interval
                )
                tracking_point = (
                    seq_lens_post_verify // mamba_track_interval * mamba_track_interval
                )
                to_track_ith = torch.clamp(
                    tracking_point - seq_lens_pre_verify - 1, min=0
                )
                can_track_mask = to_track_mask & (
                    to_track_ith < commit_lens.to(to_track_ith.dtype)
                )
                mamba_steps_to_track = torch.where(
                    can_track_mask,
                    to_track_ith.to(torch.int64),
                    torch.full_like(to_track_ith, -1, dtype=torch.int64),
                )

        model_runner = self.target_worker.model_runner
        if hasattr(attn_backend, "update_mamba_state_after_mtp_verify"):
            num_requests = commit_lens.shape[0]
            attn_backend.update_mamba_state_after_mtp_verify(
                last_correct_step_indices=last_correct_step_indices,
                mamba_track_indices=batch.mamba_track_indices,
                mamba_steps_to_track=mamba_steps_to_track,
                model=model_runner.model,
                req_pool_indices=batch.req_pool_indices[:num_requests],
                # Views of the verify's metadata: no forward has run since.
                state_slots=attn_backend.forward_state_slots(
                    num_requests, batch.mamba_track_indices
                ),
            )

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            return self._forward_prefill(batch, on_publish)
        if batch.forward_mode.is_idle():
            return self._forward_idle(on_publish)
        return self._forward_decode(batch, on_publish)

    def _forward_prefill(self, batch: ScheduleBatch, on_publish):
        result = self.target_worker.forward_batch_generation(
            batch, capture_hidden_mode=CaptureHiddenMode.FULL
        )
        result.new_seq_lens = batch.seq_lens
        if on_publish is not None:
            on_publish(result.new_seq_lens)
        if batch.forward_mode.is_idle():
            result.next_draft_input = DFlashDraftInputV2.create_idle_input(
                device=self.device
            )
            return result
        logits_output = result.logits_output
        bs = batch.batch_size()

        # Qwen4 returns packed HC streams before the final mixer, including
        # all prefill rows. Keep only the last row in each request.
        lengths = async_h2d(batch.extend_lens, dtype=torch.int64, device=self.device)
        last = lengths.cumsum(0) - 1
        slots = batch.req_pool_indices[:bs].long()
        hidden = logits_output.hidden_states.reshape(-1, self.anchor_hidden_dim)
        self._store_anchor_hidden(slots, hidden[last])
        ids = batch.input_ids.long()
        previous = torch.where(
            lengths > 1, ids[(last - 1).clamp_min(0)], self._prev1_token_pool[slots]
        )
        previous = torch.where(
            batch.seq_lens > 1, previous, self.tether_cfg.eos_token_id
        )
        self._prev1_token_pool[slots] = ids[last]
        self._prev2_token_pool[slots] = previous
        logits_output.hidden_states = None
        result.next_draft_input = make_draft_input_v2(
            bonus_tokens=result.next_token_ids, new_seq_lens=batch.seq_lens
        )
        return result

    def _forward_idle(self, on_publish):
        next_draft_input = make_draft_input_v2(
            bonus_tokens=torch.empty((0,), dtype=torch.int64, device=self.device),
            new_seq_lens=torch.empty((0,), dtype=torch.int64, device=self.device),
        )
        if on_publish is not None:
            on_publish(next_draft_input.new_seq_lens)
        return GenerationBatchResult(
            logits_output=None,
            next_token_ids=torch.empty((0,), dtype=torch.int64, device=self.device),
            accept_lens=torch.empty((0,), dtype=torch.int32, device=self.device),
            next_draft_input=next_draft_input,
            speculative_num_draft_tokens=self.block_size,
            new_seq_lens=next_draft_input.new_seq_lens,
        )

    def _forward_decode(self, batch: ScheduleBatch, on_publish):
        draft_input = batch.spec_info
        if not isinstance(draft_input, DFlashDraftInputV2):
            raise RuntimeError("TETHER expects DFlashDraftInputV2 on the running batch")
        batch.seq_lens.record_stream(torch.cuda.current_stream())
        bs = len(batch.seq_lens)
        width = self.block_size
        prefix_lens = batch.seq_lens

        drafts = self._propose_draft_tokens(
            batch.req_pool_indices,
            draft_input.bonus_tokens.view(-1)[:bs],
            prefix_lens,
        )
        candidates = torch.cat(
            (draft_input.bonus_tokens[:bs].view(bs, 1), drafts), dim=1
        )

        verify = self.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(candidates)
        )
        verify_forward_batch = self._prepare_verify(batch, draft_input, candidates)
        target_out = self.target_worker.forward_batch_generation(
            batch=None, forward_batch=verify_forward_batch, is_verify=True
        )
        logits_output = target_out.logits_output
        host_tree = (
            HostVerifyTree.from_block(candidates) if verify.needs_host_tree else None
        )
        logits, info = verify.adjust(
            logits_output,
            host_tree=host_tree,
            barrier=self.target_worker.sampling_barrier,
        )
        num_correct_drafts, bonus_tokens, target_predict = self._accept(
            candidates=candidates,
            next_token_logits=logits,
            sampling_info=info,
            draft_input=draft_input,
        )
        accept_tokens, accept_lens = block_accept_tokens(
            candidates, num_correct_drafts, bonus_tokens
        )
        if SIMULATE_ACC_LEN > 0:
            apply_dflash_simulated_acceptance(
                candidates=candidates,
                target_predict=target_predict,
                num_correct_drafts=num_correct_drafts,
                accept_lens=accept_lens,
                bonus_tokens=bonus_tokens,
                accept_tokens=accept_tokens,
                simulate_acc_len=SIMULATE_ACC_LEN,
                simulate_acc_method=SIMULATE_ACC_METHOD,
                simulate_acc_token_mode=SIMULATE_ACC_TOKEN_MODE,
                next_token_logits=logits,
                generator=self._simulated_acc_len_rng,
            )
            if target_predict is None:
                self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus_tokens)
                self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, accept_tokens)
        accept = verify.commit(
            BlockAccept(
                num_correct_drafts=num_correct_drafts,
                bonus_tokens=bonus_tokens,
                accept_lens=accept_lens,
                tokens=accept_tokens,
                new_seq_lens=prefix_lens + accept_lens.to(prefix_lens.dtype),
            ),
            logits_output=logits_output,
        )
        new_seq_lens = accept.new_seq_lens

        self._update_target_mamba_state_after_verify(
            batch=batch,
            seq_lens_pre_verify=prefix_lens,
            seq_lens_post_verify=new_seq_lens,
            commit_lens=accept.accept_lens,
        )
        if on_publish is not None:
            on_publish(new_seq_lens)
        slots = batch.req_pool_indices.long()
        rows, last, previous = accepted_history(
            candidates, accept.accept_lens, self._prev1_token_pool[slots]
        )
        hidden = logits_output.hidden_states.reshape(-1, self.anchor_hidden_dim)
        self._store_anchor_hidden(slots, hidden[rows])
        self._prev2_token_pool[slots] = previous
        self._prev1_token_pool[slots] = last
        logits_output.hidden_states = None
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=accept.tokens.reshape(-1),
            accept_lens=accept.accept_lens,
            can_run_cuda_graph=target_out.can_run_cuda_graph,
            next_draft_input=make_draft_input_v2(
                bonus_tokens=accept.bonus_tokens, new_seq_lens=new_seq_lens
            ),
            speculative_num_draft_tokens=width,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )

    def _prepare_verify(
        self,
        batch: ScheduleBatch,
        draft_input: DFlashDraftInputV2,
        block_ids: torch.Tensor,
    ) -> ForwardBatch:
        bs = len(batch.seq_lens)
        width = self.block_size
        positions = batch.seq_lens.to(torch.int64)[:, None] + self._block_offsets
        batch.out_cache_loc = assign_extend_cache_locs_func(
            req_pool_indices=batch.req_pool_indices,
            req_to_token=self.model_runner.req_to_token_pool.req_to_token,
            start_offset=batch.seq_lens,
            end_offset=batch.seq_lens + width,
            batch_size=bs,
            draft_token_num=width,
            device=self.device,
        )
        verify_input = DFlashVerifyInput(
            draft_token=block_ids.view(-1),
            positions=positions.view(-1),
            draft_token_num=width,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
        )
        seq_lens_cpu, seq_lens_sum = batch.seq_lens_cpu, batch.seq_lens_sum
        if seq_lens_cpu is not None:
            batch.seq_lens_cpu = seq_lens_cpu + width
            batch.seq_lens_sum = int(batch.seq_lens_cpu.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)
        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch, self.target_worker, defer_metadata_init=True
        )
        batch.seq_lens_cpu, batch.seq_lens_sum = seq_lens_cpu, seq_lens_sum
        return verify_forward_batch

    def _accept(self, *, candidates, next_token_logits, sampling_info, draft_input):
        if not sampling_info.facts.all_greedy and is_dflash_sampling_verify_available():
            num_correct_drafts, bonus_tokens = (
                compute_dflash_sampling_correct_drafts_and_bonus(
                    candidates=candidates,
                    next_token_logits=next_token_logits,
                    sampling_info=sampling_info,
                    max_top_k=draft_input.max_top_k,
                    uniform_top_k_value=draft_input.uniform_top_k_value,
                )
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, num_correct_drafts)
            self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_SAMPLE, bonus_tokens)
            return num_correct_drafts, bonus_tokens, None
        target_predict = torch.argmax(next_token_logits, dim=-1).view(candidates.shape)
        self._tp_sync.sync(SpecTpSyncSite.DFLY_ACCEPT_GREEDY, target_predict)
        num_correct_drafts, bonus_tokens = compute_dflash_correct_drafts_and_bonus(
            candidates=candidates, target_predict=target_predict
        )
        return num_correct_drafts, bonus_tokens, target_predict
