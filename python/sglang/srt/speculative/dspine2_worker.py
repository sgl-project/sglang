# SPDX-License-Identifier: Apache-2.0
# Adapted from Tencent/DSpine (commit 63d70e56a381c0e11c648a1a57746f9bbdb273a7).

"""DSpine2 Speculative Decoding Worker (`Qwen4DSpine2Worker`) for SGLang (`SpecV2`).

Integrates `Qwen4DSpine2DraftModel` with `Qwen4ExpForCausalLM` / `Qwen4ExpForConditionalGeneration`:
  - Shared Target State Readers: reads Target's QSA KV pool (`BF16`, scaled `FP8`,
    `FP4-E4M3`, `NVFP4`, `FP4-MX`, in `NHD` or `HND` layout) + Target's GDN Mamba state pool.
  - Full `TP = 1, 2, 4, 8, 16` Multi-GPU Tensor Parallelism support (sharded QSA & GDN heads,
    startup vocab gather, collective Draft CUDA Graph capture, and lockstep deterministic RNG).
  - RadixCache & Chunked-Prefill safe per-slot boundary isolation via zero-sync GPU commit kernels.
  - Zero-JIT, zero-CPU-sync lossless greedy & mixed-batch `(temp, top_k, top_p, min_p)` verification.
"""

from __future__ import annotations

import inspect
import itertools
import logging
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.distributed as dist
from sglang.kernels.ops.sampling.murmur_hash import murmur_hash32
from sglang.kernels.ops.speculative.cache_locs import assign_extend_cache_locs_func
from sglang.kernels.ops.speculative.dflash import (
    _compute_dflash_accept_bonus_triton_unchecked,
    _prepare_dflash_draft_block_unchecked,
    _prepare_dflash_mamba_commit,
    compute_dflash_correct_drafts_and_bonus,
)

from sglang.kernels.ops.speculative.dflash import dflash_commit_block
from sglang.srt.environ import envs

from sglang.srt.configs.hybrid_arch import mambaish_config
from sglang.srt.hf_transformers import get_config
from sglang.srt.layers.dp_attention import get_dp_tp_group
from sglang.srt.layers.logits_processor import LogitsProcessor
from sglang.srt.lora.layers import unwrap_lora_layer
from sglang.srt.managers.schedule_batch import ScheduleBatch
from sglang.srt.managers.tp_worker import TpModelWorker
from sglang.srt.managers.utils import GenerationBatchResult
from sglang.srt.model_executor.cuda_graph_config import Backend
from sglang.srt.model_executor.forward_mode import CaptureHiddenMode
from sglang.srt.runtime_context import (
    get_device, get_exec, get_model, get_parallel, get_schedule, get_spec,
    mamba_track_grid,
)
from sglang.srt.sampling.host_verify_tree import HostVerifyTree
from sglang.srt.sampling.verify_accept import BlockAccept
from sglang.srt.sampling.verify_rows import VerifyRows
from sglang.srt.server_args import ServerArgs
from sglang.srt.speculative.base_spec_worker import BaseSpecWorker
from sglang.srt.speculative.dflash_info import DFlashVerifyInput
from sglang.srt.speculative.dflash_info_v2 import DFlashDraftInputV2
from sglang.srt.speculative.draft_worker_common import make_draft_input_v2
from sglang.srt.speculative.spec_sampling_mask import SpeculativeSamplingMaskCapture
from sglang.srt.speculative.spec_tp_sync import SpecTpSync, SpecTpSyncSite
from sglang.srt.utils import async_h2d, is_cuda, is_hip, is_xpu

from sglang.srt.models.qwen4_dspine2 import QSAKVPoolDesc, Qwen4DSpine2DraftModel
from sglang.srt.configs.dspine2 import Qwen4DSpine2Config
from sglang.srt.speculative.dspine2_sampling_graph import ExactSampler
from sglang.kernels.ops.speculative.dspine2_tail import (
    _commit_extend_states_kernel,
    _commit_verify_states_kernel,
    _normalize_qsa_phys_slots_5layer_kernel,
    _normalize_qsa_phys_slots_kernel,
    _stage_draft_graph_inputs_kernel,
    lossless_sparse_rejection_sample,
)

logger = logging.getLogger(__name__)


def _draft_graph_api(device):
    if device.type == "npu":
        api = getattr(torch, "npu", None)
        for name in (
            "NPUGraph", "Stream", "stream", "current_stream", "graph",
            "synchronize", "is_current_stream_capturing", "current_device",
        ):
            if not callable(getattr(api, name, None)):
                raise RuntimeError(f"DSPINE2 requires torch.npu.{name}.")
        if device.index is not None and api.current_device() != device.index:
            raise RuntimeError("DSPINE2 target and current NPU differ.")
        return api, api.NPUGraph
    if device.type == "cuda" and is_cuda() and not is_hip():
        return torch.cuda, torch.cuda.CUDAGraph
    raise ValueError("DSPINE2 requires CUDA or Ascend NPU.")


def _load_draft_checkpoint_weights(
    draft_path: str, device: torch.device, revision: Optional[str] = None
) -> Dict[str, torch.Tensor]:
    from safetensors.torch import load_file

    local_dir = Path(str(draft_path))
    if not local_dir.is_dir():
        from huggingface_hub import snapshot_download

        local_dir = Path(snapshot_download(str(draft_path), revision=revision))

    st_files = sorted(local_dir.glob("*.safetensors"))
    if st_files:
        merged: Dict[str, torch.Tensor] = {}
        dev_str = str(device)
        for fpath in st_files:
            for name, tensor in load_file(str(fpath), device=dev_str).items():
                if name in merged:
                    raise ValueError(f"Duplicate DSPINE2 checkpoint tensor: {name}")
                merged[name] = tensor
        return merged

    pt_files = sorted(local_dir.glob("*.bin")) + sorted(local_dir.glob("*.pt"))
    if not pt_files:
        raise FileNotFoundError(
            f"No .safetensors or .bin/.pt weights found under {local_dir}"
        )
    merged = {}
    for fpath in pt_files:
        ck = torch.load(str(fpath), map_location=device, weights_only=True)
        sd = ck["model"] if isinstance(ck, dict) and "model" in ck else ck
        merged.update(sd)
    return merged


def _supports_sampling_batch(batch: ScheduleBatch, bs: int) -> bool:
    # These CPU parameters populate SamplingBatchInfo. Only skip the device
    # greedy check if every row is known to use bounded stochastic sampling.
    info = batch.sampling_info
    reqs = getattr(batch, "reqs", None)
    if not (
        1 <= bs <= 8
        and reqs is not None
        and len(reqs) == bs
        and not info.facts.all_greedy
        and getattr(info, "temperatures", None) is not None
        and getattr(info, "top_ks", None) is not None
    ):
        return False
    for req in reqs:
        params = getattr(req, "sampling_params", None)
        if not (
            (getattr(params, "temperature", None) or 0.0) >= 1e-4
            and 1 < (getattr(params, "top_k", None) or 0) <= 64
        ):
            return False
    return True


def _is_all_greedy(sampling_info) -> bool:
    return sampling_info is None or sampling_info.facts.all_greedy


def _dequant_vocab_shard_if_needed(
    module: Optional[torch.nn.Module], weight: torch.Tensor, device: torch.device
) -> torch.Tensor:
    if device.type == "npu" and weight.dtype != torch.bfloat16:
        raise ValueError("DSPINE2 requires BF16 target vocabulary weights on NPU.")
    w = weight.detach().to(device=device)
    if w.dtype == torch.bfloat16:
        return w.contiguous()
    if w.dtype == torch.float8_e4m3fn and module is not None:
        sc = getattr(module, "weight_scale_inv", None)
        if sc is None:
            sc = getattr(module, "weight_scale", None)
        if isinstance(sc, torch.Tensor):
            sc_f = sc.detach().to(device=device, dtype=torch.float32)
            wf = w.to(torch.float32)
            if sc_f.ndim == 0 or sc_f.numel() == 1:
                return (wf * sc_f).to(torch.bfloat16).contiguous()
            if sc_f.ndim == 1 and sc_f.shape[0] == wf.shape[0]:
                return (wf * sc_f[:, None]).to(torch.bfloat16).contiguous()
            if sc_f.ndim == 2:
                br = max(1, (wf.shape[0] + sc_f.shape[0] - 1) // sc_f.shape[0])
                bc = max(1, (wf.shape[1] + sc_f.shape[1] - 1) // sc_f.shape[1])
                sc_exp = sc_f.repeat_interleave(br, dim=0)[
                    : wf.shape[0]
                ].repeat_interleave(bc, dim=1)[:, : wf.shape[1]]
                return (wf * sc_exp).to(torch.bfloat16).contiguous()
    return w.to(torch.bfloat16).contiguous()


def _resolve_full_vocab_weight(
    module: Optional[torch.nn.Module],
    weight: torch.Tensor,
    *,
    vocab_size: int,
    device: torch.device,
    tp_size: int,
    tp_device_group: Any,
) -> torch.Tensor:
    """Reconstruct unsharded `[vocab_size, hidden_size]` BF16 weight across `TP >= 1`."""
    local_w = _dequant_vocab_shard_if_needed(module, weight, device)
    if tp_size <= 1 or local_w.shape[0] >= vocab_size:
        return local_w[:vocab_size].contiguous()

    H = local_w.shape[1]
    part_rows = local_w.shape[0]
    gathered = torch.empty((tp_size, part_rows, H), device=device, dtype=torch.bfloat16)
    dist.all_gather_into_tensor(gathered, local_w, group=tp_device_group)

    if (
        module is not None
        and hasattr(module, "_get_indices")
        and hasattr(module, "num_embeddings_padded")
    ):
        full = torch.zeros((vocab_size, H), device=device, dtype=torch.bfloat16)
        num_org_pad = int(module.org_vocab_size_padded)
        num_emb_pad = int(module.num_embeddings_padded)
        num_emb = int(module.num_embeddings)
        org_v = int(module.org_vocab_size)
        org_pad_per_rank = num_org_pad // tp_size
        for r in range(tp_size):
            si = module._get_indices(
                num_emb_pad, num_org_pad, num_emb, org_v, r, tp_size
            )
            n_org = int(si.org_vocab_end_index - si.org_vocab_start_index)
            if n_org > 0 and si.org_vocab_start_index < vocab_size:
                end_org = min(int(si.org_vocab_end_index), vocab_size)
                full[int(si.org_vocab_start_index) : end_org].copy_(
                    gathered[r, : end_org - int(si.org_vocab_start_index)]
                )
            n_add = int(si.added_vocab_end_index - si.added_vocab_start_index)
            if n_add > 0 and si.added_vocab_start_index < vocab_size:
                end_add = min(int(si.added_vocab_end_index), vocab_size)
                full[int(si.added_vocab_start_index) : end_add].copy_(
                    gathered[
                        r,
                        org_pad_per_rank : org_pad_per_rank
                        + (end_add - int(si.added_vocab_start_index)),
                    ]
                )
        return full

    return gathered.reshape(tp_size * part_rows, H)[:vocab_size].contiguous()


def _resolve_req_identity(req: Any) -> Any:
    rid = getattr(req, "rid", None)
    return rid if rid is not None else id(req)


class Qwen4DSpine2Worker(BaseSpecWorker):
    """SpecV2 speculative worker for Qwen4-DSpine2."""

    _hosts_draft: bool = True

    def __init__(
        self,
        server_args: ServerArgs,
        gpu_id: int,
        tp_rank: Optional[int] = None,
        dp_rank: Optional[int] = None,
        moe_ep_rank: int = 0,
        nccl_port: int = 0,
        target_worker: Optional[TpModelWorker] = None,
    ):
        super().__init__()
        if target_worker is None:
            raise ValueError("Qwen4DSpine2Worker requires `target_worker`.")
        self._draft_worker = None
        self.draft_kv_ring = None
        self._target_worker = target_worker
        self.model_runner = target_worker.model_runner
        self.server_args = server_args
        self.gpu_id = gpu_id
        self.tp_rank = int(get_parallel().tp_rank) if tp_rank is None else int(tp_rank)
        self.dp_rank = dp_rank
        self.moe_ep_rank = moe_ep_rank
        self.nccl_port = nccl_port
        self.device = torch.device(target_worker.device)
        self._npu = self.device.type == "npu"
        if self._npu != (get_device().device == "npu"):
            raise ValueError("DSPINE2 configured and target device types differ.")
        self._graph_api, self._graph_cls = _draft_graph_api(self.device)
        if self._npu and self.device.index is None:
            self.device = torch.device("npu", self._graph_api.current_device())
        self._tp_sync = SpecTpSync(get_dp_tp_group())
        self._tp_sync.require(
            SpecTpSyncSite.DFLASH_TARGET,
            SpecTpSyncSite.DFLASH_SELECTOR,
            SpecTpSyncSite.DFLASH_ACCEPT_GREEDY,
        )

        spec_cfg = get_spec()
        draft_path = spec_cfg.speculative_draft_model_path
        if not draft_path:
            raise ValueError(
                "Qwen4DSpine2Worker requires `--speculative-draft-model-path`."
            )

        if get_parallel().pp_size != 1:
            raise ValueError("DSPINE2 requires pipeline parallel size 1.")
        self.draft_hf_config = get_config(
            draft_path,
            trust_remote_code=get_model().trust_remote_code,
            revision=spec_cfg.speculative_draft_model_revision,
        )
        self.cfg = Qwen4DSpine2Config.from_hf_config(self.draft_hf_config)
        self.block_size = int(
            spec_cfg.speculative_num_draft_tokens or self.cfg.block_size
        )
        if self.block_size != self.cfg.block_size:
            raise ValueError(
                f"Qwen4-DSpine2 checkpoint trained with fixed block_size={self.cfg.block_size}, "
                f"got --speculative-num-draft-tokens={self.block_size}."
            )

        self._mask_token_id = int(self.cfg.mask_token_id)
        self._topk_cand = int(self.cfg.pass1_topk_cand)
        self._use_fp8 = bool(not self._npu and self.cfg.use_fp8_weights and is_cuda())
        if self._use_fp8:
            major, minor = torch.cuda.get_device_capability(self.device)
            if not (major >= 9 or (major == 8 and minor >= 9)):
                self._use_fp8 = False

        supports_triton = not self._npu and (is_cuda() or is_hip() or is_xpu())
        self._use_triton_prepare_block = supports_triton
        self._use_triton_accept_bonus = supports_triton
        self._use_commit_metadata = (
            not self._npu and is_cuda() and envs.SGLANG_OPT_DFLASH_COMMIT_METADATA.get()
        )

        self._block_pos_offsets = torch.arange(
            self.block_size, dtype=torch.int64, device=self.device
        ).unsqueeze(0)
        # Lockstep deterministic RNG across all TP ranks so stochastic draft/verify stay identical
        self._rng = torch.Generator(device=self.device)
        self._rng.manual_seed(target_worker.random_seed)
        self._exact_sampler = None if self._npu else ExactSampler()
        self._draft_weight_update_error = (
            "DSPINE2 packs target embeddings and output weights into its draft; "
            "online weight updates require restarting the worker."
        )
        self.model_runner.model._derived_weight_cache_error = self._draft_weight_update_error

        self._accept_bonus_buffer_cap: int = 0
        self._accept_bonus_buffer_slot: int = 0
        self._accept_len_buf: Optional[torch.Tensor] = None
        self._commit_lens_bufs: List[torch.Tensor] = []
        self._bonus_id_bufs: List[torch.Tensor] = []
        self._out_tokens_bufs: List[torch.Tensor] = []
        self._new_seq_lens_bufs: List[torch.Tensor] = []
        self._mamba_commit_buffers: Optional[Tuple[torch.Tensor, torch.Tensor]] = None
        self._slot_req_rid: Dict[int, Tuple[Any, int]] = {}

        self._draft_graphs: Dict[Tuple[int, str], Any] = {}
        self._capture_bs_list: List[int] = []
        self._graph_pool = None
        self._hooks: List[torch.utils.hooks.RemovableHandle] = []
        self._in_eager_verify: bool = False

        if self._hosts_draft:
            self.draft_model = Qwen4DSpine2DraftModel(self.draft_hf_config).to(
                self.device
            )
            draft_rev = getattr(spec_cfg, "speculative_draft_model_revision", None)
            draft_sd = _load_draft_checkpoint_weights(
                draft_path,
                torch.device("cpu") if self._npu else self.device,
                revision=draft_rev,
            )
            self.draft_model.load_weights(draft_sd.items())
            del draft_sd
            self.draft_model.eval()
            self._pack_draft()
            logger.info(
                "Loaded Qwen4DSpine2DraftModel from %s (block_size=%d, proposals=%d)",
                draft_path,
                self.block_size,
                self.cfg.num_proposals,
            )

    def __getattr__(self, name: str):
        if name == "_target_worker":
            raise AttributeError(name)
        return getattr(self.target_worker, name)

    @property
    def preloaded_weights_bytes(self) -> int:
        # Draft weights and workspace are allocated before the target's KV budget
        # is measured, after the initial device-memory baseline was taken.
        return 0

    @property
    def spec_v2_attn_backends(self) -> tuple:
        return (self.target_worker.model_runner.attn_backend,)

    def get_confidence_budget_prepare(self):
        return None

    def set_dspark_forced_budget_frac(self, frac: Optional[float]) -> None:
        return None

    def dump_info_records(self) -> Optional[dict]:
        return None

    def clear_info_records(self) -> None:
        return None

    def _build_qsa_kv_pool_descs(
        self, target_runner, target_model: torch.nn.Module
    ) -> Dict[int, QSAKVPoolDesc]:
        kv_pool = target_runner.token_to_kv_pool
        full_pool = getattr(kv_pool, "full_kv_pool", kv_pool)
        layer_map = getattr(kv_pool, "full_attention_layer_id_mapping", None)
        start_layer = int(getattr(full_pool, "start_layer", 0) or 0)
        page_size = max(1, int(getattr(full_pool, "page_size", 1) or 1))
        quant_method = getattr(full_pool, "quant_method", None)
        quant_name = str(getattr(quant_method, "name", "unquantized") or "unquantized")
        pool_cls_name = type(full_pool).__name__

        k_buf_list = getattr(full_pool, "k_buffer", None)
        v_buf_list = getattr(full_pool, "v_buffer", None)
        k_sc_list = getattr(full_pool, "k_scale_buffer", None)
        v_sc_list = getattr(full_pool, "v_scale_buffer", None)
        nat_k_sc_list = getattr(full_pool, "native_k_scale_buffer", None)
        nat_v_sc_list = getattr(full_pool, "native_v_scale_buffer", None)

        descs: Dict[int, QSAKVPoolDesc] = {}
        lm_layers = target_model.model.layers
        for lid in self._qsa_lids:
            local_idx = (
                int(layer_map[lid])
                if isinstance(layer_map, dict) and lid in layer_map
                else (lid - start_layer)
            )
            if isinstance(k_buf_list, (list, tuple)) and 0 <= local_idx < len(k_buf_list):
                k_buf = k_buf_list[local_idx]
                v_buf = v_buf_list[local_idx]
            else:
                k_buf = kv_pool.layer_router.read(lid).key()
                v_buf = kv_pool.layer_router.read(lid).value()

            if self._npu:
                if quant_name != "unquantized":
                    raise ValueError("DSPINE2 requires unquantized BF16 QSA on NPU.")
                descs[lid] = QSAKVPoolDesc.from_npu_bf16(
                    k_buf, v_buf, heads=self.draft_model._local_kv_heads,
                    page_size=page_size, device=self.device,
                )
                continue

            is_hnd = bool(getattr(full_pool, "use_hnd", False)) or (k_buf.ndim == 4)
            eff_ps = int(k_buf.shape[2]) if k_buf.ndim == 4 else page_size

            layer_obj = lm_layers[lid]
            attn_mod = getattr(layer_obj, "attn", None)
            if attn_mod is None and hasattr(layer_obj, "self_attn"):
                attn_mod = getattr(layer_obj.self_attn, "attn", None)

            if quant_name in ("fp4_e4m3_block16", "nvfp4"):
                kv_mode = 1
                ks_b = (
                    k_sc_list[local_idx]
                    if isinstance(k_sc_list, (list, tuple))
                    else nat_k_sc_list[local_idx]
                )
                vs_b = (
                    v_sc_list[local_idx]
                    if isinstance(v_sc_list, (list, tuple))
                    else nat_v_sc_list[local_idx]
                )
                ks_u8 = ks_b.view(torch.uint8)
                vs_u8 = vs_b.view(torch.uint8)
                is_hnd_sc = ks_u8.ndim == 4
                k_gsc, v_gsc = 1.0, 1.0
                if quant_name == "nvfp4" and hasattr(quant_method, "get_bmm_scales"):
                    k_gsc, v_gsc = quant_method.get_bmm_scales(lid)
                descs[lid] = QSAKVPoolDesc(
                    k_buf=k_buf.view(torch.uint8),
                    v_buf=v_buf.view(torch.uint8),
                    k_scale_buf=ks_u8,
                    v_scale_buf=vs_u8,
                    stride_ks=k_buf.stride(0),
                    stride_kh=k_buf.stride(1),
                    stride_kp=(k_buf.stride(2) if is_hnd else 0),
                    stride_vs=v_buf.stride(0),
                    stride_vh=v_buf.stride(1),
                    stride_vp=(v_buf.stride(2) if is_hnd else 0),
                    stride_kss=ks_u8.stride(0),
                    stride_ksh=(ks_u8.stride(1) if ks_u8.ndim >= 3 else 16),
                    stride_ksp=(ks_u8.stride(2) if is_hnd_sc else 0),
                    stride_vss=vs_u8.stride(0),
                    stride_vsh=(vs_u8.stride(1) if vs_u8.ndim >= 3 else 16),
                    stride_vsp=(vs_u8.stride(2) if is_hnd_sc else 0),
                    k_global_scale=float(k_gsc),
                    v_global_scale=float(v_gsc),
                    is_hnd=is_hnd,
                    is_hnd_scale=is_hnd_sc,
                    page_size=eff_ps,
                    kv_quant_mode=kv_mode,
                )
            elif (
                quant_name == "fp4_mx_block16" or pool_cls_name == "MHATokenToKVPoolFP4"
            ):
                ks_u8 = k_sc_list[local_idx].view(torch.uint8)
                vs_u8 = v_sc_list[local_idx].view(torch.uint8)
                is_hnd_sc = ks_u8.ndim == 4
                descs[lid] = QSAKVPoolDesc(
                    k_buf=k_buf.view(torch.uint8),
                    v_buf=v_buf.view(torch.uint8),
                    k_scale_buf=ks_u8,
                    v_scale_buf=vs_u8,
                    stride_ks=k_buf.stride(0),
                    stride_kh=k_buf.stride(1),
                    stride_kp=(k_buf.stride(2) if is_hnd else 0),
                    stride_vs=v_buf.stride(0),
                    stride_vh=v_buf.stride(1),
                    stride_vp=(v_buf.stride(2) if is_hnd else 0),
                    stride_kss=ks_u8.stride(0),
                    stride_ksh=(ks_u8.stride(1) if ks_u8.ndim >= 3 else 16),
                    stride_ksp=(ks_u8.stride(2) if is_hnd_sc else 0),
                    stride_vss=vs_u8.stride(0),
                    stride_vsh=(vs_u8.stride(1) if vs_u8.ndim >= 3 else 16),
                    stride_vsp=(vs_u8.stride(2) if is_hnd_sc else 0),
                    k_global_scale=1.0,
                    v_global_scale=1.0,
                    is_hnd=is_hnd,
                    is_hnd_scale=is_hnd_sc,
                    page_size=eff_ps,
                    kv_quant_mode=2,
                )
            else:
                k_gsc, v_gsc = 1.0, 1.0
                if k_buf.dtype == torch.float8_e4m3fn and attn_mod is not None:
                    ks_val = getattr(attn_mod, "k_scale_float", None)
                    vs_val = getattr(attn_mod, "v_scale_float", None)
                    if isinstance(ks_val, (int, float)) and float(ks_val) > 0.0:
                        k_gsc = float(ks_val)
                    if isinstance(vs_val, (int, float)) and float(vs_val) > 0.0:
                        v_gsc = float(vs_val)
                descs[lid] = QSAKVPoolDesc.from_plain_tensors(
                    k_buf,
                    v_buf,
                    k_global_scale=k_gsc,
                    v_global_scale=v_gsc,
                    page_size=eff_ps,
                )
        return descs

    def _pack_draft(self) -> None:
        target_model = self.target_worker.model_runner.model
        embed_mod = unwrap_lora_layer(getattr(target_model.model, "embed_tokens", None))
        head_mod = unwrap_lora_layer(getattr(target_model, "lm_head", None))
        if hasattr(target_model, "get_embed_and_head"):
            raw_embed_w, raw_head_w = target_model.get_embed_and_head()
        else:
            raw_embed_w = embed_mod.weight
            raw_head_w = head_mod.weight

        parallel = get_parallel()
        tp_size = int(parallel.tp_size)
        tp_rank = int(parallel.tp_rank)
        tp_group_coord = parallel.tp_group
        tp_device_group = getattr(tp_group_coord, "device_group", None)

        if self._npu and tp_size > 1 and tp_device_group is None:
            raise RuntimeError("DSPINE2 needs a TP device group for NPU capture.")

        embed_w_full = _resolve_full_vocab_weight(
            embed_mod,
            raw_embed_w,
            vocab_size=self.cfg.vocab_size,
            device=self.device,
            tp_size=tp_size,
            tp_device_group=tp_device_group,
        )
        head_w_full = _resolve_full_vocab_weight(
            head_mod,
            raw_head_w,
            vocab_size=self.cfg.vocab_size,
            device=self.device,
            tp_size=tp_size,
            tp_device_group=tp_device_group,
        )

        decode_cfg = get_exec().graph.cuda_graph_config.decode
        max_graph_bs = 32
        if decode_cfg.backend != Backend.DISABLED:
            if decode_cfg.bs:
                max_graph_bs = max(int(b) for b in decode_cfg.bs)
            elif decode_cfg.max_bs:
                max_graph_bs = int(decode_cfg.max_bs)
        max_sched_bs = int(get_schedule().max_running_requests or 32)
        self._max_bs = max(max_graph_bs, max_sched_bs)
        if target_model.model.config.hidden_size != self.cfg.hidden_size:
            raise ValueError("DSPINE2 target hidden width does not match the checkpoint.")
        if len(target_model.model.layers) != 40:
            raise ValueError("DSPINE2 requires the 40-layer Qwen4-35B-A3B target.")

        def _graph_safe_tp_all_reduce(x: torch.Tensor) -> torch.Tensor:
            dist.all_reduce(x, op=dist.ReduceOp.SUM, group=tp_device_group)
            return x

        self.draft_model.bind_target_vocab_and_pack(
            embed_w_full,
            head_w_full,
            device=self.device,
            use_fp8=self._use_fp8,
            max_bs=self._max_bs,
            tp_rank=tp_rank,
            tp_size=tp_size,
            tp_group=tp_device_group,
            all_reduce_fn=(_graph_safe_tp_all_reduce if tp_size > 1 else None),
        )
        del head_w_full


    def init_attention_backends(self) -> None:
        if not self._hosts_draft:
            return

        target_runner = self.target_worker.model_runner
        target_model = target_runner.model
        lm_layers = target_model.model.layers
        prep_fn = (
            getattr(lm_layers[0], "_prepare_attn_stage", None) if lm_layers else None
        )
        native_aux_supported = (
            prep_fn is not None and "captured" in inspect.signature(prep_fn).parameters
        )
        self._use_hook_aux_capture = not native_aux_supported
        if self._use_hook_aux_capture:
            raise ValueError("DSPINE2 requires native Qwen4 auxiliary hidden-state capture.")
        if not getattr(target_model, "capture_aux_hidden_states", False):
            target_model.set_dflash_layers_to_capture(list(self.cfg.target_layer_ids))

        parallel = get_parallel()
        tp_size = int(parallel.tp_size)
        tp_rank = int(parallel.tp_rank)

        # Resolve shared Target QSA KV pools & GDN Mamba state pools
        self._qsa_lids = tuple(self.cfg.qsa_target_layers)  # (23, 27, 31, 35, 39)
        self._qsa_kv_descs = self._build_qsa_kv_pool_descs(target_runner, target_model)
        self._qsa_k_pools = {lid: d.k_buf for lid, d in self._qsa_kv_descs.items()}
        self._qsa_v_pools = {lid: d.v_buf for lid, d in self._qsa_kv_descs.items()}

        attn_backend = target_runner.attn_backend
        self._need_mamba_verify_commit = mambaish_config(
            target_runner.model_config
        ) is not None and hasattr(attn_backend, "update_mamba_state_after_mtp_verify")
        verify_backend = (
            attn_backend.target_verify_backend()
            if hasattr(attn_backend, "target_verify_backend")
            else attn_backend
        )
        linear_backend = getattr(verify_backend, "linear_attn_backend", verify_backend)
        if not hasattr(linear_backend, "state_layer_cache") or not self._need_mamba_verify_commit:
            raise ValueError("DSPINE2 requires a target GDN backend with verify-state commit support.")
        self._linear_backend = linear_backend
        self._gdn_ssm_pools = {
            lid: linear_backend.state_layer_cache(lid).temporal
            for lid in self.cfg.required_gdn_layers
        }

        if self._npu:
            for pool in self._gdn_ssm_pools.values():
                if (
                    pool.device != self.device
                    or pool.dtype not in (torch.bfloat16, torch.float32)
                    or pool.shape[1:] != (32 // tp_size, 128, 128)
                    or pool.stride()[-2:] != (128, 1)
                ):
                    raise ValueError("Unsupported DSPINE2 temporal state.")

        processors = [
            m for m in target_model.modules() if isinstance(m, LogitsProcessor)
        ]
        self._target_logits_processor = processors[0] if len(processors) == 1 else None
        if self._target_logits_processor is not None:
            self._target_logits_processor.defer_verify_gather = True

        # Allocate compact per-request Draft state pools (`~18 MB` total for 64 requests!)
        req_pool = target_runner.req_to_token_pool
        self._max_reqs = int(req_pool.req_to_token.shape[0])
        H = self.cfg.hidden_size
        K_sel = self.cfg.k_sel
        self._req_h_prev = torch.zeros(
            (self._max_reqs, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_aux_prev = torch.zeros(
            (self._max_reqs, 5, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd34 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd38 = torch.zeros(
            (self._max_reqs, 3, H), device=self.device, dtype=torch.bfloat16
        )
        self._req_bnd_val = torch.zeros(
            (self._max_reqs, 3), device=self.device, dtype=torch.bool
        )
        self._req_qsa_phys = torch.full(
            (5, self._max_reqs, K_sel), -1, device=self.device, dtype=torch.int32
        )
        self._req_qsa_cnt = torch.zeros(
            (5, self._max_reqs), device=self.device, dtype=torch.int32
        )
        self._req_mrope_delta = torch.zeros(
            (self._max_reqs,), device=self.device, dtype=torch.int64
        )
        self._dummy_gdn_ext = torch.zeros(
            (1, H), device=self.device, dtype=torch.bfloat16
        )

        # Static capture buffers populated inside Target's `TARGET_VERIFY` CUDA Graph
        max_ver_rows = self._max_bs * self.block_size
        self._verify_cap_rows = max_ver_rows
        self._verify_final_hid = torch.zeros(
            (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
        )
        self._verify_aux_hid = (
            torch.zeros((max_ver_rows, 5 * H), device=self.device, dtype=torch.bfloat16)
            if self._use_hook_aux_capture
            else None
        )
        self._verify_gdn_x = {
            34: torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            ),
            38: torch.zeros(
                (max_ver_rows, H), device=self.device, dtype=torch.bfloat16
            ),
        }
        self._verify_qsa_idx = torch.full(
            (5, max_ver_rows, 2056), -1, device=self.device, dtype=torch.int32
        )
        self._verify_qsa_cols_graph: Dict[int, int] = {lid: 512 for lid in self._qsa_lids}
        self._verify_qsa_cols_eager: Dict[int, int] = {lid: 512 for lid in self._qsa_lids}
        self._npu_verify_width = None
        self._npu_verify_layers = set()

        self._extend_final_hid: Optional[torch.Tensor] = None
        self._extend_aux_taps: Dict[int, torch.Tensor] = {}
        self._extend_gdn_x: Dict[int, torch.Tensor] = {}
        self._extend_qsa_idx: Dict[int, torch.Tensor] = {}

        self._install_target_hooks(target_model)
        self._alloc_step_staging_buffers(self._max_bs)

        first_kvd = self._qsa_kv_descs[self._qsa_lids[0]]
        logger.info(
            "Qwen4DSpine2Worker initialized: tp=%d/%d, fp8=%s, kv_mode=%d (hnd=%s, k_sc=%.4g), topk_cand=%d, k_sel=%d, max_bs=%d",
            tp_rank,
            tp_size,
            self.draft_model.use_fp8,
            first_kvd.kv_quant_mode,
            first_kvd.is_hnd,
            first_kvd.k_global_scale,
            self._topk_cand,
            K_sel,
            self._max_bs,
        )

    def _install_target_hooks(self, target_model: torch.nn.Module) -> None:
        """Non-invasive runtime pre-hooks (0 source edits to `qwen4_exp.py`)."""
        lm_model = target_model.model

        def _is_verify_call(fb) -> bool:
            if fb is not None and hasattr(fb, "forward_mode"):
                return bool(fb.forward_mode.is_target_verify())
            return bool(
                self._graph_api.is_current_stream_capturing() or self._in_eager_verify
            )

        def _lp_pre_hook(mod, args):
            if len(args) < 2 or not isinstance(args[1], torch.Tensor):
                return
            h = args[1]
            fb = args[3] if len(args) > 3 else None
            n = h.shape[0]
            if _is_verify_call(fb):
                if n > self._verify_cap_rows:
                    raise RuntimeError(
                        f"DSPINE2 verify hidden capture exceeded capacity: {n} > {self._verify_cap_rows}."
                    )
                self._verify_final_hid[:n].copy_(h)
            else:
                self._extend_final_hid = h

        self._hooks.append(
            target_model.logits_processor.register_forward_pre_hook(_lp_pre_hook)
        )

        for glid in (34, 38):
            lin_mod = lm_model.layers[glid].linear_attn

            def _make_gdn_hook(layer_id: int):
                def _gdn_pre(mod, args):
                    x_in = args[0][0] if isinstance(args[0], tuple) else args[0]
                    fb = args[1] if len(args) > 1 else None
                    n = x_in.shape[0]
                    if _is_verify_call(fb):
                        if n > self._verify_cap_rows:
                            raise RuntimeError(
                                f"DSPINE2 verify GDN capture exceeded capacity: {n} > {self._verify_cap_rows}."
                            )
                        self._verify_gdn_x[layer_id][:n].copy_(x_in)
                    else:
                        self._extend_gdn_x[layer_id] = x_in

                return _gdn_pre

            self._hooks.append(lin_mod.register_forward_pre_hook(_make_gdn_hook(glid)))

        for slot, qlid in enumerate(self._qsa_lids):
            attn_mod = lm_model.layers[qlid].attn

            def _make_qsa_hook(s_idx: int, layer_id: int):
                def _qsa_pre(mod, args, kwargs):
                    topk = kwargs.get("topk_indices", None)
                    if topk is None:
                        return
                    fb = args[3] if len(args) > 3 else None
                    n, cols = topk.shape
                    if _is_verify_call(fb):
                        if n > self._verify_cap_rows:
                            raise RuntimeError(
                                f"DSPINE2 verify QSA capture exceeded capacity: {n} > {self._verify_cap_rows}."
                            )
                        if cols != 512 and not (2048 <= cols <= 2056):
                            raise ValueError(f"Unsupported DSPINE2 QSA index width: {cols}")
                        if self._npu:
                            if self._npu_verify_width not in (None, cols):
                                raise ValueError("DSPINE2 needs one verify index width.")
                            self._npu_verify_width = cols
                            self._npu_verify_layers.add(layer_id)
                        c_lim = cols
                        self._verify_qsa_idx[s_idx, :n, :c_lim].copy_(topk[:, :c_lim])
                        if torch.cuda.is_current_stream_capturing():
                            self._verify_qsa_cols_graph[layer_id] = c_lim
                        else:
                            self._verify_qsa_cols_eager[layer_id] = c_lim
                    else:
                        self._extend_qsa_idx[layer_id] = topk

                return _qsa_pre

            self._hooks.append(
                attn_mod.register_forward_pre_hook(
                    _make_qsa_hook(slot, qlid), with_kwargs=True
                )
            )

        if self._use_hook_aux_capture:
            H = self.cfg.hidden_size
            for tap_idx, src_lid in enumerate(self.cfg.target_layer_ids):
                cap_lid = int(src_lid) + 1
                cap_layer = lm_model.layers[cap_lid]
                lin_sub = getattr(cap_layer, "linear_attn", None)
                attn_sub = getattr(cap_layer, "self_attention", None) or getattr(
                    cap_layer, "self_attn", None
                )
                if lin_sub is not None:

                    def _make_aux_lin_hook(t_idx: int):
                        c0, c1 = t_idx * H, (t_idx + 1) * H

                        def _aux_lin_pre(mod, args):
                            x_in = args[0][0] if isinstance(args[0], tuple) else args[0]
                            fb = args[1] if len(args) > 1 else None
                            n = x_in.shape[0]
                            if _is_verify_call(fb) and n <= self._verify_cap_rows:
                                self._verify_aux_hid[:n, c0:c1].copy_(x_in)
                            else:
                                self._extend_aux_taps[t_idx] = x_in

                        return _aux_lin_pre

                    self._hooks.append(
                        lin_sub.register_forward_pre_hook(_make_aux_lin_hook(tap_idx))
                    )
                elif attn_sub is not None:

                    def _make_aux_attn_hook(t_idx: int):
                        c0, c1 = t_idx * H, (t_idx + 1) * H

                        def _aux_attn_pre(mod, args, kwargs):
                            x_in = kwargs.get("hidden_states", None)
                            if x_in is None and len(args) > 1:
                                x_in = args[1]
                            if x_in is None:
                                return
                            fb = kwargs.get(
                                "forward_batch",
                                args[2] if len(args) > 2 else None,
                            )
                            n = x_in.shape[0]
                            if _is_verify_call(fb) and n <= self._verify_cap_rows:
                                self._verify_aux_hid[:n, c0:c1].copy_(x_in)
                            else:
                                self._extend_aux_taps[t_idx] = x_in

                        return _aux_attn_pre

                    self._hooks.append(
                        attn_sub.register_forward_pre_hook(
                            _make_aux_attn_hook(tap_idx), with_kwargs=True
                        )
                    )
                else:
                    raise RuntimeError(
                        f"Cannot locate attention submodule on layer {cap_lid} for DSpine2 aux tap {tap_idx}"
                    )

    def _alloc_step_staging_buffers(self, max_bs: int) -> None:
        H = self.cfg.hidden_size
        K_sel = self.cfg.k_sel
        B_prop = self.cfg.num_proposals
        dev = self.device

        self._g_req_idx = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)
        self._g_prefix_lens = torch.zeros((max_bs,), device=dev, dtype=torch.int64)
        self._g_anc_tok = torch.zeros((max_bs,), device=dev, dtype=torch.int64)
        self._g_anc_pos = torch.ones((max_bs,), device=dev, dtype=torch.int64)
        self._g_valid_prev = torch.zeros((max_bs,), device=dev, dtype=torch.bool)
        self._g_h_prev = torch.zeros((max_bs, H), device=dev, dtype=torch.bfloat16)
        self._g_aux_prev = torch.zeros((max_bs, 5, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd34 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd38 = torch.zeros((max_bs, 3, H), device=dev, dtype=torch.bfloat16)
        self._g_bnd_val = torch.zeros((max_bs, 3), device=dev, dtype=torch.bool)
        self._g_qsa_sel = torch.full(
            (5, max_bs, K_sel), -1, device=dev, dtype=torch.int32
        )
        self._g_qsa_cnt = torch.zeros((5, max_bs), device=dev, dtype=torch.int32)
        self._g_mamba_slots = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)

        self._g_temps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_top_ks = torch.full((max_bs,), -1, device=dev, dtype=torch.int32)
        self._g_top_ps = torch.ones((max_bs,), device=dev, dtype=torch.float32)
        self._g_min_ps = torch.zeros((max_bs,), device=dev, dtype=torch.float32)
        self._g_is_greedy = torch.ones((max_bs,), device=dev, dtype=torch.bool)
        self._g_u_rand = torch.zeros((max_bs, B_prop), device=dev, dtype=torch.float32)

        self._verify_block_ids_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_positions_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )
        self._verify_cache_loc_buf = torch.zeros(
            (max_bs, self.block_size), device=dev, dtype=torch.int64
        )

    def _run_staged_draft_step(self, bs_g: int, mode: str) -> None:
        """Graph-capturable body: gathers per-request pools + Mamba slots + executes 5-Layer Draft + Tail!"""
        _stage_draft_graph_inputs_kernel[(bs_g, 11)](
            self._g_req_idx,
            self._g_prefix_lens,
            self._req_mrope_delta,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            self._req_qsa_phys,
            self._req_qsa_cnt,
            self._g_anc_pos,
            self._g_valid_prev,
            self._g_h_prev,
            self._g_aux_prev,
            self._g_bnd34,
            self._g_bnd38,
            self._g_bnd_val,
            self._g_qsa_sel,
            self._g_qsa_cnt,
            bs_g,
            self._max_reqs,
            self._g_qsa_sel.shape[1],
            D=self.cfg.hidden_size,
            K_SEL=self.cfg.k_sel,
            num_warps=4,
        )

        req_pool = self.model_runner.req_to_token_pool
        req_to_mamba = getattr(req_pool, "req_index_to_mamba_index_mapping", None)
        if req_to_mamba is None:
            req_to_mamba = req_pool.req_to_mamba_index
        safe_req = self._g_req_idx[:bs_g].clamp(min=0, max=self._max_reqs - 1).long()
        raw_mslots = req_to_mamba.index_select(0, safe_req).to(torch.int32)
        self._g_mamba_slots[:bs_g].copy_(
            torch.where(
                self._g_req_idx[:bs_g] >= 0,
                raw_mslots,
                torch.full_like(raw_mslots, -1),
            )
        )

        qsa_sel_dict = {
            lid: self._g_qsa_sel[i, :bs_g] for i, lid in enumerate(self._qsa_lids)
        }
        qsa_cnt_dict = {
            lid: self._g_qsa_cnt[i, :bs_g] for i, lid in enumerate(self._qsa_lids)
        }
        gdn_bnd_dict = {
            34: self._g_bnd34[:bs_g],
            38: self._g_bnd38[:bs_g],
        }

        self.draft_model.forward_draft_step(
            anc_tok=self._g_anc_tok[:bs_g],
            anc_pos=self._g_anc_pos[:bs_g],
            valid_prev=self._g_valid_prev[:bs_g],
            h_prev=self._g_h_prev[:bs_g],
            aux_prev=self._g_aux_prev[:bs_g],
            qsa_k_pools=self._qsa_k_pools,
            qsa_v_pools=self._qsa_v_pools,
            qsa_kv_descs=self._qsa_kv_descs,
            qsa_sel_slots=qsa_sel_dict,
            qsa_sel_cnts=qsa_cnt_dict,
            gdn_ssm_pools=self._gdn_ssm_pools,
            gdn_mamba_slots=self._g_mamba_slots[:bs_g],
            gdn_bnd_x=gdn_bnd_dict,
            gdn_bnd_valid=self._g_bnd_val[:bs_g],
            gdn_k_last=True,
            sampling_mode=mode,
            temps=self._g_temps[:bs_g] if mode == "stochastic" else None,
            top_ks=self._g_top_ks[:bs_g] if mode == "stochastic" else None,
            top_ps=self._g_top_ps[:bs_g] if mode == "stochastic" else None,
            min_ps=self._g_min_ps[:bs_g] if mode == "stochastic" else None,
            is_greedy_mask=self._g_is_greedy[:bs_g] if mode == "stochastic" else None,
            u_rand=self._g_u_rand[:bs_g] if mode == "stochastic" else None,
        )

    def init_cuda_graphs(self) -> None:
        if not self._hosts_draft:
            return
        decode_cfg = get_exec().graph.cuda_graph_config.decode
        api = self._graph_api
        if decode_cfg.backend == Backend.DISABLED:
            if self._npu:
                raise RuntimeError("DSPINE2 needs ACLGraph decode.")
            logger.info(
                "Qwen4DSpine2Worker: CUDA graph disabled by config; running Draft eager."
            )
            return

        target_runner = self.target_worker.model_runner
        t_graph_runner = getattr(target_runner, "decode_cuda_graph_runner", None)
        cand_bs = (
            list(getattr(t_graph_runner, "capture_bs", None) or [])
            if t_graph_runner is not None
            else []
        )
        if self._npu and self._npu_verify_layers != set(self._qsa_lids):
            raise RuntimeError("Missing target verify QSA hooks.")
        if self._npu and not cand_bs:
            raise RuntimeError("Missing target verify graph buckets.")
        if not cand_bs and decode_cfg.bs:
            cand_bs = list(decode_cfg.bs)
        if not cand_bs:
            cand_bs = [b for b in (1, 2, 4, 8, 12, 16, 24, 32) if b <= self._max_bs]

        max_cand = max(int(b) for b in cand_bs)
        if max_cand > self._max_bs:
            raise RuntimeError("DSPINE2 target graph exceeds the configured workspace capacity.")

        self._capture_bs_list = sorted({int(b) for b in cand_bs if int(b) > 0})
        if not self._capture_bs_list:
            if self._npu:
                raise RuntimeError("Empty ACLGraph bucket list.")
            return

        self._g_req_idx.fill_(-1)
        self._g_prefix_lens.zero_()
        self._g_anc_tok.zero_()
        self._g_temps.fill_(1.0)
        self._g_top_ks.fill_(20)
        self._g_top_ps.fill_(0.95)
        self._g_min_ps.fill_(0.0)
        self._g_is_greedy.fill_(False)

        if self.draft_model._tp_size > 1 and self.draft_model._tp_group is not None:
            # Ensure NCCL communicator on `tp_device_group` is eagerly initialized before stream capture
            warm = torch.zeros((1,), device=self.device, dtype=torch.float32)
            dist.all_reduce(
                warm, op=dist.ReduceOp.SUM, group=self.draft_model._tp_group
            )
            api.synchronize(self.device)

        pool = None if self._npu else api.graph_pool_handle
        self._graph_pool = pool() if callable(pool) else None
        opts = {} if self._graph_pool is None else {"pool": self._graph_pool}
        s_cap = api.Stream(device=self.device)
        if self._npu:
            opts["stream"] = s_cap
        s_cap.wait_stream(api.current_stream(self.device))
        with api.stream(s_cap):
            for bs_g in self._capture_bs_list:
                for mode in ("greedy", "stochastic"):
                    for _ in range(2):
                        self._run_staged_draft_step(bs_g, mode)
                    api.synchronize(self.device)
                    g = self._graph_cls()
                    with api.graph(g, **opts):
                        self._run_staged_draft_step(bs_g, mode)
                    self._draft_graphs[(bs_g, mode)] = g
        api.current_stream(self.device).wait_stream(s_cap)
        logger.info(
            "Qwen4DSpine2Worker captured %d draft graphs (buckets=%s, greedy+stochastic)",
            len(self._draft_graphs),
            self._capture_bs_list,
        )

    def _commit_extend_states(
        self, batch: ScheduleBatch, aux_hid: torch.Tensor
    ) -> None:
        try:
            self._commit_extend_states_impl(batch, aux_hid)
        finally:
            self._extend_final_hid = None
            self._extend_gdn_x.clear()
            self._extend_qsa_idx.clear()

    def _commit_extend_states_impl(
        self, batch: ScheduleBatch, aux_hid: torch.Tensor
    ) -> None:
        ext_lens = batch.extend_lens
        if not ext_lens:
            return
        bs = len(ext_lens)
        req_idx = batch.req_pool_indices[:bs].to(torch.int64)
        new_seqlens = batch.seq_lens[:bs].to(torch.int64)

        req_pool_cpu = getattr(batch, "req_pool_indices_cpu", None)
        slots_cpu = (
            [int(x) for x in req_pool_cpu[:bs].tolist()]
            if req_pool_cpu is not None
            else [int(x) for x in req_idx.detach().cpu().tolist()]
        )

        # Record per-request M-RoPE position delta (0 for pure text, !=0 for Qwen4-VL images)
        deltas_cpu = []
        for req in batch.reqs[:bs]:
            mm = getattr(req, "multimodal_inputs", None)
            md = getattr(mm, "mrope_position_delta", None) if mm is not None else None
            deltas_cpu.append(
                int(md.flatten()[0].item()) if md is not None and md.numel() > 0 else 0
            )
        self._req_mrope_delta.index_copy_(
            0, req_idx, async_h2d(deltas_cpu, dtype=torch.int64, device=self.device)
        )

        cum_ends = list(itertools.accumulate(ext_lens))
        valid_rows = [i for i, el in enumerate(ext_lens) if int(el) > 0]
        if not valid_rows:
            return

        # Track per-slot request ownership to isolate fresh RadixCache hits from stale evicted request data,
        # while preserving multi-chunk continuation across Chunked Prefill!
        is_cont_cpu: List[bool] = []
        for i in valid_rows:
            r_slot = slots_cpu[i]
            cur_rid = (
                _resolve_req_identity(batch.reqs[i]) if i < len(batch.reqs) else None
            )
            prev = self._slot_req_rid.get(r_slot)
            prefix = int(batch.prefix_lens[i])
            is_cont_cpu.append(cur_rid is not None and prev == (cur_rid, prefix))
            self._slot_req_rid[r_slot] = (cur_rid, prefix + int(ext_lens[i]))

        nv = len(valid_rows)
        v_req = req_idx[valid_rows]
        v_seqlens = new_seqlens[valid_rows]
        v_end_rows = async_h2d(
            [cum_ends[i] - 1 for i in valid_rows], dtype=torch.int64, device=self.device
        )
        v_ext_lens = async_h2d(
            [int(ext_lens[i]) for i in valid_rows],
            dtype=torch.int32,
            device=self.device,
        )
        v_is_cont = async_h2d(is_cont_cpu, dtype=torch.bool, device=self.device)

        assert self._extend_final_hid is not None, (
            "Missing captured L39 final_hidden during EXTEND"
        )
        g34 = self._extend_gdn_x.get(34)
        g38 = self._extend_gdn_x.get(38)
        has_gdn = (g34 is not None) and (g38 is not None)
        if not has_gdn:
            raise RuntimeError("DSPINE2 requires both GDN boundary captures during prefill.")

        _commit_extend_states_kernel[(nv, 6)](
            self._extend_final_hid,
            aux_hid,
            g34 if has_gdn else self._dummy_gdn_ext,
            g38 if has_gdn else self._dummy_gdn_ext,
            v_req,
            v_end_rows,
            v_ext_lens,
            v_is_cont,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            HAS_GDN=has_gdn,
            D=self.cfg.hidden_size,
            num_warps=8,
        )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        for s_idx, qlid in enumerate(self._qsa_lids):
            raw_idx = self._extend_qsa_idx.get(qlid)
            if raw_idx is None:
                raise RuntimeError(f"DSPINE2 did not capture QSA indices for layer {qlid}.")
            k_raw = raw_idx.shape[1]
            if self._npu and k_raw != 512 and not 2048 <= k_raw <= 2056:
                raise ValueError("Unsupported DSPINE2 extend index width.")
            is_blk = k_raw == 512
            _normalize_qsa_phys_slots_kernel[(nv,)](
                raw_idx,
                v_end_rows,
                v_req,
                v_seqlens,
                rtt,
                self._req_qsa_phys[s_idx],
                self._req_qsa_cnt[s_idx],
                raw_idx.stride(0),
                rtt.stride(0),
                K_RAW=k_raw,
                K_SEL=self.cfg.k_sel,
                W_LOC=self.cfg.w_loc,
                IS_BLOCK_IDX=is_blk,
                COMPRESS_RATIO=4,
                num_warps=4,
            )

        self._extend_final_hid = None
        self._extend_gdn_x.clear()
        self._extend_qsa_idx.clear()

    def _commit_verify_states(
        self,
        *,
        req_pool_indices: torch.Tensor,
        commit_lens: torch.Tensor,
        new_seq_lens: torch.Tensor,
        aux_hid: torch.Tensor,
        bs: int,
        used_cuda_graph: bool = False,
    ) -> None:
        _commit_verify_states_kernel[(bs, 6)](
            self._verify_final_hid,
            aux_hid,
            self._verify_gdn_x[34],
            self._verify_gdn_x[38],
            req_pool_indices,
            commit_lens,
            new_seq_lens,
            self._req_h_prev,
            self._req_aux_prev,
            self._req_bnd34,
            self._req_bnd38,
            self._req_bnd_val,
            B_VER=self.block_size,
            D=self.cfg.hidden_size,
            num_warps=8,
        )

        rtt = self.model_runner.req_to_token_pool.req_to_token
        cols_map = (
            self._verify_qsa_cols_graph
            if used_cuda_graph
            else self._verify_qsa_cols_eager
        )
        k_raw = int(cols_map.get(self._qsa_lids[0], 512))
        _normalize_qsa_phys_slots_5layer_kernel[(bs, 5)](
            self._verify_qsa_idx,
            commit_lens,
            req_pool_indices,
            new_seq_lens,
            rtt,
            self._req_qsa_phys,
            self._req_qsa_cnt,
            self._verify_qsa_idx.stride(0),
            self._verify_qsa_idx.stride(1),
            rtt.stride(0),
            self._max_reqs,
            k_raw,
            B_VER=self.block_size,
            K_SEL=self.cfg.k_sel,
            W_LOC=self.cfg.w_loc,
            COMPRESS_RATIO=4,
            num_warps=4,
        )

    def _ensure_accept_bonus_buffers(self, bs: int) -> None:
        if self._accept_bonus_buffer_cap >= int(bs):
            return
        new_cap = max(
            int(bs),
            self._accept_bonus_buffer_cap * 2
            if self._accept_bonus_buffer_cap > 0
            else 32,
        )
        dev = self.device
        self._accept_len_buf = torch.empty((new_cap,), dtype=torch.int32, device=dev)
        self._commit_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int32, device=dev) for _ in range(2)
        ]
        self._bonus_id_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._out_tokens_bufs = [
            torch.empty((new_cap, self.block_size), dtype=torch.int64, device=dev)
            for _ in range(2)
        ]
        self._new_seq_lens_bufs = [
            torch.empty((new_cap,), dtype=torch.int64, device=dev) for _ in range(2)
        ]
        self._accept_bonus_buffer_cap = new_cap

    def _update_target_mamba_state_after_verify(
        self,
        *,
        batch: ScheduleBatch,
        seq_lens_pre_verify: torch.Tensor,
        seq_lens_post_verify: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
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

        attn_backend.update_mamba_state_after_mtp_verify(
            last_correct_step_indices=last_correct_step_indices,
            mamba_track_indices=batch.mamba_track_indices,
            mamba_steps_to_track=mamba_steps_to_track,
            model=self.target_worker.model_runner.model,
            req_pool_indices=batch.req_pool_indices[: commit_lens.shape[0]],
            state_slots=attn_backend.forward_state_slots(commit_lens.shape[0], batch.mamba_track_indices),
        )

    @staticmethod
    def _seeded_uniforms(seeds, positions, width, stream):
        columns = torch.arange(width, device=seeds.device, dtype=torch.int32) + (stream << 16)
        bits = murmur_hash32(seeds.contiguous(), positions.contiguous(), columns)
        return (bits.to(torch.int64) >> 8).float() * (2.0 ** -24)

    def _stage_sampling_info(self, bs: int, bs_g: int, sampling_info, reqs) -> None:
        self._g_temps[:bs_g].fill_(1.0)
        self._g_top_ks[:bs_g].fill_(-1)
        self._g_top_ps[:bs_g].fill_(1.0)
        self._g_min_ps[:bs_g].fill_(0.0)
        self._g_is_greedy[:bs_g].fill_(True)

        if sampling_info is None:
            return
        if getattr(sampling_info, "temperatures", None) is not None:
            t_src = sampling_info.temperatures.view(-1)[:bs].to(torch.float32)
            self._g_temps[:bs].copy_(t_src)
            if getattr(sampling_info, "top_ks", None) is not None:
                raw_top_ks = sampling_info.top_ks.view(-1)[:bs]
                self._g_is_greedy[:bs].copy_((raw_top_ks == 1) | (t_src <= 1.0e-5))
            else:
                self._g_is_greedy[:bs].copy_(t_src <= 1.0e-5)
        else:
            self._g_is_greedy[:bs].fill_(sampling_info.facts.all_greedy)
        if getattr(sampling_info, "top_ks", None) is not None:
            self._g_top_ks[:bs].copy_(
                torch.where(sampling_info.top_ks.view(-1)[:bs] >= self.cfg.vocab_size, -1, sampling_info.top_ks.view(-1)[:bs]).to(torch.int32)
            )
        if getattr(sampling_info, "top_ps", None) is not None:
            self._g_top_ps[:bs].copy_(
                sampling_info.top_ps.view(-1)[:bs].to(torch.float32)
            )
        if getattr(sampling_info, "min_ps", None) is not None:
            self._g_min_ps[:bs].copy_(
                sampling_info.min_ps.view(-1)[:bs].to(torch.float32)
            )
        elif reqs:
            min_ps_cpu = [
                float(getattr(r.sampling_params, "min_p", 0.0) or 0.0)
                for r in reqs[:bs]
            ]
            if any(mp > 0.0 for mp in min_ps_cpu):
                self._g_min_ps[:bs].copy_(
                    async_h2d(min_ps_cpu, dtype=torch.float32, device=self.device)
                )
        self._g_u_rand[:bs_g].uniform_(generator=self._rng)
        if sampling_info.sampling_seeds is not None:
            self._g_u_rand[:bs].copy_(self._seeded_uniforms(
                sampling_info.sampling_seeds, self._g_prefix_lens[:bs], self.cfg.num_proposals, 0
            ))

    def forward_batch_generation(
        self,
        batch: ScheduleBatch,
        on_publish=None,
        pp_proxy_tensors=None,
    ) -> GenerationBatchResult:
        if not self._hosts_draft:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
            )
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)
            return batch_output

        # --- Phase A: Prefill / Extend ---
        if batch.forward_mode.is_extend() or batch.is_extend_in_batch:
            batch_output = self.target_worker.forward_batch_generation(
                batch,
                pp_proxy_tensors=pp_proxy_tensors,
                capture_hidden_mode=CaptureHiddenMode.FULL,
                return_iteration_ids=True,
            )
            batch_output.iteration_ids = None
            logits_output, next_token_ids = (
                batch_output.logits_output,
                batch_output.next_token_ids,
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_TARGET, next_token_ids)
            batch_output.new_seq_lens = batch.seq_lens
            if on_publish is not None:
                on_publish(batch_output.new_seq_lens)

            if batch.forward_mode.is_idle():
                batch_output.next_draft_input = DFlashDraftInputV2.create_idle_input(
                    device=self.device
                )
                return batch_output

            if self._use_hook_aux_capture:
                if len(self._extend_aux_taps) != 5:
                    raise RuntimeError(
                        f"Qwen4DSpine2Worker hook aux capture expected 5 taps in EXTEND, got {sorted(self._extend_aux_taps)}."
                    )
                aux_ext = torch.cat(
                    [self._extend_aux_taps[t] for t in range(5)], dim=-1
                )
                self._extend_aux_taps.clear()
            else:
                aux_ext = logits_output.hidden_states
            if aux_ext is None or aux_ext.shape[-1] != 5 * self.cfg.hidden_size:
                raise RuntimeError(
                    f"Qwen4DSpine2Worker requires [N, {5 * self.cfg.hidden_size}] target aux hidden states in EXTEND, got {None if aux_ext is None else tuple(aux_ext.shape)}."
                )

            self._commit_extend_states(batch, aux_ext)
            logits_output.hidden_states = None
            batch_output.next_draft_input = make_draft_input_v2(
                bonus_tokens=next_token_ids, new_seq_lens=batch.seq_lens
            )
            return batch_output

        # --- Phase B: Idle Decode ---
        if batch.spec_info is None:
            batch.spec_info = DFlashDraftInputV2.create_idle_input(device=self.device)
        draft_input: DFlashDraftInputV2 = batch.spec_info

        if batch.forward_mode.is_idle():
            idle_can_run_cuda_graph = False
            if get_parallel().attn_dp_enabled:
                idle_verify_input = DFlashVerifyInput(
                    draft_token=torch.empty((0,), dtype=torch.long, device=self.device),
                    positions=torch.empty((0,), dtype=torch.int64, device=self.device),
                    draft_token_num=self.block_size,
                    custom_mask=None,
                    capture_hidden_mode=CaptureHiddenMode.FULL,
                )
                idle_verify_fb, idle_can_run_cuda_graph = (
                    idle_verify_input.prepare_for_verify(
                        batch, self.target_worker, defer_metadata_init=True
                    )
                )
                self.target_worker.forward_batch_generation(
                    batch=None,
                    forward_batch=idle_verify_fb,
                    is_verify=True,
                )
            empty_i64 = torch.empty((0,), dtype=torch.int64, device=self.device)
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=self.device)
            next_di = make_draft_input_v2(
                bonus_tokens=empty_i64, new_seq_lens=empty_i64
            )
            if on_publish is not None:
                on_publish(next_di.new_seq_lens)
            return GenerationBatchResult(
                logits_output=None,
                next_token_ids=empty_i64,
                accept_lens=empty_i32,
                next_draft_input=next_di,
                can_run_cuda_graph=idle_can_run_cuda_graph,
                speculative_num_draft_tokens=self.block_size,
                new_seq_lens=next_di.new_seq_lens,
            )

        # --- Phase C: Speculative Draft Proposal (`1` CUDA Graph Replay!) ---
        cur_stream = self._graph_api.current_stream(self.device)
        batch.seq_lens.record_stream(cur_stream)
        if draft_input.bonus_tokens is not None:
            draft_input.bonus_tokens.record_stream(cur_stream)

        bs = len(batch.seq_lens)
        if bs > self._g_req_idx.shape[0]:
            raise RuntimeError("DSPINE2 batch exceeded the configured workspace capacity.")

        prefix_lens = batch.seq_lens
        sampling_info = batch.sampling_info
        bs_g = None
        if self._capture_bs_list:
            for cand_b in self._capture_bs_list:
                if cand_b >= bs:
                    bs_g = cand_b
                    break

        use_exact_graph = (
            self._exact_sampler is not None
            and not self._exact_sampler.disabled
            and self.draft_model._tp_size == 1
            and bs_g is not None
            and (bs_g, "stochastic") in self._draft_graphs
            and _supports_sampling_batch(batch, bs)
            and sampling_info.sampling_seeds is None
        )
        all_greedy = _is_all_greedy(sampling_info)
        mode = "greedy" if all_greedy else "stochastic"

        run_bs = bs_g if bs_g is not None else bs
        if run_bs > bs:
            self._g_req_idx[bs:run_bs].fill_(-1)
        self._g_req_idx[:bs].copy_(batch.req_pool_indices[:bs])
        self._g_prefix_lens[:bs].copy_(prefix_lens[:bs])
        self._g_anc_tok[:bs].copy_(draft_input.bonus_tokens.view(-1)[:bs])

        if mode == "stochastic":
            self._stage_sampling_info(bs, run_bs, sampling_info, batch.reqs)

        graph_obj = self._draft_graphs.get((run_bs, mode)) if bs_g is not None else None
        if self._npu and graph_obj is None:
            raise RuntimeError("Missing DSPINE2 draft ACLGraph bucket.")
        if graph_obj is not None:
            graph_obj.replay()
        else:
            self._run_staged_draft_step(run_bs, mode)

        ws = self.draft_model._ws
        draft_next = ws.out_toks[:bs]  # [bs, 7] int64
        self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, draft_next)

        # --- Phase D: Prepare & Run Target Block Verification (`B = 8`) ---
        block_size = self.block_size
        block_ids = self._verify_block_ids_buf[:bs]
        positions_2d = self._verify_positions_buf[:bs]
        verify_out_cache_loc_2d = self._verify_cache_loc_buf[:bs]

        if self._use_triton_prepare_block:
            _prepare_dflash_draft_block_unchecked(
                bonus_tokens=draft_input.bonus_tokens.view(-1)[:bs],
                prefix_lens=prefix_lens.view(-1)[:bs],
                req_pool_indices=batch.req_pool_indices.view(-1)[:bs],
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                block_ids_out=block_ids,
                positions_out=positions_2d,
                cache_loc_out=verify_out_cache_loc_2d,
                mask_token_id=self._mask_token_id,
            )
        else:
            block_ids[:, 0].copy_(draft_input.bonus_tokens.view(-1)[:bs])
            torch.add(
                prefix_lens[:bs].unsqueeze(1), self._block_pos_offsets, out=positions_2d
            )
            vloc = assign_extend_cache_locs_func(
                req_pool_indices=batch.req_pool_indices[:bs],
                req_to_token=self.model_runner.req_to_token_pool.req_to_token,
                start_offset=prefix_lens[:bs],
                end_offset=prefix_lens[:bs] + block_size,
                batch_size=bs,
                draft_token_num=block_size,
                device=self.device,
            )
            verify_out_cache_loc_2d.copy_(vloc.view(bs, block_size))

        block_ids[:, 1:].copy_(draft_next)
        draft_tokens = block_ids  # [bs, 8] = [x_a, y_1..y_7]
        positions = positions_2d.reshape(-1)
        verify_out_cache_loc = verify_out_cache_loc_2d.reshape(-1)

        iteration_ids = self.target_worker.model_runner.runner_ids.plan(
            req_pool_indices=batch.req_pool_indices[:bs],
            seq_lens=prefix_lens[:bs],
            seq_lens_cpu=(
                batch.seq_lens_cpu
                if batch.seq_lens_cpu is not None
                else draft_input.nxt_kv_lens_cpu
            ),
            write_virtual=verify_out_cache_loc,
            read_extent=block_size,
        )

        verify = self.model_runner.sampling_pipeline.bind_verify(
            batch, VerifyRows.block(draft_tokens, positions=positions_2d)
        )
        host_tree = HostVerifyTree.from_block(draft_tokens) if verify.needs_host_tree else None
        verify_input = DFlashVerifyInput(
            draft_token=draft_tokens.reshape(-1),
            positions=positions,
            draft_token_num=block_size,
            custom_mask=None,
            capture_hidden_mode=CaptureHiddenMode.FULL,
            iteration_ids=iteration_ids,
        )
        batch.out_cache_loc = verify_out_cache_loc

        seq_lens_pre_verify = (
            batch.seq_lens.clone() if self._need_mamba_verify_commit else None
        )
        seq_lens_cpu_backup = batch.seq_lens_cpu
        seq_lens_sum_backup = batch.seq_lens_sum
        if seq_lens_cpu_backup is not None:
            verify_host_seq_lens = seq_lens_cpu_backup + block_size
            batch.seq_lens_cpu = verify_host_seq_lens
            batch.seq_lens_sum = int(verify_host_seq_lens.sum())
        elif draft_input.nxt_kv_lens_cpu is not None:
            batch.seq_lens_cpu = draft_input.nxt_kv_lens_cpu
            batch.seq_lens_sum = int(draft_input.nxt_kv_lens_sum)

        verify_forward_batch, _ = verify_input.prepare_for_verify(
            batch,
            self.target_worker,
            defer_metadata_init=get_parallel().attn_dp_enabled,
        )
        batch.seq_lens_cpu = seq_lens_cpu_backup
        batch.seq_lens_sum = seq_lens_sum_backup
        if not (self._npu or get_parallel().attn_dp_enabled):
            verify_forward_batch.mark_forward_metadata_ready()

        self._in_eager_verify = True
        try:
            target_out = self.target_worker.forward_batch_generation(
                batch=None,
                forward_batch=verify_forward_batch,
                is_verify=True,
            )
        finally:
            self._in_eager_verify = False

        logits_output = target_out.logits_output
        can_run_cuda_graph = target_out.can_run_cuda_graph
        if self._npu and not can_run_cuda_graph:
            raise RuntimeError("DSPINE2 requires graph-backed target verify.")

        target_lp = self._target_logits_processor
        layout = logits_output.next_token_logits_layout
        argmax_on_shard = False
        if target_lp is not None and layout is not None and layout.kind == "vocab":
            argmax_on_shard = (
                all_greedy and not batch.return_logprob
                and not sampling_info.facts.edits_logits
                and sampling_info.sampling_mask_batch_indices is None
            )
            if not argmax_on_shard:
                target_lp.materialize_deferred_logits(logits_output)

        logits, sampling_info = verify.adjust(
            logits_output,
            host_tree=host_tree,
            barrier=self.target_worker.sampling_barrier,
        )
        target_predict = target_lp.deferred_argmax(logits) if argmax_on_shard else None

        # --- Phase E: Lossless Greedy / Zero-JIT Zero-Sync Stochastic Block Acceptance ---
        if not all_greedy and target_predict is None:
            K_cand = self._topk_cand
            cand_ids = ws.cand_ids_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            q_rows = ws.cand_probs_out.view(-1)[
                : bs * self.cfg.num_proposals * K_cand
            ].view(bs, self.cfg.num_proposals, K_cand)
            max_req_tk = sampling_info.facts.max_top_k or -1
            seeded = sampling_info.sampling_seeds
            coins = None
            if seeded is not None:
                coins = (
                    self._seeded_uniforms(seeded, prefix_lens, self.cfg.num_proposals, 1),
                    self._seeded_uniforms(seeded, prefix_lens, 1, 2),
                )
            sample = (
                self._exact_sampler
                if use_exact_graph
                else lossless_sparse_rejection_sample
            )
            temps_v = sampling_info.temperatures.view(-1)[:bs].to(torch.float32)
            raw_top_ks = sampling_info.top_ks.view(-1)[:bs]
            top_ks_v = torch.where(
                raw_top_ks >= self.cfg.vocab_size, -1, raw_top_ks
            ).to(torch.int32)
            top_ps_v = sampling_info.top_ps.view(-1)[:bs].to(torch.float32)
            min_ps_v = (
                sampling_info.min_ps.view(-1)[:bs].to(torch.float32)
                if getattr(sampling_info, "min_ps", None) is not None
                else self._g_min_ps[:bs]
            )
            is_greedy_v = (raw_top_ks == 1) | (temps_v <= 1.0e-5)
            accept_len, bonus = sample(
                candidates=draft_tokens,
                target_logits=logits,
                cand_ids=cand_ids,
                q_cand=q_rows,
                temps=temps_v,
                top_ks=top_ks_v,
                top_ps=top_ps_v,
                min_ps=min_ps_v,
                is_greedy=is_greedy_v,
                max_req_top_k=max_req_tk,
                stage1_vals_buf=ws.stage1_vals,
                stage1_ids_buf=ws.stage1_ids,
                rng=self._rng,
                **({"_coins": coins} if coins is not None else {}),
            )
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, accept_len)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_SELECTOR, bonus)
            self._ensure_accept_bonus_buffers(bs)
            slot = self._accept_bonus_buffer_slot
            self._accept_bonus_buffer_slot = (slot + 1) % 2
            commit_lens = self._commit_lens_bufs[slot][:bs]
            out_tokens = self._out_tokens_bufs[slot][:bs]
            new_seq_lens = self._new_seq_lens_bufs[slot][:bs]
            dflash_commit_block(
                candidates=draft_tokens,
                num_correct_drafts=accept_len,
                bonus_tokens=bonus,
                prefix_lens=prefix_lens[:bs],
                out_tokens=out_tokens,
                num_accept_tokens_out=commit_lens,
                new_seq_lens_out=new_seq_lens,
            )
        else:
            if target_predict is None:
                target_predict = torch.argmax(logits, dim=-1)
            target_predict = target_predict.view(bs, block_size)
            self._tp_sync.sync(SpecTpSyncSite.DFLASH_ACCEPT_GREEDY, target_predict)
            self._ensure_accept_bonus_buffers(bs)
            slot = self._accept_bonus_buffer_slot
            self._accept_bonus_buffer_slot = (slot + 1) % 2
            accept_len = self._accept_len_buf[:bs]
            commit_lens = self._commit_lens_bufs[slot][:bs]
            bonus = self._bonus_id_bufs[slot][:bs]
            out_tokens = self._out_tokens_bufs[slot][:bs]
            new_seq_lens = self._new_seq_lens_bufs[slot][:bs]
            if self._use_triton_accept_bonus:
                _compute_dflash_accept_bonus_triton_unchecked(
                    candidates=draft_tokens,
                    target_top1=target_predict,
                    num_correct_drafts_out=accept_len,
                    num_accept_tokens_out=commit_lens,
                    bonus_tokens_out=bonus,
                    out_tokens=out_tokens,
                    prefix_lens=prefix_lens[:bs],
                    new_seq_lens_out=new_seq_lens,
                )
            else:
                accept_len, bonus = compute_dflash_correct_drafts_and_bonus(
                    candidates=draft_tokens, target_predict=target_predict
                )
                dflash_commit_block(
                    candidates=draft_tokens,
                    num_correct_drafts=accept_len,
                    bonus_tokens=bonus,
                    prefix_lens=prefix_lens[:bs],
                    out_tokens=out_tokens,
                    num_accept_tokens_out=commit_lens,
                    new_seq_lens_out=new_seq_lens,
                )

        accept = verify.commit(
            BlockAccept(
                tokens=out_tokens,
                accept_lens=commit_lens,
                num_correct_drafts=accept_len,
                bonus_tokens=bonus,
                new_seq_lens=new_seq_lens,
            ),
            logits_output=logits_output,
        )
        out_tokens = accept.tokens
        commit_lens = accept.accept_lens
        bonus = accept.bonus_tokens
        new_seq_lens = accept.new_seq_lens
        if argmax_on_shard:
            logits_output.replace_next_token_logits(None)
        sampling_mask_capture = SpeculativeSamplingMaskCapture.from_logits(
            sampling_info,
            next_token_logits=logits,
            draft_input=draft_input,
            draft_token_num=block_size,
            bs=bs,
        )
        if sampling_mask_capture is not None:
            logits_output.sampling_mask_output = sampling_mask_capture.build_output(
                accept_tokens=out_tokens, accept_lens=commit_lens
            )

        if self._need_mamba_verify_commit:
            assert seq_lens_pre_verify is not None
            self._update_target_mamba_state_after_verify(
                batch=batch,
                seq_lens_pre_verify=seq_lens_pre_verify,
                seq_lens_post_verify=new_seq_lens,
                commit_lens=commit_lens,
            )

        if on_publish is not None:
            on_publish(new_seq_lens)

        # --- Phase F: Zero-Sync GPU Commit of Draft Context (`h_prev`, `aux_prev`, `gdn_bnd`, `qsa_phys`) ---
        aux_hid = (
            self._verify_aux_hid[: bs * block_size]
            if self._use_hook_aux_capture
            else logits_output.hidden_states
        )
        if aux_hid is None or aux_hid.shape[-1] != 5 * self.cfg.hidden_size:
            raise RuntimeError(
                f"Qwen4DSpine2Worker verify requires [N, {5 * self.cfg.hidden_size}] target aux hidden states, got {None if aux_hid is None else tuple(aux_hid.shape)}."
            )
        if self._slot_req_rid:
            req_pool_cpu = getattr(batch, "req_pool_indices_cpu", None)
            slots = (
                req_pool_cpu[:bs].tolist()
                if req_pool_cpu is not None
                else batch.req_pool_indices[:bs].detach().cpu().tolist()
            )
            for slot in slots:
                self._slot_req_rid.pop(int(slot), None)
        self._commit_verify_states(
            req_pool_indices=batch.req_pool_indices[:bs],
            commit_lens=commit_lens,
            new_seq_lens=new_seq_lens,
            aux_hid=aux_hid,
            bs=bs,
            used_cuda_graph=bool(can_run_cuda_graph),
        )
        logits_output.hidden_states = None

        next_draft_input = make_draft_input_v2(
            bonus_tokens=bonus, new_seq_lens=new_seq_lens
        )
        return GenerationBatchResult(
            logits_output=logits_output,
            next_token_ids=out_tokens.reshape(-1),
            accept_lens=commit_lens,
            next_draft_input=next_draft_input,
            can_run_cuda_graph=can_run_cuda_graph,
            speculative_num_draft_tokens=block_size,
            new_seq_lens=new_seq_lens,
            routed_experts_output=target_out.routed_experts_output,
            indexer_topk_output=target_out.indexer_topk_output,
            kv_weight_version_record=target_out.kv_weight_version_record,
        )
