"""Every DFLASH MLA draft layer's context-KV rows from one GEMM, one norm launch and one RoPE."""

import logging
from typing import Optional, Sequence, Tuple

import torch
import torch.nn.functional as F

from sglang.kernels.ops.kvcache.paged_rows import paged_layout
from sglang.kernels.ops.speculative.dflash_mla_ctx import (
    fused_norm_rope_write_ctx_kv_fp8,
    stacked_latent_rmsnorm,
    write_ctx_kv_fp8,
)
from sglang.srt.environ import envs
from sglang.srt.mem_cache.memory_pool import KVWriteLoc, MLATokenToKVPool
from sglang.srt.runtime_context import get_exec, get_parallel

logger = logging.getLogger(__name__)


def _same_rope(rope: torch.nn.Module, other: torch.nn.Module) -> bool:
    """One RoPE module rotates exactly as the other: class, settings and caches."""
    if rope is other:
        return True
    if type(rope) is not type(other) or vars(rope).keys() != vars(other).keys():
        return False
    for name, value in vars(rope).items():
        theirs = vars(other)[name]
        if isinstance(value, torch.Tensor):
            if not (isinstance(theirs, torch.Tensor) and torch.equal(value, theirs)):
                return False
        elif isinstance(value, (bool, int, float, str, type(None))) and value != theirs:
            return False
    their_buffers = dict(other.named_buffers())
    return all(
        torch.equal(buf, their_buffers[name]) for name, buf in rope.named_buffers()
    )


def _latent_config(attn: torch.nn.Module) -> tuple:
    return (
        attn.kv_lora_rank,
        attn.qk_rope_head_dim,
        attn.kv_a_layernorm.variance_epsilon,
        attn.fused_qkv_a_proj_with_mqa.weight.dtype,
    )


class MlaContextKV:
    """The draft layers' stacked kv_a rows (a copy: built after the weights load) and norm weights."""

    def __init__(self, attns: Sequence[torch.nn.Module]):
        a0 = attns[0]
        self.attns = list(attns)
        self.R, self.P = int(a0.kv_lora_rank), int(a0.qk_rope_head_dim)
        self.eps = float(a0.kv_a_layernorm.variance_epsilon)
        self.kv_a_weight = torch.cat(
            [a.fused_qkv_a_proj_with_mqa.weight[a.q_lora_rank :] for a in attns], 0
        ).contiguous()
        self.norm_weight = torch.stack(
            [a.kv_a_layernorm.weight for a in attns]
        ).contiguous()
        self.rotary_emb = a0.rotary_emb
        # one-launch write (_fused_write_ok): decided on the first write
        self._fused_write_pool = None
        self._fused_write_static = False
        self._layer_buffer_ptrs: Optional[torch.Tensor] = None
        self._layer_buffer_stride = 0

    @classmethod
    def for_worker(cls, worker) -> Optional["MlaContextKV"]:
        """The writer of a DFLASH worker's draft layers under --enable-amd-monokernel,
        or None. Build it on first use: it stacks the draft's kv_a rows, which load
        after the worker's init."""
        if not get_exec().kernel.enable_amd_monokernel:
            return None
        draft = worker.draft_model
        attns = [layer.self_attn for layer in draft.layers]
        # one GEMM serves every layer only when each reads the same projected row
        if not draft.supports_stacked_mla_context_kv():
            blocker = "not low-rank-q MLA layers reading one projected context row"
        else:
            blocker = cls.blocker(attns)
        ctx = None
        if blocker is None:
            ctx = cls(attns)
            # the stacked kv_a copy would keep serving the old weights
            draft._derived_weight_cache_error = (
                "Online weight updates are not supported with the stacked DFLASH MLA "
                "context KV of --enable-amd-monokernel."
            )
        if get_parallel().tp_rank == 0:
            status = (
                f"{len(attns)} layers" if blocker is None else f"disabled: {blocker}"
            )
            logger.info("DFLASH MLA fused context KV: %s", status)
        return ctx

    @staticmethod
    def blocker(attns: Sequence[torch.nn.Module]) -> Optional[str]:
        """Why one stacked GEMM, norm launch and RoPE cannot write these low-rank-q
        MLA layers' context-KV rows, or None when they can."""
        if not attns:
            return "no context attention layers"
        rank, _, _, dtype = _latent_config(attns[0])
        if dtype not in (torch.bfloat16, torch.float16):
            return f"kv_a weight dtype {dtype}"
        # the norm kernel reduces a whole latent row with one tl.arange
        if rank & (rank - 1):
            return f"kv_lora_rank {rank} is not a power of two"
        for i, attn in enumerate(attns[1:], 1):
            if _latent_config(attn) != _latent_config(attns[0]):
                return f"layer {i}'s latent shape, norm eps or kv_a dtype differs"
            if not _same_rope(attn.rotary_emb, attns[0].rotary_emb):
                return f"layer {i}'s RoPE differs from layer 0's"
        return None

    def _project(self, positions, hidden):
        n, L = hidden.shape[0], len(self.attns)
        lat = F.linear(hidden, self.kv_a_weight).view(n, L, self.R + self.P)
        pe = lat[..., self.R :].contiguous()
        _, pe = self.rotary_emb(positions, torch.empty_like(pe), pe)
        return lat, pe.view(n, L, self.P)

    def project_all(
        self, positions: torch.Tensor, hidden: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Return normalized latents and rotated keys in layer-major order."""
        lat, pe = self._project(positions, hidden)
        nope = stacked_latent_rmsnorm(lat, self.norm_weight, self.eps)
        return nope.unsqueeze(2), pe.transpose(0, 1).contiguous().unsqueeze(2)

    def write(
        self,
        pool,
        positions: torch.Tensor,
        hidden: torch.Tensor,
        cache_loc_2d: torch.Tensor,
        commit_lens: torch.Tensor,
    ) -> None:
        """Every layer's context-KV rows into the committed prefix of each
        cache_loc_2d row; set_mla_kv_buffer_prefix_valid's masking, built once."""
        if self._fused_write_ok(pool, cache_loc_2d, commit_lens):
            self._write_fused(positions, hidden, cache_loc_2d, commit_lens)
            return
        k_nope, k_pe = self.project_all(positions, hidden)
        offsets = torch.arange(cache_loc_2d.shape[1], device=cache_loc_2d.device)
        loc = KVWriteLoc(
            torch.where(offsets < commit_lens[:, None], cache_loc_2d, 0).reshape(-1),
            physical=True,
        )
        for i, attn in enumerate(self.attns):
            pool.set_mla_kv_buffer(attn.attn_mqa, loc, k_nope[i], k_pe[i])

    def _fused_write_ok(self, pool, cache_loc_2d, commit_lens) -> bool:
        """Whether one launch can write every layer's rows exactly as the
        per-layer set_mla_kv_buffer calls would (the fp8 cast-on-write door)."""
        if pool is not self._fused_write_pool:
            # raw buffer addresses are cached per pool
            self._fused_write_pool = pool
            fusable = (
                envs.SGLANG_OPT_DFLASH_CTX_KV_FUSED_WRITE.get()
                and isinstance(pool, MLATokenToKVPool)
                and type(pool).set_mla_kv_buffer is MLATokenToKVPool.set_mla_kv_buffer
                and type(pool)._write_mla_kv_buffer
                is MLATokenToKVPool._write_mla_kv_buffer
                and pool.rocm_fp8_cast_on_write
                # write_ctx_kv_fp8 casts bf16 rows to e4m3fn
                and pool.dtype == torch.float8_e4m3fn
                and self.kv_a_weight.dtype == torch.bfloat16
                and not pool.use_dsa
                and not pool.dsa_kv_cache_store_fp8
            )
            if fusable:
                layer_buffers = [
                    pool.kv_buffer[a.attn_mqa.layer_id - pool.start_layer]
                    for a in self.attns
                ]
                first = layer_buffers[0]
                fusable = all(
                    buffer.element_size() == 1
                    and paged_layout(buffer) is None
                    and buffer.stride(0) == first.stride(0)
                    and buffer.shape[-1] >= self.R + self.P
                    for buffer in layer_buffers
                )
                if fusable:
                    self._layer_buffer_ptrs = torch.tensor(
                        [buffer.data_ptr() for buffer in layer_buffers],
                        dtype=torch.int64,
                        device=first.device,
                    )
                    self._layer_buffer_stride = first.stride(0)
                    # the pool's owner rule (_write_mla_kv_buffer): rank loc % span
                    self._dcp_world = pool._write_loc_dcp_span
                    self._dcp_rank = (
                        get_parallel().attn_dcp_rank if self._dcp_world > 1 else 0
                    )
            self._fused_write_static = fusable
            if get_parallel().tp_rank == 0:
                logger.info("DFLASH MLA context KV one-launch write: %s", fusable)
        return (
            self._fused_write_static
            and cache_loc_2d.is_contiguous()
            and commit_lens.dim() == 1
            and commit_lens.is_contiguous()
            and commit_lens.shape[0] == cache_loc_2d.shape[0]
        )

    def _fused_rope_tables(
        self,
    ) -> Optional[Tuple[torch.Tensor, Optional[torch.Tensor]]]:
        rope = self.rotary_emb
        if type(rope).__name__ not in (
            "RotaryEmbedding",
            "YaRNScalingRotaryEmbedding",
            "DeepseekScalingRotaryEmbedding",
        ):
            return None
        if not (
            getattr(rope, "rotary_dim", None) == self.P
            and getattr(rope, "head_size", None) == self.P
            and hasattr(rope, "is_neox_style")
            and self.P >= 2
            and (self.P & (self.P - 1) == 0)
        ):
            return None
        cache = getattr(rope, "cos_sin_cache", None)
        if (
            isinstance(cache, torch.Tensor)
            and cache.is_cuda
            and cache.is_contiguous()
            and cache.ndim == 2
            and cache.shape[1] == self.P
        ):
            return cache, None
        cos_cache = getattr(rope, "cos_cache", None)
        sin_cache = getattr(rope, "sin_cache", None)
        half = self.P // 2
        if (
            isinstance(cos_cache, torch.Tensor)
            and isinstance(sin_cache, torch.Tensor)
            and cos_cache.is_cuda
            and sin_cache.is_cuda
            and cos_cache.is_contiguous()
            and sin_cache.is_contiguous()
            and cos_cache.shape == sin_cache.shape
            and cos_cache.shape[-1] == half
            and cos_cache.numel() == cos_cache.shape[0] * half
        ):
            return cos_cache, sin_cache
        return None

    def _write_fused(self, positions, hidden, cache_loc_2d, commit_lens):
        n, L, R, P = hidden.shape[0], len(self.attns), self.R, self.P
        if (
            n <= 512
            and hidden.is_cuda
            and hidden.dtype == self.kv_a_weight.dtype == torch.bfloat16
        ):
            from sglang.srt.layers.quantization.unquant_hip import a16w16_linear

            lat = a16w16_linear(hidden, self.kv_a_weight).view(n, L, R + P)
        else:
            lat = F.linear(hidden, self.kv_a_weight).view(n, L, R + P)
        rope_tables = self._fused_rope_tables()
        if rope_tables is not None:
            cos_or_cs, sin_cache = rope_tables
            fused_norm_rope_write_ctx_kv_fp8(
                lat,
                self.norm_weight,
                self.eps,
                cos_or_cs,
                positions.contiguous(),
                self._layer_buffer_ptrs,
                self._layer_buffer_stride,
                cache_loc_2d,
                commit_lens,
                is_neox_style=bool(self.rotary_emb.is_neox_style),
                dcp_world_size=self._dcp_world,
                dcp_rank=self._dcp_rank,
                sin_cache=sin_cache,
            )
            return
        k_nope = stacked_latent_rmsnorm(lat, self.norm_weight, self.eps)
        k_pe = lat[..., R:].contiguous()
        _, k_pe = self.rotary_emb(positions, torch.empty_like(k_pe), k_pe)
        # [n, L, P] read as [L, n, P]: no transpose copy
        k_pe = k_pe.view(n, L, P).transpose(0, 1)
        write_ctx_kv_fp8(
            self._layer_buffer_ptrs,
            self._layer_buffer_stride,
            k_nope,
            k_pe,
            cache_loc_2d,
            commit_lens,
            dcp_world_size=self._dcp_world,
            dcp_rank=self._dcp_rank,
        )
