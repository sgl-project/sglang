# SPDX-License-Identifier: Apache-2.0
"""The DFlash sampled accept on the gathered verify logits, top-p and block verification included, in one
launch (topp_accept.cuh).

It replaces SGLang's sampled accept of a batch without top-k or min-p
(``dflash_utils.build_speculative_verify_target_probs``: softmax(logits / T) and flashinfer's AIR top-p
renorm over the vocabulary; the dense-q scatter; ``chain_speculative_sampling_triton`` with or without block
verification; the bonus gather). Same target distribution, acceptance rule and residual / bonus
distribution; not bitwise (its own Philox draws, an exponential race for the bonus, exact top-p masses).
"""

from functools import cache
from pathlib import Path

import torch

# Names read from SGLang. A contract test checks these before GPU use.
SGLANG_READS = {
    "kernels/jit/utils/__init__.py": ("load_jit",),
}

# The kernel holds a row's vocab slice in SMEM over a cluster of 8 or 16 CTAs.
CLUSTERS = (8, 16)
MAX_BLOCK = 32
_SMEM_PER_CTA = 112 * 1024  # two CTAs per SM
_SHARED_BYTES = 28 * 1024  # topp_accept.cuh Shared, rounded up
_RECORD_WORDS = 8  # RowOut, 32 B


@cache
def _load(profile: bool = False):
    """``profile``: a build that records phase end times into ``TopPAccept.prof`` (tests only)."""
    import sglang
    from sglang.kernels.jit.utils import load_jit

    return load_jit(
        "k31_topp_accept_prof" if profile else "k31_topp_accept",
        cuda_files=[_cuh_file()],
        cuda_wrappers=[
            ("run", f"k31_topp_accept{'_prof' if profile else ''}::Binding::run")
        ],
        extra_include_paths=[str(Path(sglang.__file__).parent / "kernels/jit/csrc")],
        extra_cuda_cflags=["-DK31_TOPP_PROFILE=1"] if profile else None,
    )


def cluster_for(vocab: int) -> int:
    """The smallest cluster whose vocab slice (FP32 in SMEM) leaves room for two CTAs per SM."""
    for cluster in CLUSTERS:
        if (-(-vocab // cluster) + 3) // 4 * 16 + _SHARED_BYTES <= _SMEM_PER_CTA:
            return cluster
    return 0


class TopPAccept:
    """Scratch for ``max_rows`` verify rows (bs x block) of up to ``max_candidates`` draft candidates each,
    built at load. ``run`` is one launch on the current stream; it reads nothing on the host."""

    def __init__(
        self,
        device,
        *,
        vocab,
        max_rows,
        max_candidates,
        seed,
        cluster=None,
        profile=False,
    ):
        self.vocab = int(vocab)
        self.cluster = int(cluster) if cluster else cluster_for(self.vocab)
        if self.cluster not in CLUSTERS:
            raise ValueError(f"top-p accept: no cluster holds a {self.vocab}-token row")
        self.max_rows = int(max_rows)
        self.max_candidates = int(max_candidates)
        self.seed = int(seed) & ((1 << 63) - 1)
        self.module = _load(bool(profile))
        # globaltimer ns at the phase ends of row 0's first CTA (profile builds only)
        self.prof = torch.zeros(
            (24 if profile else 0,), dtype=torch.int64, device=device
        )
        self.rows_out = torch.zeros(
            (self.max_rows, _RECORD_WORDS), dtype=torch.int32, device=device
        )
        # per candidate (e or 0, or -1 for a repeated id; its Exp(1) draw; q; the token)
        self.cand_e = torch.zeros(
            (self.max_rows * self.max_candidates * 4,),
            dtype=torch.float32,
            device=device,
        )
        # [0] requests decided, [1] the call's Philox offset, [2 + b] arrivals of request b; the kernel
        # leaves them reset (and advances [1]).
        self.counters = torch.zeros(
            (2 + self.max_rows,), dtype=torch.int32, device=device
        )
        self._no_top_p = torch.empty((0,), dtype=torch.float32, device=device)

    def fits(self, rows: int, candidates: int, block: int) -> bool:
        return (
            2 <= block <= MAX_BLOCK
            and rows <= self.max_rows
            and 1 <= candidates <= self.max_candidates
        )

    def run(
        self,
        *,
        logits,
        temperatures,
        top_ps,
        candidates,
        candidate_ids,
        q_rows,
        block_verification,
    ):
        """(accept_len int32 [bs], bonus int64 [bs]). ``logits`` [bs * block, >= vocab] FP32 (the gathered
        verify logits), ``temperatures`` [bs] or [bs, 1], ``top_ps`` [bs] or None (no top-p),
        ``candidates`` [bs, block] (bonus then drafts), ``candidate_ids`` / ``q_rows`` [bs, block - 1, K]."""
        bs = candidates.shape[0]
        device = candidates.device
        accept_len = torch.empty((bs,), dtype=torch.int32, device=device)
        bonus = torch.empty((bs,), dtype=torch.int64, device=device)
        temps = temperatures.reshape(-1)
        if temps.dtype != torch.float32:
            temps = temps.float()
        if top_ps is None:
            top_ps = self._no_top_p
        elif top_ps.dtype != torch.float32:
            top_ps = top_ps.float()
        if candidates.dtype != torch.int64:
            candidates = candidates.long()
        if candidate_ids.dtype != torch.int64:
            candidate_ids = candidate_ids.long()
        if q_rows.dtype != torch.float32:
            q_rows = q_rows.float()
        self.module.run(
            logits,
            temps,
            top_ps,
            candidates,
            candidate_ids,
            q_rows,
            accept_len,
            bonus,
            self.rows_out,
            self.cand_e,
            self.counters,
            self.vocab,
            self.seed,
            int(bool(block_verification)),
            self.cluster,
            self.prof,
        )
        return accept_len, bonus


def _cuh_file() -> str:
    """topp_accept.cuh, written from its vendored string constant (``topp_accept_cuh``) for load_jit."""
    from . import topp_accept_cuh
    from ..dsa._cuh import materialize

    return materialize(topp_accept_cuh)
