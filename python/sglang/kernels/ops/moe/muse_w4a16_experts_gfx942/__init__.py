"""Muse Spark's MXFP4 experts of one rank on gfx942 (MI300X / MI325X), up to 512 rows.

``w4a16_experts_gfx942`` for Muse Spark's shape and epilogue: experts of 4096 x 4096,
top-8, a plain SiLU gate, and one BF16 output row a (token, expert) pair, because Muse
normalizes every expert's output before the routing weights apply. Three launches:

* ``prep`` groups the step's pairs by expert (the slot table) and permutes x;
* ``product`` as gate/up: ``act[pair] = silu(gate) * up``;
* ``product`` as down: ``y[pair] = W2 act[pair]``.

The weights are read in place: row-major as the checkpoint has them, or (``preshuffled``)
in the 16 x 16 layout of AITER's grouped GEMMs, so that one copy serves both. The MXFP4
decode is exact. The order of the f32 additions differs from ``muse_moe_triton``'s, and which
of two orders a pair gets depends on whether other rows of the batch route to its
expert: a token's output is not batch invariant, so deterministic inference must not
use this.
"""

import logging
from typing import Any, Optional

import msgspec
import torch

logger = logging.getLogger(__name__)

__all__ = ["MAX_ROWS", "muse_w4a16_experts_gfx942", "rejection", "supported"]

# The one shape the kernels are written and measured for.
HIDDEN = INTER = 4096
TOP_K = 8
# A lane of the wave that builds the slot table stands for one expert.
MAX_EXPERTS = 64
# The rows of one call: the slot table is built from row masks an expert, in the LDS.
MAX_ROWS = 512
# The E8M0 codes whose weights the byte tables turn into exact BF16.
SCALE_CODES = range(2, 253)


class _Kernels(msgspec.Struct, frozen=True):
    prep: Any
    gate_up: Any
    down: Any


_compiled: dict = {}


def _build(device, preshuffled: bool) -> _Kernels:
    import flydsl.compiler as flyc

    from ..w4a16_experts_gfx942._isa import tab_words
    from . import prep, product

    stream = torch.cuda.current_stream(device)
    # flyc.compile also runs the launch; with an empty slot table and zero rows,
    # every kernel returns before it reads another address.
    empty = torch.zeros(tab_words(0), dtype=torch.int32, device=device)
    z = empty.data_ptr()
    kernels = _Kernels(
        prep=flyc.compile(prep.build_prep(), z, z, z, z, 0, 0, 0, stream),
        gate_up=flyc.compile(
            product.build_product(down=False, preshuffled=preshuffled),
            *([z] * 5),
            stream,
        ),
        down=flyc.compile(
            product.build_product(down=True, preshuffled=preshuffled),
            *([z] * 5),
            stream,
        ),
    )
    torch.cuda.synchronize(device)
    return kernels


# The kernels on this device, built once a process;
# None when they cannot be had here, which is reported once and not retried.
def _compile(device, preshuffled: bool) -> Optional[_Kernels]:
    key = device, preshuffled
    if key not in _compiled:
        try:
            _compiled[key] = _build(device, preshuffled)
        except ImportError as e:  # an environment without FlyDSL, or an older AITER
            logger.info("FlyDSL or AITER is missing or too old: %s", e)
            _compiled[key] = None
        except Exception:  # whatever the compiler raises: the layers keep working
            logger.warning("muse_w4a16_experts_gfx942 did not build", exc_info=True)
            _compiled[key] = None
    return _compiled[key]


def rejection(
    w13: torch.Tensor, s13: torch.Tensor, w2: torch.Tensor, s2: torch.Tensor
) -> Optional[str]:
    """Why these weights are not covered, or None. Builds nothing; syncs with the GPU."""
    from sglang.kernels.arch import current_arch

    hip = current_arch().hip
    if hip is None or hip.gcn_arch != "gfx942":
        return "not gfx942"
    experts = w13.shape[0]
    if experts > MAX_EXPERTS:
        return f"{experts} local experts: at most {MAX_EXPERTS} are covered"
    shapes = (
        (w13, (experts, 2 * INTER, HIDDEN // 2)),
        (s13, (experts, 2 * INTER, HIDDEN // 32)),
        (w2, (experts, HIDDEN, INTER // 2)),
        (s2, (experts, HIDDEN, INTER // 32)),
    )
    for t, shape in shapes:
        if tuple(t.shape) != shape or t.dtype != torch.uint8:
            return f"weights {t.dtype} {tuple(t.shape)}: only uint8 {shape} is covered"
        if not t.is_cuda or not t.is_contiguous():
            return "the weights are not contiguous on the GPU"
    for scale in (s13, s2):
        lo, hi = (int(v) for v in torch.aminmax(scale))
        if lo not in SCALE_CODES or hi not in SCALE_CODES:
            return f"E8M0 scale codes {lo}..{hi} leave the exact BF16 range"
    return None


def supported(device, preshuffled: bool = False) -> bool:
    """Whether the kernels build here (compiled once a process, on the first call)."""
    return _compile(device, preshuffled) is not None


def muse_w4a16_experts_gfx942(
    x: torch.Tensor,
    topk_ids: torch.Tensor,
    local_start: int,
    w13: torch.Tensor,
    s13: torch.Tensor,
    w2: torch.Tensor,
    s2: torch.Tensor,
    *,
    preshuffled: bool = False,
) -> torch.Tensor:
    """The routed experts' outputs before the per-expert norm, BF16 ``[8 S, 4096]``.

    x: BF16 ``[S, 4096]``, S up to MAX_ROWS. topk_ids: ``[S, 8]`` global expert ids, a
    row naming an expert at most once. Row ``8 t + j`` of the result belongs to
    ``topk_ids[t, j]``; the row of an expert outside ``local_start ..`` is **not
    written**. The weights must have passed ``rejection`` (before any preshuffle), and
    ``supported`` be True for their layout.
    Captures into a CUDA graph: no host work depends on the routing."""
    from ..w4a16_experts_gfx942._isa import tab_words

    rows, pairs = x.shape[0], x.shape[0] * TOP_K
    if x.dtype != torch.bfloat16 or tuple(x.shape) != (rows, HIDDEN):
        raise ValueError(f"x {x.dtype} {tuple(x.shape)}")
    if tuple(topk_ids.shape) != (rows, TOP_K):
        raise ValueError(f"topk_ids {tuple(topk_ids.shape)} for {rows} rows")
    if rows > MAX_ROWS:
        raise ValueError(f"{rows} rows: at most {MAX_ROWS} a call")
    device = x.device
    y = torch.empty((pairs, HIDDEN), dtype=torch.bfloat16, device=device)
    if rows == 0:
        return y
    kernels = _compile(device, preshuffled)
    if kernels is None:
        raise RuntimeError("muse_w4a16_experts_gfx942 cannot be built here")
    x = x.contiguous()
    ids = topk_ids.to(torch.int32).contiguous()
    tab = torch.empty(tab_words(pairs), dtype=torch.int32, device=device)
    xp = torch.empty_like(x)
    act = torch.empty((pairs, INTER), dtype=torch.bfloat16, device=device)
    stream = torch.cuda.current_stream(device)
    kernels.prep(
        ids.data_ptr(), x.data_ptr(), tab.data_ptr(), xp.data_ptr(),
        rows, int(local_start), w13.shape[0], stream,
    )  # fmt: skip
    kernels.gate_up(
        w13.data_ptr(), s13.data_ptr(), xp.data_ptr(), tab.data_ptr(), act.data_ptr(),
        stream,
    )  # fmt: skip
    kernels.down(
        w2.data_ptr(), s2.data_ptr(), act.data_ptr(), tab.data_ptr(), y.data_ptr(),
        stream,
    )  # fmt: skip
    return y
