# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the SGLang project
"""Prepared seven-CTA AttnRes consumers for ordinary or Lamport mailbox input."""

from functools import cache
from typing import Any

import cutlass
import cutlass.cute as cute
import torch
from cutlass.cute.runtime import make_fake_stream

from ..common.host import (
    architecture,
    dynamic_fake,
    dynamic_view,
    fake,
    stream,
    to_cute,
)
from .aux import AuxMixture
from .kernel import ClusterAttnRes

# Side-stream aux mixtures not yet joined (their done events). AuxMixture reads the prefix and
# block rows its consumer just wrote; the next writer of those rows (the next consumer, or the
# o-proj's fused post-attention AttnRes) must wait for them (``join_aux``).
_PENDING_AUX: list = []


@cache
def _aux_stream(device):
    return torch.cuda.Stream(device=device)


def join_aux(stream):
    """Make ``stream`` wait for every side-stream aux mixture launched so far."""
    for done in _PENDING_AUX:
        stream.wait_event(done)
    _PENDING_AUX.clear()


def _consumer_args(slots, cap, aux):
    row, weight, eps = dynamic_fake(2), fake((7168,), (1,)), cutlass.Float32(1e-6)
    source = fake((slots, cap, 7168), (cap * 7168, 7168, 1)) if slots else row
    args = (source, row, dynamic_fake(3), weight, weight, weight, row, eps, eps)
    return args + (row,) * aux  # the updated prefix row, also stored to an aux stream


@cache
def compile_consumer(
    nb,
    delta,
    write,
    final,
    slots,
    cap,
    arch,
    deadline_ns,
    aux=False,
    mixture=False,
):
    kernel = ClusterAttnRes(
        nb,
        slots=slots,
        has_delta=delta,
        write=write,
        final=final,
        deadline_ns=deadline_ns,
        aux_mixture=mixture,
    )
    args = _consumer_args(slots, cap, aux)
    return cute.compile(kernel, *args, make_fake_stream(), options=f"--gpu-arch={arch}")


@cache
def compile_aux_mixture(nb, slots, cap, arch):
    """``AuxMixture`` alone (score + combine) over a consumer's argument list."""
    args = _consumer_args(slots, cap, True)
    return cute.compile(
        AuxMixture(nb), *args, make_fake_stream(), options=f"--gpu-arch={arch}"
    )


class PreparedAttnRes:
    """Ordinary-input code plus the Lamport variant of its bound mailbox ring."""

    def __init__(self, weights, key, eps, deadline_ns):
        self.device = weights[0].device
        self.views = tuple(to_cute(w.reshape(-1)) for w in weights)
        self.key, self.eps = key, tuple(map(cutlass.Float32, eps))
        self.deadline_ns = deadline_ns
        self.code = self._compile(0, 0)
        self.ring: Any = None
        self.aux: Any = None
        self.aux_side: Any = (
            None  # (plain, ring) AuxMixture codes when it runs on a side stream
        )

    def _compile(self, slots, cap, aux=False, mixture=False):
        arch = architecture(self.device)
        code = compile_consumer(
            *self.key, slots, cap, arch, self.deadline_ns, aux, mixture
        )
        from ..gemm.projection import CPASYNC_COSCHEDULE

        if CPASYNC_COSCHEDULE:
            # the cp.async split-K projection behind it stages weights on the same SMs (gemm/projection.py)
            from ..common.host import prepare_shared_carveout

            code = prepare_shared_carveout(code, self.device.index, 100)
        return code

    @classmethod
    def for_target(cls, target, *, deadline_ns, final=False, has_delta=True):
        if final:
            norm, query = target.output_attn_res_norm, target.output_attn_res_proj
            output, nb, write = target.norm, target.num_attn_res_blocks, -1
        else:
            norm = target.self_attention_res_norm
            query, output = target.self_attention_res_proj, target.input_layernorm
            nb = target.prev_valid_blocks
            write = target.block_write_idx if target.is_block_write_layer else -1
        weights = (norm.weight, query.weight, output.weight)
        eps = (norm.variance_epsilon, output.variance_epsilon)
        return cls(weights, (nb, has_delta, write, final), eps, deadline_ns)

    def bind_ring(self, mailbox):
        """Lamport input: sum the [slots, capacity, 7168] mailbox rows, then re-arm."""
        shape = tuple(mailbox.shape[:2])
        self.ring = self._compile(*shape), to_cute(mailbox), shape

    def bind_aux(self):
        """Variants that also store the DFlash capture layer's aux row: the stock FP32 aux mixture
        (AuxMixture) of the updated prefix row and the saved blocks. With saved blocks the mixture runs
        on a side stream after the main kernel, since the next in-projection does not read it; it is
        joined (``join_aux``) before the next writer of the rows it reads (the o-proj's fused AttnRes,
        the next consumer) and at the end of the step. Same kernels and inputs: bitwise."""
        side = self.key[0] > 0
        arch, ring, side_ring = architecture(self.device), None, None
        if self.ring is not None:
            slots, cap = self.ring[2]
            ring = self._compile(slots, cap, True, True)
            if side:
                side_ring = compile_aux_mixture(self.key[0], slots, cap, arch)
        self.aux = self._compile(0, 0, True, True), ring
        if side:
            self.aux_side = compile_aux_mixture(self.key[0], 0, 0, arch), side_ring

    def run_ring(self, prefix, blocks, out, aux=None):
        code = self.ring[0] if aux is None else self.aux[1]
        side = None if aux is None or self.aux_side is None else self.aux_side[1]
        return self._launch(code, self.ring[1], prefix, blocks, out, aux, side)

    def run(self, delta, prefix, blocks, out, aux=None):
        code = self.code if aux is None else self.aux[0]
        side = None if aux is None or self.aux_side is None else self.aux_side[0]
        return self._launch(code, dynamic_view(delta), prefix, blocks, out, aux, side)

    def _launch(self, code, source, prefix, blocks, out, aux=None, side=None):
        main = torch.cuda.current_stream(self.device)
        join_aux(main)  # this launch rewrites the rows an earlier side mixture reads
        rows = (prefix, blocks, out) + (() if aux is None else (aux,))
        prefix, blocks, view, *aux = map(dynamic_view, rows)
        args = *self.views, view, *self.eps, *aux
        code(source, prefix, blocks, *args, stream(self.device))
        if side is not None:
            fork, done = torch.cuda.Event(), torch.cuda.Event()
            fork.record(main)
            aux_stream = _aux_stream(self.device)
            aux_stream.wait_event(fork)
            with torch.cuda.stream(aux_stream):
                side(source, prefix, blocks, *args, stream(self.device))
            done.record(aux_stream)
            _PENDING_AUX.append(done)
        return out
