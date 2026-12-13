# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Copyright (c) 2026 by FlashInfer team
# From vLLM (https://github.com/vllm-project/vllm) main @ 5d8fb5b037,
# vllm/models/muse_spark/nvidia/specialized_decode/cutedsl/common/primitives.py; Apache License 2.0.
# Trimmed to the inline-PTX helpers verify_attention.py uses (_ordered, e4m3x4_to_bf16x4); the
# bodies are unmodified. The PTX primitives are adapted from FlashInfer
# (flashinfer/comm/mnnvl_cutedsl/cute_dsl_primitives.py,
# flashinfer-ai/flashinfer@14ba7aaa84718abe7a5648184fa9ad15362e2880, Apache-2.0), in the form of
# vLLM's DeepSeek V4.1 copy (vllm/models/deepseek_v41/nvidia/ops/cute_dsl/primitives.py).
# FlashInfer NOTICE: "FlashInfer / Copyright 2025-2026 NVIDIA / Copyright
# 2023-2026 FlashInfer community (https://flashinfer.ai/)".

"""Inline-PTX building blocks of the bqv BF16-Q x FP8-KV attention kernel."""

from cutlass import Uint32
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op


def _asm(result, operands, text, constraints, *, side_effects, loc, ip):
    return llvm.inline_asm(
        result,
        operands,
        text,
        constraints,
        has_side_effects=side_effects,
        is_align_stack=False,
        asm_dialect=llvm.AsmDialect.AD_ATT,
        loc=loc,
        ip=ip,
    )


def _unpack(struct, kind, count, *, loc, ip) -> tuple:
    return tuple(
        kind(llvm.extractvalue(kind.mlir_type, struct, [index], loc=loc, ip=ip))
        for index in range(count)
    )


def _ir(values, *, loc, ip) -> list:
    return [value.ir_value(loc=loc, ip=ip) for value in values]


def _ordered(text, constraints, operands, loc, ip, result=None):
    """Side-effecting asm: kept in program order with the other side-effecting
    operations."""
    return _asm(
        result,
        _ir(operands, loc=loc, ip=ip),
        text,
        constraints,
        side_effects=True,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def e4m3x4_to_bf16x4(word: Uint32, *, loc=None, ip=None) -> tuple[Uint32, Uint32]:
    """The four E4M3 bytes of `word` widened to BF16 (exact): (bytes 0-1,
    bytes 2-3) as BF16 pairs, the lower byte in the lower half."""
    pair = _asm(
        llvm.StructType.get_literal([T.i32()] * 2),
        [Uint32(word).ir_value(loc=loc, ip=ip)],
        "{\n\t.reg .b16 lo, hi;\n\tmov.b32 {lo, hi}, $2;\n\t"
        "cvt.rn.bf16x2.e4m3x2 $0, lo;\n\tcvt.rn.bf16x2.e4m3x2 $1, hi;\n\t}",
        "=r,=r,r",
        side_effects=False,
        loc=loc,
        ip=ip,
    )
    return _unpack(pair, Uint32, 2, loc=loc, ip=ip)
