"""Isolated source edits of the actual Triton MoE reduction, not model patches."""

import ast

MOE_PATH = "kernels/ops/moe/fused_moe_triton_kernels.py"
CASES = ("small_batch", "block_size", "autotune", "moe_selection")
CONTROLS = ("config_only", "selection_only")


def _once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"Expected a unique MoE fixture anchor: {old!r}")
    return source.replace(old, new)


def candidate_source(source, case):
    """Keep the public ABI and the mathematical reduction unchanged in all cases."""
    if case == "config_only":
        return _once(
            source,
            "triton.Config({}, num_warps=8)]",
            "triton.Config({}, num_warps=8), triton.Config({}, num_warps=16)]",
        )
    if case == "selection_only":
        return _once(
            source,
            "_unrolled_expert_reduce if topk_num == 2 else",
            "_unrolled_expert_reduce if topk_num <= 8 else",
        )
    start = source.index("@triton.jit\ndef _moe_sum_reduce_kernel(")
    split = source.index("def moe_sum_reduce_triton(", start)
    end = source.index("\n@triton.jit", split)
    kernel, host = source[start:split], source[split:end]
    if case == "block_size":
        # Non-divisible widths exercise the new grid's masked tail too.
        host = _once(host, "BLOCK_DIM = 2048", "BLOCK_DIM = 512")
    elif case == "autotune":
        # Do not provide num_warps twice. Each shape must tune *before* capture.
        kernel = (
            "@triton.autotune(\n"
            "    configs=[triton.Config({}, num_warps=4), triton.Config({}, num_warps=8)],\n"
            '    key=["token_num", "topk_num", "hidden_dim"],\n'
            ")\n" + kernel
        )
        host = _once(host, "    num_warps = 16\n", "")
        host = _once(host, "        num_warps=num_warps,\n", "")
    elif case in ("small_batch", "moe_selection"):
        if case == "small_batch":
            name, condition = "_small_batch_reduce", "token_num < 4"
            host = _once(
                host, "BLOCK_DIM = 2048", "BLOCK_DIM = 256 if token_num < 4 else 2048"
            )
            host = _once(
                host, "num_warps = 16", "num_warps = 4 if token_num < 4 else 16"
            )
            variant = _once(kernel, "token_num: int", "token_num: tl.constexpr")
        else:
            # Change the selection axis independently of batch size. Unroll the
            # top-2 expert loop; keep the production launcher for larger top-k.
            name, condition = "_top2_expert_reduce", "topk_num == 2"
            variant = _once(kernel, "topk_num: int", "topk_num: tl.constexpr")
            variant = _once(
                variant,
                "tl.range(0, topk_num, num_stages=NUM_STAGE)",
                "tl.static_range(0, topk_num)",
            )
        kernel += _once(variant, "def _moe_sum_reduce_kernel(", f"def {name}(")
        host = _once(
            host,
            "    _moe_sum_reduce_kernel[grid](",
            f"    selected = {name} if {condition} else _moe_sum_reduce_kernel\n"
            "    selected[grid](",
        )
    else:
        raise ValueError(case)
    result = source[:start] + kernel + host + source[end:]
    ast.parse(result)
    return result


def control_baseline(source):
    """Install both choices at startup, so a later edit adds no definition."""
    source = candidate_source(source, "moe_selection").replace(
        "_top2_expert_reduce", "_unrolled_expert_reduce"
    )
    return candidate_source(source, "autotune")
