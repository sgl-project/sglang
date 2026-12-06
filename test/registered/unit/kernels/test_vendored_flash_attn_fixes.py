"""CPU regression tests for vendored flash_attn upstream fixes (#54052).

Covers:
1. Dao-AILab/flash-attention#3173: ``_clamp_local_window`` in
   ``python/sglang/kernels/ops/attention/flash_attn/cute/interface.py``.
2. Dao-AILab/flash-attention#3169 and #3101: 64-bit ``index_t`` LSE,
   attention-probs, and split-KV accumulator offsets in
   ``python/sglang/kernels/aot/csrc/infllm_v2/flash_attn/src/flash_fwd_kernel.h``.
"""

import ast
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=5, suite="base-a-test-cpu")

_REPO_ROOT = Path(__file__).resolve().parents[4]
_CUTE_INTERFACE_PATH = (
    _REPO_ROOT / "python/sglang/kernels/ops/attention/flash_attn/cute/interface.py"
)
_INFLLM_KERNEL_PATH = (
    _REPO_ROOT
    / "python/sglang/kernels/aot/csrc/infllm_v2/flash_attn/src/flash_fwd_kernel.h"
)

_INT32_MAX = (1 << 31) - 1
_INT32_MIN = -(1 << 31)


def _load_cute_window_helpers():
    """Compile and return the real window helpers from cute/interface.py without GPU imports."""
    source = _CUTE_INTERFACE_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source, filename=str(_CUTE_INTERFACE_PATH))
    wanted = {"_resolve_causal_local_window", "_clamp_local_window"}
    defs = [
        node
        for node in tree.body
        if isinstance(node, ast.FunctionDef) and node.name in wanted
    ]
    found = {node.name for node in defs}
    missing = wanted - found
    assert not missing, f"Missing helpers in {_CUTE_INTERFACE_PATH}: {sorted(missing)}"

    namespace: dict = {}
    module = ast.Module(body=defs, type_ignores=[])
    exec(compile(module, str(_CUTE_INTERFACE_PATH), "exec"), namespace)
    return (
        namespace["_resolve_causal_local_window"],
        namespace["_clamp_local_window"],
    )


@pytest.mark.parametrize(
    "window",
    [
        (256, _INT32_MAX),
        (_INT32_MAX, 0),
        (_INT32_MAX, _INT32_MAX),
        (1 << 62, 1 << 62),
    ],
)
@pytest.mark.parametrize("seqlen_q,seqlen_k", [(128, 1024), (512, 128)])
def test_clamp_local_window_caps_huge_sentinels_without_int32_wrap(
    window, seqlen_q, seqlen_k
):
    """Huge local window sentinels must be clamped to sequence capacities before
    the 32-bit position arithmetic in block_info.py and mask.py wraps."""
    resolve, clamp = _load_cute_window_helpers()
    causal, local, wl, wr = resolve(False, window[0], window[1])
    assert not causal and local

    clamped_left, clamped_right = clamp(local, wl, wr, seqlen_q, seqlen_k)
    assert clamped_left == min(window[0], seqlen_k)
    assert clamped_right == min(window[1], seqlen_q)

    # Verify worst-case 32-bit additions in BlockInfo.get_n_idx_left_right stay in int32.
    max_m_idx = seqlen_q - 1
    n_idx_right = max_m_idx + 1 + seqlen_k - seqlen_q + clamped_right
    n_idx_left = 0 + seqlen_k - seqlen_q - clamped_left
    assert _INT32_MIN <= n_idx_right <= _INT32_MAX
    assert _INT32_MIN <= n_idx_left <= _INT32_MAX


def test_clamp_local_window_preserves_none_bounded_negative_and_non_local():
    """Clamping must keep None sides (compile-key invariance), bounded/negative
    sides, and non-local calls untouched."""
    _, clamp = _load_cute_window_helpers()

    assert clamp(False, _INT32_MAX, _INT32_MAX, 128, 1024) == (
        _INT32_MAX,
        _INT32_MAX,
    )
    assert clamp(True, None, _INT32_MAX, 128, 1024) == (None, 128)
    assert clamp(True, _INT32_MAX, None, 128, 1024) == (1024, None)
    assert clamp(True, 64, 32, 128, 1024) == (64, 32)
    assert clamp(True, -1, 0, 128, 1024) == (-1, 0)
    assert clamp(True, 256, 0, 128, 1024) == (256, 0)


def _extract_statement(text: str, anchor: str, start: int = 0) -> tuple[str, int]:
    """Return the C++ statement starting at `anchor` through its terminating semicolon."""
    idx = text.find(anchor, start)
    assert idx != -1, f"Missing expected C++ statement anchor: {anchor}"
    semi = text.find(";", idx)
    assert semi != -1, f"Unterminated C++ statement at: {anchor}"
    return text[idx : semi + 1], semi + 1


def _extract_function_body(text: str, fn_name: str) -> str:
    match = re.search(rf"\b{re.escape(fn_name)}\s*\(", text)
    assert match is not None, f"Function {fn_name} not found in {_INFLLM_KERNEL_PATH}"
    brace_start = text.find("{", match.end())
    assert brace_start != -1
    depth = 0
    for i in range(brace_start, len(text)):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[brace_start : i + 1]
    raise AssertionError(f"Unbalanced braces in {fn_name}")


_KV_BLOCK_STEP_RE = re.compile(
    r"(t[KV]g[KV](?:new)?)\.data\(\) = \1\.data\(\) \+ \(-\w+\(kBlockN \*[^;]*;"
)


def _extract_infllm_offset_statements():
    source = _INFLLM_KERNEL_PATH.read_text(encoding="utf-8")

    get_lse_body = _extract_function_body(source, "get_lse_tile")
    fwd_body = _extract_function_body(source, "compute_attn_1rowblock")
    splitkv_body = _extract_function_body(source, "compute_attn_1rowblock_splitkv")
    combine_body = _extract_function_body(source, "combine_attn_seqk_parallel")

    lse_stride_stmt, _ = _extract_statement(get_lse_body, "auto lse_stride =")
    row_offset_p_stmt, _ = _extract_statement(fwd_body, "const index_t row_offset_p =")

    early_oaccum_stmt, pos = _extract_statement(
        splitkv_body, "const index_t row_offset_oaccum ="
    )
    early_lseaccum_stmt, pos = _extract_statement(
        splitkv_body, "const index_t row_offset_lseaccum =", pos
    )
    epi_oaccum_stmt, pos = _extract_statement(
        splitkv_body, "const index_t row_offset_oaccum =", pos
    )
    epi_lseaccum_stmt, _ = _extract_statement(
        splitkv_body, "const index_t row_offset_lseaccum =", pos
    )

    lse_size_stmt, _ = _extract_statement(combine_body, "const index_t lse_size =")
    combine_oaccum_stmt, _ = _extract_statement(
        combine_body, "const index_t row_offset_oaccum ="
    )
    combine_step_stmt, _ = _extract_statement(
        combine_body, "tOgOaccum.data() = tOgOaccum.data() +"
    )
    kv_step_stmts = [
        (m.group(1), m.group(0)) for m in _KV_BLOCK_STEP_RE.finditer(source)
    ]
    # 5 steps from upstream #3101 plus 7 infllm_v2 sparse steps that skip `leap` blocks.
    assert len(kv_step_stmts) == 12, kv_step_stmts
    return {
        "kv_step_stmts": kv_step_stmts,
        "lse_stride_stmt": lse_stride_stmt,
        "row_offset_p_stmt": row_offset_p_stmt,
        "early_oaccum_stmt": early_oaccum_stmt,
        "early_lseaccum_stmt": early_lseaccum_stmt,
        "epi_oaccum_stmt": epi_oaccum_stmt,
        "epi_lseaccum_stmt": epi_lseaccum_stmt,
        "lse_size_stmt": lse_size_stmt,
        "combine_oaccum_stmt": combine_oaccum_stmt,
        "combine_step_stmt": combine_step_stmt,
    }


def test_infllm_v2_flash_fwd_offsets_cpp_no_int32_overflow():
    """Compile and execute the exact offset statements from flash_fwd_kernel.h
    on shapes >= 2^31 to verify 64-bit arithmetic without int32 wrap."""
    compiler = shutil.which("c++") or shutil.which("g++") or shutil.which("clang++")
    if compiler is None:
        pytest.skip("No host C++ compiler available")

    stmts = _extract_infllm_offset_statements()
    lse_stride_stmt = stmts["lse_stride_stmt"]
    row_offset_p_stmt = stmts["row_offset_p_stmt"]
    early_oaccum_stmt = stmts["early_oaccum_stmt"]
    early_lseaccum_stmt = stmts["early_lseaccum_stmt"]
    epi_oaccum_stmt = stmts["epi_oaccum_stmt"]
    epi_lseaccum_stmt = stmts["epi_lseaccum_stmt"]
    lse_size_stmt = stmts["lse_size_stmt"]
    combine_oaccum_stmt = stmts["combine_oaccum_stmt"]
    combine_step_stmt = stmts["combine_step_stmt"]
    kv_step_checks = "\n".join(
        f"""  {{{{
    PtrStub {ptr};
    {stmt}
    check_eq("kv_step.{i}.{ptr}", {ptr}.data(), {"want_leap" if "leap" in stmt else "want"});
  }}}}"""
        for i, (ptr, stmt) in enumerate(stmts["kv_step_stmts"])
    )

    # Compile and run the exact extracted expressions against int32-overflowing shapes.
    harness = f"""
#include <cstdint>
#include <iostream>
#include <tuple>

using index_t = int64_t;

template <typename A, typename B, typename C>
auto make_stride(A a, B b, C c) {{
  return std::make_tuple(a, b, c);
}}

struct Params {{
  using index_t = int64_t;
  int b, h, seqlen_q, total_q, seqlen_q_rounded, seqlen_k_rounded, d_rounded;
  bool unpadded_lse;
  bool seqlenq_ngroups_swapped;
  index_t k_row_stride, v_row_stride, knew_row_stride, vnew_row_stride;
}};

struct BlockInfoStub {{
  index_t q_offset(int, int, int) const {{ return 0; }}
}};

struct PtrStub {{
  int64_t v = 0;
  int64_t& data() {{ return v; }}
}};

static void check_eq(const char* name, int64_t got, int64_t want) {{
  if (got != want) {{
    std::cerr << name << " mismatch: got " << got << " want " << want << "\\n";
    std::exit(1);
  }}
}}

int main() {{
  // 1. get_lse_tile strides past 2^31 (upstream #3169 forward shapes).
  {{
    Params params{{65, 16, 1 << 21, 1 << 28, 0, 0, 128, false, false}};
    {lse_stride_stmt}
    check_eq("lse_stride.default.b_stride", std::get<0>(lse_stride), int64_t(16) * (1LL << 21));
    check_eq("lse_stride.default.offset_b64", int64_t(64) * std::get<0>(lse_stride), int64_t(64) * 16 * (1LL << 21));
    static_assert(sizeof(std::get<0>(lse_stride)) == 8, "lse_stride must be 64-bit");
    static_assert(sizeof(std::get<1>(lse_stride)) == 8, "lse_stride must be 64-bit");
  }}
  {{
    Params params{{1, 9, 1 << 28, 1 << 28, 0, 0, 128, true, false}};
    {lse_stride_stmt}
    check_eq("lse_stride.unpadded.h_total_q", std::get<0>(lse_stride), int64_t(9) * (1LL << 28));
  }}
  {{
    Params params{{65, 16, 1 << 25, 0, 0, 0, 128, false, true}};
    {lse_stride_stmt}
    check_eq("lse_stride.swapped.seq_b", std::get<1>(lse_stride), int64_t(1 << 25) * 65);
  }}

  // 2. compute_attn_1rowblock row_offset_p past 2^31 (upstream #3169: b=9, h=16, sq=sk=4096).
  {{
    Params params{{9, 16, 4096, 0, 4096, 4096, 128, false, false}};
    const int bidb = 8, bidh = 15, m_block = 0, kBlockM = 64, n_block_max = 1, kBlockN = 64;
    {row_offset_p_stmt}
    const int64_t want = (int64_t(8) * 16 + 15) * 4096 * 4096;
    check_eq("row_offset_p", row_offset_p, want);
  }}

  // 3. compute_attn_1rowblock_splitkv early-exit & epilogue offsets past 2^31 (upstream #3101 + #3169).
  {{
    // oaccum reaches 2^31 via d_rounded while lse_size < 2^31 (upstream #3101).
    Params params{{1, 8, 81920, 0, 0, 0, 256, false, false}};
    BlockInfoStub binfo;
    const int n_split_idx = 15, bidb = 0, bidh = 7, m_block = 0, kBlockM = 64;
    constexpr bool Split = true;
    {early_oaccum_stmt}
    {early_lseaccum_stmt}
    const int64_t want_lse = ((int64_t(15) * 1 + 0) * 8 + 7) * 81920;
    check_eq("early.row_offset_oaccum", row_offset_oaccum, want_lse * 256);
    check_eq("early.row_offset_lseaccum", row_offset_lseaccum, want_lse);
  }}
  {{
    // Split=true: lse_size < 2^31, while n_split_idx * lse_size reaches 2^31.
    Params params{{8, 16, 1 << 18, 0, 0, 0, 128, false, false}};
    BlockInfoStub binfo;
    const int n_split_idx = 64, bidb = 0, bidh = 0, m_block = 0, kBlockM = 64;
    constexpr bool Split = true;
    const int64_t want_lse = ((int64_t(64) * 8 + 0) * 16 + 0) * (1LL << 18);
    {{
      {early_lseaccum_stmt}
      check_eq("early.large.row_offset_lseaccum", row_offset_lseaccum, want_lse);
    }}
    {{
      {epi_oaccum_stmt}
      {epi_lseaccum_stmt}
      check_eq("epilogue.split.row_offset_oaccum", row_offset_oaccum, want_lse * 128);
      check_eq("epilogue.split.row_offset_lseaccum", row_offset_lseaccum, want_lse);
    }}
  }}
  {{
    // Epilogue Split=false, unpadded_lse=true: bidh * total_q >= 2^31 (upstream #3169).
    Params params{{1, 9, 1 << 28, 1 << 28, 0, 0, 256, true, false}};
    BlockInfoStub binfo;
    const int n_split_idx = 0, bidb = 0, bidh = 8, m_block = 0, kBlockM = 64;
    constexpr bool Split = false;
    {epi_oaccum_stmt}
    {epi_lseaccum_stmt}
    check_eq("epilogue.unpadded.row_offset_lseaccum", row_offset_lseaccum, int64_t(8) * (1LL << 28));
  }}

  // 4. combine_attn_seqk_parallel offsets and split step past 2^31 while lse_size < 2^31
  //    (upstream #3101: b=1, h=8, seqlen_q=1114112, d=256, kBlockM=4).
  {{
    Params params{{1, 8, 1114112, 0, 0, 0, 256, false, false}};
    const int kBlockM = 4;
    const int bidx = (1 * 8 * 1114112 + kBlockM - 1) / kBlockM - 1;
    PtrStub tOgOaccum;
    {lse_size_stmt}
    {combine_oaccum_stmt}
    {combine_step_stmt}
    static_assert(sizeof(lse_size) == 8, "lse_size must be 64-bit");
    const int64_t want_lse_size = int64_t(1) * 8 * 1114112;
    check_eq("combine.lse_size", lse_size, want_lse_size);
    check_eq("combine.row_offset_oaccum", row_offset_oaccum, int64_t(bidx) * kBlockM * 256);
    check_eq("combine.oaccum_step", tOgOaccum.data(), want_lse_size * 256);
  }}

  // 5. split-KV steps K, V and the appended K/V back by kBlockN (* leap) rows: the product
  //    reaches 2^31 once row_stride >= 2^31 / kBlockN (upstream #3101).
  {{
    Params params{{}};
    params.k_row_stride = params.v_row_stride = 1LL << 26;
    params.knew_row_stride = params.vnew_row_stride = 1LL << 26;
    const int kBlockN = 64, leap = 3;
    const int64_t want = -(int64_t(64) << 26);
    const int64_t want_leap = 3 * want;
{kv_step_checks}
  }}
  return 0;
}}
"""
    with tempfile.TemporaryDirectory() as tmpdir:
        src_path = Path(tmpdir) / "check_offsets.cpp"
        bin_path = Path(tmpdir) / "check_offsets"
        src_path.write_text(harness, encoding="utf-8")
        compile_res = subprocess.run(
            [compiler, "-std=c++17", "-O0", str(src_path), "-o", str(bin_path)],
            capture_output=True,
            text=True,
        )
        assert compile_res.returncode == 0, (
            f"C++ harness failed to compile:\n{compile_res.stderr}"
        )
        run_res = subprocess.run([str(bin_path)], capture_output=True, text=True)
        assert run_res.returncode == 0, (
            f"64-bit offset check failed:\n{run_res.stdout}{run_res.stderr}"
        )


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
