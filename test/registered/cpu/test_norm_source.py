from pathlib import Path


def test_gemma_rmsnorm_with_gate_validates_head_dim_before_division() -> None:
    source_path = (
        Path(__file__).parents[3]
        / "python"
        / "sglang"
        / "kernels"
        / "aot"
        / "csrc"
        / "cpu"
        / "norm.cpp"
    )
    source = source_path.read_text()
    function_start = source.index("fused_qk_gemma_rmsnorm_with_gate_cpu(")
    function_end = source.index("\n}\n\nnamespace", function_start)
    function = source[function_start:function_end]

    guard = "CHECK_GT(head_dim, 0);"
    division = "k.size(1) / head_dim"
    assert guard in function
    assert function.index(guard) < function.index(division)
