"""Standalone verifier for the NIXL MHA state_type fix.

The regression test (test_nixl_backend_basic.py::TestNixlMhaStateTypeForwarded)
imports torch/msgspec/zmq and cannot run on a host without those deps. This
script inlines the pure-Python layer-offset math from
CommonKVManager.get_mha_kv_ptrs_with_pp (common/conn.py:2364) and the buggy vs
fixed call sites, so the assertion values can be checked with no deps.

Run:  py scripts/verify_nixl_mha_state_type.py
"""

# Inlined from common/conn.py:get_mha_kv_ptrs_with_pp. Only list slicing and
# len() are used; no torch. state_type is matched as the real method does.
SWA_STATE_TYPES = ("SWA", "BLOCK_SCALE_SWA")


def get_mha_kv_ptrs_with_pp(src_kv_ptrs, dst_kv_ptrs, state_type=None,
                            kv_args=None, pp_size=1):
    swa_list = state_type in SWA_STATE_TYPES
    start_layer = (
        kv_args.prefill_swa_start_layer if swa_list else kv_args.prefill_start_layer
    )
    num_kv_layers = len(src_kv_ptrs) // 2
    end_layer = start_layer + num_kv_layers
    dst_num_total_layers = len(dst_kv_ptrs) // 2
    src_k_ptrs = src_kv_ptrs[:num_kv_layers]
    src_v_ptrs = src_kv_ptrs[num_kv_layers:]
    if num_kv_layers == dst_num_total_layers:
        dst_k_ptrs = dst_kv_ptrs[:dst_num_total_layers]
        dst_v_ptrs = dst_kv_ptrs[dst_num_total_layers:]
    else:
        if pp_size == 1:
            num_main_layers = num_kv_layers
        else:
            num_main_layers = (
                kv_args.hidden_swa_kv_layers if swa_list else kv_args.hidden_full_kv_layers
            )
            if num_main_layers is None:
                num_main_layers = kv_args.hidden_kv_layers
        v_ptr_offset = min(num_main_layers, dst_num_total_layers)
        dst_k_ptrs = dst_kv_ptrs[start_layer:end_layer]
        dst_v_ptrs = dst_kv_ptrs[v_ptr_offset + start_layer : v_ptr_offset + end_layer]
    return src_k_ptrs, src_v_ptrs, dst_k_ptrs, dst_v_ptrs, len(src_k_ptrs)


class _Args:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def main():
    # Mirrors the regression test fixture: src 1 K/V layer, dst 3, pp_size 2,
    # full and SWA start layers differ.
    src = list(range(2))          # 1 layer
    dst = list(range(6))          # 3 layers
    kv_args = _Args(
        prefill_start_layer=0,
        prefill_swa_start_layer=2,
        hidden_full_kv_layers=2,
        hidden_swa_kv_layers=2,
        hidden_kv_layers=4,
    )

    # Fixed call site forwards state_type.
    fixed = get_mha_kv_ptrs_with_pp(src, dst, state_type="SWA",
                                    kv_args=kv_args, pp_size=2)
    # Buggy call site (pre-fix) drops state_type -> defaults to None.
    buggy = get_mha_kv_ptrs_with_pp(src, dst, state_type=None,
                                    kv_args=kv_args, pp_size=2)

    print("fixed (state_type=SWA forwarded):")
    print(f"  state_type seen = SWA")
    print(f"  dst_k = {list(fixed[2])}   (expect [2])")
    print(f"  dst_v = {list(fixed[3])}   (expect [4])")
    print("buggy (state_type dropped -> None):")
    print(f"  state_type seen = None")
    print(f"  dst_k = {list(buggy[2])}   (expect [0] -- wrong offset)")
    print(f"  dst_v = {list(buggy[3])}   (expect [2] -- wrong offset)")

    assert list(fixed[2]) == [2], f"fixed dst_k wrong: {list(fixed[2])}"
    assert list(fixed[3]) == [4], f"fixed dst_v wrong: {list(fixed[3])}"
    assert list(buggy[2]) == [0], f"buggy dst_k not the wrong-offset value: {list(buggy[2])}"
    assert list(buggy[3]) == [2], f"buggy dst_v not the wrong-offset value: {list(buggy[3])}"

    # The test asserts the fixed values; on buggy code the helper would be
    # called with state_type=None, producing the buggy values -> test fails.
    print("\nOK: fixed forwards SWA -> dst_k=[2], dst_v=[4];")
    print("    buggy drops it     -> dst_k=[0], dst_v=[2] (test would fail).")
    print("Regression test is red on pre-fix code, green on the fix.")


if __name__ == "__main__":
    main()
