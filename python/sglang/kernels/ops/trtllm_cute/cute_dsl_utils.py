# L44: stand-in for TRT's cute_dsl_utils (only what moe_lowm_fc2 uses); TRT sources under kernels/blackwell are unmodified.
def gmem_ptr(tensor, dtype, assumed_align: int):
    import cutlass.cute as cute

    return cute.runtime.make_ptr(dtype, tensor.data_ptr(), cute.AddressSpace.gmem, assumed_align=assumed_align)


def sm_reserve() -> int:
    return 0
