MiB = 1024 * 1024

TORCH_SYMM_MEM_ALL_REDUCE_MAX_SIZES = {
    9: {
        2: 64 * MiB,  # 64 MB
        4: 64 * MiB,  # 64 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
    10: {
        2: 64 * MiB,  # 64 MB
        4: 64 * MiB,  # 64 MB
        6: 128 * MiB,  # 128 MB
        8: 128 * MiB,  # 128 MB
    },
}

# Per device and world size: all-reduces of at least this many bytes leave the
# torch symm-mem fast path for the default all-reduce, because staging them in
# and out of the symmetric buffer costs more than the kernel saves. The buffer
# itself keeps the size above. Keys are (cc_major, cc_minor); devices and world
# sizes not listed use the whole buffer.
TORCH_SYMM_MEM_ALL_REDUCE_CUTOFFS = {
    (10, 3): {
        4: 32 * MiB,
    },
}

# Per device and world size where all_reduce() uses multimem: inputs of at
# least this many bytes use the two-shot kernel instead. Keys are
# (cc_major, cc_minor); devices and world sizes not listed use multimem at
# every size.
TORCH_SYMM_MEM_ALL_REDUCE_TWO_SHOT_MIN_BYTES = {
    (10, 3): {
        4: 1 * MiB,
    },
}
