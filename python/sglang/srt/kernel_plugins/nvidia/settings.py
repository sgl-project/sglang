# SPDX-License-Identifier: Apache-2.0
"""Launch settings for the NVIDIA megakernel provider."""

# the sglang.srt.plugins entry point that registers the specs
ENTRY_POINT = "nvidia_megakernel"
FLAG = "--enable-megakernel"
# The variables of Requirements.env that the flag sets to the spec's value when they
# are unset, at argument resolution: SGLang reads each only when a model is built, in
# the model processes started after it. A value the user set is kept and checked.
FLAG_SETS_ENV = frozenset({"SGLANG_ENABLE_EMBED_REPLICATION"})


def nvidia_megakernel_requested(cfg) -> bool:
    """Whether the shared flag requests the in-tree NVIDIA or MSA path."""
    if not cfg.enable_megakernel:
        return False

    from sglang.srt.platforms import current_platform

    return not current_platform.is_out_of_tree()
