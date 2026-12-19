def verify_uses_greedy(
    *,
    is_all_greedy: bool,
    is_cpu: bool,
    is_hip: bool,
    is_xpu: bool,
    use_rejection_sampling: bool,
    speculative_algorithm: str | None,
    has_target_only_sampler: bool,
) -> bool:
    """Whether tree verification must use argmax.

    HIP supports chain rejection sampling and target-only sampling for Frozen-KV
    MTP when a compatible verifier is registered. Other HIP verification paths
    fall back to greedy.
    """
    use_target_only_sampling_on_hip = (
        speculative_algorithm == "FROZEN_KV_MTP" and has_target_only_sampler
    )
    return (
        is_all_greedy
        or is_cpu
        or is_xpu
        or (
            is_hip
            and not use_rejection_sampling
            and not use_target_only_sampling_on_hip
        )
    )
