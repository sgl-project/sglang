# SPDX-License-Identifier: Apache-2.0
"""A launch's hand-off tag: a step epoch the host bumps and the launch's slot.

The runner bumps a device epoch counter once a step with one device op, so a
captured graph replays the bump. Each launch of a step carries its own slot, so
the step's launches differ by slot and the steps differ by epoch: no tag of
another launch or step ever passes for this one's, and nothing is zeroed. No
launch advances the epoch itself, so no launch needs a device-wide barrier at
its end.

A peer region a launch writes is reused two launches later at the earliest
(its parity alternates), and every launch waits for every peer to have started
it, so a rank never overwrites a slow peer's input.
"""

TAG_SLOTS = 256  # a step's tags: epoch x 256 + a launch's slot
EPOCH_PERIOD = 1 << 22  # epochs before the tag wraps (keeps it a positive int32)


def tag_of(epoch: int, slot: int) -> int:
    """The tag of epoch value ``epoch`` and slot ``slot`` (host and device agree)."""
    return (epoch % EPOCH_PERIOD) * TAG_SLOTS + slot + 1


def step_tag(epoch, slot):
    """This launch's tag in a FlyDSL kernel: ``epoch`` is the device counter's
    address, ``slot`` the launch's slot in the step."""
    # FlyDSL only here: host code and Triton kernels import this module too.
    from sglang.kernels.mono.common.ops import ld_i32, uniform

    e = uniform(ld_i32(epoch, 0))
    return (e % EPOCH_PERIOD) * TAG_SLOTS + slot + 1
