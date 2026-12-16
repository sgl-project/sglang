"""Full media identities attached to causal KV prefixes, independent of padding.

A boundary changes the identity of that token and every later token. Appending
media therefore leaves earlier prefixes reusable. Slices retain the identity
already active at their start, including slices starting after a media span.
"""

import hashlib
from bisect import bisect_right
from dataclasses import dataclass


def supports_causal_media_architectures(
    architectures, *, processor_models=None
) -> bool:
    """Only verified native decoders can reuse KV before an appended image."""
    if not architectures or len(architectures) != 1:
        return False
    architecture = architectures[0]
    return architecture in (
        "KimiK3ForConditionalGeneration",
        "PixtralForConditionalGeneration",
        "Qwen2_5_VLForConditionalGeneration",
    ) and (
        processor_models is None
        or any(model.__name__ == architecture for model in processor_models)
    )


@dataclass(frozen=True)
class MediaCacheSpan:
    """A half-open padded-token span and its full, typed feature identity."""

    start: int
    end: int
    identity: bytes


@dataclass(frozen=True)
class MediaPrefixIdentity:
    """Sparse changes to the full media history visible at each raw token.

    Only causal model paths may use this representation. Noncausal attention
    must retain whole-request isolation, since future media can affect past KV.
    """

    boundaries: tuple[tuple[int, bytes], ...] = ()

    def __post_init__(self):
        # slices share this snapshot; don't retain caller-owned mutable lists
        boundaries = tuple((start, identity) for start, identity in self.boundaries)
        previous = -1
        for start, identity in boundaries:
            if (
                start <= previous
                or not isinstance(identity, bytes)
                or len(identity) != 32
            ):
                raise ValueError(
                    "Media identity boundaries require increasing offsets and 32-byte digests"
                )
            previous = start
        object.__setattr__(self, "boundaries", boundaries)

    @classmethod
    def from_spans(cls, spans: list[MediaCacheSpan]):
        boundaries = []
        previous_end = 0
        prior = bytes(32)
        for span in sorted(spans, key=lambda span: span.start):
            if span.start < previous_end or span.end <= span.start:
                raise ValueError(
                    "Media cache spans must be nonempty, nonnegative and disjoint"
                )
            if not isinstance(span.identity, bytes) or len(span.identity) != 32:
                raise ValueError("Media cache spans require a full 32-byte identity")
            # length and absolute position also affect the encoded media coordinates
            prior = hashlib.sha256(
                b"sglang-mm-prefix-v1\0"
                + prior
                + span.start.to_bytes(8, "little")
                + span.end.to_bytes(8, "little")
                + span.identity
            ).digest()
            boundaries.append((span.start, prior))
            previous_end = span.end
        return cls(tuple(boundaries))

    def at(self, offset: int) -> bytes | None:
        index = bisect_right(self.boundaries, offset, key=lambda entry: entry[0]) - 1
        return self.boundaries[index][1] if index >= 0 else None

    def slice(self, start: int, stop: int):
        if not 0 <= start <= stop:
            raise ValueError("Invalid media identity slice")
        if not self.boundaries:
            return self
        if start == stop or stop <= self.boundaries[0][0]:
            return EMPTY_MEDIA_PREFIX
        if start == 0 and stop > self.boundaries[-1][0]:
            return self
        active = self.at(start)
        result = [(0, active)] if active is not None else []
        result.extend(
            (offset - start, identity)
            for offset, identity in self.boundaries
            if start < offset < stop
        )
        return MediaPrefixIdentity(tuple(result))

    def common_prefix(self, other, offset: int, length: int) -> int:
        """First identity mismatch against another key's tail, without token loops."""
        if self.at(0) != other.at(offset):
            return 0
        changes = {start for start, _ in self.boundaries if 0 < start < length}
        changes.update(
            start - offset
            for start, _ in other.boundaries
            if offset < start < offset + length
        )
        for start in sorted(changes):
            if self.at(start) != other.at(offset + start):
                return start
        return length


EMPTY_MEDIA_PREFIX = MediaPrefixIdentity()
