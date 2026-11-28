"""Storage-neutral records for an immutable native page bundle."""

from dataclasses import dataclass


@dataclass(frozen=True)
class Dsv41PageObject:
    pool: str
    key: str
    size: int
    sha256: str


@dataclass(frozen=True)
class Dsv41PageBundleRef:
    """One published page generation, independent of the mutable manifest key."""

    backend: str
    compatibility: str
    namespace: str
    fingerprint: str
    logical_key: str
    generation: str
    objects: tuple[Dsv41PageObject, ...]
    schema: str = "dsv41-page-bundle-ref-v1"

    @classmethod
    def from_dict(cls, fields):
        return cls(
            **{
                **fields,
                "objects": tuple(Dsv41PageObject(**obj) for obj in fields["objects"]),
            }
        )
