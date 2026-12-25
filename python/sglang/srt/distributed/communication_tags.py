from enum import IntEnum, unique


@unique
class P2PTag(IntEnum):
    """
    Tags reserved for point-to-point communication protocols.

    Communications introduced outside existing scheduler loops need explicit
    tags to avoid being consumed by unrelated send/recv paths.
    """

    DEFAULT = 0
    HICACHE_PP_SYNC = int.from_bytes(b"PpHi", byteorder="big")
    GRAMMAR_PP_SYNC = int.from_bytes(b"PpGr", byteorder="big")
    PREFILL_COALESCE_PP_SYNC = int.from_bytes(b"PpCo", byteorder="big")
    DISAGG_BOOTSTRAP_PP_SYNC = int.from_bytes(b"PpBs", byteorder="big")
    DISAGG_TRANSFER_PP_SYNC = int.from_bytes(b"PpTr", byteorder="big")
    LINKER_OFFLOAD_PP_SYNC = int.from_bytes(b"PpLo", byteorder="big")
