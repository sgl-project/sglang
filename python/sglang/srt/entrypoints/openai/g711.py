"""G.711 (PCMU / PCMA) decoding to PCM16 for the realtime ASR path.

The OpenAI Realtime API accepts G.711 telephony audio at 8 kHz, one byte
per sample. The server buffers and resamples PCM16, so incoming G.711
frames are decoded to PCM16 here before they enter that path.

`audioop` used to provide these codecs but is deprecated and removed in
Python 3.13, so the tables are built from the ITU-T G.711 reference
algorithm instead of depending on the stdlib.
"""

from __future__ import annotations

import numpy as np

# G.711 is defined for 8 kHz telephony audio.
G711_SAMPLE_RATE = 8000

# ITU-T G.711 decode tables, indexed by the encoded byte.
_ULAW_TO_PCM16: np.ndarray
_ALAW_TO_PCM16: np.ndarray


def _build_ulaw_table() -> np.ndarray:
    """Build the mu-law decode table (ITU-T G.711, section 4.2.2)."""
    table = np.zeros(256, dtype=np.int16)
    for value in range(256):
        # The sign bit is inverted in mu-law encoding.
        inverted = (~value) & 0xFF
        # Quantization bits give the mantissa; the segment number gives
        # the shift applied to it.
        magnitude = ((inverted & 0x0F) << 3) + 0x84
        magnitude <<= (inverted & 0x70) >> 4
        table[value] = (0x84 - magnitude) if (inverted & 0x80) else (magnitude - 0x84)
    return table


def _build_alaw_table() -> np.ndarray:
    """Build the A-law decode table (ITU-T G.711, section 4.2.3)."""
    table = np.zeros(256, dtype=np.int16)
    for value in range(256):
        # The sign bit is inverted in A-law encoding.
        inverted = value ^ 0x55
        magnitude = (inverted & 0x0F) << 4
        segment = (inverted & 0x70) >> 4
        if segment == 0:
            magnitude += 8
        elif segment == 1:
            magnitude += 0x108
        else:
            magnitude += 0x108
            magnitude <<= segment - 1
        table[value] = magnitude if (inverted & 0x80) else -magnitude
    return table


_ULAW_TO_PCM16 = _build_ulaw_table()
_ALAW_TO_PCM16 = _build_alaw_table()


def decode_ulaw(data: bytes) -> bytes:
    """Decode G.711 mu-law bytes to little-endian PCM16."""
    if not data:
        return b""
    codes = np.frombuffer(data, dtype=np.uint8)
    return _ULAW_TO_PCM16[codes].tobytes()


def decode_alaw(data: bytes) -> bytes:
    """Decode G.711 A-law bytes to little-endian PCM16."""
    if not data:
        return b""
    codes = np.frombuffer(data, dtype=np.uint8)
    return _ALAW_TO_PCM16[codes].tobytes()
