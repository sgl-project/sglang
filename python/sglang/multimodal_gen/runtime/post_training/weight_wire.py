# SPDX-License-Identifier: Apache-2.0
"""MessagePack payload for one diffusion weight update rank."""

import base64

from sglang.srt.utils.media_wire import MediaDecoder, encode_media
from sglang.srt.weight_sync.tensor_bucket import FlattenedTensorMetadata


def encode_named_tensors(named_tensors, *, output_str: bool = False):
    """Send bytes directly to the scheduler or base64 for the HTTP JSON body."""
    data = encode_media(named_tensors)
    return base64.b64encode(data).decode("ascii") if output_str else data


def decode_named_tensors(payload):
    if isinstance(payload, str):
        payload = base64.b64decode(payload, validate=True)
    value = MediaDecoder((FlattenedTensorMetadata,)).decode(payload)
    if not isinstance(value, (list, tuple, dict)):
        raise ValueError("Expected named tensor pairs or module buckets")
    return value
