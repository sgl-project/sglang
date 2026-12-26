# SPDX-License-Identifier: Apache-2.0
"""Encoder dispatch and result messages are independent of the SRT IPC switch."""

from typing import Annotated

import msgspec
import numpy as np
import torch

from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.media_wire import MediaDecoder, encode_media

_Dimensions = Annotated[list[int], msgspec.Meta(min_length=2, max_length=2)]


class EmbeddingMetadata(msgspec.Struct, forbid_unknown_fields=True):
    """The control frame shared by ZMQ embedding transfers and Mooncake acks."""

    req_id: str
    num_parts: int
    part_idx: int
    modality: Modality
    grid_dim: torch.Tensor | None
    dtype: torch.dtype | None
    shape: _Dimensions | None
    error_msg: str | None
    error_code: int | None
    send_time: float | None = None
    original_image_sizes: list[_Dimensions] | None = None
    video_timestamps: list[float | list[float] | None] | None = None
    second_per_grid_ts: torch.Tensor | None = None
    video_audio_feature_lens: torch.Tensor | None = None
    video_audio_segment_lens_flat: list[int] | None = None
    video_audio_per_video_num_units: list[int] | None = None
    video_audio_embedding: torch.Tensor | None = None
    encoder_namespace: str | None = None

    def __post_init__(self):
        if not 0 <= self.part_idx < self.num_parts:
            raise ValueError("Invalid embedding part")
        if self.error_msg is not None:
            if self.shape is not None or self.dtype is not None:
                raise ValueError("Encoder errors cannot describe an embedding")
        elif (
            self.error_code is not None
            or self.shape is None
            or min(self.shape) < 0
            or self.dtype is None
        ):
            raise ValueError("Invalid embedding shape, dtype or error code")


def encode_embedding_metadata(fields: dict) -> bytes:
    # project only protocol fields, never the embedding or process-local state
    return encode_media(
        {
            key: fields[key]
            for key in EmbeddingMetadata.__struct_fields__
            if key in fields
            and not (key == "encoder_namespace" and fields[key] is None)
        }
    )


def decode_embedding_metadata(payload) -> EmbeddingMetadata:
    fields = MediaDecoder((Modality,)).decode(payload)
    if not isinstance(fields, dict) or not isinstance(fields.get("modality"), Modality):
        raise ValueError("Invalid embedding modality")
    # msgspec.convert also accepts sets for list fields, but dimensions are ordered
    shape = fields.get("shape")
    if shape is not None and not isinstance(shape, (tuple, list)):
        raise ValueError("Expected ordered embedding dimensions")
    # msgspec.convert expects the enum's underlying value
    fields["modality"] = fields["modality"].value
    grid = fields.get("grid_dim")
    if isinstance(grid, (list, tuple, np.ndarray)):
        fields["grid_dim"] = torch.as_tensor(grid, device="cpu")
    return msgspec.convert(fields, type=EmbeddingMetadata)


def sock_send(socket, msg):
    return socket.send(encode_media(msg))


async def async_sock_send(socket, msg):
    await socket.send(encode_media(msg))


async def async_sock_recv(socket):
    message = MediaDecoder((ProfileReq, ProfileReqType, Modality)).decode(
        await socket.recv()
    )
    if not isinstance(message, (dict, ProfileReq)):
        raise ValueError("Invalid encoder dispatch")
    return message
