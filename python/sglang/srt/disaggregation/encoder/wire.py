# SPDX-License-Identifier: Apache-2.0
"""Encoder dispatch and result messages are independent of the SRT IPC switch."""

from sglang.srt.managers.io_struct import ProfileReq, ProfileReqType
from sglang.srt.multimodal.modality import Modality
from sglang.srt.utils.media_wire import MediaDecoder, encode_media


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
