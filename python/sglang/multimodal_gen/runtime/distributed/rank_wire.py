# SPDX-License-Identifier: Apache-2.0
"""Exchange MessagePack data via tensor collectives between local pipeline ranks."""

from dataclasses import dataclass

import torch
import torch.distributed as dist
from torch.multiprocessing.reductions import rebuild_cuda_tensor,reduce_tensor

from sglang.srt.utils.media_wire import MediaDecoder,encode_media


@dataclass(frozen=True)
class TensorMetadata:
    device: str
    dtype: torch.dtype
    size: torch.Size


def export_peer_tensor(t):
    # Only the scalar CUDA handle fields cross ranks. The rebuild operation,
    # tensor class and storage class come from this installation of torch.
    fn,args=reduce_tensor(t)
    if fn is not rebuild_cuda_tensor or args[0] is not torch.Tensor:
        raise TypeError("Expected a dense CUDA peer tensor")
    return (*args[1:4],args[5],*args[7:])


def open_peer_tensor(data):
    size,stride,offset,dtype,*handle=data
    return rebuild_cuda_tensor(torch.Tensor,size,stride,offset,
        torch.storage.TypedStorage,dtype,torch.cuda.current_device(),*handle)


def _device(group):
    if dist.get_backend(group)=="gloo":
        return torch.device("cpu")
    return torch.accelerator.current_accelerator()


def broadcast_values(values,src,group):
    device=_device(group)
    sender=dist.get_rank()==src
    data=encode_media(values) if sender else b""
    size=torch.tensor([len(data)],dtype=torch.int64,device=device)
    dist.broadcast(size,src=src,group=group)
    buf=(torch.frombuffer(bytearray(data),dtype=torch.uint8).to(device) if sender else
        torch.empty(size.item(),dtype=torch.uint8,device=device))
    dist.broadcast(buf,src=src,group=group)
    if not sender:
        values[:]=MediaDecoder((TensorMetadata,)).decode(buf.cpu().numpy())


def gather_values(output,value,group,dst=None):
    device=_device(group)
    data=encode_media(value)
    size=torch.tensor([len(data)],dtype=torch.int64,device=device)
    sizes=[torch.empty_like(size) for _ in range(dist.get_world_size(group))]
    dist.all_gather(sizes,size,group=group)
    lengths=torch.cat(sizes).tolist()
    buf=torch.zeros(max(lengths),dtype=torch.uint8,device=device)
    buf[:len(data)].copy_(torch.frombuffer(bytearray(data),dtype=torch.uint8))
    received=[torch.empty_like(buf) for _ in sizes] if output is not None else None
    if dst is None:
        dist.all_gather(received,buf,group=group)
    else:
        dist.gather(buf,received,dst=dst,group=group)
    if output is not None:
        output[:]=[MediaDecoder().decode(frame[:n].cpu().numpy()) for frame,n in zip(received,lengths)]


def gather_to_rank(value,output,dst,group):
    gather_values(output,value,group,dst)
