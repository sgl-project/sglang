"""Bitwise check: get_dcp_lens fused launch vs its torch ops (run on a GPU)."""
import torch
from sglang.kernels.ops.attention.dcp_lens import dcp_lens
def ref(lens, W, r, start=None, il=1):
    c=W*il
    def cb(e):
        return (e//c)*il + torch.clamp(e%c - r*il, min=0, max=il)
    return cb(lens) if start is None else cb(start+lens)-cb(start)
g=torch.Generator(device="cuda").manual_seed(0); n=0
for dt in (torch.int32, torch.int64):
  for W in (2,8):
    for il in (1,64):
      for r in range(W):
        for sz in (1,13,24,300):
          lens=torch.randint(0,200000,(sz,),generator=g,device="cuda").to(dt); st=torch.randint(0,5000,(sz,),generator=g,device="cuda").to(dt)
          a=dcp_lens(lens,W,r,None,il); b=ref(lens,W,r,None,il); assert a.dtype==b.dtype and torch.equal(a,b)
          a=dcp_lens(lens,W,r,st,il); b=ref(lens,W,r,st,il); assert a.dtype==b.dtype and torch.equal(a,b); n+=2
print(f"ALL PASS ({n} cases)")
