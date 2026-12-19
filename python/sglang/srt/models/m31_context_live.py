"""Opt-in M3.1 DSpark draft prefix stores in a private TP4 verification job."""
import logging

import torch
from sglang.srt.mem_cache.memory_pool import MHATokenToKVPool
from sglang.srt.models import m31_context

logger = logging.getLogger(__name__)


def _require(ok, why):
    if not ok:
        raise RuntimeError("M31 prefix validation " + why)


class State:
    def __init__(self, model, pool, layers):
        self.pool = pool
        self.seen = set()
        self.cap = pool.size + pool.page_size
        self.stacked = model._stacked_ctx_kv_params()
        _require(self.stacked is not None and list(self.stacked["widths"]) == [256]*5, "projection")
        _require(type(pool) is MHATokenToKVPool and pool.kv_cache_layout=="nhd" and
                 pool.dtype==torch.float8_e4m3fn and not pool.requires_physical_write_loc and
                 not pool.is_quantized_kv_cache and not pool.post_capture_active and
                 pool.start_layer==0 and pool.layer_num==5, "pool")
        self.planes = []
        self.weights = torch.stack([a.k_norm.weight.detach() for a in layers])
        self.eps = layers[0].k_norm.variance_epsilon
        self.trig = layers[0].rotary_emb.cos_sin_cache_as(torch.bfloat16)
        _require(self.weights.shape==(5,128) and self.trig.ndim==2 and self.trig.shape[1]==64 and
                 self.trig.dtype==torch.bfloat16 and self.trig.is_contiguous(), "parameters")
        for i,a in enumerate(layers):
            roll = a.rotary_emb
            route = pool.layer_router.layer(i)
            _require(a.attn.layer_id==i and route.plain and route.view is pool and
                     route.view_layer_id==i and a.kv_size==a.head_dim==128 and
                     type(a.k_norm).__name__=="GemmaRMSNorm" and a.k_norm.variance_epsilon==self.eps and
                     roll.is_neox_style and roll.rotary_dim==64 and roll.position_start==0 and
                     roll.use_fallback_kernel and torch.equal(roll.cos_sin_cache_as(torch.bfloat16), self.trig),
                     "normalization or rotary layout")
            _require(a.attn.k_scale_float==a.attn.v_scale_float==1.0 and
                     all(scale.numel()==1 and scale.item()==1. for scale in (a.attn.k_scale,a.attn.v_scale)),
                     "cache scales")
            for buf in (pool.k_buffer[i],pool.v_buffer[i]):
                _require(buf.shape==(self.cap,1,128) and buf.is_contiguous() and
                         buf.dtype in (torch.uint8,torch.float8_e4m3fn) and buf.device==self.trig.device,
                         "buffer layout")
                self.planes.append(buf.view(torch.uint8))
        self.fp8 = tuple(t.view(torch.float8_e4m3fn) for t in self.planes)


def commit(model, original, args):
    loc, lengths = args.get("cache_loc_2d"), args.get("commit_lens")
    if loc is None or lengths is None or loc.ndim!=2 or loc.shape[0] < 1 or loc.shape[1] not in (4, 8):
        return original(**args)
    if torch.cuda.is_current_stream_capturing():
        return original(**args)
    pool = args["pool"]
    state = getattr(model,"_m31_context_state",None)
    if state is None:
        state = State(model,pool,[layer.self_attn for layer in model.layers])
        model._m31_context_state = state
    bs,rows = loc.shape[0],loc.numel()
    pos = args["positions"]
    _require(pool is state.pool and not pool.post_capture_active and
             pos.shape==(rows,) and lengths.shape==(bs,) and
             loc.dtype==pos.dtype==torch.int64 and lengths.dtype==torch.int32 and
             all(t.device==state.trig.device and t.is_contiguous() for t in (pos,lengths,loc)),
             "prefix inputs")
    hidden = args["target_hidden"]
    if not args.get("target_hidden_is_projected",False):
        hidden = model.project_target_hidden(hidden)
    bundle = state.stacked
    x = bundle["method"].apply(bundle["projection"],hidden)
    _require(x.shape==(rows,1280) and x.dtype==torch.bfloat16 and x.is_contiguous(), "stacked KV")
    planes = state.fp8
    m31_context._five_prefix[(rows,5)](
        x,state.weights,state.trig,pos,loc,lengths,*planes[::2],*planes[1::2],
        rows,state.cap,state.trig.shape[0],128,1280,1,state.eps,
        None,None,ROUND_PRODUCTS=True,DEBUG_VALUES=False,BLOCK_N=128,WIDTH=loc.shape[1],num_warps=4)
    if bs not in state.seen:
        state.seen.add(bs)
        logger.info("M31_DIRECT5 dispatched bs=%d planes=10",bs)
