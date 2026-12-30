def window_hit(req):
    """Return the request's longest window host-hit length."""
    from sglang.srt.managers.req import Req

    return max(Req.window_host_hit_lengths.fget(req).values(), default=0)
