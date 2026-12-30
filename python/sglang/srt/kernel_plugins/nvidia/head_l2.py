# SPDX-License-Identifier: Apache-2.0
"""Set the access policy on just the last captured kernel. No new CUDA kernels."""

import ctypes as C
import logging
from functools import lru_cache

# Driver ABI, CUDA 13 cuda.h. Enums CU_DEVICE_ATTRIBUTE_MAX_PERSISTING_L2_CACHE_SIZE,
# CU_DEVICE_ATTRIBUTE_MAX_ACCESS_POLICY_WINDOW_SIZE, CU_LIMIT_PERSISTING_L2_CACHE_SIZE,
# CU_KERNEL_NODE_ATTRIBUTE_ACCESS_POLICY_WINDOW, CU_ACCESS_PROPERTY_PERSISTING.
MAX_L2, MAX_WINDOW, LIMIT, APW, PERSIST = 108, 109, 6, 1, 2


class Window(C.Structure):
    _fields_ = [
        ("base", C.c_void_p),
        ("num_bytes", C.c_size_t),
        ("ratio", C.c_float),
        ("hit", C.c_int),
        ("miss", C.c_int),
    ]


class Attr(C.Union):
    _fields_ = [("policy", Window), ("pad", C.c_char * 64)]


def _check(status):
    if status:
        raise RuntimeError(f"CUDA driver returned {status} for LM head L2 policy")


@lru_cache(None)
def driver():
    return C.CDLL("libcuda.so.1")


def device_attr(device, attribute):
    out = C.c_int()
    _check(driver().cuDeviceGetAttribute(C.byref(out), attribute, device))
    return out.value


def limit():
    current = C.c_size_t()
    _check(driver().cuCtxGetLimit(C.byref(current), LIMIT))
    return current.value


def set_limit(size):
    _check(driver().cuCtxSetLimit(LIMIT, C.c_size_t(size)))
    return limit()


def set_policy(stream, attr):
    """Set a hint for the last captured operation without altering serving streams."""
    state, graph, nodes, size = (
        C.c_int(),
        C.c_void_p(),
        C.POINTER(C.c_void_p)(),
        C.c_size_t(),
    )
    cu = driver()
    _check(
        cu.cuStreamGetCaptureInfo_v2(
            C.c_void_p(stream),
            C.byref(state),
            None,
            C.byref(graph),
            C.byref(nodes),
            C.byref(size),
        )
    )
    if state.value != 1 or size.value != 1:
        return False
    node = C.c_void_p(nodes[0])
    kind = C.c_int()
    _check(cu.cuGraphNodeGetType(node, C.byref(kind)))
    if kind.value != 0:
        return False
    _check(cu.cuGraphKernelNodeSetAttribute(node, APW, C.byref(attr)))
    return True


def _last_projection(sink):
    # The extension stage generates column zero. The inner draft stages
    # generate columns 1 through steps-1 and write them via the top-1 sink.
    if sink is None or sink.draft_tokens is None:
        return False
    shape = sink.draft_tokens.shape
    return (
        len(shape) == 2
        and shape[0] == 1
        and shape[1] > 1
        and sink.column == shape[1] - 1
    )


class DraftPolicy:
    """Allocate one context-wide budget at startup, then hint only during capture."""

    def __init__(self, device, mib, *, release_last=False):
        self._logged = False
        self._logged_release = False
        self.release_last = release_last
        self.capacity = min(mib << 20, device_attr(device, MAX_L2))
        self.window = device_attr(device, MAX_WINDOW)
        if self.capacity <= 0 or self.window <= 0:
            raise RuntimeError("No persisting L2 supported on this device")
        # Do not shrink any pre-existing budget established by other kernels.
        if limit() < self.capacity:
            self.capacity = min(self.capacity, set_limit(self.capacity))

    def attach(self, stream, weight, *, sink=None):
        window = min(weight.numel() * weight.element_size(), self.window, self.capacity)
        # NORMAL on the last use permits replacement during target
        # verification. The policy applies to this one captured node.
        release = self.release_last and _last_projection(sink)
        attr = Attr(policy=Window(weight.data_ptr(), window, 1.0, 0 if release else PERSIST, 0))
        ok = set_policy(stream, attr)
        if ok and release and not self._logged_release:
            logging.getLogger(__name__).info(
                "GLM TP4 final draft projection captured with %d B normal priority", window
            )
            self._logged_release = True
        if ok and not release and not self._logged:
            logging.getLogger(__name__).info(
                "GLM TP4 draft LM head captured with %d B persisting L2 window", window
            )
            self._logged = True
        return ok
