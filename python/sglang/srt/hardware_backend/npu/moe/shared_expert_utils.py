import ctypes
from functools import cache


def projection_kernel(projection):
    scheme = getattr(projection, "scheme", None)
    return getattr(scheme, "kernel", projection.quant_method)


@cache
def has_aclnn_kernel(symbol: str) -> bool:
    for name in (
        None,
        "libopapi.so",
        "libopapi_transformer.so",
        "libaclnn_ops_infer.so",
        "libaclnn_ops_train.so",
    ):
        try:
            library = ctypes.CDLL(name)
        except OSError:
            continue
        if hasattr(library, symbol) and hasattr(library, symbol + "GetWorkspaceSize"):
            return True
    return False
