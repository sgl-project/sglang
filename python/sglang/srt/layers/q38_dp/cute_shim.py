"""Stand-ins for the TRT catalog / env helpers the vendored Lamport kernels import (L42)."""
import enum
import os
from dataclasses import dataclass, field

import triton
import triton.language as tl


class Arch(enum.Enum):
    SM_100 = "sm_100"
    SM_103 = "sm_103"


SERVED_ARCHS = frozenset({Arch.SM_100, Arch.SM_103})


@dataclass(frozen=True)
class Cell:
    why: str = ""
    spec: dict = field(default_factory=dict)


class OpWrapper:
    ARCHS = frozenset()
    CELLS = ()


def get_env_enable_pdl() -> bool:
    return os.environ.get("TRTLLM_ENABLE_PDL", "1") == "1"


def warm_variants(kernel, key, args, variants, **constexprs):
    """TRT pre-compiles both warp counts; here the launch compiles on demand."""
    return None


@triton.jit
def gdc_wait_with_memory_clobber():
    tl.extra.cuda.gdc_wait()
