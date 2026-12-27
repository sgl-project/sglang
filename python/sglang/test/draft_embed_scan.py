import os

import torch

from sglang.test.test_utils import (
    DEFAULT_SMALL_MODEL_NAME_FOR_TEST,
    publish_build_topology,
)


def setup_draft_embed_scan():
    from sglang.srt.distributed.parallel_state import (
        init_distributed_environment,
        initialize_model_parallel,
    )
    from sglang.srt.runtime_context import get_context
    from sglang.srt.server_args import ServerArgs

    server_args = ServerArgs(model_path=DEFAULT_SMALL_MODEL_NAME_FOR_TEST)
    server_args.resolve_once()
    get_context().set_server_args(server_args)

    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29611")
    init_distributed_environment(
        world_size=1, rank=0, local_rank=0, distributed_init_method="env://"
    )
    publish_build_topology(tp_size=1)
    initialize_model_parallel()
    torch.set_default_dtype(torch.bfloat16)
    torch.cuda.set_device(0)
