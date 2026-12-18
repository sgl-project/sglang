import contextlib
import os
from unittest.mock import patch

import torch

from sglang.srt.model_executor.runner_utils import pool
from sglang.srt.utils.common import configure_torch_cuda_env


def setup_graph_pool_borrow(test):
    test.state = pool.GraphPoolBorrowState()
    # ExitStack rather than enterContext, which is 3.11+.
    stack = contextlib.ExitStack()
    test.addCleanup(stack.close)
    stack.enter_context(patch.dict(os.environ))
    configure_torch_cuda_env(borrow_graph_pool=True)
    stack.enter_context(pool.get_resources().override(graph_pool_borrow=test.state))


def teardown_graph_pool_borrow():
    if torch.cuda.is_available():
        pool._teardown_borrow_pool()
        torch.cuda.synchronize()
        torch.cuda.empty_cache()
