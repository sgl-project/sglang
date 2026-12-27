from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import pytest

from sglang.multimodal_gen.runtime.utils.common import get_bool_env_var
from sglang.multimodal_gen.test.test_utils import is_in_ci

if TYPE_CHECKING:
    from sglang.multimodal_gen.test.server.testcase_configs import DiffusionTestCase


def diffusion_case_fixture(cases: Sequence[DiffusionTestCase]):

    should_skip_ci = is_in_ci() and not get_bool_env_var("SGLANG_GEN_GT")
    params = [
        pytest.param(
            case,
            marks=(
                (pytest.mark.skipif(should_skip_ci, reason=case.disabled),)
                if case.disabled
                else ()
            ),
        )
        for case in cases
    ]

    @pytest.fixture(params=params, ids=lambda case: case.id)
    def case(self, request) -> DiffusionTestCase:
        return request.param

    return case
