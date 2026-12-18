from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import pytest

if TYPE_CHECKING:
    from sglang.multimodal_gen.test.server.testcase_configs import DiffusionTestCase


def diffusion_case_fixture(cases: Sequence[DiffusionTestCase]):

    params = [
        pytest.param(case, marks=case.pytest_marks)
        for case in cases
    ]

    @pytest.fixture(params=params, ids=lambda case: case.id)
    def case(self, request) -> DiffusionTestCase:
        return request.param

    return case
