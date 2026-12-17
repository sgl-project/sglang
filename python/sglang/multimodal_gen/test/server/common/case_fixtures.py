from __future__ import annotations

from typing import TYPE_CHECKING, Sequence

import pytest

if TYPE_CHECKING:
    from sglang.multimodal_gen.test.server.testcase_configs import DiffusionTestCase


def diffusion_case_fixture(cases: Sequence[DiffusionTestCase]):
    params = [
        (
            pytest.param(case, marks=pytest.mark.skip(reason=case.skip_reason))
            if case.skip_reason
            else case
        )
        for case in cases
    ]

    @pytest.fixture(params=params, ids=lambda case: case.id)
    def case(self, request) -> DiffusionTestCase:
        return request.param

    return case
