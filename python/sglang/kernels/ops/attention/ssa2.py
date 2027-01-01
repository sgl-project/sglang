# SPDX-License-Identifier: Apache-2.0
"""SSA2 operators for grouped-query video attention."""

from sglang.kernels.selector import get_kernel

reorder = get_kernel("attention.ssa2_reorder")
select128 = get_kernel("attention.ssa2_select")
compensate = get_kernel("attention.ssa2_compensate")
combine = get_kernel("attention.ssa2_merge")
sage_selected = get_kernel("attention.ssa2_sage")

__all__ = ["combine", "compensate", "reorder", "sage_selected", "select128"]
