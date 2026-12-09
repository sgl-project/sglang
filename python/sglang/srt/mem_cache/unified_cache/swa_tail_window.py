"""SWA tail-window protection (--enable-swa-tail-window-protection).

A match refreshes Full KV along its whole path but the SWA LRU only at the
window ending the match or insert. The window that ends a prompt on a path
later turns keep walking therefore ages out while that prompt's Full KV stays,
and a later fork or rewind to the prompt end finds Full KV without a window:
the match falls back to the nearest surviving window, often near the root.

Nodes ending a prompt, a prefill chunk or a matched prefix are marked
``swa_tail_protected``. Along a chain, a marked node loses its mark when a new
mark lands below it, nothing branches off it, and the next marked ancestor is
within TAIL_SPACING_TOKENS of the new mark, so kept marks stay about that far
apart. The SWA eviction walks spare the window above a marked node: the device
walk backs it up to host even when the node's Full KV is already there, and
the host walk skips it in a first pass.

Decisions read only tree and request state, so every TP rank makes the same.
Python TreeCore only: the native core runs its own eviction walks.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Callable, Optional

if TYPE_CHECKING:
    from sglang.srt.mem_cache.unified_cache.components.swa import SWAComponent
    from sglang.srt.mem_cache.unified_cache.unified_tree_core import UnifiedTreeNode

# res4_tailswa plugin default (R4_SPACING), the value its production runs used.
TAIL_SPACING_TOKENS = 32768
# res4_tailswa plugin default (R4_HOST_CAP), the value its production runs used.
HOST_SKIP_POOL_FRACTION = 0.6
# res4_tailswa plugin constant: restarts of the first host pass from the LRU end.
HOST_WALK_MAX_RESTARTS = 16


def window_reach(component: SWAComponent) -> int:
    """Tokens above a marked node whose SWA KV belongs to its window."""
    return component.sliding_window_size + component.tree_core.page_size


def holds_tail_window(node: UnifiedTreeNode, component: SWAComponent) -> bool:
    """Whether ``node`` is marked or holds part of the window of a marked node
    that ends less than ``window_reach(component)`` tokens below ``node``'s end."""
    if node.swa_tail_protected:
        return True
    reach = window_reach(component)
    stack = [(child, len(child.key)) for child in node.children.values()]
    while stack:
        child, depth = stack.pop()
        if depth >= reach:
            continue
        if child.swa_tail_protected:
            return True
        for grandchild in child.children.values():
            stack.append((grandchild, depth + len(grandchild.key)))
    return False


def protect_tail(
    root: UnifiedTreeNode,
    node: Optional[UnifiedTreeNode],
    window_of: Callable[[], Optional[SWAComponent]],
) -> None:
    """Mark ``node`` and thin the marks above it by the window of the tree's
    first window slot, which ``window_of`` returns once the mark is set."""
    if node is None or node is root or node.swa_tail_protected:
        return
    node.swa_tail_protected = True
    window = window_of()
    if window is None:
        return
    limit = TAIL_SPACING_TOKENS + window_reach(window)
    distance = 0
    cur = node
    nearest = None
    while distance <= limit:
        distance += len(cur.key)
        cur = cur.parent
        if cur is None or cur is root:
            break
        if cur.swa_tail_protected:
            if nearest is None:
                nearest = cur
                continue
            # cur is the second marked ancestor, ``distance`` tokens above
            # ``node``'s end.
            if distance <= TAIL_SPACING_TOKENS and len(nearest.children) <= 1:
                nearest.swa_tail_protected = False
            break


def protect_match_end(root: UnifiedTreeNode, node: Optional[UnifiedTreeNode]) -> None:
    """Mark the deepest node of a match, without thinning."""
    if node is not None and node is not root:
        node.swa_tail_protected = True
