"""``torch.compile`` for functions that many processes import and never call."""

import functools
from collections.abc import Callable

import torch


def lazy_compile(fn: Callable | None = None, /, **options) -> Callable:
    """``torch.compile(fn, **options)``, applied at the first call.

    The first ``torch.compile`` of a process imports the compiler, about 600
    modules, and as a decorator it does so for everyone who imports the module.
    The undecorated function stays available as ``__wrapped__``.
    """
    if fn is None:
        return functools.partial(lazy_compile, **options)
    if options.get("disable"):
        return fn

    compiled = None

    @functools.wraps(fn)
    def call(*args, **kwargs):
        nonlocal compiled
        # An enclosing compiled region inlines the body, as it does for a
        # function that torch.compile wrapped.
        if torch.compiler.is_compiling():
            return fn(*args, **kwargs)
        if compiled is None:
            compiled = torch.compile(fn, **options)
        return compiled(*args, **kwargs)

    return call
