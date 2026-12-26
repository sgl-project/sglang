"""``LazyImport`` and ``lazy_exports`` helpers so ``import sglang`` and the
runtime need not load optional or heavy modules up front."""

import importlib
from typing import Any, Callable, Dict, Mapping, Optional, Tuple


class LazyImport:
    """Lazy import to make `import sglang` run faster."""

    def __init__(self, module_name: str, class_name: str):
        self.module_name = module_name
        self.class_name = class_name
        self._module = None

    def _load(self):
        if self._module is None:
            module = importlib.import_module(self.module_name)
            self._module = getattr(module, self.class_name)
        return self._module

    def __getattr__(self, name: str):
        module = self._load()
        return getattr(module, name)

    def __call__(self, *args, **kwargs):
        module = self._load()
        return module(*args, **kwargs)


def lazy_exports(
    module_name: str,
    exports: Mapping[str, Tuple[str, str]],
    module_globals: Dict[str, Any],
    *,
    before_load: Optional[Callable[[], None]] = None,
) -> Callable[[str], Any]:
    """Build a PEP 562 module ``__getattr__`` that resolves and caches lazy exports."""

    def __getattr__(name: str) -> Any:
        spec = exports.get(name)
        if spec is None:
            raise AttributeError(f"module {module_name!r} has no attribute {name!r}")
        if before_load is not None:
            before_load()
        mod_path, attr = spec
        mod = importlib.import_module(mod_path, module_name)
        val = mod if attr == "" else getattr(mod, attr)
        module_globals[name] = val
        return val

    return __getattr__
