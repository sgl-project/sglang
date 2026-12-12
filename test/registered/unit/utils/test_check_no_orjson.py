"""Regression fixtures for scripts/lint/check_no_orjson.py, the pre-commit hook
that keeps orjson and FastAPI's ORJSONResponse out of the tree."""

import importlib.util
import textwrap
import unittest
from pathlib import Path

from sglang.test.ci.ci_register import register_cpu_ci

register_cpu_ci(est_time=1, suite="base-a-test-cpu")

_SCRIPT = (
    Path(__file__).resolve().parents[4] / "scripts" / "lint" / "check_no_orjson.py"
)

_FASTAPI = "from fastapi import responses\n"
_SGLANG = "from sglang.srt.utils import json_response as responses\n"

# name -> (source, the lines the hook must flag)
CASES = {
    # Direct imports, in every spelling.
    "plain import": ("import orjson\n", [1]),
    "comma-separated import": ("import json, orjson\n", [1]),
    "aliased import": ("import orjson as fast\n", [1]),
    "submodule import": ("import orjson.orjson\n", [1]),
    "from orjson": ("from orjson import loads\n", [1]),
    "import inside a function": ("def f():\n    import orjson\n", [2]),
    "FastAPI class": ("from fastapi.responses import ORJSONResponse\n", [1]),
    "FastAPI class aliased among others": (
        "from fastapi.responses import Response, ORJSONResponse as R\n",
        [1],
    ),
    "FastAPI class in parentheses": (
        "from fastapi.responses import (\n    JSONResponse,\n    ORJSONResponse,\n)\n",
        [1],
    ),
    "FastAPI star import": ("from fastapi.responses import *\n", [1]),
    # Qualified uses of FastAPI's class.
    "qualified through its module": (_FASTAPI + "x = responses.ORJSONResponse\n", [2]),
    "qualified through an alias": (
        "from fastapi import responses as fr\nx = fr.ORJSONResponse({})\n",
        [2],
    ),
    "qualified through the package": (
        "import fastapi\nx = fastapi.responses.ORJSONResponse\n",
        [2],
    ),
    "qualified through an aliased submodule": (
        "import fastapi.responses as r\nx = r.ORJSONResponse\n",
        [2],
    ),
    # Allowed: text, SGLang's class, meteorjson, other modules.
    "comment naming the old import": (
        "# from fastapi.responses import ORJSONResponse\nimport orjson_like_name\n",
        [],
    ),
    "string naming the old import": ("doc = 'import orjson'\n", []),
    "SGLang class import": (
        "from sglang.srt.utils.json_response import ORJSONResponse\n",
        [],
    ),
    "SGLang class, qualified": (_SGLANG + "x = responses.ORJSONResponse\n", []),
    "SGLang class definition": (
        "from fastapi.responses import JSONResponse\n"
        "class ORJSONResponse(JSONResponse):\n    pass\n",
        [],
    ),
    "meteorjson": ("import meteorjson\nmeteorjson.loads(b'{}')\n", []),
    "Starlette responses": (
        "from starlette import responses\nx = responses.ORJSONResponse\n",
        [],
    ),
    "dynamic import, documented as unchecked": (
        "import importlib\nimportlib.import_module('orjson')\n",
        [],
    ),
    # Scopes.
    "function-local aliases, FastAPI first": (
        "def a():\n    " + _FASTAPI + "    return responses.ORJSONResponse\n"
        "def b():\n    " + _SGLANG + "    return responses.ORJSONResponse\n",
        [3],
    ),
    "function-local aliases, SGLang first": (
        "def b():\n    " + _SGLANG + "    return responses.ORJSONResponse\n"
        "def a():\n    " + _FASTAPI + "    return responses.ORJSONResponse\n",
        [6],
    ),
    "module import used in a function": (
        _FASTAPI + "def f():\n    return responses.ORJSONResponse\n",
        [3],
    ),
    "nested function sees the enclosing import": (
        "def outer():\n    " + _FASTAPI + "    def inner():\n"
        "        return responses.ORJSONResponse\n    return inner\n",
        [4],
    ),
    "parameter shadows the module import": (
        _FASTAPI + "def f(responses):\n    return responses.ORJSONResponse\n",
        [],
    ),
    "assignment shadows the module import": (
        _FASTAPI
        + "def f():\n    responses = make()\n    return responses.ORJSONResponse\n",
        [],
    ),
    "lambda parameter shadows the module import": (
        _FASTAPI + "f = lambda responses: responses.ORJSONResponse\n",
        [],
    ),
    "class-body import is not visible in a method": (
        "class C:\n    " + _FASTAPI + "    def m(self):\n"
        "        return responses.ORJSONResponse\n",
        [],
    ),
    "class-body import used in the class body": (
        "class C:\n    " + _FASTAPI + "    R = responses.ORJSONResponse\n",
        [3],
    ),
    "comprehension variable stays in the comprehension": (
        _FASTAPI + "def f(items):\n"
        "    names = [responses for responses in items]\n"
        "    return responses.ORJSONResponse\n",
        [4],
    ),
    "comprehension variable shadows inside the comprehension": (
        _FASTAPI + "x = [responses.ORJSONResponse for responses in items]\n",
        [],
    ),
    "a later import does not hide an earlier FastAPI use": (
        _FASTAPI + "x = responses.ORJSONResponse\n" + _SGLANG + "y = responses\n",
        [2],
    ),
    "an import after the use in the same function": (
        "def f():\n    x = responses.ORJSONResponse\n    "
        + _FASTAPI
        + "    return x\n",
        [2],
    ),
    "any FastAPI binding in the scope counts": (
        _FASTAPI + "try:\n    pass\nexcept Exception as responses:\n"
        "    responses.ORJSONResponse\n",
        [5],
    ),
}


class TestCheckNoOrjson(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("check_no_orjson", _SCRIPT)
        cls.hook = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(cls.hook)

    def test_flags_exactly_the_banned_lines(self):
        for name, (source, lines) in CASES.items():
            with self.subTest(name):
                found = self.hook.check_source(textwrap.dedent(source))
                self.assertEqual([line for line, _ in found], lines)


if __name__ == "__main__":
    unittest.main()
