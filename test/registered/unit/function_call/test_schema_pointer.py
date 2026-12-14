import unittest

from sglang.srt.function_call.utils import localize_root_refs, resolve_local_ref
from sglang.test.ci.ci_register import register_cpu_ci
from sglang.test.test_utils import CustomTestCase

register_cpu_ci(2, "base-a-test-cpu")


class TestSchemaPointer(CustomTestCase):
    def test_localize_argument_ref_into_combinator(self):
        target = {"type": "integer"}
        root = {"anyOf": [False, {"properties": {"a/b": target}}]}
        ref = "#/anyOf/1/properties/a~1b"
        arg = {"$ref": ref}
        result = localize_root_refs(arg, root)
        self.assertEqual(resolve_local_ref(result["$ref"], result), target)
        self.assertEqual(arg, {"$ref": ref})
        self.assertIs(resolve_local_ref("#/anyOf/0", root), False)
        self.assertIs(resolve_local_ref("#/01", {"01": target}), target)

    def test_invalid_indices(self):
        for key in ("", "-", "-1", "+0", "00", "１", "1", "9" * 5000):
            with self.subTest(key=key):
                self.assertIsNone(resolve_local_ref("#/oneOf/" + key, {"oneOf": [{}]}))


if __name__ == "__main__":
    unittest.main()
