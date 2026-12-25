import contextlib
import io
import unittest

from expand_hostlist import expand_hostlist, main


class ExpandHostlistTest(unittest.TestCase):
    def test_spur_nodelist_from_nightly(self):
        # Shape of the NodeList of spur job 33116 (run 49715719328).
        self.assertEqual(
            expand_hostlist("host-p03-g[02,11,16,26]"),
            ["host-p03-g02", "host-p03-g11", "host-p03-g16", "host-p03-g26"],
        )

    def test_plain_and_comma_lists(self):
        self.assertEqual(expand_hostlist("host-p03-g02"), ["host-p03-g02"])
        self.assertEqual(
            expand_hostlist("host-p03-g02,host-p04-g05"),
            ["host-p03-g02", "host-p04-g05"],
        )

    def test_ranges_keep_zero_padding(self):
        self.assertEqual(
            expand_hostlist("n[08-11,20]"), ["n08", "n09", "n10", "n11", "n20"]
        )
        self.assertEqual(expand_hostlist("n[8-10]"), ["n8", "n9", "n10"])

    def test_mixed_groups_and_multiple_brackets(self):
        self.assertEqual(
            expand_hostlist("host-p03-g[02,11],host-p04-g[01-02]"),
            ["host-p03-g02", "host-p03-g11", "host-p04-g01", "host-p04-g02"],
        )
        self.assertEqual(
            expand_hostlist("r[1-2]-n[01-02]"),
            ["r1-n01", "r1-n02", "r2-n01", "r2-n02"],
        )

    def test_newline_separated_nodelists(self):
        # Several NodeList= lines arrive newline-joined from the sed pipeline.
        self.assertEqual(expand_hostlist("a[1-2]\nb3\n"), ["a1", "a2", "b3"])

    def test_empty_and_null_nodelist(self):
        self.assertEqual(expand_hostlist(""), [])
        self.assertEqual(expand_hostlist("(null)"), [])

    def test_malformed_groups_are_skipped_not_fatal(self):
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            status = main(["good[1-2],bad[3-1],also[x]"])
        self.assertEqual(status, 1)
        self.assertEqual(out.getvalue().split(), ["good1", "good2"])
        self.assertIn("bad[3-1]", err.getvalue())
        self.assertIn("also[x]", err.getvalue())

    def test_unbalanced_bracket_keeps_later_groups(self):
        for bad, good in (
            ("bad[1,good2,good3", ["good2", "good3"]),
            ("bad],good1,good2", ["good1", "good2"]),
            ("x],y[1,2]", ["y1", "y2"]),
        ):
            out = io.StringIO()
            with (
                contextlib.redirect_stdout(out),
                contextlib.redirect_stderr(io.StringIO()),
            ):
                self.assertEqual(main([bad]), 1)
            self.assertEqual(out.getvalue().split(), good)

    def test_no_args_prints_nothing(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            self.assertEqual(main([]), 0)
        self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()
