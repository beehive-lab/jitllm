import contextlib
import io
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import check_accel_skips  # noqa: E402

REPORT = """<?xml version="1.0" encoding="UTF-8"?>
<testsuite name="{cls}" tests="3">
  <testcase classname="{cls}" name="runs"/>
  <testcase classname="{cls}" name="skips"><skipped message="no model"/></testcase>
  <testcase classname="{cls}" name="fails"><failure message="boom"/></testcase>
</testsuite>
"""


class CheckAccelSkipsTest(unittest.TestCase):

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = Path(self.tmp.name)
        self.reports = self.dir / "reports"
        self.reports.mkdir()
        (self.reports / "TEST-a.AccelTest.xml").write_text(REPORT.format(cls="a.AccelTest"))

    def tearDown(self):
        self.tmp.cleanup()

    def run_check(self, *args):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = check_accel_skips.main([str(self.reports), *map(str, args)])
        return rc, out.getvalue()

    def test_counts_tests_failures_and_skips(self):
        files, tests, failures, skipped = check_accel_skips.read_reports(self.reports)
        self.assertEqual((files, tests, failures), (1, 3, 1))
        self.assertEqual(skipped, {"a.AccelTest#skips"})

    def test_missing_allow_list_passes_and_seeds(self):
        observed = self.dir / "observed.txt"
        rc, out = self.run_check(self.dir / "absent.txt", "--write-observed", observed)
        self.assertEqual(rc, 0)
        self.assertIn("does not exist yet", out)
        self.assertIn("a.AccelTest#skips", observed.read_text())

    def test_listed_skip_passes(self):
        allowed = self.dir / "allowed.txt"
        allowed.write_text("# reason\na.AccelTest#skips\nb.Gone#x\n")
        rc, out = self.run_check(allowed)
        self.assertEqual(rc, 0)
        self.assertIn("now runs (can come off the list): b.Gone#x", out)

    def test_unlisted_skip_fails(self):
        allowed = self.dir / "allowed.txt"
        allowed.write_text("")
        rc, out = self.run_check(allowed)
        self.assertEqual(rc, 1)
        self.assertIn("unexpected skip: a.AccelTest#skips", out)

    def test_no_reports_is_an_error(self):
        for f in self.reports.iterdir():
            f.unlink()
        rc, _ = self.run_check(self.dir / "allowed.txt")
        self.assertEqual(rc, 2)


if __name__ == "__main__":
    unittest.main()
