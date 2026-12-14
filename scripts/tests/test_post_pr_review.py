import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import post_pr_review as p  # noqa: E402

LOG = """beehive-lab/jitllm#1 — Fix things
Thinking
--------
\x1b[2mMaybe the summary goes like:
## Summary
not this one\x1b[0m

## Summary
Changes b and adds c.

## Findings
1. **[major]** `src/Main.java:11` — b must stay 2,
   otherwise the cache is sized wrong.
2. **[minor]** `src/Main.java:40` — outside the diff.
3. **[nit]** `src/Main.java:12-13` — a range.
4. **[blocker]** No tests for the new path.

## Verdict
Request changes — b is wrong.
2026-12-11 15:50:55,156 INFO  [x] (main) Prompt: 9 tokens

--- Review completed in 12.0 s ---
"""

FILES = [{"filename": "src/Main.java", "patch": "@@ -10,3 +10,4 @@ class Main {\n int a = 1;\n-int b = 2;\n+int b = 3;\n+int c = 4;\n int d = 5;"}]


class PostPrReviewTest(unittest.TestCase):

    def test_extracts_the_review_not_the_reasoning(self):
        md = p.extract_review(LOG)
        self.assertTrue(md.startswith("## Summary\nChanges b"))
        self.assertNotIn("Review completed", md)
        self.assertNotIn("INFO", md)

    def test_parses_findings_with_continuations(self):
        f = p.parse_findings(p.sections(p.extract_review(LOG))["findings"])
        self.assertEqual(len(f), 4)
        self.assertEqual((f[0]["severity"], f[0]["path"], f[0]["line"]), ("major", "src/Main.java", 11))
        self.assertIn("cache is sized wrong", f[0]["text"])
        self.assertEqual(f[2]["end"], 13)
        self.assertIsNone(f[3]["path"])

    def test_commentable_lines(self):
        self.assertEqual(p.commentable_lines(FILES), {"src/Main.java": {10, 11, 12, 13}})

    def test_composes_line_comments_and_body(self):
        body, comments, new = p.compose(p.extract_review(LOG), FILES, set(), "run 1")
        self.assertEqual(new, 4)
        self.assertEqual([(c["path"], c["line"]) for c in comments], [("src/Main.java", 11), ("src/Main.java", 13)])
        self.assertEqual(comments[1]["start_line"], 12)
        self.assertTrue(body.startswith(p.MARKER))
        self.assertIn("**Verdict:** Request changes — b is wrong.", body)
        self.assertIn("`src/Main.java:40`", body)
        self.assertIn("No tests for the new path.", body)
        self.assertIn("run 1", body)

    def test_does_not_repeat_posted_findings(self):
        md = p.extract_review(LOG)
        _, comments, _ = p.compose(md, FILES, set(), "")
        posted = set(p.FP_RE.findall(comments[0]["body"]))
        _, again, new = p.compose(md, FILES, posted, "")
        self.assertEqual(len(again), 1)
        self.assertEqual(new, 3)

    def test_no_summary_means_no_review(self):
        self.assertIsNone(p.extract_review("Thinking\n--------\nnothing"))

    def test_reasoning_that_quotes_the_headings_is_not_a_review(self):
        # Run 49266394223: the model quoted '## Summary' while reasoning, then ran out of context
        # before writing the review. That must not post as an empty "no issues" review.
        cut_off = ('Thinking\n--------\n`extract_review` finds the last "## Summary".\n'
                   "## Summary\nhalf a thought, then the context ran out\n"
                   "--- Review completed in 340.7 s ---\n")
        self.assertIsNone(p.extract_review(cut_off))

    def test_review_after_reasoning_that_quotes_the_headings(self):
        md = p.extract_review('Thinking\n--------\nit wants "## Summary" and ## Verdict\n\n' + LOG)
        self.assertTrue(md.startswith("## Summary"))
        self.assertIn("## Verdict", md)

    def test_review_that_starts_on_the_reasoning_s_last_line(self):
        # Run 49319583395: "Let me write it.</think>## Summary" on one line.
        md = p.extract_review("Thinking\n--------\nLet me write it.</think>" + LOG[LOG.index("## Summary"):])
        self.assertTrue(md.startswith("## Summary"))
        self.assertIn("## Verdict", md)

    def test_failure_names_the_token_counts(self):
        import contextlib, io, os, tempfile
        with tempfile.NamedTemporaryFile("w", suffix=".log", delete=False) as f:
            f.write("Thinking\n--------\nno review\n--- Review completed in 1 s ---\n"
                    "Prompt: 21,054 tokens. Generated: 11,714 tokens (reasoning and review)\n")
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            rc = p.main(["--log", f.name, "--repo", "o/r", "--pr", "1", "--sha", "x", "--dry-run"])
        os.unlink(f.name)
        self.assertEqual(rc, 1)
        self.assertIn("prompt 21,054 + generated 11,714 tokens", out.getvalue())


if __name__ == "__main__":
    unittest.main()
