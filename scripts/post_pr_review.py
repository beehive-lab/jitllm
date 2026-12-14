#!/usr/bin/env python3
"""Post the output of the quarkus-langchain4j gh-pr-code-reviewer sample as a GitHub PR review.

The sample prints its reasoning and then a Markdown review with fixed sections:

    ## Summary
    ...
    ## Findings
    1. **[major]** `path/File.java:42` — the problem, why it matters and a fix.
    ## Verdict
    ...

This script, used by .github/workflows/pr-code-review.yml, takes that output as it is and posts
one review in which every finding that points at a line of the diff becomes a comment on that line,
as a reviewer would leave it, and the rest (summary, verdict, findings outside the diff) form the
review body. The review is always a plain COMMENT: it never approves or requests changes.

Each posted finding carries a fingerprint in a hidden HTML comment. A finding already posted by an
earlier review is not posted again, and when a push brings nothing new, nothing is posted.

Usage:
  post_pr_review.py --log REVIEW_LOG --repo OWNER/REPO --pr N --sha HEAD_SHA [--footer TEXT] [--dry-run]

GITHUB_TOKEN must allow pull-requests: write (not needed with --dry-run, for a public repository).
"""

import argparse
import hashlib
import json
import os
import re
import sys
import urllib.error
import urllib.request

MARKER = "<!-- jitllm-pr-code-review -->"
FP_RE = re.compile(r"<!-- jitllm-review:fp=([0-9a-f]{16}) -->")
ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")
HUNK_RE = re.compile(r"^@@ -\d+(?:,\d+)? \+(\d+)(?:,\d+)? @@")
ITEM_RE = re.compile(
    r"^\s*\d+[.)]\s+\*\*\[?(?P<sev>blocker|major|minor|nit)\]?\*\*:?\s*"
    r"(?:`(?P<path>[^`\s]+?):(?P<line>\d+)(?:-(?P<end>\d+))?`)?\s*[—–:-]*\s*(?P<text>.*)$",
    re.IGNORECASE)
SUMMARY_RE = re.compile(r"^##\s+Summary\s*$", re.MULTILINE)
VERDICT_RE = re.compile(r"^##\s+Verdict\s*$", re.MULTILINE)
LOG_LINE_RE = re.compile(r"^\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+ (INFO|WARN|ERROR|DEBUG) ")
MAX_COMMENTS = 10
BADGE = {"blocker": "🔴 **blocker**", "major": "🟠 **major**", "minor": "🟡 **minor**", "nit": "⚪ **nit**"}


# --- Reading the sample's output -------------------------------------------------------------

def extract_review(log_text):
    """The Markdown review: from the last '## Summary' heading to the completion line, logs removed.

    None unless the review is whole. The model's reasoning is printed first and can quote the
    headings itself (it did while reviewing this script), so a heading counts only at the start of
    a line, and the review only once its '## Verdict' follows: a model that ran out of context
    while still reasoning leaves no verdict, and must fail the job rather than post an empty review.
    The end of the reasoning counts as a line break: the model can close it and open the review on
    one line ("...</think>## Summary").
    """
    text = ANSI_RE.sub("", log_text).replace("</think>", "</think>\n")
    starts = [m.start() for m in SUMMARY_RE.finditer(text)]
    if not starts:
        return None
    start = starts[-1]
    end = text.find("--- Review completed", start)
    body = text[start:end if end >= 0 else len(text)]
    lines = [l for l in body.splitlines() if not LOG_LINE_RE.match(l)]
    review = "\n".join(lines).strip()
    return review if VERDICT_RE.search(review) else None


def sections(review):
    """{'summary': ..., 'findings': ..., 'verdict': ...} from the '## ' headings."""
    out = {}
    current = None
    for line in review.splitlines():
        m = re.match(r"^##\s+(\w+)", line)
        if m:
            current = m.group(1).lower()
            out[current] = []
        elif current:
            out[current].append(line)
    return {k: "\n".join(v).strip() for k, v in out.items()}


def parse_findings(findings_text):
    """The numbered findings, each with its continuation lines."""
    findings = []
    for line in (findings_text or "").splitlines():
        m = ITEM_RE.match(line)
        if m:
            findings.append({
                "severity": m.group("sev").lower(),
                "path": m.group("path"),
                "line": int(m.group("line")) if m.group("line") else None,
                "end": int(m.group("end")) if m.group("end") else None,
                "text": m.group("text").strip(),
            })
        elif findings and line.strip():
            findings[-1]["text"] += "\n" + line.strip()
    return findings


def fingerprint(f):
    words = re.sub(r"[^a-z0-9 ]", "", f["text"].lower()).split()[:12]
    key = "%s\n%s\n%s" % (f["path"] or "", f["severity"], " ".join(words))
    return hashlib.sha256(key.encode()).hexdigest()[:16]


# --- The diff ---------------------------------------------------------------------------------

def commentable_lines(files):
    """{path: set of new-file lines that appear in the diff}: GitHub only accepts comments there."""
    out = {}
    for f in files:
        patch = f.get("patch")
        if not patch:
            continue
        lines, new = set(), 0
        for l in patch.split("\n"):
            m = HUNK_RE.match(l)
            if m:
                new = int(m.group(1))
            elif l.startswith("+") or l.startswith(" "):
                lines.add(new)
                new += 1
        out[f["filename"]] = lines
    return out


# --- Composing the review ---------------------------------------------------------------------

def compose(review_md, files, posted, footer):
    """Returns (body, comments, new_count)."""
    secs = sections(review_md)
    findings = parse_findings(secs.get("findings"))
    lines = commentable_lines(files)
    comments, elsewhere, duplicates = [], [], 0
    for f in findings:
        if len(comments) + len(elsewhere) >= MAX_COMMENTS:
            break
        fp = fingerprint(f)
        if fp in posted:
            duplicates += 1
            continue
        f["fp"] = fp
        in_diff = f["path"] in lines and f["line"] in lines[f["path"]]
        if in_diff:
            c = {"path": f["path"], "line": f["line"], "side": "RIGHT",
                 "body": "%s\n\n%s\n\n<!-- jitllm-review:fp=%s -->" % (BADGE[f["severity"]], f["text"], fp)}
            if f["end"] and f["end"] > f["line"] and all(n in lines[f["path"]] for n in range(f["line"], f["end"] + 1)):
                c["start_line"], c["line"], c["start_side"] = f["line"], f["end"], "RIGHT"
            comments.append(c)
        else:
            elsewhere.append(f)

    body = [MARKER, "### Automated review (Ollama + Qwen4)", ""]
    body += [secs.get("summary") or "(no summary)", ""]
    if secs.get("verdict"):
        body += ["**Verdict:** " + " ".join(secs["verdict"].split()), ""]
    if comments:
        body += ["%d comment%s on the changed lines." % (len(comments), "" if len(comments) == 1 else "s"), ""]
    if elsewhere:
        body += ["**Findings not tied to a changed line**", ""]
        for f in elsewhere:
            where = "`%s:%s` " % (f["path"], f["line"]) if f["path"] else ""
            body.append("- %s %s%s <!-- jitllm-review:fp=%s -->"
                        % (BADGE[f["severity"]], where, " ".join(f["text"].split()), f["fp"]))
        body.append("")
    if not findings:
        body += ["No significant issues found.", ""]
    elif duplicates:
        body += ["%d finding%s already raised by an earlier review and not repeated."
                 % (duplicates, " was" if duplicates == 1 else "s were"), ""]
    body += ["---", "<sub>Advisory review by a local model: check each point before acting on it. %s</sub>"
             % (footer or "")]
    return "\n".join(body), comments, len(comments) + len(elsewhere)


# --- GitHub -----------------------------------------------------------------------------------

class GitHub:
    def __init__(self, repo, token):
        self.base = "https://api.github.com/repos/" + repo
        self.token = token

    def call(self, method, path, data=None):
        req = urllib.request.Request(self.base + path, method=method,
                                     data=None if data is None else json.dumps(data).encode())
        req.add_header("Accept", "application/vnd.github+json")
        req.add_header("X-GitHub-Api-Version", "2022-11-28")
        if self.token:
            req.add_header("Authorization", "Bearer " + self.token)
        with urllib.request.urlopen(req, timeout=60) as r:
            return json.loads(r.read() or b"null")

    def paged(self, path):
        out, page = [], 1
        while True:
            sep = "&" if "?" in path else "?"
            items = self.call("GET", "%s%sper_page=100&page=%d" % (path, sep, page))
            out += items
            if len(items) < 100:
                return out
            page += 1


def posted_fingerprints(gh, pr):
    found, reviewed = set(), False
    for c in gh.paged("/pulls/%d/comments" % pr):
        found.update(FP_RE.findall(c.get("body") or ""))
    for r in gh.paged("/pulls/%d/reviews" % pr):
        if (r.get("body") or "").startswith(MARKER):
            reviewed = True
            found.update(FP_RE.findall(r["body"]))
    return found, reviewed


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--log", required=True)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--pr", type=int, required=True)
    ap.add_argument("--sha", required=True)
    ap.add_argument("--footer", default="")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)

    with open(args.log, encoding="utf-8", errors="replace") as f:
        log_text = f.read()
    review_md = extract_review(log_text)
    if not review_md:
        usage = re.findall(r"Prompt: ([\d,]+) tokens\. Generated: ([\d,]+) tokens", log_text)
        detail = (" (prompt %s + generated %s tokens: the model likely ran out of context)" % usage[-1]
                  if usage else "")
        print("::error::the reviewer's output has no complete review (a '## Summary' through a "
              "'## Verdict'): nothing posted%s" % detail)
        return 1

    gh = GitHub(args.repo, os.environ.get("GITHUB_TOKEN", ""))
    files = gh.paged("/pulls/%d/files" % args.pr)
    posted, reviewed = (set(), False) if args.dry_run else posted_fingerprints(gh, args.pr)
    body, comments, new = compose(review_md, files, posted, args.footer)
    print(body)
    for c in comments:
        print("\n----- %s:%s\n%s" % (c["path"], c["line"], c["body"]))
    if args.dry_run:
        return 0
    if new == 0 and reviewed:
        print("No new findings since the last review: nothing posted")
        return 0

    payload = {"commit_id": args.sha, "event": "COMMENT", "body": body, "comments": comments}
    try:
        gh.call("POST", "/pulls/%d/reviews" % args.pr, payload)
    except urllib.error.HTTPError as e:
        if e.code != 422 or not comments:
            raise
        # A line GitHub will not take (the branch moved on): keep the comments, in the body
        print("::warning::GitHub refused the line comments (%s); posting them in the body" % e.read()[:300])
        extra = ["", "**Comments on lines**", ""] + [
            "- `%s:%s` %s" % (c["path"], c["line"], " ".join(c["body"].split())) for c in comments]
        payload.update(body=body + "\n".join(extra), comments=[])
        gh.call("POST", "/pulls/%d/reviews" % args.pr, payload)
    print("Posted the review: %d line comment(s)" % len(comments))
    return 0


if __name__ == "__main__":
    sys.exit(main())
