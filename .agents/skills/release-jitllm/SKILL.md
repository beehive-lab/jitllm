---
name: release-jitllm
description: Cut a jitllm release (patch, minor or major) to Maven Central through the repo's release workflows, then verify the published artifacts and hand off to the framework integrations. Use when asked to "release jitllm X.Y.Z", "do a minor/patch release", bump the published version, retry a failed Maven Central deploy, fix a release's GitHub notes, or check whether a release is on Maven Central yet. See also update-langchain4j-integration, update-spring-ai-integration, update-quarkus-langchain4j-integration and update-fornax4j-integration for what comes after.
---

# Release jitllm

A release is outward-facing and cannot be undone: once a version is on Maven Central it can never
be re-uploaded or changed. Go step by step, verify each step, and stop at the first surprise.

The mechanics live in `.github/workflows/`; `docs/RELEASE-AUTOMATION.md` describes them:

| workflow | trigger | does |
|---|---|---|
| `release.yml` ("Release jitllm") | manual | one click: calls prepare, merges the release PR at once, then calls finalize and deploy |
| `prepare-release.yml` ("Prepare jitllm Release") | manual, or called by `release.yml` | branch `release/X.Y.Z`: sets `<revision>` and `tornadovm.release.version`, compiles against that TornadoVM release on JDK 21 and 25, updates the README snippets and Quickstart, pins `JitllmCli.java` (JBang), `CITATION.cff`, writes the `CHANGELOG.md` section, opens PR "Release X.Y.Z" |
| `finalize-release.yml` ("Finalize jitllm Release") | `release/*` PR merged, manual, or called | tags `jitllm-vX.Y.Z`, creates the GitHub Release from the version's `CHANGELOG.md` section, deletes the branch |
| `deploy-maven-central.yml` ("Deploy to Maven Central") | finalize succeeded, manual, or called | builds `-jdk21` (JDK 21) and `-jdk22plus` (JDK 25, release 22) with `-P release`, signs and publishes |
| `bump-tornadovm-version.yml` ("Bump TornadoVM version") | TornadoVM's release pipeline, or manual | opens a PR moving `tornadovm.release.version` to a new TornadoVM release |

Tags are `jitllm-vX.Y.Z` (older tags without the prefix predate the rename). Pushing a tag by hand
deploys nothing: no workflow triggers on tags.

## Inputs

Determine, or ask for if you cannot determine them:

- **version**: `X.Y.Z`. Patch for fixes, minor for new features or API additions, major when
  users of the previous release must change something or will see different behaviour: new
  defaults, different outputs for the same model and prompt, a higher TornadoVM requirement, a
  renamed or removed flag, property or API.
- **previous_version**: the last published version, i.e. the newest `jitllm-v*` tag
  (`git tag --sort=-creatordate | head`).
- **tornadovm_release**: the TornadoVM release this one depends on, which must be **published on
  Maven Central**. Use what `main` pins:
  `git show origin/main:pom.xml | grep -m1 '<tornadovm.release.version>'`. That is what every
  default build and CI's `build-maven-central` job already run, on every backend. If a newer
  TornadoVM release is out (`curl -s
  https://repo1.maven.org/maven2/io/github/beehive-lab/tornado-api/maven-metadata.xml`), move
  `main` to it first through the **Bump TornadoVM version** PR and its CI, rather than releasing
  against a TornadoVM release `main` has never run on. CI's develop jobs build against a TornadoVM
  `develop` SDK (`-Dtornadovm.sdk`), so `main` can use an API the pinned release lacks; the
  prepare step's compile catches that.

Never guess a version. If `main` has nothing but `perf: record run` commits since the last tag,
say so instead of releasing.

## 1. Know what is going out

```bash
git fetch --tags origin
git log --oneline jitllm-v<prev>..origin/main | grep -v "perf: record run"
```

The changelog is generated from merged PRs, so check the list matches what you expect. Look for
anything half-landed (a feature merged without its follow-up) and raise it before releasing, and
ask whether open PRs the user owns should go in first (`gh pr list -R beehive-lab/jitllm --state
open`); including one means merging it before step 3, not editing the release PR.

For a **major** release, collect the breaking changes from the merged PRs' own descriptions; their
titles rarely say so:

```bash
gh pr list -R beehive-lab/jitllm --state merged --search "merged:>$(git log -1 --format=%cI jitllm-v<prev>)" \
  --limit 100 --json number -q '.[].number' | while read n; do
  gh pr view $n -R beehive-lab/jitllm --json number,title,body -q '"#\(.number) \(.title)\n" +
    ((.body // "") | split("\n") | map(select(test("(?i)break|remov|renam|default|no longer|deprecat|drop|behaviou?r change"))) | join("\n"))'
done
```

Keep the ones a user of the previous release would notice; you add them to the changelog in step 3.

## 2. Dry run

```bash
gh workflow run prepare-release.yml -R beehive-lab/jitllm \
  -f version=X.Y.Z -f previous_version=<prev> -f tornadovm_release=<tvm> -f dry_run=true
gh run list -R beehive-lab/jitllm --workflow prepare-release.yml --limit 1
```

Wait for it (`gh run watch <id> --exit-status`), then read the log. It queues behind `main`
builds on the shared self-hosted runners (3.0.0: about 6 minutes in all). It must show `jitllm
X.Y.Z-jdk21 against tornado-api <tvm>-jdk21` and the JDK 25 build succeeding. A compile failure
here means `main` uses a TornadoVM API the chosen release lacks: stop, and report which API and
which TornadoVM release would carry it. Do not "fix" it by releasing against `-dev` coordinates;
the `release` profile refuses them anyway.

## 3. Release: one click or step by step

**One click** (`release.yml`): prepares, merges the release PR as soon as it is mergeable, tags
and deploys, without waiting for the PR's CI and without a chance to edit the changelog. Use it
for a routine release when the user asked for the release end to end, `main`'s last `jitllm Build
& Run` is green, and the release needs no hand-written changelog (not a major one). 3.1.0 went
this way: 8 minutes from start to both lines deployed.

```bash
gh workflow run release.yml -R beehive-lab/jitllm \
  -f version=X.Y.Z -f previous_version=<prev> -f tornadovm_release=<tvm>
gh run watch $(gh run list -R beehive-lab/jitllm --workflow release.yml --limit 1 --json databaseId -q '.[0].databaseId') --exit-status
```

Then go to step 5.

**Step by step** (otherwise, and always for a major release): run prepare with
`dry_run=false`. It opens PR `release/X.Y.Z` titled `Release X.Y.Z`. Review its diff: only
`pom.xml` and `spring-ai/pom.xml` (`<revision>`, `tornadovm.release.version`), `CITATION.cff`,
`README.md` (snippets and Quickstart), `spring-ai/README.md` (coordinates), `JitllmCli.java` and a
new `CHANGELOG.md` section should change.

The changelog groups PRs by label, so unlabelled PRs all land under "Other Changes", and it has no
section for breaking changes. The GitHub Release notes are this same section (finalize extracts
it), so for a major release add a `### Breaking changes` list at the top of the version's section,
one line per change with its PR, as a commit on `release/X.Y.Z` before merging (this re-runs the
PR's checks):

```bash
git fetch origin release/X.Y.Z && git worktree add ../jitllm-release origin/release/X.Y.Z -b release-X.Y.Z-local
# edit CHANGELOG.md, then
git commit -am "CHANGELOG: list the breaking changes of X.Y.Z" && git push origin HEAD:release/X.Y.Z
```

## 4. Merge (step by step only)

Wait for `code-quality` and `jitllm Build & Run` to pass. They run on the self-hosted GPU runners,
which are often busy with `main` builds, so queued is normal; check with `gh run list -R
beehive-lab/jitllm --limit 10`. `license/cla` stays pending on bot-created release PRs; previous
release PRs were merged with it pending. `create-release-tag` and `cleanup-branch` belong to
finalize and only turn green *after* the merge, so seeing them pass means someone has already
merged. (`Finalize jitllm Release` and `Deploy to Maven Central` runs also appear after every
ordinary PR merge; they skip themselves and are not a release.) Check `gh pr view <n> --json
state,mergedBy` before merging yourself. Merge only when the rest is green, and only with the
user's go-ahead if they did not ask for the release end to end.

```bash
gh pr merge <n> -R beehive-lab/jitllm --merge
```

Merging triggers finalize, which triggers deploy (1.0.2: finalize about 1 minute, deploy about
7; 2.0.0: finalize 14 minutes, most of it queued for a runner, deploy 8). Merging also cancels the
release PR's own in-flight checks, so a `code-quality` or build job shown as failed after the
merge is usually cancelled (`gh run view <id> --json jobs`). What counts then is what changed since
the last green `main` build: `gh run list -R beehive-lab/jitllm --workflow "jitllm Build & Run"
--branch main --status success --limit 1`.

## 5. Verify

```bash
gh run list -R beehive-lab/jitllm --workflow finalize-release.yml --limit 1
gh run list -R beehive-lab/jitllm --workflow deploy-maven-central.yml --limit 1
git fetch --tags origin && git tag -l "jitllm-vX.Y.Z"
gh release view jitllm-vX.Y.Z -R beehive-lab/jitllm
```

Under `release.yml` the finalize and deploy jobs are part of the "Release jitllm" run, not
separate runs. The release notes must be the version's changelog section, not "See CHANGELOG.md
for details." (up to 3.1.0, finalize never found the section and always fell back to that). If
they fell back, set them from the tag's changelog:

```bash
git show jitllm-vX.Y.Z:CHANGELOG.md | awk -v ver="## [X.Y.Z]" 'index($0, ver) == 1 {f=1; next} f && /^## \[/ {exit} f {print}' > notes.md
gh release edit jitllm-vX.Y.Z -R beehive-lab/jitllm --notes-file notes.md
```

Maven Central takes a while to serve a newly published version (1.0.2: about 14 minutes after the
deploy finished; 2.0.0: under 11 minutes; allow up to an hour). Poll until both lines resolve and
have the right bytecode (Java 21 = major 65 for `-jdk21`, Java 22 = major 66 for `-jdk22plus`):

```bash
.agents/skills/release-jitllm/scripts/wait-for-central.sh X.Y.Z
```

When the tag contains `spring-ai/` (the Spring AI integration, released with jitllm at the same
version), the script also waits for its starter on both lines.

If one line's deploy failed, retry only that line. The other is already published and cannot be
uploaded again:

```bash
gh workflow run deploy-maven-central.yml -R beehive-lab/jitllm -f tag=jitllm-vX.Y.Z -f jdk=jdk22plus
```

## 6. Hand off

Once both artifacts resolve, update the framework integrations to the new version with their
skills (`update-langchain4j-integration`, `update-spring-ai-integration`,
`update-quarkus-langchain4j-integration`, `update-fornax4j-integration`), and update the
integrations' tracking issue (#178) with the new version.

## Report

State the version, the TornadoVM release it depends on, which path was used (one click or step by
step) and the release PR, the tag, the GitHub Release and whether its notes are the changelog
section, the Maven Central coordinates and when they resolved, and anything skipped or retried.
