#!/usr/bin/env python3
"""
Class A cover for the TornadoVM development-dependency tooling: the shared setup script's
identity and version derivation, the release-version setter's transitions, the POM's
development/release coordinate selection, and the workflows' single-revision propagation.
No accelerator, no TornadoVM build, no network: the script pieces under test are exercised on
fake SDK layouts, and network-facing commands are not called.

Run with: python3 -m unittest discover -s scripts/tests
"""

import json
import os
import re
import shutil
import subprocess
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[2]
DEV = REPO_ROOT / "scripts" / "tornadovm-dev.sh"
SETTER = REPO_ROOT / "scripts" / "set-tornadovm-release.sh"
SHA = "65f06c5d162c36022f9d5724dd38b9784d85cfcc"


def run(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, **kw)


class RecipeIdentity(unittest.TestCase):
    def test_recipe_is_stable_and_content_based(self):
        a = run([str(DEV), "recipe"]).stdout.strip()
        b = run([str(DEV), "recipe"]).stdout.strip()
        self.assertRegex(a, r"^[0-9a-f]{12}$")
        self.assertEqual(a, b)
        # A different script text is a different recipe: copy it with one extra comment line.
        with tempfile.TemporaryDirectory() as d:
            copy = Path(d) / "tornadovm-dev.sh"
            copy.write_text(DEV.read_text() + "\n# recipe change\n")
            copy.chmod(0o755)
            c = run([str(copy), "recipe"]).stdout.strip()
        self.assertNotEqual(a, c)


class SetupArgumentValidation(unittest.TestCase):
    def test_rejects_a_short_revision(self):
        r = run([str(DEV), "setup", "--ref", "65f06c5d1", "--backend", "cuda", "--root", tempfile.mkdtemp()])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("40-hex", r.stderr)

    def test_rejects_an_unsupported_jdk(self):
        r = run([str(DEV), "setup", "--ref", SHA, "--jdk", "17", "--backend", "cuda", "--root", tempfile.mkdtemp()])
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("--jdk must be 21 or 25", r.stderr)


class ArtifactVersionDerivation(unittest.TestCase):
    """The version comes from what the build produced: the dist name and the jar must agree."""

    def _fake_sdk(self, root, version, backend, jar_version=None):
        sdk = root / "TornadoVM" / "dist" / f"tornadovm-{version}-{backend}-linux-amd64" / f"tornadovm-{version}-{backend}"
        (sdk / "share" / "java" / "tornado").mkdir(parents=True)
        (sdk / "share" / "java" / "tornado" / f"tornado-api-{jar_version or version}.jar").write_bytes(b"jar")
        return sdk

    def test_dist_name_and_jar_agree(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._fake_sdk(root, "6.1.1-jdk21-dev", "cuda")
            r = run(["bash", "-c", f"""
                set -e
                sdk_dir_of() {{ find "$1/TornadoVM/dist" -maxdepth 3 -type d -name "tornadovm-*-$BACKEND" | head -n 1; }}
                {self._function_source('artifact_version_of')}
                die() {{ echo "$@" >&2; exit 1; }}
                BACKEND=cuda
                artifact_version_of "$(sdk_dir_of {root})"
            """])
            self.assertEqual(r.returncode, 0, r.stderr)
            self.assertEqual(r.stdout.strip(), "6.1.1-jdk21-dev")

    def test_a_jar_from_another_version_is_refused(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            self._fake_sdk(root, "6.1.1-jdk21-dev", "cuda", jar_version="6.1.0-jdk21")
            r = run(["bash", "-c", f"""
                set -e
                sdk_dir_of() {{ find "$1/TornadoVM/dist" -maxdepth 3 -type d -name "tornadovm-*-$BACKEND" | head -n 1; }}
                {self._function_source('artifact_version_of')}
                die() {{ echo "$@" >&2; exit 1; }}
                BACKEND=cuda
                artifact_version_of "$(sdk_dir_of {root})"
            """])
            self.assertNotEqual(r.returncode, 0)
            self.assertIn("but the jar is", r.stderr)

    def test_jdk22plus_line_expects_the_jdk22plus_suffix(self):
        src = DEV.read_text()
        self.assertIn('if [ "$JDK" = 21 ]; then echo "-jdk21-dev"; else echo "-jdk22plus-dev"; fi', src)
        # And the build itself takes TornadoVM's jdk22plus make target for JDK 22+.
        self.assertIn('if [ "$JDK" = 21 ]; then make BACKEND=$BACKEND; else make jdk22plus BACKEND=$BACKEND; fi', src)
        # No bare mvn install repair path: a damaged repository is rebuilt through make.
        self.assertNotRegex(src, r"mvn -q .*install")

    @staticmethod
    def _function_source(name):
        """The text of one function from the script, so it can be tested in isolation."""
        src = DEV.read_text()
        m = re.search(rf"^{name}\(\) \{{.*?^\}}", src, re.S | re.M)
        assert m, name
        return m.group(0)


class ReleaseVersionSetter(unittest.TestCase):
    def _pom_with(self, release_line):
        return f"""<project><properties>
        <tornadovm.base.version>6.1.1</tornadovm.base.version>
        {release_line}
        <tornadovm.dev.qualifier>-dev</tornadovm.dev.qualifier>
        </properties></project>"""

    def _apply(self, pom_text, version, spring_ai_pom_text=None):
        with tempfile.TemporaryDirectory() as d:
            repo = Path(d)
            (repo / "scripts").mkdir()
            shutil.copy(SETTER, repo / "scripts" / "set-tornadovm-release.sh")
            (repo / "pom.xml").write_text(pom_text)
            if spring_ai_pom_text is not None:
                (repo / "spring-ai").mkdir()
                (repo / "spring-ai" / "pom.xml").write_text(spring_ai_pom_text)
            r = run([str(repo / "scripts" / "set-tornadovm-release.sh"), version])
            if spring_ai_pom_text is not None:
                return r, (repo / "pom.xml").read_text(), (repo / "spring-ai" / "pom.xml").read_text()
            return r, (repo / "pom.xml").read_text()

    def test_sets_the_spring_ai_build_to_the_same_release(self):
        # spring-ai/ is a Maven build of its own, released with jitllm against the same TornadoVM.
        r, pom, spring_ai_pom = self._apply(
            self._pom_with("<tornadovm.release.version>6.1.0</tornadovm.release.version>"),
            "6.2.0",
            "<project><properties><tornadovm.release.version>6.1.0</tornadovm.release.version>"
            "</properties></project>")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("<tornadovm.release.version>6.2.0</tornadovm.release.version>", pom)
        self.assertIn("<tornadovm.release.version>6.2.0</tornadovm.release.version>", spring_ai_pom)

    def test_rejects_a_spring_ai_build_without_the_property(self):
        r, _, _ = self._apply(
            self._pom_with("<tornadovm.release.version/>"), "6.2.0", "<project></project>")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("spring-ai/pom.xml has no tornadovm.release.version", r.stderr)

    def test_sets_an_empty_release_property(self):
        r, pom = self._apply(self._pom_with("<tornadovm.release.version/>"), "6.2.0")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("<tornadovm.release.version>6.2.0</tornadovm.release.version>", pom)
        # The development line is untouched: base version and -dev qualifier stay.
        self.assertIn("<tornadovm.base.version>6.1.1</tornadovm.base.version>", pom)
        self.assertIn("<tornadovm.dev.qualifier>-dev</tornadovm.dev.qualifier>", pom)

    def test_replaces_a_previous_release_and_works_when_base_matches(self):
        # Development base 6.1.1 and release 6.1.1: the two are distinct properties, so the
        # transition is a change even though the numbers are equal.
        r, pom = self._apply(self._pom_with("<tornadovm.release.version>6.1.0</tornadovm.release.version>"), "6.1.1")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("<tornadovm.release.version>6.1.1</tornadovm.release.version>", pom)
        self.assertNotIn("6.1.0", pom)

    def test_rejects_a_malformed_version(self):
        r, pom = self._apply(self._pom_with("<tornadovm.release.version/>"), "6.2")
        self.assertNotEqual(r.returncode, 0)
        self.assertIn("<tornadovm.release.version/>", pom)


class PomCoordinateSelection(unittest.TestCase):
    """The POM's own structure: builds take TornadoVM from Maven Central unless -Dtornadovm.sdk
    asks for the SDK at TORNADOVM_HOME, the JDK profiles select the artifact and TornadoVM lines,
    and a release depends on a published release."""

    CENTRAL_DEPS = ["tornado-api", "tornado-cublas", "tornado-cudnn", "tornado-drivers-common",
                    "tornado-drivers-cuda", "tornado-drivers-metal", "tornado-drivers-opencl",
                    "tornado-mlx", "tornado-nccl", "tornado-runtime"]

    def setUp(self):
        self.tree = ET.parse(REPO_ROOT / "pom.xml")
        self.ns = {"m": "http://maven.apache.org/POM/4.0.0"}

    def _profile(self, pid):
        for p in self.tree.getroot().findall("m:profiles/m:profile", self.ns):
            if p.find("m:id", self.ns).text == pid:
                return p
        raise AssertionError(pid)

    def _profile_ids(self):
        return [p.find("m:id", self.ns).text for p in self.tree.getroot().findall("m:profiles/m:profile", self.ns)]

    def _prop(self, parent, name):
        e = parent.find(f"m:properties/m:{name}", self.ns)
        return None if e is None else (e.text or "")

    def _activation_property(self, profile):
        e = profile.find("m:activation/m:property/m:name", self.ns)
        return None if e is None else e.text

    def _tornado_deps(self, parent):
        return [d for d in parent.findall("m:dependencies/m:dependency", self.ns)
                if d.find("m:artifactId", self.ns).text.startswith("tornado-")]

    def test_maven_central_is_the_default_and_the_sdk_is_opt_in(self):
        root = self.tree.getroot()
        self.assertEqual(self._tornado_deps(root), [], "TornadoVM is declared by the source profiles only")
        central, sdk = self._profile("tornadovm-central"), self._profile("tornadovm-sdk")
        # Property activation, not activeByDefault: -Pnccl or -Paccel-tests must not switch it off.
        self.assertEqual(self._activation_property(central), "!tornadovm.sdk")
        self.assertEqual(self._activation_property(sdk), "tornadovm.sdk")
        self.assertIsNone(central.find("m:activation/m:activeByDefault", self.ns))
        self.assertEqual(self._prop(central, "tornadovm.source"), "central")
        self.assertEqual(self._prop(sdk, "tornadovm.source"), "sdk")
        # Without the SDK, nothing is on javac's module path and the SDK check is off.
        self.assertEqual(self._prop(root, "tornadovm.add.modules"), "")
        self.assertEqual(self._prop(root, "tornadovm.sdk.check.skip"), "true")
        self.assertEqual(self._prop(sdk, "tornadovm.sdk.check.skip"), "false")
        self.assertEqual(self._prop(sdk, "tornadovm.module.path"), "${tornadovm.sdk.modules}")
        self.assertEqual(self._prop(root, "tornadovm.sdk.modules"), "${env.TORNADOVM_HOME}/share/java/tornado")
        for gone in ("tornadovm.base.version", "tornadovm.dev.qualifier"):
            self.assertIsNone(self._prop(root, gone), gone)
        text = (REPO_ROOT / "pom.xml").read_text()
        self.assertIn("<arg>--module-path=${tornadovm.module.path}</arg>", text)
        self.assertIn("require-tornadovm-sdk", text)
        self.assertNotIn("ide", self._profile_ids())

    def test_central_profile_depends_on_the_published_release_and_stages_it(self):
        central = self._profile("tornadovm-central")
        self.assertEqual(self._prop(self.tree.getroot(), "tornadovm.version"), "${tornadovm.release.version}${tornadovm.jdk.suffix}")
        deps = self._tornado_deps(central)
        self.assertEqual(sorted(d.find("m:artifactId", self.ns).text for d in deps), self.CENTRAL_DEPS)
        for d in deps:
            self.assertEqual(d.find("m:version", self.ns).text, "${tornadovm.version}")
            self.assertEqual(d.find("m:scope", self.ns).text, "provided")
        text = ET.tostring(central, encoding="unicode")
        for execution in ("stage-tornadovm-common", "stage-tornadovm-metal", "stage-tornadovm-cuda",
                          "stage-tornadovm-opencl", "stage-tornadovm-argfiles"):
            self.assertIn(execution, text)
        for backend in ("metal", "cuda", "opencl"):
            self.assertTrue((REPO_ROOT / "src" / "main" / "tornadovm" / f"{backend}.argfile").is_file(), backend)

    def test_release_profile_refuses_the_sdk(self):
        rel = self._profile("release")
        self.assertEqual(self._tornado_deps(rel), [], "a release uses tornadovm-central's dependencies")
        text = ET.tostring(rel, encoding="unicode")
        self.assertIn("enforce-release-tornadovm", text)
        self.assertIn("tornadovm.source", text)
        self.assertIn("tornadovm.release.version", text)
        self.assertIn("-jdk(21|22plus)", text)

    def test_jdk_profiles_select_the_lines(self):
        for pid, suffix, floor in (("jdk21", "-jdk21", "21"), ("jdk22plus", "-jdk22plus", "22")):
            prof = self._profile(pid)
            self.assertEqual(self._prop(prof, "jdk.version.suffix"), suffix)
            self.assertEqual(self._prop(prof, "tornadovm.jdk.suffix"), suffix)
            self.assertEqual(self._prop(prof, "tornadovm.sdk.jdk.floor"), floor)
        # TornadoVM's JDK 21 line is preview class files: its argument files enable them.
        self.assertEqual(self._prop(self._profile("jdk21"), "tornadovm.preview.flag"), "--enable-preview")
        # Either unset or a published release (the bump workflow sets it): never a -dev version.
        self.assertRegex(self._prop(self.tree.getroot(), "tornadovm.release.version"), r"^(\d+\.\d+\.\d+)?$")

    def test_no_snapshot_or_range_coordinates(self):
        text = (REPO_ROOT / "pom.xml").read_text()
        self.assertNotIn("SNAPSHOT", text)
        self.assertNotIn("LATEST", text)
        # Version ranges: a dependency version starting with "[" or "(" (the enforcer's JDK range is not a dependency).
        self.assertNotRegex(text, r"<artifactId>tornado-[a-z]+</artifactId>\s*<version>[\[(]")


class WorkflowRevisionPropagation(unittest.TestCase):
    """One resolved TornadoVM commit per workflow run, passed to every use of the action."""

    def _load(self, name):
        return yaml.safe_load((REPO_ROOT / ".github" / "workflows" / name).read_text())

    def test_no_hardcoded_commit_in_the_action_or_workflows(self):
        for path in [REPO_ROOT / ".github" / "actions" / "setup-tornadovm" / "action.yml"] + list(
            (REPO_ROOT / ".github" / "workflows").glob("*.yml")
        ):
            self.assertNotRegex(path.read_text(), r"\b[0-9a-f]{40}\b", f"{path.name} hardcodes a commit")

    def test_action_requires_the_revision(self):
        action = yaml.safe_load((REPO_ROOT / ".github" / "actions" / "setup-tornadovm" / "action.yml").read_text())
        self.assertTrue(action["inputs"]["ref"]["required"])
        self.assertEqual(action["inputs"]["backend"]["required"], True)
        self.assertIn("jdk", action["inputs"])
        self.assertIn("scripts/tornadovm-dev.sh setup --ref", yaml.dump(action))
        # CI consumes the result file of the installation it prepared, never the shared
        # `current` pointer, which another run could move after the lock is released.
        self.assertIn("--result", yaml.dump(action))
        self.assertNotIn("current/provenance.json", yaml.dump(action))
        self.assertIn("install_dir", action["outputs"])

    def test_build_and_run_resolves_once_and_passes_it_to_every_sdk_job(self):
        wf = self._load("build-and-run.yml")
        jobs = wf["jobs"]
        self.assertIn("resolve-tornadovm", jobs)
        expected = "${{ needs.resolve-tornadovm.outputs.sha }}"
        for name, job in jobs.items():
            if name == "resolve-tornadovm":
                continue
            uses_action = [s for s in job.get("steps", []) if s.get("uses") == "./.github/actions/setup-tornadovm"]
            needs = job.get("needs", [])
            needs = [needs] if isinstance(needs, str) else needs
            if uses_action:
                self.assertIn("resolve-tornadovm", needs, f"{name} does not depend on resolve-tornadovm")
            for step in uses_action:
                self.assertEqual(step["with"]["ref"], expected, f"{name} passes a different revision")
                self.assertNotIn("env", step, f"{name} still sets TORNADO_ROOT by hand")
            # The builds and the model runs take TornadoVM from Maven Central: no revision to pass.
            if job.get("uses", "").endswith(("standalone-inference.yml", "build-maven-central.yml")):
                self.assertNotIn("tornadovm_ref", job.get("with", {}), f"{name} passes a TornadoVM revision")

    def test_reusable_workflows_take_tornadovm_from_maven_central(self):
        for name in ("standalone-inference.yml", "build-maven-central.yml"):
            wf = self._load(name)
            on = wf[True] if True in wf else wf["on"]
            self.assertNotIn("tornadovm_ref", on["workflow_call"]["inputs"], name)
            for job_name, job in wf["jobs"].items():
                steps = job["steps"]
                self.assertFalse(
                    [s for s in steps if s.get("uses") == "./.github/actions/setup-tornadovm"],
                    f"{name}:{job_name} sets up a TornadoVM SDK")
                # Empty, whatever the runner's own environment exports: the build then stages
                # TornadoVM from Maven Central and the launcher runs that copy.
                self.assertEqual(job["env"]["TORNADOVM_HOME"], "", f"{name}:{job_name}")
                self.assertEqual(job["env"]["MAVEN_ARGS"], "", f"{name}:{job_name}")

    def test_reproduction_input_exists(self):
        wf = self._load("build-and-run.yml")
        on = wf[True] if True in wf else wf["on"]
        self.assertIn("tornadovm_ref", on["workflow_dispatch"]["inputs"])

    def test_development_builds_take_tornadovm_from_the_sdk(self):
        # setup-tornadovm exports TORNADOVM_HOME, and that is all a jitllm build needs.
        for name in ("build-and-run.yml", "standalone-inference.yml"):
            text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
            self.assertNotIn("update tornadovm.base.version", text, name)
            self.assertNotIn("-Dtornadovm.version", text, name)
            self.assertNotIn("-Dmaven.repo.local", text, name)

    def test_release_workflows_verify_against_an_empty_repository(self):
        for name in ("prepare-release.yml", "bump-tornadovm-version.yml", "deploy-maven-central.yml"):
            text = (REPO_ROOT / ".github" / "workflows" / name).read_text()
            self.assertIn("-P release", text, name)
            self.assertIn('-Dmaven.repo.local="$(mktemp -d)"', text, name)
        self.assertIn("set-tornadovm-release.sh", (REPO_ROOT / ".github" / "workflows" / "prepare-release.yml").read_text())



def fake_install(root, backend, jdk, sha, recipe, version, java_major=None, jars=("tornado-api", "tornado-runtime", "tornado-drivers-cuda"), repo_jars=None, corrupt=()):
    """A prepared installation as setup would leave it: SDK jars, a repository holding the same
    bytes (or missing/different ones, for the failure cases), and a provenance file."""
    d = root / f"{backend}-jdk{jdk}" / f"{sha}-r{recipe}"
    sdk = d / "TornadoVM" / "dist" / f"tornadovm-{version}-{backend}-linux-amd64" / f"tornadovm-{version}-{backend}"
    (sdk / "share" / "java" / "tornado").mkdir(parents=True)
    (sdk / "bin").mkdir()
    repo = d / "m2" / "io" / "github" / "beehive-lab"
    for j in jars:
        content = f"{j}-{version}-{sha}".encode()
        (sdk / "share" / "java" / "tornado" / f"{j}-{version}.jar").write_bytes(content)
        if repo_jars is None or j in repo_jars:
            (repo / j / version).mkdir(parents=True, exist_ok=True)
            (repo / j / version / f"{j}-{version}.jar").write_bytes(content if j not in corrupt else b"other")
    prov = {"ref": sha, "artifact_version": version, "backend": backend, "jdk": str(jdk), "java_major": str(java_major or jdk),
            "java": f"openjdk version \"{java_major or jdk}\"", "recipe": recipe, "install_dir": str(d), "sdk_dir": str(sdk),
            "maven_repo_local": str(d / "m2"), "built_at": "2026-09-21T00:00:00Z", "host": "test"}
    (d / "provenance.json").write_text(json.dumps(prov))
    return d


class BuildUsesTheInstallationsSdk(unittest.TestCase):
    """build runs ./mvnw with TORNADOVM_HOME set to the installation's SDK, on its JDK line."""

    SHA = "a" * 40

    def _build_dry(self, install, env_extra=None):
        env = {**os.environ, **(env_extra or {})}
        return run([str(DEV), "build", "--install", str(install), "--dry-run"], env=env)

    def test_builds_against_the_recorded_sdk(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            major = run(["java", "-version"]).stderr.split('"')[1].split(".")[0]
            d = fake_install(root, "cuda", major, self.SHA, "r1", f"6.2.0-jdk{'21' if major == '21' else '22plus'}-dev")
            r = self._build_dry(d)
            self.assertEqual(r.returncode, 0, r.stderr)
            sdk = json.loads((d / "provenance.json").read_text())["sdk_dir"]
            self.assertIn(f"TORNADOVM_HOME={sdk} ./mvnw", r.stdout)
            self.assertNotIn("-Dtornadovm.version", r.stdout)
            self.assertNotIn("-Dmaven.repo.local", r.stdout)

    def test_the_installations_jdk_line_must_match_the_running_java(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            major = run(["java", "-version"]).stderr.split('"')[1].split(".")[0]
            other = "25" if major == "21" else "21"
            d = fake_install(root, "cuda", other, self.SHA, "r1", f"6.1.1-jdk{'22plus' if other == '25' else '21'}-dev")
            r = self._build_dry(d)
            self.assertNotEqual(r.returncode, 0)
            self.assertIn(f"built for JDK {other}", r.stderr)


class ConcurrentInstallationsDoNotMix(unittest.TestCase):
    """Two revisions prepared on one line: a command bound to one installation reads that
    installation's version, SDK and repository even while `current` is moved to the other."""

    def test_bound_commands_ignore_a_moving_current_pointer(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            major = run(["java", "-version"]).stderr.split('"')[1].split(".")[0]
            suffix = "21" if major == "21" else "22plus"
            a = fake_install(root, "cuda", major, "a" * 40, "r1", f"6.1.1-jdk{suffix}-dev")
            b = fake_install(root, "cuda", major, "b" * 40, "r1", f"6.2.0-jdk{suffix}-dev")
            line = root / f"cuda-jdk{major}"
            for current, bound in ((a, b), (b, a)):
                (line / "current").unlink(missing_ok=True)
                (line / "current").symlink_to(current.name)
                # Bound to the OTHER installation: every field must come from it, not from current.
                r = run([str(DEV), "build", "--install", str(bound), "--dry-run"])
                self.assertEqual(r.returncode, 0, r.stderr)
                bound_prov = json.loads((bound / "provenance.json").read_text())
                self.assertIn(f"TORNADOVM_HOME={bound_prov['sdk_dir']} ", r.stdout)
                self.assertNotIn(json.loads((current / "provenance.json").read_text())["sdk_dir"], r.stdout)
                e = run([str(DEV), "env", "--install", str(bound)])
                self.assertIn(bound_prov["sdk_dir"], e.stdout)
                self.assertNotIn(json.loads((current / "provenance.json").read_text())["sdk_dir"], e.stdout)
            # Unbound commands resolve current once, to an immutable directory.
            (line / "current").unlink(); (line / "current").symlink_to(a.name)
            e = run([str(DEV), "env", "--backend", "cuda", "--jdk", major, "--root", str(root)])
            self.assertIn(str(a), e.stdout)
            self.assertNotIn("current", e.stdout)

    def test_setup_never_prunes_and_prune_is_explicit(self):
        src = DEV.read_text()
        self.assertNotIn("xargs -r rm -rf", src)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            major = run(["java", "-version"]).stderr.split('"')[1].split(".")[0]
            a = fake_install(root, "cuda", major, "a" * 40, "r1", "6.1.1-jdk21-dev")
            b = fake_install(root, "cuda", major, "b" * 40, "r1", "6.1.1-jdk21-dev")
            line = root / f"cuda-jdk{major}"
            (line / "current").symlink_to(a.name)
            r = run([str(DEV), "prune", "--backend", "cuda", "--jdk", major, "--root", str(root)])
            self.assertIn("would remove", r.stdout)
            self.assertTrue(b.exists())
            r = run([str(DEV), "prune", "--backend", "cuda", "--jdk", major, "--root", str(root), "--yes"])
            self.assertFalse(b.exists())
            self.assertTrue(a.exists())


if __name__ == "__main__":
    unittest.main()
