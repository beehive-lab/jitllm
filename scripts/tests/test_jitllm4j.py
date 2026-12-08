#!/usr/bin/env python3
"""
Class A cover for how jitllm4j, the single-file Java launcher, finds TornadoVM: the copy
`./mvnw package` stages from Maven Central in target/tornadovm, or an SDK at TORNADOVM_HOME.
The same rules as the Python launcher (test_launcher_tornadovm.py), checked by running the
launcher with --show-command against a temporary build directory: no accelerator, no
TornadoVM, no model. Needs a JDK 25 or newer (JAVA_HOME or java on PATH); skipped without one.

Run with: python3 -m unittest discover -s scripts/tests
"""

import os
import platform
import re
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_launcher_tornadovm import make_java_home, make_sdk, stage

REPO_ROOT = Path(__file__).resolve().parents[2]


def find_java_home():
    """A JDK 25+ home: JAVA_HOME's, else the one of java on PATH."""
    candidates = []
    if os.environ.get("JAVA_HOME"):
        candidates.append(Path(os.environ["JAVA_HOME"]) / "bin" / "java")
    on_path = shutil.which("java")
    if on_path:
        candidates.append(Path(on_path).resolve())
    for java in candidates:
        try:
            out = subprocess.run([str(java), "-XshowSettings:properties", "-version"],
                                 capture_output=True, text=True, timeout=30).stderr
        except (OSError, subprocess.TimeoutExpired):
            continue
        version = re.search(r"java\.specification\.version = (\d+)", out)
        home = re.search(r"java\.home = (.+)", out)
        if version and home and int(version.group(1)) >= 25:
            return home.group(1).strip()
    return None


JAVA_HOME = find_java_home()


@unittest.skipIf(JAVA_HOME is None, "jitllm4j needs JDK 25 or newer")
class Jitllm4jTornadoVM(unittest.TestCase):

    def launch(self, root, *flags, sdk=None, java_home=None):
        env = {k: v for k, v in os.environ.items() if k != "TORNADOVM_HOME"}
        # JAVA_HOME is the JDK the launcher starts; the launcher itself always runs on JAVA_HOME above.
        env.update(JAVA_HOME=java_home or JAVA_HOME, JITLLM_ROOT=str(root))
        if sdk is not None:
            env["TORNADOVM_HOME"] = sdk
        cmd = [str(Path(JAVA_HOME) / "bin" / "java"), "--source", "25", "--enable-native-access=ALL-UNNAMED",
               str(REPO_ROOT / "jitllm4j"), "--model", "stub.gguf", "--show-command", *flags]
        return subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=120)

    def test_an_explicit_backend_starts_from_its_staged_argfile(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            r = self.launch(root, "--gpu", "--opencl")
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn(f"@{staged / 'opencl.argfile'}", r.stdout)
        self.assertIn("from Maven Central", r.stdout)
        self.assertIn("requested via --opencl", r.stdout)
        # One driver per JVM: no other backend to outrank.
        self.assertNotIn(".priority=", r.stdout)

    def test_the_staged_copy_wins_even_with_an_sdk_installed(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            sdk = make_sdk(root)
            r = self.launch(root, "--gpu", "--cuda", sdk=sdk)
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn(f"@{staged / 'cuda.argfile'}", r.stdout)
        # Before builds took TornadoVM from Maven Central by default, that SDK was what ran.
        self.assertIn(f"not the SDK at TORNADOVM_HOME ({sdk})", r.stderr)

    def test_the_sdk_when_asked_for(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            sdk = make_sdk(root)
            r = self.launch(root, "--gpu", "--tornadovm-sdk", sdk=sdk)
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn(f"@{sdk}/tornado-argfile", r.stdout)
        self.assertIn("Detected TornadoVM backend: opencl", r.stdout)

    def test_an_sdk_build_stages_nothing_and_runs_on_the_sdk(self):
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "target").mkdir()
            (Path(root) / "target" / "jitllm-1.0.0-jdk22plus.jar").write_text("")
            sdk = make_sdk(root)
            r = self.launch(root, "--gpu", sdk=sdk)
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn(f"@{sdk}/tornado-argfile", r.stdout)

    def test_with_neither_the_user_is_told_to_build(self):
        with tempfile.TemporaryDirectory() as root:
            r = self.launch(root, "--gpu")
        self.assertEqual(1, r.returncode)
        self.assertIn("./mvnw package", r.stderr)

    def test_a_jdk22plus_staging_on_jdk_21_says_to_rebuild(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            r = self.launch(root, "--gpu", "--opencl", java_home=make_java_home(root, "21.0.10"))
        self.assertEqual(1, r.returncode)
        self.assertIn("./mvnw clean package", r.stderr)
        self.assertIn("JDK 21", r.stderr)

    def test_hip_needs_an_sdk(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            r = self.launch(root, "--gpu", "--hip")
        self.assertEqual(1, r.returncode)
        self.assertIn("--tornadovm-sdk", r.stderr)

    def test_a_cpu_run_needs_no_driver_library(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            r = self.launch(root)
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertRegex(r.stdout, re.escape(f"@{staged}/") + r"(metal|cuda|opencl)\.argfile")

    @unittest.skipUnless(platform.system() == "Darwin", "Metal is the automatic choice on macOS only")
    def test_a_mac_runs_metal(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            r = self.launch(root, "--gpu")
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn(f"@{staged / 'metal.argfile'}", r.stdout)
        self.assertIn("auto-detected: macOS", r.stdout)


if __name__ == "__main__":
    unittest.main()
