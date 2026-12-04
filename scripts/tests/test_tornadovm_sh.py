#!/usr/bin/env python3
"""
Class A cover for scripts/tornadovm.sh, which the scripts that start the JVM themselves source to
find TornadoVM the way the launchers do. Linux machines are simulated with a fake `uname` and a
fake `ldconfig` first on PATH, so the tests behave the same everywhere; they run under /bin/bash
when it exists (bash 3.2 on macOS) and always under set -euo pipefail, as the scripts do.

Run with: python3 -m unittest discover -s scripts/tests
"""

import glob
import os
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

from test_launcher_tornadovm import make_java_home, make_sdk, stage

REPO_ROOT = Path(__file__).resolve().parents[2]
BASH = "/bin/bash" if os.path.exists("/bin/bash") else shutil.which("bash")
# A CUDA toolkit on the machine running the tests makes NVRTC findable whatever the fake ldconfig says.
HOST_HAS_NVRTC = bool(glob.glob("/usr/local/cuda*/lib*/libnvrtc.so*") or glob.glob("/usr/lib*/*/libnvrtc.so*"))


class TornadoVMShell(unittest.TestCase):

    def resolve(self, root, libraries=(), system="Linux", env=None):
        """Source the helper and resolve TornadoVM for root; returns (exit code, variables, stderr)."""
        with tempfile.TemporaryDirectory() as bin_dir:
            (Path(bin_dir) / "uname").write_text(f"#!/bin/sh\necho {system}\n")
            listing = "".join(f"\t{name} (libc6,x86-64) => /usr/lib/x86_64-linux-gnu/{name}\n" for name in libraries)
            (Path(bin_dir) / "ldconfig").write_text(f"#!/bin/sh\nprintf '%s' '{listing}'\n")
            for tool in ("uname", "ldconfig"):
                os.chmod(Path(bin_dir) / tool, 0o755)
            script = (f'set -euo pipefail; . "{REPO_ROOT}/scripts/tornadovm.sh"; tornadovm_resolve "{root}"; '
                      'echo "source=$TORNADOVM_SOURCE backend=$TORNADOVM_BACKEND argfile=$TORNADOVM_ARGFILE '
                      'version=$TORNADOVM_VERSION"')
            run_env = {k: v for k, v in os.environ.items()
                       if k not in ("TORNADOVM_HOME", "JITLLM_BACKEND", "CUDA_PATH", "CUDA_HOME", "CUDA_ROOT",
                                    "JAVA_HOME", "TORNADOVM_JAVA_HOME")}
            run_env["PATH"] = bin_dir + os.pathsep + run_env.get("PATH", "")
            run_env.update(env or {})
            r = subprocess.run([BASH, "-c", script], capture_output=True, text=True, env=run_env, timeout=60)
        fields = dict(kv.split("=", 1) for kv in r.stdout.split() if "=" in kv)
        return r.returncode, fields, r.stderr

    def test_a_jdk22plus_staging_on_jdk_21_says_to_rebuild(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            code, _, err = self.resolve(root, ["libOpenCL.so.1"], env={"JAVA_HOME": make_java_home(root, "21.0.10")})
        self.assertNotEqual(0, code)
        self.assertIn("./mvnw clean package", err)
        self.assertIn("JDK 21", err)

    def test_the_jdk_checked_can_be_another_than_java_home(self):
        # native-image.sh runs GRAALVM_HOME and points TORNADOVM_JAVA_HOME at it.
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            code, v, err = self.resolve(root, ["libOpenCL.so.1"], env={
                "JAVA_HOME": make_java_home(root, "21.0.10"),
                "TORNADOVM_JAVA_HOME": make_java_home(root + "/graal", "25.0.2")})
        self.assertEqual(0, code, err)
        self.assertEqual("opencl", v["backend"])

    def test_a_jdk21_staging_on_jdk_21_passes(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root, jdk_suffix="-jdk21")
            code, v, err = self.resolve(root, ["libOpenCL.so.1"], env={"JAVA_HOME": make_java_home(root, "21.0.10")})
        self.assertEqual(0, code, err)
        self.assertEqual("8.2.0-jdk21", v["version"])

    def test_cuda_with_nvrtc_from_the_linker_cache(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            code, v, err = self.resolve(root, ["libcuda.so.1", "libnvrtc.so.12", "libOpenCL.so.1"])
        self.assertEqual(0, code, err)
        self.assertEqual("central", v["source"])
        self.assertEqual("cuda", v["backend"])
        self.assertEqual(str(staged / "cuda.argfile"), v["argfile"])
        self.assertEqual("8.2.0-jdk22plus", v["version"])

    def test_cuda_with_nvrtc_under_cuda_home(self):
        with tempfile.TemporaryDirectory() as root, tempfile.TemporaryDirectory() as cuda:
            stage(root)
            (Path(cuda) / "lib64").mkdir()
            (Path(cuda) / "lib64" / "libnvrtc.so.12").write_text("")
            code, v, err = self.resolve(root, ["libcuda.so.1", "libOpenCL.so.1"], env={"CUDA_HOME": cuda})
        self.assertEqual(0, code, err)
        self.assertEqual("cuda", v["backend"])

    @unittest.skipIf(HOST_HAS_NVRTC, "this machine has a CUDA toolkit, so NVRTC is always found")
    def test_the_driver_without_the_toolkit_runs_opencl(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            code, v, err = self.resolve(root, ["libcuda.so.1", "libOpenCL.so.1"])
        self.assertEqual(0, code, err)
        self.assertEqual("opencl", v["backend"])

    def test_a_late_match_in_a_long_listing_is_found(self):
        # `ldconfig -p | grep -q` under pipefail misses matches when ldconfig dies of SIGPIPE.
        filler = [f"libfiller{i}.so.1" for i in range(3000)]
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            code, v, err = self.resolve(root, ["libOpenCL.so.1"] + filler)
        self.assertEqual(0, code, err)
        self.assertEqual("opencl", v["backend"])

    def test_no_gpu_library_warns_and_uses_the_opencl_argfile(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            code, v, err = self.resolve(root, [])
        self.assertEqual(0, code, err)
        self.assertEqual("opencl", v["backend"])
        self.assertIn("warning", err)
        self.assertIn("JITLLM_BACKEND", err)

    def test_macos_runs_metal_and_jitllm_backend_overrides(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            self.assertEqual("metal", self.resolve(root, [], system="Darwin")[1]["backend"])
            self.assertEqual("opencl", self.resolve(root, [], system="Darwin", env={"JITLLM_BACKEND": "opencl"})[1]["backend"])

    def test_a_staged_copy_next_to_an_sdk_says_the_sdk_is_not_used(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            sdk = make_sdk(root)
            code, v, err = self.resolve(root, [], system="Darwin", env={"TORNADOVM_HOME": sdk})
        self.assertEqual(0, code, err)
        self.assertEqual("central", v["source"])
        self.assertIn(f"not the SDK at TORNADOVM_HOME ({sdk})", err)

    def test_an_sdk_when_nothing_is_staged(self):
        with tempfile.TemporaryDirectory() as root:
            sdk = make_sdk(root)
            code, v, err = self.resolve(root, [], env={"TORNADOVM_HOME": sdk})
        self.assertEqual(0, code, err)
        self.assertEqual("sdk", v["source"])
        self.assertEqual(f"{sdk}/tornado-argfile", v["argfile"])

    def test_neither_is_an_error_that_says_to_build(self):
        with tempfile.TemporaryDirectory() as root:
            code, _, err = self.resolve(root, [])
        self.assertNotEqual(0, code)
        self.assertIn("./mvnw package", err)


if __name__ == "__main__":
    unittest.main()
