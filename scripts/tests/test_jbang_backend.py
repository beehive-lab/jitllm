#!/usr/bin/env python3
"""
Class A cover for the backend JitllmCli.java (the JBang entry point) ranks first. No
accelerator, no TornadoVM, no model: JitllmCli is compiled against a stub JitllmApp that
prints the tornado.<backend>.priority properties instead of running inference.

TornadoVM does not fall back from the backend ranked first, so the default must be one
that can run: Metal on Apple silicon, CUDA where libcuda and NVRTC can be found (the
`jitllm` launcher's rule), OpenCL otherwise.

Needs a JDK 22 or newer javac/java on PATH (or JAVA_HOME); skipped otherwise. The cases
that fake libcuda need Linux and a C compiler.

Run with: python3 -m unittest discover -s scripts/tests
"""

import ctypes
import ctypes.util
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

STUB = """
package org.beehive.jitllm;

class JitllmApp {
    static void main(String[] args) {
        for (String b : new String[] {"cuda", "opencl", "metal"}) {
            System.out.println(b + "=" + System.getProperty("tornado." + b + ".priority"));
        }
    }
}
"""


def _jdk_tool(name):
    java_home = os.environ.get("JAVA_HOME")
    if java_home and (Path(java_home) / "bin" / name).exists():
        return str(Path(java_home) / "bin" / name)
    return shutil.which(name)


def _jdk_major(java):
    out = subprocess.run([java, "-version"], capture_output=True, text=True).stderr
    m = re.search(r'version "(\d+)', out)
    return int(m.group(1)) if m else 0


JAVA = _jdk_tool("java")
JAVAC = _jdk_tool("javac")
HAVE_JDK = bool(JAVA and JAVAC and _jdk_major(JAVA) >= 22)
APPLE_SILICON = sys.platform == "darwin" and platform.machine() == "arm64"
LINUX = sys.platform.startswith("linux")
CC = shutil.which("cc")


def _loads(*names):
    for name in names:
        try:
            ctypes.CDLL(name)
            return True
        except OSError:
            pass
    return False


REAL_LIBCUDA = LINUX and _loads("libcuda.so.1", "libcuda.so")


@unittest.skipUnless(HAVE_JDK, "needs a JDK 22+ java and javac")
class JbangBackendTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        root = Path(cls.tmp.name)
        src = root / "src"
        src.mkdir()
        (src / "JitllmApp.java").write_text(STUB)
        cls.classes = root / "classes"
        subprocess.run(
            [JAVAC, "-d", str(cls.classes), str(src / "JitllmApp.java"), str(REPO_ROOT / "JitllmCli.java")],
            check=True,
        )

    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()

    def first(self, *args, env=None, jvm=()):
        """The backend JitllmCli ranks first for these arguments."""
        run_env = dict(os.environ)
        for variable in ("CUDA_PATH", "CUDA_HOME", "CUDA_ROOT"):
            run_env.pop(variable, None)
        run_env.update(env or {})
        out = subprocess.run(
            [JAVA, "--enable-native-access=ALL-UNNAMED", *jvm, "-cp", str(self.classes),
             "org.beehive.jitllm.JitllmCli", *args],
            capture_output=True, text=True, env=run_env, check=True,
        ).stdout
        priorities = dict(line.split("=", 1) for line in out.split())
        return max(priorities, key=lambda b: int(priorities[b]))

    def test_flags_override_the_default(self):
        for backend in ("cuda", "opencl", "metal"):
            with self.subTest(backend=backend):
                self.assertEqual(self.first("--" + backend), backend)

    @unittest.skipUnless(APPLE_SILICON, "Apple silicon only")
    def test_apple_silicon_defaults_to_metal(self):
        self.assertEqual(self.first(), "metal")

    @unittest.skipIf(REAL_LIBCUDA, "needs a machine without libcuda")
    def test_no_libcuda_defaults_to_opencl(self):
        # On Apple silicon, pose as an Intel Mac to reach the CUDA probe.
        jvm = ("-Dos.arch=x86_64",) if APPLE_SILICON else ()
        self.assertEqual(self.first(jvm=jvm), "opencl")

    @unittest.skipUnless(LINUX and CC, "fakes libcuda with a shared library: Linux and cc")
    def test_libcuda_and_nvrtc_default_to_cuda(self):
        with tempfile.TemporaryDirectory() as d:
            lib = self._fake_library(Path(d), "libcuda.so.1")
            toolkit = Path(d) / "cuda" / "lib64"
            toolkit.mkdir(parents=True)
            (toolkit / "libnvrtc.so.13").write_bytes(lib.read_bytes())
            env = {"LD_LIBRARY_PATH": d, "CUDA_HOME": str(Path(d) / "cuda")}
            self.assertEqual(self.first(env=env), "cuda")

    @unittest.skipUnless(LINUX and CC, "fakes libcuda with a shared library: Linux and cc")
    def test_libcuda_without_nvrtc_defaults_to_opencl(self):
        if ctypes.util.find_library("nvrtc") or Path("/usr/local/cuda").exists():
            self.skipTest("NVRTC is installed here")
        with tempfile.TemporaryDirectory() as d:
            self._fake_library(Path(d), "libcuda.so.1")
            self.assertEqual(self.first(env={"LD_LIBRARY_PATH": d}), "opencl")

    @staticmethod
    def _fake_library(directory, name):
        source = directory / "empty.c"
        source.write_text("int jitllm_fake;\n")
        lib = directory / name
        subprocess.run([CC, "-shared", "-fPIC", "-o", str(lib), str(source)], check=True)
        return lib


if __name__ == "__main__":
    unittest.main()
