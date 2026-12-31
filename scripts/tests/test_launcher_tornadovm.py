#!/usr/bin/env python3
"""
Class A cover for how the launcher finds TornadoVM: the copy `./mvnw package` stages from Maven
Central in target/tornadovm, or an SDK at TORNADOVM_HOME. No accelerator, no TornadoVM, no
model: a temporary directory stands in for the build output, and the vendor-library probe is
replaced, so the tests behave the same on every machine.

Run with: python3 -m unittest discover -s scripts/tests
"""

import io
import os
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

from test_launcher_flags import launcher

Backend = launcher.Backend


def stage(root, backends=("metal", "cuda", "opencl"), version="8.2.0", jdk_suffix="-jdk22plus"):
    """What the tornadovm-central build profile leaves in target/: argfiles, properties, a jar."""
    staged = Path(root) / "target" / "tornadovm"
    staged.mkdir(parents=True)
    for backend in backends:
        (staged / f"{backend}.argfile").write_text(f"--module-path {staged}/common:{staged}/{backend}\n")
    (staged / "tornadovm.properties").write_text(
        f"tornadovm.version={version}\n"
        f"tornadovm.artifact.version={version}{jdk_suffix}\n"
        f"tornadovm.jdk.suffix={jdk_suffix}\n"
        f"tornadovm.backends={','.join(backends)}\n")
    (Path(root) / "target" / "jitllm-1.0.0-jdk22plus.jar").write_text("")
    return staged


def make_java_home(root, version):
    """A JDK home as far as the launchers look: its release file."""
    home = Path(root) / f"jdk-{version}"
    home.mkdir(parents=True)
    (home / "release").write_text(f'IMPLEMENTOR="Test"\nJAVA_VERSION="{version}"\n')
    return str(home)


def make_sdk(root):
    sdk = Path(root) / "sdk"
    (sdk / "etc").mkdir(parents=True)
    (sdk / "etc" / "tornado.backend").write_text("tornado.backends=opencl-backend\n")
    (sdk / "tornado-argfile").write_text("")
    return str(sdk)


def runner_for(root, sdk=None):
    runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
    runner.java_home, runner.llama_root, runner.tornado_sdk = "/stub/java", str(root), sdk
    runner.tornadovm_source = launcher.SOURCE_CENTRAL
    return runner


def exits(test, call):
    """Run call, expect exit status 1, and return what it printed."""
    out = io.StringIO()
    with test.assertRaises(SystemExit) as failure, redirect_stdout(out), redirect_stderr(out):
        call()
    test.assertEqual(1, failure.exception.code)
    return out.getvalue()


class TornadoVMSource(unittest.TestCase):

    def test_the_staged_copy_wins_even_with_an_sdk_installed(self):
        # SDKMAN exports TORNADOVM_HOME for everyone who ever installed TornadoVM, so its being
        # set says nothing about how this jar was built.
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            runner = runner_for(root, sdk=make_sdk(root))
            self.assertEqual(launcher.SOURCE_CENTRAL, runner.select_tornadovm_source(False))

    def test_an_sdk_build_stages_nothing_and_runs_on_the_sdk(self):
        with tempfile.TemporaryDirectory() as root:
            runner = runner_for(root, sdk=make_sdk(root))
            self.assertEqual(launcher.SOURCE_SDK, runner.select_tornadovm_source(False))

    def test_the_sdk_can_be_forced(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            runner = runner_for(root, sdk=make_sdk(root))
            self.assertEqual(launcher.SOURCE_SDK, runner.select_tornadovm_source(True))

    def test_forcing_the_sdk_without_one_is_refused(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            message = exits(self, lambda: runner_for(root).select_tornadovm_source(True))
            self.assertIn("TORNADOVM_HOME", message)

    def test_with_neither_the_user_is_told_to_build(self):
        with tempfile.TemporaryDirectory() as root:
            message = exits(self, lambda: runner_for(root).select_tornadovm_source(False))
            self.assertIn("./mvnw package", message)
            self.assertIn("TORNADOVM_HOME", message)

    def test_version_and_description_come_from_the_staged_properties(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root, version="8.2.0")
            runner = runner_for(root)
            runner.select_tornadovm_source(False)
            self.assertEqual((8, 2, 0), runner.tornadovm_version())
            self.assertIn("8.2.0-jdk22plus from Maven Central", runner.describe_tornadovm())


class StagedJdkLine(unittest.TestCase):
    """The staged TornadoVM is one JDK line: refused, with the fix, on a JDK that cannot read it."""

    def test_the_rule(self):
        self.assertIsNone(launcher.staged_jdk_mismatch("-jdk22plus", 22))
        self.assertIsNone(launcher.staged_jdk_mismatch("-jdk22plus", 25))
        self.assertIsNone(launcher.staged_jdk_mismatch("-jdk21", 21))
        self.assertIn("JDK 22 and newer", launcher.staged_jdk_mismatch("-jdk22plus", 21))
        # The JDK 21 line is preview class files, pinned to JDK 21.
        self.assertIn("JDK 21", launcher.staged_jdk_mismatch("-jdk21", 25))
        # Unknown JDK or an older staging without the suffix: not refused.
        self.assertIsNone(launcher.staged_jdk_mismatch("-jdk21", None))
        self.assertIsNone(launcher.staged_jdk_mismatch("", 21))

    def test_java_major_reads_the_release_file(self):
        with tempfile.TemporaryDirectory() as root:
            self.assertEqual(21, launcher.java_major(make_java_home(root, "21.0.10")))
            self.assertEqual(25, launcher.java_major(make_java_home(root, "25")))
            self.assertIsNone(launcher.java_major(root))

    def test_a_jdk22plus_staging_on_jdk_21_says_to_rebuild(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            runner = runner_for(root)
            runner.java_home = make_java_home(root, "21.0.10")
            message = exits(self, runner.check_staged_jdk)
        self.assertIn("./mvnw clean package", message)
        self.assertIn("JDK 21", message)

    def test_a_matching_jdk_passes(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root, jdk_suffix="-jdk21")
            runner = runner_for(root)
            runner.java_home = make_java_home(root, "21.0.10")
            runner.check_staged_jdk()


class MachineBackends(unittest.TestCase):

    def detect(self, system, present):
        return launcher.LlamaRunner.detect_machine_backends(system, lambda b: b in present)

    def test_macos_runs_metal_only(self):
        # Apple's OpenCL is present on every Mac; it must not be picked ahead of Metal.
        self.assertEqual([Backend.METAL], self.detect("Darwin", {Backend.OPENCL}))

    def test_elsewhere_cuda_before_opencl_where_their_libraries_are(self):
        self.assertEqual([Backend.CUDA, Backend.OPENCL], self.detect("Linux", {Backend.OPENCL, Backend.CUDA}))
        self.assertEqual([Backend.OPENCL], self.detect("Linux", {Backend.OPENCL}))
        self.assertEqual([Backend.CUDA], self.detect("Windows", {Backend.CUDA}))
        self.assertEqual([], self.detect("Linux", set()))


class Nvrtc(unittest.TestCase):
    """TornadoVM's CUDA driver compiles its kernels with NVRTC, from the CUDA toolkit rather than
    the driver: CUDA is only picked automatically where both can be found."""

    def patched(self, vendor, nvrtc):
        saved = launcher.vendor_library_present, launcher.nvrtc_present
        launcher.vendor_library_present = lambda b: b in vendor
        launcher.nvrtc_present = lambda *a, **k: nvrtc
        self.addCleanup(lambda: (setattr(launcher, "vendor_library_present", saved[0]),
                                 setattr(launcher, "nvrtc_present", saved[1])))

    def test_found_under_a_cuda_root_where_the_cuda_driver_looks(self):
        for sub, name in (("lib64", "libnvrtc.so.12"), ("lib/x86_64-linux-gnu", "libnvrtc.so"),
                          ("bin", "nvrtc64_120_0.dll")):
            with self.subTest(sub=sub), tempfile.TemporaryDirectory() as root:
                (Path(root) / sub).mkdir(parents=True)
                (Path(root) / sub / name).write_text("")
                self.assertTrue(launcher.nvrtc_present({"CUDA_HOME": root}, search_system=False))
        with tempfile.TemporaryDirectory() as root:
            (Path(root) / "lib64").mkdir()
            self.assertFalse(launcher.nvrtc_present({"CUDA_PATH": root}, search_system=False))
            self.assertFalse(launcher.nvrtc_present({}, search_system=False))

    def test_cuda_needs_the_driver_library_and_nvrtc(self):
        self.patched({Backend.CUDA, Backend.OPENCL}, nvrtc=True)
        self.assertTrue(launcher.backend_available(Backend.CUDA))
        self.patched({Backend.CUDA, Backend.OPENCL}, nvrtc=False)
        self.assertFalse(launcher.backend_available(Backend.CUDA))
        self.assertTrue(launcher.backend_available(Backend.OPENCL), "OpenCL needs no NVRTC")

    def test_without_the_toolkit_the_driver_machine_runs_opencl_and_says_why(self):
        self.patched({Backend.CUDA, Backend.OPENCL}, nvrtc=False)
        saved = launcher.platform.system
        launcher.platform.system = lambda: "Linux"
        self.addCleanup(lambda: setattr(launcher.platform, "system", saved))
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            backend, reason = runner_for(root).select_staged_backend(None, True)
        self.assertEqual(Backend.OPENCL, backend)
        self.assertIn("NVRTC", reason)


class StagedBackendSelection(unittest.TestCase):

    def select(self, override=None, use_gpu=True, machine=(), backends=("metal", "cuda", "opencl")):
        with tempfile.TemporaryDirectory() as root:
            stage(root, backends)
            return runner_for(root).select_staged_backend(override, use_gpu, list(machine))

    def test_the_first_backend_the_machine_supports(self):
        backend, reason = self.select(machine=[Backend.CUDA, Backend.OPENCL])
        self.assertEqual(Backend.CUDA, backend)
        self.assertIn("auto-detected", reason)
        self.assertEqual(Backend.METAL, self.select(machine=[Backend.METAL])[0])

    def test_an_explicit_backend_flag_wins(self):
        backend, reason = self.select(Backend.OPENCL, machine=[Backend.CUDA, Backend.OPENCL])
        self.assertEqual(Backend.OPENCL, backend)
        self.assertIn("--opencl", reason)

    def test_hip_needs_an_sdk(self):
        message = exits(self, lambda: self.select(Backend.HIP, machine=[Backend.CUDA]))
        self.assertIn("SDK", message)
        self.assertIn("--tornadovm-sdk", message)

    def test_a_backend_that_was_not_staged_is_refused(self):
        message = exits(self, lambda: self.select(Backend.CUDA, backends=("metal",)))
        self.assertIn("./mvnw package", message)

    def test_a_gpu_run_without_any_driver_library_is_refused(self):
        message = exits(self, lambda: self.select(use_gpu=True, machine=[]))
        self.assertIn("libcuda", message)
        self.assertIn("--cuda", message)

    def test_a_cpu_run_needs_no_driver_library(self):
        # The CPU path never starts a TornadoVM driver, so any staged argument file will do.
        backend, _ = self.select(use_gpu=False, machine=[])
        self.assertIn(backend, (Backend.METAL, Backend.CUDA, Backend.OPENCL))


class StagedCommand(unittest.TestCase):

    def command(self, backend, *flags, version="8.2.0", tool_options=None):
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", "--gpu", *flags])
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root, backends=("metal", "cuda", "opencl", "hip"), version=version)
            runner = runner_for(root)
            runner.select_tornadovm_source(False)
            args.backend, args.installed_backends = backend, [backend]
            saved = os.environ.pop("JAVA_TOOL_OPTIONS", None)
            if tool_options is not None:
                os.environ["JAVA_TOOL_OPTIONS"] = tool_options
            try:
                return runner._build_base_command(args), staged
            finally:
                os.environ.pop("JAVA_TOOL_OPTIONS", None)
                if saved is not None:
                    os.environ["JAVA_TOOL_OPTIONS"] = saved

    def test_the_jvm_starts_from_the_backends_own_argfile(self):
        for backend in (Backend.METAL, Backend.CUDA, Backend.OPENCL):
            with self.subTest(backend=backend.value):
                cmd, staged = self.command(backend)
                self.assertEqual(f"@{staged / (backend.value + '.argfile')}", cmd[1])
                # One driver per JVM: no other backend to outrank.
                self.assertFalse([a for a in cmd if a.endswith(".priority") or ".priority=" in a])

    def test_backend_specific_options_follow_the_chosen_backend(self):
        metal, _ = self.command(Backend.METAL)
        self.assertIn("-Dtornado.mlx.async=true", metal)
        self.assertFalse([a for a in metal if a.startswith("-Dtornado.opencl.compiler.flags")])
        opencl, _ = self.command(Backend.OPENCL)
        self.assertTrue([a for a in opencl if a.startswith("-Dtornado.opencl.compiler.flags")])
        self.assertNotIn("-Dtornado.mlx.async=true", opencl)

    def test_hip_graphs_launch_asynchronously_from_the_tornadovm_that_waits_for_host_copies(self):
        flag = "-Dtornado.hip.graph.asyncLaunch=true"
        self.assertIn(flag, self.command(Backend.HIP, version="8.3.1")[0])
        self.assertIn(flag, self.command(Backend.HIP, version="8.4.0")[0])
        self.assertNotIn(flag, self.command(Backend.HIP, version="8.3.0")[0])
        self.assertNotIn(flag, self.command(Backend.CUDA, version="8.3.1")[0])

    def test_hip_async_graph_launch_set_by_the_user_is_left_alone(self):
        cmd = self.command(
            Backend.HIP, version="8.3.1", tool_options="-Dtornado.hip.graph.asyncLaunch=false")[0]
        self.assertNotIn("-Dtornado.hip.graph.asyncLaunch=true", cmd)

    def test_help_offers_the_sdk_override(self):
        self.assertIn("--tornadovm-sdk", launcher.create_parser().format_help())


class EndToEnd(unittest.TestCase):
    """main() as a user runs it: a staged build, --show-command, with and without TORNADOVM_HOME."""

    def main(self, root, *flags, sdk=None):
        java_home = Path(root) / "java"
        java_home.mkdir(exist_ok=True)
        saved_env = {k: os.environ.get(k) for k in ("JAVA_HOME", "JITLLM_ROOT", "TORNADOVM_HOME")}
        saved_argv, saved_system = launcher.sys.argv, launcher.platform.system
        os.environ.update(JAVA_HOME=str(java_home), JITLLM_ROOT=str(root))
        os.environ.pop("TORNADOVM_HOME", None)
        if sdk is not None:
            os.environ["TORNADOVM_HOME"] = sdk
        launcher.sys.argv = ["jitllm", "run", "--gpu", "--model", "stub.gguf", "--prompt", "hi",
                             "--show-command", *flags]
        launcher.platform.system = lambda: "Darwin"
        out, err = io.StringIO(), io.StringIO()
        try:
            with redirect_stdout(out), redirect_stderr(err):
                self.assertEqual(0, launcher.main())
        finally:
            launcher.sys.argv, launcher.platform.system = saved_argv, saved_system
            for key, value in saved_env.items():
                if value is None:
                    os.environ.pop(key, None)
                else:
                    os.environ[key] = value
        return out.getvalue(), err.getvalue()

    def test_a_mac_without_an_sdk_runs_metal_from_the_staged_copy(self):
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            out, err = self.main(root, "-v")
        self.assertIn(f"@{staged / 'metal.argfile'}", out)
        self.assertIn("from Maven Central", err)
        self.assertIn("using metal (auto-detected: macOS)", err)
        self.assertNotIn("TORNADOVM_HOME", err, "no SDK, so nothing to say about one")

    def test_an_sdk_that_is_not_used_is_named_even_without_verbose(self):
        # SDKMAN exports TORNADOVM_HOME for everyone, and before builds took TornadoVM from Maven
        # Central by default that SDK was what ran: the switch must not be silent.
        with tempfile.TemporaryDirectory() as root:
            staged = stage(root)
            sdk = make_sdk(root)
            out, err = self.main(root, sdk=sdk)
        self.assertIn(f"@{staged / 'metal.argfile'}", out)
        self.assertIn(f"not the SDK at TORNADOVM_HOME ({sdk})", err)
        self.assertIn("-Dtornadovm.sdk", err)

    def test_no_note_when_the_sdk_runs(self):
        with tempfile.TemporaryDirectory() as root:
            stage(root)
            sdk = make_sdk(root)
            out, err = self.main(root, "--tornadovm-sdk", sdk=sdk)
        self.assertIn(f"@{sdk}/tornado-argfile", out)
        self.assertNotIn("not the SDK", err)


if __name__ == "__main__":
    unittest.main()
