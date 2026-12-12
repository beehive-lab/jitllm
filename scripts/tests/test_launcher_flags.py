#!/usr/bin/env python3
"""
Class A cover for the launcher's backend-flag validation (T12.1d). No accelerator, no
TornadoVM SDK, no model: the validation runs before any of those are touched, which is
the point of testing it here rather than through a launch.

Run with: python3 -m unittest discover -s scripts/tests
"""

import importlib.util
import io
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_launcher():
    """Import `jitllm` by path -- its name is not a valid module identifier."""
    spec = importlib.util.spec_from_loader(
        "llama_tornado_launcher",
        importlib.machinery.SourceFileLoader(
            "llama_tornado_launcher", str(REPO_ROOT / "jitllm")
        ),
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


launcher = _load_launcher()


class Args:
    """Only the two fields the validation reads."""

    def __init__(self, backend_override, use_gpu):
        self.backend_override = backend_override
        self.use_gpu = use_gpu


class BackendFlagValidation(unittest.TestCase):

    def _reject(self, backend):
        args = Args(backend, use_gpu=False)
        out = io.StringIO()
        with self.assertRaises(SystemExit) as exit_ctx, redirect_stdout(out):
            launcher.validate_backend_selection(args)
        return exit_ctx.exception.code, out.getvalue()

    def test_every_backend_flag_without_gpu_is_rejected(self):
        for backend in launcher.Backend:
            with self.subTest(backend=backend.value):
                code, message = self._reject(backend)
                self.assertEqual(1, code)
                # The message must name --gpu: that is the fix the user has to apply.
                self.assertIn("--gpu", message)
                self.assertIn(f"--{backend.value}", message)

    def test_the_message_says_the_model_would_run_on_the_cpu(self):
        # The failure this guards against is silent and looks like slow GPU execution,
        # so naming the CPU is the part that makes it recognizable.
        _, message = self._reject(launcher.Backend.CUDA)
        self.assertIn("CPU", message)

    def test_backend_flag_with_gpu_is_accepted(self):
        for backend in launcher.Backend:
            with self.subTest(backend=backend.value):
                launcher.validate_backend_selection(Args(backend, use_gpu=True))

    def test_no_backend_flag_is_accepted_either_way(self):
        launcher.validate_backend_selection(Args(None, use_gpu=False))
        launcher.validate_backend_selection(Args(None, use_gpu=True))


if __name__ == "__main__":
    unittest.main()


class RemovedKernelSelectionFlags(unittest.TestCase):
    """Kernel selection is automatic; the scalar-prefill diagnostic is a Java property only."""

    def test_the_diagnostic_and_its_old_spellings_are_gone(self):
        text = launcher.create_parser().format_help()
        for flag in ("--diagnostic-scalar-batched-prefill", "--no-tensor-cores", "--tensor-cores"):
            with self.subTest(flag=flag), redirect_stderr(io.StringIO()):
                self.assertNotIn(flag, text)
                with self.assertRaises(SystemExit):
                    launcher.create_parser().parse_args(["--model", "m", flag])


class VerbosityOptions(unittest.TestCase):
    def test_verbose_aliases_and_quiet_default(self):
        for flags, expected in [([], False), (["-v"], True), (["--verbose"], True)]:
            args = launcher.create_parser().parse_args(["--model", "stub.gguf"] + flags)
            self.assertEqual([], launcher.resolve_verbosity(args))
            self.assertEqual(expected, args.verbose)

    def test_deprecated_alias_enables_the_same_output_and_warns(self):
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", "--verbose-init"])
        warnings = launcher.resolve_verbosity(args)
        self.assertTrue(args.verbose)
        self.assertEqual(1, len(warnings))
        self.assertIn("deprecated", warnings[0])
        self.assertIn("--verbose", warnings[0])

    def test_verbose_forwards_only_the_report_property(self):
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", "-v"])
        with tempfile.TemporaryDirectory() as sdk:
            open(os.path.join(sdk, "tornado-argfile"), "w").close()
            os.makedirs(os.path.join(sdk, "target"))
            open(os.path.join(sdk, "target", "jitllm-1.0.0-jdk21.jar"), "w").close()
            runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
            runner.tornado_sdk = sdk
            runner.tornadovm_source = launcher.SOURCE_SDK
            runner.java_home, runner.llama_root = "/stub/java", sdk
            args.installed_backends, args.backend = [launcher.Backend.CUDA], launcher.Backend.CUDA
            cmd = runner._build_base_command(args)
        self.assertIn("-Djitllm.verbose=true", cmd)
        self.assertNotIn("-Djitllm.EnableTimingForTornadoVMInit=true", cmd)

    def base_command(self, *flags):
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", *flags])
        with tempfile.TemporaryDirectory() as sdk:
            open(os.path.join(sdk, "tornado-argfile"), "w").close()
            os.makedirs(os.path.join(sdk, "target"))
            open(os.path.join(sdk, "target", "jitllm-1.0.0-jdk21.jar"), "w").close()
            runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
            runner.tornado_sdk = sdk
            runner.tornadovm_source = launcher.SOURCE_SDK
            runner.java_home, runner.llama_root = "/stub/java", sdk
            args.installed_backends, args.backend = [launcher.Backend.CUDA], launcher.Backend.CUDA
            return runner._build_base_command(args)

    def metal_command(self, release, tool_options=None):
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", "--gpu"])
        with tempfile.TemporaryDirectory() as sdk:
            open(os.path.join(sdk, "tornado-argfile"), "w").close()
            os.makedirs(os.path.join(sdk, "target"))
            open(os.path.join(sdk, "target", "jitllm-1.0.0-jdk21.jar"), "w").close()
            if release is not None:
                os.makedirs(os.path.join(sdk, "etc"))
                with open(os.path.join(sdk, "etc", "tornado.release"), "w") as f:
                    f.write("version=%s\n" % release)
            runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
            runner.tornado_sdk = sdk
            runner.tornadovm_source = launcher.SOURCE_SDK
            runner.java_home, runner.llama_root = "/stub/java", sdk
            args.installed_backends, args.backend = [launcher.Backend.METAL], launcher.Backend.METAL
            saved = os.environ.pop("JAVA_TOOL_OPTIONS", None)
            try:
                if tool_options is not None:
                    os.environ["JAVA_TOOL_OPTIONS"] = tool_options
                return runner._build_base_command(args)
            finally:
                os.environ.pop("JAVA_TOOL_OPTIONS", None)
                if saved is not None:
                    os.environ["JAVA_TOOL_OPTIONS"] = saved

    def test_metal_is_preferred_on_macos(self):
        both = [launcher.Backend.OPENCL, launcher.Backend.METAL]
        real = launcher.platform.system
        try:
            launcher.platform.system = lambda: "Darwin"
            self.assertEqual(launcher.Backend.METAL, launcher.LlamaRunner.select_primary_backend(both))
            self.assertEqual(launcher.Backend.OPENCL,
                             launcher.LlamaRunner.select_primary_backend([launcher.Backend.OPENCL]))
            launcher.platform.system = lambda: "Linux"
            self.assertEqual(launcher.Backend.OPENCL, launcher.LlamaRunner.select_primary_backend(both))
        finally:
            launcher.platform.system = real

    def detect(self, backends_line):
        with tempfile.TemporaryDirectory() as sdk:
            os.makedirs(os.path.join(sdk, "etc"))
            with open(os.path.join(sdk, "etc", "tornado.backend"), "w") as f:
                f.write("tornado.backends=%s\n" % backends_line)
            runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
            runner.tornado_sdk = sdk
            runner.tornadovm_source = launcher.SOURCE_SDK
            return runner.detect_installed_backends()

    def test_hip_sdk_is_detected_and_ranked(self):
        # A HIP-only SDK (make BACKEND=hip) must be accepted, not refused as unsupported.
        self.assertEqual([launcher.Backend.HIP], self.detect("hip-backend"))
        both = self.detect("opencl-backend,hip-backend")
        self.assertEqual(launcher.Backend.HIP, launcher.LlamaRunner.select_primary_backend(both))
        args = launcher.create_parser().parse_args(["--model", "stub.gguf", "--gpu", "--hip"])
        self.assertEqual(launcher.Backend.HIP, args.backend_override)
        with tempfile.TemporaryDirectory() as sdk:
            open(os.path.join(sdk, "tornado-argfile"), "w").close()
            os.makedirs(os.path.join(sdk, "target"))
            open(os.path.join(sdk, "target", "jitllm-1.0.0-jdk21.jar"), "w").close()
            runner = launcher.LlamaRunner.__new__(launcher.LlamaRunner)
            runner.tornado_sdk = sdk
            runner.tornadovm_source = launcher.SOURCE_SDK
            runner.java_home, runner.llama_root = "/stub/java", sdk
            args.installed_backends, args.backend = both, launcher.Backend.HIP
            cmd = runner._build_base_command(args)
        hip_rank = int(next(a for a in cmd if a.startswith("-Dtornado.hip.priority=")).split("=")[1])
        ocl_rank = int(next(a for a in cmd if a.startswith("-Dtornado.opencl.priority=")).split("=")[1])
        self.assertGreater(hip_rank, ocl_rank, "HIP must become TornadoVM's default device")

    def test_mlx_async_is_on_for_metal_after_tornadovm_7_3_1(self):
        self.assertIn("-Dtornado.mlx.async=true", self.metal_command("7.3.2-jdk22plus-dev"))
        self.assertIn("-Dtornado.mlx.async=true", self.metal_command("7.4.0"))
        self.assertNotIn("-Dtornado.mlx.async=true", self.metal_command("7.3.1"))
        self.assertNotIn("-Dtornado.mlx.async=true", self.metal_command(None))
        self.assertNotIn("-Dtornado.mlx.async=true",
                         self.metal_command("7.3.2", tool_options="-Dtornado.mlx.async=false"))
        self.assertFalse([a for a in self.base_command("--gpu") if "mlx.async" in a], "CUDA never sets it")

    def test_kv_cache_is_fp16_unless_fp32_is_asked_for(self):
        default = self.base_command()
        self.assertFalse([a for a in default if "kvcache" in a], "FP16 is the Java default")
        self.assertIn("-Djitllm.kvcache.fp32=true", self.base_command("--fp32-kv-cache"))
        self.assertNotIn("--fp16-kv-cache", launcher.create_parser().format_help())
        self.assertIn("--fp32-kv-cache", launcher.create_parser().format_help())

    def test_taskgraph_chain_forwards_the_property_only_when_asked(self):
        self.assertFalse([a for a in self.base_command() if "printTaskGraphChain" in a])
        self.assertIn("-Djitllm.printTaskGraphChain=true", self.base_command("--print-taskgraph-chain"))
        text = launcher.create_parser().format_help()
        verbose = text[text.index("TornadoVM Execution Verbose"):text.index("Advanced Options")]
        self.assertIn("--print-taskgraph-chain", verbose)

    def test_native_libraries_forward_the_property_only_when_asked(self):
        self.assertFalse([a for a in self.base_command() if "nativeLibraries" in a])
        self.assertIn("-Djitllm.nativeLibraries=true", self.base_command("--with-native-libraries"))

    def test_speculative_decoding_forwards_its_properties_only_when_asked(self):
        self.assertFalse([a for a in self.base_command("--gpu") if "speculative" in a])
        cmd = self.base_command("--gpu", "--num-speculative-tokens", "3")
        self.assertIn("-Djitllm.speculative.tokens=3", cmd)
        self.assertFalse([a for a in cmd if "promptLookup" in a], "the Java defaults apply")
        cmd = self.base_command(
            "--gpu", "--num-speculative-tokens", "4", "--prompt-lookup-min", "1", "--prompt-lookup-max", "3")
        self.assertIn("-Djitllm.speculative.promptLookupMin=1", cmd)
        self.assertIn("-Djitllm.speculative.promptLookupMax=3", cmd)

    def _rejected(self, *argv):
        err = io.StringIO()
        with self.assertRaises(SystemExit), redirect_stderr(err):
            launcher.parse_cli_args(list(argv))
        return err.getvalue()

    def test_speculative_decoding_is_validated_before_launch(self):
        self.assertIn("1 to 7", self._rejected("run", "-m", "m.gguf", "--prompt", "hi", "--gpu", "--num-speculative-tokens", "8"))
        self.assertIn("--gpu", self._rejected("run", "-m", "m.gguf", "--prompt", "hi", "--num-speculative-tokens", "3"))
        self.assertIn(
            "--no-batch-prefill",
            self._rejected("run", "-m", "m.gguf", "--prompt", "hi", "--gpu", "--num-speculative-tokens", "3", "--no-batch-prefill"))
        self.assertIn(
            "continuous batching",
            self._rejected("serve", "-m", "m.gguf", "--gpu", "--continuous-batching", "4",
                           "--num-speculative-tokens", "3"))
        self.assertIn(
            "configure --num-speculative-tokens",
            self._rejected("run", "-m", "m.gguf", "--prompt", "hi", "--gpu", "--prompt-lookup-max", "3"))
        self.assertIn(
            "--prompt-lookup-min <= --prompt-lookup-max",
            self._rejected("run", "-m", "m.gguf", "--prompt", "hi", "--gpu", "--num-speculative-tokens", "3",
                           "--prompt-lookup-min", "5"))
        args = launcher.parse_cli_args(["serve", "-m", "m.gguf", "--gpu", "--num-speculative-tokens", "3"])
        self.assertEqual(3, args.num_speculative_tokens)

    def test_help_exposes_only_the_new_verbosity_interface(self):
        text = launcher.create_parser().format_help()
        self.assertIn("--verbose", text)
        self.assertIn("-v", text)
        self.assertNotIn("--verbose-init", text)
        self.assertNotIn("--no-startup-summary", text)
