@echo off
REM ============================================
REM Environment setup script for LLaMA3 + TornadoVM (Windows)
REM ============================================

REM Resolve the absolute path to this script's directory
set "JITLLM_ROOT=%~dp0"
set "JITLLM_ROOT=%JITLLM_ROOT:~0,-1%"

REM Add the jitllm launchers to PATH, and a TornadoVM SDK when TORNADOVM_HOME names one (as before).
REM jitllm itself needs no SDK: mvnw package stages TornadoVM from Maven Central in
REM target\tornadovm; a -Dtornadovm.sdk build uses the SDK at TORNADOVM_HOME instead.
if defined TORNADOVM_HOME set "PATH=%TORNADOVM_HOME%;%PATH%"
set "PATH=%JITLLM_ROOT%;%PATH%"

REM Optional: Set JAVA_HOME if needed
REM set "JAVA_HOME=C:\Path\To\GraalVM"
REM set "PATH=%JAVA_HOME%\bin;%PATH%"

echo [INFO] Environment configured for jitllm at: %JITLLM_ROOT%

REM ===== Notes =====
REM After running this script:
REM 1. TornadoVM will be available for GPU computation
REM 2. LLaMA3 command-line tools will be in your PATH
REM 3. You can run LLaMA3 with GPU acceleration using TornadoVM
REM
REM To use this script: call set_paths.cmd
