# tornadovm.sh — sourced by the scripts that start the JVM themselves, to find TornadoVM the way
# the jitllm launcher does:
#
#   target/tornadovm, which `./mvnw package` stages from Maven Central (the default build), when it
#   exists; otherwise the SDK at TORNADOVM_HOME (a -Dtornadovm.sdk build removes target/tornadovm,
#   so whichever exists matches the jar).
#
# With the staged copy, JITLLM_BACKEND=metal|cuda|opencl picks the backend; by default Metal on
# macOS, else CUDA where the NVIDIA driver library (libcuda) and NVRTC (from the CUDA toolkit) are
# installed, else OpenCL. With no GPU library at all it warns and uses the OpenCL argfile, which
# serves CPU runs and builds (a CPU run never starts a TornadoVM driver), as the launchers do.
# The staged copy is for one JDK line (tornadovm.jdk.suffix): it is refused, with the fix, on a JDK of
# the other line, checked on TORNADOVM_JAVA_HOME (set it to the JDK the script will run, as
# native-image.sh does with GRAALVM_HOME) or else JAVA_HOME; neither set skips the check.
# Written for bash 3.2, macOS's /bin/bash, under set -euo pipefail.
#
#   . scripts/tornadovm.sh
#   tornadovm_resolve "$ROOT" || exit 1
#
# sets
#   TORNADOVM_SOURCE       central | sdk
#   TORNADOVM_BACKEND      the staged backend (central only; an SDK starts all of its own)
#   TORNADOVM_ARGFILE      the JVM argument file that starts TornadoVM
#   TORNADOVM_MODULE_PATH  the directories that hold TornadoVM's modules
#   TORNADOVM_VERSION      e.g. 8.2.0-jdk22plus (central), or the SDK's etc/tornado.release version

tornadovm_staged_property() { # <staged dir> <key>; prints nothing when not staged
  [ -f "$1/tornadovm.properties" ] || return 0
  sed -n "s/^$2=//p" "$1/tornadovm.properties" | head -1
}

tornadovm_glob_exists() { # <dir> <pattern>; whether a file in dir matches
  local f
  for f in "$1"/$2; do
    [ -e "$f" ] && return 0
  done
  return 1
}

tornadovm_ldconfig_lists() { # <library file prefix, e.g. libcuda.so>; whether the linker cache has it
  # ldconfig is in /sbin, which is not on a normal user's PATH on Debian (Python's find_library,
  # the launcher's probe, calls it by that path too).
  local ldconfig="" candidate listing
  for candidate in "$(command -v ldconfig 2>/dev/null || true)" /sbin/ldconfig /usr/sbin/ldconfig; do
    if [ -n "$candidate" ] && [ -x "$candidate" ]; then
      ldconfig=$candidate
      break
    fi
  done
  [ -n "$ldconfig" ] || return 1
  # The whole listing first: `ldconfig -p | grep -q` under pipefail fails when grep stops at an
  # early match and ldconfig dies of SIGPIPE.
  listing=$("$ldconfig" -p 2>/dev/null) || true
  case "$listing" in
    *"$1"*) return 0 ;;
  esac
  return 1
}

tornadovm_has_library() { # <library file prefix, e.g. libcuda.so>
  tornadovm_ldconfig_lists "$1" && return 0
  # WSL keeps the NVIDIA driver outside the linker cache.
  tornadovm_glob_exists /usr/lib/wsl/lib "$1*"
}

tornadovm_has_nvrtc() {
  # NVRTC compiles the CUDA driver's kernels and comes with the CUDA toolkit, not the driver.
  # Searched where TornadoVM's CUDA driver (NVRTCAPI) looks: the linker cache, then these roots.
  tornadovm_ldconfig_lists libnvrtc.so && return 0
  local root sub
  for root in "${CUDA_PATH:-}" "${CUDA_HOME:-}" "${CUDA_ROOT:-}" /usr/local/cuda /usr/local/cuda-* /usr; do
    [ -n "$root" ] && [ -d "$root" ] || continue
    for sub in lib64 lib lib/x64 bin bin/x64 lib/x86_64-linux-gnu lib/aarch64-linux-gnu; do
      tornadovm_glob_exists "$root/$sub" 'libnvrtc.so*' && return 0
      tornadovm_glob_exists "$root/$sub" 'nvrtc64_*.dll' && return 0
    done
  done
  return 1
}

tornadovm_default_backend() {
  case "$(uname -s)" in
    Darwin) echo metal ;;
    *) if tornadovm_has_library libcuda.so && tornadovm_has_nvrtc; then echo cuda
       elif tornadovm_has_library libOpenCL.so; then echo opencl
       else return 1
       fi ;;
  esac
}

tornadovm_java_major() { # <java home>; prints the JDK's feature release (21, 25, ...), or nothing
  [ -f "$1/release" ] || return 0
  sed -n 's/^JAVA_VERSION="\{0,1\}\([0-9][0-9]*\).*/\1/p' "$1/release" | head -1
}

tornadovm_check_jdk() { # <staged dir>; fails, saying why, when the JDK to run cannot read the staged jars
  local home="${TORNADOVM_JAVA_HOME:-${JAVA_HOME:-}}" suffix major reason=""
  [ -n "$home" ] || return 0
  suffix=$(tornadovm_staged_property "$1" tornadovm.jdk.suffix)
  major=$(tornadovm_java_major "$home")
  [ -n "$major" ] || return 0
  # TornadoVM's JDK 21 line is compiled with preview features, which pins it to JDK 21; the
  # jdk22plus line is Java 22 bytecode. Same rule as the launchers.
  if [ "$suffix" = "-jdk21" ] && [ "$major" -ne 21 ]; then
    reason="it was staged for JDK 21 (TornadoVM -jdk21, preview class files), and $home is JDK $major"
  elif [ "$suffix" = "-jdk22plus" ] && [ "$major" -lt 22 ]; then
    reason="it was staged for JDK 22 and newer (TornadoVM -jdk22plus), and $home is JDK $major"
  fi
  if [ -n "$reason" ]; then
    echo "cannot run the TornadoVM in $1: $reason. Rebuild with ./mvnw clean package on the JDK you run with." >&2
    return 1
  fi
}

tornadovm_resolve() { # <jitllm root>
  local staged="$1/target/tornadovm"
  if [ -f "$staged/tornadovm.properties" ]; then
    TORNADOVM_SOURCE=central
    tornadovm_check_jdk "$staged" || return 1
    if [ -n "${JITLLM_BACKEND:-}" ]; then
      TORNADOVM_BACKEND=$JITLLM_BACKEND
    elif TORNADOVM_BACKEND=$(tornadovm_default_backend); then
      :
    else
      TORNADOVM_BACKEND=opencl
      echo "warning: found no GPU driver library for TornadoVM (libcuda with NVRTC, libOpenCL); using the opencl argfile, which serves CPU runs and builds. Set JITLLM_BACKEND=cuda|opencl|metal to choose." >&2
    fi
    TORNADOVM_ARGFILE="$staged/$TORNADOVM_BACKEND.argfile"
    [ -f "$TORNADOVM_ARGFILE" ] || { echo "no $TORNADOVM_ARGFILE; rebuild with ./mvnw package" >&2; return 1; }
    TORNADOVM_MODULE_PATH="$staged/common:$staged/$TORNADOVM_BACKEND"
    TORNADOVM_VERSION=$(tornadovm_staged_property "$staged" tornadovm.artifact.version)
    if [ -n "${TORNADOVM_HOME:-}" ]; then
      echo "note: using the TornadoVM staged in target/tornadovm (Maven Central), not the SDK at TORNADOVM_HOME ($TORNADOVM_HOME); build with -Dtornadovm.sdk to use the SDK." >&2
    fi
  elif [ -n "${TORNADOVM_HOME:-}" ]; then
    TORNADOVM_SOURCE=sdk
    TORNADOVM_BACKEND=
    TORNADOVM_ARGFILE="$TORNADOVM_HOME/tornado-argfile"
    [ -f "$TORNADOVM_ARGFILE" ] || { echo "no tornado-argfile under $TORNADOVM_HOME" >&2; return 1; }
    TORNADOVM_MODULE_PATH="$TORNADOVM_HOME/share/java/tornado"
    TORNADOVM_VERSION=
    if [ -f "$TORNADOVM_HOME/etc/tornado.release" ]; then
      TORNADOVM_VERSION=$(sed -n 's/^version=//p' "$TORNADOVM_HOME/etc/tornado.release" | head -1)
    fi
  else
    echo "no TornadoVM: $staged does not exist and TORNADOVM_HOME is not set." >&2
    echo "Build with ./mvnw package (TornadoVM from Maven Central), or set TORNADOVM_HOME to an SDK." >&2
    return 1
  fi
}
