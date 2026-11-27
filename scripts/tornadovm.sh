# tornadovm.sh — sourced by the scripts that start the JVM themselves, to find TornadoVM the way
# the jitllm launcher does:
#
#   target/tornadovm, which `./mvnw package` stages from Maven Central (the default build), when it
#   exists; otherwise the SDK at TORNADOVM_HOME (a -Dtornadovm.sdk build removes target/tornadovm,
#   so whichever exists matches the jar).
#
# With the staged copy, JITLLM_BACKEND=metal|cuda|opencl picks the backend; by default Metal on
# macOS, else CUDA where the NVIDIA driver library (libcuda) is installed, else OpenCL.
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

tornadovm_has_library() { # <library file prefix, e.g. libcuda.so>
  if command -v ldconfig >/dev/null 2>&1 && ldconfig -p 2>/dev/null | grep -q "$1"; then
    return 0
  fi
  # WSL keeps the NVIDIA driver outside the linker cache.
  ls /usr/lib/wsl/lib/"$1"* >/dev/null 2>&1
}

tornadovm_default_backend() {
  case "$(uname -s)" in
    Darwin) echo metal ;;
    *) if tornadovm_has_library libcuda.so; then echo cuda
       elif tornadovm_has_library libOpenCL.so; then echo opencl
       else return 1
       fi ;;
  esac
}

tornadovm_resolve() { # <jitllm root>
  local staged="$1/target/tornadovm"
  if [ -f "$staged/tornadovm.properties" ]; then
    TORNADOVM_SOURCE=central
    TORNADOVM_BACKEND=${JITLLM_BACKEND:-$(tornadovm_default_backend)} || {
      echo "found no GPU driver library for TornadoVM (libcuda, libOpenCL); set JITLLM_BACKEND=cuda|opencl|metal" >&2
      return 1
    }
    TORNADOVM_ARGFILE="$staged/$TORNADOVM_BACKEND.argfile"
    [ -f "$TORNADOVM_ARGFILE" ] || { echo "no $TORNADOVM_ARGFILE; rebuild with ./mvnw package" >&2; return 1; }
    TORNADOVM_MODULE_PATH="$staged/common:$staged/$TORNADOVM_BACKEND"
    TORNADOVM_VERSION=$(tornadovm_staged_property "$staged" tornadovm.artifact.version)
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
