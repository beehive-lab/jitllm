#!/usr/bin/env bash
# Runs the unit tests and real-model ITs of jitllm-spring-ai and its autoconfigure module (the
# nested build in <jitllm-checkout>/spring-ai) in a TornadoVM JVM, on the GPU. Build them with the
# same JDK first: ./mvnw -f spring-ai/pom.xml verify. TORNADO_DEVICE_MEMORY (default 20GB) caps
# TornadoVM's device heap; lower it when another process holds the GPU.
#
# TornadoVM is found as the jitllm launcher finds it (scripts/tornadovm.sh): the copy that
# `./mvnw package` stages from Maven Central in <jitllm-checkout>/target/tornadovm when it exists,
# for JITLLM_BACKEND (default Metal on macOS, else CUDA where libcuda is installed, else OpenCL);
# otherwise the SDK given as <tornadovm-home>. Pass "" as <tornadovm-home> to use only the staged
# copy.
set -euo pipefail

if [[ $# -ne 4 ]]; then
    echo "Usage: $0 <jitllm-checkout> <java-home> <tornadovm-home|\"\"> <model.gguf>" >&2
    exit 2
fi

jitllm_dir=$(realpath "$1")
spring_ai_dir="$jitllm_dir/spring-ai"
mvnw="$jitllm_dir/mvnw"
device_memory=${TORNADO_DEVICE_MEMORY:-20GB}
export JAVA_HOME=$(realpath "$2") MODEL=$(realpath "$4")
TORNADOVM_HOME=""
[[ -n "$3" ]] && TORNADOVM_HOME=$(realpath "$3")
export TORNADOVM_HOME
export PATH="$JAVA_HOME/bin:$PATH"

[[ -x "$mvnw" && -f "$spring_ai_dir/pom.xml" ]] || { echo "Not a jitllm checkout with spring-ai/: $jitllm_dir" >&2; exit 2; }
[[ -f "$MODEL" ]] || { echo "MODEL must name an existing GGUF file" >&2; exit 2; }

# shellcheck source=../../../../scripts/tornadovm.sh
. "$jitllm_dir/scripts/tornadovm.sh"
tornadovm_resolve "$jitllm_dir" || exit 2
if [[ $TORNADOVM_SOURCE == sdk ]]; then
    [[ -x "$TORNADOVM_HOME/bin/tornado" ]] || { echo "Not a TornadoVM SDK: $TORNADOVM_HOME" >&2; exit 2; }
fi

java -version
echo "TornadoVM ${TORNADOVM_VERSION:-(unknown version)}: $TORNADOVM_SOURCE${TORNADOVM_BACKEND:+, $TORNADOVM_BACKEND}, $TORNADOVM_ARGFILE"

# jitllm:*-jdk21 uses java.lang.foreign, a preview API on JDK 21. The staged copy's jdk21 argfile
# already enables it.
preview=""
if [[ $TORNADOVM_SOURCE == sdk ]] && java -version 2>&1 | grep -q '"21\.'; then
    preview="--enable-preview"
fi
# An SDK's native libraries; TornadoVM from Maven Central needs none of its own.
libpath=""
[[ $TORNADOVM_SOURCE == sdk ]] && libpath="-Djava.library.path=$TORNADOVM_HOME/lib"

work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

status=0
for module in jitllm-spring-ai jitllm-spring-ai-autoconfigure; do
    module_dir="$spring_ai_dir/$module"
    [[ -d "$module_dir/target/test-classes" ]] || { echo "Build $module first" >&2; exit 2; }
    # Through the reactor (-am), so the autoconfigure module sees jitllm-spring-ai's target/classes
    # without an install; the module itself runs last and writes cp.txt last. tornado-api is left
    # out: the TornadoVM argfile puts its own on the module path, with the rest of TornadoVM.
    "$mvnw" -B -q -f "$spring_ai_dir/pom.xml" -pl "$module" -am compile dependency:build-classpath \
        -Dmdep.includeScope=test -Dmdep.excludeArtifactIds=tornado-api \
        -Dmdep.outputFile="$work/cp.txt" >/dev/null
    platform=$(tr ':' '\n' < "$work/cp.txt" | sed -n 's|.*/junit-platform-engine/\([^/]*\)/.*|\1|p' | head -1)
    launcher="$work/junit-platform-console-standalone-$platform.jar"
    if [[ ! -f $launcher ]]; then
        (cd "$module_dir" && "$mvnw" -B -q dependency:copy \
            -Dartifact="org.junit.platform:junit-platform-console-standalone:$platform" \
            -DoutputDirectory="$work" >/dev/null)
    fi
    log="$work/$(basename "$module").log"
    # The class name patterns also match @Nested classes (Spring AI's shared suites use them).
    set +e
    # The argfile starts TornadoVM as the jitllm launcher does: its module path, modules and
    # opens, for the SDK or for the staged backend.
    # shellcheck disable=SC2086 # preview and libpath are empty or one flag
    java @"$TORNADOVM_ARGFILE" $preview $libpath \
        -Duse.tornadovm=true --add-modules jdk.incubator.vector \
        -Dtornado.device.memory="$device_memory" -Xmx8g \
        -cp "$module_dir/target/classes:$module_dir/target/test-classes:$(cat "$work/cp.txt"):$launcher" \
        org.junit.platform.console.ConsoleLauncher execute --include-engine=junit-jupiter \
        --scan-classpath "$module_dir/target/test-classes" \
        --include-classname='.*Tests.*' --include-classname='.*IT.*' --details=tree \
        > "$log" 2>&1
    set -e
    found=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests found[[:space:]]*\]$/\1/p' "$log" | tail -1)
    failed=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests failed[[:space:]]*\]$/\1/p' "$log" | tail -1)
    skipped=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests skipped[[:space:]]*\]$/\1/p' "$log" | tail -1)
    aborted=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests aborted[[:space:]]*\]$/\1/p' "$log" | tail -1)
    skipped=$(( ${skipped:-0} + ${aborted:-0} ))
    if [[ -z $found || -z $failed || $found == 0 ]]; then
        echo "$(basename "$module"): no JUnit summary; refusing to treat the run as successful" >&2
        tail -40 "$log" >&2
        status=1
        continue
    fi
    echo "$(basename "$module"): $((found - failed - skipped))/$((found - skipped)) passed, $skipped skipped"
    if ((failed != 0)); then
        sed 's/\x1b\[[0-9;]*m//g' "$log" | sed -n '/^Failures (/,/^Test run finished/p' | grep -E "JUnit Jupiter:|=>" >&2
        status=1
    fi
done
exit $status
