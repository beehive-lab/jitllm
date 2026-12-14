#!/usr/bin/env bash
# Runs fornax-jitllm's tests against a jitllm version with real models, and fails unless the GPU
# tests ran: Gradle skips JitLlmModelGpuTest without -PjitllmModel, and a skipped suite is green.
#
#   MODEL=/path/non-thinking-Q8_0.gguf THINKING_MODEL=/path/qwen3.gguf \
#       validate-fornax4j-integration.sh <fornax4j-checkout> [<jitllm-version>]
#
# TORNADOVM_HOME must name a TornadoVM SDK for JDK 22+ (the worker JVM's options come from it).
# The version defaults to jitllmVersion in gradle.properties. JITLLM_FROM_MAVEN_LOCAL=1 also
# resolves from ~/.m2 (Fornax4j's build lists only Maven Central), for an unpublished jitllm.
set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "Usage: MODEL=... THINKING_MODEL=... $0 <fornax4j-checkout> [<jitllm-version>]" >&2
    exit 2
fi
fornax_dir=$(cd "$1" && pwd)
[[ -x $fornax_dir/gradlew && -d $fornax_dir/fornax-jitllm ]] || {
    echo "Not a fornax4j checkout with fornax-jitllm: $fornax_dir" >&2
    exit 2
}
version=${2:-$(sed -n 's/^jitllmVersion=\(.*\)$/\1/p' "$fornax_dir/gradle.properties" | head -1)}
[[ -n ${MODEL:-} && -f $MODEL ]] || { echo "MODEL must name an existing GGUF file" >&2; exit 2; }
[[ -n ${THINKING_MODEL:-} && -f $THINKING_MODEL ]] || {
    echo "THINKING_MODEL must name an existing Qwen3 GGUF file (it may be MODEL)" >&2
    exit 2
}
[[ -n ${TORNADOVM_HOME:-} ]] && { [[ -f $TORNADOVM_HOME/tornado-argfile ]] || [[ -f $TORNADOVM_HOME/tornado-argfile.template ]]; } || {
    echo "TORNADOVM_HOME must name a TornadoVM SDK with a tornado-argfile (or its template)" >&2
    exit 2
}

java -version
"$TORNADOVM_HOME/bin/tornado" --version || true
echo "jitllm $version; TORNADOVM_HOME=$TORNADOVM_HOME"

gradle_args=(--no-daemon "-PjitllmVersion=$version")
if [[ ${JITLLM_FROM_MAVEN_LOCAL:-0} == 1 ]]; then
    init=$(mktemp "${TMPDIR:-/tmp}/fornax-maven-local.XXXXXX")
    trap 'rm -f "$init"' EXIT
    printf 'allprojects { repositories { mavenLocal() } }\n' >"$init"
    gradle_args+=(--init-script "$init")
fi

cd "$fornax_dir"
echo
echo "== resolved jitllm"
resolved=$(./gradlew "${gradle_args[@]}" -q :fornax-jitllm:dependencies --configuration runtimeClasspath)
grep -m1 "io.github.beehive-lab:jitllm:" <<<"$resolved" || true
if ! grep -q "io.github.beehive-lab:jitllm:$version-jdk22plus" <<<"$resolved"; then
    echo "fornax-jitllm does not resolve jitllm:$version-jdk22plus" >&2
    exit 1
fi

results=fornax-jitllm/build/test-results/test
rm -rf "$results"
echo
echo "== fornax-jitllm tests with $MODEL"
set +e
./gradlew "${gradle_args[@]}" :fornax-jitllm:test --rerun \
    "-PjitllmModel=$MODEL" "-PjitllmThinkingModel=$THINKING_MODEL"
status=$?
set -e

shopt -s nullglob
reports=("$results"/TEST-*.xml)
((${#reports[@]} > 0)) || { echo "No JUnit reports in $results; refusing to call the run a pass" >&2; exit 1; }

total=0 failed=0 skipped=0 gpu_tests=0 gpu_skipped=0
attr() { sed -n "s/.*<testsuite [^>]*$1=\"\([0-9]*\)\".*/\1/p" "$2" | head -1; }
for report in "${reports[@]}"; do
    t=$(attr tests "$report"); f=$(attr failures "$report"); e=$(attr errors "$report"); s=$(attr skipped "$report")
    total=$((total + t)); failed=$((failed + f + e)); skipped=$((skipped + s))
    if [[ $report == *JitLlmModelGpuTest.xml ]]; then gpu_tests=$t; gpu_skipped=$s; fi
done

echo
echo "fornax-jitllm: $total tests, $failed failed, $skipped skipped; JitLlmModelGpuTest: $gpu_tests run, $gpu_skipped skipped"
((status == 0)) || { echo "Gradle exited with status $status" >&2; exit "$status"; }
((failed == 0)) || { echo "$failed test(s) failed" >&2; exit 1; }
((gpu_tests > 0)) || { echo "JitLlmModelGpuTest did not run" >&2; exit 1; }
((gpu_skipped == 0)) || { echo "JitLlmModelGpuTest skipped $gpu_skipped test(s): every GPU test must run" >&2; exit 1; }
echo "Validated fornax-jitllm on jitllm $version with zero failures and every GPU test run"
