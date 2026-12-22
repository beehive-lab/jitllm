#!/usr/bin/env bash
set -euo pipefail

if [[ $# -ne 1 ]]; then
    echo "Usage: MODEL=/path/to/model.gguf $0 <langchain4j-checkout>" >&2
    exit 2
fi

langchain_dir=$(realpath "$1")
module_dir="${langchain_dir}/langchain4j-jitllm"

[[ -x "${langchain_dir}/mvnw" ]] || {
    echo "LangChain4j Maven wrapper not found: ${langchain_dir}/mvnw" >&2
    exit 2
}
[[ -d "$module_dir" ]] || {
    echo "LangChain4j jitllm module not found: $module_dir" >&2
    exit 2
}
[[ -n ${MODEL:-} && -f $MODEL ]] || {
    echo "MODEL must name an existing GGUF file" >&2
    exit 2
}
[[ -n ${TORNADOVM_HOME:-} && -x ${TORNADOVM_HOME}/bin/tornado ]] || {
    echo "TORNADOVM_HOME must name a valid TornadoVM SDK" >&2
    exit 2
}

java -version
"${TORNADOVM_HOME}/bin/tornado" --version

package=dev.langchain4j.model.jitllm
# These tests load a second model beside the one their class shares, and TornadoVM keeps the device
# memory of a closed model, so with a 4B model they run out of the 20GB budget in a shared JVM.
# Each runs in a JVM of its own.
default_parameters_tests="should_respect_maxOutputTokens_in_default_model_parameters
should_respect_common_parameters_wrapped_in_integration_specific_class_in_default_model_parameters"
sync_isolated="$default_parameters_tests
should_return_thinking_when_enabled"
streaming_isolated="$default_parameters_tests
should_propagate_user_exceptions_thrown_from_onCompleteResponse
should_propagate_user_exceptions_thrown_from_onPartialResponse
should_ignore_user_exceptions_thrown_from_onError"

log_file=$(mktemp)
trap 'rm -f "$log_file"' EXIT
total_started=0
total_failed=0

# run_part <name> <JUnit console selection>
run_part() {
    local maven_status started failed
    echo "=== $1"
    set +e
    (cd "$module_dir" && ../mvnw -B -P run-tests "-Dit.selection=$2") 2>&1 | tee "$log_file"
    maven_status=${PIPESTATUS[0]}
    set -e

    started=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests started[[:space:]]*\]$/\1/p' "$log_file" | tail -1)
    failed=$(sed -n 's/^\[[[:space:]]*\([0-9][0-9]*\) tests failed[[:space:]]*\]$/\1/p' "$log_file" | tail -1)
    if [[ -z $started || -z $failed ]]; then
        echo "$1: no JUnit summary (Maven status ${maven_status}); refusing to treat the run as successful" >&2
        exit 1
    fi
    if ((started == 0)); then
        echo "$1: JUnit discovered no runnable tests" >&2
        exit 1
    fi
    if ((maven_status != 0 && failed == 0)); then
        echo "$1: Maven/TornadoVM failed with status ${maven_status}" >&2
        exit "$maven_status"
    fi
    total_started=$((total_started + started))
    total_failed=$((total_failed + failed))
}

# run_class <IT class> <isolated tests>: the class without those tests, then each of them alone
run_class() {
    local test exclusions=""
    for test in $2; do
        exclusions+=" --exclude-methodname=.*${test}"
    done
    run_part "$1" "--select-class=${package}.$1${exclusions}"
    for test in $2; do
        run_part "$1.$test" "--select-class=${package}.$1 --include-methodname=.*${test}"
    done
}

run_part "unit tests" "--scan-classpath --include-classname=.*Test"
run_class JitLLMChatModelIT "$sync_isolated"
run_class JitLLMStreamingChatModelIT "$streaming_isolated"

echo "Ran ${total_started} tests, ${total_failed} failed"
if ((total_failed != 0)); then
    exit 1
fi
echo "Validated ${total_started} test(s) with zero failures"
