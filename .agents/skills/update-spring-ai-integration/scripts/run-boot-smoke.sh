#!/usr/bin/env bash
# Builds the Spring Boot smoke app against the locally installed jitllm Spring AI starter and runs
# it on the GPU through TornadoVM. Install jitllm and the nested build first, with the same JDK:
#   ./mvnw -q install -DskipTests && ./mvnw -q -f spring-ai/pom.xml install -DskipTests
set -euo pipefail

if [[ $# -ne 3 ]]; then
    echo "Usage: $0 <java-home> <tornadovm-home> <model.gguf>" >&2
    exit 2
fi

export JAVA_HOME=$(realpath "$1") TORNADOVM_HOME=$(realpath "$2") MODEL=$(realpath "$3")
export PATH="$JAVA_HOME/bin:$TORNADOVM_HOME/bin:$PATH"

app=$(mktemp -d)
trap 'rm -rf "$app"' EXIT
cp -r "$(dirname "$0")/boot-smoke/." "$app"

repo=$(cd "$(dirname "$0")/../../../.." && pwd)
# The version the nested build resolves on this JDK (-jdk21 on JDK 21, -jdk22plus on 22+).
version=$("$repo/mvnw" -q -f "$repo/spring-ai/pom.xml" help:evaluate -Dexpression=project.version -DforceStdout)
preview=""
if java -version 2>&1 | grep -q '"21\.'; then
    preview="--enable-preview"
fi

"$repo/mvnw" -B -q -f "$app/pom.xml" -Djitllm.version="$version" package dependency:build-classpath -Dmdep.outputFile="$app/cp.txt"
tr ':' '\n' < "$app/cp.txt" | grep '/jitllm-' | xargs -n1 basename

output=$("$TORNADOVM_HOME/bin/tornado" \
    --jvm="-Duse.tornadovm=true $preview --add-modules jdk.incubator.vector -Dtornado.device.memory=20GB -Xmx8g" \
    -cp "$app/target/classes:$(cat "$app/cp.txt")" demo.DemoApplication 2>&1)
echo "$output" | grep -E '^\[(call|meta|stream|tool|tools)\]' || true

for expected in '^\[call\] .+' '^\[meta\] .*on-gpu=true' '^\[stream\] .+' '^\[tool\] getWeather' '^\[tools\] .*[Ss]unny'; do
    if ! grep -Eq "$expected" <<< "$output"; then
        echo "Smoke app output is missing: $expected" >&2
        echo "$output" | tail -40 >&2
        exit 1
    fi
done
echo "Smoke app passed"
