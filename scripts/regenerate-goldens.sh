#!/usr/bin/env bash
#
# Regenerate the committed golden logits (T1.4).
#
# Goldens are NEVER regenerated automatically on failure. Running this is a deliberate act, and
# the resulting commit must change nothing else and must say why in its message.
#
# Requires: a working device, the pinned model fixtures under $JITLLM_TEST_MODELS (or
# ~/.jitllm/test-models), and TornadoVM: the copy ./mvnw package stages from Maven Central in
# target/tornadovm, or the SDK at TORNADOVM_HOME (scripts/tornadovm.sh). The script builds the way
# target/ was last built: after a -Dtornadovm.sdk build (classes but no target/tornadovm) it keeps
# the SDK; MAVEN_ARGS=-Dtornadovm.sdk asks for it from a clean tree. JITLLM_BACKEND picks the staged
# backend; the goldens are recorded on CUDA.
#
set -euo pipefail

cd "$(dirname "$0")/.."
. scripts/tornadovm.sh

# Refuse to run against a dirty tree: the generating commit is written into the metadata, so it
# has to actually describe the code that produced the numbers.
if ! git diff --quiet HEAD -- . ; then
  echo "error: working tree has uncommitted tracked changes; commit or stash them first" >&2
  git status --short --untracked-files=no >&2
  exit 1
fi

COMMIT=$(git rev-parse HEAD)
echo "generating goldens at commit $COMMIT"

# Keep the TornadoVM target/ was built with: rebuilding in the default mode would re-stage Maven
# Central's TornadoVM and record the goldens on it, behind the back of whoever built for the SDK.
SOURCE_ARGS=()
if [ -d target/classes ] && [ ! -f target/tornadovm/tornadovm.properties ] && [ -n "${TORNADOVM_HOME:-}" ]; then
  SOURCE_ARGS=(-Dtornadovm.sdk)
fi
./mvnw -q -B ${SOURCE_ARGS[@]+"${SOURCE_ARGS[@]}"} test-compile
tornadovm_resolve "$PWD" || exit 1
echo "TornadoVM: $TORNADOVM_SOURCE $TORNADOVM_VERSION ${TORNADOVM_BACKEND:+($TORNADOVM_BACKEND) }via $TORNADOVM_ARGFILE"

CP_FILE=$(mktemp)
trap 'rm -f "$CP_FILE"' EXIT
# TornadoVM comes from the argument file's module path, never the class path: the drivers'
# service files on the class path would start backends the argument file left out.
./mvnw -q -B ${SOURCE_ARGS[@]+"${SOURCE_ARGS[@]}"} dependency:build-classpath -Dmdep.outputFile="$CP_FILE" \
  -Dmdep.includeScope=test -DexcludeGroupIds=io.github.beehive-lab

CLASSPATH="target/classes:target/test-classes:$(cat "$CP_FILE")"

# recover.bailout=False is mandatory: with the default TRUE a failed kernel silently falls back to
# sequential Java and would produce a wrong golden instead of an error (capability C4).
# jitllm.deviceSample=false keeps the full logits row crossing to the host, which is what is hashed.
# The backend priorities pin CUDA: a multi-backend SDK defaults to OpenCL, and a golden recorded on
# one backend is not the tuple the other one runs. They are no-ops on an OpenCL-only SDK, and on the
# staged copy, which starts one backend only.
java "@$TORNADOVM_ARGFILE" \
  --add-modules jdk.incubator.vector \
  -Dtornado.recover.bailout=False \
  -Djitllm.deviceSample=false \
  -Dtornado.device.memory=12GB \
  -Dtornado.cuda.priority=100 \
  -Dtornado.opencl.priority=0 \
  -Dgolden.commit="$COMMIT" \
  -cp "$CLASSPATH" \
  org.beehive.jitllm.golden.GenerateGoldens

echo
echo "Goldens written. Review the diff, then commit them on their own:"
echo "  git add src/test/resources/goldens && git commit"
