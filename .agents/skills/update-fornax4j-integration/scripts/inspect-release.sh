#!/usr/bin/env bash
# Compares the jitllm API that Fornax4j uses, in the version it pins and in a new one.
#
#   inspect-release.sh <new-version> <fornax4j-checkout>
#
# Downloads jitllm:<version>-jdk22plus (the only line Fornax4j depends on) for both versions, checks
# the new jar's class-file version, prints the TornadoVM release its POM names, and diffs
# `javap -public` of every org.beehive.jitllm type (and its nested types) that Fornax4j's Java
# sources name. The pinned version is jitllmVersion in gradle.properties; OLD_VERSION overrides it.
# MAVEN_REPOSITORY_URL picks another repository (file://$HOME/.m2/repository for a local build).
# Exits 1 when a type Fornax4j uses is missing from the new jar.
set -euo pipefail

if [[ $# -ne 2 || ! $1 =~ ^[0-9]+\.[0-9]+\.[0-9]+([.-][0-9A-Za-z.-]+)?$ ]]; then
    echo "Usage: $0 <jitllm-version> <fornax4j-checkout>" >&2
    exit 2
fi
for command in curl javap jar diff; do
    command -v "$command" >/dev/null || { echo "Required command not found: $command" >&2; exit 2; }
done

new_version=$1
fornax_dir=$(cd "$2" && pwd)
[[ -f $fornax_dir/gradle.properties && -d $fornax_dir/fornax-jitllm ]] || {
    echo "Not a fornax4j checkout with fornax-jitllm: $fornax_dir" >&2
    exit 2
}
old_version=${OLD_VERSION:-$(sed -n 's/^jitllmVersion=\(.*\)$/\1/p' "$fornax_dir/gradle.properties" | head -1)}
[[ -n $old_version ]] || { echo "No jitllmVersion in $fornax_dir/gradle.properties; set OLD_VERSION" >&2; exit 2; }

repository_url=${MAVEN_REPOSITORY_URL:-https://repo.maven.apache.org/maven2}
work=$(mktemp -d)
trap 'rm -rf "$work"' EXIT

fetch() {   # fetch <version> <ext>
    local v="$1-jdk22plus"
    curl --fail --silent --show-error --location \
        "$repository_url/io/github/beehive-lab/jitllm/$v/jitllm-$v.$2" --output "$work/jitllm-$v.$2"
}
fetch "$old_version" jar
fetch "$new_version" jar
fetch "$new_version" pom
old_jar=$work/jitllm-$old_version-jdk22plus.jar
new_jar=$work/jitllm-$new_version-jdk22plus.jar

major=$(javap -verbose -classpath "$new_jar" org.beehive.jitllm.api.LocalModels | awk '/major version:/ { print $3; exit }')
if [[ $major != 66 ]]; then
    echo "jitllm-$new_version-jdk22plus has class-file version $major; Fornax4j (--release 22) needs 66" >&2
    exit 1
fi
echo "jitllm $old_version -> $new_version (-jdk22plus, class major $major)"

tornadovm=$(sed -n 's|.*<tornadovm.release.version>\(.*\)</tornadovm.release.version>.*|\1|p' \
    "$work/jitllm-$new_version-jdk22plus.pom" | head -1)
echo "TornadoVM release in its POM: ${tornadovm:-not found}"
echo "  Fornax4j's worker needs a TornadoVM SDK of that release (or newer) for JDK 22+."
echo

# Every jitllm type Fornax4j's Java names: imports, static imports and fully qualified uses.
types=$(grep -rhoE 'org\.beehive\.jitllm(\.[a-z][a-z0-9_]*)+\.[A-Z][A-Za-z0-9_]*' \
    --include='*.java' "$fornax_dir" | sort -u)
[[ -n $types ]] || { echo "Fornax4j's sources name no org.beehive.jitllm type" >&2; exit 1; }
echo "Types Fornax4j uses: $(wc -l <<<"$types" | tr -d ' ')"
grep -rlE 'org\.beehive\.jitllm\.' --include='*.java' "$fornax_dir" | sed "s|^$fornax_dir/|  |"
echo

jar tf "$old_jar" >"$work/old.list"
jar tf "$new_jar" >"$work/new.list"

missing=0
changed=0
for type in $types; do
    path=${type//./\/}
    if ! grep -qx "$path.class" "$work/new.list"; then
        echo "MISSING in $new_version: $type"
        missing=$((missing + 1))
        continue
    fi
    # the type and its nested types (Builder, records, enums), as javap names them
    classes=$( { grep -E "^$path(\\\$[A-Za-z0-9_]+)*\.class$" "$work/old.list" "$work/new.list" -h || true; } \
        | sed 's|\.class$||; s|/|.|g' | sort -u)
    for class in $classes; do
        javap -public -classpath "$old_jar" "$class" 2>/dev/null | grep -v '^Compiled from' >"$work/old.txt" || true
        javap -public -classpath "$new_jar" "$class" 2>/dev/null | grep -v '^Compiled from' >"$work/new.txt" || true
        if [[ ! -s $work/old.txt ]]; then
            echo "=== $class (not in $old_version)"
            cat "$work/new.txt"
            changed=$((changed + 1))
        elif ! diff -q "$work/old.txt" "$work/new.txt" >/dev/null; then
            echo "=== $class"
            diff -u --label "$old_version" --label "$new_version" "$work/old.txt" "$work/new.txt" | tail -n +3 || true
            changed=$((changed + 1))
        fi
    done
done

echo
echo "Changed classes: $changed; missing types: $missing"
((missing == 0)) || exit 1
