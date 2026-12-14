#!/usr/bin/env bash
# Show which jitllm, Spring AI, Spring Boot and TornadoVM versions each part of the Spring AI
# integration names, next to the latest releases on Maven Central, so a bump knows what is stale.
#
#   check-versions.sh <jitllm-checkout> [spring-ai-checkout] [examples-checkout]
#
# The spring-ai checkout is spring-projects/spring-ai (the community docs page); the examples
# checkout is mikepapadim/jitllm-spring-ai-examples. Both are optional.
set -euo pipefail

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <jitllm-checkout> [spring-ai-checkout] [examples-checkout]" >&2
    exit 2
fi
jitllm=$(realpath "$1")
spring_ai=${2:+$(realpath "$2")}
examples=${3:+$(realpath "$3")}
central=https://repo1.maven.org/maven2

latest() {
    curl -fsS "$central/$1/maven-metadata.xml" | sed -n 's:.*<release>\(.*\)</release>.*:\1:p'
}
property() {
    sed -n "s:.*<$2>\\([^<]*\\)</$2>.*:\\1:p" "$1" | head -1
}

pom="$jitllm/spring-ai/pom.xml"
[[ -f $pom ]] || { echo "Not a jitllm checkout with spring-ai/: $jitllm" >&2; exit 2; }

jitllm_latest=$(curl -fsS "$central/io/github/beehive-lab/jitllm/maven-metadata.xml" |
    grep -oE '<version>[0-9]+\.[0-9]+\.[0-9]+-jdk22plus</version>' |
    sed -E 's:</?version>::g; s:-jdk22plus::' | sort -V | tail -1)

printf '%-44s %s\n' "Maven Central, latest" ""
printf '  %-42s %s\n' "jitllm" "$jitllm_latest"
printf '  %-42s %s\n' "spring-ai-bom" "$(latest org/springframework/ai/spring-ai-bom)"
printf '  %-42s %s\n' "spring-boot-dependencies" "$(latest org/springframework/boot/spring-boot-dependencies)"
printf '  %-42s %s\n' "tornado-api" "$(latest io/github/beehive-lab/tornado-api | sed 's/-jdk[0-9a-z]*$//')"

printf '%-44s\n' "jitllm spring-ai/pom.xml"
printf '  %-42s %s\n' "revision (next release)" "$(property "$pom" revision)"
printf '  %-42s %s\n' "spring-ai.version" "$(property "$pom" spring-ai.version)"
printf '  %-42s %s\n' "spring-boot.version" "$(property "$pom" spring-boot.version)"
printf '  %-42s %s\n' "tornadovm.release.version" "$(property "$pom" tornadovm.release.version)"

if [[ -n $spring_ai ]]; then
    chat="$spring_ai/spring-ai-docs/src/main/antora/modules/ROOT/pages/integrations/models/jitllm/chat.adoc"
    [[ -f $chat ]] || { echo "No jitLLM chat page in $spring_ai" >&2; exit 2; }
    printf '%-44s\n' "spring-projects/spring-ai docs (chat.adoc)"
    printf '  %-42s %s\n' "jitllm coordinates" \
        "$(grep -oE "(jitllm-spring-ai[a-z-]*(</artifactId>)?[^0-9]*|beehive-lab:jitllm[a-z-]*:)[0-9]+\.[0-9]+\.[0-9]+-jdk22plus" "$chat" |
            grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | sort -u | tr '\n' ' ')"
    printf '  %-42s %s\n' "tornado-api" \
        "$(grep -A1 '<artifactId>tornado-api</artifactId>' "$chat" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | sort -u | tr '\n' ' ')"
    printf '  %-42s %s\n' "spring-ai-bom" \
        "$(grep -A1 '<artifactId>spring-ai-bom</artifactId>' "$chat" | grep -oE '[0-9]+\.[0-9]+\.[0-9]+' | sort -u | tr '\n' ' ')"
fi

if [[ -n $examples ]]; then
    printf '%-44s\n' "jitllm-spring-ai-examples pom.xml"
    printf '  %-42s %s\n' "jitllm.version" "$(property "$examples/pom.xml" jitllm.version)"
    printf '  %-42s %s\n' "spring-ai.version" "$(property "$examples/pom.xml" spring-ai.version)"
    printf '  %-42s %s\n' "spring-boot.version" "$(property "$examples/pom.xml" spring-boot.version)"
fi
