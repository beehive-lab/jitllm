#!/usr/bin/env python3
"""Point the Spring AI community docs page and the examples app at a published jitllm release.

    bump-published-version.py <jitllm-checkout> <version> [--spring-ai DIR] [--examples DIR]

Every version comes from the release tag (jitllm-v<version>): the jitllm version itself, and the
Spring AI, Spring Boot and TornadoVM releases its spring-ai/pom.xml was built and tested against.
It rewrites, in place:

  --spring-ai  spring-projects/spring-ai: integrations/models/jitllm/chat.adoc (the jitllm,
               tornado-api and spring-ai-bom coordinates, and the tested-against versions)
  --examples   mikepapadim/jitllm-spring-ai-examples: pom.xml (jitllm.version, spring-ai.version,
               spring-boot.version), run.sh and README.md (the TornadoVM release)

It changes no other file, commits nothing and pushes nothing; review the diff it prints.
"""

import argparse
import re
import subprocess
import sys
from pathlib import Path

CHAT = "spring-ai-docs/src/main/antora/modules/ROOT/pages/integrations/models/jitllm/chat.adoc"
VERSION = r"[0-9]+\.[0-9]+\.[0-9]+"


def tag_property(jitllm: Path, tag: str, path: str, name: str) -> str:
    pom = subprocess.run(["git", "-C", str(jitllm), "show", f"{tag}:{path}"],
                         check=True, capture_output=True, text=True).stdout
    m = re.search(rf"<{re.escape(name)}>({VERSION})</{re.escape(name)}>", pom)
    if not m:
        sys.exit(f"{tag}:{path} has no <{name}> release version")
    return m.group(1)


def rewrite(path: Path, edits) -> None:
    text = path.read_text()
    new = text
    for pattern, replacement in edits:
        new = re.sub(pattern, replacement, new)
    if new != text:
        path.write_text(new)
        print(f"updated {path}")
    else:
        print(f"unchanged {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("jitllm", type=Path, help="jitllm checkout (with the release tag fetched)")
    parser.add_argument("version", help="the published jitllm release, X.Y.Z")
    parser.add_argument("--spring-ai", type=Path, help="spring-projects/spring-ai checkout")
    parser.add_argument("--examples", type=Path, help="jitllm-spring-ai-examples checkout")
    args = parser.parse_args()

    if not re.fullmatch(VERSION, args.version):
        sys.exit("version must be X.Y.Z")
    if not args.spring_ai and not args.examples:
        sys.exit("nothing to do: pass --spring-ai and/or --examples")
    tag = f"jitllm-v{args.version}"
    subprocess.run(["git", "-C", str(args.jitllm), "fetch", "-q", "--tags", "origin"], check=False)
    spring_ai_version = tag_property(args.jitllm, tag, "spring-ai/pom.xml", "spring-ai.version")
    spring_boot_version = tag_property(args.jitllm, tag, "spring-ai/pom.xml", "spring-boot.version")
    tornadovm = tag_property(args.jitllm, tag, "spring-ai/pom.xml", "tornadovm.release.version")
    print(f"{tag}: Spring AI {spring_ai_version}, Spring Boot {spring_boot_version}, TornadoVM {tornadovm}")
    v = args.version

    if args.spring_ai:
        chat = args.spring_ai / CHAT
        if not chat.is_file():
            sys.exit(f"no jitLLM chat page at {chat}")
        rewrite(chat, [
            # Maven: a jitllm artifact's <version>, and the JDK 21 hint beside it.
            (rf"(<artifactId>jitllm[a-z-]*</artifactId>\s*<version>){VERSION}(-jdk22plus</version>\s*<!-- ){VERSION}(-jdk21)",
             rf"\g<1>{v}\g<2>{v}\g<3>"),
            # Gradle: io.github.beehive-lab:jitllm...:X.Y.Z-jdk22plus
            (rf"(io\.github\.beehive-lab:jitllm[a-z-]*:){VERSION}(-jdk)", rf"\g<1>{v}\g<2>"),
            # tornado-api, from the TornadoVM release jitllm was built against.
            (rf"(<artifactId>tornado-api</artifactId>\s*<version>){VERSION}(-jdk22plus</version>\s*<!-- ){VERSION}(-jdk21)",
             rf"\g<1>{tornadovm}\g<2>{tornadovm}\g<3>"),
            (rf"(<artifactId>spring-ai-bom</artifactId>\s*<version>){VERSION}", rf"\g<1>{spring_ai_version}"),
            (rf"(platform\('org\.springframework\.ai:spring-ai-bom:){VERSION}", rf"\g<1>{spring_ai_version}"),
            # The prerequisites line. "the first release with the integration" describes 3.1.1 only.
            (rf"jitLLM `(?!{re.escape(v)}`){VERSION}`(, the first release with the integration,)?", f"jitLLM `{v}`"),
            (rf"Spring Boot `{VERSION}` and Spring AI `{VERSION}`",
             f"Spring Boot `{spring_boot_version}` and Spring AI `{spring_ai_version}`"),
        ])

    if args.examples:
        rewrite(args.examples / "pom.xml", [
            (rf"(<jitllm\.version>){VERSION}", rf"\g<1>{v}"),
            (rf"(<spring-ai\.version>){VERSION}", rf"\g<1>{spring_ai_version}"),
            (rf"(<spring-boot\.version>){VERSION}", rf"\g<1>{spring_boot_version}"),
        ])
        rewrite(args.examples / "run.sh", [(rf"(-Djitllm\.version=){VERSION}", rf"\g<1>{v}")])
        rewrite(args.examples / "README.md", [
            (rf"(tornadovm-){VERSION}(-jdk)", rf"\g<1>{tornadovm}\g<2>"),
            (rf"(tornado-api:){VERSION}(-jdk)", rf"\g<1>{tornadovm}\g<2>"),
            (rf"(`){VERSION}(-jdk21` on JDK 21)", rf"\g<1>{tornadovm}\g<2>"),
        ])

    for repo in filter(None, [args.spring_ai, args.examples]):
        subprocess.run(["git", "-C", str(repo), "--no-pager", "diff", "--stat"], check=False)


if __name__ == "__main__":
    main()
