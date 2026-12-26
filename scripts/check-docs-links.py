#!/usr/bin/env python3
"""Check relative links, anchors and images in every tracked Markdown file.

    python3 scripts/check-docs-links.py              # the whole repository
    python3 scripts/check-docs-links.py README.md    # only links written in these files
    python3 scripts/check-docs-links.py --self-test  # check the checker itself

Needs Python 3.11+ and git, nothing else. Exit code: 0 = no broken links, 1 = broken links
(printed as ``file:line: message``), 2 = usage error.

What counts as broken:

* a relative link, image, ``href``, ``src`` or ``srcset`` whose target is not tracked by git. A
  file that only exists on your disk is missing on GitHub too. Names are case-sensitive.
* a ``#fragment`` that matches no heading (GitHub's slug rules, including ``-1`` suffixes for
  repeated headings) and no ``id``/``name`` attribute in the target Markdown file.

External URLs are not requested. Links inside code blocks, code spans and comments are ignored.
"""

from __future__ import annotations

import argparse
import posixpath
import re
import subprocess
import sys
import tempfile
import unicodedata
from pathlib import Path
from urllib.parse import unquote

FENCE = re.compile(r"^[ \t]*(?:>[ \t]*)*(?:(?:[-*+]|\d+[.)])[ \t]+)?(`{3,}|~{3,})(.*)$")
COMMENT = re.compile(r"<!--.*?-->", re.DOTALL)
CODE_SPAN = re.compile(r"(?<!`)(`+)(?!`)(.+?)(?<!`)\1(?!`)", re.DOTALL)
INLINE_LINK = re.compile(
    r"\]\(\s*(<[^<>\n]*>|(?:[^()\s\\]|\\.|\([^()\s]*\))+)"
    r"(?:\s+(?:\"[^\"]*\"|'[^']*'|\([^()]*\)))?\s*\)"
)
REFERENCE = re.compile(
    r"^ {0,3}\[(?!\^)[^\]\n]+\]:[ \t]*(<[^<>\n]*>|\S+)", re.MULTILINE
)
HTML_ATTR = re.compile(
    r"<[a-zA-Z][^<>]*?\s(href|src|srcset)\s*=\s*(\"[^\"]*\"|'[^']*')"
)
EXPLICIT_ID = re.compile(r"<[a-zA-Z][^<>]*?\s(?:id|name)\s*=\s*[\"']([^\"']+)[\"']")
ATX_HEADING = re.compile(r"^ {0,3}#{1,6}(?:[ \t]+(.*?))?(?:[ \t]+#+)?[ \t]*$")
SETEXT_UNDERLINE = re.compile(r"^ {0,3}(?:=+|-+)[ \t]*$")
NOT_PARAGRAPH = re.compile(
    r"^\s*(?:$|[#>|<]|[-*+][ \t]|\d+[.)][ \t]|(?:[-*_][ \t]*){3,}$)"
)
HTML_HEADING = re.compile(r"<h([1-6])\b[^>]*>(.*?)</h\1>", re.DOTALL | re.IGNORECASE)
EXTERNAL = re.compile(r"^(?:[a-zA-Z][a-zA-Z0-9+.-]*:|//)")
LINE_ANCHOR = re.compile(r"^L(\d+)(?:C\d+)?(?:-L(\d+)(?:C\d+)?)?$")


def _blank(match: re.Match[str]) -> str:
    """Spaces instead of the matched text; newlines stay so line numbers do not move."""
    return re.sub(r"[^\n]", " ", match.group(0))


def strip_code_blocks(text: str) -> str:
    """Blank out fenced code blocks and HTML comments."""
    lines, fence = [], ""
    for line in text.split("\n"):
        found = FENCE.match(line)
        if fence:
            closing = (
                found
                and found.group(1).startswith(fence)
                and not found.group(2).strip()
            )
            fence = "" if closing else fence
            lines.append("")
        elif found and not (found.group(1)[0] == "`" and "`" in found.group(2)):
            fence = found.group(1)
            lines.append("")
        else:
            lines.append(line)
    return COMMENT.sub(_blank, "\n".join(lines))


def slugify(heading: str) -> str:
    """GitHub's anchor for a heading: rendered text, lower case, no punctuation, dashes."""
    parts = re.split(r"(`+[^`]+`+)", heading)  # keep code spans literally
    for i, part in enumerate(parts):
        if part.startswith("`"):
            parts[i] = part.strip("`").strip()
            continue
        part = re.sub(r"!\[[^\]]*\]\([^)]*\)", "", part)  # images have no text
        part = re.sub(
            r"\[([^\]]*)\](?:\([^)]*\)|\[[^\]]*\])", r"\1", part
        )  # links keep theirs
        part = re.sub(r"</?[a-zA-Z][^>]*>", "", part)
        part = re.sub(r"(\*{1,3}|~~)(?=\S)(.+?)(?<=\S)\1", r"\2", part)
        part = re.sub(r"(?<!\w)(_{1,3})(?=\S)(.+?)(?<=\S)\1(?!\w)", r"\2", part)
        parts[i] = re.sub(r"\\([!-/:-@\[-`{-~])", r"\1", part)
    text = "".join(parts).strip().lower()
    kept = (
        c
        for c in text
        if c in " -"
        or unicodedata.category(c)[0] in "LM"
        or unicodedata.category(c) in ("Nd", "Pc")
    )
    return "".join(kept).replace(" ", "-")


def anchors(text: str) -> set[str]:
    """Every fragment that works in a Markdown document."""
    body = strip_code_blocks(text)
    lines = body.split("\n")
    headings: list[tuple[int, str]] = []
    for i, line in enumerate(lines):
        if atx := ATX_HEADING.match(line):
            headings.append((i, atx.group(1) or ""))
        elif (
            i and SETEXT_UNDERLINE.match(line) and not NOT_PARAGRAPH.match(lines[i - 1])
        ):
            headings.append((i - 1, lines[i - 1]))
    for html in HTML_HEADING.finditer(body):
        headings.append(
            (body.count("\n", 0, html.start()), " ".join(html.group(2).split()))
        )

    seen: dict[str, int] = {}
    for _, heading in sorted(headings, key=lambda h: h[0]):
        base = slug = slugify(heading)
        while slug in seen:  # repeated headings get -1, -2, …
            seen[base] += 1
            slug = f"{base}-{seen[base]}"
        seen[slug] = 0
    return set(seen) | set(EXPLICIT_ID.findall(CODE_SPAN.sub(_blank, body)))


def links(text: str) -> list[tuple[int, str]]:
    """``(line, target)`` for every link and image written in a Markdown document."""
    body = CODE_SPAN.sub(_blank, strip_code_blocks(text))
    found = [(m.start(1), m.group(1)) for m in INLINE_LINK.finditer(body)]
    found += [(m.start(1), m.group(1)) for m in REFERENCE.finditer(body)]
    for m in HTML_ATTR.finditer(body):
        value = m.group(2)[1:-1]
        if m.group(1) == "srcset":
            found += [
                (m.start(2), part.split()[0])
                for part in value.split(",")
                if part.split()
            ]
        else:
            found.append((m.start(2), value))
    return [
        (body.count("\n", 0, at) + 1, t.strip("<>").strip()) for at, t in sorted(found)
    ]


def check(root: Path, tracked: set[str], sources: list[str]) -> tuple[int, list[str]]:
    """Number of relative links checked, and one message per broken link."""
    folders = {"."}
    for name in tracked:
        while name := posixpath.dirname(name):
            folders.add(name)
    texts: dict[str, str] = {}
    cache: dict[str, set[str]] = {}
    problems: list[str] = []
    checked = 0

    def read(name: str) -> str:
        if name not in texts:
            texts[name] = (root / name).read_text(encoding="utf-8", errors="replace")
        return texts[name]

    def problem(source: str, target: str) -> str | None:
        path, _, fragment = target.partition("#")
        path = unquote(path.partition("?")[0]).replace("\\", "")
        fragment = unquote(fragment)
        if not path:
            resolved = source
        elif path.startswith("/"):  # GitHub resolves these from the repository root
            resolved = posixpath.normpath(path.lstrip("/") or ".")
        else:
            resolved = posixpath.normpath(
                posixpath.join(posixpath.dirname(source), path)
            )
        if resolved == ".." or resolved.startswith("../"):
            return "points outside the repository"
        if resolved not in tracked and resolved not in folders:
            by_case = {name.lower(): name for name in tracked}.get(resolved.lower())
            if by_case:
                return f"differs in case from {by_case}"
            if (root / resolved).exists():
                return "exists on disk but is not tracked by git (git add it?)"
            return f"no such file: {resolved}"
        if not fragment:
            return None
        if resolved in folders:  # GitHub shows the folder's README
            resolved = posixpath.normpath(posixpath.join(resolved, "README.md"))
            if resolved not in tracked:
                return "has an anchor, but the folder has no README.md"
        if resolved.lower().endswith(".md"):
            if resolved not in cache:
                cache[resolved] = anchors(read(resolved))
            if fragment not in cache[resolved]:
                return f"no heading or id '{fragment}' in {resolved}"
        elif (line := LINE_ANCHOR.match(fragment)) and (
            int(line.group(2) or line.group(1)) > read(resolved).count("\n") + 1
        ):
            return f"{resolved} has fewer lines"
        return None

    for source in sorted(sources):
        for line, target in links(read(source)):
            if not target or EXTERNAL.match(target):
                continue
            checked += 1
            if message := problem(source, target):
                problems.append(f"{source}:{line}: {target}: {message}")
    return checked, problems


def self_test() -> None:
    """A few documents with known good and broken links."""
    slugs = {
        "11. Users & API keys": "11-users--api-keys",
        "Docker setup — Windows": "docker-setup--windows",
        "`driftwise dev` and **bold_text**": "driftwise-dev-and-bold_text",
        "See [the guide](x.md), v1.0": "see-the-guide-v10",
        "🚀 Über uns": "-über-uns",
    }
    for heading, expected in slugs.items():
        assert slugify(heading) == expected, (heading, slugify(heading), expected)

    documents = {
        "README.md": (
            "# Title\n\n## Same\n\n## Same\n\nSetext heading\n---\n\n"
            '<a id="custom"></a> `[code](nowhere.md)` <!-- [hidden](nowhere.md) -->\n\n'
            "```md\n[fenced](nowhere.md)\n## Not a heading\n```\n\n"
            "[ok](docs/a.md#the-end) [ok](#same-1) [ok](#setext-heading) [ok](#custom)\n"
            "[ok](docs/) [ok](/docs/a.md) [ok](https://example.com/x.md) ![ok](docs/pic%20one.png)\n"
            '<picture><source srcset="docs/pic%20one.png 2x"><img src="docs/none.png"></picture>\n'
            "[bad](#same-2) [bad](#not-a-heading)\n[bad](docs/A.md)\n\n[ref]: docs/gone.md 'Title'\n"
        ),
        "docs/a.md": (
            "# A\n\n[up](../README.md#title) [out](../../x)\n[self](a.md#nope)\n\n"
            "### The end\n[ok](run.py#L2) [bad](run.py#L9)\n"
        ),
        "docs/run.py": "one\ntwo\n",
        "docs/pic one.png": "",
    }
    expected_problems = [
        "README.md:19: docs/none.png: no such file: docs/none.png",
        "README.md:20: #same-2: no heading or id 'same-2' in README.md",
        "README.md:20: #not-a-heading: no heading or id 'not-a-heading' in README.md",
        "README.md:21: docs/A.md: differs in case from docs/a.md",
        "README.md:23: docs/gone.md: no such file: docs/gone.md",
        "docs/a.md:3: ../../x: points outside the repository",
        "docs/a.md:4: a.md#nope: no heading or id 'nope' in docs/a.md",
        "docs/a.md:7: run.py#L9: docs/run.py has fewer lines",
    ]
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        for name, text in documents.items():
            (root / name).parent.mkdir(parents=True, exist_ok=True)
            (root / name).write_text(text, encoding="utf-8")
        checked, problems = check(root, set(documents), ["README.md", "docs/a.md"])
    assert problems == expected_problems, "\n".join(["got:", *problems])
    assert checked == 18, checked


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check links in the tracked Markdown files."
    )
    parser.add_argument(
        "files", nargs="*", help="Markdown files to check (default: all tracked)"
    )
    parser.add_argument(
        "--self-test", action="store_true", help="test the checker and exit"
    )
    args = parser.parse_args()
    if args.self_test:
        self_test()
        print("check-docs-links: self-test passed")
        return 0

    root = Path(__file__).resolve().parent.parent
    listing = subprocess.run(
        ["git", "ls-files", "-z"], cwd=root, capture_output=True, check=True
    ).stdout.decode("utf-8")
    # A file deleted on disk but not yet committed is gone as far as links are concerned.
    tracked = {name for name in listing.split("\0") if name and (root / name).exists()}
    sources = [name for name in tracked if name.lower().endswith(".md")]
    if args.files:
        wanted = set()
        for name in args.files:
            path = Path(name).resolve()
            if (
                not path.is_relative_to(root)
                or path.relative_to(root).as_posix() not in sources
            ):
                parser.error(f"not a tracked Markdown file: {name}")
            wanted.add(path.relative_to(root).as_posix())
        sources = sorted(wanted)

    checked, problems = check(root, tracked, sources)
    for message in problems:
        print(message)
    print(
        f"{checked} relative links in {len(sources)} Markdown files, {len(problems)} broken"
    )
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
