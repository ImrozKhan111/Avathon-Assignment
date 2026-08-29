"""Document tree — the structural record a chunk is cut from.

Chunking used to run regexes over flat text and hope. That fails in a specific way: a
heading and a wrapped body line are indistinguishable once the markup is gone, so 639 of 968
stored headings were body text, and a chunk knew its position in the file but not its place
in the document.

A tree fixes both. Sections nest, so every block carries the path that gets to it —

    ARTICLE II SUPPLY  ▸  2.03 Delivery  ▸  <paragraph>

— and the chunker cuts blocks rather than guessing boundaries. Every node keeps its
character span, so anything derived from it can be traced back to the source file.

TWO INPUTS, ONE OUTPUT. `from_html` uses the markup, which is what the boundaries actually
are. `from_text` is the fallback for a corpus already flattened, and it is strictly worse —
it infers boundaries the markup had stated. Both produce the same node shape so nothing
downstream cares which ran.
"""
from __future__ import annotations
import re
from dataclasses import dataclass, field

MAX_HEADING_CHARS = 80

# A heading line: a marker, then a short title. Anchored to a whole line and length-capped,
# because in a wrapped document a long "heading" is a body line that happens to start with a
# clause number.
_HEADING = re.compile(
    r"^\s{0,6}("
    r"(?:ARTICLE|Article|SECTION|Section|EXHIBIT|Exhibit|APPENDIX|Appendix|SCHEDULE)"
    r"\s+[0-9IVXLC]+(?:\.\d+)*"
    r"|[0-9]+(?:\.[0-9]+){0,3}"
    r")"
    r"[\s.:\-–—]*"
    r"([A-Z][A-Za-z0-9 ,&/'\"\-]{2,60}?)"
    r"\s*[.:]?\s*$")

# A title on its own line with no number at all — "RECITALS", "WITNESSETH".
_BARE_HEADING = re.compile(r"^\s{0,6}([A-Z][A-Z &'\-]{3,48})\s*:?\s*$")


@dataclass
class Node:
    kind: str                      # "section" | "paragraph" | "table"
    text: str
    start: int                     # character span in the source
    end: int
    level: int = 0                 # nesting depth for a section
    path: list[str] = field(default_factory=list)   # breadcrumb of enclosing sections

    @property
    def section_path(self) -> str:
        return " > ".join(self.path)


def heading_of(line: str) -> tuple[str, int] | None:
    """(title, depth) if this line is a heading. Depth comes from the numbering itself —
    "2.03" is deeper than "2", which is deeper than "ARTICLE II"."""
    m = _HEADING.match(line)
    if m:
        marker, title = m.group(1).strip(), m.group(2).strip()
        if len(f"{marker} {title}") > MAX_HEADING_CHARS:
            return None
        depth = marker.count(".") + (0 if marker[:1].isalpha() else 1)
        return f"{marker} {title}", depth
    m = _BARE_HEADING.match(line)
    if m:
        return m.group(1).strip(), 0
    return None


def from_text(text: str) -> list[Node]:
    """Blocks and sections inferred from a flattened document.

    The fallback path. Paragraphs are blank-line separated where the source kept blank
    lines, and headings are recognised per line — both of which the markup stated outright
    before it was discarded.
    """
    nodes: list[Node] = []
    stack: list[tuple[int, str]] = []          # (depth, title)
    pos = 0
    buf: list[str] = []
    buf_start = 0

    def flush(end: int) -> None:
        nonlocal buf, buf_start
        body = "\n".join(buf).strip()
        if body:
            nodes.append(Node("paragraph", body, buf_start, end,
                              path=[t for _d, t in stack]))
        buf = []

    for line in text.splitlines(keepends=True):
        stripped = line.strip()
        head = heading_of(stripped) if stripped else None
        if head:
            flush(pos)
            title, depth = head
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, title))
            nodes.append(Node("section", title, pos, pos + len(line), level=depth,
                              path=[t for _d, t in stack]))
            buf_start = pos + len(line)
        elif not stripped:
            flush(pos)
            buf_start = pos + len(line)
        else:
            if not buf:
                buf_start = pos
            buf.append(stripped)
        pos += len(line)
    flush(pos)
    return nodes


def blocks(nodes: list[Node]) -> list[Node]:
    """Content nodes only — sections are the skeleton, not the text."""
    return [n for n in nodes if n.kind != "section"]


def outline(nodes: list[Node], limit: int = 20) -> list[str]:
    return [f"{'  ' * n.level}{n.text}" for n in nodes if n.kind == "section"][:limit]
