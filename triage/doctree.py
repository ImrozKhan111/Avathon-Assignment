"""Document tree — the structural record a chunk is cut from.

Chunking used to run regexes over flat text and hope. That fails in a specific way: a
heading and a wrapped body line are indistinguishable once the markup is gone, so 639 of 968
stored headings were body text, and a chunk knew its position in the file but not its place
in the document.

A tree fixes both. Sections nest, so every block carries the path that gets to it —

    ARTICLE II SUPPLY  ▸  2.03 Delivery  ▸  <paragraph>

— and the chunker cuts blocks rather than guessing boundaries. Every node keeps its
character span, so anything derived from it can be traced back to the source file.

TWO INPUTS, ONE OUTPUT. `from_html` reads the markup, which is where the boundaries actually
are: a `<p>` IS a paragraph and an `<h2>` IS a heading, so nothing has to be inferred.
`from_text` is the fallback for a document whose markup was not kept, and it is strictly
worse — it guesses at boundaries the markup had stated outright. Both return the same nodes,
so nothing downstream cares which ran.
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


_TAG = re.compile(r"(?is)<(script|style|noscript)[^>]*>.*?</\1>|<!--.*?-->")
_BLOCK = re.compile(r"(?is)<(p|div|h[1-6]|li|tr|blockquote)[^>]*>(.*?)</\1>")
_HTML_HEADING = re.compile(r"(?i)^h([1-6])$")


def _plain(fragment: str) -> str:
    import html as _html
    t = re.sub(r"(?i)<br\s*/?>", "\n", fragment)
    t = re.sub(r"(?s)<[^>]+>", " ", t)
    return re.sub(r"\s+", " ", _html.unescape(t)).strip()


def from_html(markup: str) -> list[Node]:
    """Sections and blocks read from the markup itself.

    An `<h2>` is a heading because it says so; a `<p>` is a paragraph for the same reason.
    Nothing here pattern-matches prose, which is the whole point — the flattened path has to
    guess, and guessing is what produced 639 headings that were really body text.

    A `<b>`/`<strong>`-only paragraph is treated as a heading too, because that is how these
    filings mark sections: EDGAR contracts are old HTML with no `<h*>` tags at all.
    """
    markup = _TAG.sub(" ", markup)
    nodes: list[Node] = []
    stack: list[tuple[int, str]] = []

    for m in _BLOCK.finditer(markup):
        tag, inner = m.group(1).lower(), m.group(2)
        text = _plain(inner)
        if not text:
            continue
        start, end = m.start(), m.end()

        h = _HTML_HEADING.match(tag)
        bold_only = bool(re.fullmatch(r"(?is)\s*<(b|strong)[^>]*>.*?</\1>\s*", inner))
        as_heading = heading_of(text) if (h or bold_only or len(text) <= MAX_HEADING_CHARS) else None

        if h or (as_heading and (bold_only or tag in ("p", "div"))):
            title = as_heading[0] if as_heading else text[:MAX_HEADING_CHARS]
            depth = int(h.group(1)) if h else (as_heading[1] if as_heading else 0)
            while stack and stack[-1][0] >= depth:
                stack.pop()
            stack.append((depth, title))
            nodes.append(Node("section", title, start, end, level=depth,
                              path=[t for _d, t in stack]))
            continue

        if tag == "tr":
            # Cells delimited, not flattened. `<td>` -> space turns a schedule into an
            # undelimited run of numbers and nothing downstream can tell which figure
            # belonged to which column — the one thing a table carries that prose does not.
            cells = [_plain(c) for c in
                     re.findall(r"(?is)<t[dh][^>]*>(.*?)</t[dh]>", inner)]
            cells = [c for c in cells if c]
            if not cells:
                continue
            nodes.append(Node("table", " | ".join(cells), start, end,
                              path=[t for _d, t in stack]))
            continue

        nodes.append(Node("paragraph", text, start, end, path=[t for _d, t in stack]))
    return nodes


def parse(source: str, is_html: bool | None = None) -> list[Node]:
    """Read whichever form the document is in. Markup is preferred; text is the fallback.

    Detection is a heuristic and the RESULT is the truth, so an empty parse falls back rather
    than trusting the guess. Two EDGAR exhibits are plain text wrapped in SGML — no block
    tags at all — and a `<TABLE>` marker in the header was enough to call them HTML. The
    markup reader then found no blocks and returned nothing, silently dropping a 14,500-word
    contract and a 10,690-word one from the corpus.
    """
    if is_html is None:
        is_html = bool(re.search(r"(?i)<(p|div|table|h[1-6]|body|html)\b", source[:4000]))
    if is_html:
        nodes = from_html(source)
        if nodes:
            return nodes
    return from_text(source)


def blocks(nodes: list[Node]) -> list[Node]:
    """Content nodes only — sections are the skeleton, not the text."""
    return [n for n in nodes if n.kind != "section"]


def outline(nodes: list[Node], limit: int = 20) -> list[str]:
    return [f"{'  ' * n.level}{n.text}" for n in nodes if n.kind == "section"][:limit]
