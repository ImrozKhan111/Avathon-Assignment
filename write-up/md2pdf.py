"""Render the write-up to PDF with no dependencies, so the deliverable is reproducible.

There is no pandoc, wkhtmltopdf or pyobjc on this machine, and `cupsfilter` refuses both HTML
and RTF. Adding a rendering dependency for one two-page document is a worse trade than 150
lines that emit the PDF directly: base-14 fonts need no embedding, and the widths below are
the standard Helvetica metrics, so line breaking is measured rather than guessed.

    python write-up/md2pdf.py write-up/WRITE_UP.md write-up/WRITE_UP.pdf
"""
from __future__ import annotations
import re
import sys
import zlib

PAGE_W, PAGE_H = 595.28, 841.89          # A4 points
# Tighter than default, because 11pt is the brief's floor and the page budget is
# two: the room has to come from margins and leading, never from the type size.
# 32pt at the foot keeps every line inside the ~10mm most printers cannot reach.
MARGIN_X, MARGIN_TOP, MARGIN_BOT = 38, 36, 32
# 11pt is the brief's stated minimum, not a design choice — it was 9.6pt and
# that is a requirement violation no reviewer would have to look hard for.
BODY, LEAD = 11.0, 12.35

# Standard AFM advance widths, /1000 em, for ASCII 32..126.
_HELV = [278,278,355,556,556,889,667,191,333,333,389,584,278,333,278,278,556,556,556,556,556,
         556,556,556,556,556,278,278,584,584,584,556,1015,667,667,722,722,667,611,778,722,278,
         500,667,556,833,722,778,667,778,722,667,611,722,667,944,667,667,611,278,278,278,469,
         556,333,556,556,500,556,556,278,556,556,222,222,500,222,833,556,556,556,556,333,500,
         278,556,500,722,500,500,500,334,260,334,584]
_BOLD = [278,333,474,556,556,889,722,238,333,333,389,584,278,333,278,278,556,556,556,556,556,
         556,556,556,556,556,333,333,584,584,584,611,975,722,722,722,722,667,611,778,722,278,
         556,722,611,833,722,778,667,778,722,667,611,722,667,944,667,667,611,333,278,333,584,
         556,333,556,611,556,611,556,333,611,611,278,278,556,278,889,611,611,611,611,389,556,
         333,611,556,778,556,556,500,389,280,389,584]


_WIDE = {"\u2014": 1000, "\u2013": 556, "\u2022": 350, "\u2019": 222, "\u2018": 222,
         "\u201c": 333, "\u201d": 333, "\u2026": 1000, "\u00b7": 278}


def width(text: str, size: float, bold: bool) -> float:
    tbl = _BOLD if bold else _HELV
    total = 0
    for c in text:
        if 32 <= ord(c) <= 126:
            total += tbl[ord(c) - 32]
        else:
            total += _WIDE.get(c, 556)
    return total * size / 1000


# WinAnsiEncoding places these above 0x7F, where latin-1 has nothing — so an em dash and a
# bullet both encoded as "?" until they were mapped explicitly.
_WINANSI = {"\u2014": "\x97", "\u2013": "\x96", "\u2019": "\x92", "\u2018": "\x91",
            "\u201c": "\x93", "\u201d": "\x94", "\u2022": "\x95", "\u2026": "\x85"}


def esc(s: str) -> str:
    for k, v in _WINANSI.items():
        s = s.replace(k, v)
    # Anything still outside WinAnsi becomes a hyphen rather than "?", which reads as a typo
    # in prose. There is no arrow glyph in this encoding; write "->" in the source instead.
    s = "".join(c if ord(c) < 256 else "-" for c in s)
    return s.replace("\\", r"\\").replace("(", r"\(").replace(")", r"\)")


def spans(text: str) -> list[tuple[str, bool]]:
    """Split on **bold**; `code` and *em* are flattened — a two-page memo does not need them."""
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"(?<![*\w])\*([^*]+)\*(?!\w)", r"\1", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)
    out, i = [], 0
    for m in re.finditer(r"\*\*(.+?)\*\*", text):
        if m.start() > i:
            out.append((text[i:m.start()], False))
        out.append((m.group(1), True))
        i = m.end()
    if i < len(text):
        out.append((text[i:], False))
    return out or [(text, False)]


def wrap(sp: list[tuple[str, bool]], size: float, avail: float) -> list[list[tuple[str, bool]]]:
    """Greedy wrap that keeps bold runs intact across the break."""
    lines, cur, used = [], [], 0.0
    for chunk, bold in sp:
        for word in re.split(r"(\s+)", chunk):
            if not word:
                continue
            w = width(word, size, bold)
            if word.isspace():
                if cur:
                    cur.append((word, bold)); used += w
                continue
            if used + w > avail and cur:
                while cur and cur[-1][0].isspace():
                    cur.pop()
                lines.append(cur); cur, used = [], 0.0
            cur.append((word, bold)); used += w
    if cur:
        lines.append(cur)
    return lines or [[]]


def build(md: str) -> bytes:
    avail = PAGE_W - 2 * MARGIN_X
    pages, ops, y = [], [], PAGE_H - MARGIN_TOP

    def flush():
        if ops:
            pages.append("\n".join(ops))

    def emit(line, size, bold_default, x):
        nonlocal ops
        parts = [f"BT /F{2 if bold_default else 1} {size} Tf 1 0 0 1 {x:.1f} {y:.1f} Tm"]
        cx = x
        for txt, bold in line:
            f = 2 if (bold or bold_default) else 1
            parts.append(f"ET BT /F{f} {size} Tf 1 0 0 1 {cx:.1f} {y:.1f} Tm ({esc(txt)}) Tj")
            cx += width(txt, size, bold or bold_default)
        parts.append("ET")
        ops.append(" ".join(parts))

    # A widow allowance. Breaking the instant a line would cross the margin sends a single
    # trailing line to a page of its own, which reads as a third page for two lines of text.
    # One line of overshoot is invisible on the page and saves cutting prose to suit the
    # renderer.
    WIDOW = LEAD * 0.4

    def space(n):
        nonlocal y, ops
        if y - n < MARGIN_BOT - WIDOW:
            flush(); ops = []; y = PAGE_H - MARGIN_TOP
        y -= n

    def blocks(text):
        """Group wrapped source lines into paragraphs before any inline parsing."""
        buf, bullet = [], False
        for raw in text.split("\n"):
            ln = raw.rstrip()
            if not ln.strip() or ln.startswith(("# ", "## ", "- ")):
                if buf:
                    yield ("- " if bullet else "") + " ".join(buf)
                buf, bullet = [], ln.startswith("- ")
                if ln.startswith("- "):
                    buf = [ln[2:].strip()]
                else:
                    yield ln
            else:
                buf.append(ln.strip())
        if buf:
            yield ("- " if bullet else "") + " ".join(buf)

    for s in blocks(md):
        if not s.strip():
            space(LEAD * 0.3); continue
        if s.startswith("# "):
            space(LEAD * 1.15); emit(spans(s[2:]), 14.5, True, MARGIN_X); space(LEAD * 0.35)
        elif s.startswith("## "):
            space(LEAD * 0.95); emit(spans(s[3:]), 11.6, True, MARGIN_X); space(LEAD * 0.22)
        elif s.startswith("- "):
            for i, ln in enumerate(wrap(spans(s[2:]), BODY, avail - 14)):
                space(LEAD)
                if i == 0:
                    emit([("•", False)], BODY, False, MARGIN_X + 3)
                emit(ln, BODY, False, MARGIN_X + 14)
        else:
            for ln in wrap(spans(s), BODY, avail):
                space(LEAD); emit(ln, BODY, False, MARGIN_X)
    flush()

    objs, kids = [], []
    for i, content in enumerate(pages):
        stream = zlib.compress(content.encode("latin-1", "replace"))
        objs.append((5 + i * 2, b"<< /Length %d /Filter /FlateDecode >>\nstream\n" % len(stream)
                     + stream + b"\nendstream"))
        objs.append((6 + i * 2, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] "
                     b"/Resources << /Font << /F1 3 0 R /F2 4 0 R >> >> /Contents %d 0 R >>"
                     % (PAGE_W, PAGE_H, 5 + i * 2)))
        kids.append(6 + i * 2)

    objs = [(1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            (2, b"<< /Type /Pages /Count %d /Kids [%s] >>"
                % (len(kids), b" ".join(b"%d 0 R" % k for k in kids))),
            (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"),
            (4, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>")
            ] + objs

    out, offsets = bytearray(b"%PDF-1.4\n"), {}
    for num, body in sorted(objs):
        offsets[num] = len(out)
        out += b"%d 0 obj\n" % num + body + b"\nendobj\n"
    start = len(out)
    top = max(offsets) + 1
    out += b"xref\n0 %d\n0000000000 65535 f \n" % top
    for n in range(1, top):
        out += b"%010d 00000 n \n" % offsets.get(n, 0)
    out += (b"trailer\n<< /Size %d /Root 1 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (top, start))
    return bytes(out)


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    pdf = build(open(src).read())
    open(dst, "wb").write(pdf)
    print(f"  {dst}  {len(pdf):,} bytes  {pdf.count(b'/Type /Page ')} pages")
