"""Render the write-up to PDF with no dependencies, so the deliverable is reproducible.

There is no pandoc, wkhtmltopdf or pyobjc on this machine, and `cupsfilter` refuses both HTML
and RTF. Adding a rendering dependency for one two-page document is a worse trade than 150
lines that emit the PDF directly: base-14 fonts need no embedding, and the widths below are
the standard Helvetica metrics, so line breaking is measured rather than guessed.

A ``` fence becomes a monospace block, set in Courier with its line breaks kept, and a run of
`|` rows becomes an aligned table. Prose is wrapped and neither of those is: a JSON payload
whose indentation has been reflowed is no longer a payload, and a table flowed into a
paragraph is unreadable. This renderer is used on the message-schema document, which is
mostly payloads and tables.

An `![alt](file.png)` line embeds the image. PNG is the one format that needs no decoding to
get into a PDF: its IDAT is already zlib, and its per-scanline filtering is exactly what
`/Predictor 15` means to a PDF `/FlateDecode`. So the bytes are copied across verbatim, and
the only requirement is that the file be 8-bit RGB and non-interlaced.

`architecture.png` is a raster of `architecture.svg` — the SVG is the source, and PDF has no
notion of one. Regenerate it whenever the diagram changes:

    chrome --headless --screenshot=architecture.png --window-size=1200,700 \\
           --force-device-scale-factor=3 file://$PWD/architecture.svg

    python write-up/md2pdf.py write-up/WRITE_UP.md write-up/WRITE_UP.pdf
"""
from __future__ import annotations
import os
import re
import struct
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


# Courier is monospace: every glyph is 600/1000 em, which is the whole width table.
CODE, CODE_LEAD = 8.4, 10.0
COURIER_W = 600


_WIDE = {"\u2014": 1000, "\u2013": 556, "\u2022": 350, "\u2019": 222, "\u2018": 222,
         "\u201c": 333, "\u201d": 333, "\u2026": 1000, "\u00b7": 278}


def width(text: str, size: float, bold: bool, mono: bool = False) -> float:
    if mono:
        return len(text) * COURIER_W * size / 1000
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


def png(path: str) -> tuple[int, int, bytes]:
    """PNG -> a PDF image XObject, with the pixel data untouched.

    Both formats compress with zlib and both filter each row against the one above it, so a
    conformant PNG *is* a conformant PDF image stream once the parameters are declared. The
    assertion is narrow on purpose: a palette or an alpha channel would need real decoding,
    and silently mangling the diagram is worse than refusing to build.
    """
    d = open(path, "rb").read()
    if d[:8] != b"\x89PNG\r\n\x1a\n":
        raise SystemExit(f"{path}: not a PNG")
    w, h, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", d[16:29])
    if (depth, colour, interlace) != (8, 2, 0):
        raise SystemExit(f"{path}: need 8-bit RGB, non-interlaced "
                         f"(got depth={depth} colour={colour} interlace={interlace})")
    idat, i = bytearray(), 8
    while i < len(d):
        n, kind = struct.unpack(">I", d[i:i + 4])[0], d[i + 4:i + 8]
        if kind == b"IDAT":
            idat += d[i + 8:i + 8 + n]
        elif kind == b"IEND":
            break
        i += 12 + n
    return w, h, (b"<< /Type /XObject /Subtype /Image /Width %d /Height %d "
                  b"/ColorSpace /DeviceRGB /BitsPerComponent 8 /Filter /FlateDecode "
                  b"/DecodeParms << /Predictor 15 /Colors 3 /BitsPerComponent 8 "
                  b"/Columns %d >> /Length %d >>\nstream\n" % (w, h, w, len(idat))
                 + bytes(idat) + b"\nendstream")


def build(md: str, base: str = "") -> bytes:
    avail = PAGE_W - 2 * MARGIN_X
    pages, ops, y = [], [], PAGE_H - MARGIN_TOP
    images: dict[str, tuple[int, int, bytes]] = {}     # path -> (px w, px h, XObject)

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

    FENCE, TABLE = "\x00code\x00", "\x00table\x00"

    def blocks(text):
        """Group wrapped source lines into paragraphs before any inline parsing.

        A fenced block is emitted whole behind a sentinel, so nothing downstream reflows it.
        """
        buf, bullet = [], False
        lines = text.split("\n")
        i = 0
        while i < len(lines):
            raw = lines[i]
            if raw.lstrip().startswith("|"):
                if buf:
                    yield ("- " if bullet else "") + " ".join(buf)
                    buf, bullet = [], False
                rows = []
                while i < len(lines) and lines[i].lstrip().startswith("|"):
                    rows.append(lines[i].strip())
                    i += 1
                yield TABLE + "\n".join(rows)
                continue
            if raw.lstrip().startswith("```"):
                if buf:
                    yield ("- " if bullet else "") + " ".join(buf)
                    buf, bullet = [], False
                i += 1
                code = []
                while i < len(lines) and not lines[i].lstrip().startswith("```"):
                    code.append(lines[i].rstrip())
                    i += 1
                i += 1
                yield FENCE + "\n".join(code)
                continue
            i += 1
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

    # `blocks` yields the image line untouched because it starts no bullet or heading.
    for s in blocks(md):
        if not s.strip():
            space(LEAD * 0.3); continue
        img = re.fullmatch(r"!\[[^\]]*\]\(([^)]+)\)", s.strip())
        if img:
            src = os.path.join(base, img.group(1))
            if src not in images:
                images[src] = png(src)
            pw, ph, _ = images[src]
            w = avail
            h = w * ph / pw
            # No widow allowance for a figure: half of a diagram is not a diagram. If it does
            # not fit below the text, it starts the next page whole.
            if y - h - LEAD < MARGIN_BOT:
                flush(); ops = []; y = PAGE_H - MARGIN_TOP
            y -= h + LEAD * 0.5
            ops.append(f"q {w:.2f} 0 0 {h:.2f} {MARGIN_X + (avail - w) / 2:.2f} {y:.2f} cm "
                       f"/Im{list(images).index(src)} Do Q")
            y -= LEAD * 0.5
            continue
        if s.startswith(TABLE):
            # Aligned in Courier rather than laid out with rules. A monospace grid needs no
            # column geometry, survives a cell of any width, and reads as the source does.
            # Split on unescaped pipes only. A cell like `"" \| "injection"` is one cell
            # describing an enum, and treating its escaped pipes as separators invented
            # columns that ran off the page. Backticks are markup, not content.
            def _cells(row):
                return [c.strip().replace("\\|", "|").strip("`")
                        for c in re.split(r"(?<!\\)\|", row.strip().strip("|"))]
            raw_rows = [_cells(r) for r in s[len(TABLE):].split("\n")]
            rows = [r for r in raw_rows if not set("".join(r).strip()) <= set("-: ")]
            if rows:
                n = max(len(r) for r in rows)
                rows = [r + [""] * (n - len(r)) for r in rows]
                w = [max(len(r[c]) for r in rows) for c in range(n)]
                # Shrink to the page rather than run off it: take a character off whichever
                # column is widest until the row fits. Clipping the longest cell is the one
                # loss a reader can recover from — a line that leaves the paper is not.
                fits = int((PAGE_W - 2 * MARGIN_X - 6) / (COURIER_W * CODE / 1000))
                while sum(w) + 2 * (n - 1) > fits and max(w) > 6:
                    w[w.index(max(w))] -= 1
                space(LEAD * 0.35)
                for j, r in enumerate(rows):
                    space(CODE_LEAD)
                    line = "  ".join(r[c][:w[c]].ljust(w[c]) for c in range(n)).rstrip()
                    ops.append(f"BT /F{2 if j == 0 else 3} {CODE} Tf 1 0 0 1 "
                               f"{MARGIN_X + 6:.1f} {y:.1f} Tm ({esc(line)}) Tj ET")
                    if j == 0:
                        space(CODE_LEAD * 0.55)
                        ops.append(f"{MARGIN_X + 6:.1f} {y:.1f} m "
                                   f"{MARGIN_X + 6 + sum(w) + 2 * (n - 1) * 5:.1f} {y:.1f} l "
                                   f"0.7 G S")
                space(LEAD * 0.35)
            continue
        if s.strip() == "---":
            space(LEAD * 0.7)
            ops.append(f"{MARGIN_X:.1f} {y:.1f} m {PAGE_W - MARGIN_X:.1f} {y:.1f} l 0.85 G S")
            space(LEAD * 0.4)
            continue
        if s.startswith(FENCE):
            space(LEAD * 0.35)
            for ln in s[len(FENCE):].split("\n"):
                # Never wrapped. A line wider than the page is clipped rather than reflowed,
                # because a reflowed payload is a different payload.
                space(CODE_LEAD)
                ops.append(f"BT /F3 {CODE} Tf 1 0 0 1 {MARGIN_X + 6:.1f} {y:.1f} Tm "
                           f"({esc(ln)}) Tj ET")
            space(LEAD * 0.35)
            continue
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
    # Images occupy objects 5..4+n so the page objects that follow keep their simple stride.
    nimg = len(images)
    for n, (_, _, body) in enumerate(images.values()):
        objs.append((6 + n, body))
    xres = b"" if not nimg else (b" /XObject << %s >>" % b" ".join(
        b"/Im%d %d 0 R" % (n, 6 + n) for n in range(nimg)))
    for i, content in enumerate(pages):
        stream = zlib.compress(content.encode("latin-1", "replace"))
        objs.append((6 + i * 2 + nimg, b"<< /Length %d /Filter /FlateDecode >>\nstream\n"
                     % len(stream) + stream + b"\nendstream"))
        objs.append((7 + i * 2 + nimg, b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 %.2f %.2f] "
                     b"/Resources << /Font << /F1 3 0 R /F2 4 0 R /F3 5 0 R >>%s >> "
                     b"/Contents %d 0 R >>"
                     % (PAGE_W, PAGE_H, xres, 6 + i * 2 + nimg)))
        kids.append(7 + i * 2 + nimg)

    objs = [(1, b"<< /Type /Catalog /Pages 2 0 R >>"),
            (2, b"<< /Type /Pages /Count %d /Kids [%s] >>"
                % (len(kids), b" ".join(b"%d 0 R" % k for k in kids))),
            (3, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica /Encoding /WinAnsiEncoding >>"),
            (4, b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica-Bold /Encoding /WinAnsiEncoding >>"),
            (5, b"<< /Type /Font /Subtype /Type1 /BaseFont /Courier /Encoding /WinAnsiEncoding >>")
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
    pdf = build(open(src).read(), os.path.dirname(os.path.abspath(src)))
    open(dst, "wb").write(pdf)
    print(f"  {dst}  {len(pdf):,} bytes  {pdf.count(b'/Type /Page ')} pages")
