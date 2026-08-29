"""The document tree — the structure a chunk is cut from.

Chunking used to run regexes over flat text and hope, which fails in one specific way: once
the markup is gone a heading and a wrapped body line are indistinguishable, so 639 of 968
stored headings were body text. The tree makes a boundary something the document declared
rather than something a pattern guessed.
"""
from triage.doctree import Node, blocks, from_text, heading_of, outline

DOC = """COMMERCIAL SUPPLY AGREEMENT

RECITALS

This Agreement is entered into by and between the parties named below.

ARTICLE II SUPPLY

2.1 FORECASTS

Buyer shall provide a rolling forecast each month.

2.3 DELIVERY DELAYS

Seller shall notify Buyer of any anticipated delay.
"""


# ---------------------------------------------------------------- heading detection
def test_a_numbered_title_is_a_heading():
    """Depth is asserted as a relationship, not a literal — what matters is that "2.1" nests
    below "ARTICLE II", not which integer expresses that."""
    assert heading_of("2.1 FORECASTS")[0] == "2.1 FORECASTS"
    assert heading_of("ARTICLE II SUPPLY")[0] == "ARTICLE II SUPPLY"
    assert heading_of("2.1 FORECASTS")[1] > heading_of("ARTICLE II SUPPLY")[1]


def test_a_bare_capitalised_line_is_a_heading():
    assert heading_of("RECITALS") == ("RECITALS", 0)


def test_a_wrapped_body_line_is_not_a_heading():
    """The failure the tree exists to prevent. These filings wrap at ~75 characters, so a
    clause's first line is a complete line and matches an anchored pattern in full."""
    assert heading_of(
        "2.01 PROCESSING. Subject to the terms and conditions of this Agreement, and") is None


def test_depth_comes_from_the_numbering():
    """"2.3" nests inside "2", which nests inside "ARTICLE II" — so a section path can be
    built without anyone declaring the hierarchy."""
    assert heading_of("2.3 DELIVERY")[1] > heading_of("ARTICLE II SUPPLY")[1]


# ---------------------------------------------------------------- the tree
def test_sections_and_blocks_are_separated():
    nodes = from_text(DOC)
    assert any(n.kind == "section" for n in nodes)
    assert all(n.kind == "paragraph" for n in blocks(nodes))


def test_a_block_carries_the_path_to_it():
    """A chunk that knows its position in the file but not its place in the agreement cannot
    say where a clause sits."""
    nodes = from_text(DOC)
    delay = [n for n in blocks(nodes) if "anticipated delay" in n.text][0]
    assert "ARTICLE II SUPPLY" in delay.section_path
    assert "2.3 DELIVERY DELAYS" in delay.section_path


def test_a_deeper_section_replaces_a_sibling_not_its_parent():
    nodes = from_text(DOC)
    delay = [n for n in blocks(nodes) if "anticipated delay" in n.text][0]
    assert "2.1 FORECASTS" not in delay.section_path


def test_every_node_keeps_its_span_in_the_source():
    """Provenance: anything derived from a node can be traced back to the file."""
    nodes = from_text(DOC)
    for n in nodes:
        assert 0 <= n.start < n.end <= len(DOC)
        assert n.text.split()[0] in DOC[n.start:n.end]


def test_blank_lines_separate_paragraphs():
    nodes = from_text("one line\n\nanother line\n")
    assert [n.text for n in blocks(nodes)] == ["one line", "another line"]


def test_an_empty_document_yields_nothing():
    assert from_text("") == [] and from_text("   \n\n  ") == []


def test_the_outline_is_the_skeleton():
    assert "RECITALS" in outline(from_text(DOC))


# ---------------------------------------------------------------- from the markup
HTML = """<p><b>COMMERCIAL SUPPLY AGREEMENT</b></p>
<p><b>ARTICLE II SUPPLY</b></p>
<p>2.1 FORECASTS</p>
<p>Buyer shall provide a rolling forecast each month, updated quarterly.</p>
<p><b>2.3 DELIVERY DELAYS</b></p>
<p>Seller shall notify Buyer of any anticipated delay within five days.</p>
<table><tr><td>Product</td><td>Price</td></tr><tr><td>Vial 10mg</td><td>$4.50</td></tr></table>"""


def test_a_paragraph_tag_is_a_paragraph_no_guessing_required():
    """The reason markup beats text: `<p>` states a boundary that flattening destroys, after
    which the only way to find one is to pattern-match prose — and that is what turned 639
    wrapped body lines into headings."""
    from triage.doctree import from_html
    texts = [n.text for n in from_html(HTML) if n.kind == "paragraph"]
    assert "Buyer shall provide a rolling forecast each month, updated quarterly." in texts


def test_bold_paragraphs_are_headings_because_edgar_has_no_h_tags():
    """These filings are old HTML: sections are marked with <b>, not <h2>."""
    from triage.doctree import from_html, outline
    assert "ARTICLE II SUPPLY" in outline(from_html(HTML))


def test_a_table_row_keeps_its_cells_delimited():
    """`<td>` -> space turns a schedule into an undelimited run of numbers, and nothing
    downstream can tell which figure belonged to which column — the one thing a table
    carries that prose does not."""
    from triage.doctree import from_html
    rows = [n.text for n in from_html(HTML) if n.kind == "table"]
    assert "Vial 10mg | $4.50" in rows


def test_section_paths_come_from_the_markup_hierarchy():
    from triage.doctree import blocks, from_html
    delay = [n for n in blocks(from_html(HTML)) if "anticipated delay" in n.text][0]
    assert "ARTICLE II SUPPLY" in delay.section_path
    assert "2.3 DELIVERY DELAYS" in delay.section_path


def test_parse_picks_the_right_reader():
    from triage.doctree import parse
    assert any(n.kind == "table" for n in parse(HTML))       # markup detected
    assert all(n.kind != "table" for n in parse(DOC))        # plain text


def test_an_empty_markup_parse_falls_back_to_text():
    """Detection is a heuristic; the result is the truth. Two EDGAR exhibits are plain text
    wrapped in SGML, and a <TABLE> marker in the header was enough to call them HTML — the
    markup reader then found no blocks and silently dropped a 14,500-word contract."""
    from triage.doctree import parse
    sgml = "<DOCUMENT>\n<TYPE>EX-10.34\n<TABLE>\n<TEXT>\n\nARTICLE I DEFINITIONS\n\n" \
           "The parties agree as follows, and this paragraph is long enough to survive.\n"
    nodes = parse(sgml)
    assert nodes, "a document with no block tags must still produce nodes"
    assert any("ARTICLE I" in n.text for n in nodes)


def test_a_table_is_its_own_chunk_never_packed_with_prose():
    """Squashing a grid into the sentences around it loses which figure belonged to which
    column, and makes one chunk answer two different questions — so retrieval matches it for
    the prose and returns the table, or the reverse."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    from ingest import chunk_document
    doc = ("<p><b>ARTICLE IV PRICE</b></p>"
           "<p>The parties agree the following schedule shall apply for the initial term "
           "of this Agreement and shall be reviewed annually by the joint committee.</p>"
           "<table><tr><td>Vial 10mg</td><td>$4.50</td></tr>"
           "<tr><td>Vial 50mg</td><td>$9.10</td></tr></table>"
           "<p>Prices exclude shipping, duties and any applicable taxes whatsoever.</p>")
    chunks = chunk_document(doc, "supply_agreement")
    tables = [c for c in chunks if "|" in c[1]]
    assert tables, "the table rows should survive as chunks"
    for _h, body, *_rest in tables:
        assert "parties agree" not in body and "exclude shipping" not in body


def test_a_short_table_row_is_not_dropped_by_the_prose_floor():
    """The 12-word floor drops prose fragments; a table row is legitimately short, so
    applying it to tables would discard every one."""
    import sys, os
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))
    from ingest import chunk_document
    chunks = chunk_document(
        "<p><b>SCHEDULE A</b></p><table><tr><td>Vial 10mg</td><td>$4.50</td></tr></table>",
        "supply_agreement")
    assert any("Vial 10mg" in c[1] for c in chunks)
