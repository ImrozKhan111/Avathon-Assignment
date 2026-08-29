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
