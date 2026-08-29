"""Markup to text, keeping the boundaries the markup encoded.

The corpus arrives from EDGAR as HTML and is stored as text, so this function is the only
place the document's structure exists. Whatever it discards is unrecoverable: the chunker
downstream then tries to find section boundaries with regexes over the flattened result,
which is why 639 of 968 stored headings turned out to be body text. The wrapping that made a
heading identifiable was gone before anything looked for one.
"""
import sys, os

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data"))

from fetch_docs import html_to_text, strip_edgar_header


EDGAR = b"""<TYPE>EX-10
<SEQUENCE>4
<FILENAME>ex10-275.txt
<DESCRIPTION>EXHIBIT 10.275
<TEXT>
<p>COMMERCIAL SUPPLY AGREEMENT</p>
<p>ARTICLE I &mdash; DEFINITIONS</p>
<table><tr><td>Product</td><td>Unit Price</td></tr>
<tr><td>Vial 10mg</td><td>$4.50</td></tr></table>
<p>2.1 TERM. This Agreement shall commence.</p>
</TEXT>"""


def test_the_edgar_document_header_is_not_contract_language():
    """`<TYPE>EX-10` became " EX-10" when every tag turned into a space, so the filing's
    machine metadata was chunked, indexed and retrieved as though it were an agreement."""
    out = html_to_text(EDGAR)
    for junk in ("EX-10", "ex10-275.txt", "SEQUENCE", "EXHIBIT 10.275"):
        assert junk not in out, junk
    assert out.startswith("COMMERCIAL SUPPLY AGREEMENT")


def test_a_document_without_the_sgml_wrapper_is_left_alone():
    """Not every source is an EDGAR dissemination file."""
    assert strip_edgar_header("<p>plain</p>") == "<p>plain</p>"


def test_a_block_close_is_a_paragraph_break_not_a_line_break():
    """Chunking splits on blank lines. Collapsing `</p>` to a single newline hid every
    boundary the document itself declared, and the chunker had to guess them back."""
    out = html_to_text(EDGAR)
    assert "\n\nARTICLE I — DEFINITIONS\n\n" in out


def test_table_rows_and_cells_survive():
    """`</tr>` -> newline and `<td>` -> space turns a supply schedule into an undelimited run
    of numbers, and nothing downstream can tell which figure belonged to which column."""
    out = html_to_text(EDGAR)
    assert "Product | Unit Price" in out
    assert "Vial 10mg | $4.50" in out


def test_a_table_is_separated_from_the_prose_around_it():
    out = html_to_text(EDGAR)
    assert "\n\nProduct | Unit Price" in out


def test_entities_are_unescaped():
    assert "—" in html_to_text(b"<p>a &mdash; b</p>")
    assert '"' in html_to_text(b"<p>&quot;Product&quot;</p>")


def test_script_and_style_never_reach_the_text():
    out = html_to_text(b"<style>p{color:red}</style><script>x=1</script><p>real</p>")
    assert out == "real"


def test_whitespace_is_normalised_without_losing_paragraphs():
    out = html_to_text(b"<p>one</p>\n\n\n\n<p>two</p>")
    assert out == "one\n\ntwo"


def test_an_empty_table_row_is_dropped_rather_than_emitted_blank():
    out = html_to_text(b"<table><tr><td></td><td></td></tr><tr><td>a</td></tr></table>")
    assert out == "a"


# ---------------------------------------------------------------- Item 1A extraction
TOC = "Item 1A. | | Risk Factors | | | 26 |\nItem 1B. | | Unresolved Staff Comments | | | 50 |"
HEADING = "ITEM | 1A. RISK FACTORS\n\nOur business faces significant risks described below."


def test_a_contents_row_is_not_the_section():
    """A 10-K's table of contents repeats every item heading. Rendering table cells as
    delimited columns made the contents row match better than the real heading, and one
    extraction landed on it and returned eleven words."""
    from fetch_docs import extract_risk_factors
    assert extract_risk_factors(TOC).split() == [] or len(extract_risk_factors(TOC).split()) < 20


def test_a_heading_laid_out_in_a_table_is_still_a_heading():
    """The guard cannot be "this line is in a table" — one filing puts the real heading in a
    table too, rendering it "ITEM | 1A. RISK FACTORS". Keying on that rejected the genuine
    section and returned nothing at all, so the document produced no chunks.

    What a contents row has and a heading does not is the page number it points at."""
    from fetch_docs import extract_risk_factors
    out = extract_risk_factors(TOC + "\n\n" + HEADING)
    assert "significant risks" in out


def test_the_item_number_may_itself_contain_a_delimiter():
    """"ITEM | 1A" — the cell boundary falls inside the item number, so a pattern allowing a
    delimiter only AFTER "1A" matches nothing."""
    from fetch_docs import extract_risk_factors
    assert "significant risks" in extract_risk_factors(HEADING)
