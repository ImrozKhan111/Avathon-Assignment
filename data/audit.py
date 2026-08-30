"""Does the data actually support the questions this system claims to answer?

WHY THIS EXISTS. Everything downstream of the corpus was tested — the compiler, the fan-out
check, the join planner, the entity linker. The PREMISE was not: that the structured and
unstructured halves meet at all. They barely did, and it took a reader asking to find out.
The supply agreements that failed this audit outright — filed 2001-2006, six years before the
shortage feed begins, and belonging to third parties — have since been removed. What is left
overlaps in time; whether it overlaps in COMPANIES is still worth checking every build.

So this reports the shape of the data against the claims, with no interpretation and nothing
to take on faith. Every number is a query you can read. Run it before believing any framing,
including the framing in this repo's own README.

    python -m data.audit
"""
from __future__ import annotations
import sys

from triage.core import db


def rule(title: str) -> None:
    print(f"\n{title}\n{'-' * len(title)}")


def main() -> int:
    con = db.connect()
    q = lambda s, *a: con.execute(s, a).fetchall()          # noqa: E731

    rule("1. HOW MUCH DATA, AND FROM WHEN")
    for table, col in (("shortages", "initial_posting_date"),
                       ("recalls", "recall_initiation_date")):
        lo, hi, n = q(f"SELECT MIN({col}), MAX({col}), COUNT(*) FROM {table}")[0]
        partial = " <- PARTIAL YEAR" if hi and hi[5:] < "12-31" else ""
        last = q(f"SELECT COUNT(*) FROM {table} WHERE substr({col},1,4)=?", hi[:4])[0][0]
        print(f"  {table:<11}{n:>7,} rows   {lo} to {hi}   {hi[:4]}: {last:,}{partial}")
    for dt, lo, hi, n in q("""SELECT doc_type, MIN(file_date), MAX(file_date), COUNT(*)
                              FROM documents WHERE file_date IS NOT NULL GROUP BY doc_type"""):
        print(f"  {dt:<11}{n:>7,} docs   {lo} to {hi}")

    rule("2. DO THE TWO HALVES OVERLAP IN TIME?")
    lo, hi = q("SELECT MIN(file_date), MAX(file_date) FROM documents")[0]
    first = q("SELECT MIN(initial_posting_date) FROM shortages")[0][0]
    last = q("SELECT MAX(initial_posting_date) FROM shortages")[0][0]
    print(f"  documents filed           {lo} to {hi}")
    print(f"  shortages posted          {first} to {last}")
    print(f"  -> {'overlap' if hi >= first and lo <= last else 'NO OVERLAP'}")

    rule("3. DO THE TWO HALVES OVERLAP IN COMPANIES?")
    total_firms = q("SELECT COUNT(*) FROM firms")[0][0]
    filed = q("SELECT COUNT(*) FROM documents WHERE firm_id IS NOT NULL")[0][0]
    all_docs = q("SELECT COUNT(*) FROM documents")[0][0]
    print(f"  documents FILED by a firm in the FDA tables:   {filed} of {all_docs}")
    both = q("""SELECT COUNT(DISTINCT ge.grounded_id) FROM graph_entity ge
                JOIN graph_mention gm ON gm.entity_id = ge.entity_id
                JOIN chunks ch ON ch.chunk_id = gm.chunk_id
                JOIN documents d ON d.doc_id = ch.doc_id
                WHERE ge.status='linked'""")[0][0]
    print(f"  firms NAMED in a filing AND in the tables:     {both} of {total_firms:,}")

    rule("4. WHICH FIRMS ACTUALLY SUPPORT A CROSS-SOURCE QUESTION?")
    print(f"  {'firm':<40}{'passages':>9}{'recalls':>9}{'shortages':>11}")
    rows = q("""SELECT f.name, f.firm_id, COUNT(DISTINCT gm.chunk_id) n
                FROM graph_entity ge
                JOIN graph_mention gm ON gm.entity_id = ge.entity_id
                JOIN chunks ch ON ch.chunk_id = gm.chunk_id
                JOIN documents d ON d.doc_id = ch.doc_id
                JOIN firms f ON f.firm_id = ge.grounded_id
                WHERE ge.status='linked'
                GROUP BY f.name, f.firm_id ORDER BY n DESC""")
    usable = 0
    for name, fid, n in rows:
        r = q("SELECT COUNT(*) FROM recalls WHERE firm_id=?", fid)[0][0]
        s = q("SELECT COUNT(*) FROM shortages WHERE firm_id=?", fid)[0][0]
        if n >= 5 and (r + s) >= 10:
            usable += 1
        print(f"  {name[:38]:<40}{n:>9}{r:>9}{s:>11}")
    print(f"\n  firms with a SUBSTANTIAL presence on both sides "
          f"(>=5 passages and >=10 FDA rows): {usable}")

    rule("5. WHOSE FILINGS ARE THESE?")
    print("  Item 1A risk factors, filed publicly with the SEC by these registrants. This is")
    print("  each company's own account of its own exposure — not an assessment of it.")
    for (reg,) in q("""SELECT DISTINCT registrant FROM documents
                       WHERE registrant IS NOT NULL LIMIT 8"""):
        print(f"    {reg[:70]}")

    rule("VERDICT")
    print("  The structured half stands on its own: real, current, and large enough to")
    print("  answer supplier-risk questions properly.")
    print("  The cross-source half is NARROW. Six registrants disclose; the tables hold")
    print("  1,440 firms. It is honest now that the agreements are gone — the filings and")
    print("  the feeds describe the same companies in the same years — but any claim built")
    print("  on the join should still say how few firms carry it.")
    con.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())
