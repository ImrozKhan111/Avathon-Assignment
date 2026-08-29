"""Supplier Triage — deterministic query core + agent layer.

Three packages, split by WHEN they run rather than by what they are about:

    core    both paths — catalogue, database, model seam, retrieval, entity graph
    serve   per question — gate, planner, executors, synthesis, and the typed SQL layer
    build   offline only — document parsing, extraction, entity resolution

`docs/MODULE_MAP.md` is generated from the import graph and asserted by a test, so the split
above cannot quietly stop being true.
"""
import os

# One definition of where the repo is. Every module that reads a committed file used to
# rederive this by counting `dirname` calls from its own location, which is correct exactly
# until a file moves — and seven of them broke at once when these packages were introduced.
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
