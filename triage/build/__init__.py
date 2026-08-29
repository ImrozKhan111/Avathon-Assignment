"""The offline path: turning documents into something a question can reach.

Structural parsing, typed entity extraction, normalisation and unsupervised entity
resolution. Runs in `python -m data.build`, never at question time — a question that could
reach these would be re-doing build work per request.
"""
