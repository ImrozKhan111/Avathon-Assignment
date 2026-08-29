"""Shared by both paths: the catalogue, the database, the model seam, retrieval, the entity
graph and linker, typed errors, and the prompt loader.

Anything here is used at question time AND during the offline build, which is the test for
belonging: a module only one path reaches lives in `serve` or `build` instead.
"""
