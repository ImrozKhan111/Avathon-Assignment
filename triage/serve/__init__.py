"""The online path: what runs when someone asks a question.

gate -> linker -> planner -> {sql | docs} executors -> synthesis, plus the deterministic
layer the SQL side rests on — the typed plan, the semantic checks and the compiler.

Nothing here runs during the build. `tests/test_module_map.py` asserts that, because the
build is meant to be free and offline once the extraction cache covers the corpus, and it
would stop being either if it could reach an agent.
"""
