"""The code oracle for facts (Phase 7.2, ``phase-07-eval.md`` "Code oracle").

A second implementation, written from the spec and never from the tools: plain
SQL over the frozen synthetic snapshot (an in-memory SQLite copy of the
generated world, not the Postgres the tools read) plus its own promotion,
shipping and return-eligibility rules. It imports nothing from
``fashioncs.tools``, ``fashioncs.domain`` or ``fashioncs.engine`` (checked in a
fresh interpreter by ``tests/unit/test_oracle.py``), so a disagreement between
the two is a real finding, not code compared with itself.

Where the spec leaves a reading open, the module that makes the choice says
which line it follows or that the point is in the owner's queue.
"""
