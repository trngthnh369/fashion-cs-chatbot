"""Contract every ``PolicyLookup`` implementation must pass (fake now, Phase 3 later).

Subclass ``PolicyLookupContract`` in a ``test_*.py`` module and provide the
fixtures ``policy_ctx`` (a ``ToolContext`` whose ``policy_lookup`` is the
implementation) and ``knowledge``.
"""

from __future__ import annotations

from datetime import date
from typing import Any

from fashioncs.knowledge.snapshot import snapshot_at
from fashioncs.knowledge.sources import KnowledgeBase
from fashioncs.tools.base import Err, ErrorCode, Ok, ToolContext
from fashioncs.tools.ports import Decision, PolicyQuery, PolicyResult, lookup_policy

BEFORE_R2 = date(2026, 9, 30)
AFTER_R2 = date(2026, 11, 20)
NONSENSE = "qwxz plmokn zzzyx"
BEFORE_ANY_POLICY = date(2020, 1, 1)


async def _lookup(ctx: ToolContext, **kwargs: Any) -> PolicyResult:
    result = await lookup_policy(PolicyQuery(**kwargs), ctx)
    assert isinstance(result, Ok), result
    return result.data


class PolicyLookupContract:
    async def test_clauses_come_from_the_snapshot_in_force(
        self, policy_ctx: ToolContext, knowledge: KnowledgeBase
    ) -> None:
        for day in (BEFORE_R2, AFTER_R2):
            data = await _lookup(policy_ctx, query="trả hàng", as_of=day)

            snapshot = snapshot_at(knowledge, day)
            assert data.snapshot_id == snapshot.snapshot_id
            assert data.as_of == day
            assert data.clauses
            for clause in data.clauses:
                found = snapshot.clause(clause.clause_id)
                assert found is not None
                revision, _ = found
                assert (clause.doc_id, clause.revision) == (
                    revision.doc_id,
                    revision.revision,
                )

    async def test_clause_text_states_its_revisions_parameters(
        self, policy_ctx: ToolContext
    ) -> None:
        # A slot left unrendered reaches the customer as "{{param:...}}".
        for day, days in ((BEFORE_R2, "30"), (AFTER_R2, "15")):
            data = await _lookup(policy_ctx, query="thời hạn trả hàng", as_of=day)
            window = next(c for c in data.clauses if c.clause_id == "RET-2.1")

            assert all("{{" not in c.text for c in data.clauses)
            assert days in window.text

    async def test_the_returns_revision_follows_the_date(
        self, policy_ctx: ToolContext
    ) -> None:
        before = await _lookup(policy_ctx, query="thời hạn trả hàng", as_of=BEFORE_R2)
        after = await _lookup(policy_ctx, query="thời hạn trả hàng", as_of=AFTER_R2)

        assert {c.revision for c in before.clauses if c.doc_id == "returns"} == {1}
        assert {c.revision for c in after.clauses if c.doc_id == "returns"} == {2}

    async def test_depends_on_closure_is_complete(
        self, policy_ctx: ToolContext
    ) -> None:
        data = await _lookup(
            policy_ctx, query="sản phẩm giảm giá trả hàng", as_of=AFTER_R2
        )

        ids = {c.clause_id for c in data.clauses}
        assert "RET-2.4" in ids
        for clause in data.clauses:
            assert set(clause.depends_on) <= ids

    async def test_a_topic_restricts_the_matched_clauses(
        self, policy_ctx: ToolContext
    ) -> None:
        data = await _lookup(
            policy_ctx, query="giảm giá", topic="exchange", as_of=AFTER_R2
        )

        in_topic = {c.clause_id for c in data.clauses if c.doc_id == "exchange"}
        assert in_topic
        reachable = {d for c in data.clauses for d in c.depends_on} | in_topic
        assert {c.clause_id for c in data.clauses} <= reachable

    async def test_an_unrelated_query_abstains(self, policy_ctx: ToolContext) -> None:
        data = await _lookup(policy_ctx, query=NONSENSE, as_of=AFTER_R2)

        assert data.decision is Decision.ABSTAIN
        assert data.clauses == ()

    async def test_as_of_defaults_to_the_context_subject(
        self, policy_ctx: ToolContext
    ) -> None:
        data = await _lookup(policy_ctx, query="giao hàng")

        assert data.snapshot_id == policy_ctx.policy.snapshot_id
        assert data.as_of == policy_ctx.policy.as_of

    async def test_a_date_before_any_policy_is_invalid_input(
        self, policy_ctx: ToolContext
    ) -> None:
        result = await lookup_policy(
            PolicyQuery(query="trả hàng", as_of=BEFORE_ANY_POLICY), policy_ctx
        )

        assert isinstance(result, Err)
        assert result.code is ErrorCode.INVALID_INPUT
