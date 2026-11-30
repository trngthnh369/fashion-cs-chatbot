"""Integration tests need the compose stack: skip locally if it is down, fail in CI.

They run against their own database, ``fashioncs_test``, created and migrated here.
Seeding tests truncate every table, so they must never touch the ``fashioncs``
database a developer runs the bot against.
"""

from __future__ import annotations

import asyncio
import os
import socket
from collections.abc import AsyncIterator
from dataclasses import replace
from datetime import datetime
from pathlib import Path
from urllib.parse import urlsplit

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import text
from sqlalchemy.ext.asyncio import AsyncEngine, create_async_engine

from fashioncs.config import Settings
from fashioncs.data.dataset import Dataset, vn_date
from fashioncs.data.generate import generate
from fashioncs.data.load import load_dataset
from fashioncs.db.engine import create_engine, create_session_factory, warm_up
from fashioncs.eval.oracle.facts import Oracle
from fashioncs.eval.scenario_run import EvalWorld
from fashioncs.eval.tier2 import clear_bot_data
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.snapshot import PolicyContext
from fashioncs.knowledge.sources import KnowledgeBase, load_knowledge
from fashioncs.tools.base import (
    FixedClock,
    MemoryTrace,
    ToolContext,
    ToolLimits,
    VerifiedCaller,
)
from fashioncs.tools.fakes import FakePolicyLookup, FakeProductSearch
from tool_support import FIXTURE_PSID, WORLD_NOW, ContextFactory

_DEFAULTS = Settings(_env_file=None)
# Derived from the settings defaults, the single source of the stack ports.
STACK_PORTS = {
    "postgres": _DEFAULTS.postgres_port,
    "redis": urlsplit(_DEFAULTS.redis_url.get_secret_value()).port or 6379,
}
TEST_DB = "fashioncs_test"
ALEMBIC_INI = Path(__file__).resolve().parents[2] / "alembic.ini"


def _reachable(port: int) -> bool:
    try:
        with socket.create_connection(("127.0.0.1", port), timeout=1.0):
            return True
    except OSError:
        return False


@pytest.fixture(scope="session", autouse=True)
def _require_stack() -> None:
    down = [name for name, port in STACK_PORTS.items() if not _reachable(port)]
    if not down:
        return
    message = f"compose stack not reachable ({', '.join(down)}); run `fashioncs up`"
    if os.environ.get("CI"):
        pytest.fail(message)
    pytest.skip(message)


async def _ensure_database(settings: Settings) -> None:
    admin_url = settings.database_url().set(database="postgres")
    engine = create_async_engine(admin_url, isolation_level="AUTOCOMMIT")
    try:
        async with engine.connect() as conn:
            exists = await conn.scalar(
                text("SELECT 1 FROM pg_database WHERE datname = :name"),
                {"name": TEST_DB},
            )
            if not exists:
                # Constant identifier: CREATE DATABASE takes no bind parameters.
                await conn.execute(text(f'CREATE DATABASE "{TEST_DB}"'))
    finally:
        await engine.dispose()


@pytest.fixture(scope="session")
def _test_database(_require_stack: None) -> Settings:
    """Create and migrate ``fashioncs_test`` once per session."""
    settings = Settings(_env_file=None, postgres_db=TEST_DB)
    asyncio.run(_ensure_database(settings))
    config = Config(str(ALEMBIC_INI))
    config.attributes["settings"] = settings
    command.upgrade(config, "head")
    return settings


@pytest.fixture
def settings(_test_database: Settings) -> Settings:
    """Overrides the root fixture: integration tests only see the test database."""
    if not _test_database.postgres_db.endswith("_test"):
        pytest.fail(f"refusing to run against {_test_database.postgres_db!r}")
    return _test_database


# --- Seeded database for the tool tests ---------------------------------------------

KNOWLEDGE_DIR = Path(__file__).resolve().parents[2] / "knowledge"


@pytest.fixture(scope="session")
def knowledge() -> KnowledgeBase:
    return load_knowledge(KNOWLEDGE_DIR)


@pytest.fixture(scope="session")
def dataset(knowledge: KnowledgeBase) -> Dataset:
    return generate(knowledge)


@pytest.fixture
async def seeded_engine(
    settings: Settings, dataset: Dataset
) -> AsyncIterator[AsyncEngine]:
    """The shipped dataset, loaded, with no bot data left by earlier tests.

    Function scoped: an async engine must not outlive the test's event loop.
    The load is a no-op when the dataset hash already matches.
    """
    engine = create_engine(settings)
    # The kill switch too: a test that silences the bot must not silence the next.
    await clear_bot_data(engine)
    await load_dataset(engine, dataset)
    await warm_up(engine)
    yield engine
    await engine.dispose()


# These tests check behaviour, not latency: the dev stack shares a small Docker VM
# with other projects, so the 0.5 s production budget makes them flaky. Timeouts
# are unit-tested (test_tool_base.py); latency is measured in Phase 7.
BEHAVIOUR_TIMEOUT_S = 5.0
BEHAVIOUR_BUDGETS = {
    "tool_read_timeout_s": BEHAVIOUR_TIMEOUT_S,
    "tool_write_timeout_s": BEHAVIOUR_TIMEOUT_S,
}


@pytest.fixture
def behaviour_budgets() -> dict[str, float]:
    """Settings updates giving a whole run (the walk-through, a Tier 1
    scenario) the behaviour budget instead of the production one."""
    return dict(BEHAVIOUR_BUDGETS)


@pytest.fixture
def make_ctx(
    seeded_engine: AsyncEngine,
    knowledge: KnowledgeBase,
    dataset: Dataset,
    settings: Settings,
) -> ContextFactory:
    sessions = create_session_factory(seeded_engine)
    search = FakeProductSearch.from_dataset(dataset)

    def build(
        *,
        psid: str = FIXTURE_PSID,
        now: datetime = WORLD_NOW,
        conversation_id: str = "conv-1",
        inbound_hwm: int = 0,
        timeout_s: float = BEHAVIOUR_TIMEOUT_S,
        page_id: str = "page-1",
        page_budget: int | None = None,
    ) -> ToolContext:
        base = ToolLimits.from_settings(settings)
        limits = replace(
            base,
            read_timeout_s=timeout_s,
            write_timeout_s=timeout_s,
            lookup_page_failure_budget=page_budget or base.lookup_page_failure_budget,
        )
        return ToolContext(
            app_mode="test",
            sessions=sessions,
            clock=FixedClock(now),
            conversation_id=conversation_id,
            caller=VerifiedCaller("messenger", page_id, psid),
            knowledge=knowledge,
            policy=PolicyContext.general(knowledge, vn_date(now)),
            build_id="build-test",
            inbound_hwm=inbound_hwm,
            limits=limits,
            product_search=search,
            policy_lookup=FakePolicyLookup(),
            trace=MemoryTrace(),
        )

    return build


@pytest.fixture
def world(
    seeded_engine: AsyncEngine,
    settings: Settings,
    knowledge: KnowledgeBase,
    dataset: Dataset,
) -> EvalWorld:
    """The Tier 1 runner's world on the cleared, seeded test database."""
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    sessions = create_session_factory(seeded_engine)
    oracle = Oracle(dataset.tables, knowledge, settings.stock_low_max)
    budgeted = settings.model_copy(update=BEHAVIOUR_BUDGETS)
    return EvalWorld(budgeted, sessions, knowledge, dataset, teencode, oracle)
