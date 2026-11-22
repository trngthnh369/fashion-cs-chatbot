"""``fashioncs run``: the channel's process loop on the real ports (Phase 6).

It serves what the webhook stored: the queue worker runs turns on the real
model client and the indexed retrieval, the sender sends through the Graph
API, the sweeps run on their interval. The webhook itself is an ASGI app
(``api.app.create_app``) that needs a server, which is not installed: taking
the channel live is the owner's step.

``missing`` lists what a real run needs and the settings lack; ``serve``
refuses to start while anything is missing, and ``production_ports`` refuses
a missing encoder or a stale index. Nothing falls back to a fake: the fakes
belong to the tests and the offline demo (``fashioncs demo``).

The index is pinned at start: the traces name that build, and a republish
while the process runs makes policy lookups refuse as stale. A reindex takes
a restart. A job failing ``loop_failure_limit`` steps in a row stops the
process (``JobFailing``), so a supervisor sees the exit instead of a process
that looks healthy and answers nobody.
"""

from __future__ import annotations

import asyncio
from contextlib import AsyncExitStack
from datetime import UTC, datetime

import structlog

from fashioncs.config import PROJECT_ROOT, Settings
from fashioncs.db.engine import create_engine, create_session_factory, warm_up
from fashioncs.knowledge.normalize import load_teencode
from fashioncs.knowledge.sources import load_knowledge
from fashioncs.production import build_http_graph, build_llm, production_ports
from fashioncs.runtime import (
    build_contexts,
    build_jobs,
    build_runner,
    build_scheduler,
    build_sender,
    build_worker,
)
from fashioncs.scheduler import stop_on_signals
from fashioncs.tools.base import SystemClock

log = structlog.get_logger(__name__)


def missing(settings: Settings) -> list[str]:
    """What a real run needs that the settings lack (names only, no values)."""
    needs = {
        "FASHIONCS_MESSENGER_PAGE_TOKENS": bool(settings.messenger_page_tokens),
        "FASHIONCS_MESSENGER_APP_SECRET": settings.messenger_app_secret is not None,
        "FASHIONCS_MESSENGER_APP_ID": settings.messenger_app_id is not None,
        "FASHIONCS_ANTHROPIC_API_KEY": settings.anthropic_api_key is not None,
    }
    gaps = [name for name, ok in needs.items() if not ok]
    if settings.app_mode in ("test", "simulator"):
        gaps.append("FASHIONCS_APP_MODE (dev or prod, not test or simulator)")
    return gaps


def _now() -> datetime:
    return datetime.now(UTC)


async def serve(settings: Settings) -> None:
    """Run the loop until Ctrl+C or SIGTERM; in-flight work finishes first.

    Everything opened is closed on the way out, in reverse order, whatever
    fails: the signal handlers are given back only after the clients closed,
    so a Ctrl+C during the cleanup cannot cut it short.
    """
    gaps = missing(settings)
    if gaps:
        raise RuntimeError("cannot run without: " + ", ".join(gaps))
    async with AsyncExitStack() as opened:
        engine = create_engine(settings)
        opened.push_async_callback(engine.dispose)
        await warm_up(engine)
        sessions = create_session_factory(engine)
        knowledge = load_knowledge(settings.knowledge_dir)
        teencode_path = settings.knowledge_dir / "teencode.yaml"
        search, policy, build_id = await production_ports(
            sessions, knowledge, teencode_path, PROJECT_ROOT
        )
        stop = asyncio.Event()
        opened.callback(stop_on_signals(stop))
        llm = build_llm(settings)
        opened.push_async_callback(llm.aclose)
        graph = build_http_graph(settings)
        opened.push_async_callback(graph.client.aclose)
        contexts = build_contexts(
            settings, sessions, knowledge, search, policy, SystemClock(), build_id
        )
        teencode = load_teencode(teencode_path)
        runner = build_runner(settings, sessions, llm, contexts, teencode, _now)
        worker = build_worker(settings, sessions, runner, _now, graph)
        sender = build_sender(settings, sessions, graph, _now)
        jobs = build_jobs(settings, sessions, worker, sender, _now)
        scheduler = build_scheduler(settings, jobs)
        await scheduler.run(stop)
