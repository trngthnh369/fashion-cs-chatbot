"""``fashioncs`` command line: one cross-platform entry point (no Makefile).

Run as ``uv run fashioncs <command>``; the same commands work in PowerShell on
Windows and in CI. Tools run through ``sys.executable -m`` so they always use the
project's virtual environment.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import shutil
import subprocess  # fixed argv lists only, never a shell string
import sys
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Annotated, Any, Literal, NoReturn

import typer
from sqlalchemy.exc import DBAPIError

from fashioncs.config import PROJECT_ROOT, Settings, get_settings
from fashioncs.eval.labels import TIER1_LABEL

# The data commands pull in the generator, validator and ORM models; importing them
# lazily keeps `up`, `lint` and `test` start-up fast.
if TYPE_CHECKING:
    from sqlalchemy.ext.asyncio import AsyncEngine

    from fashioncs.data.dataset import Dataset
    from fashioncs.data.load import LoadResult
    from fashioncs.data.validate import Issue

app = typer.Typer(
    help="Fashion CS chatbot developer commands.",
    no_args_is_help=True,
    add_completion=False,
    # The pretty traceback prints exception messages and can print locals; an
    # error goes to the logging excepthook instead (type and frames only).
    pretty_exceptions_enable=False,
)
eval_app = typer.Typer(
    help="Evaluation runs (retrieval: Phase 3; end to end: Phase 7).",
    no_args_is_help=True,
)
embed_cache_app = typer.Typer(help="Embedding cache (Phase 3).", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
app.add_typer(embed_cache_app, name="embed-cache")
# Owner-approved retrieval gaps (eval ci's ratchet), and what Tier 1 measures.
KNOWN_GAPS = PROJECT_ROOT / "eval" / "known_gaps.yaml"


@app.callback()
def _configure() -> None:
    # Every command logs under the allowlist: ids and codes, never customer text.
    # Settings that do not load must not stop commands that never read them
    # (`down`, `lint`): logging then runs at INFO and the command decides.
    from pydantic import ValidationError

    from fashioncs.obs.logging import configure_logging

    try:
        level = get_settings().log_level
    except ValidationError:
        level = "INFO"
    configure_logging(level)


def _run(argv: list[str], env: dict[str, str] | None = None) -> None:
    """Run ``argv`` from the project root and exit with its return code on failure.

    ``env`` adds variables to the inherited environment (never replaces it).
    """
    if shutil.which(argv[0]) is None:
        typer.echo(f"{argv[0]} is not on PATH; install it first.", err=True)
        raise typer.Exit(127)
    typer.echo("$ " + " ".join(argv), err=True)
    full = {**os.environ, **env} if env else None
    result = subprocess.run(argv, cwd=PROJECT_ROOT, env=full, check=False)  # noqa: S603
    if result.returncode != 0:
        raise typer.Exit(result.returncode)


def _python_module(module: str, *args: str) -> list[str]:
    return [sys.executable, "-m", module, *args]


def _not_yet(phase: str) -> NoReturn:
    typer.echo(f"Not implemented yet: arrives in {phase}.", err=True)
    raise typer.Exit(2)


@app.command()
def up() -> None:
    """Start Postgres and Redis and wait until both are healthy."""
    _run(["docker", "compose", "up", "-d", "--wait"])


@app.command()
def down(
    volumes: Annotated[
        bool, typer.Option("--volumes", "-v", help="Also delete the data volumes.")
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Do not ask before deleting volumes.")
    ] = False,
) -> None:
    """Stop the compose stack."""
    if volumes and not yes:
        typer.confirm("Delete the Postgres and Redis data volumes?", abort=True)
    _run(["docker", "compose", "down", *(["-v"] if volumes else [])])


@app.command()
def migrate(
    revision: Annotated[str, typer.Argument(help="Target revision.")] = "head",
) -> None:
    """Apply Alembic migrations."""
    _run(_python_module("alembic", "upgrade", revision))


@app.command(
    context_settings={"allow_extra_args": True, "ignore_unknown_options": True}
)
def test(ctx: typer.Context) -> None:
    """Run pytest; extra arguments are passed through."""
    _run(_python_module("pytest", *ctx.args))


@app.command()
def lint() -> None:
    """Ruff lint and format check."""
    _run(_python_module("ruff", "check", "."))
    _run(_python_module("ruff", "format", "--check", "."))


@app.command()
def typecheck() -> None:
    """mypy --strict on src/."""
    _run(_python_module("mypy", "--strict", "src"))


def _build_dataset(settings: Settings) -> tuple[Dataset, list[Issue]]:
    """Generate and validate; an authoring error in ``knowledge/`` exits 1 cleanly."""
    from fashioncs.data.generate import generate
    from fashioncs.data.validate import validate
    from fashioncs.knowledge.sources import SourceError, load_knowledge

    try:
        knowledge = load_knowledge(settings.knowledge_dir)
    except SourceError as exc:
        typer.echo(f"knowledge error: {exc}", err=True)
        raise typer.Exit(1) from exc
    dataset = generate(knowledge, settings.data_seed)
    issues = validate(dataset, knowledge, settings.knowledge_dir / "brand.md")
    return dataset, issues


def _report(dataset: Dataset, issues: list[Issue]) -> None:
    typer.echo(f"dataset sha256 {dataset.sha256()}")
    typer.echo(f"seed {dataset.seed}, as_of {dataset.as_of}")
    for name, count in dataset.counts().items():
        typer.echo(f"  {name:<16} {count:>6}")
    for issue in issues:
        typer.echo(f"  {issue}", err=True)
    typer.echo(f"{len(issues)} issue(s)")


@app.command(name="validate")
def validate_data() -> None:
    """Generate the synthetic dataset and validate it with the knowledge files."""
    dataset, issues = _build_dataset(get_settings())
    _report(dataset, issues)
    if issues:
        raise typer.Exit(1)


@app.command()
def seed(
    force: Annotated[
        bool,
        typer.Option(
            "--force",
            help="Reload even if loaded; DELETES operational rows (drafts, tickets).",
        ),
    ] = False,
    yes: Annotated[
        bool, typer.Option("--yes", "-y", help="Do not ask before --force deletes.")
    ] = False,
) -> None:
    """Load the synthetic catalog, customers and orders (idempotent)."""
    from fashioncs.data.load import SeedRefused

    settings = get_settings()
    if settings.app_mode == "prod":
        typer.echo("seed is synthetic demo data and never runs in prod", err=True)
        raise typer.Exit(1)
    dataset, issues = _build_dataset(settings)
    _report(dataset, issues)
    if issues:
        typer.echo("refusing to seed invalid data", err=True)
        raise typer.Exit(1)
    try:
        if force and not yes:
            busy = asyncio.run(_operational_rows(settings))
            target = f"{settings.postgres_db}@{settings.postgres_host}"
            typer.confirm(
                f"--force deletes {busy} operational rows in {target} and reloads. "
                "Continue?",
                abort=True,
            )
        result = asyncio.run(_seed(settings, dataset, force))
    except SeedRefused as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    except (DBAPIError, OSError) as exc:
        typer.echo(
            f"database error ({type(exc).__name__}); is the stack up "
            "(`fashioncs up`) and migrated (`fashioncs migrate`)?",
            err=True,
        )
        raise typer.Exit(1) from exc
    typer.echo("loaded" if result.changed else "already loaded, nothing to do")


async def _operational_rows(settings: Settings) -> int:
    from fashioncs.data.load import operational_row_count
    from fashioncs.db.engine import create_engine

    engine = create_engine(settings)
    try:
        return await operational_row_count(engine)
    finally:
        await engine.dispose()


async def _seed(settings: Settings, dataset: Dataset, force: bool) -> LoadResult:
    from fashioncs.data.load import load_dataset
    from fashioncs.db.engine import create_engine

    engine = create_engine(settings)
    try:
        return await load_dataset(engine, dataset, force=force)
    finally:
        await engine.dispose()


EncoderOption = Annotated[
    str,
    typer.Option(
        "--encoder",
        help="cache: the committed embedding cache (keyless); live: the local model.",
    ),
]


def _encoder_kind(value: str) -> Literal["cache", "live"]:
    if value not in ("cache", "live"):
        typer.echo("--encoder is cache or live", err=True)
        raise typer.Exit(2)
    return "cache" if value == "cache" else "live"


def _domain_errors() -> tuple[type[Exception], ...]:
    """The refusals a command reports as one line: their messages are ours."""
    from fashioncs.retrieval.encoder import EmbeddingCacheMiss
    from fashioncs.retrieval.generations import UntunedGeneration
    from fashioncs.retrieval.indexer import (
        GenerationMismatch,
        IndexTooLarge,
        KnowledgeRejected,
    )
    from fashioncs.retrieval.models import DiskBudgetError
    from fashioncs.retrieval.ops import GateFailed
    from fashioncs.retrieval.search import IndexNotReady

    return (
        EmbeddingCacheMiss,
        UntunedGeneration,
        GenerationMismatch,
        IndexTooLarge,
        KnowledgeRejected,
        DiskBudgetError,
        GateFailed,
        IndexNotReady,
    )


DATABASE_HINT = (
    "is the stack up, migrated and seeded (`fashioncs up`, `migrate`, `seed`)?"
)


def _with_engine[T](work: Callable[[AsyncEngine], Awaitable[T]]) -> T:
    from fashioncs.db.engine import create_engine

    async def run() -> T:
        engine = create_engine(get_settings())
        try:
            return await work(engine)
        finally:
            await engine.dispose()

    try:
        return asyncio.run(run())
    except _domain_errors() as exc:
        typer.echo(f"{type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    except (DBAPIError, ConnectionError, TimeoutError) as exc:
        typer.echo(f"database error ({type(exc).__name__}); {DATABASE_HINT}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def index(
    encoder: EncoderOption = "cache",
    skip_gate: Annotated[
        bool,
        typer.Option(
            "--skip-gate",
            help="Publish over a failed or missing gate (dev or test database only).",
        ),
    ] = False,
    reason: Annotated[
        str | None,
        typer.Option("--reason", help="Why the gate is skipped; kept with the build."),
    ] = None,
) -> None:
    """Chunk and index the knowledge base and catalog; publish if the gate passes."""
    from fashioncs.eval.context import load_context
    from fashioncs.retrieval.ops import GateFailed, check_skip_gate, run_index

    settings = get_settings()
    # Only a mode the process declared counts: the default "dev" names no database.
    app_mode = settings.app_mode if "app_mode" in settings.model_fields_set else None
    if skip_gate:
        try:
            check_skip_gate(app_mode, reason)  # before any build work
        except GateFailed as exc:
            typer.echo(str(exc), err=True)
            raise typer.Exit(2) from exc
    kind = _encoder_kind(encoder)
    ctx = load_context(PROJECT_ROOT)
    outcome, failures = _with_engine(
        lambda engine: run_index(
            engine,
            ctx,
            PROJECT_ROOT,
            kind,
            skip_gate=skip_gate,
            skip_reason=reason,
            app_mode=app_mode,
        )
    )
    if not outcome.created:
        typer.echo(f"index {outcome.build_id} is current, nothing to do")
        return
    typer.echo(
        f"build {outcome.build_id}: {outcome.new_chunks} new chunks, "
        f"{outcome.new_vectors} new vectors"
    )
    if failures:
        typer.echo("not published, the dev gate failed:\n  " + "\n  ".join(failures))
        raise typer.Exit(1)
    if skip_gate:
        typer.echo(
            f"published WITHOUT the retrieval gate (--skip-gate, {app_mode}); "
            "the reason and the gate's failures are in the build's eval_report"
        )
    else:
        typer.echo("published")


@embed_cache_app.command("refresh")
def embed_cache_refresh() -> None:
    """Re-embed the cache inputs with the installed model of the active generation."""
    from fashioncs.eval.cache import refresh
    from fashioncs.eval.context import load_context
    from fashioncs.retrieval.generations import generation_1
    from fashioncs.retrieval.ops import make_encoder

    generation = generation_1()
    rows = refresh(
        load_context(PROJECT_ROOT),
        generation,
        make_encoder(generation, "live", PROJECT_ROOT),
        PROJECT_ROOT,
    )
    typer.echo(f"wrote {rows} vectors for generation {generation.generation_id}")


@eval_app.command("retrieval")
def eval_retrieval(
    split: Annotated[
        str, typer.Option("--split", help="dev, or test once frozen")
    ] = "dev",
    encoder: EncoderOption = "cache",
    write_baseline: Annotated[
        bool, typer.Option("--write-baseline", help="Record a passing dev run.")
    ] = False,
) -> None:
    """Tier 1 retrieval gate (Phase 3): golden set against the published index.

    Strict: every cell below its threshold fails, known gaps included (only
    ``eval ci`` reads ``eval/known_gaps.yaml``).
    """
    report, failures = _retrieval_report(split, encoder, write_baseline)
    _echo_retrieval(report, split)
    if failures:
        typer.echo("gate failed:\n  " + "\n  ".join(failures))
        raise typer.Exit(1)
    typer.echo("gate passed")


def _retrieval_report(
    split: str, encoder: str, write_baseline: bool
) -> tuple[dict[str, Any], list[str]]:
    """The strict gate's report and failing cells (exit 1 if it cannot run)."""
    from fashioncs.eval.context import load_context
    from fashioncs.retrieval.ops import GateFailed, run_evaluate

    kind = _encoder_kind(encoder)
    ctx = load_context(PROJECT_ROOT)
    try:
        return _with_engine(
            lambda engine: run_evaluate(
                engine,
                ctx,
                PROJECT_ROOT,
                kind,
                split=split,
                write_baseline=write_baseline,
            )
        )
    except GateFailed as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc


def _echo_retrieval(report: dict[str, Any], split: str) -> None:
    accented = report["metrics"]["variants"]["accented"]
    typer.echo(
        f"{split}: kb recall@5 {accented['kb_recall5']['mean']:.3f}, "
        f"MRR {accented['kb_mrr']['mean']:.3f}, "
        f"product recall@5 {accented['product_recall5']['mean']:.3f}"
    )
    if report["floor"]:
        typer.echo(
            "floor, not blocking (gated end to end by `fashioncs eval e2e`):\n  "
            + "\n  ".join(report["floor"])
        )


def _applicability_blocking() -> list[str]:
    """Print the applicability check's measurement; return its blocking lines."""
    from fashioncs.eval.applicability_eval import measure
    from fashioncs.knowledge.sources import load_knowledge

    m = measure(load_knowledge(PROJECT_ROOT / "knowledge"))
    for line in m.lines():
        typer.echo(line)
    return m.blocking()


@eval_app.command("applicability")
def eval_applicability() -> None:
    """The clause-pick applicability check against generated wrong selections
    (Phase 7.3; keyless). Exit 1 on any accepted mutant, a false-reject above
    the target, or an empty generator; the false-accept target is reported as a
    bound when the corpus gives fewer than 150 mutants, never as passed."""
    if blocking := _applicability_blocking():
        typer.echo("failed:\n  " + "\n  ".join(blocking))
        raise typer.Exit(1)


@eval_app.command("e2e")
def eval_e2e(
    split: Annotated[
        str, typer.Option("--split", help="dev, or test once frozen")
    ] = "dev",
    yes: Annotated[
        bool, typer.Option("--yes", help="Spend: one paid model call per query.")
    ] = False,
) -> None:
    """End-to-end retrieval gate: understanding, then retrieval (Phase 4 done).

    Embeds with the live local model (restored text is not in the cache).
    Exit 0 passed, 1 failed, 2 not run (no key, bad split, no --yes, or an
    understanding call that fell back).
    """
    from urllib.parse import urlsplit

    from fashioncs.eval.context import load_context
    from fashioncs.eval.e2e import (
        RETRIES,
        NotMeasured,
        require_key,
        require_split,
        run_e2e,
    )
    from fashioncs.eval.retrieval_eval import query_texts
    from fashioncs.llm.anthropic_client import AnthropicLLM

    settings = get_settings()
    try:
        require_key(settings)
        require_split(split)
    except NotMeasured as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    ctx = load_context(PROJECT_ROOT)
    calls = len(query_texts(ctx.golden.split(split)))
    model = settings.llm_fast_model  # the understanding call's tier (FAST)
    if not yes:
        host = urlsplit(settings.anthropic_base_url).hostname
        typer.echo(
            f"{calls} understanding calls (up to {calls * (1 + RETRIES)} with "
            f"retries) on {model} via {host} (paid API); not run. "
            "Re-run with --yes to spend.",
            err=True,
        )
        raise typer.Exit(2)

    async def work(engine: AsyncEngine) -> tuple[dict[str, Any], list[str]]:
        llm = AnthropicLLM(settings)
        try:
            return await run_e2e(
                engine, ctx, PROJECT_ROOT, llm, split=split, model=model
            )
        finally:
            await llm.aclose()

    try:
        report, failures = _with_engine(work)
    except NotMeasured as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc
    typer.echo(f"{split}: {len(report['restored'])} queries restored by the model")
    if failures:
        typer.echo("end-to-end gate failed:\n  " + "\n  ".join(failures))
        raise typer.Exit(1)
    typer.echo("end-to-end gate passed")


@eval_app.command("tune")
def eval_tune(encoder: EncoderOption = "cache") -> None:
    """Tune the answer-decision thresholds on the dev split only."""
    from fashioncs.eval.context import load_context
    from fashioncs.retrieval.ops import run_tune

    kind = _encoder_kind(encoder)
    ctx = load_context(PROJECT_ROOT)
    payload = _with_engine(lambda engine: run_tune(engine, ctx, PROJECT_ROOT, kind))
    typer.echo(json.dumps(payload["report"], indent=1))


@eval_app.command("bakeoff")
def eval_bakeoff() -> None:
    """Embedding bake-off on the dev split (downloads the candidate models)."""
    from fashioncs.eval.bakeoff import run_bakeoff
    from fashioncs.eval.context import load_context

    stem = f"bakeoff-{datetime.now(UTC).date().isoformat()}"
    data = run_bakeoff(load_context(PROJECT_ROOT), PROJECT_ROOT / "eval/reports", stem)
    typer.echo(f"chosen by the rule: {data['decision']['chosen']}")


@eval_app.command("rerank-bakeoff")
def eval_rerank_bakeoff(
    only: Annotated[
        str | None, typer.Option("--only", help="Run one candidate by name.")
    ] = None,
    max_hours: Annotated[
        float | None,
        typer.Option(
            "--max-hours",
            help="Stop scoring a candidate after this long; saved scores resume.",
        ),
    ] = None,
) -> None:
    """Reranker bake-off on the dev split (downloads candidates, smallest first)."""
    from fashioncs.eval.context import load_context
    from fashioncs.eval.rerank_bakeoff import (
        collect_dev,
        corpus_of,
        run_all,
        stem_for,
        write_report,
    )
    from fashioncs.retrieval.reranker import RERANKERS

    if only is not None and only not in RERANKERS:
        typer.echo(f"unknown candidate {only!r}; one of {sorted(RERANKERS)}", err=True)
        raise typer.Exit(2)
    specs = [RERANKERS[only]] if only else list(RERANKERS.values())
    ctx = load_context(PROJECT_ROOT)
    dev = _with_engine(lambda engine: collect_dev(engine, ctx, PROJECT_ROOT))
    max_seconds = None if max_hours is None else max_hours * 3600
    data = run_all(dev, corpus_of(ctx), specs, PROJECT_ROOT, typer.echo, max_seconds)
    stem = stem_for() + (f"-{only}" if only else "")
    path = write_report(data, PROJECT_ROOT / "eval/reports", stem)
    typer.echo(f"report: {path}")


@eval_app.command("ci")
def eval_ci() -> None:
    """Tier 1, keyless: the whole suite (scenarios included), then the retrieval gate.

    Tier 1 measures the controller under a scripted model (``FakeLLM`` scripts,
    keyword fakes), never the model's quality. The suite runs with ``CI=1``, so
    a stack that is down fails the run instead of skipping every integration
    test and scenario; the retrieval gate reads the published index with the
    committed embedding cache, under the known-gaps ratchet
    (``eval/known_gaps.yaml``), and every open gap is named. No model call.
    """
    from fashioncs.eval.known_gaps import KnownGapsError, load_known_gaps, ratchet

    try:  # before the 11-minute suite: a broken gaps file fails at once
        gaps = load_known_gaps(KNOWN_GAPS)
    except KnownGapsError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(1) from exc
    typer.echo(TIER1_LABEL)
    _run(_python_module("pytest", "-p", "no:cacheprovider"), env={"CI": "1"})
    report, failures = _retrieval_report("dev", "cache", False)
    _echo_retrieval(report, "dev")
    result = ratchet(report, failures, gaps)
    for gap, value in result.open:
        typer.echo(
            f"open known gap: {gap.cell} {value:.4f} below {gap.threshold} "
            f"(recorded {gap.recorded}, blocks below it; owner decision "
            f"{gap.decided}, {gap.decision})"
        )
    for gap in result.closed:
        typer.echo(
            f"known gap {gap.cell} now meets {gap.threshold}: the owner may "
            f"remove it from {KNOWN_GAPS.name}"
        )
    blocking = list(result.blocking) + _applicability_blocking()
    if blocking:
        typer.echo("eval ci failed:\n  " + "\n  ".join(blocking))
        raise typer.Exit(1)
    named = ", ".join(gap.cell for gap, _ in result.open) or "none"
    typer.echo(f"eval ci passed ({TIER1_LABEL}); open known gaps: {named}")


PLAN_DIR = "plans/261119-k7q2-fashion-cs-chatbot"
BASELINE = PROJECT_ROOT / "eval" / "baselines" / "baseline.json"


def _git(*args: str) -> str:
    out = subprocess.run(  # noqa: S603 - a fixed argv list
        ["git", *args],  # noqa: S607 - git from PATH, as every other git call
        cwd=PROJECT_ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    return out.stdout.strip()


def _revision() -> str:
    """The commit measured; ``+dirty`` when the working tree has changes."""
    dirty = "+dirty" if _git("status", "--porcelain") else ""
    return _git("rev-parse", "--short", "HEAD") + dirty


@eval_app.command("report")
def eval_report(
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Where the report pair is written")
    ] = PROJECT_ROOT / "eval" / "reports",
) -> None:
    """Tier 1 report (``tier1-<date>.md`` plus JSON): every scenario on the
    test database (``CI=1``), breakdowns by journey, writing style and turn
    type, the applicability bound, the open known gaps. Keyless."""
    import json
    import tempfile

    from fashioncs.data.dataset import vn_date
    from fashioncs.eval.applicability_eval import measure
    from fashioncs.eval.known_gaps import load_known_gaps
    from fashioncs.eval.oracle.claims import VALUE_KINDS
    from fashioncs.eval.report import Report, ScenarioRecord
    from fashioncs.eval.scenarios import load_scenarios
    from fashioncs.knowledge.sources import load_knowledge

    expected = {s.id for s in load_scenarios(PROJECT_ROOT / "eval" / "scenarios")}
    with tempfile.TemporaryDirectory() as tmp:
        records_path = Path(tmp) / "records.jsonl"
        argv = _python_module(
            "pytest",
            "-q",
            "-p",
            "no:cacheprovider",
            "tests/integration/test_scenarios.py::test_scenario",
            f"--eval-records={records_path}",
        )
        typer.echo("$ " + " ".join(argv), err=True)
        # Exit 1 is a failing scenario: the report is written with it (the
        # digest reads it). Any other non-zero exit is a broken run.
        code = subprocess.run(  # noqa: S603 - a fixed argv list
            argv, cwd=PROJECT_ROOT, env={**os.environ, "CI": "1"}, check=False
        ).returncode
        if code not in (0, 1) or not records_path.is_file():
            typer.echo(f"report: the scenario run broke (pytest exit {code})", err=True)
            raise typer.Exit(code or 1)
        lines = records_path.read_text(encoding="utf-8").splitlines()
    records = tuple(ScenarioRecord.from_json(json.loads(line)) for line in lines)
    if {r.id for r in records} != expected or len(records) != len(expected):
        typer.echo("report: the run did not record every scenario once", err=True)
        raise typer.Exit(1)
    report = Report(
        made=vn_date(datetime.now(UTC)),
        revision=_revision(),
        plan_revision=_git("log", "-1", "--format=%h", "--", PLAN_DIR),
        records=tuple(sorted(records, key=lambda r: r.id)),
        applicability=measure(load_knowledge(PROJECT_ROOT / "knowledge")),
        gaps=tuple(load_known_gaps(KNOWN_GAPS).values()),
        value_kinds=tuple(sorted(set(VALUE_KINDS.values()))),
    )
    _write_report(report, out_dir)


def _report_metrics(path: Path) -> dict[str, Any]:
    """A report's metrics, after checking the record-derived ones against its
    records (a hand-edited or stale metrics block is refused, never trusted)."""
    import json

    from fashioncs.eval.gate import GateError
    from fashioncs.eval.report import ScenarioRecord, record_metrics

    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        metrics: dict[str, Any] = data["metrics"]
        records = [ScenarioRecord.from_json(r) for r in data["records"]]
    except (OSError, ValueError, KeyError, IndexError, TypeError) as exc:
        raise GateError(f"{path} is not a report: {type(exc).__name__}") from exc
    derived = record_metrics(records)
    if differ := sorted(k for k, v in derived.items() if metrics.get(k) != v):
        raise GateError(f"{path}: metrics disagree with its records: {differ}")
    return metrics


@eval_app.command("gate")
def eval_gate(
    run: Annotated[Path, typer.Option("--run", help="A report JSON to check")],
    baseline: Annotated[
        Path, typer.Option("--baseline", help="The committed baseline report JSON")
    ] = BASELINE,
) -> None:
    """Tier 3 regression gate: ``--run`` against the baseline, at the plan's
    tolerances (``eval.gate``). Exit 0 passed, 1 failed, 2 not run (no
    baseline committed: the Tier 2 baseline is on the owner checklist)."""
    from fashioncs.eval.gate import GateError, compare

    if not baseline.is_file():
        typer.echo(f"gate not run: no baseline at {baseline} (owner checklist)")
        raise typer.Exit(2)
    try:
        result = compare(_report_metrics(baseline), _report_metrics(run))
    except GateError as exc:
        typer.echo(f"gate not run: {exc}", err=True)
        raise typer.Exit(2) from exc
    for key in result.not_measured:
        typer.echo(f"not measured: {key}")
    for line in result.indicative:
        typer.echo(f"indicative, not blocking: {line}")
    if result.blocking:
        typer.echo("gate failed:\n  " + "\n  ".join(result.blocking))
        raise typer.Exit(1)
    typer.echo("gate passed (every measured metric within tolerance)")


@eval_app.command("digest")
def eval_digest(
    report: Annotated[Path, typer.Option("--report", help="A report JSON")],
) -> None:
    """Failures of a report grouped by category, with a proposal per group
    (new scenarios, lexicon entries or claim types). Writes nothing."""
    import json

    from fashioncs.eval.digest import digest, lines
    from fashioncs.eval.report import ScenarioRecord

    data = json.loads(report.read_text(encoding="utf-8"))
    records = [ScenarioRecord.from_json(r) for r in data["records"]]
    for line in lines(digest(records)):
        typer.echo(line)


FAMILIES = PROJECT_ROOT / "eval" / "families"
LATENCY_PROTOCOL = PROJECT_ROOT / "eval" / "latency_protocol.yaml"


@eval_app.command("latency")
def eval_latency(
    yes: Annotated[bool, typer.Option("--yes", help="Spend: one run")] = False,
    burst: Annotated[str, typer.Option("--burst", help="A protocol burst")] = "single",
    concurrency: Annotated[int, typer.Option("--concurrency", min=1)] = 1,
    out: Annotated[
        Path, typer.Option("--out", help="The latency run's JSON")
    ] = PROJECT_ROOT / "eval" / "reports" / "latency.json",
) -> None:
    """HTTP-path latency at the frozen protocol (spends API credit): every
    coverage-set variant once over the real path, the send delay simulated.
    Exit 2: not run (no key, no ``--yes``, a burst or concurrency the protocol
    does not list). Feed the JSON to ``eval local --latency``."""
    from fashioncs.eval.families import coverage_set
    from fashioncs.eval.latency import load_protocol
    from fashioncs.eval.tier2 import estimate
    from fashioncs.knowledge.normalize import load_teencode
    from fashioncs.llm.pricing import load_prices

    settings = get_settings()
    if settings.anthropic_api_key is None:
        typer.echo("eval latency not run: no model key in .env (owner checklist)")
        raise typer.Exit(2)
    protocol = load_protocol(LATENCY_PROTOCOL)
    if burst not in protocol.bursts or concurrency not in protocol.concurrency:
        typer.echo(
            f"eval latency not run: {burst!r} x {concurrency} is not in the protocol"
        )
        raise typer.Exit(2)
    scenarios = coverage_set(
        FAMILIES, load_teencode(settings.knowledge_dir / "teencode.yaml")
    )
    typer.echo(
        "estimate: "
        + estimate(scenarios, 1, load_prices(), settings.llm_fast_model).line()
    )
    if not yes:
        typer.echo("eval latency not run: add --yes to spend it")
        raise typer.Exit(2)
    data = asyncio.run(_latency(settings, protocol, burst, concurrency))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    typer.echo(
        f"latency: blended p50 {data['blended_p50_s']:.2f} s, p95 "
        f"{data['blended_p95_s']:.2f} s (send delay simulated); "
        f"{data['spans']} spans, {data['aborted']} aborted, "
        f"{data['silent_turns']} silent turns; {out}"
    )


async def _latency(settings: Settings, protocol: Any, burst: str, n: int) -> Any:
    import secrets

    from fashioncs.data.generate import generate
    from fashioncs.data.load import load_dataset
    from fashioncs.db.engine import create_engine, create_session_factory, warm_up
    from fashioncs.demo import demo_settings, ensure_database, migrate
    from fashioncs.eval.families import coverage_set
    from fashioncs.eval.latency import measure, results
    from fashioncs.eval.tier2 import EVAL_DB, clear_bot_data
    from fashioncs.knowledge.normalize import load_teencode
    from fashioncs.knowledge.sources import load_knowledge
    from fashioncs.llm.anthropic_client import AnthropicLLM
    from fashioncs.production import build_llm

    run_id = secrets.token_hex(6)
    local = demo_settings(run_id, EVAL_DB).model_copy(
        update={"anthropic_api_key": settings.anthropic_api_key}
    )
    await ensure_database(local)
    await asyncio.to_thread(migrate, local)
    knowledge = load_knowledge(local.knowledge_dir)
    dataset = generate(knowledge)
    teencode = load_teencode(local.knowledge_dir / "teencode.yaml")
    engine = create_engine(local)
    bot, customer = build_llm(local), AnthropicLLM(local)
    try:
        await load_dataset(engine, dataset)
        await warm_up(engine)
        run = await measure(
            local,
            create_session_factory(engine),
            knowledge,
            dataset,
            teencode,
            bot,
            lambda _s: customer,
            coverage_set(FAMILIES, teencode),
            protocol,
            burst,
            n,
            clear=lambda: clear_bot_data(engine),
        )
    finally:
        await bot.aclose()
        await customer.aclose()
        await engine.dispose()
    return results(run, protocol, LATENCY_PROTOCOL)


@eval_app.command("cache-smoke")
def eval_cache_smoke(
    yes: Annotated[bool, typer.Option("--yes", help="Spend: two calls a node")] = False,
    out: Annotated[
        Path, typer.Option("--out", help="The smoke run's JSON")
    ] = PROJECT_ROOT / "eval" / "reports" / "cache-smoke.json",
) -> None:
    """Prompt-cache smoke test (spends API credit): each node whose prefix is
    meant to cache, called twice through its own request builder with
    different customer text; the second call must read the cache. Exit 2: not
    run (no key, no ``--yes``); 1: a node did not read its cache."""
    from fashioncs.eval.cache_smoke import estimate
    from fashioncs.llm.port import Tier
    from fashioncs.llm.pricing import load_prices

    settings = get_settings()
    if settings.anthropic_api_key is None:
        typer.echo("eval cache-smoke not run: no model key in .env (owner checklist)")
        raise typer.Exit(2)
    nodes = _cache_nodes(settings)
    models = {
        Tier.FAST: settings.llm_fast_model,
        Tier.STRONG: settings.llm_strong_model,
    }
    spend = estimate(nodes, load_prices(), models)
    typer.echo(f"estimate: at most USD {spend:.4f} for {2 * len(nodes)} calls")
    if not yes:
        typer.echo("eval cache-smoke not run: add --yes to spend it")
        raise typer.Exit(2)
    data = asyncio.run(_cache_smoke(settings, nodes))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for node in data["nodes"]:
        typer.echo(
            f"{node['node']}: {node['outcome']} (prefix {node['prefix_bytes']} "
            f"bytes, cache reads {node['cache_read_tokens']}, writes "
            f"{node['cache_write_tokens']})"
        )
    typer.echo(f"cache smoke: {'passed' if data['passed'] else 'failed'}; {out}")
    if not data["passed"]:
        raise typer.Exit(1)


def _cache_nodes(settings: Settings) -> Any:
    from fashioncs.eval.cache_smoke import cached_nodes
    from fashioncs.eval.families import coverage_set
    from fashioncs.knowledge.normalize import load_teencode

    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    return cached_nodes(coverage_set(FAMILIES, teencode)[0])


async def _cache_smoke(settings: Settings, nodes: Any) -> Any:
    from fashioncs.eval.cache_smoke import results, smoke
    from fashioncs.llm.anthropic_client import AnthropicLLM

    llm = AnthropicLLM(settings)
    try:
        return results(await smoke(llm, nodes))
    finally:
        await llm.aclose()


JUDGE_TRANSCRIPTS = PROJECT_ROOT / "eval" / "judge" / "transcripts" / "labels.yaml"
EXPORT_DIR = JUDGE_TRANSCRIPTS.parent  # gitignored: an export never enters git
JUDGE_RESULT = PROJECT_ROOT / "eval" / "judge" / "calibration-result.json"


@eval_app.command("judge-calibrate")
def eval_judge_calibrate(
    yes: Annotated[
        bool, typer.Option("--yes", help="Spend: one judge call per transcript")
    ] = False,
    labels: Annotated[
        Path, typer.Option("--file", help="The export the owner labelled")
    ] = JUDGE_TRANSCRIPTS,
    out: Annotated[Path, typer.Option("--out", help="The result JSON")] = JUDGE_RESULT,
) -> None:
    """Judge calibration (spends API credit): the judge scores the owner's
    labelled tone transcripts (the ``eval transcripts`` export) and the
    agreement per dimension is written, stamped with the judge's digest.
    Exit 2: not run (labels missing or malformed, no key, no ``--yes``)."""
    from fashioncs.eval.judge import (
        JUDGE_TIER,
        CalibrationError,
        estimate,
        load_calibration,
    )
    from fashioncs.llm.pricing import load_prices

    try:
        calibration = load_calibration(labels)
    except CalibrationError as exc:
        typer.echo(f"eval judge-calibrate not run: {exc}")
        raise typer.Exit(2) from exc
    typer.echo(f"calibration: {calibration.line()}")
    if calibration.status != "ready":
        typer.echo(
            "eval judge-calibrate not run: the owner's labels come first "
            "(eval/judge/README.md)"
        )
        raise typer.Exit(2)
    settings = get_settings()
    if settings.anthropic_api_key is None:
        typer.echo(
            "eval judge-calibrate not run: no model key in .env (owner checklist)"
        )
        raise typer.Exit(2)
    model = _model_for(settings, JUDGE_TIER)
    spend = estimate(len(calibration.transcripts), load_prices(), model)
    typer.echo(f"estimate: about USD {spend:.2f} on {model}")
    if not yes:
        typer.echo("eval judge-calibrate not run: add --yes to spend it")
        raise typer.Exit(2)
    data = asyncio.run(_calibrate(settings, calibration))
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(data, indent=1), encoding="utf-8")
    for name, a in data["agreement"].items():
        typer.echo(
            f"{name}: exact {a['exact']}, within one {a['within_one']}, "
            f"kappa {a['quadratic_weighted_kappa']} (n {a['n']})"
        )
    typer.echo(
        f"judge {data['judge_digest']}: {data['scored']} scored, "
        f"{len(data['excluded'])} excluded; no threshold, the owner decides; {out}"
    )


def _model_for(settings: Settings, tier: Any) -> str:
    from fashioncs.llm.port import Tier

    return {
        Tier.FAST: settings.llm_fast_model,
        Tier.STRONG: settings.llm_strong_model,
    }[tier]


async def _calibrate(settings: Settings, calibration: Any) -> Any:
    from fashioncs.eval.judge import JUDGE_TIER, calibrate
    from fashioncs.llm.anthropic_client import AnthropicLLM
    from fashioncs.llm.pricing import load_prices

    llm = AnthropicLLM(settings)
    try:
        return await calibrate(
            llm, calibration, _model_for(settings, JUDGE_TIER), load_prices()
        )
    finally:
        await llm.aclose()


@eval_app.command("transcripts")
def eval_transcripts(
    runs: Annotated[int, typer.Option("--runs", min=1, help="Runs per variant")] = 1,
    yes: Annotated[
        bool, typer.Option("--yes", help="Spend: the bot and the simulated customer")
    ] = False,
    out: Annotated[
        Path, typer.Option("--out", help="The export file (gitignored)")
    ] = JUDGE_TRANSCRIPTS,
) -> None:
    """Transcripts for the owner's tone labels (spends API credit): the
    coverage set played as ``eval local`` plays it, each conversation written
    to one YAML file with an empty label column, and no report. Simulated
    customers on synthetic data only: it refuses any database but the local
    ``*_eval_test`` one, and writes only under the gitignored
    ``EXPORT_DIR``. What was collected is written however the run stops (a
    file that appeared meanwhile is never overwritten: a sibling is used).
    Exit 2: not run (the file exists, outside ``EXPORT_DIR``, no key, no
    ``--yes``, a refused database); 1: stopped at the spend cap."""
    from fashioncs.data.dataset import vn_date
    from fashioncs.demo import DemoRefused
    from fashioncs.eval.families import counts, coverage_set
    from fashioncs.eval.judge import REQUIRED
    from fashioncs.eval.judge_tier2 import ExportRefused, write_transcripts
    from fashioncs.eval.tier2 import CAP_FACTOR, estimate
    from fashioncs.knowledge.normalize import load_teencode
    from fashioncs.llm.pricing import load_prices

    if not out.resolve().is_relative_to(EXPORT_DIR.resolve()):
        typer.echo(f"eval transcripts not run: --out must be under {EXPORT_DIR}")
        raise typer.Exit(2)
    if out.exists():
        typer.echo(
            f"eval transcripts not run: {out} exists (it may hold the owner's "
            "labels); move it first"
        )
        raise typer.Exit(2)
    settings = get_settings()
    if settings.anthropic_api_key is None:
        typer.echo("eval transcripts not run: no model key in .env (owner checklist)")
        raise typer.Exit(2)
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    scenarios = coverage_set(FAMILIES, teencode)
    prices = load_prices()
    shown = counts(scenarios)
    typer.echo(
        f"coverage set: {shown['families']} families, {shown['variants']} variants, "
        f"{runs} runs each"
    )
    planned = estimate(scenarios, runs, prices, settings.llm_fast_model)
    cap = planned.total_usd * CAP_FACTOR
    typer.echo(f"estimate: {planned.line()}; it stops past USD {cap:.2f}")
    if not yes:
        typer.echo("eval transcripts not run: add --yes to spend it")
        raise typer.Exit(2)
    collected: list[Any] = []
    capped: str | None = "interrupted before the end"  # until the run returns
    try:
        capped = asyncio.run(
            _transcripts(settings, scenarios, runs, prices, cap, collected)
        )
    except (ExportRefused, DemoRefused) as exc:
        typer.echo(f"eval transcripts not run: {exc}")
        raise typer.Exit(2) from exc
    finally:
        # Paid for: what was collected is kept however the run stopped.
        if collected:
            target = _free_path(out)
            source = (
                f"tier2-{vn_date(datetime.now(UTC)).isoformat()} on "
                f"{_revision()}, {runs} run(s) per variant"
                f"{f', partial: {capped}' if capped else ''}"
            )
            write_transcripts(target, collected, source)
            typer.echo(
                f"transcripts: {len(collected)} written to {target}, unlabelled; "
                f"the owner labels at least {REQUIRED} (eval/judge/README.md)"
            )
        else:
            typer.echo("transcripts: no conversation collected, nothing written")
    if capped:
        typer.echo(f"eval transcripts stopped: {capped}")
        raise typer.Exit(1)


def _free_path(path: Path) -> Path:
    """``path``, or its first free ``-<n>`` sibling: never overwrite."""
    n = 1
    found = path
    while found.exists():
        n += 1
        found = path.with_name(f"{path.stem}-{n}{path.suffix}")
    return found


async def _transcripts(
    settings: Settings,
    scenarios: list[Any],
    runs: int,
    prices: Any,
    cap: Any,
    collected: list[Any],
) -> str | None:
    """The Tier 2 run with the transcript collector, which refuses before any
    conversation unless the run's engine is the local eval database. Each
    conversation lands in ``collected`` as it ends, so a crash keeps them."""
    from fashioncs.eval.judge_tier2 import TranscriptCollector

    def collector(engine: Any) -> TranscriptCollector:
        return TranscriptCollector(engine, collected)

    _results, capped = await _run_tier2(
        settings, scenarios, runs, prices, cap, collector
    )
    return capped


@eval_app.command("local")
def eval_local(
    runs: Annotated[int, typer.Option("--runs", min=1, help="Runs per variant")] = 3,
    yes: Annotated[
        bool, typer.Option("--yes", help="Spend: the bot and the simulated customer")
    ] = False,
    latency: Annotated[
        Path | None,
        typer.Option("--latency", help="A latency run's JSON, for its blended p95"),
    ] = None,
    out_dir: Annotated[
        Path, typer.Option("--out-dir", help="Where the report pair is written")
    ] = PROJECT_ROOT / "eval" / "reports",
    judge: Annotated[
        bool,
        typer.Option("--judge", help="Also score each conversation with the judge"),
    ] = False,
) -> None:
    """Tier 2 (spends API credit): every coverage-set variant ``--runs`` times,
    a simulated customer against the bot's real model, graded like Tier 1.
    The cost is estimated before and printed after; the run stops once its
    measured spend passes ``CAP_FACTOR`` times the estimate. Exit 2: not run
    (no key, no ``--yes``, a latency file not of the committed protocol); 1: a
    failing scenario, nothing graded, or stopped at the cap (the report is
    written; a capped one as ``-capped``, never a baseline). ``--judge`` needs
    a calibration result for the current judge (``eval judge-calibrate``); its
    scores go to their own file, never into the report's verdicts or rates,
    and its spend counts toward the cap."""
    from fashioncs.eval.families import counts, coverage_set
    from fashioncs.eval.latency import LatencyFileError, gated_p95
    from fashioncs.eval.tier2 import CAP_FACTOR, estimate
    from fashioncs.knowledge.normalize import load_teencode
    from fashioncs.llm.pricing import load_prices

    settings = get_settings()
    if settings.anthropic_api_key is None:
        typer.echo("eval local not run: no model key in .env (owner checklist)")
        raise typer.Exit(2)
    teencode = load_teencode(settings.knowledge_dir / "teencode.yaml")
    scenarios = coverage_set(FAMILIES, teencode)
    prices = load_prices()
    shown = counts(scenarios)
    typer.echo(
        f"coverage set: {shown['families']} families, {shown['variants']} variants, "
        f"{runs} runs each"
    )
    planned = estimate(scenarios, runs, prices, settings.llm_fast_model)
    total = planned.total_usd
    if judge:
        total += _judge_estimate(settings, runs * len(scenarios), prices)
    cap = total * CAP_FACTOR
    typer.echo(f"estimate: {planned.line()}; it stops past USD {cap:.2f}")
    if not yes:
        typer.echo("eval local not run: add --yes to spend it")
        raise typer.Exit(2)
    p95, latency_note = None, None
    if latency is not None:
        raw = latency.read_bytes()
        try:
            data = json.loads(raw)
            p95 = gated_p95(data, LATENCY_PROTOCOL)
        except (ValueError, LatencyFileError) as exc:
            typer.echo(f"eval local not run: {latency.name}: {exc}")
            raise typer.Exit(2) from exc
        role = "gated" if p95 is not None else "reported, never gated"
        latency_note = (
            f"latency from {latency.name} (sha256 "
            f"{hashlib.sha256(raw).hexdigest()[:12]}), {role}: burst "
            f"{data['burst']}, concurrency {data['concurrency']}, blended p95 "
            f"{data['blended_p95_s']:.2f} s; weights by the rule: "
            f"{data.get('weights_rule', 'not recorded')}"
        )
    report, capped = asyncio.run(
        _tier2(
            settings, scenarios, runs, prices, p95, latency_note, cap, judge, out_dir
        )
    )
    _write_report(report, out_dir, "-capped" if capped else "")
    if capped:
        typer.echo(f"eval local stopped: {capped}")
        raise typer.Exit(1)


def _judge_estimate(settings: Settings, conversations: int, prices: Any) -> Any:
    """Refuses (exit 2) without a calibration result for the current judge;
    otherwise prints and returns the judge's estimate."""
    from fashioncs.eval.judge import JUDGE_TIER
    from fashioncs.eval.judge import estimate as judge_estimate
    from fashioncs.eval.judge_tier2 import refusal

    model = _model_for(settings, JUDGE_TIER)
    try:
        result = json.loads(JUDGE_RESULT.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        result = None
    reason = refusal(result, model)
    if reason is not None:
        typer.echo(f"eval local not run: --judge: {reason}")
        raise typer.Exit(2)
    spend = judge_estimate(conversations, prices, model)
    typer.echo(
        f"judge: {conversations} conversations, about USD {spend:.2f} on {model}"
    )
    return spend


def _write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=1), encoding="utf-8")


def _write_report(report: Any, out_dir: Path, suffix: str = "") -> None:
    from fashioncs.eval.report import dump

    out_dir.mkdir(parents=True, exist_ok=True)
    stem = out_dir / f"tier{report.tier}-{report.made.isoformat()}{suffix}"
    stem.with_suffix(".md").write_text(report.markdown(), encoding="utf-8")
    stem.with_suffix(".json").write_text(dump(report), encoding="utf-8")
    typer.echo(f"report: {stem}.md and .json ({report.label})")
    m = report.metrics()
    if report.tier == "2":
        typer.echo(
            f"spend: bot USD {m['cost_avg_usd'] or 0:.4f} per conversation; "
            f"simulated customer USD {report.simulator_cost_usd or 0:.4f} in all"
        )
        typer.echo(
            f"runs: {m['runs']} graded, {m['aborted']} aborted by the simulator, "
            f"{m['not_exercised']} not exercised, {m['degraded_turns']} degraded turns"
        )
    failing = [r.id for r in report.graded if not r.ok]
    failing += [r.id for r in report.self_checks if not r.ok]
    if failing:
        typer.echo("report: failing scenarios: " + ", ".join(sorted(set(failing))))
        raise typer.Exit(1)
    if not report.graded:
        typer.echo("report: nothing was graded")
        raise typer.Exit(1)


async def _tier2(
    settings: Settings,
    scenarios: list[Any],
    runs: int,
    prices: Any,
    p95: float | None,
    latency_note: str | None,
    cap: Any,
    judge_on: bool = False,
    out_dir: Path | None = None,
) -> tuple[Any, str | None]:
    """The Tier 2 run, then its report, and why it stopped early (the spend
    cap), if it did. With ``judge_on`` the judge scores each conversation into
    its own file beside the report (``eval.judge_tier2``)."""
    from fashioncs.data.dataset import vn_date
    from fashioncs.eval.applicability_eval import measure
    from fashioncs.eval.judge import JUDGE_TIER
    from fashioncs.eval.judge_tier2 import Tier2Judge
    from fashioncs.eval.judge_tier2 import summary as judge_summary
    from fashioncs.eval.known_gaps import load_known_gaps
    from fashioncs.eval.labels import TIER2_LABEL
    from fashioncs.eval.oracle.claims import VALUE_KINDS
    from fashioncs.eval.report import TIER2_NOT_MEASURED, Report, ScenarioRecord
    from fashioncs.eval.simulator import summary
    from fashioncs.knowledge.sources import load_knowledge
    from fashioncs.llm.anthropic_client import AnthropicLLM

    made = vn_date(datetime.now(UTC))
    judge_llm = AnthropicLLM(settings) if judge_on else None
    hook = (
        Tier2Judge(judge_llm, prices, _model_for(settings, JUDGE_TIER))
        if judge_llm is not None
        else None
    )
    try:
        results, capped = await _run_tier2(
            settings,
            scenarios,
            runs,
            prices,
            cap,
            None if hook is None else (lambda _engine: hook),
        )
    finally:
        if judge_llm is not None:
            await judge_llm.aclose()
    notes = tuple(n for n in (latency_note, capped) if n is not None)
    if capped:
        notes += ("stopped at the spend cap: a partial run, never a baseline",)
    if hook is not None and out_dir is not None:
        name = f"tier2-{made.isoformat()}{'-capped' if capped else ''}-judge.json"
        data = judge_summary(hook.judged, _model_for(settings, JUDGE_TIER))
        await asyncio.to_thread(_write_json, out_dir / name, data)
        notes += (
            f"judge scores in {name}: a secondary grader, reported, never gated, "
            "never a verdict",
        )
    knowledge = load_knowledge(settings.knowledge_dir)
    report = Report(
        made=made,
        revision=_revision(),
        plan_revision=_git("log", "-1", "--format=%h", "--", PLAN_DIR),
        records=tuple(ScenarioRecord.of_sim(r) for r in results),
        applicability=measure(knowledge),
        gaps=tuple(load_known_gaps(KNOWN_GAPS).values()),
        value_kinds=tuple(sorted(set(VALUE_KINDS.values()))),
        tier="2",
        label=TIER2_LABEL,
        not_measured=TIER2_NOT_MEASURED
        if p95 is not None
        else (*TIER2_NOT_MEASURED, "p50 / p95 reply latency (no --latency run given)"),
        latency_p95_s=p95,
        simulator_cost_usd=summary(results)["simulator_cost_usd"],
        notes=notes,
    )
    return report, capped


async def _run_tier2(
    settings: Settings,
    scenarios: list[Any],
    runs: int,
    prices: Any,
    cap: Any,
    make_after: Callable[[Any], Any] | None = None,
) -> tuple[list[Any], str | None]:
    """The Tier 2 run on its own database (``eval.tier2``): its results and
    why it stopped early (the spend cap), if it did. ``make_after`` is built
    on the run's engine before any conversation (the judge, the transcript
    collector) and runs after each one."""
    from fashioncs.data.generate import generate
    from fashioncs.data.load import load_dataset
    from fashioncs.db.engine import create_engine, create_session_factory, warm_up
    from fashioncs.demo import ensure_database, migrate
    from fashioncs.eval.oracle.facts import Oracle
    from fashioncs.eval.scenario_run import EvalWorld
    from fashioncs.eval.tier2 import EVAL_DB, SpendCapReached, run_tier2
    from fashioncs.knowledge.normalize import load_teencode
    from fashioncs.knowledge.sources import load_knowledge
    from fashioncs.llm.anthropic_client import AnthropicLLM
    from fashioncs.production import build_llm

    local = settings.model_copy(update={"postgres_db": EVAL_DB})
    await ensure_database(local)
    await asyncio.to_thread(migrate, local)
    knowledge = load_knowledge(local.knowledge_dir)
    dataset = generate(knowledge)
    engine = create_engine(local)
    bot, customer = build_llm(local), AnthropicLLM(local)
    capped = None
    try:
        after = make_after(engine) if make_after is not None else None
        await load_dataset(engine, dataset)
        await warm_up(engine)
        world = EvalWorld(
            local,
            create_session_factory(engine),
            knowledge,
            dataset,
            load_teencode(local.knowledge_dir / "teencode.yaml"),
            Oracle(dataset.tables, knowledge, local.stock_low_max),
        )
        try:
            results = await run_tier2(
                world,
                engine,
                scenarios,
                customer,
                bot,
                prices,
                runs,
                lambda r: typer.echo(f"{r.scenario.id} run {r.run}: {r.verdict.ok}"),
                cap,
                after,
            )
        except SpendCapReached as exc:
            results, capped = exc.results, str(exc)
    finally:
        await bot.aclose()
        await customer.aclose()
        await engine.dispose()
    return results, capped


# --- staff (Phase 5: takeover, release, alerts, replies, the stale sweep) ------------

staff_app = typer.Typer(
    help=(
        "Staff actions: take or release a conversation, close a ticket, read "
        "and ack alerts, record a reply, sweep stale takeovers."
    ),
    no_args_is_help=True,
)
app.add_typer(staff_app, name="staff")
StaffOption = Annotated[
    str, typer.Option("--by", help="Staff id, kept with the change.")
]
ALERT_LIMIT = 50
MAX_ALERT_ID = 2**63 - 1  # staff_alerts.alert_id is a bigint
CONVERSATION_ID = r"[A-Za-z0-9:._-]{1,64}"


def _staff_call[T](work: Callable[[Any], Awaitable[T]]) -> T:
    from fashioncs.db.engine import create_session_factory

    return _with_engine(lambda engine: work(create_session_factory(engine)))


def _conversation_id(value: str) -> str:
    """A conversation id as the engine writes them, checked before any work."""
    import re

    if re.fullmatch(CONVERSATION_ID, value) is None:
        typer.echo("a conversation id of 1 to 64 letters, digits or :._-", err=True)
        raise typer.Exit(2)
    return value


def _staff_id(by: str) -> str:
    """The ``--by`` value, checked before any database work (exit 2 if bad)."""
    from fashioncs.engine.takeover import staff_id

    try:
        return staff_id(by)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


@staff_app.command("take")
def staff_take(conversation_id: str, by: StaffOption) -> None:
    """Take a conversation: the bot stops replying until it is released."""
    from fashioncs.engine.takeover import take

    conversation_id = _conversation_id(conversation_id)
    staff = _staff_id(by)
    result = _staff_call(
        lambda sessions: take(sessions, conversation_id, staff, datetime.now(UTC))
    )
    if result == "unknown":
        typer.echo(f"no conversation {conversation_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{conversation_id}: taken by {staff}; the bot is silent")


@staff_app.command("release")
def staff_release(conversation_id: str, by: StaffOption) -> None:
    """Give a conversation back to the bot (the only way it resumes)."""
    from fashioncs.engine.takeover import release

    conversation_id = _conversation_id(conversation_id)
    staff = _staff_id(by)
    released = _staff_call(
        lambda sessions: release(sessions, conversation_id, staff, datetime.now(UTC))
    )
    if released.status == "unknown":
        typer.echo(f"no conversation {conversation_id}", err=True)
        raise typer.Exit(1)
    if released.status == "not_taken":
        typer.echo(f"{conversation_id} is not taken over; nothing to release")
        return
    ask = released.dropped_ask
    dropped = f"; dropped pending ask {ask}" if ask else ""
    kept = released.kept_commit
    resumes = f"; a confirmed {kept} write resumes on the next message" if kept else ""
    typer.echo(f"{conversation_id}: released to the bot{dropped}{resumes}")


@staff_app.command("close-ticket")
def staff_close_ticket(ticket_id: str, by: StaffOption) -> None:
    """Close a handoff ticket: its conversation's transcript hold ends."""
    from fashioncs.engine.takeover import TICKET_ID, close_ticket

    if TICKET_ID.fullmatch(ticket_id) is None:
        typer.echo("a ticket id like TK-0123ABCD is needed", err=True)
        raise typer.Exit(2)
    staff = _staff_id(by)
    closed = _staff_call(
        lambda sessions: close_ticket(sessions, ticket_id, staff, datetime.now(UTC))
    )
    if closed == "unknown":
        typer.echo(f"no ticket {ticket_id}", err=True)
        raise typer.Exit(1)
    if closed == "already_closed":
        typer.echo(f"{ticket_id} is already closed")
        return
    typer.echo(
        f"{ticket_id}: closed by {staff}; its transcript follows the normal "
        "retention window (the takeover stays until a release)"
    )


@staff_app.command("alerts")
def staff_alerts(
    limit: Annotated[
        int, typer.Option("--limit", min=1, max=500, help="Alerts to show.")
    ] = ALERT_LIMIT,
) -> None:
    """Open alerts, high priority first (ids, kind and time; no customer text)."""
    from zoneinfo import ZoneInfo

    from fashioncs.db.operations import count_open_alerts, open_alerts

    async def listed(sessions: Any) -> tuple[list[Any], int]:
        async with sessions() as session:
            return await open_alerts(session, limit), await count_open_alerts(session)

    vn = ZoneInfo("Asia/Ho_Chi_Minh")
    rows, total = _staff_call(listed)
    if not rows:
        typer.echo("no open alerts")
        return
    for a in rows:
        at = a.created_at.astimezone(vn).strftime("%Y-%m-%d %H:%M")
        ticket = f" ticket {a.ticket_id}" if a.ticket_id else ""
        held = (
            f" ({a.failures} {a.subject} attempts held back on page {a.page_id})"
            if a.kind == "alerts_capped"
            else ""
        )
        typer.echo(
            f"#{a.alert_id} {a.priority} {a.kind} {at} "
            f"conversation {a.conversation_id}{ticket}{held}"
        )
    if total > len(rows):
        typer.echo(f"... {total - len(rows)} more open alerts (--limit to see them)")


@staff_app.command("ack")
def staff_ack(
    alert_id: Annotated[int, typer.Argument(min=1, max=MAX_ALERT_ID)],
    by: StaffOption,
) -> None:
    """Acknowledge an open alert."""
    from fashioncs.db.operations import acknowledge_alert

    staff = _staff_id(by)

    async def acked(sessions: Any) -> bool:
        async with sessions.begin() as session:
            return await acknowledge_alert(session, alert_id, staff, datetime.now(UTC))

    if not _staff_call(acked):
        typer.echo(f"no open alert #{alert_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"alert #{alert_id} acknowledged by {staff}")


@staff_app.command("replied")
def staff_replied(conversation_id: str, by: StaffOption) -> None:
    """Record a staff reply sent in the inbox (it also takes the chat)."""
    from fashioncs.engine.takeover import staff_replied as replied

    conversation_id = _conversation_id(conversation_id)
    staff = _staff_id(by)
    result = _staff_call(
        lambda sessions: replied(sessions, conversation_id, staff, datetime.now(UTC))
    )
    if result == "unknown":
        typer.echo(f"no conversation {conversation_id}", err=True)
        raise typer.Exit(1)
    typer.echo(f"{conversation_id}: staff reply recorded; the bot is silent")


@staff_app.command("sweep")
def staff_sweep() -> None:
    """Re-alert and escalate taken-over chats nobody answered, and report
    replies no echo confirmed (for a scheduler)."""
    from fashioncs.channels.sender import UnconfirmedLimits, report_unconfirmed
    from fashioncs.guards.pre import GuardLimits
    from fashioncs.guards.stale import sweep

    settings = get_settings()
    limits = GuardLimits.from_settings(settings)
    unconfirmed = UnconfirmedLimits.from_settings(settings)
    failed = False
    # Each job runs even when the other fails: one must not silence the other.
    try:
        result = _staff_call(
            lambda sessions: sweep(sessions, datetime.now(UTC), limits)
        )
        typer.echo(
            f"checked {result.checked} taken-over chats: {result.stale} stale, "
            f"{result.escalated} escalated, {result.capped} capped"
        )
    except Exception as exc:  # reported, then the exit code says it failed
        typer.echo(f"stale-takeover sweep failed: {type(exc).__name__}", err=True)
        failed = True
    try:
        reported = _staff_call(
            lambda sessions: report_unconfirmed(
                sessions, datetime.now(UTC), unconfirmed
            )
        )
        typer.echo(f"{reported} replies with no confirming echo reported to staff")
    except Exception as exc:
        typer.echo(f"unconfirmed-reply sweep failed: {type(exc).__name__}", err=True)
        failed = True
    if failed:
        raise typer.Exit(code=1)


@staff_app.command("unconfirmed")
def staff_unconfirmed(
    page: Annotated[
        str | None, typer.Option("--page", help="Only this page's replies.")
    ] = None,
    limit: Annotated[
        int, typer.Option("--limit", min=1, max=500, help="Replies to show.")
    ] = ALERT_LIMIT,
) -> None:
    """Replies staff were told no echo confirmed: the chats to follow up.

    Ids and times only: the reply's text is gone once its result is known.
    """
    from zoneinfo import ZoneInfo

    from fashioncs.db.outbox import reported_unconfirmed

    async def listed(sessions: Any) -> list[Any]:
        async with sessions() as session:
            return await reported_unconfirmed(session, page, limit)

    vn = ZoneInfo("Asia/Ho_Chi_Minh")
    rows = _staff_call(listed)
    if not rows:
        typer.echo("no unconfirmed replies")
        return
    for r in rows:
        at = r.created_at.astimezone(vn).strftime("%Y-%m-%d %H:%M")
        typer.echo(
            f"{r.outbound_id} page {r.page_id} conversation {r.conversation_id} "
            f"written {at}"
        )


# --- retention (Phase 5): dry run by default, counts only ----------------------------

retention_app = typer.Typer(
    help=(
        "Retention jobs for a scheduler: scrub old transcript text, delete old "
        "ledger rows. A dry run unless --apply is given."
    ),
    no_args_is_help=True,
)
app.add_typer(retention_app, name="retention")
ApplyOption = Annotated[
    bool, typer.Option("--apply", help="Change the rows (default: count them only).")
]
RunByOption = Annotated[
    str | None, typer.Option("--by", help="Staff id, logged with an applied run.")
]


def _what(applied: bool) -> str:
    return "done" if applied else "dry run, nothing changed; --apply to change"


def _run_by(apply: bool, by: str | None) -> str | None:
    """An applied run must say who ran it (exit 2 before any database work)."""
    if not apply:
        return None
    if by is None:
        typer.echo("--apply needs --by <staff id>", err=True)
        raise typer.Exit(2)
    return _staff_id(by)


@retention_app.command("transcripts")
def retention_transcripts(apply: ApplyOption = False, by: RunByOption = None) -> None:
    """Scrub old turn text, idle conversation state and unconverted draft contacts."""
    from fashioncs.db import retention

    staff = _run_by(apply, by)
    windows = retention.TranscriptWindows.from_settings(get_settings())
    result = _staff_call(
        lambda sessions: retention.purge_transcripts(
            sessions, datetime.now(UTC), windows, apply, staff
        )
    )
    typer.echo(
        f"turns not yet scrubbed: {result.turns.rows}; idle conversation states "
        f"with personal data: {result.states.rows}; unconverted drafts with a "
        f"contact: {result.drafts.rows}; queued messages with text: "
        f"{result.queued.rows}; past the open-ticket maximum, scrubbed "
        f"anyway: {result.forced}; held for an open ticket: "
        f"{result.held_for_ticket}; kept for a saved write: {result.kept_writes} "
        f"({_what(result.turns.applied)})"
    )


@retention_app.command("ledger")
def retention_ledger(apply: ApplyOption = False, by: RunByOption = None) -> None:
    """Delete budget windows and consumed turns older than retention_ledger_days."""
    from datetime import timedelta

    from fashioncs.db import retention

    staff = _run_by(apply, by)
    days = get_settings().retention_ledger_days
    keep = timedelta(days=days)
    result = _staff_call(
        lambda sessions: retention.purge_ledger(
            sessions, datetime.now(UTC), keep, apply, staff
        )
    )
    typer.echo(
        f"ledger rows older than {days} days: {result.windows.rows} budget windows, "
        f"{result.turns.rows} consumed turns ({_what(result.windows.applied)})"
    )


# --- the kill switch (Phase 5) -------------------------------------------------------

bot_app = typer.Typer(
    help="The kill switch: silence the bot globally or for one page.",
    no_args_is_help=True,
)
app.add_typer(bot_app, name="bot")
PageOption = Annotated[
    str | None, typer.Option("--page", help="One page id; global when left out.")
]


def _switch_scope(page: str | None) -> str:
    from fashioncs.engine.takeover import switch_scope

    try:
        return switch_scope(page)
    except ValueError as exc:
        typer.echo(str(exc), err=True)
        raise typer.Exit(2) from exc


def _set_bot(page: str | None, disabled: bool, by: str) -> tuple[str, bool]:
    """Flip one switch; returns its scope and whether the global switch is off."""
    from fashioncs.db.guards import GLOBAL_SCOPE, switches
    from fashioncs.engine.takeover import set_bot

    scope = _switch_scope(page)
    staff = _staff_id(by)

    async def flipped(sessions: Any) -> bool:
        await set_bot(sessions, scope, disabled, staff, datetime.now(UTC))
        async with sessions() as session:
            rows = await switches(session)
        return any(r.scope == GLOBAL_SCOPE and r.disabled for r in rows)

    return scope, _staff_call(flipped)


@bot_app.command("off")
def bot_off(by: StaffOption, page: PageOption = None) -> None:
    """Silence the bot now: messages are stored, nothing is sent."""
    scope, _ = _set_bot(page, True, by)
    typer.echo(f"bot off for {scope}; every message goes to the staff inbox")


@bot_app.command("on")
def bot_on(by: StaffOption, page: PageOption = None) -> None:
    """Let the bot answer again (from the next message on)."""
    scope, global_off = _set_bot(page, False, by)
    if global_off:
        # A page switch never overrides the global one: say what is in force.
        typer.echo(f"{scope} switched on, but the bot stays off: global is off")
        return
    typer.echo(f"bot on for {scope}")


@bot_app.command("status")
def bot_status() -> None:
    """The kill switch rows (scope, state, who and when)."""
    from zoneinfo import ZoneInfo

    from fashioncs.db.guards import switches

    async def listed(sessions: Any) -> list[Any]:
        async with sessions() as session:
            return await switches(session)

    vn = ZoneInfo("Asia/Ho_Chi_Minh")
    rows = _staff_call(listed)
    if not rows:
        typer.echo("bot on everywhere (no switch set)")
        return
    for row in rows:
        at = row.changed_at.astimezone(vn).strftime("%Y-%m-%d %H:%M")
        state = "off" if row.disabled else "on"
        typer.echo(f"{row.scope} {state} by {row.changed_by} at {at}")


# --- the process loop and the offline demo (Phase 6) ------------------------------


@app.command()
def run() -> None:
    """Run the queue worker, the reply sender and the sweeps until Ctrl+C.

    On the real ports (model client, indexed retrieval, Graph API): it refuses
    to start while a needed setting, the live encoder or the index is missing.
    """
    from fashioncs.scheduler import JobFailing
    from fashioncs.serve import missing, serve

    settings = get_settings()
    gaps = missing(settings)
    if gaps:
        typer.echo("cannot run without: " + ", ".join(gaps), err=True)
        raise typer.Exit(code=2)
    refusals: tuple[type[Exception], ...] = (*_domain_errors(), JobFailing)
    try:
        asyncio.run(serve(settings))
    except refusals as exc:
        typer.echo(f"{type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    except (DBAPIError, ConnectionError, TimeoutError) as exc:
        typer.echo(f"database error ({type(exc).__name__}); {DATABASE_HINT}", err=True)
        raise typer.Exit(1) from exc


@app.command()
def demo() -> None:
    """Walk through four scripted chats offline (no model call, no network).

    Signed webhooks into the real handler, the same loop as `run`, a fake
    Graph API and a scripted fake model; prints what the customers and the
    staff see. Writes only to its own database (fashioncs_demo).
    """
    from fashioncs.demo import DemoDrift, DemoRefused, run_demo
    from fashioncs.obs.logging import configure_logging

    configure_logging("ERROR")  # the transcript is the output; failures still log
    try:
        transcript = asyncio.run(run_demo())
    except (DemoRefused, DemoDrift) as exc:  # their messages are ours
        typer.echo(f"{type(exc).__name__}: {exc}", err=True)
        raise typer.Exit(1) from exc
    except (DBAPIError, ConnectionError, TimeoutError) as exc:
        typer.echo(f"database error ({type(exc).__name__}); {DATABASE_HINT}", err=True)
        raise typer.Exit(1) from exc
    for line in transcript.lines:
        typer.echo(line)
