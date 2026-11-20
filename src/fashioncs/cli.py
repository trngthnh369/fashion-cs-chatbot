"""``fashioncs`` command line: one cross-platform entry point (no Makefile).

Run as ``uv run fashioncs <command>``; the same commands work in PowerShell on
Windows and in CI. Tools run through ``sys.executable -m`` so they always use the
project's virtual environment.
"""

from __future__ import annotations

import asyncio
import shutil
import subprocess  # fixed argv lists only, never a shell string
import sys
from typing import TYPE_CHECKING, Annotated, NoReturn

import typer
from sqlalchemy.exc import DBAPIError

from fashioncs.config import PROJECT_ROOT, Settings, get_settings

# The data commands pull in the generator, validator and ORM models; importing them
# lazily keeps `up`, `lint` and `test` start-up fast.
if TYPE_CHECKING:
    from fashioncs.data.dataset import Dataset
    from fashioncs.data.load import LoadResult
    from fashioncs.data.validate import Issue

app = typer.Typer(
    help="Fashion CS chatbot developer commands.",
    no_args_is_help=True,
    add_completion=False,
)
eval_app = typer.Typer(help="Evaluation runs (Phase 7).", no_args_is_help=True)
embed_cache_app = typer.Typer(help="Embedding cache (Phase 3).", no_args_is_help=True)
app.add_typer(eval_app, name="eval")
app.add_typer(embed_cache_app, name="embed-cache")


def _run(argv: list[str]) -> None:
    """Run ``argv`` from the project root and exit with its return code on failure."""
    if shutil.which(argv[0]) is None:
        typer.echo(f"{argv[0]} is not on PATH; install it first.", err=True)
        raise typer.Exit(127)
    typer.echo("$ " + " ".join(argv), err=True)
    result = subprocess.run(argv, cwd=PROJECT_ROOT, check=False)  # noqa: S603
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


@app.command()
def index() -> None:
    """Chunk and index the knowledge base."""
    _not_yet("Phase 3")


@embed_cache_app.command("refresh")
def embed_cache_refresh() -> None:
    """Rebuild the embedding cache for the active generation."""
    _not_yet("Phase 3")


@eval_app.command("ci")
def eval_ci() -> None:
    """Keyless evaluation against recorded replays."""
    _not_yet("Phase 7")


@eval_app.command("local")
def eval_local() -> None:
    """Evaluation with real models (spends API credit)."""
    _not_yet("Phase 7")
