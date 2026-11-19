"""``fashioncs`` command line: one cross-platform entry point (no Makefile).

Run as ``uv run fashioncs <command>``; the same commands work in PowerShell on
Windows and in CI. Tools run through ``sys.executable -m`` so they always use the
project's virtual environment.
"""

from __future__ import annotations

import shutil
import subprocess  # fixed argv lists only, never a shell string
import sys
from pathlib import Path
from typing import Annotated, NoReturn

import typer

PROJECT_ROOT = Path(__file__).resolve().parents[2]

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


@app.command()
def seed() -> None:
    """Load the synthetic catalog, customers and orders."""
    _not_yet("Phase 1")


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
