"""What runs on fakes never loads the real ports' heavy dependencies."""

from __future__ import annotations

import subprocess
import sys

from fashioncs.config import PROJECT_ROOT

# The model SDK took 3.8 s of the demo's start; the encoder runtime and our
# Graph client belong to ``fashioncs run`` alone.
REAL_PORTS_ONLY = (
    "anthropic",
    "onnxruntime",
    "fashioncs.production",
    "fashioncs.channels.graph_http",
)
# What the demo path imports: the CLI, the webhook app, the demo (and through
# it the runtime builders).
ON_FAKES = "fashioncs.cli, fashioncs.api.app, fashioncs.demo"
PROBE_TIMEOUT_S = 120  # an import on a loaded machine took up to 16 s


def _loaded_after(modules: str) -> set[str]:
    probe = (
        f"import sys, {modules}; "
        f"print(' '.join(m for m in {REAL_PORTS_ONLY!r} if m in sys.modules))"
    )
    # A fresh interpreter (this one has imported it all); fixed argv, no input.
    done = subprocess.run(  # noqa: S603 - fixed interpreter and probe
        [sys.executable, "-c", probe],
        capture_output=True,
        text=True,
        cwd=PROJECT_ROOT,
        timeout=PROBE_TIMEOUT_S,
        check=False,
    )
    assert done.returncode == 0, done.stderr
    return set(done.stdout.split())


def test_the_demo_path_never_loads_the_real_ports() -> None:
    assert _loaded_after(ON_FAKES) == set()


def test_the_real_run_does_load_them() -> None:  # the probe sees an import
    assert {"anthropic", "fashioncs.production"} <= _loaded_after("fashioncs.serve")
