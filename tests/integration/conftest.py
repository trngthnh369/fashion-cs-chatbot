"""Integration tests need the compose stack: skip locally if it is down, fail in CI."""

from __future__ import annotations

import os
import socket

import pytest

STACK_PORTS = {"postgres": 55432, "redis": 56379}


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
