"""
Sandboxed execution environment for agent-generated code.

Provides a restricted Python exec sandbox with:
- import allow-list
- timeout enforcement
- resource limits
"""

from __future__ import annotations

import io
import logging
import signal
import sys
from contextlib import contextmanager, redirect_stdout, redirect_stderr
from typing import Any

logger = logging.getLogger(__name__)

# ---------------------------------------------------------------------------
# Allow-listed modules the agent may import
# ---------------------------------------------------------------------------

ALLOWED_IMPORTS = frozenset({
    "json", "re", "math", "datetime", "collections",
    "itertools", "functools", "textwrap", "string",
    "csv", "io", "os.path", "pathlib", "hashlib",
    "urllib.parse", "dataclasses", "typing",
})

DEFAULT_TIMEOUT_SECONDS = 30


# ---------------------------------------------------------------------------
# Restricted builtins
# ---------------------------------------------------------------------------

def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    """Only allow importing from the allow-list."""
    top_level = name.split(".")[0]
    if top_level not in ALLOWED_IMPORTS and name not in ALLOWED_IMPORTS:
        raise ImportError(
            f"Import of '{name}' is not allowed in the sandbox. "
            f"Allowed: {', '.join(sorted(ALLOWED_IMPORTS))}"
        )
    import importlib
    return importlib.import_module(name)


def _get_restricted_builtins() -> dict[str, Any]:
    """Build a restricted __builtins__ dict."""
    import builtins as _b

    safe = {
        k: getattr(_b, k)
        for k in dir(_b)
        if not k.startswith("_")
        and k not in ("exec", "eval", "compile", "exit", "quit", "breakpoint")
    }
    safe["__import__"] = _safe_import
    return safe


# ---------------------------------------------------------------------------
# Timeout context manager
# ---------------------------------------------------------------------------

@contextmanager
def _timeout(seconds: int):
    """Enforce a wall-clock timeout (Unix only)."""
    def _handler(signum, frame):
        raise TimeoutError(f"Execution timed out after {seconds}s")

    if hasattr(signal, "SIGALRM"):
        old = signal.signal(signal.SIGALRM, _handler)
        signal.alarm(seconds)
        try:
            yield
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old)
    else:
        # Windows fallback — no alarm, just yield
        yield


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

class SandboxResult:
    """Result of a sandboxed execution."""
    def __init__(self, stdout: str, stderr: str, result: Any, error: str | None):
        self.stdout = stdout
        self.stderr = stderr
        self.result = result
        self.error = error
        self.success = error is None

    def __repr__(self):
        status = "OK" if self.success else f"ERROR: {self.error}"
        return f"SandboxResult({status})"


def execute_code(
    code: str,
    timeout: int = DEFAULT_TIMEOUT_SECONDS,
    extra_globals: dict[str, Any] | None = None,
) -> SandboxResult:
    """
    Execute Python code in a restricted sandbox.

    Returns a SandboxResult with captured stdout, stderr, and any
    value assigned to the variable `_result_` in the code.
    """
    sandbox_globals: dict[str, Any] = {
        "__builtins__": _get_restricted_builtins(),
        "_result_": None,
    }
    if extra_globals:
        sandbox_globals.update(extra_globals)

    stdout_buf = io.StringIO()
    stderr_buf = io.StringIO()

    try:
        with _timeout(timeout), redirect_stdout(stdout_buf), redirect_stderr(stderr_buf):
            exec(code, sandbox_globals)  # noqa: S102

        return SandboxResult(
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            result=sandbox_globals.get("_result_"),
            error=None,
        )
    except Exception as exc:
        return SandboxResult(
            stdout=stdout_buf.getvalue(),
            stderr=stderr_buf.getvalue(),
            result=None,
            error=f"{type(exc).__name__}: {exc}",
        )
