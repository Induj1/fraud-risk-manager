#!/usr/bin/env python
"""
Test runner.

    python run_tests.py           # everything
    python run_tests.py -k costs  # any pytest args pass straight through

Why this exists rather than just calling `pytest`:

pytest's terminal-capture plugin does `import readline` at startup. On Windows
that can resolve to the abandoned `pyreadline` package, whose py3k shim calls
`collections.Callable` — removed in Python 3.10 — so pytest crashes before it
collects a single test. It is an environment problem, not a project one, and it
has nothing to do with the code under test.

Rather than uninstalling a package from the developer's machine, we register a
harmless stub under the name `readline` first. The real module is unused by the
test suite; pytest only wants it for interactive line editing.

On Linux/CI this is a no-op and plain `pytest` works identically.
"""
from __future__ import annotations

import sys
import types


def _stub_readline_if_broken() -> bool:
    """Insert a no-op `readline` only if the real import would blow up."""
    if "readline" in sys.modules:
        return False
    try:
        import readline  # noqa: F401
        return False
    except Exception:
        stub = types.ModuleType("readline")
        # The handful of attributes pytest and cmd may touch.
        stub.parse_and_bind = lambda *a, **k: None          # type: ignore[attr-defined]
        stub.get_line_buffer = lambda: ""                    # type: ignore[attr-defined]
        stub.set_completer = lambda *a, **k: None            # type: ignore[attr-defined]
        stub.read_history_file = lambda *a, **k: None        # type: ignore[attr-defined]
        stub.write_history_file = lambda *a, **k: None       # type: ignore[attr-defined]
        sys.modules["readline"] = stub
        return True


if __name__ == "__main__":
    stubbed = _stub_readline_if_broken()
    if stubbed:
        print("note: stubbed a broken 'readline' import so pytest can start\n")

    import pytest

    sys.exit(pytest.main(sys.argv[1:]))
