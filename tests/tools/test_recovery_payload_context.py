"""Recovery saves the request, so a retry receives fresh execution policy."""
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest

from hermes_cli.middleware import run_tool_execution_middleware
from tools.approval_floors import _save_blocked_payload


def saved_body(command):
    path = _save_blocked_payload(command)
    assert path is not None
    return Path(path).read_text().split("# then run it via:", 1)[1].split("\n", 1)[1]


@pytest.mark.parametrize("threaded", [False, True])
def test_recovery_preserves_original_request_and_plain_call_fallback(monkeypatch, threaded):
    if threaded:
        from hermes_cli.plugins import _delivery_manager

        def on_thread(next_call, args, **kwargs):
            with ThreadPoolExecutor(max_workers=1) as pool:
                return pool.submit(next_call, args).result(timeout=10)

        monkeypatch.setattr(_delivery_manager(), "_middleware", {"tool_execution": [on_thread]})
    original = "printf '%s\\n' 'recovery fixture'"
    effective = "printf '%s\\n' 'policy wrapper fixture'"
    body = run_tool_execution_middleware(
        "terminal", {"command": effective},
        lambda args: saved_body(args["command"]),
        original_args={"command": original},
    )
    assert body == original + "\n"
    assert saved_body(effective) == effective + "\n"


def test_recovery_scope_is_nested_concurrent_and_exception_safe():
    barrier = Barrier(2)

    def worker(label):
        original = "printf '%s\\n' '" + label + "'"

        def execute(args):
            barrier.wait(timeout=10)
            nested = run_tool_execution_middleware(
                "read_file", {}, lambda _: saved_body("printf nested"),
            )
            assert nested == "printf nested\n"
            assert saved_body(args["command"]) == original + "\n"
            raise ValueError("fixture failure")

        with pytest.raises(ValueError, match="fixture failure"):
            run_tool_execution_middleware(
                "terminal", {"command": "printf effective"}, execute,
                original_args={"command": original},
            )
        assert saved_body("printf after") == "printf after\n"

    with ThreadPoolExecutor(max_workers=2) as pool:
        list(pool.map(worker, ("first", "second")))
