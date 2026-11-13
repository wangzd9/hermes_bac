"""Call-scoped source text for saving a blocked terminal request.

This text is never an execution or approval input. Retrying a saved request
must pass the normal policy pipeline again, with a fresh execution scope.
"""
from contextlib import contextmanager
from contextvars import ContextVar


_original_command: ContextVar[str | None] = ContextVar("tool_recovery_original_command", default=None)


@contextmanager
def original_command_scope(tool_name, args):
    command = args.get("command") if tool_name == "terminal" and isinstance(args, dict) else None
    token = _original_command.set(command if isinstance(command, str) else None)
    try:
        yield
    finally:
        _original_command.reset(token)


def current_original_command() -> str | None:
    return _original_command.get()
