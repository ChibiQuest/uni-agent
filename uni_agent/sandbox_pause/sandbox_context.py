"""Task-local sandbox ownership; never expose the control handle over HTTP."""

from contextlib import contextmanager
from contextvars import ContextVar

task_session = ContextVar("partial_sandbox_session", default=None)


@contextmanager
def sandbox_session(session):
    token = task_session.set(session)
    try:
        yield
    finally:
        task_session.reset(token)
