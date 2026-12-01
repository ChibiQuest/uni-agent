"""Bootstrap uni-agent logging during test collection."""

from uni_agent.logging.session import _ensure_process_logging

_ensure_process_logging()


import logging
import pytest


@pytest.fixture(autouse=True)
def isolate_gateway_tests(monkeypatch):
    # Unit/CPU gateway tests must not allocate the deployment callback ports.
    monkeypatch.setenv("AGENTENV_CALLBACK_ENABLED", "0")
    # Production uses its own namespace sink; caplog listens on the root logger.
    monkeypatch.setattr(logging.getLogger("uni_agent"), "propagate", True)
