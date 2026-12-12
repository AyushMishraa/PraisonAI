"""A tool-loop verdict never waits on a prompt nobody can answer, and a new conversation starts a fresh loop window."""

import threading

import pytest

from praisonaiagents import Agent
from praisonaiagents.agent import loop_detection
from praisonaiagents.approval import get_approval_registry


@pytest.fixture
def agent():
    return Agent(name="loop-test", instructions="x", model="gpt-4o-mini", output="silent")


def _critical_verdict():
    return {"stuck": True, "level": "critical", "detector": "generic_repeat", "count": 20}


def test_non_interactive_loop_verdict_denies_without_prompting(agent, monkeypatch):
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    prompted = threading.Event()
    monkeypatch.setattr("praisonaiagents.approval.backends.ConsoleBackend.request_approval_sync",
                        lambda *a, **k: prompted.set())
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is False
    assert not prompted.is_set()


def test_non_interactive_loop_verdict_honours_env_auto_approve(agent, monkeypatch):
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    monkeypatch.setenv("PRAISONAI_AUTO_APPROVE", "true")
    assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is True


@pytest.mark.asyncio
async def test_async_non_interactive_loop_verdict_denies_without_prompting(agent, monkeypatch):
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    monkeypatch.delenv("PRAISONAI_AUTO_APPROVE", raising=False)
    assert await agent._doom_loop_approved_async("get_weather", {"city": "Paris"}, _critical_verdict()) is False


def test_configured_backend_is_still_asked(agent, monkeypatch):
    from praisonaiagents.approval.backends import AutoApproveBackend
    monkeypatch.setattr(Agent, "_is_interactive_session", staticmethod(lambda: False))
    registry = get_approval_registry()
    registry.set_backend(AutoApproveBackend(), agent_name="loop-test")
    try:
        assert agent._doom_loop_approved("get_weather", {"city": "Paris"}, _critical_verdict()) is True
    finally:
        registry.remove_backend(agent_name="loop-test")


def test_clear_history_starts_a_fresh_loop_window(agent):
    history, config = agent._ensure_loop_detector()
    for _ in range(config.critical_threshold - 1):
        loop_detection.record_tool_call(history, "get_weather", {"city": "Paris"}, config)
    agent.clear_history()
    assert agent._loop_detector_history == []
    verdict = loop_detection.detect_tool_loop(history, "get_weather", {"city": "Paris"}, config)
    assert not verdict.get("stuck")
