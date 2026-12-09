import http.client
import io
import json
import runpy
import sys
from pathlib import Path
from unittest.mock import Mock

import pytest

HOOK = Path(__file__).resolve().parents[1] / ".codex/hooks/python_agent_monitor.py"


@pytest.fixture
def run_hook(monkeypatch, tmp_path, capsys):
    connection = Mock()
    connect = Mock(return_value=connection)
    monkeypatch.setattr(http.client, "HTTPConnection", connect)
    monkeypatch.setattr(Path, "home", staticmethod(lambda: tmp_path))

    def run(event: str, agent_type: str = "python_agent", agent_id: str = "agent-1") -> None:
        payload = {
            "hook_event_name": event,
            "agent_type": agent_type,
            "agent_id": agent_id,
            "session_id": "session-1",
            "model": "gpt-6-luna",
            "last_assistant_message": "private reply",
            "transcript_path": "/private/transcript.jsonl",
        }
        monkeypatch.setattr(sys, "stdin", io.StringIO(json.dumps(payload)))
        runpy.run_path(str(HOOK), run_name="__main__")
        assert json.loads(capsys.readouterr().out) == {}

    return run, connect, connection


def test_python_agent_hook_sends_only_lifecycle_metadata(run_hook):
    run, connect, connection = run_hook
    run("SubagentStart")
    run("SubagentStop", agent_id="another-agent")
    connect.assert_not_called()
    run("SubagentStop")
    run("SubagentStop")

    connect.assert_called_once_with("127.0.0.1", 4318, timeout=1)
    connection.request.assert_called_once()
    method, endpoint, body, headers = connection.request.call_args.args
    assert (method, endpoint, headers) == ("POST", "/v1/traces", {"Content-Type": "application/json"})
    resource_span = json.loads(body)["resourceSpans"][0]
    span = resource_span["scopeSpans"][0]["spans"][0]
    assert span["name"] == "codex.python_agent.run"
    assert int(span["endTimeUnixNano"]) > int(span["startTimeUnixNano"])
    assert {item["key"]: item["value"]["stringValue"] for item in span["attributes"]} == {
        "codex.agent.type": "python_agent",
        "codex.agent.id": "agent-1",
        "codex.session.id": "session-1",
        "codex.agent.lifecycle": "stopped",
        "codex.model": "gpt-6-luna",
    }
    assert "private" not in body


def test_other_roles_and_tempo_outage_do_not_interrupt_codex(run_hook):
    run, connect, connection = run_hook
    run("SubagentStart", agent_type="sdd_reviewer")
    run("SubagentStop", agent_type="sdd_reviewer")
    connect.assert_not_called()

    run("SubagentStart")
    connection.request.side_effect = ConnectionRefusedError
    run("SubagentStop")
    connect.assert_called_once()
