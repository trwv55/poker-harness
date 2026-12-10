"""Send completed Codex python_agent runs to the local Tempo instance."""

import hashlib
import json
import sys
import time
from contextlib import closing, suppress
from http.client import HTTPConnection, HTTPException
from pathlib import Path

AGENT_TYPE = "python_agent"


def attributes(values: dict[str, str]) -> list[dict]:
    return [{"key": key, "value": {"stringValue": value}} for key, value in values.items()]


def send_trace(trace_key: str, started: int, metadata: dict[str, str]) -> None:
    ended = max(time.time_ns(), started + 1)
    span = {
        "traceId": trace_key[:32],
        "spanId": trace_key[32:48],
        "name": "codex.python_agent.run",
        "startTimeUnixNano": str(started),
        "endTimeUnixNano": str(ended),
        "attributes": attributes(metadata),
    }
    payload = {
        "resourceSpans": [
            {
                "resource": {"attributes": attributes({"service.name": "poker-harness-codex"})},
                "scopeSpans": [
                    {"scope": {"name": "poker-harness.codex.hooks"}, "spans": [span]}
                ],
            }
        ]
    }
    with closing(HTTPConnection("127.0.0.1", 4318, timeout=1)) as connection:
        connection.request(
            "POST", "/v1/traces", json.dumps(payload), {"Content-Type": "application/json"}
        )
        connection.getresponse().close()


def record_event(event: dict) -> None:
    if event.get("agent_type") != AGENT_TYPE:
        return
    kind = event.get("hook_event_name")
    if kind not in ("SubagentStart", "SubagentStop"):
        return
    session_id, agent_id = event.get("session_id"), event.get("agent_id")
    if not all(isinstance(value, str) and value for value in (session_id, agent_id)):
        return

    trace_key = hashlib.sha256(json.dumps([session_id, agent_id]).encode()).hexdigest()
    pending = Path.home() / ".cache" / "poker-harness" / "codex-agent-traces"
    start_file = pending / trace_key
    if kind == "SubagentStart":
        pending.mkdir(mode=0o700, parents=True, exist_ok=True)
        with suppress(FileExistsError), start_file.open("x", encoding="utf-8") as stream:
            stream.write(str(time.time_ns()))
        return

    started = int(start_file.read_text(encoding="utf-8"))
    start_file.unlink()
    metadata = {
        "codex.agent.type": AGENT_TYPE,
        "codex.agent.id": agent_id,
        "codex.session.id": session_id,
        "codex.agent.lifecycle": "stopped",
    }
    model = event.get("model")
    if isinstance(model, str) and model:
        metadata["codex.model"] = model
    send_trace(trace_key, started, metadata)


if __name__ == "__main__":
    # Telemetry is best effort. An unavailable Tempo must not interrupt Codex.
    with suppress(OSError, ValueError, HTTPException):
        event = json.load(sys.stdin)
        if isinstance(event, dict):
            record_event(event)
    print("{}")
