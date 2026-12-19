"""Local-first run tracing: every query/agent run is appended as one JSON line
to runs/<date>.jsonl. No brief specified a tracing tool, so this is offline-first
by default; if LANGCHAIN_API_KEY is set, LangSmith tracing is additionally
enabled via its standard env vars (no code coupling needed)."""

import json
import os
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.config import get_settings


def _enable_langsmith_if_configured() -> None:
    settings = get_settings()
    if settings.langchain_api_key:
        os.environ.setdefault("LANGCHAIN_TRACING_V2", "true")
        os.environ.setdefault("LANGCHAIN_API_KEY", settings.langchain_api_key)
        os.environ.setdefault("LANGCHAIN_PROJECT", settings.langchain_project)


_enable_langsmith_if_configured()


class RunTracer:
    def __init__(self, kind: str, payload: dict):
        self.run_id = str(uuid.uuid4())
        self.kind = kind
        self.payload = payload
        self.events: list[dict] = []
        self.start = time.perf_counter()

    def log_event(self, name: str, data: dict) -> None:
        self.events.append(
            {"event": name, "data": data, "t_ms": (time.perf_counter() - self.start) * 1000}
        )

    def finish(self, result: dict) -> None:
        settings = get_settings()
        runs_dir = Path(settings.runs_dir)
        runs_dir.mkdir(parents=True, exist_ok=True)
        record = {
            "run_id": self.run_id,
            "kind": self.kind,
            "timestamp": datetime.now(UTC).isoformat(),
            "input": self.payload,
            "events": self.events,
            "result": result,
            "latency_ms": (time.perf_counter() - self.start) * 1000,
        }
        log_file = runs_dir / f"{datetime.now(UTC):%Y-%m-%d}.jsonl"
        with open(log_file, "a", encoding="utf-8") as f:
            f.write(json.dumps(record) + "\n")
