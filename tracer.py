import json
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

TRACE_DIR = Path(__file__).resolve().parent / "traces"


class TracerLogger:
    """Minimal JSONL trace logger for observing Agent steps, tool calls,latency, and tokens"""

    def __init__(self, trace_id: str | None = None) -> None:
        self.trace_id = trace_id or uuid.uuid4().hex[:8]
        TRACE_DIR.mkdir(exist_ok=True)
        date_str = datetime.now().strftime("%Y-%m-%d")
        self.log_file = TRACE_DIR / f"trace_{date_str}.jsonl"

    def log(
        self,
        event: str,
        step: int,
        duration_ms: float | None = None,
        data: dict[str, Any] | None = None,
    ) -> None:
        record = {
            "timestamp": datetime.now().isoformat(timespec="seconds"),
            "trace_id": self.trace_id,
            "event": event,
            "step": step,
            "duration_ms": round(duration_ms, 1) if duration_ms is not None else None,
            "data": data or {},
        }
        with self.log_file.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, ensure_ascii=False) + "\n")
