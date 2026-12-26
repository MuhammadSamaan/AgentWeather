import operator
from datetime import datetime, timezone
from typing import Annotated, Optional, TypedDict


class AgentState(TypedDict, total=False):
    forecast: Optional[dict]
    alerts: list
    report: Optional[str]
    report_source: str
    drift: Optional[dict]
    log: Annotated[list, operator.add]  # each agent appends its own entries


def log_entry(agent, message, level="info"):
    return {"time": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "agent": agent, "level": level, "message": message}