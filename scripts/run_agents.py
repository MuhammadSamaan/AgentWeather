import json
import os
from datetime import datetime, timezone
from pathlib import Path

from src.agents.graph import build_graph
from src.store.agent_logs import flush

LOG_PATH = Path("logs/agent_runs.jsonl")


def main():
    result = build_graph().invoke({"log": []})

    print("\n=== FORECAST ===")
    print(json.dumps(result.get("forecast"), indent=2))
    print("\n=== ALERTS ===")
    for alert in result.get("alerts", []):
        print(f"[{alert['severity'].upper()}] {alert['message']}")

    print(f"\n=== WEATHER REPORT (source: {result.get('report_source')}) ===")
    print(result.get("report"))

    drift = result.get("drift") or {}
    retrain = bool(drift.get("retrain"))
    print("\n=== DRIFT ===")
    print(f"Retrain recommended: {drift.get('retrain')}")
    print("PSI:", (drift.get("data") or {}).get("psi"))
    if retrain:
        print("::warning::Drift detected, an extra training run is requested")

    print("\n=== AGENT LOG ===")
    for entry in result["log"]:
        print(f"{entry['time']} | {entry['agent']:<8} | {entry['level']:<7} | {entry['message']}")

    output = os.environ.get("GITHUB_OUTPUT")
    if output:
        with open(output, "a", encoding="utf-8") as handle:
            handle.write(f"retrain={'true' if retrain else 'false'}\n")

    LOG_PATH.parent.mkdir(exist_ok=True)
    record = {"run_at": datetime.now(timezone.utc).isoformat(timespec="seconds"), **result}
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(record) + "\n")
    print(f"\nLog appended to {LOG_PATH}")

    flush()


if __name__ == "__main__":
    main()