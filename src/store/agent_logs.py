import time
import uuid

import pandas as pd

from src.store.hopsworks_client import get_feature_store, insert_checked

CALL_LOG = "agent_call_log"
FAILURE_LOG = "failure_log"
DRIFT_LOG = "drift_log"
VERSION = 1

KEYS = {CALL_LOG: "call_id", FAILURE_LOG: "call_id", DRIFT_LOG: "event_id"}
DESCRIPTIONS = {
    CALL_LOG: "Every LLM call made by the agents: prompt, response, latency and status (UTC).",
    FAILURE_LOG: "LLM calls that failed, with the error and the fallback that was used (UTC).",
    DRIFT_LOG: "Drift checks per metric: type, score, threshold and the action taken (UTC).",
}
FAILURE_COLUMNS = ["call_id", "time", "agent", "model", "error", "fallback", "latency_ms"]

_calls = []
_drift = []


def _now():
    return pd.Timestamp.now(tz="UTC").floor("s")


def elapsed_ms(started):
    return (time.perf_counter() - started) * 1000


def record_llm_call(agent, model, prompt, status, latency_ms, response="", error="",
                    fallback="none"):
    _calls.append({"call_id": uuid.uuid4().hex, "time": _now(), "agent": agent, "model": model,
                   "status": status, "latency_ms": float(latency_ms), "prompt": prompt,
                   "response": response, "error": error, "fallback": fallback})


def record_drift(metric, drift_type, score, threshold, drifted, action):
    _drift.append({"event_id": uuid.uuid4().hex, "time": _now(), "metric": metric,
                   "drift_type": drift_type, "score": float(score), "threshold": float(threshold),
                   "drifted": bool(drifted), "action": action})


def _feature_group(fs, name):
    return fs.get_or_create_feature_group(
        name=name, version=VERSION, description=DESCRIPTIONS[name],
        primary_key=[KEYS[name]], event_time="time", online_enabled=False,
        time_travel_format="HUDI")

def _write(fs, name, rows):
    if not rows:
        return 0
    frame = pd.DataFrame(rows)
    group = _feature_group(fs, name)
    for attempt in (1, 2):
        try:
            insert_checked(group, frame, name, wait=False)
            break
        except RuntimeError as exc:
            if "already running" not in str(exc):
                raise
            print(f"{name}: an earlier job is still running and will store the rows")
            break
        except Exception as exc:
            if attempt == 2:
                raise
            print(f"{name}: insert failed once ({type(exc).__name__}); retrying in 30 seconds")
            time.sleep(30)
    return len(frame)


def flush():
    calls, drift = list(_calls), list(_drift)
    _calls.clear()
    _drift.clear()
    failures = [{col: row[col] for col in FAILURE_COLUMNS} for row in calls
                if row["status"] != "ok"]
    batches = [(CALL_LOG, calls), (FAILURE_LOG, failures), (DRIFT_LOG, drift)]
    if not any(rows for _, rows in batches):
        return {}
    written = {}
    try:
        fs = get_feature_store()
    except Exception as exc:
        print(f"WARNING: could not reach Hopsworks to store the agent logs "
              f"({type(exc).__name__}: {exc})")
        return written
    for name, rows in batches:
        try:
            written[name] = _write(fs, name, rows)
        except Exception as exc:
            print(f"WARNING: could not store {name} ({type(exc).__name__}: {exc})")
    print("Agent logs stored:", written)
    return written


def read_table(name):
    try:
        frame = _feature_group(get_feature_store(), name).read()
    except Exception:
        return None
    frame["time"] = pd.to_datetime(frame["time"], utc=True)
    return frame.sort_values("time", ascending=False).reset_index(drop=True)