from src.store.agent_logs import CALL_LOG, DRIFT_LOG, FAILURE_LOG, read_table

for name in (CALL_LOG, FAILURE_LOG, DRIFT_LOG):
    table = read_table(name)
    print(name, "rows:", 0 if table is None else len(table))
    if table is not None and len(table):
        print(table.head(3).drop(columns=["prompt", "response"], errors="ignore").to_string())