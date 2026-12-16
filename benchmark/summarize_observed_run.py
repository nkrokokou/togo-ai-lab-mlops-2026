"""Attach the independently observed worker CPU and classify benchmark outcomes."""

import argparse
import json
from pathlib import Path
from statistics import mean


def memory_gib(value):
    return round(value / 1024**3, 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("report", "observer", "run"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    arguments = parser.parse_args()
    data = json.loads(arguments.report.read_text(encoding="utf-8"))
    observer = json.loads(arguments.observer.read_text(encoding="utf-8"))
    assert observer["affinity"] == data["configuration"]["server_logical_processors"]
    data["server_launcher_cpu_seconds_original_counter"] = data.pop("server_cpu_seconds_including_startup")
    for point in data["telemetry"]:
        point["launcher_cpu_pct_of_4_logical_processors"] = point.pop("server_cpu_pct_of_4_logical_processors")
    data["active_worker_cpu_observations"] = observer
    data["active_worker_cpu_observations"]["source"] = "GetProcessTimes on the active Uvicorn worker"
    data["active_worker_cpu_observations"]["phase_clock"] = "Approximate alignment from the progress log write times"
    warm, steady, peak = (data["phases"][name] for name in ("warm", "r400", "r800"))
    grace = data["configuration"]["grace_seconds"]
    ranges = {
        "r400": (warm["seconds"] + grace, warm["seconds"] + grace + steady["seconds"]),
        "r800": (warm["seconds"] + 2 * grace + steady["seconds"],
                 warm["seconds"] + 2 * grace + steady["seconds"] + peak["seconds"]),
    }
    for name, (start, end) in ranges.items():
        phase = data["phases"][name]
        cpu_points = [
            p["cpu_pct_of_4_logical_processors"] for p in observer["records"]
            if p["start_elapsed_seconds"] >= start + 3 and p["end_elapsed_seconds"] <= end - 3
        ]
        phase["active_worker_cpu_mean_pct_of_four"] = round(mean(cpu_points), 2) if cpu_points else None
        phase["active_worker_cpu_peak_sample_pct_of_four"] = max(cpu_points, default=None)
        phase["active_worker_cpu_samples"] = len(cpu_points)
        phase["success_share_of_offered"] = phase["http_200"] / phase["scheduled"]
        phase["errors_including_unfinished_started_share"] = (
            (phase["sent"] - phase["http_200"]) / phase["sent"] if phase["sent"] else None
        )
        assert phase["scheduled"] == phase["sent"] + phase["dropped"] + phase["scheduled_without_accounting"]
        assert phase["sent"] == sum(phase[key] for key in (
            "http_200", "http_non_200", "transport_errors", "started_without_result"
        ))
        assert phase["sqlite_rows"] >= phase["http_200"]

    log_counts = {
        "sqlite_lock_messages": 0, "persistence_failure_messages": 0,
        "client_refused_connections": 0, "client_timeout_or_deadline_messages": 0,
    }
    with (arguments.run / "uvicorn.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            log_counts["sqlite_lock_messages"] += "database is locked" in line
            log_counts["persistence_failure_messages"] += "Could not persist prediction" in line
    with (arguments.run / "k6.log").open(encoding="utf-8", errors="replace") as log:
        for line in log:
            line = line.casefold()
            if "request failed" in line:
                log_counts["client_refused_connections"] += any(word in line for word in (
                    "expressément refusée", "actively refused", "connection refused"
                ))
                log_counts["client_timeout_or_deadline_messages"] += any(word in line for word in (
                    "timeout", "timed out", "deadline exceeded"
                ))

    data["error_log_observations"] = log_counts
    data["server_peak_committed_gib"] = memory_gib(data["server_peak_committed_bytes"])
    arguments.report.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({
        "host": data["host"], "configuration": data["configuration"],
        "phases": data["phases"], "error_logs": log_counts,
        "server_peak_committed_gib": data["server_peak_committed_gib"],
        "elapsed": data["generator_elapsed_seconds_including_grace"],
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
