"""Compare the local API with and without a concurrent history rescoring job."""

import argparse
import hashlib
import json
import math
import os
import socket
import sqlite3
import subprocess
import sys
import time
from contextlib import closing
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
from tempfile import mkdtemp
from threading import Thread

import run_windows as win

BENCHMARK = Path(__file__).resolve().parent
PROJECT = BENCHMARK.parent
MODEL = PROJECT / "baseline-311" / "sentiment.joblib"


def run_trial(args, run_directory, name, with_batch):
    seconds = args.batch_limit_seconds if with_batch else args.baseline_seconds
    phase = run_directory / name
    phase.mkdir(exist_ok=False)
    allowed = win.mask_bits(win.affinity(win.get_current()))
    machine = win.machine()
    if len(allowed) < 5 or machine["host_physical_bytes"] < win.MEMORY_LIMIT:
        raise RuntimeError("Need 4 server CPUs, a separate client CPU and at least 8 GiB.")
    server_cpus, client_cpus = allowed[:4], allowed[4:]
    cpu_mask = sum(1 << cpu for cpu in server_cpus)
    client_mask = sum(1 << cpu for cpu in client_cpus)

    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    api_url = f"http://localhost:{port}"
    db = phase / "predictions.sqlite3"
    traffic_report = phase / "http.json"
    batch_report = phase / "batch.json"
    gate = phase / "start-batch"
    traffic_start = None

    class Signal(BaseHTTPRequestHandler):
        def do_GET(self):
            nonlocal traffic_start
            if self.path == "/done":
                self.send_response(204 if batch_report.is_file() else 202)
                self.end_headers()
                return
            if self.path != "/begin":
                self.send_error(404)
                return
            if traffic_start is None:
                traffic_start = time.time()
                if with_batch:
                    gate.touch()
                print(f"{name}: measured 400 req/s phase began.", flush=True)
            self.send_response(204)
            self.end_headers()

        def log_message(self, *_args):
            pass

    signal = HTTPServer(("127.0.0.1", 0), Signal)
    notifier = Thread(target=signal.serve_forever, daemon=True)
    notifier.start()
    creationflags = subprocess.CREATE_NO_WINDOW
    job = win.checked(win.create_job(None, None), "Create server job")
    handles = []
    api = batch = client = None

    def assign(process):
        handle = win.checked(win.open_process(win.PROCESS_ACCESS, False, process.pid), "Open server process")
        handles.append(handle)
        win.checked(win.assign_job(job, handle), "Assign process to shared job")
        assert win.affinity(handle) == cpu_mask
        assert win.limits(job).JobMemoryLimit == win.MEMORY_LIMIT

    try:
        config = win.ExtendedLimit()
        config.BasicLimitInformation.LimitFlags = win.LIMIT_AFFINITY | win.LIMIT_JOB_MEMORY | win.KILL_ON_CLOSE
        config.BasicLimitInformation.Affinity = cpu_mask
        config.JobMemoryLimit = win.MEMORY_LIMIT
        win.checked(win.set_job(job, win.EXTENDED_CLASS, win.c.byref(config), win.c.sizeof(config)), "Apply shared 4 CPU / 8 GiB limits")
        env = dict(os.environ, SENTIMENT_DB_PATH=str(db), SENTIMENT_MODEL_PATH=str(MODEL))
        with (phase / "api.log").open("wb") as api_log, (phase / "batch.log").open("wb") as batch_log, (phase / "k6.log").open("wb") as k6_log:
            ready = phase / "api-gate"
            api = subprocess.Popen(
                [sys.executable, "-B", str(PROJECT / "benchmark" / "run_windows.py"),
                 "--serve-gated", str(ready), str(port)],
                cwd=PROJECT / "api", env=env, creationflags=creationflags,
                stdout=api_log, stderr=subprocess.STDOUT,
            )
            assign(api)
            ready.touch()
            try:
                version = win.wait_for_api(api, api_url)
            except RuntimeError:
                if api.poll() is not None:
                    raise
                version = win.wait_for_api(api, api_url)
            assert version == hashlib.sha256(MODEL.read_bytes()).hexdigest()
            if with_batch:
                batch = subprocess.Popen(
                    [sys.executable, "-B", str(BENCHMARK / "score_history.py"), str(gate),
                     str(args.history), str(MODEL), str(phase / "scored.csv"),
                     str(batch_report), str(args.rows)],
                    stdout=batch_log, stderr=subprocess.STDOUT, creationflags=creationflags,
                )
                assign(batch)
            load_env = dict(
                os.environ, API_URL=api_url, SUMMARY_PATH=str(traffic_report),
                STEADY_SECONDS=str(seconds), MINIMUM_SECONDS=str(args.baseline_seconds),
                SIGNAL_URL=f"http://127.0.0.1:{signal.server_port}/begin",
            )
            client = subprocess.Popen(
                [str(args.k6), "run", "--no-usage-report", "--quiet", "--log-output=none", str(BENCHMARK / "rescoring_load.js")],
                env=load_env, stdout=k6_log, stderr=subprocess.STDOUT, creationflags=creationflags,
            )
            client_handle = win.checked(win.open_process(win.PROCESS_ACCESS, False, client.pid), "Open k6")
            handles.append(client_handle)
            win.checked(win.set_affinity(client_handle, client_mask), "Pin k6")
            deadline = time.monotonic() + seconds + 65
            print(f"{name}: warmup and {seconds}s of measured traffic.", flush=True)
            while client.poll() is None:
                if time.monotonic() > deadline:
                    raise TimeoutError("k6 ran past the expected end.")
                if api.poll() is not None:
                    raise RuntimeError("API stopped during the test.")
                if batch and batch.poll() not in (None, 0):
                    raise RuntimeError(f"Batch exited {batch.returncode}.")
                time.sleep(1)
            if client.returncode not in (0, 108) or not traffic_report.is_file() or traffic_start is None:
                raise RuntimeError(f"k6 exit {client.returncode}. See k6.log.")
            http = json.loads(traffic_report.read_text(encoding="utf-8"))
            assert math.isfinite(http["phase_start_epoch"])
            if client.returncode == 108 and not http["stopped_after_batch"]:
                raise RuntimeError("Unexpected k6 abort.")
            assert abs(traffic_start - http["phase_start_epoch"]) < 10
            print(f"{name}: k6 done; {http['ok']:,} HTTP 200 during steady phase.", flush=True)
            if batch:
                batch.wait(timeout=max(30, args.batch_limit_seconds + 50 - (time.time() - traffic_start)))
                if batch.returncode != 0:
                    raise RuntimeError(f"Batch exit {batch.returncode}. See batch.log.")
            job_peak = win.limits(job).PeakJobMemoryUsed
            win.stop(api)
    finally:
        win.stop(client)
        win.close_handle(job)
        signal.shutdown()
        signal.server_close()
        notifier.join(timeout=3)
        for handle in handles:
            win.close_handle(handle)

    with closing(sqlite3.connect(db)) as conn:
        http["sqlite_rows"] = conn.execute(
            "SELECT COUNT(*) FROM predictions WHERE id_avis LIKE 'BENCH-steady-%'"
        ).fetchone()[0]
    if http["sqlite_rows"] < http["ok"]:
        raise RuntimeError("Fewer journaled predictions than acknowledged successes.")
    seconds = http["seconds"]
    http["ok_per_second"] = http["ok"] / seconds
    http["launched_failure_pct"] = 100 * (http["sent"] - http["ok"]) / max(1, http["sent"])
    http["not_served_pct_of_offered"] = 100 * (1 - http["ok"] / http["offered"])
    result = {"host": machine, "server_cpus": server_cpus, "client_cpus": client_cpus,
              "model_version": version, "shared_job_peak_bytes": job_peak, "http": http}
    if with_batch:
        batch_data = json.loads(batch_report.read_text(encoding="utf-8"))
        phase_start = http["phase_start_epoch"]
        batch_data["start_offset_seconds"] = batch_data["started_epoch"] - phase_start
        batch_data["finish_offset_seconds"] = batch_data["finished_epoch"] - phase_start
        batch_data["full_overlap"] = 0 <= batch_data["start_offset_seconds"] and batch_data["finish_offset_seconds"] <= seconds
        batch_data["overlap_seconds"] = max(0, min(seconds, batch_data["finish_offset_seconds"])
                                             - max(0, batch_data["start_offset_seconds"]))
        result["batch"] = batch_data
    (phase / "results.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--history", type=Path, required=True)
    parser.add_argument("--k6", type=Path, required=True)
    parser.add_argument("--scratch", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=2_000_000)
    parser.add_argument("--baseline-seconds", type=int, default=300)
    parser.add_argument("--batch-limit-seconds", type=int, default=1200)
    args = parser.parse_args()
    if not args.history.is_file() or not args.k6.is_file():
        parser.error("--history and --k6 must point to existing files.")
    if not (0 < args.baseline_seconds < args.batch_limit_seconds) or args.rows < 1:
        parser.error("Provide positive row and time limits, with the batch limit above the baseline.")
    args.history = args.history.resolve()
    args.k6 = args.k6.resolve()
    args.scratch.mkdir(parents=True, exist_ok=True)
    run_directory = Path(mkdtemp(prefix="rescoring-", dir=args.scratch.resolve()))
    print(f"Run directory: {run_directory}", flush=True)
    baseline = run_trial(args, run_directory, "api-alone", False)
    concurrent = run_trial(args, run_directory, "api-with-batch", True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        {"api_alone": baseline, "api_with_batch": concurrent}, indent=2,
    ) + "\n", encoding="utf-8")
    print(f"Results: {args.output}", flush=True)


if __name__ == "__main__":
    main()
