"""Time the existing sentiment pipeline and SQLite write independently."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from collections import Counter
from contextlib import closing
import ctypes
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import statistics
import subprocess
import sys
import time
from tempfile import mkdtemp

from run_windows import (
    EXTENDED_CLASS, KILL_ON_CLOSE, LIMIT_AFFINITY, LIMIT_JOB_MEMORY, MEMORY_LIMIT,
    PROCESS_ACCESS, ExtendedLimit, affinity, assign_job, checked, close_handle,
    create_job, get_current, limits, machine, mask_bits, open_process, set_job, stop,
)


TEXTS = (
    "La démarche a été rapide. J’ai reçu le document sans retourner au guichet.",
    "Je n’arrive pas à sélectionner mon établissement et la page affiche une erreur.",
    "Je voudrais connaître le délai habituel et les pièces nécessaires pour cette démarche.",
    "Le paiement s’est bien passé, mais le site ne me permet pas de télécharger le reçu.",
    "Le formulaire était clair et le dossier était prêt à la date annoncée.",
    "Le code de vérification n’arrive toujours pas. Je ne peux pas terminer ma demande.",
)
ORDER = (1, 8, 32, 32, 8, 1)


def stats(samples):
    if not samples:
        return None
    ordered = sorted(samples)
    return {
        "n": len(ordered),
        "p50_ms": statistics.median(ordered) / 1e6,
        "p95_ms": ordered[math.ceil(0.95 * len(ordered)) - 1] / 1e6,
        "max_ms": ordered[-1] / 1e6,
    }


def combine(items):
    return {
        "attempts": len(items),
        "durable_predictions": sum(error is None for _, _, _, error in items),
        "sqlite_errors": sum(error is not None for _, _, _, error in items),
        "error_types": dict(Counter(error for _, _, _, error in items if error is not None)),
        "inference": stats([inference for inference, _, _, _ in items]),
        "sqlite_all_attempts": stats([write for _, write, _, _ in items]),
        "sqlite_success_only": stats([write for _, write, _, error in items if error is None]),
        "sqlite_failed_only": stats([write for _, write, _, error in items if error is not None]),
        "two_steps_wall_time": stats([total for _, _, total, _ in items]),
    }


def child(args, scratch, gate):
    deadline = time.monotonic() + 15
    while not gate.is_file():
        if time.monotonic() > deadline:
            raise RuntimeError("The resource limit was not applied.")
        time.sleep(0.05)

    processors = mask_bits(affinity(get_current()))
    if len(processors) != 4:
        raise RuntimeError("Timing process does not have four logical processors.")
    sys.path.insert(0, str(args.api.resolve()))
    import joblib
    from prediction_journal import initialize_journal, record_prediction

    model = joblib.load(args.model)
    version = hashlib.sha256(args.model.read_bytes()).hexdigest()
    all_results = {count: [] for count in set(ORDER)}
    rounds = []
    for sequence, count in enumerate(ORDER, start=1):
        journal = scratch / f"timing_{sequence}_workers_{count}.sqlite3"
        initialize_journal(journal)

        def run(index):
            text = TEXTS[index % len(TEXTS)]
            t0 = time.perf_counter_ns()
            label = str(model.predict([text])[0])
            t1 = time.perf_counter_ns()
            error = None
            try:
                record_prediction(
                    journal, id_avis=f"TIMING-{index}", label=label,
                    model_version=version, text_length=len(text),
                )
            except sqlite3.Error as exc:
                error = str(exc)
            t2 = time.perf_counter_ns()
            return t1 - t0, t2 - t1, t2 - t0, error

        warm = [run(-index - 1) for index in range(12)]
        if any(item[3] for item in warm):
            raise RuntimeError("The serial warm-up could not write to SQLite.")
        start_ns = time.perf_counter_ns()
        with ThreadPoolExecutor(max_workers=count) as threads:
            measurements = list(threads.map(run, range(args.samples)))
        elapsed_seconds = (time.perf_counter_ns() - start_ns) / 1e9

        with closing(sqlite3.connect(journal)) as db:
            observed = db.execute(
                "SELECT COUNT(*) FROM predictions WHERE id_avis NOT LIKE 'TIMING--%'"
            ).fetchone()[0]
            mode = db.execute("PRAGMA journal_mode").fetchone()[0]
        metrics = combine(measurements)
        if observed != metrics["durable_predictions"] or mode != "wal":
            raise RuntimeError("SQLite rows or journal mode do not match the experiment.")
        all_results[count].extend(measurements)
        rounds.append({
            "round": sequence,
            "concurrent_threads": count,
            "elapsed_seconds": elapsed_seconds,
            "verified_sqlite_rows": observed,
            **metrics,
        })
        print(f"Round {sequence}: {count} thread(s), {observed} verified commits.", flush=True)

    result = {
        "model_version": version,
        "actual_logical_processors": processors,
        "sqlite_version": sqlite3.sqlite_version,
        "method": {
            "samples_per_round": args.samples,
            "warmup_requests_excluded_per_round": 12,
            "round_order": list(ORDER),
            "percentile_method": "p50 median, p95 nearest rank",
            "sqlite_span": "existing record_prediction, including opening, insertion, commit and close",
            "http_included": False,
            "scheduler_queue_wait_included": False,
        },
        "concurrency_levels": {
            str(count): combine(all_results[count]) for count in sorted(all_results)
        },
        "rounds": rounds,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("api", "model", "scratch", "output"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--samples", type=int, default=600)
    parser.add_argument("--gated-dir", type=Path, help=argparse.SUPPRESS)
    arguments = parser.parse_args()
    if arguments.samples < 20:
        parser.error("--samples must be at least 20.")
    if arguments.gated_dir:
        child(arguments, arguments.gated_dir, arguments.gated_dir / "gate")
        return

    available = mask_bits(affinity(get_current()))
    if len(available) < 4 or machine()["host_physical_bytes"] < MEMORY_LIMIT:
        raise RuntimeError("At least four logical processors and 8 GiB are needed.")
    arguments.scratch.mkdir(parents=True, exist_ok=True)
    directory = Path(mkdtemp(prefix="components-", dir=arguments.scratch.resolve()))
    wanted = sum(1 << bit for bit in available[:4])
    job = checked(create_job(None, None), "Create timing job")
    process = handle = None
    try:
        request = ExtendedLimit()
        request.BasicLimitInformation.LimitFlags = LIMIT_AFFINITY | LIMIT_JOB_MEMORY | KILL_ON_CLOSE
        request.BasicLimitInformation.Affinity = wanted
        request.JobMemoryLimit = MEMORY_LIMIT
        checked(set_job(job, EXTENDED_CLASS, ctypes.byref(request), ctypes.sizeof(request)), "Set timing limits")
        process = subprocess.Popen(
            [sys.executable, "-B", str(Path(__file__).resolve()),
             "--api", str(arguments.api.resolve()), "--model", str(arguments.model.resolve()),
             "--scratch", str(arguments.scratch.resolve()), "--output", str(arguments.output.resolve()),
             "--samples", str(arguments.samples), "--gated-dir", str(directory)],
            cwd=arguments.api.resolve(),
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        handle = checked(open_process(PROCESS_ACCESS, False, process.pid), "Open timing process")
        checked(assign_job(job, handle), "Assign timing process")
        assert limits(job).JobMemoryLimit == MEMORY_LIMIT and affinity(handle) == wanted
        (directory / "gate").touch()
        if process.wait(timeout=150):
            raise RuntimeError("The component timing process failed.")
        result = json.loads(arguments.output.read_text(encoding="utf-8"))
        result["job_committed_memory_limit_bytes"] = MEMORY_LIMIT
        result["verified_sqlite_rows"] = sum(run["verified_sqlite_rows"] for run in result["rounds"])
        arguments.output.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(result["concurrency_levels"], indent=2))
    finally:
        stop(process)
        if handle:
            close_handle(handle)
        close_handle(job)


if __name__ == "__main__":
    main()
