"""Rescore the kit history in batches and verify the resulting CSV."""

import csv
import itertools
import json
import os
import sys
import time
from pathlib import Path


def main():
    gate, source, artifact, output, result = map(Path, sys.argv[1:6])
    expected_rows = int(sys.argv[6])
    deadline = time.monotonic() + 180
    while not gate.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("The traffic phase did not release the batch.")
        time.sleep(0.05)

    begin = time.time()
    tick = time.perf_counter()
    import joblib

    model = joblib.load(artifact)
    loaded = time.perf_counter() - tick
    labels = set(model.classes_)
    count = 0
    with source.open(encoding="utf-8", newline="") as infile, output.open(
        "w", encoding="utf-8", newline=""
    ) as outfile:
        reader = csv.DictReader(infile)
        writer = csv.writer(outfile)
        writer.writerow(("id_avis", "sentiment"))
        while rows := list(itertools.islice(reader, 512)):
            predictions = model.predict([row["texte"] for row in rows])
            writer.writerows((row["id_avis"], prediction) for row, prediction in
                             zip(rows, predictions, strict=True))
            count += len(rows)
        outfile.flush()
        os.fsync(outfile.fileno())
    finished = time.time()
    elapsed = time.perf_counter() - tick
    if count != expected_rows:
        raise ValueError(f"Expected {expected_rows:,} rows, got {count:,}.")

    with output.open(encoding="utf-8", newline="") as file:
        verified = 0
        for row in csv.DictReader(file):
            if row["id_avis"] != f"H-{verified:07d}" or row["sentiment"] not in labels:
                raise ValueError(f"Invalid prediction on row {verified + 1}.")
            verified += 1
    if verified != count:
        raise ValueError(f"Output row count mismatch: {verified:,}.")
    result.write_text(json.dumps({
        "started_epoch": begin, "finished_epoch": finished, "load_seconds": loaded,
        "seconds": elapsed, "rows": count, "verified": verified, "rows_per_second": count / elapsed,
        "verification_seconds": time.perf_counter() - tick - elapsed,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"{count:,} rows scored and verified. Scoring took {elapsed:.1f}s.", flush=True)


if __name__ == "__main__":
    main()
