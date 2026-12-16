"""Observe the Uvicorn worker itself while the existing benchmark runs."""
import argparse
import json
import time
from pathlib import Path

from run_windows import checked, open_process, close_handle, affinity, mask_bits, cpu_seconds


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pid", required=True, type=int)
    parser.add_argument("--progress", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()

    tail = args.progress.read_text(encoding="utf-8").splitlines()
    first_clock = [json.loads(line) for line in tail if line.startswith("{")][-1]
    epoch = args.progress.stat().st_mtime - first_clock["elapsed_seconds"]
    handle = checked(open_process(0x400, False, args.pid), "Open actual Uvicorn worker")
    try:
        bits = mask_bits(affinity(handle))
        if len(bits) != 4:
            raise RuntimeError("The active worker does not have four logical processors.")
        records = []
        before_cpu = cpu_seconds(handle)
        before_time = time.time()
        print(json.dumps({"affinity": bits, "start_elapsed_seconds": round(before_time - epoch, 2)}), flush=True)
        while True:
            time.sleep(10)
            now = time.time()
            consumed = cpu_seconds(handle)
            records.append({
                "start_elapsed_seconds": round(before_time - epoch, 2),
                "end_elapsed_seconds": round(now - epoch, 2),
                "cpu_pct_of_4_logical_processors": round(100 * (consumed - before_cpu) / ((now - before_time) * 4), 2),
            })
            args.output.write_text(json.dumps({"affinity": bits, "records": records}, indent=2), encoding="utf-8")
            if "Benchmark complete." in args.progress.read_text(encoding="utf-8"):
                break
            if now - epoch > 700:
                break
            before_cpu, before_time = consumed, now
    finally:
        close_handle(handle)


if __name__ == "__main__":
    main()
