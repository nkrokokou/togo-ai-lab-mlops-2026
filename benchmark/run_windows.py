"""Run the unchanged API under Windows resource limits and drive it with k6."""

import argparse
import ctypes as c
from ctypes import wintypes as w
import hashlib
import json
import os
import platform
import socket
import sqlite3
import subprocess
import sys
import time
import winreg
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import mkdtemp
from urllib.error import URLError
from urllib.request import ProxyHandler, build_opener


class BasicLimit(c.Structure):
    _fields_ = [
        ("PerProcessUserTimeLimit", c.c_longlong), ("PerJobUserTimeLimit", c.c_longlong),
        ("LimitFlags", w.DWORD), ("MinimumWorkingSetSize", c.c_size_t),
        ("MaximumWorkingSetSize", c.c_size_t), ("ActiveProcessLimit", w.DWORD),
        ("Affinity", c.c_size_t), ("PriorityClass", w.DWORD), ("SchedulingClass", w.DWORD),
    ]


class BasicAccounting(c.Structure):
    _fields_ = [
        ("TotalUserTime", c.c_longlong), ("TotalKernelTime", c.c_longlong),
        ("ThisPeriodTotalUserTime", c.c_longlong), ("ThisPeriodTotalKernelTime", c.c_longlong),
        ("TotalPageFaultCount", w.DWORD), ("TotalProcesses", w.DWORD),
        ("ActiveProcesses", w.DWORD), ("TotalTerminatedProcesses", w.DWORD),
    ]


class IoCounters(c.Structure):
    _fields_ = [(field, c.c_ulonglong) for field in (
        "ReadOperationCount", "WriteOperationCount", "OtherOperationCount",
        "ReadTransferCount", "WriteTransferCount", "OtherTransferCount",
    )]


class ExtendedLimit(c.Structure):
    _fields_ = [
        ("BasicLimitInformation", BasicLimit), ("IoInfo", IoCounters),
        ("ProcessMemoryLimit", c.c_size_t), ("JobMemoryLimit", c.c_size_t),
        ("PeakProcessMemoryUsed", c.c_size_t), ("PeakJobMemoryUsed", c.c_size_t),
    ]


class MemoryStatus(c.Structure):
    _fields_ = [("length", w.DWORD), ("load", w.DWORD)] + [
        (name, c.c_ulonglong) for name in (
            "physical", "available", "page", "page_available", "virtual",
            "virtual_available", "extended",
        )
    ]


k = c.WinDLL("kernel32", use_last_error=True)


def bind(name, result, *arguments):
    function = getattr(k, name)
    function.restype = result
    function.argtypes = arguments
    return function


get_current = bind("GetCurrentProcess", w.HANDLE)
get_affinity = bind("GetProcessAffinityMask", w.BOOL, w.HANDLE, c.POINTER(c.c_size_t), c.POINTER(c.c_size_t))
set_affinity = bind("SetProcessAffinityMask", w.BOOL, w.HANDLE, c.c_size_t)
create_job = bind("CreateJobObjectW", w.HANDLE, c.c_void_p, w.LPCWSTR)
set_job = bind("SetInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD)
read_job = bind("QueryInformationJobObject", w.BOOL, w.HANDLE, c.c_int, c.c_void_p, w.DWORD, c.c_void_p)
assign_job = bind("AssignProcessToJobObject", w.BOOL, w.HANDLE, w.HANDLE)
open_process = bind("OpenProcess", w.HANDLE, w.DWORD, w.BOOL, w.DWORD)
close_handle = bind("CloseHandle", w.BOOL, w.HANDLE)
process_times = bind("GetProcessTimes", w.BOOL, w.HANDLE, *[c.POINTER(w.FILETIME)] * 4)
read_memory = bind("GlobalMemoryStatusEx", w.BOOL, c.POINTER(MemoryStatus))

EXTENDED_CLASS = 9
LIMIT_AFFINITY = 0x10
LIMIT_JOB_MEMORY = 0x200
KILL_ON_CLOSE = 0x2000
PROCESS_ACCESS = 0x001 | 0x200 | 0x400 | 0x100
MEMORY_LIMIT = 8 * 1024**3
PAD_SECONDS = 4


def checked(value, action):
    if not value:
        raise OSError(f"{action}: {c.WinError(c.get_last_error())}")
    return value


def affinity(handle):
    process = c.c_size_t()
    system = c.c_size_t()
    checked(get_affinity(handle, c.byref(process), c.byref(system)), "Read processor affinity")
    return process.value


def mask_bits(mask):
    return [i for i in range(c.sizeof(c.c_size_t) * 8) if mask & (1 << i)]


def cpu_seconds(handle):
    start, end, kernel, user = [w.FILETIME() for _ in range(4)]
    checked(process_times(handle, c.byref(start), c.byref(end), c.byref(kernel), c.byref(user)), "Read process CPU times")
    return sum((item.dwHighDateTime << 32) | item.dwLowDateTime for item in (kernel, user)) / 10_000_000


def job_cpu_seconds(handle):
    info = BasicAccounting()
    checked(read_job(handle, 1, c.byref(info), c.sizeof(info), None), "Read aggregate job CPU times")
    return (info.TotalUserTime + info.TotalKernelTime) / 10_000_000


def limits(handle):
    info = ExtendedLimit()
    checked(read_job(handle, EXTENDED_CLASS, c.byref(info), c.sizeof(info), None), "Read job limits")
    return info


def machine():
    status = MemoryStatus()
    status.length = c.sizeof(status)
    checked(read_memory(c.byref(status)), "Read host memory")
    with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0") as key:
        name = winreg.QueryValueEx(key, "ProcessorNameString")[0]
    return {
        "cpu": name.strip(),
        "logical_processors": os.cpu_count(),
        "host_physical_bytes": status.physical,
        "os": platform.platform(),
        "python": platform.python_version(),
    }


def wait_for_api(process, base):
    http = build_opener(ProxyHandler({}))
    deadline = time.monotonic() + 20
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("Uvicorn exited before becoming ready.")
        try:
            with http.open(base + "/health", timeout=1) as response:
                assert json.load(response) == {"status": "ready"}
            with http.open(base + "/model-info", timeout=1) as response:
                return json.load(response)["model_version"]
        except (OSError, URLError):
            time.sleep(0.15)
    raise RuntimeError("Uvicorn did not become ready in time.")


def stop(process):
    if process is not None and process.poll() is None:
        process.terminate()
        process.wait(timeout=6)


def worker(gate, port):
    deadline = time.monotonic() + 25
    while not gate.is_file():
        if time.monotonic() >= deadline:
            raise RuntimeError("The resource guard did not release the API.")
        time.sleep(0.05)
    sys.path.insert(0, str(Path.cwd()))
    import uvicorn

    uvicorn.run("sentiment_api:app", host="localhost", port=port, workers=1, access_log=False)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("api", "model", "k6", "scratch", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--steady-seconds", type=int, default=300)
    parser.add_argument("--peak-seconds", type=int, default=300)
    parser.add_argument("--warm-seconds", type=int, default=15)
    args = parser.parse_args()

    host = machine()
    allowed = mask_bits(affinity(get_current()))
    if len(allowed) < 5 or host["host_physical_bytes"] < MEMORY_LIMIT:
        raise RuntimeError("The host needs four server CPUs, a separate load-generator CPU, and at least 8 GiB.")
    server_bits, client_bits = allowed[:4], allowed[4:]
    server_mask = sum(1 << bit for bit in server_bits)
    client_mask = sum(1 << bit for bit in client_bits)

    args.scratch.mkdir(parents=True, exist_ok=True)
    work = Path(mkdtemp(prefix="capacity-", dir=args.scratch.resolve()))
    journal = work / "predictions.sqlite3"
    raw_summary = work / "k6-summary.json"
    gate = work / "ready"
    print(f"Run directory: {work}", flush=True)
    with socket.socket() as probe:
        probe.bind(("localhost", 0))
        port = probe.getsockname()[1]
    base = f"http://localhost:{port}"
    model = args.model.resolve()
    scenario = Path(__file__).with_name("load.js")
    host["k6"] = subprocess.check_output([str(args.k6), "version"], text=True, timeout=10).strip()

    api_process = generator = api_handle = client_handle = None
    job = checked(create_job(None, None), "Create Windows job")
    try:
        request = ExtendedLimit()
        request.BasicLimitInformation.LimitFlags = LIMIT_AFFINITY | LIMIT_JOB_MEMORY | KILL_ON_CLOSE
        request.BasicLimitInformation.Affinity = server_mask
        request.JobMemoryLimit = MEMORY_LIMIT
        checked(set_job(job, EXTENDED_CLASS, c.byref(request), c.sizeof(request)), "Set 4-vCPU and 8-GiB job limits")
        model_hash = hashlib.sha256(model.read_bytes()).hexdigest()
        server_env = dict(os.environ, SENTIMENT_DB_PATH=str(journal), SENTIMENT_MODEL_PATH=str(model))
        with (work / "uvicorn.log").open("wb") as server_log, (work / "k6.log").open("wb") as load_log:
            api_process = subprocess.Popen(
                [sys.executable, "-B", str(Path(__file__).resolve()), "--serve-gated", str(gate), str(port)],
                cwd=args.api.resolve(), env=server_env, stdout=server_log, stderr=subprocess.STDOUT,
                creationflags=subprocess.CREATE_NO_WINDOW,
            )
            api_handle = checked(open_process(PROCESS_ACCESS, False, api_process.pid), "Open API process")
            checked(assign_job(job, api_handle), "Add API to restricted Windows job")
            applied = limits(job)
            assert applied.JobMemoryLimit == MEMORY_LIMIT
            assert affinity(api_handle) == server_mask
            gate.touch()
            assert wait_for_api(api_process, base) == model_hash

            load_env = dict(
                os.environ, API_URL=base, SUMMARY_PATH=str(raw_summary),
                STEADY_SECONDS=str(args.steady_seconds), PEAK_SECONDS=str(args.peak_seconds),
                WARM_SECONDS=str(args.warm_seconds),
            )
            generator = subprocess.Popen(
                [str(args.k6), "run", "--no-usage-report", "--quiet", str(scenario)], env=load_env,
                stdout=load_log, stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW,
            )
            client_handle = checked(open_process(PROCESS_ACCESS, False, generator.pid), "Open k6 process")
            checked(set_affinity(client_handle, client_mask), "Pin k6 to complementary logical processors")
            assert affinity(client_handle) == client_mask

            start = time.monotonic()
            last_second = 0
            last_api, last_client = job_cpu_seconds(job), cpu_seconds(client_handle)
            telemetry = []
            while generator.poll() is None:
                try:
                    generator.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    elapsed = time.monotonic() - start
                    api_now, client_now = job_cpu_seconds(job), cpu_seconds(client_handle)
                    peak_memory = limits(job).PeakJobMemoryUsed
                    duration = elapsed - last_second
                    sample = {
                        "elapsed_seconds": round(elapsed, 1),
                        "server_cpu_pct_of_4_logical_processors": round(100 * (api_now - last_api) / (duration * 4), 2),
                        "generator_cpu_pct_of_its_logical_processors": round(100 * (client_now - last_client) / (duration * len(client_bits)), 2),
                        "server_peak_committed_bytes_so_far": peak_memory,
                    }
                    print(json.dumps(sample), flush=True)
                    telemetry.append(sample)
                    last_second, last_api, last_client = elapsed, api_now, client_now

            if generator.returncode or not raw_summary.is_file():
                raise RuntimeError(f"k6 failed with exit code {generator.returncode}. See {load_log.name}.")
            if api_process.poll() is not None:
                raise RuntimeError("The API stopped before k6 finished.")
            report = json.loads(raw_summary.read_text(encoding="utf-8"))
            peak_memory = limits(job).PeakJobMemoryUsed
            api_cpu = job_cpu_seconds(job)
            elapsed = time.monotonic() - start
            stop(api_process)

        with closing(sqlite3.connect(journal)) as database:
            for phase, result in report["phases"].items():
                count = database.execute(
                    "SELECT COUNT(*) FROM predictions WHERE id_avis LIKE ?",
                    (f"BENCH-{phase}-%",),
                ).fetchone()[0]
                result["sqlite_rows"] = count
                if count < result["http_200"]:
                    raise RuntimeError("The journal has fewer predictions than acknowledged requests.")

        report.update({
            "finished_utc": datetime.now(timezone.utc).isoformat(),
            "model_version": model_hash,
            "host": host,
            "configuration": {
                "workers": 1, "server_logical_processors": server_bits,
                "generator_logical_processors": client_bits,
                "server_job_committed_memory_limit_bytes": MEMORY_LIMIT,
                "request_timeout_seconds": 3, "grace_seconds": PAD_SECONDS,
                "warmup_excluded_from_phase_metrics": True,
                "client_on_same_host": True,
            },
            "server_peak_committed_bytes": peak_memory,
            "server_cpu_seconds_including_startup": round(api_cpu, 3),
            "generator_elapsed_seconds_including_grace": round(elapsed, 2),
            "telemetry": telemetry,
        })
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        print("Benchmark complete. Results saved.", flush=True)
    finally:
        stop(generator)
        stop(api_process)
        for handle in (client_handle, api_handle, job):
            if handle:
                close_handle(handle)


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "--serve-gated":
        worker(Path(sys.argv[2]), int(sys.argv[3]))
    else:
        main()
