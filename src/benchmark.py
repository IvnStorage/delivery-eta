import http.client
import json
import queue
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from threading import Thread
from time import perf_counter, sleep

import numpy as np

from src.common import ROOT
from src.features import request_from


def call(port, payload=None):
    with closing(http.client.HTTPConnection("127.0.0.1", port, timeout=2)) as connection:
        connection.request("GET" if payload is None else "POST",
                           "/health" if payload is None else "/estimate", body=payload)
        response = connection.getresponse()
        return response.status, json.loads(response.read()), response.getheader("X-Service-Ms")


def run_http(name, bundle, events, orders, config, rps, repeats):
    process = subprocess.Popen(
        [sys.executable, "-m", "src.service", "--bundle", str(bundle), "--events", str(events), "--port", "0"],
        cwd=ROOT, stdout=subprocess.PIPE, text=True,
    )
    ready = queue.Queue()
    Thread(target=lambda: ready.put(process.stdout.readline()), daemon=True).start()
    rows, memory = [], []
    try:
        port = int(ready.get(timeout=15))
        payloads = [json.dumps(request_from(row)).encode() for row in orders[:512]]
        for repeat in range(repeats):
            for payload in payloads[:config["benchmark"]["warmup"]]:
                status, _, _ = call(port, payload)
                if status != 200:
                    raise RuntimeError(f"warmup HTTP {status}")
            with ThreadPoolExecutor(max_workers=16) as pool:
                start = perf_counter()

                def timed(index, planned):
                    begin = perf_counter()
                    try:
                        status, body, service_ms = call(port, payloads[index % len(payloads)])
                    except (OSError, ValueError, http.client.HTTPException):
                        status, body, service_ms = 0, {}, None
                    end = perf_counter()
                    return {"variant": name, "target_rps": rps, "repeat": repeat, "request": index,
                            "status": status, "degraded": body.get("degraded", False),
                            "client_ms": (end - begin) * 1000, "scheduled_ms": (end - planned) * 1000,
                            "service_ms": float(service_ms) if service_ms else None,
                            "finish_s": end - start}

                tasks = []
                for index in range(config["benchmark"]["seconds"] * rps):
                    planned = start + index / rps
                    sleep(max(0, planned - perf_counter()))
                    tasks.append(pool.submit(timed, index, planned))
                rows.extend(task.result() for task in tasks)
            memory.append(call(port)[1]["rss_bytes"])
    finally:
        process.terminate()
        try:
            process.wait(timeout=5)
        except subprocess.TimeoutExpired:
            process.kill()
            process.wait()
        process.stdout.close()
    repeat_duration = sum(
        max(config["benchmark"]["seconds"], max(row["finish_s"] for row in rows if row["repeat"] == i))
        for i in range(repeats)
    )
    scenario = {"variant": name, "target_rps": rps, "n": len(rows),
                "errors": sum(row["status"] != 200 or row["degraded"] for row in rows),
                "bundle_bytes": bundle.stat().st_size, "rss_bytes_by_repeat": memory,
                "achieved_rps": len(rows) / repeat_duration}
    for key in ("scheduled_ms", "client_ms", "service_ms"):
        values = [row[key] for row in rows if row[key] is not None]
        scenario[f"{key}_p50"] = float(np.quantile(values, .5)) if values else None
        scenario[f"{key}_p95"] = float(np.quantile(values, .95)) if values else None
    return rows, scenario
