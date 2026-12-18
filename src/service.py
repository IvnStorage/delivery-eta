import argparse
import ctypes
import json
import math
import os
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import BoundedSemaphore
from time import perf_counter

import numpy as np

from src.common import ROOT, load_json
from src.features import FeatureStore, NAMES, REQUEST, Unavailable, features
from src.train import predict, stamp


def resident_bytes():
    if os.name == "nt":
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in
                ("peak", "working", "quota_peak_paged", "quota_paged", "quota_peak_nonpaged",
                 "quota_nonpaged", "pagefile", "peak_pagefile")
            ]

        counters = Counters()
        counters.cb = ctypes.sizeof(counters)
        handle = ctypes.c_void_p(-1)
        if not ctypes.windll.psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
            raise OSError("GetProcessMemoryInfo failed")
        return counters.working
    return int(Path("/proc/self/statm").read_text().split()[1]) * os.sysconf("SC_PAGE_SIZE")


def render(bundle, value, uncertainty, reason):
    return {"version": bundle["version"], "eta_hours": value,
            "interval90_hours": [max(1, value - uncertainty), min(168, value + uncertainty)],
            "degraded": reason is not None, "reason": reason}


def point_predict(model, row):
    if "mean" in model:
        return float(predict(model, np.array([row]))[0])
    if "powers" in model:
        value = model["intercept"] + math.fsum(
            weight * math.prod(row[index] for index in columns)
            for weight, columns in zip(model["coef"], model["powers"], strict=True)
        )
        return min(168, max(1, value))
    return model["intercept"]


class Service:
    def __init__(self, bundle, store, timeout_ms):
        body = {key: value for key, value in bundle.items() if key != "version"}
        if (stamp(body) != bundle["version"] or bundle["schema"] != "warehouse-v1"
                or tuple(bundle["feature_names"]) != NAMES):
            raise ValueError("incompatible bundle")
        self.bundle, self.store, self.timeout_ms = bundle, store, timeout_ms

    def estimate(self, request, fault=None):
        if not isinstance(request, dict) or set(request) != set(REQUEST):
            return 422, {"reason": "request_fields"}
        if (any(type(request[key]) is not str or not request[key] for key in ("order_id", "user_id", "warehouse"))
                or type(request["rain"]) is not bool
                or type(request["distance_km"]) not in (int, float)
                or not 0 <= request["distance_km"] <= 1000
                or any(type(request[key]) is not int for key in ("event_at", "ingested_at", "decision_at"))):
            return 422, {"reason": "invalid_value"}
        bundle = self.bundle
        try:
            row = features(request, self.store, self.timeout_ms, fault)
        except ValueError as error:
            return 422, {"reason": str(error)}
        except Unavailable as error:
            return 200, render(bundle, bundle["fallback"], bundle["fallback_radius"], str(error))
        value = point_predict(bundle["model"], row)
        return 200, render(bundle, value, bundle["radius"], None)

    def handle(self, payload, fault=None):
        try:
            request = json.loads(payload)
        except (ValueError, UnicodeError):
            return 400, b'{"reason":"invalid_json"}'
        status, response = self.estimate(request, fault)
        return status, json.dumps(response, separators=(",", ":"), allow_nan=False).encode()


def http_server(address, service, workers):
    slots = BoundedSemaphore(workers)

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_):
            pass

        def do_GET(self):
            if self.path != "/health":
                self.respond(404, b"{}")
                return
            body = json.dumps({"version": service.bundle["version"], "rss_bytes": resident_bytes()})
            self.respond(200, body.encode())

        def respond(self, status, body, elapsed=None):
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            if elapsed is not None:
                self.send_header("X-Service-Ms", str(elapsed))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            started = perf_counter()
            if self.path != "/estimate":
                self.respond(404, b"{}")
                return
            if not slots.acquire(blocking=False):
                self.respond(503, b'{"reason":"busy"}')
                return
            try:
                length = self.headers.get("Content-Length", "")
                if not length.isascii() or not length.isdigit() or len(length) > 5 or int(length) > 4096:
                    self.respond(400, b'{"reason":"invalid_length"}')
                    return
                self.connection.settimeout(1)
                try:
                    status, payload = service.handle(self.rfile.read(int(length)))
                    self.respond(status, payload, (perf_counter() - started) * 1000)
                except (TimeoutError, ConnectionError):
                    return
            finally:
                slots.release()

    return ThreadingHTTPServer(address, Handler)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bundle", type=Path, default=ROOT / "artifacts/optimized.json")
    parser.add_argument("--events", type=Path, default=ROOT / "data/generated/warehouse.json")
    parser.add_argument("--port", type=int, default=8000)
    args = parser.parse_args()
    config = load_json(ROOT / "config.json")["service"]
    service = Service(load_json(args.bundle), FeatureStore(load_json(args.events)), config["timeout_ms"])
    with http_server(("127.0.0.1", args.port), service, config["workers"]) as server:
        print(server.server_port, flush=True)
        server.serve_forever()


if __name__ == "__main__":
    main()
