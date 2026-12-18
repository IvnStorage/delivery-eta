import hashlib
import json
from collections import Counter
from time import perf_counter

import numpy as np

from src.common import DAY, HOUR, ROOT, load_json, write_csv, write_json
from src.features import FeatureStore, request_from
from src.monitor import histogram, mature_cohorts, psi
from src.service import Service
from src.train import pairs


def bucket(user_id):
    return int.from_bytes(hashlib.sha256(user_id.encode()).digest()[:8], "big") % 100


class Rollout:
    def __init__(self, incumbent, candidate, config):
        self.incumbent, self.candidate = incumbent, candidate
        self.rule = config["release"]
        self.budget = config["service"]["budget_p95_ms"]
        self.mode = "shadow"
        self.bad_errors = self.bad_latency = 0

    def route(self, user_id):
        if self.mode == "canary" and bucket(user_id) < self.rule["canary_percent"]:
            return self.candidate
        return self.incumbent

    def observe(self, n, errors, p95):
        if self.mode == "rollback":
            return None
        if n < self.rule["min_orders"]:
            self.bad_errors = self.bad_latency = 0
            return "insufficient_volume"
        if self.mode == "shadow":
            if errors == 0 and p95 <= self.budget:
                self.mode = "canary"
                return "start_canary"
            return "hold_shadow"
        self.bad_errors = self.bad_errors + 1 if errors / n > self.rule["error_limit"] else 0
        self.bad_latency = self.bad_latency + 1 if p95 > self.budget else 0
        if max(self.bad_errors, self.bad_latency) >= self.rule["consecutive_windows"]:
            self.mode = "rollback"
            return "rollback_errors" if self.bad_errors >= self.rule["consecutive_windows"] else "rollback_latency"
        return None


def replay(orders, incumbent, candidate, distances, config):
    rollout = Rollout(incumbent, candidate, config)
    width = config["release"]["window_orders"]
    baseline = histogram(distances)
    predictions, windows, journal = [], [], []
    for start in range(0, len(orders), width):
        window, phase = start // width, rollout.mode
        batch = orders[start:start + width]
        rows, diagnostic, reasons = [], [], Counter()
        for order in batch:
            request = request_from(order)
            payload = json.dumps(request).encode()
            selected = rollout.route(order["user_id"])
            fault = "schema" if window in (2, 3) and selected is candidate else None
            begun = perf_counter()
            status, body = selected.handle(payload, fault)
            elapsed = (perf_counter() - begun) * 1000
            response = json.loads(body)
            error = status != 200 or response["degraded"]
            rows.append((error, elapsed))
            if error:
                reasons[response["reason"]] += 1
            if phase == "shadow":
                shadow_started = perf_counter()
                shadow_status, shadow_body = candidate.handle(payload)
                shadow_ms = (perf_counter() - shadow_started) * 1000
                diagnostic.append((shadow_status != 200 or json.loads(shadow_body)["degraded"], shadow_ms))
            predictions.append({"order_id": order["order_id"], "window": window,
                                "prediction_at": order["decision_at"], "version": response["version"],
                                "phase": phase, "reason": response["reason"], "ms": elapsed,
                                "eta_hours": response["eta_hours"], "delivery_hours": order["delivery_hours"],
                                "label_ready_at": order["label_ready_at"],
                                "radius": selected.bundle["fallback_radius"] if error else selected.bundle["radius"]})
        errors = sum(error for error, _ in rows)
        p95 = float(np.quantile([ms for _, ms in rows], .95))
        drift = psi(baseline, [row["distance_km"] for row in batch])
        signal_rows = diagnostic or rows
        action = rollout.observe(len(signal_rows), sum(error for error, _ in signal_rows),
                                 float(np.quantile([ms for _, ms in signal_rows], .95)))
        result = {"window": window, "phase": phase, "n": len(rows), "errors": errors,
                  "shadow_errors": sum(error for error, _ in diagnostic) if diagnostic else None,
                  "feature_schema_errors": reasons["feature_schema_mismatch"],
                  "feature_timeouts": reasons["feature_timeout"],
                  "missing_features": sum(reasons[name] for name in
                                          ("feature_schema_mismatch", "feature_timeout", "unknown_warehouse",
                                           "missing_warehouse_history")),
                  "p95_ms": p95, "distance_psi": drift, "drift_alarm": drift > rollout.rule["psi_limit"],
                  "start_at": batch[0]["decision_at"], "end_at": batch[-1]["decision_at"],
                  "action": action}
        windows.append(result)
        if action or window == 0 or phase == "rollback" and windows[-2]["phase"] != phase:
            journal.append({**result, "active_after": rollout.mode,
                            "incumbent_version": incumbent.bundle["version"],
                            "candidate_version": candidate.bundle["version"]})
    snapshots = [74 * DAY, 84 * DAY + HOUR, 91 * DAY + HOUR]
    delayed = [row for snapshot in snapshots for row in mature_cohorts(predictions, snapshot)]
    return predictions, windows, journal, delayed


def save_replay(destination, results):
    predictions, windows, journal, cohorts = results
    write_csv(destination / "predictions.csv", predictions)
    write_csv(destination / "windows.csv", windows)
    write_json(destination / "release.json", journal)
    write_csv(destination / "cohorts.csv", cohorts)


def main():
    config = load_json(ROOT / "config.json")
    reports = ROOT / "reports"
    artifacts = ROOT / "artifacts"
    events = ROOT / "data/generated"
    store = FeatureStore(load_json(events / "warehouse.json"))
    orders = load_json(events / "orders.json")
    chosen = "optimized" if load_json(reports / "performance.json")["use_optimized"] else "reference"
    incumbent, candidate = [
        Service(load_json(artifacts / f"{name}.json"), store, config["service"]["timeout_ms"])
        for name in ("incumbent", chosen)
    ]
    replay_orders = [order for order in orders if order["period"].startswith("replay_")]
    train = pairs(orders, config, "train", store)
    results = replay(replay_orders, incumbent, candidate, train[0][:, 0], config)
    save_replay(reports, results)
    print(json.dumps(results[2], indent=2))


if __name__ == "__main__":
    main()
