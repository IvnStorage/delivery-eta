from bisect import bisect_left
from collections import defaultdict
from operator import itemgetter
from threading import Event

NAMES = ("distance_km", "warehouse_load", "rain")
REQUEST = ("order_id", "user_id", "event_at", "ingested_at", "decision_at",
           "warehouse", "distance_km", "rain")


def request_from(order):
    return {key: order[key] for key in REQUEST}


class Unavailable(Exception):
    pass


class FeatureStore:
    def __init__(self, events):
        groups = defaultdict(list)
        for event in events:
            groups[event["warehouse"]].append(event)
        self.index = {}
        for warehouse, history in groups.items():
            by_arrival = sorted(history, key=lambda e: max(e["event_at"], e["ingested_at"]))
            times, loads = [], []
            latest = None
            for event in by_arrival:
                if latest is None or event["event_at"] >= latest["event_at"]:
                    latest = event
                times.append(max(event["event_at"], event["ingested_at"]))
                loads.append(latest["load"])
            self.index[warehouse] = times, loads

    def get(self, warehouse, at, timeout_ms, fault=None):
        if fault == "timeout":
            Event().wait(timeout_ms / 1000)
            raise Unavailable("feature_timeout")
        if fault == "schema":
            raise Unavailable("feature_schema_mismatch")
        if warehouse not in self.index:
            raise Unavailable("unknown_warehouse")
        times, loads = self.index[warehouse]
        position = bisect_left(times, at) - 1
        if position < 0:
            raise Unavailable("missing_warehouse_history")
        return loads[position]


def features(request, store, timeout_ms=20, fault=None):
    if max(request["event_at"], request["ingested_at"]) >= request["decision_at"]:
        raise ValueError("order_not_available_at_decision")
    values = {**request, "warehouse_load": store.get(request["warehouse"], request["decision_at"],
                                                    timeout_ms, fault)}
    return itemgetter(*NAMES)(values)
