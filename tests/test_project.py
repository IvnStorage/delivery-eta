import json
import tempfile
import unittest
from pathlib import Path
from threading import Thread

from data.generate import generate
from src.common import DAY, HOUR, ROOT, digest, load_json
from src.benchmark import call
from src.features import FeatureStore, features, request_from
from src.monitor import mature_cohorts
from src.replay import Rollout, bucket
from src.service import Service, http_server
from src.train import bundle, fit, optimize, pairs, predict

CONFIG = load_json(ROOT / "config.json")
ORDER = {"order_id": "o1", "user_id": "u1", "warehouse": "w1", "distance_km": 100,
         "event_at": 95, "ingested_at": 96, "decision_at": 100, "rain": False}


def event(occurred, received, load):
    return {"warehouse": "w1", "event_at": occurred, "ingested_at": received, "load": load}


class ProjectTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        source = cls.source = tempfile.TemporaryDirectory()
        cls.addClassCleanup(source.cleanup)
        cls.workspace = Path(source.name)
        cls.orders, events = generate(CONFIG, cls.workspace)
        cls.store = FeatureStore(events)
        cls.train = pairs(cls.orders, CONFIG, "train", cls.store)
        cls.cal = pairs(cls.orders, CONFIG, "calibration", cls.store)
        cls.packs = {}
        for kind in ("median", "linear"):
            cls.packs[kind] = bundle(fit(kind, *cls.train[:2]), cls.cal, CONFIG, 30, 8, "data", "code", kind)

    def test_late_event_and_exact_boundary(self):
        old = [event(10, 11, .3)]
        late = [event(90, 101, .9), event(80, 100, .8), event(100, 99, .7)]
        original = features(ORDER, FeatureStore(old))
        revised = features(ORDER, FeatureStore(old + late))
        self.assertEqual(original, revised)
        self.assertEqual(revised, (100, .3, False))
        point = Service(self.packs["linear"], FeatureStore(old), 1).estimate(ORDER)
        same = Service(self.packs["linear"], FeatureStore(old + late), 1).estimate(ORDER)
        self.assertEqual(point, same)
        self.assertEqual(features({**ORDER, "decision_at": 102}, FeatureStore(old + late))[1], .7)

    def test_labels_and_hashes(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            generate(CONFIG, path)
            self.assertEqual(digest(path / "orders.json"), digest(self.workspace / "orders.json"))
            self.assertEqual(digest(path / "warehouse.json"), digest(self.workspace / "warehouse.json"))
        for name, (_, _, snapshot) in CONFIG["periods"].items():
            _, _, records, report = pairs(self.orders, CONFIG, name, self.store)
            self.assertTrue(all(row["label_ready_at"] <= snapshot * DAY for row in records))
            self.assertEqual(len(records) + report["immature_excluded"], report["orders_in_period"])
        self.assertGreater(self.train[3]["immature_excluded"], 0)
        row = self.orders[0]
        expected = 12 + .04 * row["distance_km"] + 18 * row["hidden_load"] + 6 * row["rain"] + row["hidden_noise"]
        self.assertAlmostEqual(row["delivery_hours"], min(168, max(1, expected)))

    def test_service_input_and_fallback(self):
        service = Service(self.packs["linear"], FeatureStore([event(10, 11, .3)]), 1)
        status, good = service.estimate(ORDER)
        self.assertEqual(status, 200)
        self.assertEqual(good, service.estimate(dict(reversed(list(ORDER.items()))))[1])
        self.assertEqual(service.estimate({key: value for key, value in ORDER.items() if key != "rain"})[0], 422)
        self.assertEqual(service.estimate({**ORDER, "ingested_at": 100})[0], 422)
        self.assertEqual(service.estimate({**ORDER, "distance_km": float("nan")})[0], 422)
        for request, fault, code in [
            ({**ORDER, "warehouse": "missing"}, None, "unknown_warehouse"),
            (ORDER, "timeout", "feature_timeout"), (ORDER, "schema", "feature_schema_mismatch"),
        ]:
            status, failed = service.estimate(request, fault)
            self.assertEqual((status, failed["degraded"], failed["reason"], failed["eta_hours"]), (200, True, code, 30))
        self.assertEqual(service.handle(b"{")[0], 400)

    def test_parity_and_http(self):
        original = self.packs["linear"]
        optimized = Service(optimize(original), self.store, 20)
        row = self.cal[2][4]
        request = request_from(row)
        p = predict(original["model"], self.cal[0][4:5])[0]
        with http_server(("127.0.0.1", 0), optimized, 4) as server:
            worker = Thread(target=server.serve_forever)
            worker.start()
            try:
                status, response, _ = call(server.server_port, json.dumps(request).encode())
                self.assertEqual(status, 200)
                self.assertEqual(response["version"], optimized.bundle["version"])
                self.assertAlmostEqual(response["eta_hours"], p, places=10)
            finally:
                server.shutdown()
                worker.join()

    def test_rollback_restores_entire_bundle_and_budget(self):
        old = Service(self.packs["median"], self.store, 20)
        new = Service(optimize(self.packs["linear"]), self.store, 20)
        user = next(f"u{i}" for i in range(100) if bucket(f"u{i}") < 25)
        for errors, p95, reason in [(2, 10, "rollback_errors"), (0, 101, "rollback_latency")]:
            control = Rollout(old, new, CONFIG)
            self.assertIs(control.route(user), old)
            self.assertEqual(control.observe(59, 0, 5), "insufficient_volume")
            self.assertEqual(control.observe(80, 0, 5), "start_canary")
            self.assertIs(control.route(user), new)
            self.assertIs(control.route(user), new)
            self.assertIsNone(control.observe(80, errors, p95))
            self.assertEqual(control.observe(80, errors, p95), reason)
            self.assertIs(control.route(user), old)
            request = request_from(self.cal[2][4])
            self.assertEqual(control.route(user).estimate(request), old.estimate(request))
        with self.assertRaises(ValueError):
            Service({**new.bundle, "schema": "broken"}, self.store, 20)

    def test_cohort_waits_even_when_some_labels_are_ready(self):
        records = [{"prediction_at": 1, "label_ready_at": 2, "eta_hours": 1, "delivery_hours": 1,
                    "radius": 1},
                   {"prediction_at": 7 * DAY - 1, "label_ready_at": 14 * DAY - 1, "eta_hours": 2,
                    "delivery_hours": 3, "radius": 1}]
        partial = mature_cohorts(records, 7 * DAY)[0]
        self.assertEqual(partial["ready_fraction"], .5)
        self.assertIsNone(partial["mae_hours"])
        early = mature_cohorts(records, 3)[0]
        self.assertEqual((early["n_predictions"], early["ready_fraction"], early["mae_hours"]), (1, 1, None))
        closed = mature_cohorts(records, 14 * DAY + HOUR)[0]
        self.assertEqual(partial.keys(), closed.keys())
        self.assertEqual(closed["mae_hours"], .5)
        self.assertEqual(closed["coverage"], 1)
