import numpy as np

from src.common import DAY, HOUR, ROOT, load_json, write_json


def generate(config, output):
    rng = np.random.default_rng(config["seed"])
    warehouses = config["warehouses"]
    periods = config["periods"]
    total_hours = max(end for _, end, _ in periods.values()) * 24
    step = config["warehouse_observation_seconds"]
    events, actual_loads = [], {}
    for event_at in range(-step, total_hours * HOUR, step):
        for warehouse in warehouses:
            load = float(rng.uniform(*config["warehouse_load_range"]))
            delay = (int(rng.integers(1, config["max_ingest_seconds"] + 1))
                     if rng.random() < config["late_observation_probability"] else 0)
            actual_loads[warehouse, event_at] = load
            events.append({"warehouse": warehouse, "event_at": event_at,
                           "ingested_at": event_at + delay, "load": load})
    orders = []
    for period, (first, last, _) in periods.items():
        for day in range(first, last):
            offsets = sorted(rng.integers(1, DAY, size=config["orders_per_day"]).tolist())
            for offset in offsets:
                decision_at = day * DAY + offset
                warehouse = str(rng.choice(warehouses))
                distance_min, distance_max = config["distance_km_range"]
                if period.startswith("replay_") or period == "update_test":
                    distance_min = config["replay_distance_min_km"]
                distance = round(float(rng.uniform(distance_min, distance_max)), 4)
                rain = bool(rng.random() < config["rain_probability"])
                load = actual_loads[warehouse, (decision_at - 1) // step * step]
                noise = float(rng.normal(0, config["noise_sd_hours"]))
                hours = float(np.clip(12 + .04 * distance + 18 * load + 6 * rain + noise, 1, 168))
                label_event_at = decision_at + round(hours * HOUR)
                orders.append({
                    "order_id": f"o{len(orders):06}", "user_id": f"u{int(rng.integers(0, 700)):04}",
                    "period": period, "event_at": decision_at - 2, "ingested_at": decision_at - 1,
                    "decision_at": decision_at, "warehouse": warehouse, "distance_km": distance,
                    "rain": rain, "label_event_at": label_event_at,
                    "label_ready_at": label_event_at + int(rng.integers(0, config["max_ingest_seconds"] + 1)),
                    "delivery_hours": hours, "hidden_load": load, "hidden_noise": noise,
                })
    write_json(output / "orders.json", orders)
    write_json(output / "warehouse.json", events)
    return orders, events


if __name__ == "__main__":
    generate(load_json(ROOT / "config.json"), ROOT / "data/generated")
