import hashlib
import json
import math
from itertools import combinations_with_replacement

import numpy as np

from src.common import DAY
from src.features import NAMES, features, request_from

BASIS = {
    "linear": [(0,), (1,), (2,)],
    "quadratic": [(0,), (1,), (2,), *combinations_with_replacement(range(3), 2)],
}


def pairs(orders, config, name, store):
    start, end, as_of = config["periods"][name]
    window = [row for row in orders if start * DAY <= row["decision_at"] < end * DAY]
    ready = [row for row in window if row["label_ready_at"] <= as_of * DAY]
    x = np.array([features(request_from(row), store) for row in ready], dtype=float)
    y = np.array([row["delivery_hours"] for row in ready])
    meta = {"start_day": start, "end_day_exclusive": end, "snapshot_day": as_of,
            "n": len(ready), "immature_excluded": len(window) - len(ready),
            "orders_in_period": len(window)}
    return x, y, ready, meta


def fit(kind, x, y):
    if kind == "median":
        return {"kind": kind, "intercept": float(np.median(y))}
    powers = BASIS[kind]
    design = np.column_stack([np.prod(x[:, columns], axis=1) for columns in powers])
    mean = design.mean(axis=0)
    scale = design.std(axis=0)
    scale[scale == 0] = 1
    z = (design - mean) / scale
    params = np.linalg.lstsq(np.column_stack([np.ones(len(z)), z]), y, rcond=None)[0]
    return {"kind": kind, "powers": powers, "mean": mean.tolist(), "scale": scale.tolist(),
            "coef": params[1:].tolist(), "intercept": float(params[0])}


def predict(model, x):
    if model["kind"] == "median":
        return np.full(len(x), model["intercept"])
    design = np.column_stack([np.prod(x[:, columns], axis=1) for columns in model["powers"]])
    if "mean" in model:
        design = (design - model["mean"]) / model["scale"]
    return np.clip(design @ model["coef"] + model["intercept"], 1, 168)


def radius(model, data, nominal):
    x, y = data[:2]
    residuals = np.sort(np.abs(y - predict(model, x)))
    k = min(len(y), math.ceil((len(y) + 1) * nominal))
    return float(residuals[k - 1])


def stamp(payload):
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()[:16]


def bundle(model, data, config, fallback, fallback_radius, dataset_sha, code, name):
    payload = {"name": name, "schema": "warehouse-v1", "feature_names": list(NAMES),
               "data_sha256": dataset_sha, "code_sha256": code, "model": model,
               "radius": radius(model, data, config["validation"]["target_coverage"]),
               "fallback": fallback, "fallback_radius": fallback_radius}
    return {**payload, "version": stamp(payload)}


def optimize(original):
    source = original["model"]
    slopes = np.asarray(source["coef"]) / source["scale"]
    model = {"kind": source["kind"], "powers": source["powers"], "coef": slopes.tolist(),
             "intercept": float(source["intercept"] - slopes @ source["mean"])}
    payload = {**original, "name": original["name"] + "-fused", "model": model}
    payload.pop("version")
    return {**payload, "version": stamp(payload)}
