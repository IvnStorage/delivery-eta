import numpy as np

from src.common import DAY
from src.train import predict


def score(y, p, radius):
    errors = y - p
    lower, upper = np.maximum(1, p - radius), np.minimum(168, p + radius)
    return {"n": len(y), "mae_hours": float(np.abs(errors).mean()),
            "mean_underestimate_hours": float(np.maximum(errors, 0).mean()),
            "underestimated": int((errors > 0).sum()),
            "coverage": float(((lower <= y) & (y <= upper)).mean()),
            "mean_width_hours": float((upper - lower).mean())}


def compare(data, models, candidate_name, config):
    x, y, orders = data[:3]
    predictions = {name: predict(bundle["model"], x) for name, bundle in models.items()}
    metrics = {name: score(y, predictions[name], bundle["radius"]) for name, bundle in models.items()}
    candidate = predictions[candidate_name]
    thresholds = config["slices"]
    slices = {"long_route": x[:, 0] >= thresholds["long_route_km"],
              "rain": x[:, 2] == 1, "high_load": x[:, 1] >= thresholds["high_load"]}
    sliced = [{"slice": key, "model": name, **score(y[mask], predictions[name][mask], models[name]["radius"])}
              for key, mask in slices.items() if mask.any() for name in ("median", candidate_name)]
    days = np.array([row["decision_at"] // DAY for row in orders])
    delta = np.abs(y - predictions["median"]) - np.abs(y - candidate)
    sums = np.array([delta[days == d].sum() for d in np.unique(days)])
    counts = np.array([(days == d).sum() for d in np.unique(days)])
    rng = np.random.default_rng(config["seed"])
    indices = rng.integers(len(sums), size=(config["validation"]["bootstrap_draws"], len(sums)))
    low, high = np.quantile(sums[indices].sum(axis=1) / counts[indices].sum(axis=1), [.025, .975])
    return metrics, sliced, {"unit": "UTC day", "blocks": len(sums), "gain_hours": float(delta.mean()),
                             "low": float(low), "high": float(high)}
