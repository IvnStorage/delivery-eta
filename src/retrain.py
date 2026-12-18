import numpy as np

from src.evaluate import score
from src.train import bundle, fit, optimize, predict, radius


def refresh(original, train, incoming, calibration, config, data_sha, code):
    x = np.concatenate([train[0], incoming[0]])
    y = np.concatenate([train[1], incoming[1]])
    fallback_model = fit("median", x, y)
    nominal = config["validation"]["target_coverage"]
    model = fit(original["model"]["kind"], x, y)
    return optimize(bundle(model, calibration, config, fallback_model["intercept"],
                           radius(fallback_model, calibration, nominal), data_sha, code, "refresh"))


def admission(check, original, updated, performance, config):
    x, y = check[:2]
    current = score(y, predict(original["model"], x), original["radius"])
    candidate = score(y, predict(updated["model"], x), updated["radius"])
    rule = config["update"]
    low, high = rule["coverage_range"]
    checks = {
        "mae": candidate["mae_hours"] <= current["mae_hours"] + rule["mae_tolerance_hours"],
        "coverage": low <= candidate["coverage"] <= high,
        "width": candidate["mean_width_hours"] <= rule["max_width_hours"],
        "underestimate": candidate["mean_underestimate_hours"] <= rule["max_underestimate_hours"],
        "http": performance["errors"] == 0 and performance["scheduled_ms_p95"] is not None
                and performance["scheduled_ms_p95"] <= config["service"]["budget_p95_ms"],
    }
    return {"reference": current, "candidate": candidate, "checks": checks,
            "admitted_to_shadow": all(checks.values()), "version": updated["version"]}
