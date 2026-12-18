import numpy as np

from src.common import DAY, HOUR
from src.evaluate import score


def histogram(values):
    counts = np.histogram(values, bins=[0, 200, 400, 600, 800, 1000])[0]
    return (counts + .5) / (counts.sum() + .5 * len(counts))


def psi(expected, observed):
    current = histogram(observed)
    return float(((current - expected) * np.log(current / expected)).sum())


def mature_cohorts(rows, snapshot):
    rows = [row for row in rows if row["prediction_at"] <= snapshot]
    output = []
    for start in sorted({row["prediction_at"] // (7 * DAY) * (7 * DAY) for row in rows}):
        group = [row for row in rows if start <= row["prediction_at"] < start + 7 * DAY]
        ready = [row for row in group if row["label_ready_at"] <= snapshot]
        closed = snapshot >= start + 14 * DAY + HOUR
        available = closed and len(ready) == len(group)
        result = {"cohort_day": start // DAY, "snapshot_seconds": snapshot, "n_predictions": len(group),
                  "ready": len(ready), "ready_fraction": len(ready) / len(group), "closed": closed,
                  "mae_hours": None, "mean_underestimate_hours": None, "underestimated": None, "coverage": None,
                  "mean_width_hours": None}
        if available:
            y = np.array([row["delivery_hours"] for row in ready])
            p = np.array([row["eta_hours"] for row in ready])
            result.update(score(y, p, np.array([row["radius"] for row in ready])))
            result.pop("n")
        output.append(result)
    return output
