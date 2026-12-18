import platform
import sys
from hashlib import sha256
from time import perf_counter_ns

import numpy as np

from data.generate import generate
from src.benchmark import run_http
from src.common import ROOT, code_version, digest, load_json, write_csv, write_json
from src.evaluate import compare, score
from src.features import FeatureStore
from src.replay import replay, save_replay
from src.retrain import admission, refresh
from src.service import Service, point_predict
from src.summarize import write_summary
from src.train import bundle, fit, optimize, pairs, predict, radius


def model_benchmark(reference, optimized, x):
    rows = []
    for name, pack in (("reference", reference), ("optimized", optimized)):
        model = pack["model"]
        for repeat in range(3):
            for row in x[:20]:
                point_predict(model, row)
            for index, row in enumerate(x[:200]):
                begin = perf_counter_ns()
                point_predict(model, row)
                rows.append({"variant": name, "repeat": repeat, "index": index,
                             "model_us": (perf_counter_ns() - begin) / 1000})
    summary = {}
    for name in ("reference", "optimized"):
        durations = [row["model_us"] for row in rows if row["variant"] == name]
        summary[name] = {key: float(np.quantile(durations, q)) for key, q in (("p50", .5), ("p95", .95))}
    return rows, summary


def main():
    config = load_json(ROOT / "config.json")
    generated, artifacts, reports = ROOT / "data/generated", ROOT / "artifacts", ROOT / "reports"
    orders, events = generate(config, generated)
    store = FeatureStore(events)
    data = {part: pairs(orders, config, part, store) for part in config["periods"]}
    train, selection, calibration, test = (data[key] for key in ("train", "selection", "calibration", "test"))
    version = code_version()
    data_hashes = {path.name: digest(path) for path in sorted(generated.glob("*.json"))}
    fingerprint = sha256("".join(data_hashes.values()).encode()).hexdigest()
    nominal = config["validation"]["target_coverage"]
    models = {kind: fit(kind, *train[:2]) for kind in ("median", "linear", "quadratic")}
    constant = models["median"]
    errors = {kind: float(np.abs(selection[1] - predict(model, selection[0])).mean())
              for kind, model in models.items()}
    chosen = ("quadratic" if errors["linear"] - errors["quadratic"]
              >= config["validation"]["nonlinear_min_gain_hours"] else "linear")
    packs = {name: bundle(model, calibration, config, constant["intercept"],
                          radius(constant, calibration, nominal), fingerprint, version, name)
             for name, model in models.items()}
    optimized = optimize(packs[chosen])
    updated = refresh(packs[chosen], train, data["replay_train"], data["replay_calibration"],
                      config, fingerprint, version)
    variants = {"incumbent": packs["median"], "reference": packs[chosen],
                "optimized": optimized, "refresh": updated}
    for name, pack in variants.items():
        write_json(artifacts / f"{name}.json", pack)

    metrics, slices, interval = compare(test, packs, chosen, config)
    point_delta = float(np.max(np.abs(predict(optimized["model"], test[0])
                                     - predict(packs[chosen]["model"], test[0]))))
    service_points = np.array([point_predict(optimized["model"], row) for row in test[0]])
    serve_error = float(np.max(np.abs(service_points - predict(packs[chosen]["model"], test[0]))))
    write_json(reports / "quality.json", {"chosen": chosen, "selection_mae": errors, "test": metrics,
                                          "bootstrap": interval, "optimization_delta_hours": point_delta,
                                          "optimized_test": score(test[1], service_points, optimized["radius"]),
                                          "parity_max_error": serve_error})
    write_csv(reports / "slices.csv", slices)

    loads = config["benchmark"]
    samples, perf = [], {}
    for name, label, rps, repeats, stream in [
        ("reference", "reference", loads["rps"], loads["repeats"], test[2]),
        ("optimized", "optimized", loads["rps"], loads["repeats"], test[2]),
        ("optimized", "probe", loads["probe_rps"], 1, test[2]),
        ("refresh", "refresh", loads["rps"], 1, data["update_test"][2]),
    ]:
        rows, summary = run_http(label, artifacts / f"{name}.json", generated / "warehouse.json",
                                 stream, config, rps, repeats)
        samples.extend(rows)
        perf[label] = summary
    model_rows, model_perf = model_benchmark(packs[chosen], optimized, test[0])
    write_csv(reports / "latency.csv", samples)
    write_csv(reports / "model_latency.csv", model_rows)
    budget = config["service"]["budget_p95_ms"]
    perf_pass = {name: item["errors"] == 0 and item["scheduled_ms_p95"] <= budget
                 for name, item in perf.items()}
    use_fused = (perf_pass["optimized"] and serve_error < 1e-9
                 and perf["optimized"]["bundle_bytes"] < perf["reference"]["bundle_bytes"])
    write_json(reports / "performance.json", {"machine": platform.platform(),
                                              "cpu": platform.processor(), "http": perf,
                                              "model_microseconds": model_perf, "gates": perf_pass,
                                              "use_optimized": use_fused})
    candidate = optimized if use_fused else packs[chosen]
    if not perf_pass["optimized" if use_fused else "reference"]:
        raise RuntimeError("The candidate cannot enter shadow because the HTTP budget failed")

    def service(pack):
        return Service(pack, store, config["service"]["timeout_ms"])

    replay_orders = data["replay_train"][2] + data["replay_calibration"][2]
    save_replay(reports, replay(replay_orders, service(packs["median"]),
                                service(candidate), train[0][:, 0], config))

    decision = admission(data["update_test"], candidate, updated, perf["refresh"], config)
    decision["training_rows"] = len(train[1]) + len(data["replay_train"][1])
    decision["calibration_rows"] = len(data["replay_calibration"][1])
    decision["active_after_replay"] = packs["median"]["version"]
    write_json(reports / "update.json", decision)
    write_json(reports / "manifest.json", {
        "seed": config["seed"], "python": sys.version.split()[0], "numpy": np.__version__,
        "code_sha256": version, "config_sha256": digest(ROOT / "config.json"),
        "splits": {name: values[3] for name, values in data.items()},
        "data": data_hashes, "dataset_sha256": fingerprint,
        "artifacts": {path.name: digest(path) for path in sorted(artifacts.glob("*.json"))},
    })
    write_summary(reports)
    print(f"Completed: {chosen}, test MAE {metrics[chosen]['mae_hours']:.3f} h, "
          f"HTTP p95 {perf['optimized']['scheduled_ms_p95']:.2f} ms, "
          f"update {'admitted to shadow' if decision['admitted_to_shadow'] else 'rejected'}")


if __name__ == "__main__":
    main()
