import csv
import statistics

from src.common import load_json


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(map(str, values)) + " |"

    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def write_summary(path):
    quality = load_json(path / "quality.json")
    performance = load_json(path / "performance.json")
    update = load_json(path / "update.json")
    with (path / "windows.csv").open(newline="", encoding="utf-8") as file:
        windows = list(csv.DictReader(file))
    with (path / "cohorts.csv").open(newline="", encoding="utf-8") as file:
        cohorts = list(csv.DictReader(file))
    model_rows = [
        (name, f"{quality['selection_mae'][name]:.3f}", metrics["n"],
         f"{metrics['mae_hours']:.3f}", f"{metrics['mean_underestimate_hours']:.3f}",
         metrics["underestimated"], f"{metrics['coverage']:.2%}", f"{metrics['mean_width_hours']:.3f}")
        for name, metrics in quality["test"].items()
    ]
    http_rows = [
        (name, item["n"], f"{item['achieved_rps']:.1f}", item["errors"],
         f"{item['scheduled_ms_p50']:.2f}", f"{item['scheduled_ms_p95']:.2f}",
         f"{item['service_ms_p95']:.3f}" if item["service_ms_p95"] is not None else "", item["bundle_bytes"],
         f"{statistics.median(item['rss_bytes_by_repeat']) / 2**20:.2f}")
        for name, item in performance["http"].items()
    ]
    update_rows = [(name, metrics["n"], f"{metrics['mae_hours']:.3f}",
                    f"{metrics['coverage']:.2%}", f"{metrics['mean_width_hours']:.3f}",
                    f"{metrics['mean_underestimate_hours']:.3f}")
                   for name, metrics in (("reference", update["reference"]), ("refresh", update["candidate"]))]
    distribution = quality["bootstrap"]
    text = [
        "# Результаты эксперимента",
        "## Офлайн",
        table(["Модель", "MAE val, ч", "Тест, n", "MAE тест, ч", "Недооценка, ч на заказ",
               "Недооценено", "Покрытие", "Ширина, ч"], model_rows),
        f"Выбрана {quality['chosen']}. Выигрыш {distribution['gain_hours']:.3f} ч. "
        f"Парный 95% интервал от {distribution['low']:.3f} до {distribution['high']:.3f} ч.",
        "## HTTP и прогноз",
        table(["Версия", "Запросов", "Запросов/с", "Ошибок", "HTTP p50, мс", "HTTP p95, мс",
               "Обработчик p95, мс", "Артефакт, байт", "RSS, МиБ"], http_rows),
        table(["Версия", "Модель p50, мкс", "Модель p95, мкс"],
              [(key, f"{value['p50']:.2f}", f"{value['p95']:.2f}")
               for key, value in performance["model_microseconds"].items()]),
        f"Максимальная разница прогнозов {quality['parity_max_error']:.3g} ч.",
        "## Инцидент",
        table(["Окно", "Режим", "Запросов", "Ошибок", "Сбой формата", "PSI", "Действие"],
              [(row["window"], row["phase"], row["n"], row["errors"], row["feature_schema_errors"],
                f"{float(row['distance_psi']):.3f}", row["action"]) for row in windows[:5]]),
        table(["Когорта, день", "Снимок, с", "Прогнозов", "Зрелых", "Доля зрелых", "MAE, ч"],
              [(row["cohort_day"], row["snapshot_seconds"], row["n_predictions"], row["ready"],
                f"{float(row['ready_fraction']):.2%}", f"{float(row['mae_hours']):.3f}" if row["mae_hours"] else "")
               for row in cohorts]),
        "## Обновление",
        table(["Версия", "Тест, n", "MAE, ч", "Покрытие", "Ширина, ч", "Недооценка, ч"], update_rows),
        f"Допуск в тень: `{str(update['admitted_to_shadow']).lower()}`.",
    ]
    (path / "summary.md").write_text("\n\n".join(text) + "\n", encoding="utf-8")
