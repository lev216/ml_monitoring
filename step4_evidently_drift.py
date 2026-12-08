"""Поиск дрифта с помощью evidently.

Сравнивает reference (train) с каждым сценарием current:
  - no_drift (data/current.csv без изменений)
  - age_shift, target_shift, both (data/drift/*.csv)
Для каждого сценария сохраняет HTML-отчёт в reports/drift_<сценарий>.html
и печатает сводку, какие колонки evidently посчитал «уплывшими».
"""
import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

from model_utils import DATA_DIR, ROOT, TARGET, get_features, load_pipeline

REPORTS_DIR = ROOT / "reports"
DRIFT_DIR = DATA_DIR / "drift"
SCENARIOS = ["no_drift", "age_shift", "target_shift", "both"]

KEY_COLUMNS = ["age", TARGET, "prediction", "proba"]


def load_scenario(name: str) -> pd.DataFrame:
    path = DATA_DIR / "current.csv" if name == "no_drift" else DRIFT_DIR / f"{name}.csv"
    return pd.read_csv(path)


def add_predictions(df: pd.DataFrame, pipeline) -> pd.DataFrame:
    out = df.copy()
    out["proba"] = pipeline.predict_proba(out)[:, 1]
    out["prediction"] = (out["proba"] >= 0.5).astype(int)
    return out


def parse_drift(snapshot) -> tuple[dict, pd.DataFrame]:
    """Достаёт из snapshot общую долю уплывших колонок и результаты по каждой колонке."""
    summary, rows = {}, []
    for metric in snapshot.dict()["metrics"]:
        config = metric["config"]
        if config["type"].endswith("DriftedColumnsCount"):
            summary = metric["value"]
        elif config["type"].endswith("ValueDrift"):
            method, threshold, value = config["method"], config["threshold"], metric["value"]
            # p-value: дрифт, если меньше порога; расстояния (Wasserstein, PSI...): если больше
            drifted = value < threshold if "p_value" in method else value >= threshold
            rows.append({"column": config["column"], "method": method, "score": value, "drift": drifted})
    return summary, pd.DataFrame(rows).set_index("column")


def main() -> None:
    pipeline = load_pipeline()
    reference = add_predictions(pd.read_csv(DATA_DIR / "reference.csv"), pipeline)

    features, cat_features = get_features(reference.drop(columns=["prediction", "proba"]))
    num_features = [c for c in features if c not in cat_features]
    definition = DataDefinition(
        numerical_columns=num_features + ["proba"],
        categorical_columns=cat_features + [TARGET, "prediction", "sex"],
    )
    columns = num_features + ["proba"] + cat_features + [TARGET, "prediction", "sex"]
    reference_ds = Dataset.from_pandas(reference[columns], data_definition=definition)

    REPORTS_DIR.mkdir(exist_ok=True)
    summary_rows, details = [], {}
    for name in SCENARIOS:
        current = add_predictions(load_scenario(name), pipeline)
        current_ds = Dataset.from_pandas(current[columns], data_definition=definition)

        snapshot = Report([DataDriftPreset()]).run(current_ds, reference_ds)
        snapshot.save_html(str(REPORTS_DIR / f"drift_{name}.html"))

        summary, per_column = parse_drift(snapshot)
        details[name] = per_column
        drifted = per_column.index[per_column["drift"]].tolist()
        summary_rows.append({
            "scenario": name,
            "drifted": f"{int(summary['count'])}/{len(per_column)}",
            "share": round(summary["share"], 2),
            **{c: "DRIFT" if per_column.loc[c, "drift"] else "-" for c in KEY_COLUMNS},
            "drifted_columns": ", ".join(drifted),
        })

    print("Сводка (reference = train, порог p-value 0.05):\n")
    print(pd.DataFrame(summary_rows).set_index("scenario").to_string())

    print("\nДетали по ключевым колонкам (score = p-value):")
    scores = pd.DataFrame({name: d.loc[KEY_COLUMNS, "score"] for name, d in details.items()})
    methods = details[SCENARIOS[0]].loc[KEY_COLUMNS, "method"]
    print(scores.assign(method=methods).to_string(float_format=lambda v: f"{v:.4f}"))

    print(f"\nHTML-отчёты: {REPORTS_DIR}/drift_<сценарий>.html")


if __name__ == "__main__":
    main()
