"""Fairness модели по полу (sex).

Считает на current (тест без дрифта):
  - метрики качества по группам male / female (fairlearn.MetricFrame);
  - метрики справедливости:
      * разницы считаются как female - male;
      * demographic parity difference — разница долей отказов между группами;
      * disparate impact (правило 4/5) — одобрения female / male, норма >= 0.8;
      * equal opportunity difference — разница TPR (насколько одинаково ловим плохих);
      * FPR difference — разница долей хороших клиентов, которым ошибочно отказали;
      * equalized odds difference — максимум из разниц TPR и FPR;
  - 95% бутстрэп-интервалы для разниц;
и те же метрики справедливости для сценариев дрифта.
Результаты: reports/fairness_by_sex.csv, reports/fairness_scenarios.csv.
"""
import numpy as np
import pandas as pd
from fairlearn.metrics import (
    MetricFrame,
    equalized_odds_difference,
    false_positive_rate,
    selection_rate,
    true_positive_rate,
)
from sklearn.metrics import accuracy_score, f1_score, precision_score

from model_utils import DATA_DIR, RANDOM_STATE, ROOT, TARGET

REPORTS_DIR = ROOT / "reports"
DRIFT_DIR = DATA_DIR / "drift"
SCENARIOS = ["no_drift", "age_shift", "target_shift", "both"]
SENSITIVE = "sex"
N_BOOTSTRAP = 1000
DI_THRESHOLD = 0.8


def load_scenario(name: str) -> pd.DataFrame:
    path = DATA_DIR / "current.csv" if name == "no_drift" else DRIFT_DIR / f"{name}.csv"
    return pd.read_csv(path)


def group_metrics(df: pd.DataFrame) -> pd.DataFrame:
    metrics = {
        "count": lambda y, p: len(y),
        "bad_rate_true": lambda y, p: np.mean(y),
        "reject_rate": selection_rate,
        "TPR": true_positive_rate,
        "FPR": false_positive_rate,
        "precision": lambda y, p: precision_score(y, p, zero_division=0),
        "F1": lambda y, p: f1_score(y, p, zero_division=0),
        "accuracy": accuracy_score,
    }
    mf = MetricFrame(metrics=metrics, y_true=df[TARGET], y_pred=df["prediction"],
                     sensitive_features=df[SENSITIVE])
    return mf.by_group


def fairness_metrics(df: pd.DataFrame) -> dict:
    y, p, s = df[TARGET], df["prediction"], df[SENSITIVE]
    g = group_metrics(df)
    approval = 1 - g["reject_rate"]
    return {
        "DP_diff (reject_rate)": g.loc["female", "reject_rate"] - g.loc["male", "reject_rate"],
        "disparate_impact": approval["female"] / approval["male"],
        "EO_diff (TPR)": g.loc["female", "TPR"] - g.loc["male", "TPR"],
        "FPR_diff": g.loc["female", "FPR"] - g.loc["male", "FPR"],
        "F1_diff": g.loc["female", "F1"] - g.loc["male", "F1"],
        "equalized_odds_diff |abs|": equalized_odds_difference(y, p, sensitive_features=s),
    }


def bootstrap_ci(df: pd.DataFrame, n: int = N_BOOTSTRAP) -> pd.DataFrame:
    rng = np.random.default_rng(RANDOM_STATE)
    groups = [g for _, g in df.groupby(SENSITIVE)]
    samples = []
    for _ in range(n):
        sample = pd.concat([g.sample(len(g), replace=True, random_state=rng.integers(1 << 31)) for g in groups])
        samples.append(fairness_metrics(sample))
    samples = pd.DataFrame(samples)
    return pd.DataFrame({"ci_low": samples.quantile(0.025), "ci_high": samples.quantile(0.975)})


def main() -> None:
    current = load_scenario("no_drift")

    by_group = group_metrics(current)
    print("Метрики по группам (current, без дрифта):\n")
    print(by_group.T.to_string(float_format=lambda v: f"{v:.3f}"))

    fairness = pd.Series(fairness_metrics(current), name="value").to_frame().join(bootstrap_ci(current))
    print(f"\nМетрики справедливости с 95% бутстрэп-интервалом ({N_BOOTSTRAP} повторов):\n")
    print(fairness.to_string(float_format=lambda v: f"{v:.3f}"))

    di = fairness.loc["disparate_impact", "value"]
    verdict = "OK" if di >= DI_THRESHOLD else "НАРУШЕНО"
    print(f"\nПравило 4/5 (disparate impact >= {DI_THRESHOLD}): {di:.3f} -> {verdict}")

    scenarios = pd.DataFrame({name: fairness_metrics(load_scenario(name)) for name in SCENARIOS}).T
    print("\nМетрики справедливости по сценариям дрифта:\n")
    print(scenarios.to_string(float_format=lambda v: f"{v:.3f}"))

    REPORTS_DIR.mkdir(exist_ok=True)
    by_group.to_csv(REPORTS_DIR / "fairness_by_sex.csv")
    scenarios.to_csv(REPORTS_DIR / "fairness_scenarios.csv")
    print(f"\nСохранено: {REPORTS_DIR / 'fairness_by_sex.csv'}, {REPORTS_DIR / 'fairness_scenarios.csv'}")


if __name__ == "__main__":
    main()
