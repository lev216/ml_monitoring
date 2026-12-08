"""Имитация дрифта на current-выборке.

Берёт data/current.csv и строит три сценария:
  - age_shift (всем клиентам +5 лет к age)
  - target_shift (доля плохих заёмщиков увеличивается с 30% до 60%)
  - both (оба сдвига сразу)
Для каждого пересчитывает предсказания пайплайна и сохраняет data/drift/<сценарий>.csv.
"""
import pandas as pd
from sklearn.metrics import f1_score, roc_auc_score

from model_utils import DATA_DIR, RANDOM_STATE, TARGET, load_pipeline

DRIFT_DIR = DATA_DIR / "drift"
AGE_SHIFT_YEARS = 5
TARGET_BAD_SHARE = 0.6


def shift_age(df: pd.DataFrame, years: int = AGE_SHIFT_YEARS) -> pd.DataFrame:
    out = df.copy()
    out["age"] = out["age"] + years
    return out


def shift_target(df: pd.DataFrame, bad_share: float = TARGET_BAD_SHARE) -> pd.DataFrame:
    """Пересэмплирует выборку так, чтобы доля target=1 стала bad_share."""
    n = len(df)
    n_bad = round(n * bad_share)
    bad = df[df[TARGET] == 1].sample(n_bad, replace=True, random_state=RANDOM_STATE)
    good = df[df[TARGET] == 0].sample(n - n_bad, replace=n - n_bad > (df[TARGET] == 0).sum(),
                                      random_state=RANDOM_STATE)
    return pd.concat([bad, good]).sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)


def evaluate(name: str, df: pd.DataFrame) -> dict:
    return {
        "scenario": name,
        "rows": len(df),
        "bad_share": df[TARGET].mean(),
        "age_mean": df["age"].mean(),
        "pred_bad_share": df["prediction"].mean(),
        "F1": f1_score(df[TARGET], df["prediction"]),
        "ROC-AUC": roc_auc_score(df[TARGET], df["proba"]),
    }


def main() -> None:
    pipeline = load_pipeline()
    current = pd.read_csv(DATA_DIR / "current.csv")

    scenarios = {
        "no_drift": current,
        "age_shift": shift_age(current),
        "target_shift": shift_target(current),
        "both": shift_target(shift_age(current)),
    }

    DRIFT_DIR.mkdir(exist_ok=True)
    rows = []
    for name, df in scenarios.items():
        df = df.copy()
        df["proba"] = pipeline.predict_proba(df)[:, 1]
        df["prediction"] = (df["proba"] >= 0.5).astype(int)
        if name != "no_drift":
            df.to_csv(DRIFT_DIR / f"{name}.csv", index=False)
        rows.append(evaluate(name, df))

    report = pd.DataFrame(rows).set_index("scenario")
    print(report.round(3).to_string())
    print(f"\nСохранено в {DRIFT_DIR}: " + ", ".join(f"{n}.csv" for n in scenarios if n != "no_drift"))


if __name__ == "__main__":
    main()
