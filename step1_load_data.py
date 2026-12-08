"""Загрузка датасета German Credit (credit-g) из OpenML.

Сохраняет данные в data/credit_g.csv, чтобы следующие шаги
(обучение, дрифт, evidently, fairness) работали без повторной загрузки.
"""
import os
from pathlib import Path

import certifi
import pandas as pd

from sklearn.datasets import fetch_openml

os.environ.setdefault("SSL_CERT_FILE", certifi.where())
DATA_DIR = Path(__file__).parent / "data"
DATA_PATH = DATA_DIR / "credit_g.csv"


def load_credit_g() -> pd.DataFrame:
    """колонка target (1 = bad, 0 = good)."""
    bunch = fetch_openml("credit-g", version=1, as_frame=True)
    df = bunch.frame.copy()
    df["target"] = (df.pop("class") == "bad").astype(int)

    df["sex"] = df["personal_status"].astype(str).str.split().str[0]
    return df


def main() -> None:
    df = load_credit_g()
    DATA_DIR.mkdir(exist_ok=True)
    df.to_csv(DATA_PATH, index=False)

    print(f"Сохранено: {DATA_PATH}")
    print(f"Размер: {df.shape[0]} строк, {df.shape[1]} колонок\n")
    print("Пропуски:", int(df.isna().sum().sum()), "\n")
    print("Распределение target (1 = bad):")
    print(df["target"].value_counts(normalize=True).round(3).to_string(), "\n")
    print("Распределение sex:")
    print(df["sex"].value_counts().to_string(), "\n")
    print("age:")
    print(df["age"].describe().round(2).to_string(), "\n")
    print(df.head().to_string())


if __name__ == "__main__":
    main()
