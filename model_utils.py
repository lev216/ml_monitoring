"""Общие константы и сборка пайплайна.
"""
from pathlib import Path

import joblib
import pandas as pd
from catboost import CatBoostClassifier
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer

ROOT = Path(__file__).parent
DATA_DIR = ROOT / "data"
MODEL_DIR = ROOT / "models"
MODEL_PATH = MODEL_DIR / "pipeline.joblib"

TARGET = "target"
NON_FEATURES = [TARGET, "sex"]
RANDOM_STATE = 42


def get_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    features = [c for c in df.columns if c not in NON_FEATURES]
    cat_features = [c for c in features if not pd.api.types.is_numeric_dtype(df[c])]
    return features, cat_features


def to_str(x: pd.DataFrame) -> pd.DataFrame:
    return x.astype(str)


def build_pipeline(features: list[str], cat_features: list[str]) -> Pipeline:
    num_features = [c for c in features if c not in cat_features]
    preprocess = ColumnTransformer(
        [
            ("num", "passthrough", num_features),
            ("cat", FunctionTransformer(to_str, feature_names_out="one-to-one"), cat_features),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    ).set_output(transform="pandas")

    model = CatBoostClassifier(
        eval_metric="F1",
        auto_class_weights="Balanced",
        random_seed=RANDOM_STATE,
        thread_count=1,
        verbose=False,
    )
    return Pipeline([("preprocess", preprocess), ("model", model)])


def load_pipeline() -> Pipeline:
    return joblib.load(MODEL_PATH)
