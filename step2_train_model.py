"""Обучение CatBoost на credit-g.

Читает data/credit_g.csv, делит на reference (train) и current (test),
подбирает гиперпараметры пайплайна (подготовка признаков -> CatBoost) через
RandomizedSearchCV, печатает метрики и сохраняет:
  - models/pipeline.joblib (лучший пайплайн)
  - data/reference.csv (train-выборка с предсказаниями)
  - data/current.csv (test-выборка с предсказаниями)
"""
import joblib
import pandas as pd
from scipy.stats import loguniform
from sklearn.metrics import classification_report, f1_score, roc_auc_score
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split

from model_utils import DATA_DIR, MODEL_DIR, MODEL_PATH, RANDOM_STATE, TARGET, build_pipeline, get_features


def main() -> None:
    df = pd.read_csv(DATA_DIR / "credit_g.csv")
    features, cat_features = get_features(df)
    y = df[TARGET]
    x = df[features]

    x_train, x_test, y_train, y_test = train_test_split(
        x, y, test_size=0.3, stratify=y, random_state=RANDOM_STATE, shuffle=True
    )

    param_distributions = {
        "model__iterations": [200, 300, 500, 800],
        "model__learning_rate": loguniform(0.01, 0.2),
        "model__depth": [3, 4, 5, 6],
        "model__l2_leaf_reg": [1, 3, 5, 10, 20],
    }
    search = RandomizedSearchCV(
        build_pipeline(features, cat_features),
        param_distributions,
        n_iter=20,
        scoring="f1",
        cv=StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE),
        n_jobs=-1,
        random_state=RANDOM_STATE,
        verbose=1,
    )
    search.fit(x_train, y_train, model__cat_features=cat_features)

    print("\nЛучшие параметры:")
    for name, value in search.best_params_.items():
        print(f"  {name}: {value:.4f}" if isinstance(value, float) else f"  {name}: {value}")
    print(f"F1 на кросс-валидации: {search.best_score_:.3f}")

    pipeline = search.best_estimator_

    for name, x_part, y_part in [("train", x_train, y_train), ("test", x_test, y_test)]:
        proba = pipeline.predict_proba(x_part)[:, 1]
        pred = (proba >= 0.5).astype(int)
        print(f"\n=== {name} ===  F1: {f1_score(y_part, pred):.3f}  ROC-AUC: {roc_auc_score(y_part, proba):.3f}")

    test_pred = pipeline.predict(x_test).astype(int)
    print("\nClassification report (test):")
    print(classification_report(y_test, test_pred, target_names=["good", "bad"], digits=3))

    model = pipeline.named_steps["model"]
    importance = pd.Series(model.get_feature_importance(), index=model.feature_names_).sort_values(ascending=False)
    print("Топ-10 важных признаков:")
    print(importance.head(10).round(2).to_string())

    MODEL_DIR.mkdir(exist_ok=True)
    joblib.dump(pipeline, MODEL_PATH)
    for name, idx in [("reference", x_train.index), ("current", x_test.index)]:
        part = df.loc[idx].copy()
        part["prediction"] = pipeline.predict(part).astype(int)
        part.to_csv(DATA_DIR / f"{name}.csv", index=False)

    print(f"\nПайплайн: {MODEL_PATH}")
    print(f"Выборки: {DATA_DIR / 'reference.csv'} ({len(x_train)}), {DATA_DIR / 'current.csv'} ({len(x_test)})")


if __name__ == "__main__":
    main()
