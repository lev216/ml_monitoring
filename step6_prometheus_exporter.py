"""Экспорт F1 модели в Prometheus.

Каждые --interval секунд приходит батч размеченных заявок, модель делает предсказания,
а метрики качества публикуются на http://localhost:8000/metrics, откуда их забирает Prometheus.

Источник батчей меняется по расписанию (--schedule), чтобы алерт можно было увидеть:
  no_drift (data/current.csv без изменений)
  age_shift (data/drift/age_shift.csv)
  target_shift (data/drift/target_shift.csv)
  feature_broken (current, где сломан признак checking_status)

Запуск:
  python step6_prometheus_exporter.py
  python step6_prometheus_exporter.py --schedule feature_broken:600
"""
import argparse
import itertools
import time

import numpy as np
import pandas as pd
from prometheus_client import Counter, Gauge, Info, start_http_server
from sklearn.metrics import f1_score, roc_auc_score

from model_utils import DATA_DIR, RANDOM_STATE, TARGET, load_pipeline

DRIFT_DIR = DATA_DIR / "drift"
DEFAULT_SCHEDULE = "no_drift:60,age_shift:60,target_shift:180,feature_broken:180"
BROKEN_FEATURE = "checking_status"

F1 = Gauge("model_f1", "F1 по классу bad на последнем батче")
ROC_AUC = Gauge("model_roc_auc", "ROC-AUC на последнем батче")
REJECT_RATE = Gauge("model_reject_rate", "Доля предсказанных bad (отказов) на последнем батче")
BAD_RATE = Gauge("model_bad_rate_true", "Реальная доля bad на последнем батче")
BATCH_SIZE = Gauge("model_batch_size", "Размер последнего батча")
BATCHES = Counter("model_batches", "Число обработанных батчей")
SCENARIO = Info("model_scenario", "Текущий сценарий данных")


def load_scenarios() -> dict[str, pd.DataFrame]:
    current = pd.read_csv(DATA_DIR / "current.csv")
    return {
        "no_drift": current,
        "age_shift": pd.read_csv(DRIFT_DIR / "age_shift.csv"),
        "target_shift": pd.read_csv(DRIFT_DIR / "target_shift.csv"),
        "feature_broken": current,
    }


def make_batch(name: str, source: pd.DataFrame, size: int, rng: np.random.Generator) -> pd.DataFrame:
    batch = source.sample(size, replace=True, random_state=rng.integers(1 << 31)).reset_index(drop=True)
    if name == "feature_broken":
        batch[BROKEN_FEATURE] = rng.permutation(batch[BROKEN_FEATURE].values)
    return batch


def parse_schedule(text: str) -> list[tuple[str, int]]:
    return [(name, int(seconds)) for name, seconds in (part.split(":") for part in text.split(","))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--interval", type=float, default=5, help="секунд между батчами")
    parser.add_argument("--batch-size", type=int, default=300)
    parser.add_argument("--schedule", default=DEFAULT_SCHEDULE, help="сценарий:секунды")
    args = parser.parse_args()

    pipeline = load_pipeline()
    scenarios = load_scenarios()
    schedule = parse_schedule(args.schedule)
    unknown = {name for name, _ in schedule} - scenarios.keys()
    if unknown:
        parser.error(f"неизвестные сценарии: {unknown}; доступны: {list(scenarios)}")

    rng = np.random.default_rng(RANDOM_STATE)
    start_http_server(args.port)
    print(f"Метрики: http://localhost:{args.port}/metrics  (Ctrl+C — остановить)")

    for name, duration in itertools.cycle(schedule):
        SCENARIO.info({"name": name})
        print(f"\n--- сценарий {name} на {duration} с ---")
        until = time.monotonic() + duration
        while time.monotonic() < until:
            batch = make_batch(name, scenarios[name], args.batch_size, rng)
            proba = pipeline.predict_proba(batch)[:, 1]
            pred = (proba >= 0.5).astype(int)
            y = batch[TARGET]

            f1 = f1_score(y, pred, zero_division=0)
            F1.set(f1)
            ROC_AUC.set(roc_auc_score(y, proba))
            REJECT_RATE.set(pred.mean())
            BAD_RATE.set(y.mean())
            BATCH_SIZE.set(len(batch))
            BATCHES.inc()
            print(f"{name:15s} F1={f1:.3f}  reject_rate={pred.mean():.3f}")
            time.sleep(args.interval)


if __name__ == "__main__":
    main()
