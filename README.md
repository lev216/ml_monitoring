# Мониторинг ML-модели (credit-g)

| № | Задание | Код | Результаты |
|---|---|---|---|
| 1 | Датасет credit-g | [step1_load_data.py](step1_load_data.py) | [data/credit_g.csv](data/credit_g.csv) |
| 2 | Обучение CatBoost | [step2_train_model.py](step2_train_model.py), [model_utils.py](model_utils.py) | [models/pipeline.joblib](models/pipeline.joblib), [data/reference.csv](data/reference.csv), [data/current.csv](data/current.csv) |
| 3 | Имитация дрифта | [step3_simulate_drift.py](step3_simulate_drift.py) | [data/drift/](data/drift) |
| 4 | Поиск дрифта в evidently | [step4_evidently_drift.py](step4_evidently_drift.py) | [reports/drift_*.html](reports) |
| 5 | Fairness по sex | [step5_fairness.py](step5_fairness.py) | [reports/fairness_by_sex.csv](reports/fairness_by_sex.csv), [reports/fairness_scenarios.csv](reports/fairness_scenarios.csv) |
| 6 | F1 в Prometheus и алерты | [step6_prometheus_exporter.py](step6_prometheus_exporter.py), [docker-compose.yml](docker-compose.yml), [monitoring/prometheus.yml](monitoring/prometheus.yml), [monitoring/alert_rules.yml](monitoring/alert_rules.yml) | [reports/alerts/](reports/alerts) |

Зависимости: [requirements.txt](requirements.txt)

## Алерты

![Все правила](reports/alerts/all%20alerts%201.png)
![Все правила](reports/alerts/all%20alerts%202.png)
![ModelF1Low](reports/alerts/f1%20low.png)
![ModelRejectRateHigh](reports/alerts/reject%20rate%20high.png)
![ModelExporterDown](reports/alerts/exporter%20down.png)
