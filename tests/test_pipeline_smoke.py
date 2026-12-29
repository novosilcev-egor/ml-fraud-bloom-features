"""Дымовой тест пайплайна с признаками фильтров (бэклог bloom, задача 6): exact.yaml,
стадия holdout целиком через run_holdout на реальных данных. Число итераций CatBoost
уменьшено только внутри теста (monkeypatch), конфиг-файлы не меняются; run_dir и журнал —
во временном каталоге."""

import copy
import json
from pathlib import Path

import pandas as pd
import pytest

from src import pipeline
from src.config import load_experiment_config
from src.hashing import filter_names
from src.matrix import filter_feature_columns

CONFIG_PATH = Path("configs/exact.yaml")
CONFIG = load_experiment_config(CONFIG_PATH)
SMOKE_ITERATIONS = 50

pytestmark = pytest.mark.skipif(
    not all(Path(CONFIG["paths"][f"{part}_transaction"]).exists() for part in ("train", "test")),
    reason="данные в data/ отсутствуют — не версионируются (CLAUDE.md)",
)


def test_exact_holdout_smoke(tmp_path, monkeypatch):
    config = copy.deepcopy(CONFIG)
    config["paths"]["runs_dir"] = str(tmp_path / "runs")
    config["paths"]["experiments_log"] = str(tmp_path / "experiments.md")

    model_params = pipeline._model_params
    monkeypatch.setattr(
        pipeline,
        "_model_params",
        lambda *args, **kwargs: {**model_params(*args, **kwargs), "iterations": SMOKE_ITERATIONS},
    )
    seen = {}
    fit = pipeline._fit

    def recording_fit(X_train, y_train, cat_features, params, task_type, eval_set=None):
        seen.update(columns=list(X_train.columns), eval_columns=list(eval_set[0].columns), cat=list(cat_features))
        seen["iterations"] = params["iterations"]
        return fit(X_train, y_train, cat_features, params, task_type, eval_set=eval_set)

    monkeypatch.setattr(pipeline, "_fit", recording_fit)

    pipeline.run_holdout(config, "smoke", CONFIG_PATH)

    run_dir = tmp_path / "runs" / "smoke"
    with open(run_dir / "metrics.json", encoding="utf-8") as f:
        holdout = json.load(f)["holdout"]
    assert seen["iterations"] == SMOKE_ITERATIONS
    assert 0.5 < holdout["auc"] <= 1.0
    assert holdout["best_iteration"] < SMOKE_ITERATIONS

    features = filter_feature_columns(config)
    assert len(features) == 11
    assert [c for c in seen["columns"] if c in features] == features
    assert seen["eval_columns"] == seen["columns"]
    assert not set(features) & set(seen["cat"])

    filters = pd.read_csv(run_dir / "filters_holdout.csv")
    assert holdout["filters_csv"] == str(run_dir / "filters_holdout.csv")
    assert list(filters["filter"]) == [f"{f}:{k}" for f, k in filter_names(config)]
    assert (filters["split"] == "holdout").all()

    assert not (tmp_path / "experiments.md").exists(), "holdout не последняя стадия exact — строки в журнале быть не должно"
