"""Регрессия baseline после интеграции признаков фильтров (бэклог bloom, задача 6).

Эталон tests/golden/baseline_fingerprint.json снят на коде ДО рефакторинга пайплайна:
матрицы train/test (колонки, порядок, dtypes, значения, cat_features), индексы строк всех
сплитов (holdout, фолды CV, сабмит) и параметры модели. Здесь то же собирается путем
нового пайплайна (load_train_data → split_matrices) и сравнивается с эталоном."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import pipeline
from src.config import load_experiment_config
from src.splits import cv_folds, holdout_split

CONFIG = load_experiment_config(Path("configs/baseline.yaml"))
GOLDEN_PATH = Path("tests/golden/baseline_fingerprint.json")
DATA_PATHS = [Path(CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]

pytestmark = pytest.mark.skipif(
    not all(p.exists() for p in DATA_PATHS) or not GOLDEN_PATH.exists(),
    reason="нет данных в data/ или эталона tests/golden/baseline_fingerprint.json",
)


def _col_hash(s: pd.Series) -> str:
    return hashlib.sha256(pd.util.hash_pandas_object(s, index=True).to_numpy().tobytes()).hexdigest()


def _idx_hash(idx) -> dict:
    return {"len": int(len(idx)), "sha256": hashlib.sha256(np.asarray(idx, dtype=np.int64).tobytes()).hexdigest()}


def _matrix_fp(X: pd.DataFrame, cat_features: list[str]) -> dict:
    return {
        "columns": list(X.columns),
        "dtypes": {c: str(t) for c, t in X.dtypes.items()},
        "cat_features": list(cat_features),
        "values": {c: _col_hash(X[c]) for c in X.columns},
        "index": _idx_hash(X.index),
    }


@pytest.fixture(scope="module")
def golden() -> dict:
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        return json.load(f)


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    run_dir = tmp_path_factory.mktemp("run")
    data = pipeline.load_train_data(CONFIG)
    assert data.test_df is None and data.stream is None  # baseline: test грузится только на submit
    splits = {"holdout": holdout_split(data.df, CONFIG)}
    splits.update({f"cv_fold_{i}": fold for i, fold in enumerate(cv_folds(data.df, CONFIG))})

    split_fps, submit_matrices = {}, None
    for name, (train_idx, valid_idx) in splits.items():
        X_train, X_valid, info = pipeline.split_matrices(data, CONFIG, run_dir, name, train_idx, valid_idx)
        assert info == {} and list(X_train.columns) == list(data.X.columns) == list(X_valid.columns)
        split_fps[name] = {"train": _idx_hash(X_train.index), "eval": _idx_hash(X_valid.index)}
    X_full, X_test = data.X, pipeline.submit_test_matrix(data, CONFIG)   # путь run_submit для baseline
    split_fps["submit"] = {"train": _idx_hash(X_full.index), "eval": _idx_hash(X_test.index)}
    submit_matrices = (X_full, X_test)

    no_es = pipeline._model_params(CONFIG, early_stopping=False)
    no_es.pop("iterations")
    return {
        "train": _matrix_fp(data.X, data.cat_features),
        "submit_train": _matrix_fp(submit_matrices[0], data.cat_features),
        "test": _matrix_fp(submit_matrices[1], data.cat_features),
        "y": _col_hash(data.y),
        "test_transaction_id": _col_hash(data.test_df["TransactionID"]),
        "splits": split_fps,
        "model": {
            "params_early_stopping": pipeline._model_params(CONFIG, early_stopping=True),
            "params_full_train_wo_iterations": no_es,
            "task_type": CONFIG["model"]["task_type"],
            "full_train_iterations_multiplier": CONFIG["model"]["full_train_iterations_multiplier"],
        },
        "run_dir_files": sorted(p.name for p in run_dir.iterdir()),
    }


@pytest.mark.parametrize("part", ["columns", "dtypes", "cat_features", "index", "values"])
def test_train_matrix_unchanged(built, golden, part):
    assert built["train"][part] == golden["train"][part]
    assert built["submit_train"][part] == golden["train"][part]


@pytest.mark.parametrize("part", ["columns", "dtypes", "cat_features", "index", "values"])
def test_test_matrix_unchanged(built, golden, part):
    assert built["test"][part] == golden["test"][part]


def test_target_and_test_ids_unchanged(built, golden):
    assert built["y"] == golden["y"]
    assert built["test_transaction_id"] == golden["test_transaction_id"]


def test_split_indices_unchanged(built, golden):
    assert built["splits"] == golden["splits"]


def test_model_params_unchanged(built, golden):
    assert built["model"] == golden["model"]


def test_baseline_writes_no_filter_artifacts(built):
    assert built["run_dir_files"] == []
