"""Интеграция признаков фильтров в пайплайн (бэклог bloom, задача 6). Без данных:
стадии из extra_features.runs, строка журнала с пропущенными стадиями, присоединение
признаков к матрице, проход сплита в координатах потока train → test."""

import copy
import dataclasses
import sys
from functools import reduce
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import pipeline
from src.capacity import filter_capacities
from src.config import load_experiment_config
from src.filter_features import (
    FilterStream,
    positions_in_train,
    split_filter_features,
    stream_masks,
    submit_eval_positions,
)
from src.filter_pass import run_filter_pass, stream_hashes
from src.hashing import FilterHashes, filter_names, filter_seed, hash_keys
from src.matrix import attach_filter_features, filter_feature_columns, model_feature_columns
from src.run_filter_diag import with_label_delay

CONFIGS_DIR = Path("configs")
BASELINE_PATH = CONFIGS_DIR / "baseline.yaml"
EXACT_PATH = CONFIGS_DIR / "exact.yaml"
CV_ONLY_PATH = CONFIGS_DIR / "bloom_eps0.001.yaml"
BASELINE_CONFIG = load_experiment_config(BASELINE_PATH)
EXACT_CONFIG = load_experiment_config(EXACT_PATH)
CV_ONLY_CONFIG = load_experiment_config(CV_ONLY_PATH)
EXTRA = EXACT_CONFIG["extra_features"]
ND = EXTRA["key_undefined"]
SEP = EXTRA["key_separator"]
FEATURES = filter_feature_columns(EXACT_CONFIG)


# ---------------------------------------------------------------------
# Синтетический поток train → test (используется и в test_leakage.py)
# ---------------------------------------------------------------------


def _component(rng, n: int, pool: int, p_missing: float) -> pd.Series:
    values = pd.Series(rng.integers(0, pool, n)).astype(str).astype(object)
    return values.where(rng.random(n) >= p_missing, ND)


def _compose(*parts: pd.Series) -> pd.Series:
    key = parts[0].str.cat(list(parts[1:]), sep=SEP) if len(parts) > 1 else parts[0]
    undefined = reduce(lambda a, b: a | b, [p == ND for p in parts])
    return key.where(~undefined, ND)


def synthetic_keys(n: int, seed: int = 0) -> pd.DataFrame:
    """Ключи extra_features.keys в той же структуре (04 §1), компоненты — случайные."""
    rng = np.random.default_rng(seed)
    card = _component(rng, n, max(n // 300, 5), 0.02)
    addr = _component(rng, n, 50, 0.1)
    d1 = _component(rng, n, 200, 0.1)
    email = _component(rng, n, 10, 0.15)
    dev = _component(rng, n, 300, 0.6)
    cid, caid = _compose(card), _compose(card, addr)
    uid = _compose(card, addr, d1)
    return pd.DataFrame(
        {
            "cid": cid,
            "caid": caid,
            "uid": uid,
            "cid_email": _compose(cid, email),
            "cid_dev": _compose(cid, dev),
            "caid_dev": _compose(caid, dev),
            "uid_dev": _compose(uid, dev),
        }
    )


def _part_hashes(keys: pd.DataFrame, config: dict) -> FilterHashes:
    filters = {
        (family, key): hash_keys(keys[key], filter_seed(family, key, config), ND)
        for family, key in filter_names(config)
    }
    return FilterHashes(np.arange(len(keys), dtype=np.int64), filters)


SYNTHETIC_BLOCKS = 6   # число месячных блоков синтетического потока (равные по числу строк)


def synthetic_stream(
    n_train: int,
    n_test: int,
    config: dict,
    seed: int = 0,
    train_index: pd.Index | None = None,
    month_block: np.ndarray | None = None,
) -> FilterStream:
    """FilterStream как из prepare_filter_stream, но на синтетических ключах и метках.
    month_block — MonthBlock по потоку; по умолчанию поток делится на SYNTHETIC_BLOCKS равных блоков."""
    n_rows = n_train + n_test
    if month_block is None:
        month_block = np.arange(n_rows) * SYNTHETIC_BLOCKS // n_rows
    keys = synthetic_keys(n_rows, seed)
    y_train = (np.random.default_rng(seed + 1).random(n_train) < 0.035).astype(np.float64)
    train = _part_hashes(keys.iloc[:n_train].reset_index(drop=True), config)
    test = _part_hashes(keys.iloc[n_train:].reset_index(drop=True), config)
    return FilterStream(
        hashes=stream_hashes(train, test),
        is_fraud=np.concatenate([y_train, np.full(n_test, np.nan)]),
        month_block=np.asarray(month_block, dtype=np.int64),
        train_index=train_index if train_index is not None else pd.RangeIndex(n_train),
        test_index=pd.RangeIndex(n_test),
        capacities=filter_capacities(train, test, y_train, config),
    )


def _assert_frames_equal(got: pd.DataFrame, expected: pd.DataFrame):
    assert list(got.columns) == list(expected.columns)
    for col in got.columns:
        a, b = got[col].to_numpy(), expected[col].to_numpy()
        mismatch = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        assert not mismatch.any(), f"{col}: {int(mismatch.sum())} расхождений"


# ---------------------------------------------------------------------
# Стадии: extra_features.runs
# ---------------------------------------------------------------------


def test_baseline_runs_all_stages():
    assert pipeline.enabled_stages(BASELINE_CONFIG) == ["holdout", "cv", "submit"]


def test_exact_runs_all_stages():
    assert pipeline.enabled_stages(EXACT_CONFIG) == ["holdout", "cv", "submit"]


def test_grid_point_runs_cv_only():
    assert pipeline.enabled_stages(CV_ONLY_CONFIG) == ["cv"]


def _with_runs(runs: dict) -> dict:
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["runs"] = runs
    return config


@pytest.mark.parametrize(
    "runs, match",
    [
        ({"cv": True, "holdout": False, "submit": True}, "submit требует holdout"),
        ({"cv": False, "holdout": False, "submit": False}, "ни одна стадия"),
        ({"cv": True, "holdout": True}, "ожидаются ключи"),
        ({"cv": True, "holdout": True, "submit": True, "extra": True}, "ожидаются ключи"),
    ],
)
def test_invalid_runs_raise(runs, match):
    with pytest.raises(ValueError, match=match):
        pipeline.stage_runs(_with_runs(runs))


def _main(monkeypatch, argv: list[str]) -> list[str]:
    called = []
    for stage in pipeline.RUN_STAGES:
        monkeypatch.setattr(pipeline, f"run_{stage}", lambda *a, _s=stage: called.append(_s))
    monkeypatch.setattr(sys, "argv", ["pipeline", *argv])
    pipeline.main()
    return called


def test_disabled_stage_exits(monkeypatch):
    with pytest.raises(SystemExit, match="выключена"):
        _main(monkeypatch, [str(CV_ONLY_PATH), "--stage", "holdout"])


def test_all_runs_only_enabled_stages(monkeypatch):
    assert _main(monkeypatch, [str(CV_ONLY_PATH)]) == ["cv"]
    assert _main(monkeypatch, [str(BASELINE_PATH)]) == ["holdout", "cv", "submit"]


def test_first_enabled_stage_needs_no_run_id(monkeypatch):
    assert _main(monkeypatch, [str(CV_ONLY_PATH), "--stage", "cv"]) == ["cv"]


def test_continuation_stage_needs_run_id(monkeypatch):
    with pytest.raises(SystemExit, match="--run-id обязателен"):
        _main(monkeypatch, [str(BASELINE_PATH), "--stage", "cv"])


# ---------------------------------------------------------------------
# Журнал: пропущенные стадии — прочерк
# ---------------------------------------------------------------------

_CV = {
    "folds": [{"auc": 0.9, "valid_rows": 100}, {"auc": 0.92, "valid_rows": 110}, {"auc": 0.91, "valid_rows": 120}],
    "auc_mean": 0.91,
    "auc_std": 0.01,
    "seconds": 30.0,
    "peak_memory_bytes": 2 * 1024**2,
}
_HOLDOUT = {"auc": 0.915, "valid_min_transaction_day": 141.0, "seconds": 10.0, "peak_memory_bytes": 3 * 1024**2}
_SUBMIT = {"seconds": 5.0, "peak_memory_bytes": 4 * 1024**2}


def _log_row(tmp_path, config, config_path, metrics) -> list[str]:
    config = copy.deepcopy(config)
    config["paths"]["experiments_log"] = str(tmp_path / "experiments.md")
    pipeline._append_experiments_log(config, "rid", metrics, config_path)
    row = (tmp_path / "experiments.md").read_text(encoding="utf-8").strip().splitlines()[-1]
    return [cell.strip() for cell in row.strip("|").split("|")]


def test_log_row_cv_only(tmp_path):
    cells = _log_row(tmp_path, CV_ONLY_CONFIG, CV_ONLY_PATH, {"cv": _CV})
    assert cells[2] == CV_ONLY_CONFIG["experiment"]
    assert cells[4] == "holdout: —; CV: 3 фолдов"
    assert cells[5] == "—"
    assert cells[6] == "0.91000 ± 0.01000"
    assert cells[8] == "30"
    assert cells[9] == "2"


def test_log_row_all_stages_format_unchanged(tmp_path):
    cells = _log_row(tmp_path, BASELINE_CONFIG, BASELINE_PATH, {"holdout": _HOLDOUT, "cv": _CV, "submit": _SUBMIT})
    assert cells[4] == "holdout: valid day≥141; CV: 3 фолдов"
    assert cells[5] == "0.91500"
    assert cells[7] == "0.90000 (100) <br> 0.92000 (110) <br> 0.91000 (120)"
    assert cells[8] == "45"
    assert cells[9] == "4"


# ---------------------------------------------------------------------
# Слой 2: признаки фильтров — числовые, присоединяются к строкам сплита
# ---------------------------------------------------------------------


def test_filter_features_are_numeric_tail():
    numeric, categorical = model_feature_columns(EXACT_CONFIG)
    base_numeric, base_categorical = model_feature_columns(BASELINE_CONFIG)
    assert numeric == base_numeric + FEATURES
    assert categorical == base_categorical


def _base_X(index) -> pd.DataFrame:
    return pd.DataFrame({"TransactionAmt": np.arange(len(index), dtype=float), "ProductCD": "W"}, index=index)


def _features(index) -> pd.DataFrame:
    return pd.DataFrame({name: np.zeros(len(index), dtype=bool) for name in FEATURES}, index=index)


def test_attach_filter_features():
    index = pd.Index([5, 7, 9])
    X = attach_filter_features(_base_X(index), _features(index), EXACT_CONFIG)
    assert list(X.columns) == ["TransactionAmt", "ProductCD", *FEATURES]
    assert (X[FEATURES].dtypes == "float64").all()
    assert X.index.equals(index)


def test_attach_filter_features_index_mismatch_raises():
    with pytest.raises(ValueError, match="индексы"):
        attach_filter_features(_base_X(pd.Index([1, 2, 3])), _features(pd.Index([1, 2, 4])), EXACT_CONFIG)


def test_attach_filter_features_columns_mismatch_raises():
    index = pd.Index([1, 2])
    with pytest.raises(ValueError, match="не совпадают"):
        attach_filter_features(_base_X(index), _features(index).iloc[:, :-1], EXACT_CONFIG)


# ---------------------------------------------------------------------
# Проход сплита в координатах потока
# ---------------------------------------------------------------------

N_TRAIN, N_TEST = 3000, 800


def test_positions_follow_train_index_labels():
    index = pd.RangeIndex(100, 100 + N_TRAIN)
    stream = synthetic_stream(N_TRAIN, N_TEST, EXACT_CONFIG, train_index=index)
    assert np.array_equal(positions_in_train(stream, pd.Index([100, 105, 3099])), [0, 5, 2999])
    with pytest.raises(ValueError, match="не найдена"):
        positions_in_train(stream, pd.Index([0]))


def test_submit_masks_put_test_into_eval():
    stream = synthetic_stream(N_TRAIN, N_TEST, EXACT_CONFIG)
    train_mask, eval_mask = stream_masks(stream, positions_in_train(stream, stream.train_index), submit_eval_positions(stream))
    assert train_mask[:N_TRAIN].all() and not train_mask[N_TRAIN:].any()
    assert eval_mask[N_TRAIN:].all() and not eval_mask[:N_TRAIN].any()


@pytest.mark.parametrize("config_path", [EXACT_PATH, CONFIGS_DIR / "bloom_eps0.01.yaml"], ids=lambda p: p.stem)
def test_split_features_equal_direct_pass(config_path):
    config = load_experiment_config(config_path)
    stream = synthetic_stream(N_TRAIN, N_TEST, config)
    idx = np.arange(stream.n_rows)

    # фолд внутри train: проход обрывается на конце eval, test — NaN
    train_pos, eval_pos = np.arange(0, 2000), np.arange(2000, 2500)
    result = split_filter_features(stream, train_pos, eval_pos, config)
    direct = run_filter_pass(
        stream.hashes, stream.is_fraud, idx < 2000, (idx >= 2000) & (idx < 2500), stream.month_block, stream.capacities, config
    )
    _assert_frames_equal(result.train.reset_index(drop=True), direct.features.iloc[:N_TRAIN].reset_index(drop=True))
    assert result.train.index.equals(stream.train_index) and result.test.index.equals(stream.test_index)
    assert result.test.isna().all().all()
    assert result.metrics.equals(direct.metrics)

    # сабмит: весь train → весь test
    result = split_filter_features(stream, np.arange(N_TRAIN), submit_eval_positions(stream), config)
    direct = run_filter_pass(
        stream.hashes, stream.is_fraud, idx < N_TRAIN, idx >= N_TRAIN, stream.month_block, stream.capacities, config
    )
    _assert_frames_equal(
        pd.concat([result.train, result.test], ignore_index=True), direct.features.reset_index(drop=True)
    )


def test_split_features_use_stream_month_block():
    """Блоки потока доходят до прохода: при block признаки F на обучающей части зависят от MonthBlock."""
    stream = synthetic_stream(N_TRAIN, N_TEST, EXACT_CONFIG)
    single_block = dataclasses.replace(stream, month_block=np.zeros_like(stream.month_block))
    train_pos, eval_pos = np.arange(N_TRAIN), submit_eval_positions(stream)
    blocked = split_filter_features(stream, train_pos, eval_pos, EXACT_CONFIG)
    one = split_filter_features(single_block, train_pos, eval_pos, EXACT_CONFIG)
    instant = split_filter_features(stream, train_pos, eval_pos, with_label_delay(EXACT_CONFIG, "none"))
    assert not blocked.train.equals(one.train)
    assert not blocked.train.equals(instant.train)
    # на test F заморожен и содержит все метки train — от блоков не зависит
    _assert_frames_equal(blocked.test, instant.test)


# ---------------------------------------------------------------------
# split_matrices: путь baseline не меняется; с фильтрами — 11 колонок и метрики сплита
# ---------------------------------------------------------------------


def _train_data(stream: FilterStream | None, n_train: int = N_TRAIN, n_test: int = N_TEST) -> pipeline.TrainData:
    X = _base_X(pd.RangeIndex(n_train))
    test_df = pd.DataFrame(index=pd.RangeIndex(n_test))
    return pipeline.TrainData(
        df=pd.DataFrame(index=X.index), X=X, cat_features=["ProductCD"], y=pd.Series(0, index=X.index),
        test_df=test_df, stream=stream,
    )


def test_split_matrices_baseline_path(tmp_path):
    data = _train_data(None)
    X_train, X_valid, info = pipeline.split_matrices(
        data, BASELINE_CONFIG, tmp_path, "cv_fold_0", pd.RangeIndex(0, 2000), pd.RangeIndex(2000, 2500)
    )
    assert X_train.equals(data.X.loc[:1999]) and X_valid.equals(data.X.loc[2000:2499])
    assert info == {} and not any(tmp_path.iterdir())


def test_split_matrices_with_filters(tmp_path):
    data = _train_data(synthetic_stream(N_TRAIN, N_TEST, EXACT_CONFIG))
    train_idx, valid_idx = pd.RangeIndex(0, 2000), pd.RangeIndex(2000, 2500)
    X_train, X_valid, info = pipeline.split_matrices(data, EXACT_CONFIG, tmp_path, "cv_fold_1", train_idx, valid_idx)

    assert list(X_train.columns) == list(X_valid.columns) == ["TransactionAmt", "ProductCD", *FEATURES]
    assert X_train.index.equals(train_idx) and X_valid.index.equals(valid_idx)
    assert data.cat_features == ["ProductCD"]
    filters = pd.read_csv(info["filters_csv"])
    assert Path(info["filters_csv"]) == tmp_path / "filters_cv_fold_1.csv"
    assert (filters["split"] == "cv_fold_1").all()
    assert list(filters["filter"]) == [f"{f}:{k}" for f, k in filter_names(EXACT_CONFIG)]
    assert info["filter_pass_seconds"] >= 0


# ---------------------------------------------------------------------
# run_submit: у baseline test грузится после обучения (как до задачи 6)
# ---------------------------------------------------------------------


class _FakeModel:
    def predict_proba(self, pool):
        return np.zeros((pool.n_rows, 2))


class _FakePool:
    def __init__(self, X, cat_features=None):
        self.n_rows = len(X)


def _submit_events(tmp_path, monkeypatch, config: dict, config_path: Path, stream: FilterStream | None) -> list[str]:
    config = copy.deepcopy(config)
    config["paths"].update(
        runs_dir=str(tmp_path / "runs"),
        submissions_dir=str(tmp_path / "subs"),
        experiments_log=str(tmp_path / "experiments.md"),
    )
    pipeline._save_metrics(tmp_path / "runs" / "rid", {"holdout": {"best_iteration": 10}})

    events = []
    test_frame = pd.DataFrame({"TransactionID": np.arange(N_TEST)})

    def load_frame(config, split):
        events.append(f"load_{split}")
        return test_frame

    def fake_load_train_data(config):
        data = _train_data(stream)
        data.test_df = test_frame if stream is not None else None
        return data

    def fake_fit(X, y, cat_features, params, task_type, eval_set=None):
        events.append("fit")
        return _FakeModel(), 0.0

    monkeypatch.setattr(pipeline, "_load_frame", load_frame)
    monkeypatch.setattr(pipeline, "load_train_data", fake_load_train_data)
    monkeypatch.setattr(pipeline, "build_matrix", lambda df, config: (_base_X(df.index), ["ProductCD"]))
    monkeypatch.setattr(pipeline, "_fit", fake_fit)
    monkeypatch.setattr(pipeline, "_save_model_artifacts", lambda *a: None)
    monkeypatch.setattr(pipeline, "Pool", _FakePool)
    monkeypatch.setattr(pipeline, "_append_experiments_log", lambda *a: events.append("log"))

    pipeline.run_submit(config, "rid", config_path)
    assert (tmp_path / "subs" / "rid.csv").exists()
    return events


def test_baseline_submit_loads_test_after_fit(tmp_path, monkeypatch):
    events = _submit_events(tmp_path, monkeypatch, BASELINE_CONFIG, BASELINE_PATH, None)
    assert events == ["fit", "load_test", "log"]


def test_filter_submit_uses_preloaded_test(tmp_path, monkeypatch):
    stream = synthetic_stream(N_TRAIN, N_TEST, EXACT_CONFIG)
    events = _submit_events(tmp_path, monkeypatch, EXACT_CONFIG, EXACT_PATH, stream)
    assert events == ["fit", "log"]    # test уже загружен в load_train_data (емкости S)
    assert (tmp_path / "runs" / "rid" / "filters_submit.csv").exists()
