"""Тесты на утечки (CLAUDE.md, «Незыблемые правила», п.1).

Единственный источник инвариантов — конфиги экспериментов: список запрещённых
колонок, ключи и параметры сплитов не хардкодятся здесь, а читаются из
`configs/*.yaml` (+ `configs/base.yaml` через `extends`).

Проверки:
1. для каждого конфига эксперимента матрица признаков не содержит колонок из
   `features.forbidden_as_features` и ключей `extra_features.keys`;
2. все конфиги экспериментов совпадают во всём, кроме `experiment` и
   `extra_features` (правило 2) — поэтому проверки на данных ниже выполняются
   на `configs/baseline.yaml` и верны для всех экспериментов;
3. в каждом сплите (holdout и все фолды CV) обучающая часть строго раньше
   по времени валидационной;
4. датасет, как его собирает загрузчик, отсортирован по `TransactionDT`;
5. признаки фильтров (`extra_features.features`) — только числовые, не ключи и не запрещённые;
6. черный список F на валидационной части сплита не содержит меток этой части (правило 7):
   на каждом реальном сплите (holdout, фолды CV, сабмит) через путь пайплайна
   (`split_filter_features`) смена меток валидационной части не меняет ни признаков,
   ни состояния фильтров, а вставки в F — ровно фродовые строки обучающей части;
7. блочная задержка меток на обучающей части (04 §9.4, правило 2): для строки блока b
   в F нет меток блока b и позже — смена меток обучающей части блоков ≥ b не меняет признаков
   строк блоков ≤ b (синтетика и реальные сплиты с настоящими MonthBlock);
8. продленный проход (filter_update, 06 §2; бэклог update, задача U2): проверка п.6 и для
   строк за валидационной частью — смена меток валидационной части и продления не меняет ни
   признаков, ни состояния фильтров, вставки в F — ровно фродовые строки обучающей части
   (синтетика и реальные фолды CV с настоящими MonthBlock; конец прохода — configs/filter_update.yaml).
"""

import dataclasses
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from src.capacity import filter_capacities
from src.config import load_config, load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import add_time_features, build_candidate_features
from src.filter_features import split_filter_features
from src.hashing import FilterHashes, filter_names
from src.keys import key_columns
from src.matrix import build_matrix, filter_feature_columns, model_feature_columns
from src.run_filter_diag import with_label_delay
from src.splits import cv_folds, holdout_split, month_block

from tests.test_keys import FILTER_EXPERIMENT_CONFIGS
from tests.test_pipeline_integration import synthetic_stream

CONFIGS_DIR = Path("configs")
CONFIG = load_experiment_config(CONFIGS_DIR / "baseline.yaml")


def _experiment_config_paths() -> list[Path]:
    """Все файлы экспериментов в configs/ — те, что наследуют базовый через extends."""
    paths = []
    for path in sorted(CONFIGS_DIR.glob("*.yaml")):
        with open(path, encoding="utf-8") as f:
            if "extends" in (yaml.safe_load(f) or {}):
                paths.append(path)
    return paths


EXPERIMENT_CONFIG_PATHS = _experiment_config_paths()
TRAIN_TRANSACTION_PATH = Path(CONFIG["paths"]["train_transaction"])

requires_data = pytest.mark.skipif(
    not TRAIN_TRANSACTION_PATH.exists(),
    reason=f"{TRAIN_TRANSACTION_PATH} отсутствует — данные в data/ не версионируются (CLAUDE.md)",
)

_cache: dict[str, pd.DataFrame] = {}


def _train_df() -> pd.DataFrame:
    """Только TransactionID/TransactionDT — сплитам и сортировке этого достаточно,
    полная загрузка (390+ колонок) для теста утечек не нужна."""
    if "df" not in _cache:
        raw = pd.read_csv(TRAIN_TRANSACTION_PATH, usecols=["TransactionID", "TransactionDT"])
        sorted_df = sort_by_transaction_dt(raw)
        _cache["df"] = add_time_features(sorted_df)
    return _cache["df"]


def _named_splits():
    df = _train_df()
    splits = [("holdout", holdout_split(df, CONFIG))]
    splits.extend((f"cv_fold_{i}", fold) for i, fold in enumerate(cv_folds(df, CONFIG)))
    return splits


def pytest_generate_tests(metafunc):
    if "split" not in metafunc.fixturenames:
        return
    if not TRAIN_TRANSACTION_PATH.exists():
        metafunc.parametrize("split", [pytest.param(None, marks=requires_data, id="no-data")])
        return
    named = _named_splits()
    metafunc.parametrize("split", [s for _, s in named], ids=[name for name, _ in named])


@pytest.mark.parametrize("config_path", EXPERIMENT_CONFIG_PATHS, ids=lambda p: p.stem)
def test_matrix_has_no_forbidden_columns(config_path):
    config = load_experiment_config(config_path)
    numeric, categorical = model_feature_columns(config)
    forbidden = set(config["features"]["forbidden_as_features"]) | set(key_columns(config))
    overlap = (set(numeric) | set(categorical)) & forbidden
    assert not overlap, f"[{config_path.stem}] запрещённые колонки попали в матрицу признаков: {sorted(overlap)}"


@pytest.mark.parametrize("config_path", EXPERIMENT_CONFIG_PATHS, ids=lambda p: p.stem)
def test_experiments_share_base_blocks(config_path):
    config = load_experiment_config(config_path)
    shared_keys = set(CONFIG) - {"experiment", "extra_features"}
    assert set(config) - {"experiment", "extra_features"} == shared_keys
    differ = sorted(k for k in shared_keys if config[k] != CONFIG[k])
    assert not differ, f"[{config_path.stem}] блоки отличаются от baseline: {differ}"


def test_every_split_is_strictly_forward_in_time(split):
    df = _train_df()
    train_idx, valid_idx = split
    train_max_dt = df.loc[train_idx, "TransactionDT"].max()
    valid_min_dt = df.loc[valid_idx, "TransactionDT"].min()
    assert train_max_dt < valid_min_dt, (
        f"train max TransactionDT={train_max_dt} не строго меньше valid min={valid_min_dt}"
    )


@requires_data
def test_dataset_sorted_by_transaction_dt():
    df = _train_df()
    assert (df["TransactionDT"].diff().dropna() >= 0).all()


_matrix_cache: dict[str, tuple] = {}


def _full_matrix(split: str):
    """Собирает матрицу тем же путём, что и src/pipeline.py: load_split →
    sort_by_transaction_dt → build_candidate_features → build_matrix."""
    if split not in _matrix_cache:
        df = load_split(CONFIG, split)
        df = sort_by_transaction_dt(df)
        df = build_candidate_features(df, CONFIG)
        _matrix_cache[split] = build_matrix(df, CONFIG)
    return _matrix_cache[split]


@pytest.mark.parametrize("data_split", ["train", "test"])
def test_categorical_columns_are_clean_object_dtype(data_split):
    path = Path(CONFIG["paths"][f"{data_split}_transaction"])
    if not path.exists():
        pytest.skip(f"{path} отсутствует — данные в data/ не версионируются (CLAUDE.md)")

    X, categorical = _full_matrix(data_split)
    bad = {
        col: (str(X[col].dtype), int(X[col].isna().sum()))
        for col in categorical
        if X[col].dtype != object or X[col].isna().any()
    }
    assert not bad, f"[{data_split}] категориальные колонки не object/без NaN: {bad}"


@pytest.mark.parametrize("config_path", EXPERIMENT_CONFIG_PATHS, ids=lambda p: p.stem)
def test_filter_features_numeric_only(config_path):
    config = load_experiment_config(config_path)
    numeric, categorical = model_feature_columns(config)
    names = set(filter_feature_columns(config))
    forbidden = set(config["features"]["forbidden_as_features"]) | set(key_columns(config))
    assert names <= set(numeric), f"[{config_path.stem}] признаки фильтров не в numeric: {sorted(names - set(numeric))}"
    assert not names & set(categorical), f"[{config_path.stem}] признаки фильтров среди категориальных"
    assert not names & forbidden, f"[{config_path.stem}] признаки фильтров совпадают с ключами/запрещёнными"


# ---------------------------------------------------------------------
# Правило 7: F заморожен на валидационной части сплита
# ---------------------------------------------------------------------

_FILTER_CONFIGS = [load_experiment_config(p) for p in FILTER_EXPERIMENT_CONFIGS]
_FILTER_IDS = [p.stem for p in FILTER_EXPERIMENT_CONFIGS]
_N_TEST = 2000


def _flip_eval_labels(stream, eval_pos):
    """Другие метки валидационной части (на test, где меток нет, — все фродовые)."""
    is_fraud = stream.is_fraud.copy()
    is_fraud[eval_pos] = np.where(np.isnan(is_fraud[eval_pos]), 1.0, 1.0 - is_fraud[eval_pos])
    return dataclasses.replace(stream, is_fraud=is_fraud)


def _assert_f_frozen_on_eval(stream, train_pos, eval_pos, config, split_name, end_block=None):
    """end_block — продленный проход: метки меняются на валидационной части и на продлении."""
    tag = f"[{config['experiment']} / {split_name}]"
    flip_pos = eval_pos
    if end_block is not None:
        tag = f"{tag[:-1]} / до блока {end_block}]"
        after_eval = np.arange(eval_pos.max() + 1, np.flatnonzero(stream.month_block == end_block)[-1] + 1)
        assert after_eval.size > 0, f"{tag} продление пусто"
        flip_pos = np.concatenate([eval_pos, after_eval])
    base = split_filter_features(stream, train_pos, eval_pos, config, end_block=end_block)
    flipped = split_filter_features(_flip_eval_labels(stream, flip_pos), train_pos, eval_pos, config, end_block=end_block)

    for part in ("train", "test"):
        a, b = getattr(base, part).to_numpy(), getattr(flipped, part).to_numpy()
        assert np.array_equal(a, b, equal_nan=True), f"{tag} метки валидационной части изменили признаки ({part})"
    assert base.metrics.equals(flipped.metrics), f"{tag} метки валидационной части изменили состояние фильтров"

    in_train = np.zeros(stream.n_rows, dtype=bool)
    in_train[train_pos] = True
    fraud = stream.is_fraud == 1
    metrics = base.metrics.set_index("filter")
    for family, key in filter_names(config):
        if family != "F":
            continue
        defined = stream.hashes.filters[(family, key)][2]
        expected = int((defined & in_train & fraud).sum())
        assert metrics.loc[f"F:{key}", "n_inserts"] == expected, f"{tag} F:{key}: вставки не только из обучающей части"


@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_f_frozen_on_eval_synthetic(config):
    """Без данных: сплит внутри train и сабмит на синтетическом потоке."""
    n_train = 5000
    stream = synthetic_stream(n_train, _N_TEST, config, seed=7)
    _assert_f_frozen_on_eval(stream, np.arange(3000), np.arange(3000, 4000), config, "fold")
    _assert_f_frozen_on_eval(stream, np.arange(n_train), n_train + np.arange(_N_TEST), config, "submit")


_stream_cache: dict = {}


def _real_split_stream(config):
    """Синтетические ключи на строках train (по TransactionDT) с настоящими MonthBlock; test — блок после train."""
    if "stream" not in _stream_cache:
        df = _train_df()
        train_blocks = month_block(df, CONFIG).to_numpy(dtype=np.int64)
        blocks = np.concatenate([train_blocks, np.full(_N_TEST, train_blocks[-1] + 1)])
        _stream_cache["stream"] = synthetic_stream(
            len(df), _N_TEST, config, seed=11, train_index=df.index, month_block=blocks
        )
    return _stream_cache["stream"]


@requires_data
@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_f_frozen_on_eval_real_splits(config):
    """Реальные сплиты пайплайна (строки train по TransactionDT) на синтетических ключах."""
    df = _train_df()
    stream = _real_split_stream(config)

    for name, (train_idx, valid_idx) in _named_splits():
        _assert_f_frozen_on_eval(
            stream, stream.train_index.get_indexer(train_idx), stream.train_index.get_indexer(valid_idx), config, name
        )
    _assert_f_frozen_on_eval(stream, np.arange(len(df)), len(df) + np.arange(_N_TEST), config, "submit")


UPDATE_END_BLOCK = load_config(CONFIGS_DIR / "filter_update.yaml")["frozen_pass"]["end_block"]


@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_f_frozen_on_extended_pass_synthetic(config):
    """Продленный проход на синтетике: обучающая часть — блоки 0–1, валидационная — блок 2, продление до блока 4."""
    stream = synthetic_stream(5000, _N_TEST, config, seed=7)
    blocks = stream.month_block
    train_pos, eval_pos = np.flatnonzero(blocks <= 1), np.flatnonzero(blocks == 2)
    _assert_f_frozen_on_eval(stream, train_pos, eval_pos, config, "fold", end_block=4)


@requires_data
@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_f_frozen_on_extended_pass_real_splits(config):
    """Фолды CV, чей valid-блок раньше конца продления (configs/filter_update.yaml), продлены до него."""
    stream = _real_split_stream(config)
    checked = 0
    for name, (train_idx, valid_idx) in _named_splits():
        if not name.startswith("cv_fold_"):
            continue
        eval_pos = stream.train_index.get_indexer(valid_idx)
        if stream.month_block[eval_pos].max() >= UPDATE_END_BLOCK:
            continue
        _assert_f_frozen_on_eval(
            stream, stream.train_index.get_indexer(train_idx), eval_pos, config, name, end_block=UPDATE_END_BLOCK
        )
        checked += 1
    assert checked > 0


# ---------------------------------------------------------------------
# Правило 7 / 04 §9.4, правило 2: блочная задержка меток на обучающей части
# ---------------------------------------------------------------------


def _flip_train_labels_from_block(stream, train_pos, block):
    is_fraud = stream.is_fraud.copy()
    rows = train_pos[stream.month_block[train_pos] >= block]
    is_fraud[rows] = 1.0 - is_fraud[rows]
    return dataclasses.replace(stream, is_fraud=is_fraud)


def _changed_rows_up_to_block(stream, train_pos, eval_pos, config, block) -> int:
    """Число строк обучающей части блоков ≤ block, чьи признаки изменились от смены меток блоков ≥ block."""
    base = split_filter_features(stream, train_pos, eval_pos, config).train
    flipped = split_filter_features(_flip_train_labels_from_block(stream, train_pos, block), train_pos, eval_pos, config).train
    rows = train_pos[stream.month_block[train_pos] <= block]
    a, b = base.iloc[rows].to_numpy(), flipped.iloc[rows].to_numpy()
    return int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(axis=1).sum())


def _with_max_capacity(stream, config):
    """Емкости F как если бы весь train был фродовым: смена меток не переполняет структуры,
    а размеры структур одинаковы в сравниваемых проходах."""
    n = stream.n_train

    def part(sl):
        filters = {k: tuple(a[sl] for a in arrs) for k, arrs in stream.hashes.filters.items()}
        return FilterHashes(stream.hashes.transaction_id[sl], filters)

    caps = filter_capacities(part(slice(None, n)), part(slice(n, None)), np.ones(n), config)
    return dataclasses.replace(stream, capacities=caps)


def _assert_labels_delayed(stream, train_pos, eval_pos, config, split_name):
    tag = f"[{config['experiment']} / {split_name}]"
    stream = _with_max_capacity(stream, config)
    for block in np.unique(stream.month_block[train_pos]):
        changed = _changed_rows_up_to_block(stream, train_pos, eval_pos, config, block)
        assert changed == 0, f"{tag} метки блоков ≥ {block} изменили признаки {changed} строк блоков ≤ {block}"


@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_train_labels_delayed_by_block_synthetic(config):
    n_train = 5000
    stream = synthetic_stream(n_train, _N_TEST, config, seed=7)
    _assert_labels_delayed(stream, np.arange(3000), np.arange(3000, 4000), config, "fold")
    _assert_labels_delayed(stream, np.arange(n_train), n_train + np.arange(_N_TEST), config, "submit")


def test_instant_labels_leak_within_block():
    """Контроль информативности проверки: при mode = none метки блока видны строкам того же блока."""
    config = with_label_delay(_FILTER_CONFIGS[0], "none")
    n_train = 5000
    stream = _with_max_capacity(synthetic_stream(n_train, _N_TEST, config, seed=7), config)
    train_pos = np.arange(n_train)
    last = stream.month_block[train_pos].max()
    assert _changed_rows_up_to_block(stream, train_pos, n_train + np.arange(_N_TEST), config, last) > 0


@requires_data
@pytest.mark.parametrize("config", _FILTER_CONFIGS, ids=_FILTER_IDS)
def test_train_labels_delayed_by_block_real_splits(config):
    df = _train_df()
    stream = _real_split_stream(config)
    for name, (train_idx, valid_idx) in _named_splits():
        _assert_labels_delayed(
            stream, stream.train_index.get_indexer(train_idx), stream.train_index.get_indexer(valid_idx), config, name
        )
    _assert_labels_delayed(stream, np.arange(len(df)), len(df) + np.arange(_N_TEST), config, "submit")
