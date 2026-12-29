"""Емкости фильтров (04_entities_eda, §9.2; бэклог bloom, задача 4).

Параметры читаются из configs/exact.yaml; bloom-конфиги дают те же емкости."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.capacity import capacity_table, filter_capacities
from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.hashing import FilterHashes, build_filter_hashes, filter_names
from src.keys import build_keys

from tests.test_hashing import _synthetic_frame
from tests.test_keys import FILTER_EXPERIMENT_CONFIGS

EXACT_CONFIG = load_experiment_config(Path("configs") / "exact.yaml")
ND = EXACT_CONFIG["extra_features"]["key_undefined"]
TARGET = EXACT_CONFIG["features"]["target"]


def _uniform_hashes(h1: list[int], defined: list[bool], config: dict = EXACT_CONFIG) -> FilterHashes:
    """Одни и те же h1 / defined во всех фильтрах конфига."""
    h1_arr = np.array(h1, dtype=np.uint64)
    defined_arr = np.array(defined, dtype=bool)
    h2_arr = np.ones_like(h1_arr)
    return FilterHashes(
        np.arange(len(h1), dtype=np.int64),
        {name: (h1_arr, h2_arr, defined_arr) for name in filter_names(config)},
    )


# train: ключи 1,1,2,3,4,5(ND);  фрод на 1,1,3,5(ND)
TRAIN = _uniform_hashes([1, 1, 2, 3, 4, 0], [True, True, True, True, True, False])
IS_FRAUD = np.array([1, 1, 0, 1, 0, 1])
# test: 2 (есть в train), 6, 7, 7, ND
TEST = _uniform_hashes([2, 6, 7, 7, 0], [True, True, True, True, False])


# ---------------------------------------------------------------------
# Синтетика на готовых хешах
# ---------------------------------------------------------------------


def test_capacities_on_synthetic_hashes():
    caps = filter_capacities(TRAIN, TEST, IS_FRAUD, EXACT_CONFIG)
    assert set(caps) == set(filter_names(EXACT_CONFIG))
    for (family, key), n in caps.items():
        # F: {1, 3} — только фрод train, ND и test не считаются; S: {1, 2, 3, 4, 6, 7}
        assert n == (2 if family == "F" else 6), (family, key)


def test_capacity_table_columns():
    table = capacity_table(TRAIN, TEST, IS_FRAUD, EXACT_CONFIG)
    assert table["filter"].tolist() == [f"{f}:{k}" for f, k in filter_names(EXACT_CONFIG)]

    f_rows = table[table["family"] == "F"]
    assert (f_rows["rows_inserted"] == 3).all()
    assert f_rows["n_train"].isna().all() and f_rows["n_test"].isna().all()

    s_rows = table[table["family"] == "S"]
    assert (s_rows["rows_inserted"] == 5 + 4).all()
    assert (s_rows["n_train"] == 4).all() and (s_rows["n_test"] == 3).all()


def test_test_part_ignored_by_f():
    other_test = _uniform_hashes([100, 200, 300], [True, True, True])
    a = filter_capacities(TRAIN, TEST, IS_FRAUD, EXACT_CONFIG)
    b = filter_capacities(TRAIN, other_test, IS_FRAUD, EXACT_CONFIG)
    for name in a:
        if name[0] == "F":
            assert a[name] == b[name], name


def test_s_ignores_labels():
    a = filter_capacities(TRAIN, TEST, IS_FRAUD, EXACT_CONFIG)
    b = filter_capacities(TRAIN, TEST, 1 - IS_FRAUD, EXACT_CONFIG)
    for name in a:
        if name[0] == "S":
            assert a[name] == b[name], name


# ---------------------------------------------------------------------
# Сквозная синтетика: хеши == строки ключей
# ---------------------------------------------------------------------


def _string_capacities(train_keys: pd.DataFrame, test_keys: pd.DataFrame, fraud: np.ndarray, config: dict) -> dict:
    out = {}
    for family, key in filter_names(config):
        if family == "F":
            values = train_keys.loc[fraud & (train_keys[key] != ND).to_numpy(), key]
        else:
            values = pd.concat([train_keys[key], test_keys[key]])
            values = values[values != ND]
        out[(family, key)] = values.nunique()
    return out


def test_capacities_match_key_strings_on_synthetic_frame():
    train_df = _synthetic_frame()
    test_df = _synthetic_frame().iloc[::-1].reset_index(drop=True)
    test_df["TransactionID"] += 100
    test_df.loc[0, "card1"] = 9999  # ключ только в test
    is_fraud = np.array([1, 0, 1, 1])

    caps = filter_capacities(
        build_filter_hashes(train_df, EXACT_CONFIG), build_filter_hashes(test_df, EXACT_CONFIG), is_fraud, EXACT_CONFIG
    )
    expected = _string_capacities(
        build_keys(train_df, EXACT_CONFIG), build_keys(test_df, EXACT_CONFIG), is_fraud == 1, EXACT_CONFIG
    )
    assert caps == expected


def test_f_not_greater_than_s():
    """F ⊆ S: фродовые ключи train — подмножество ключей train + test."""
    train_df, test_df = _synthetic_frame(), _synthetic_frame()
    caps = filter_capacities(
        build_filter_hashes(train_df, EXACT_CONFIG),
        build_filter_hashes(test_df, EXACT_CONFIG),
        np.ones(len(train_df), dtype=int),
        EXACT_CONFIG,
    )
    for (family, key), n in caps.items():
        if family == "F" and ("S", key) in caps:
            assert n <= caps[("S", key)], key


@pytest.mark.parametrize("config_path", FILTER_EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_capacities_identical_across_filter_configs(config_path):
    """Емкость не зависит от ε и структуры."""
    config = load_experiment_config(config_path)
    train_df = _synthetic_frame()
    is_fraud = np.array([1, 0, 1, 1])
    expected = filter_capacities(
        build_filter_hashes(train_df, EXACT_CONFIG), build_filter_hashes(train_df, EXACT_CONFIG), is_fraud, EXACT_CONFIG
    )
    got = filter_capacities(build_filter_hashes(train_df, config), build_filter_hashes(train_df, config), is_fraud, config)
    assert got == expected


# ---------------------------------------------------------------------
# Ошибки
# ---------------------------------------------------------------------


def test_unsupported_mode_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["capacity"]["mode"] = "estimate_with_margin"
    with pytest.raises(ValueError, match="capacity.mode"):
        filter_capacities(TRAIN, TEST, IS_FRAUD, config)


def test_unknown_family_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["filters"]["X"] = ["cid"]
    with pytest.raises(ValueError, match="неизвестные семейства"):
        filter_capacities(TRAIN, TEST, IS_FRAUD, config)


def test_label_length_mismatch_raises():
    with pytest.raises(ValueError, match="метки"):
        filter_capacities(TRAIN, TEST, IS_FRAUD[:-1], EXACT_CONFIG)


# ---------------------------------------------------------------------
# Реальные данные
# ---------------------------------------------------------------------


def test_capacities_match_key_strings_on_real_data():
    paths = [Path(EXACT_CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]
    if not all(p.exists() for p in paths):
        pytest.skip("данные в data/ отсутствуют — не версионируются (CLAUDE.md)")

    frames = {
        part: build_candidate_features(sort_by_transaction_dt(load_split(EXACT_CONFIG, part)), EXACT_CONFIG)
        for part in ("train", "test")
    }
    is_fraud = frames["train"][TARGET].to_numpy()
    caps = filter_capacities(
        build_filter_hashes(frames["train"], EXACT_CONFIG),
        build_filter_hashes(frames["test"], EXACT_CONFIG),
        is_fraud,
        EXACT_CONFIG,
    )
    expected = _string_capacities(
        build_keys(frames["train"], EXACT_CONFIG), build_keys(frames["test"], EXACT_CONFIG), is_fraud == 1, EXACT_CONFIG
    )
    assert caps == expected
    assert all(n >= 1 for n in caps.values())
