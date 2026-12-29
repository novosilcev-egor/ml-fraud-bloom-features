"""Хеши ключей фильтров и их кеш (04_entities_eda, §9.1; бэклог bloom, задача 2).

Параметры читаются из configs/exact.yaml; bloom-конфиги дают тот же отпечаток хешей."""

import ast
import copy
import subprocess
import sys
import warnings
from pathlib import Path

import mmh3
import numpy as np
import pandas as pd
import pytest

from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.hashing import (
    build_filter_hashes,
    cache_path,
    filter_names,
    filter_seed,
    hash_keys,
    hashes_fingerprint,
    load_or_build_hashes,
)
from src.keys import build_keys

from tests.test_keys import FILTER_EXPERIMENT_CONFIGS, _synthetic_df

EXACT_CONFIG = load_experiment_config(Path("configs") / "exact.yaml")
ND = EXACT_CONFIG["extra_features"]["key_undefined"]

U64 = 2**64 - 1


def _config_with_cache(tmp_path: Path, seed: int | None = None) -> dict:
    config = copy.deepcopy(EXACT_CONFIG)
    config["paths"]["cache_dir"] = str(tmp_path)
    if seed is not None:
        config["seed"] = seed
    return config


def _synthetic_frame() -> pd.DataFrame:
    df = _synthetic_df()
    df.insert(0, "TransactionID", [101, 102, 103, 104])
    return df


def _assert_hashes_equal(a, b):
    assert np.array_equal(a.transaction_id, b.transaction_id)
    assert a.filters.keys() == b.filters.keys()
    for name in a.filters:
        for x, y in zip(a.filters[name], b.filters[name]):
            assert x.dtype == y.dtype and np.array_equal(x, y), name


# ---------------------------------------------------------------------
# Схема хеширования
# ---------------------------------------------------------------------

# Зафиксированы при mmh3==5.3.0: ловят смену версии библиотеки или схемы seed / хеша.
GOLDEN_SEEDS = {
    ("F", "cid"): 1541043119,
    ("F", "caid"): 3035117295,
    ("F", "uid"): 3723919372,
    ("F", "cid_dev"): 3718264495,
    ("F", "caid_dev"): 1347919374,
    ("S", "cid"): 1970204409,
    ("S", "caid"): 3398472024,
    ("S", "uid"): 2777700003,
    ("S", "cid_email"): 151174168,
    ("S", "caid_dev"): 1456816742,
    ("S", "uid_dev"): 1167105488,
}

GOLDEN_HASHES = [  # ключ, seed, (h1, h2 до принудительной нечетности)
    ("1234", 42, (3794596420988390761, 17676965287985264280)),
    ("1234|315|13", 3723919372, (6676460150655449519, 3356758908987701036)),
    ("Иван|почта.рф", 7, (14725020989819803255, 15889048882342207971)),
]


def test_filter_seeds_golden():
    assert {name: filter_seed(*name, EXACT_CONFIG) for name in filter_names(EXACT_CONFIG)} == GOLDEN_SEEDS


def test_filter_seeds_distinct():
    seeds = [filter_seed(*name, EXACT_CONFIG) for name in filter_names(EXACT_CONFIG)]
    assert len(filter_names(EXACT_CONFIG)) == 11
    assert len(set(seeds)) == len(seeds)


@pytest.mark.parametrize("key,seed,expected", GOLDEN_HASHES)
def test_hash_keys_golden(key, seed, expected):
    h1, h2, defined = hash_keys(pd.Series([key]), seed, ND)
    assert defined.tolist() == [True]
    assert int(h1[0]) == expected[0]
    assert int(h2[0]) == expected[1] | 1


@pytest.mark.parametrize("key,seed,_", GOLDEN_HASHES)
def test_hash64_is_split_of_hash128(key, seed, _):
    """h1, h2 — младшая и старшая половины MurmurHash3 x64_128 от UTF-8 ключа."""
    full = mmh3.hash128(key.encode("utf-8"), seed, x64arch=True, signed=False)
    assert mmh3.hash64(key.encode("utf-8"), seed, x64arch=True, signed=False) == (full & U64, full >> 64)


def test_hash_keys_on_synthetic():
    keys = pd.Series(["a", ND, "b", "a", "ключ", ND, "b"])
    h1, h2, defined = hash_keys(keys, 42, ND)

    assert h1.dtype == np.uint64 and h2.dtype == np.uint64 and defined.dtype == bool
    assert defined.tolist() == [True, False, True, True, True, False, True]
    assert (h1[~defined] == 0).all() and (h2[~defined] == 0).all()
    assert (h2[defined] % 2 == 1).all()
    assert h1[0] == h1[3] and h2[0] == h2[3] and h1[2] == h1[6]
    assert len({int(x) for x in h1[defined]}) == 3

    # factorize-дедупликация эквивалентна поэлементному расчету
    for i in np.flatnonzero(defined):
        lo, hi = mmh3.hash64(keys[i].encode("utf-8"), 42, x64arch=True, signed=False)
        assert (int(h1[i]), int(h2[i])) == (lo, hi | 1)


def test_same_key_differs_between_filters():
    keys = pd.Series(["1234"])
    f = hash_keys(keys, filter_seed("F", "cid", EXACT_CONFIG), ND)
    s = hash_keys(keys, filter_seed("S", "cid", EXACT_CONFIG), ND)
    assert f[0][0] != s[0][0]


def test_unsupported_hashing_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["hashing"]["algorithm"] = "md5"
    with pytest.raises(ValueError, match="algorithm"):
        build_filter_hashes(_synthetic_frame(), config)

    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["hashing"]["per_filter_seed"] = False
    with pytest.raises(ValueError, match="per_filter_seed"):
        build_filter_hashes(_synthetic_frame(), config)


_SUBPROCESS_SNIPPET = """
import pandas as pd
from src.config import load_experiment_config
from src.hashing import filter_seed, hash_keys
c = load_experiment_config("configs/exact.yaml")
h1, h2, _ = hash_keys(pd.Series(["1234", "1234|315", "ключ"]), filter_seed("S", "uid_dev", c), "ND")
print(h1.tolist(), h2.tolist())
"""


def test_hashes_reproducible_across_processes():
    """Правило 8: хеши не зависят от рандомизации hash() между запусками."""
    outputs = set()
    for py_hash_seed in ("0", "1", "12345"):
        result = subprocess.run(
            [sys.executable, "-c", _SUBPROCESS_SNIPPET],
            capture_output=True, text=True, check=True, env={"PYTHONHASHSEED": py_hash_seed, "PYTHONPATH": "."},
        )
        outputs.add(result.stdout)
    assert len(outputs) == 1


def test_builtin_hash_not_used_in_src():
    offenders = []
    for path in sorted(Path("src").glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "hash":
                offenders.append(f"{path}:{node.lineno}")
    assert not offenders, f"встроенный hash() запрещен (CLAUDE.md, правило 8): {offenders}"


# ---------------------------------------------------------------------
# Кеш
# ---------------------------------------------------------------------


def test_fingerprint_identical_across_filter_configs():
    fingerprints = {hashes_fingerprint(load_experiment_config(p)) for p in FILTER_EXPERIMENT_CONFIGS}
    assert len(fingerprints) == 1, "bloom и exact должны использовать один кеш хешей"


def test_cache_path_rejects_cv_split_names(tmp_path):
    with pytest.raises(ValueError, match="part"):
        cache_path(_config_with_cache(tmp_path), "holdout")


def test_cache_roundtrip(tmp_path):
    config = _config_with_cache(tmp_path)
    df = _synthetic_frame()

    built = load_or_build_hashes(df, config, "train")
    assert cache_path(config, "train").exists()
    _assert_hashes_equal(built, build_filter_hashes(df, config))

    with warnings.catch_warnings(action="error"):
        loaded = load_or_build_hashes(df, config, "train")
    _assert_hashes_equal(loaded, built)


def test_cache_file_depends_on_seed(tmp_path):
    assert cache_path(_config_with_cache(tmp_path), "train") != cache_path(_config_with_cache(tmp_path, seed=7), "train")


def test_cache_rebuilt_on_transaction_id_mismatch(tmp_path):
    config = _config_with_cache(tmp_path)
    df = _synthetic_frame()
    load_or_build_hashes(df, config, "train")

    df["TransactionID"] = [201, 202, 203, 204]
    with pytest.warns(UserWarning, match="TransactionID"):
        rebuilt = load_or_build_hashes(df, config, "train")
    _assert_hashes_equal(rebuilt, build_filter_hashes(df, config))


def test_cache_rebuilt_on_key_values_change(tmp_path):
    """Слой 1 изменился (D1Norm), а конфиг и TransactionID те же — кеш не должен приниматься."""
    config = _config_with_cache(tmp_path)
    df = _synthetic_frame()
    load_or_build_hashes(df, config, "train")

    df.loc[0, "D1Norm"] = 14.0
    with pytest.warns(UserWarning, match="ключей изменились"):
        rebuilt = load_or_build_hashes(df, config, "train")
    _assert_hashes_equal(rebuilt, build_filter_hashes(df, config))

    with warnings.catch_warnings(action="error"):
        _assert_hashes_equal(load_or_build_hashes(df, config, "train"), rebuilt)


# ---------------------------------------------------------------------
# Реальные данные: коллизий 64-битных хешей нет (04 §9.1)
# ---------------------------------------------------------------------


def test_no_h1_collisions_on_real_data():
    parts = ("train", "test")
    for part in parts:
        path = Path(EXACT_CONFIG["paths"][f"{part}_transaction"])
        if not path.exists():
            pytest.skip(f"{path} отсутствует — данные в data/ не версионируются (CLAUDE.md)")

    distinct = {}
    for part in parts:
        df = build_candidate_features(sort_by_transaction_dt(load_split(EXACT_CONFIG, part)), EXACT_CONFIG)
        keys = build_keys(df, EXACT_CONFIG)
        hashes = build_filter_hashes(df, EXACT_CONFIG)
        distinct[part] = {}

        for (family, key), (h1, h2, defined) in hashes.filters.items():
            assert np.array_equal(defined, (keys[key] != ND).to_numpy()), (family, key)
            assert (h2[defined] % 2 == 1).all(), (family, key)
            unique_keys = pd.Index(keys.loc[defined, key].unique())
            unique_h1 = np.unique(h1[defined])
            assert len(unique_h1) == len(unique_keys), (
                f"[{part}] {family}:{key}: {len(unique_keys)} ключей, {len(unique_h1)} различных h1"
            )
            distinct[part][family, key] = unique_keys, unique_h1

        del df, keys, hashes

    # Исключаем также коллизии разных ключей из разных частей набора данных.
    for family, key in filter_names(EXACT_CONFIG):
        train_keys, train_h1 = distinct["train"][family, key]
        test_keys, test_h1 = distinct["test"][family, key]
        n_keys = len(train_keys.union(test_keys, sort=False))
        n_h1 = len(np.union1d(train_h1, test_h1))
        assert n_h1 == n_keys, f"[train+test] {family}:{key}: {n_keys} ключей, {n_h1} различных h1"
