"""Фильтр Блума и точная структура (04_entities_eda, §9.1; бэклог bloom, задача 3).

Синтетика — настоящие хеши src/hashing.py над строками "k{i}"; вставляемые и
запрашиваемые ключи не пересекаются. Сетка ε — fpr_f всех configs/bloom_eps*.yaml."""

import copy
import math
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_experiment_config
from src.hashing import filter_seed, hash_keys
from src.structures import (
    BloomFilter,
    ExactSet,
    bloom_params,
    exact_slots,
    make_structure,
)

CONFIGS_DIR = Path("configs")
EXACT_CONFIG = load_experiment_config(CONFIGS_DIR / "exact.yaml")
BLOOM_CONFIGS = sorted(CONFIGS_DIR.glob("bloom_eps*.yaml"))
FPR_GRID = sorted({load_experiment_config(p)["extra_features"]["fpr_f"] for p in BLOOM_CONFIGS})
LOAD_FACTOR = EXACT_CONFIG["extra_features"]["exact_structure"]["load_factor"]
ND = EXACT_CONFIG["extra_features"]["key_undefined"]

N_INSERT = 100_000
N_QUERY = 1_000_000
REL_TOL = 0.1   # систематика округлений m и k (04 §9.1)
N_SIGMA = 4


def _hashes(start: int, count: int, family: str = "S", key: str = "uid") -> tuple[np.ndarray, np.ndarray]:
    keys = pd.Series([f"k{i}" for i in range(start, start + count)])
    h1, h2, _ = hash_keys(keys, filter_seed(family, key, EXACT_CONFIG), ND)
    return h1, h2


INSERTED = _hashes(0, N_INSERT)
ABSENT = _hashes(N_INSERT, N_QUERY)


def _filled_bloom(fpr: float) -> BloomFilter:
    bf = BloomFilter(N_INSERT, fpr)
    bf.insert_many(*INSERTED)
    return bf


def _filled_exact() -> ExactSet:
    es = ExactSet(N_INSERT, LOAD_FACTOR)
    es.insert_many(*INSERTED)
    return es


def test_grid_read_from_configs():
    assert len(FPR_GRID) == len(BLOOM_CONFIGS) == 6


# ---------------------------------------------------------------------
# Параметры фильтра
# ---------------------------------------------------------------------


@pytest.mark.parametrize("fpr", FPR_GRID)
@pytest.mark.parametrize("n", [1, 7, 1_000, 123_457])
def test_bloom_params(n, fpr):
    m, k = bloom_params(n, fpr)
    m_raw = -n * math.log(fpr) / math.log(2) ** 2
    assert m % 64 == 0
    assert m_raw <= m < m_raw + 64
    assert k == max(1, round(-math.log2(fpr)))


@pytest.mark.parametrize("n,fpr", [(0, 0.01), (-1, 0.01), (10, 0.0), (10, 1.0), (10, 1.5)])
def test_bloom_params_invalid(n, fpr):
    with pytest.raises(ValueError):
        bloom_params(n, fpr)


# ---------------------------------------------------------------------
# Double hashing: побитово против эталона на Python big-int
# ---------------------------------------------------------------------


def _reference_bits(m: int, k: int, h1: list[int], h2: list[int]) -> np.ndarray:
    bits = [0] * (m // 64)
    for a, b in zip(h1, h2):
        for i in range(k):
            g = (a + i * b) % m
            bits[g // 64] |= 1 << (g % 64)
    return np.array(bits, dtype=np.uint64)


@pytest.mark.parametrize("fpr", FPR_GRID)
@pytest.mark.parametrize("n", [3, 50])
def test_double_hashing_matches_reference(n, fpr):
    u64 = 2**64 - 1
    edge_h1 = [0, 1, u64, u64 - 1, 2**63, 2**63 - 1]
    edge_h2 = [1, u64, u64, 2**63 + 1, u64 - 2, 1]
    h1, h2 = _hashes(0, n)
    h1 = np.concatenate([h1, np.array(edge_h1, dtype=np.uint64)])
    h2 = np.concatenate([h2, np.array(edge_h2, dtype=np.uint64)])

    bf = BloomFilter(n, fpr)
    bf.insert_many(h1, h2)
    expected = _reference_bits(bf.m, bf.k, [int(x) for x in h1], [int(x) for x in h2])
    assert np.array_equal(bf.bits, expected)
    assert bf.query_many(h1, h2).all()


# ---------------------------------------------------------------------
# Отсутствие ложноотрицательных; фактический FPR
# ---------------------------------------------------------------------


@pytest.mark.parametrize("fpr", FPR_GRID)
def test_bloom_no_false_negatives(fpr):
    assert _filled_bloom(fpr).query_many(*INSERTED).all()


def test_exact_no_false_negatives():
    assert _filled_exact().query_many(*INSERTED).all()


@pytest.mark.parametrize("fpr", FPR_GRID)
def test_bloom_actual_fpr_close_to_target(fpr):
    bf = _filled_bloom(fpr)
    actual = bf.query_many(*ABSENT).mean()
    sigma = math.sqrt(fpr * (1 - fpr) / N_QUERY)
    tol = REL_TOL * fpr + N_SIGMA * sigma
    assert abs(actual - fpr) <= tol, f"ε={fpr}: фактический FPR {actual:.5f}"
    theoretical = bf.metrics()["fpr_theoretical"]
    assert abs(actual - theoretical) <= tol, f"ε={fpr}: {actual:.5f} против fill^k {theoretical:.5f}"


def test_bloom_fpr_below_target_when_underfilled():
    """04 §9.2: в фолдах CV вставок меньше n — фильтр недозаполнен, FPR ниже целевого."""
    fpr = 0.01
    bf = BloomFilter(N_INSERT, fpr)
    bf.insert_many(INSERTED[0][: N_INSERT // 2], INSERTED[1][: N_INSERT // 2])
    assert bf.query_many(*ABSENT).mean() < fpr / 2


def test_exact_no_false_positives():
    es = _filled_exact()
    assert not es.query_many(*ABSENT).any()


# ---------------------------------------------------------------------
# Точная структура
# ---------------------------------------------------------------------


def test_exact_slots_from_load_factor():
    es = ExactSet(N_INSERT, LOAD_FACTOR)
    assert len(es.slots) == math.ceil(N_INSERT / LOAD_FACTOR)
    assert es.slots.dtype == np.uint64


@pytest.mark.parametrize("n,lf", [(0, 0.5), (10, 0.0), (10, 1.0)])
def test_exact_slots_invalid(n, lf):
    with pytest.raises(ValueError):
        exact_slots(n, lf)


def test_exact_duplicates_and_zero():
    es = ExactSet(10, LOAD_FACTOR)
    h1 = np.array([5, 5, 0, 0, 7, 5 + len(es.slots)], dtype=np.uint64)  # последний — коллизия слота с 5
    es.insert_many(h1, np.ones_like(h1))
    metrics = es.metrics()
    assert metrics["n_inserts"] == 6
    assert metrics["n_new"] == 4
    assert metrics["load"] == 3 / len(es.slots)  # h1 = 0 хранится флагом, не в слоте

    queried = np.array([0, 5, 7, 5 + len(es.slots), 6, 5 + 2 * len(es.slots)], dtype=np.uint64)
    assert es.query_many(queried, np.ones_like(queried)).tolist() == [True, True, True, True, False, False]


def test_exact_zero_absent_by_default():
    es = ExactSet(10, LOAD_FACTOR)
    es.insert_many(np.array([3], dtype=np.uint64), np.array([1], dtype=np.uint64))
    assert es.query_many(np.array([0], dtype=np.uint64), np.array([1], dtype=np.uint64)).tolist() == [False]


def test_exact_overflow_raises():
    es = ExactSet(4, LOAD_FACTOR)
    h1 = np.arange(1, len(es.slots) + 1, dtype=np.uint64)
    with pytest.raises(ValueError, match="заполнена"):
        es.insert_many(h1, np.ones_like(h1))


# ---------------------------------------------------------------------
# Метрики
# ---------------------------------------------------------------------

METRIC_KEYS = {
    "structure", "n_capacity", "m", "k", "n_inserts", "n_new",
    "bytes", "bytes_min", "fill", "fpr_theoretical", "slots", "load",
}


def test_bloom_metrics():
    fpr = 0.01
    bf = _filled_bloom(fpr)
    bf.insert_many(*INSERTED)  # повтор: вставки растут, новые — нет
    metrics = bf.metrics()

    assert set(metrics) == METRIC_KEYS
    m, k = bloom_params(N_INSERT, fpr)
    assert (metrics["m"], metrics["k"], metrics["n_capacity"]) == (m, k, N_INSERT)
    assert metrics["bytes"] == m // 8 == bf.bits.nbytes
    assert metrics["n_inserts"] == 2 * N_INSERT
    assert metrics["n_new"] <= N_INSERT  # оценка снизу числа различных
    popcount = sum(bin(int(w)).count("1") for w in bf.bits)
    assert metrics["fill"] == popcount / m
    assert metrics["fpr_theoretical"] == metrics["fill"] ** k
    assert all(math.isnan(metrics[c]) for c in ("bytes_min", "slots", "load"))


def test_exact_metrics():
    es = _filled_exact()
    es.insert_many(*INSERTED)
    metrics = es.metrics()

    assert set(metrics) == METRIC_KEYS
    assert metrics["n_inserts"] == 2 * N_INSERT
    assert metrics["n_new"] == N_INSERT
    assert metrics["slots"] == len(es.slots)
    assert metrics["bytes"] == 8 * len(es.slots)
    assert metrics["bytes_min"] == 8 * N_INSERT
    assert metrics["load"] == N_INSERT / len(es.slots)
    assert all(math.isnan(metrics[c]) for c in ("m", "k", "fill", "fpr_theoretical"))


# ---------------------------------------------------------------------
# Детерминизм и фабрика
# ---------------------------------------------------------------------


def test_deterministic():
    assert np.array_equal(_filled_bloom(0.01).bits, _filled_bloom(0.01).bits)
    assert np.array_equal(_filled_exact().slots, _filled_exact().slots)


@pytest.mark.parametrize("path", [CONFIGS_DIR / "exact.yaml", *BLOOM_CONFIGS])
def test_make_structure_from_config(path):
    config = load_experiment_config(path)
    extra = config["extra_features"]
    structure = make_structure(extra["structure"], N_INSERT, extra["fpr_f"], config)
    assert structure.kind == extra["structure"]
    if structure.kind == "bloom":
        assert (structure.m, structure.k) == bloom_params(N_INSERT, extra["fpr_f"])
    else:
        assert len(structure.slots) == exact_slots(N_INSERT, extra["exact_structure"]["load_factor"])


def test_make_structure_unknown_kind():
    config = copy.deepcopy(EXACT_CONFIG)
    with pytest.raises(ValueError, match="structure"):
        make_structure("cuckoo", 10, 0.01, config)
