"""Проход построения признаков на фильтрах (04_entities_eda, §3, §5, §6, §9.4; бэклог bloom, задача 5).

Эталон — симуляции 04 на точных структурах (ячейки 31, 79, 92), перенесенные дословно; они
мгновенно пополняют F, поэтому сравнение с ними — в режиме label_delay.mode = none (это же
фиксирует, что режим none бит в бит повторяет проход до задачи 6a). Режим block (§9.4, правило 2) —
против эталона с буфером меток, определения «F строки блока b — метки блоков < b» и golden.
Синтетика — строки ключей → настоящие хеши src/hashing.py."""

import copy
from collections import deque
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.capacity import filter_capacities
from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_diagnostics import train_vs_eval
from src.filter_features import FilterStream
from src.filter_pass import run_filter_pass, stream_hashes
from src.hashing import FilterHashes, build_filter_hashes, filter_names, filter_seed, hash_keys
from src.keys import build_keys
from src.run_filter_diag import pipeline_splits, split_diagnostics, with_label_delay
from src.splits import month_block

from tests.test_keys import FILTER_EXPERIMENT_CONFIGS
from tests.test_pipeline_integration import synthetic_stream
from tests.test_structures import REL_TOL

CONFIGS_DIR = Path("configs")
EXACT_CONFIG = load_experiment_config(CONFIGS_DIR / "exact.yaml")
BLOOM_CONFIG = load_experiment_config(CONFIGS_DIR / "bloom_eps0.01.yaml")
EXACT_NONE = with_label_delay(EXACT_CONFIG, "none")      # мгновенные метки — как симуляции 04
BLOOM_NONE = with_label_delay(BLOOM_CONFIG, "none")
EXTRA = EXACT_CONFIG["extra_features"]
ND = EXTRA["key_undefined"]
SEP = EXTRA["key_separator"]
TARGET = EXACT_CONFIG["features"]["target"]
FEATURES = list(EXTRA["features"])


# ---------------------------------------------------------------------
# 04_entities_eda, ячейки 31, 79, 92 — дословно
# ---------------------------------------------------------------------


def simulate_bl(df, key_col):
    """Time-aware признак черного списка на точных структурах: query-then-update."""
    frauded = set()
    keys = df[key_col].to_numpy()
    fraud = df['isFraud'].to_numpy()
    is_train = df['isTrain'].to_numpy()

    bl = np.full(len(df), np.nan)

    for i in range(len(df)):
        k = keys[i]
        if k == 'ND':
            continue
        bl[i] = k in frauded
        if is_train[i] and fraud[i] == 1:
            frauded.add(k)
    return bl


def simulate_ctx(df, base_col, pair_col):
    """Признак «знакомая сущность в новом контексте».
    Определён только для уже виденных сущностей: 1 — контекст новый, 0 — контекст знакомый.
    Для первой транзакции сущности — NaN."""
    seen_base, seen_pair = set(), set()
    base = df[base_col].to_numpy()
    pair = df[pair_col].to_numpy()
    ctx = np.full(len(df), np.nan)

    for i in range(len(df)):
        b, p = base[i], pair[i]
        if b == 'ND':
            continue
        if p != 'ND' and b in seen_base:          # запрос
            ctx[i] = p not in seen_pair
        seen_base.add(b)                          # обновление — всегда, когда база определена
        if p != 'ND':
            seen_pair.add(p)
    return ctx


def simulate_wl(df, key_col):
    """Time-aware белый список: виденная сущность без фродовой истории."""
    seen, frauded = set(), set()
    keys = df[key_col].to_numpy()
    fraud = df['isFraud'].to_numpy()
    is_train = df['isTrain'].to_numpy()
    wl = np.full(len(df), np.nan)

    for i in range(len(df)):
        k = keys[i]
        if k == 'ND':
            continue
        wl[i] = (k in seen) and (k not in frauded)   # запрос
        seen.add(k)                                   # обновление
        if is_train[i] and fraud[i] == 1:
            frauded.add(k)
    return wl


def _notebook_features(keys: pd.DataFrame, is_fraud: np.ndarray, is_train: np.ndarray, config: dict) -> pd.DataFrame:
    """Признаки конфига по симуляциям 04; isTrain — строки, метки которых пополняют F."""
    df = keys.assign(isFraud=is_fraud, isTrain=is_train)
    out = {}
    for name, spec in config["extra_features"]["features"].items():
        if spec["family"] == "blacklist":
            out[name] = simulate_bl(df, spec["key"])
        elif spec["family"] == "context":
            out[name] = simulate_ctx(df, spec["base"], spec["pair"])
        else:
            out[name] = simulate_wl(df, spec["key"])
    return pd.DataFrame(out)


# ---------------------------------------------------------------------
# Синтетика
# ---------------------------------------------------------------------


def _compose(*parts) -> str:
    return ND if any(p is None or p == ND for p in parts) else SEP.join(str(p) for p in parts)


def _keys_from_components(rows: list[tuple]) -> pd.DataFrame:
    """rows: (card1, addr1, d1norm, email, device); None — пустой компонент."""
    out = []
    for card, addr, d1, email, dev in rows:
        cid, caid = _compose(card), _compose(card, addr)
        uid = _compose(card, addr, d1)
        out.append(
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
    return pd.DataFrame(out)


def _hashes(keys: pd.DataFrame, config: dict = EXACT_CONFIG) -> FilterHashes:
    filters = {
        (family, key): hash_keys(keys[key], filter_seed(family, key, config), ND)
        for family, key in filter_names(config)
    }
    return FilterHashes(np.arange(len(keys), dtype=np.int64), filters)


def _capacities(hashes: FilterHashes, is_fraud: np.ndarray, config: dict) -> dict:
    """Емкости как в проходе для сабмита: F — все размеченные фродовые строки, S — все строки."""
    empty = FilterHashes(hashes.transaction_id[:0], {n: tuple(a[:0] for a in arrs) for n, arrs in hashes.filters.items()})
    return filter_capacities(hashes, empty, is_fraud, config)


def _run(keys, is_fraud, train_mask, eval_mask, config=EXACT_NONE, capacity_fraud=None, blocks=None):
    """blocks — MonthBlock по потоку; по умолчанию весь поток — один блок."""
    hashes = _hashes(keys, config)
    fraud_for_capacity = is_fraud if capacity_fraud is None else capacity_fraud
    caps = _capacities(hashes, fraud_for_capacity, config)
    blocks = np.zeros(len(keys), dtype=np.int64) if blocks is None else blocks
    return run_filter_pass(hashes, is_fraud, train_mask, eval_mask, blocks, caps, config)


def _random_blocks(n_rows: int, seed: int, n_blocks: int = 6) -> np.ndarray:
    """Неубывающие блоки случайной длины."""
    return np.sort(np.random.default_rng(seed).integers(0, n_blocks, n_rows))


def _random_stream(n_rows: int = 5000, seed: int = 0):
    rng = np.random.default_rng(seed)

    def pick(pool, p_missing):
        return [None if rng.random() < p_missing else pool[i] for i in rng.integers(0, len(pool), n_rows)]

    cards = pick([f"c{i}" for i in range(60)], 0.02)
    addrs = pick(list(range(8)), 0.1)
    d1s = pick(list(range(40)), 0.1)
    emails = pick(["gmail.com", "yahoo.com", "hotmail.com", "aol.com"], 0.15)
    devs = pick([f"dev{i}" for i in range(15)], 0.6)
    keys = _keys_from_components(list(zip(cards, addrs, d1s, emails, devs)))

    n_train = int(n_rows * 0.7)
    is_fraud = (rng.random(n_rows) < 0.05).astype(float)
    is_fraud[n_train:] = np.nan    # «test»
    train_mask = np.arange(n_rows) < n_train
    return keys, is_fraud, train_mask, ~train_mask


def _assert_frames_equal(got: pd.DataFrame, expected: pd.DataFrame):
    assert list(got.columns) == list(expected.columns)
    for col in got.columns:
        a, b = got[col].to_numpy(), expected[col].to_numpy()
        mismatch = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        assert not mismatch.any(), f"{col}: {int(mismatch.sum())} расхождений, первая строка {np.flatnonzero(mismatch)[0]}"


# ---------------------------------------------------------------------
# 1. Golden
# ---------------------------------------------------------------------

# (card1, addr1, d1norm, email, device), метка; строки 0–5 — обучающая часть, 6–9 — валидационная
GOLDEN_ROWS = [
    (("A", 1, 5, "g", "X"), 1),
    (("A", 1, 5, "g", "X"), 0),
    (("A", 2, 7, "y", None), 0),
    (("B", 1, 5, None, "X"), 0),
    ((None, 1, 5, "g", "X"), 1),   # все ключи ND: метка никуда не попадает
    (("A", 2, 7, "g", "Y"), 1),
    (("A", 2, 7, "y", "Y"), 0),
    (("B", 1, 5, None, "X"), 0),
    (("C", 1, 1, "g", "X"), 1),    # фрод в валидационной части — в F не попадает
    (("C", 1, 1, "g", "X"), 0),
]
N = np.nan
GOLDEN_EXPECTED = {
    "bl_cid":        [0, 1, 1, 0, N, 1, 1, 0, 0, 0],
    "bl_caid":       [0, 1, 0, 0, N, 0, 1, 0, 0, 0],
    "bl_uid":        [0, 1, 0, 0, N, 0, 1, 0, 0, 0],
    "bl_cid_dev":    [0, 1, N, 0, N, 0, 1, 0, 0, 0],
    "bl_caid_dev":   [0, 1, N, 0, N, 0, 1, 0, 0, 0],
    "ctx_cid_email": [N, 0, 1, N, N, 0, 0, N, N, 0],
    "ctx_caid_dev":  [N, 0, N, N, N, 1, 0, 0, N, 0],
    "ctx_uid_dev":   [N, 0, N, N, N, 1, 0, 0, N, 0],
    "wl_cid":        [0, 0, 0, 0, N, 0, 0, 1, 0, 1],
    "wl_caid":       [0, 0, 0, 0, N, 1, 0, 1, 0, 1],
    "wl_uid":        [0, 0, 0, 0, N, 1, 0, 1, 0, 1],
}


def _golden():
    keys = _keys_from_components([r for r, _ in GOLDEN_ROWS])
    is_fraud = np.array([y for _, y in GOLDEN_ROWS], dtype=float)
    train_mask = np.arange(len(keys)) < 6
    return keys, is_fraud, train_mask, ~train_mask


@pytest.mark.parametrize("config", [EXACT_NONE, BLOOM_NONE], ids=["exact", "bloom_eps0.01"])
def test_golden(config):
    result = _run(*_golden(), config=config)
    expected = pd.DataFrame(GOLDEN_EXPECTED, dtype=float)[FEATURES]
    if config is BLOOM_NONE:
        # на 10 строках ложных срабатываний быть не должно; иначе сравнение неинформативно
        assert all(np.array_equal(result.answers[n], result.truth[n]) for n in result.answers)
    _assert_frames_equal(result.features, expected)


def test_golden_matches_notebook():
    keys, is_fraud, train_mask, eval_mask = _golden()
    expected = _notebook_features(keys, is_fraud, train_mask, EXACT_NONE)
    _assert_frames_equal(pd.DataFrame(GOLDEN_EXPECTED, dtype=float)[FEATURES], expected)


# ---------------------------------------------------------------------
# 2. Совпадение с 04 на синтетике
# ---------------------------------------------------------------------


def test_matches_notebook_on_random_stream():
    keys, is_fraud, train_mask, eval_mask = _random_stream()
    result = _run(keys, is_fraud, train_mask, eval_mask)
    _assert_frames_equal(result.features, _notebook_features(keys, is_fraud, train_mask, EXACT_NONE))


def test_matches_notebook_with_frozen_labels():
    """Сплит внутри размеченного потока: метки валидационной части в F не попадают."""
    keys, _, _, _ = _random_stream(seed=1)
    rng = np.random.default_rng(1)
    is_fraud = (rng.random(len(keys)) < 0.05).astype(float)
    train_mask = np.arange(len(keys)) < len(keys) // 2
    eval_mask = ~train_mask
    result = _run(keys, is_fraud, train_mask, eval_mask)
    _assert_frames_equal(result.features, _notebook_features(keys, is_fraud, train_mask, EXACT_NONE))


# ---------------------------------------------------------------------
# 3–4. Заморозка F, S без меток
# ---------------------------------------------------------------------


def test_labels_outside_train_part_do_not_matter():
    keys, _, _, _ = _random_stream(seed=2)
    rng = np.random.default_rng(2)
    is_fraud = (rng.random(len(keys)) < 0.05).astype(float)
    train_mask = np.arange(len(keys)) < 3000
    eval_mask = (np.arange(len(keys)) >= 3000) & (np.arange(len(keys)) < 4000)
    flipped = is_fraud.copy()
    flipped[~train_mask] = 1 - flipped[~train_mask]

    a = _run(keys, is_fraud, train_mask, eval_mask, capacity_fraud=np.ones(len(keys)))
    b = _run(keys, flipped, train_mask, eval_mask, capacity_fraud=np.ones(len(keys)))
    _assert_frames_equal(a.features, b.features)
    for name in a.answers:
        assert np.array_equal(a.answers[name], b.answers[name]), name


def test_f_inserts_only_train_part_frauds():
    keys, _, _, _ = _random_stream(seed=3)
    rng = np.random.default_rng(3)
    is_fraud = (rng.random(len(keys)) < 0.05).astype(float)
    train_mask = np.arange(len(keys)) < 3000
    eval_mask = ~train_mask
    result = _run(keys, is_fraud, train_mask, eval_mask)
    metrics = result.metrics.set_index("filter")
    for family, key in filter_names(EXACT_CONFIG):
        defined = (keys[key] != ND).to_numpy()
        if family == "F":
            rows = defined & train_mask & (is_fraud == 1)
            assert metrics.loc[f"F:{key}", "n_inserts"] == rows.sum(), key
            assert metrics.loc[f"F:{key}", "n_distinct"] == keys.loc[rows, key].nunique(), key
        else:
            assert metrics.loc[f"S:{key}", "n_inserts"] == defined.sum(), key


def test_s_ignores_labels():
    keys, is_fraud, train_mask, eval_mask = _random_stream(seed=4)
    inverted = np.where(np.isnan(is_fraud), np.nan, 1 - is_fraud)
    a = _run(keys, is_fraud, train_mask, eval_mask, capacity_fraud=np.ones(len(keys)))
    b = _run(keys, inverted, train_mask, eval_mask, capacity_fraud=np.ones(len(keys)))
    for name in a.answers:
        if name[0] == "S":
            assert np.array_equal(a.answers[name], b.answers[name]), name


# ---------------------------------------------------------------------
# 5. Обрыв прохода на конце валидационной части
# ---------------------------------------------------------------------


def test_pass_stops_at_end_of_eval_part():
    keys, is_fraud, _, _ = _random_stream(seed=5)
    is_fraud = np.nan_to_num(is_fraud)
    idx = np.arange(len(keys))
    train_mask = idx < 2000
    short_eval = (idx >= 2000) & (idx < 3000)
    long_eval = idx >= 2000

    short = _run(keys, is_fraud, train_mask, short_eval)
    full = _run(keys, is_fraud, train_mask, long_eval)
    _assert_frames_equal(short.features.iloc[:3000], full.features.iloc[:3000])
    assert short.features.iloc[3000:].isna().all().all()
    assert all(len(a) == 3000 for a in short.answers.values())
    s_inserts = short.metrics.set_index("filter").loc["S:cid", "n_inserts"]
    assert s_inserts == (keys["cid"].iloc[:3000] != ND).sum()


# ---------------------------------------------------------------------
# 6–7. bloom vs exact (правило 8), фактический FPR
# ---------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["none", "block"])
@pytest.mark.parametrize("config_path", sorted(CONFIGS_DIR.glob("bloom_eps*.yaml")), ids=lambda p: p.stem)
def test_bloom_shadow_equals_exact(config_path, mode):
    config = with_label_delay(load_experiment_config(config_path), mode)
    stream = _random_stream(seed=6)
    blocks = _random_blocks(len(stream[0]), seed=6)
    exact = _run(*stream, config=with_label_delay(EXACT_CONFIG, mode), blocks=blocks)
    bloom = _run(*stream, config=config, blocks=blocks)

    assert not exact.truth
    diverged = np.zeros(len(stream[0]), dtype=bool)
    for name in exact.answers:
        truth, ans = bloom.truth[name], bloom.answers[name]
        assert np.array_equal(truth, exact.answers[name]), name
        assert not (truth & ~ans).any(), f"{name}: ложноотрицательный ответ фильтра"
        diverged |= ans != truth

    em, bm = exact.metrics.set_index("filter"), bloom.metrics.set_index("filter")
    assert (em["n_distinct"] == bm["n_distinct"]).all()
    assert (em["n_inserts"] == bm["n_inserts"]).all()
    assert (bm["n_new"] <= bm["n_distinct"]).all()

    for col in FEATURES:
        a, b = exact.features[col].to_numpy(), bloom.features[col].to_numpy()
        differs = ~((a == b) | (np.isnan(a) & np.isnan(b)))
        assert not (differs & ~diverged).any(), col


def test_fpr_actual_counts():
    stream = _random_stream(seed=7)
    config = with_label_delay(load_experiment_config(CONFIGS_DIR / "bloom_eps0.3.yaml"), "none")
    bloom = _run(*stream, config=config)
    exact = _run(*stream)
    eval_mask = stream[3]
    metrics = bloom.metrics.set_index("filter")
    for (family, key), ans in bloom.answers.items():
        truth = bloom.truth[(family, key)]
        queried = (stream[0][key] != ND).to_numpy()
        for suffix, rows in (("", queried), ("_eval", queried & eval_mask)):
            neg = rows & ~truth
            row = metrics.loc[f"{family}:{key}"]
            assert row[f"n_negatives{suffix}"] == neg.sum()
            assert row[f"n_false_positives{suffix}"] == (neg & ans).sum()
            expected = (neg & ans).sum() / neg.sum() if neg.any() else np.nan   # нет отрицательных — FPR не определен
            assert row[f"fpr_actual{suffix}"] == pytest.approx(expected, nan_ok=True)
        assert row["fpr_target"] == config["extra_features"]["fpr_f" if family == "F" else "fpr_s"]
    assert (exact.metrics["fpr_actual"] == 0).all()
    assert exact.metrics["fpr_target"].isna().all()


# ---------------------------------------------------------------------
# 7a. Блочная задержка меток (04 §9.4, правило 2)
# ---------------------------------------------------------------------


def _reference_delayed(keys, is_fraud, train_mask, eval_mask, blocks, config) -> pd.DataFrame:
    """Эталон режима block: метка строки обучающей части лежит в буфере и попадает в множество F,
    когда поток доходит до строки более позднего блока или до валидационной части.
    S не зависит от меток — ctx по симуляции 04 как есть."""
    df = keys.assign(isFraud=is_fraud, isTrain=train_mask)
    eval_start = int(np.flatnonzero(eval_mask)[0])
    out = {}
    for name, spec in config["extra_features"]["features"].items():
        if spec["family"] == "context":
            out[name] = simulate_ctx(df, spec["base"], spec["pair"])
            continue
        values = df[spec["key"]].to_numpy()
        frauded, seen, pending = set(), set(), deque()   # буфер в порядке потока: блоки неубывают
        col = np.full(len(df), np.nan)
        for i in range(len(df)):
            while pending and (i >= eval_start or pending[0][0] < blocks[i]):
                frauded.add(pending.popleft()[1])
            k = values[i]
            if k == ND:
                continue
            if spec["family"] == "blacklist":
                col[i] = k in frauded
            else:
                col[i] = (k in seen) and (k not in frauded)
                seen.add(k)
            if train_mask[i] and is_fraud[i] == 1:
                pending.append((blocks[i], k))
        out[name] = col
    return pd.DataFrame(out)


# (card1, addr1, d1norm, email, device), метка, MonthBlock; строки 0–6 — обучающая часть,
# 7–9 — валидационная: начинается посреди блока 1 (как holdout), метки блока 1 выпускаются на строке 7
BLOCK_GOLDEN_ROWS = [
    (("A", 1, 5, "g", "X"), 1, 0),
    (("A", 1, 5, "g", "X"), 0, 0),   # метка строки 0 — того же блока: в F ее еще нет
    (("B", 1, 5, "g", "X"), 1, 0),
    (("A", 2, 5, "g", "X"), 0, 1),   # блок 1: метки блока 0 уже в F
    (("B", 1, 5, "g", "X"), 0, 1),
    (("C", 1, 5, "g", "X"), 1, 1),
    (("C", 1, 5, "g", "X"), 0, 1),   # метка строки 5 — того же блока
    (("C", 1, 5, "g", "X"), 0, 1),   # eval: F содержит все метки обучающей части
    (("D", 1, 5, "g", "X"), 1, 2),   # фрод в eval — в F не попадает
    (("D", 1, 5, "g", "X"), 0, 2),
]
BLOCK_GOLDEN_EXPECTED = {
    "bl_cid":  [0, 0, 0, 1, 1, 0, 0, 1, 0, 0],
    "bl_caid": [0, 0, 0, 0, 1, 0, 0, 1, 0, 0],
    "wl_cid":  [0, 1, 0, 0, 0, 0, 1, 0, 0, 1],
}
BLOCK_GOLDEN_EXPECTED_NONE = {           # те же строки с мгновенными метками
    "bl_cid":  [0, 1, 0, 1, 1, 0, 1, 1, 0, 0],
    "bl_caid": [0, 1, 0, 0, 1, 0, 1, 1, 0, 0],
    "wl_cid":  [0, 0, 0, 0, 0, 0, 0, 0, 0, 1],
}


def _block_golden():
    keys = _keys_from_components([r for r, _, _ in BLOCK_GOLDEN_ROWS])
    is_fraud = np.array([y for _, y, _ in BLOCK_GOLDEN_ROWS], dtype=float)
    blocks = np.array([b for _, _, b in BLOCK_GOLDEN_ROWS], dtype=np.int64)
    train_mask = np.arange(len(keys)) < 7
    return keys, is_fraud, train_mask, ~train_mask, blocks


@pytest.mark.parametrize("config", [EXACT_CONFIG, BLOOM_CONFIG], ids=["exact", "bloom_eps0.01"])
def test_block_golden(config):
    keys, is_fraud, train_mask, eval_mask, blocks = _block_golden()
    result = _run(keys, is_fraud, train_mask, eval_mask, config=config, blocks=blocks)
    instant = _run(keys, is_fraud, train_mask, eval_mask, config=with_label_delay(config, "none"), blocks=blocks)
    if config is BLOOM_CONFIG:
        assert all(np.array_equal(result.answers[n], result.truth[n]) for n in result.answers)
    columns = list(BLOCK_GOLDEN_EXPECTED)
    _assert_frames_equal(result.features[columns], pd.DataFrame(BLOCK_GOLDEN_EXPECTED, dtype=float))
    _assert_frames_equal(instant.features[columns], pd.DataFrame(BLOCK_GOLDEN_EXPECTED_NONE, dtype=float))


def test_block_golden_matches_reference():
    keys, is_fraud, train_mask, eval_mask, blocks = _block_golden()
    expected = _reference_delayed(keys, is_fraud, train_mask, eval_mask, blocks, EXACT_CONFIG)
    _assert_frames_equal(pd.DataFrame(BLOCK_GOLDEN_EXPECTED, dtype=float), expected[list(BLOCK_GOLDEN_EXPECTED)])


def _block_layouts(n_rows: int, blocks: np.ndarray) -> dict:
    idx = np.arange(n_rows)
    last = blocks.max()
    return {
        # holdout: обучающая часть обрывается посреди блока, eval — до конца потока
        "holdout": (idx < int(n_rows * 0.7), idx >= int(n_rows * 0.7)),
        # фолд CV: обучение — блоки <= last-2, eval — блок last-1, поток обрывается до конца
        "cv_fold": (blocks <= last - 2, blocks == last - 1),
    }


@pytest.mark.parametrize("layout", ["holdout", "cv_fold"])
@pytest.mark.parametrize("seed", [10, 11])
def test_block_matches_reference_on_random_stream(layout, seed):
    keys, _, _, _ = _random_stream(seed=seed)
    n = len(keys)
    is_fraud = (np.random.default_rng(seed).random(n) < 0.05).astype(float)
    blocks = _random_blocks(n, seed)
    train_mask, eval_mask = _block_layouts(n, blocks)[layout]
    end = int(np.flatnonzero(eval_mask)[-1]) + 1

    result = _run(keys, is_fraud, train_mask, eval_mask, config=EXACT_CONFIG, blocks=blocks)
    expected = _reference_delayed(keys, is_fraud, train_mask, eval_mask, blocks, EXACT_CONFIG)
    _assert_frames_equal(result.features.iloc[:end], expected.iloc[:end])
    assert result.features.iloc[end:].isna().all().all()


def test_block_f_holds_only_earlier_blocks():
    """Определение правила 2 перебором: для строки обучающей части блока b ответ F — «ключ среди
    фродовых строк обучающей части блоков < b»; на eval — «среди всех фродовых строк обучающей части»."""
    keys, _, _, _ = _random_stream(n_rows=1500, seed=12)
    n = len(keys)
    is_fraud = (np.random.default_rng(12).random(n) < 0.1).astype(float)
    blocks = _random_blocks(n, seed=12)
    idx = np.arange(n)
    train_mask, eval_mask = idx < 1100, idx >= 1100
    result = _run(keys, is_fraud, train_mask, eval_mask, config=EXACT_CONFIG, blocks=blocks)

    labeled = train_mask & (is_fraud == 1)
    for family, key in filter_names(EXACT_CONFIG):
        if family != "F":
            continue
        column = keys[key].to_numpy()
        answers = result.answers[(family, key)]
        for i in np.flatnonzero(column != ND):
            visible = labeled & (idx < i) & ((blocks < blocks[i]) | eval_mask[i])
            assert answers[i] == (column[i] in set(column[visible])), f"F:{key}, строка {i}"


def test_block_keeps_s_context_and_final_state():
    """Задержка касается только F: ответы S, ctx_* и состояние всех фильтров на конце прохода
    совпадают с режимом none."""
    keys, _, _, _ = _random_stream(seed=13)
    n = len(keys)
    is_fraud = (np.random.default_rng(13).random(n) < 0.05).astype(float)
    blocks = _random_blocks(n, seed=13)
    train_mask, eval_mask = _block_layouts(n, blocks)["holdout"]
    for config in (EXACT_CONFIG, BLOOM_CONFIG):
        block = _run(keys, is_fraud, train_mask, eval_mask, config=config, blocks=blocks)
        instant = _run(keys, is_fraud, train_mask, eval_mask, config=with_label_delay(config, "none"), blocks=blocks)
        for name in block.answers:
            if name[0] == "S":
                assert np.array_equal(block.answers[name], instant.answers[name]), name
        ctx = [c for c in FEATURES if c.startswith("ctx_")]
        _assert_frames_equal(block.features[ctx], instant.features[ctx])
        state = ["filter", "n_inserts", "n_new", "n_distinct", "fill"]
        assert block.metrics[state].equals(instant.metrics[state])
        # на eval F одинаков в обоих режимах
        f_features = [c for c in FEATURES if not c.startswith("ctx_")]
        _assert_frames_equal(block.features.loc[eval_mask, f_features], instant.features.loc[eval_mask, f_features])
        assert not block.features.loc[train_mask, f_features].equals(instant.features.loc[train_mask, f_features])


# ---------------------------------------------------------------------
# 8. Ошибки
# ---------------------------------------------------------------------


def _golden_hashes_and_caps(config=EXACT_CONFIG):
    keys, is_fraud, train_mask, eval_mask = _golden()
    hashes = _hashes(keys, config)
    blocks = np.zeros(len(keys), dtype=np.int64)
    return hashes, is_fraud, train_mask, eval_mask, blocks, _capacities(hashes, is_fraud, config)


def test_overlapping_masks_raise():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="пересекаются"):
        run_filter_pass(hashes, y, tr, ev | tr, blocks, caps, EXACT_CONFIG)


def test_train_after_eval_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="не по времени"):
        run_filter_pass(hashes, y, ev, tr, blocks, caps, EXACT_CONFIG)


def test_empty_eval_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="пуста"):
        run_filter_pass(hashes, y, tr, np.zeros_like(ev), blocks, caps, EXACT_CONFIG)


def test_unlabeled_train_row_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    y = y.copy()
    y[0] = np.nan
    with pytest.raises(ValueError, match="без метки"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, EXACT_CONFIG)


def test_length_mismatch_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="is_fraud"):
        run_filter_pass(hashes, y[:-1], tr, ev, blocks, caps, EXACT_CONFIG)


def test_unknown_feature_family_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["features"]["nv_cid"] = {"family": "novelty", "key": "cid"}
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="неизвестное семейство"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, config)


def test_feature_on_undeclared_filter_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    config["extra_features"]["features"]["bl_uid_dev"] = {"family": "blacklist", "key": "uid_dev"}
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="F:uid_dev"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, config)


def test_unknown_label_delay_mode_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="label_delay.mode"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, with_label_delay(EXACT_CONFIG, "instant"))


def test_missing_label_delay_raises():
    config = copy.deepcopy(EXACT_CONFIG)
    del config["extra_features"]["label_delay"]
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="label_delay.mode"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, config)


def test_decreasing_month_block_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    blocks = blocks.copy()
    blocks[0] = 1
    with pytest.raises(ValueError, match="month_block убывает"):
        run_filter_pass(hashes, y, tr, ev, blocks, caps, EXACT_CONFIG)


def test_month_block_length_mismatch_raises():
    hashes, y, tr, ev, blocks, caps = _golden_hashes_and_caps()
    with pytest.raises(ValueError, match="month_block"):
        run_filter_pass(hashes, y, tr, ev, blocks[:-1], caps, EXACT_CONFIG)

# ---------------------------------------------------------------------
# 9. Все конфиги bloom/exact
# ---------------------------------------------------------------------


@pytest.mark.parametrize("config_path", FILTER_EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_features_follow_config(config_path):
    config = load_experiment_config(config_path)
    result = _run(*_random_stream(seed=8), config=config)
    assert list(result.features.columns) == list(config["extra_features"]["features"])
    assert (result.features.dtypes == np.float64).all()
    values = result.features.to_numpy()
    assert np.isin(values[~np.isnan(values)], [0.0, 1.0]).all()
    assert result.metrics["filter"].tolist() == [f"{f}:{k}" for f, k in filter_names(config)]



@pytest.mark.parametrize("config_path", FILTER_EXPERIMENT_CONFIGS, ids=lambda p: p.stem)
def test_label_delay_block_in_all_configs(config_path):
    """Бэклог 6a: рабочий режим всех конфигов bloom/exact — блочная задержка меток."""
    assert load_experiment_config(config_path)["extra_features"]["label_delay"]["mode"] == "block"

def test_stream_hashes_concatenates_parts():
    keys, _, _, _ = _random_stream(n_rows=100, seed=9)
    whole = _hashes(keys)
    train = _hashes(keys.iloc[:60].reset_index(drop=True))
    test = _hashes(keys.iloc[60:].reset_index(drop=True))
    joined = stream_hashes(train, test)
    for name in whole.filters:
        for a, b in zip(joined.filters[name], whole.filters[name]):
            assert np.array_equal(a, b), name


# ---------------------------------------------------------------------
# 10. Реальные данные
# ---------------------------------------------------------------------


@pytest.fixture(scope="module")
def real_stream():
    paths = [Path(EXACT_CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]
    if not all(p.exists() for p in paths):
        pytest.skip("данные в data/ отсутствуют — не версионируются (CLAUDE.md)")
    frames = {
        part: build_candidate_features(sort_by_transaction_dt(load_split(EXACT_CONFIG, part)), EXACT_CONFIG)
        for part in ("train", "test")
    }
    hashes = {part: build_filter_hashes(frames[part], EXACT_CONFIG) for part in frames}
    y_train = frames["train"][TARGET].to_numpy(dtype=float)

    keys = pd.concat([build_keys(frames[p], EXACT_CONFIG) for p in ("train", "test")], ignore_index=True)
    stream = FilterStream(
        hashes=stream_hashes(hashes["train"], hashes["test"]),
        is_fraud=np.concatenate([y_train, np.full(len(frames["test"]), np.nan)]),
        month_block=np.concatenate([month_block(frames[p], EXACT_CONFIG).to_numpy(dtype=np.int64) for p in ("train", "test")]),
        train_index=frames["train"].index,
        test_index=frames["test"].index,
        capacities=filter_capacities(hashes["train"], hashes["test"], y_train, EXACT_CONFIG),
    )
    return stream, keys, frames["train"]


def _submit_pass(stream: FilterStream, config: dict):
    train_mask = np.arange(stream.n_rows) < stream.n_train
    result = run_filter_pass(
        stream.hashes, stream.is_fraud, train_mask, ~train_mask, stream.month_block, stream.capacities, config
    )
    return train_mask, result


def test_matches_notebook_on_real_data(real_stream):
    stream, keys, _ = real_stream
    train_mask, result = _submit_pass(stream, EXACT_NONE)
    _assert_frames_equal(result.features, _notebook_features(keys, stream.is_fraud, train_mask, EXACT_NONE))


def test_block_matches_reference_on_real_data(real_stream):
    stream, keys, _ = real_stream
    train_mask, result = _submit_pass(stream, EXACT_CONFIG)
    expected = _reference_delayed(keys, stream.is_fraud, train_mask, ~train_mask, stream.month_block, EXACT_CONFIG)
    _assert_frames_equal(result.features, expected)


@pytest.mark.parametrize("mode", ["none", "block"])
def test_bloom_on_real_data(real_stream, mode):
    stream, _, _ = real_stream
    _, exact = _submit_pass(stream, with_label_delay(EXACT_CONFIG, mode))
    _, bloom = _submit_pass(stream, with_label_delay(BLOOM_CONFIG, mode))
    for name in exact.answers:
        assert np.array_equal(bloom.truth[name], exact.answers[name]), name
    metrics = bloom.metrics.set_index("filter")
    assert metrics["n_distinct"].to_dict() == {f"{f}:{k}": n for (f, k), n in stream.capacities.items()}
    assert (metrics["fpr_actual"] <= metrics["fpr_target"] * (1 + REL_TOL)).all(), metrics[["fpr_target", "fpr_actual"]]


LIFT_FAMILIES = ("bl_", "wl_")          # признаки на F — их касается задержка меток
LIFT_KEY_FEATURES = ("bl_uid", "wl_uid")


def test_block_brings_train_lift_closer_to_eval(real_stream):
    """Бэклог 6a: на реальных сплитах с метками (holdout, фолды CV), exact — разрыв lift между
    обучающей и валидационной частями |log(lift_train / lift_eval)| при block меньше, чем при none:
    в среднем по bl_*/wl_* в каждом сплите и отдельно для bl_uid и wl_uid."""
    stream, _, train_df = real_stream
    splits = {name: s for name, s in pipeline_splits(train_df, stream, EXACT_CONFIG).items() if name != "submit"}
    gap = {}
    for mode in ("none", "block"):
        table = split_diagnostics(stream, splits, with_label_delay(EXACT_CONFIG, mode))
        table = table[table["feature"].str.startswith(LIFT_FAMILIES)].set_index(["split", "feature"])
        gap[mode] = np.abs(np.log(table["lift_ratio_train_to_eval"]))
        assert gap[mode].notna().all(), gap[mode]

    mean = {mode: g.groupby(level="split").mean() for mode, g in gap.items()}
    assert (mean["block"] < mean["none"]).all(), pd.DataFrame(mean)
    for feature in LIFT_KEY_FEATURES:
        by_split = {mode: g.xs(feature, level="feature") for mode, g in gap.items()}
        assert (by_split["block"] < by_split["none"]).all(), (feature, pd.DataFrame(by_split))


# ---------------------------------------------------------------------
# 10. Продление прохода за valid-блок (бэклог update, задача U2; 06 §2)
# ---------------------------------------------------------------------
# Синтетический поток из 6 равных блоков: обучающая часть — блоки 0–1, валидационная — блок 2,
# продление — до блока 3 или 4 (строки за eval внутри train, как у фолдов CV).

_EXT_N_TRAIN, _EXT_N_TEST = 5000, 1000


def _ext_setup(config):
    stream = synthetic_stream(_EXT_N_TRAIN, _EXT_N_TEST, config, seed=3)
    train_mask = stream.month_block <= 1
    eval_mask = stream.month_block == 2
    args = (stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config)
    return stream, train_mask, eval_mask, args


def _assert_pass_prefix(got, expected, end):
    for name in expected.answers:
        assert np.array_equal(got.answers[name][:end], expected.answers[name][:end]), name
    for name in expected.truth:
        assert np.array_equal(got.truth[name][:end], expected.truth[name][:end]), name
    _assert_frames_equal(got.features.iloc[:end], expected.features.iloc[:end])


@pytest.mark.parametrize("config", [EXACT_CONFIG, BLOOM_CONFIG], ids=["exact", "bloom"])
def test_end_block_of_eval_equals_default(config):
    _, _, eval_mask, args = _ext_setup(config)
    default = run_filter_pass(*args)
    explicit = run_filter_pass(*args, end_block=2)
    end = int(np.flatnonzero(eval_mask)[-1]) + 1
    assert all(a.shape == (end,) for a in explicit.answers.values())
    _assert_pass_prefix(explicit, default, end)
    _assert_frames_equal(explicit.features, default.features)
    assert explicit.metrics.equals(default.metrics)


@pytest.mark.parametrize("config", [EXACT_CONFIG, BLOOM_CONFIG], ids=["exact", "bloom"])
def test_extended_pass_prefix_and_causality(config):
    stream, _, eval_mask, args = _ext_setup(config)
    normal = run_filter_pass(*args)
    to_3 = run_filter_pass(*args, end_block=3)
    to_4 = run_filter_pass(*args, end_block=4)
    end = int(np.flatnonzero(eval_mask)[-1]) + 1
    end_3 = int(np.flatnonzero(stream.month_block == 3)[-1]) + 1
    end_4 = int(np.flatnonzero(stream.month_block == 4)[-1]) + 1
    assert all(a.shape == (end_4,) for a in to_4.answers.values())
    _assert_pass_prefix(to_4, normal, end)        # до конца valid-блока — как обычный проход
    _assert_pass_prefix(to_4, to_3, end_3)        # продление на блок 4 не меняет блок 3
    assert np.isnan(to_4.features.to_numpy()[end_4:]).all()
    assert not np.isnan(to_4.features.to_numpy()[end:end_4]).all()


@pytest.mark.parametrize("config", [EXACT_CONFIG, BLOOM_CONFIG], ids=["exact", "bloom"])
def test_extended_pass_f_frozen_s_updated(config):
    stream, train_mask, eval_mask, args = _ext_setup(config)
    normal = run_filter_pass(*args).metrics.set_index("filter")
    extended = run_filter_pass(*args, end_block=4)
    metrics = extended.metrics.set_index("filter")
    end = int(np.flatnonzero(eval_mask)[-1]) + 1
    end_4 = int(np.flatnonzero(stream.month_block == 4)[-1]) + 1
    fraud = stream.is_fraud == 1
    for (family, key), (h1, _, defined) in stream.hashes.filters.items():
        name = f"{family}:{key}"
        if family == "F":
            inserted = defined & train_mask & fraud
            assert metrics.loc[name, "n_inserts"] == normal.loc[name, "n_inserts"] == int(inserted.sum()), name
            exact = extended.truth.get((family, key), extended.answers[(family, key)])
            members = np.isin(h1[end:end_4], h1[inserted]) & defined[end:end_4]
            assert np.array_equal(exact[end:end_4], members), name
        else:
            assert metrics.loc[name, "n_inserts"] == int(defined[:end_4].sum()), name
            assert normal.loc[name, "n_inserts"] == int(defined[:end].sum()), name


def test_end_block_before_eval_raises():
    _, _, _, args = _ext_setup(EXACT_CONFIG)
    with pytest.raises(ValueError, match="раньше блока последней строки"):
        run_filter_pass(*args, end_block=1)


def test_end_block_missing_raises():
    _, _, _, args = _ext_setup(EXACT_CONFIG)
    with pytest.raises(ValueError, match="нет строк этого блока"):
        run_filter_pass(*args, end_block=99)
