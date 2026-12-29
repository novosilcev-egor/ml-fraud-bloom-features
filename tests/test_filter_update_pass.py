"""Продление прохода за valid-блок (бэклог filter_update, задача U2; 06 §2, режим «заморожен»).

Реальные данные: поток prepare_filter_stream (кеш хешей тот же, что у прогонов), сплиты пайплайна,
конфиги bloom@1% и exact, конец продленного прохода — configs/filter_update.yaml.

1. При end_block по умолчанию проход бит в бит совпадает с проходом до задачи U2: эталон
   tests/golden/filter_pass_fingerprint.json снят на коде до правки (все проходы обоих экспериментов).
2. Продленный проход на отрезке до конца valid-блока бит в бит совпадает с обычным.
3. В продленном проходе F после обучающей части не пополняется: число вставок то же, что
   у обычного, и равно числу фродовых строк обучающей части; у exact ответ F на продлении —
   членство ключа в множестве ключей этих строк.
4. S продленного прохода фолда на блоке b совпадает с S прохода фолда, у которого блок b —
   валидационный (fold b−3), включая признаки ctx_*.

Тест на утечки для продленной части — tests/test_leakage.py."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_config, load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_features import FilterStream, pipeline_splits, prepare_filter_stream, stream_masks
from src.filter_pass import FilterPass, run_filter_pass

CONFIGS_DIR = Path("configs")
EXPERIMENT_CONFIGS = {
    name: load_experiment_config(CONFIGS_DIR / f"{name}.yaml") for name in ("bloom_eps0.01", "exact")
}
UPDATE_CONFIG_PATH = CONFIGS_DIR / "filter_update.yaml"
GOLDEN_PATH = Path("tests/golden/filter_pass_fingerprint.json")
CV_PREFIX = "cv_fold_"
EXTENDED_FOLDS = ("cv_fold_0", "cv_fold_1")   # модели сравнения режимов (06 §3.1)

_ANY = next(iter(EXPERIMENT_CONFIGS.values()))
DATA_PATHS = [Path(_ANY["paths"][f"{part}_transaction"]) for part in ("train", "test")]
requires_data = pytest.mark.skipif(
    not all(p.exists() for p in DATA_PATHS), reason="данные в data/ отсутствуют — не версионируются (CLAUDE.md)"
)


# ---------------------------------------------------------------------
# Поток и проходы
# ---------------------------------------------------------------------

_cache: dict = {}


def real_stream(name: str) -> tuple[FilterStream, dict]:
    """Поток и сплиты пайплайна (позиции в потоке) для эксперимента name."""
    if name not in _cache:
        config = EXPERIMENT_CONFIGS[name]
        if "frames" not in _cache:
            _cache["frames"] = {
                part: build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
                for part in ("train", "test")
            }
        frames = _cache["frames"]
        stream = prepare_filter_stream(frames["train"], frames["test"], config)
        _cache[name] = (stream, pipeline_splits(frames["train"], stream, config))
    return _cache[name]


def run_split(stream: FilterStream, positions: tuple, config: dict, **kwargs) -> FilterPass:
    train_mask, eval_mask = stream_masks(stream, *positions)
    return run_filter_pass(
        stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config, **kwargs
    )


def end_block() -> int:
    return int(load_config(UPDATE_CONFIG_PATH)["frozen_pass"]["end_block"])


# ---------------------------------------------------------------------
# Отпечаток прохода (эталон снимается этой же функцией на коде до U2)
# ---------------------------------------------------------------------


def _sha(a: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(a).tobytes()).hexdigest()


def pass_fingerprint(result: FilterPass) -> dict:
    return {
        "answers": {f"{f}:{k}": _sha(a) for (f, k), a in result.answers.items()},
        "truth": {f"{f}:{k}": _sha(a) for (f, k), a in result.truth.items()},
        "features": {c: _sha(result.features[c].to_numpy(dtype=np.float64)) for c in result.features.columns},
        "features_columns": list(result.features.columns),
        "metrics": hashlib.sha256(result.metrics.to_csv(index=False).encode()).hexdigest(),
    }


def all_fingerprints() -> dict:
    """Эксперимент → сплит → отпечаток прохода при параметрах по умолчанию."""
    out = {}
    for name, config in EXPERIMENT_CONFIGS.items():
        stream, splits = real_stream(name)
        out[name] = {split: pass_fingerprint(run_split(stream, pos, config)) for split, pos in splits.items()}
    return out


# ---------------------------------------------------------------------
# 1. По умолчанию — бит в бит как до U2
# ---------------------------------------------------------------------


@requires_data
@pytest.mark.skipif(not GOLDEN_PATH.exists(), reason=f"нет эталона {GOLDEN_PATH}")
@pytest.mark.parametrize("name", list(EXPERIMENT_CONFIGS))
def test_default_matches_pre_u2_golden(name):
    with open(GOLDEN_PATH, encoding="utf-8") as f:
        golden = json.load(f)[name]
    stream, splits = real_stream(name)
    assert set(splits) == set(golden), (sorted(splits), sorted(golden))
    for split, positions in splits.items():
        got = pass_fingerprint(run_split(stream, positions, EXPERIMENT_CONFIGS[name]))
        assert got == golden[split], f"[{name} / {split}] проход по умолчанию изменился"


# ---------------------------------------------------------------------
# 2–4. Продленный проход
# ---------------------------------------------------------------------


def _normal_end(stream: FilterStream, positions: tuple) -> int:
    return int(positions[1].max()) + 1


def _extended_end(stream: FilterStream) -> int:
    return int(np.searchsorted(stream.month_block, end_block(), side="right"))


@requires_data
@pytest.mark.parametrize("name", list(EXPERIMENT_CONFIGS))
@pytest.mark.parametrize("fold", EXTENDED_FOLDS)
def test_extended_prefix_matches_normal(name, fold):
    config = EXPERIMENT_CONFIGS[name]
    stream, splits = real_stream(name)
    normal = run_split(stream, splits[fold], config)
    extended = run_split(stream, splits[fold], config, end_block=end_block())
    end, ext_end = _normal_end(stream, splits[fold]), _extended_end(stream)
    assert ext_end > end

    for filt in normal.answers:
        assert extended.answers[filt].shape == (ext_end,)
        assert np.array_equal(extended.answers[filt][:end], normal.answers[filt]), filt
    for filt in normal.truth:
        assert np.array_equal(extended.truth[filt][:end], normal.truth[filt]), filt

    a, b = extended.features.to_numpy()[:end], normal.features.to_numpy()[:end]
    differ = int((~((a == b) | (np.isnan(a) & np.isnan(b)))).any(axis=1).sum())
    assert differ == 0, f"[{name} / {fold}] {differ} строк до конца valid-блока различаются"
    assert not np.isnan(extended.features.to_numpy()[end:ext_end]).all()
    assert np.isnan(extended.features.to_numpy()[ext_end:]).all()


@requires_data
@pytest.mark.parametrize("name", list(EXPERIMENT_CONFIGS))
@pytest.mark.parametrize("fold", EXTENDED_FOLDS)
def test_extended_f_not_updated_after_train(name, fold):
    config = EXPERIMENT_CONFIGS[name]
    stream, splits = real_stream(name)
    train_pos = splits[fold][0]
    normal = run_split(stream, splits[fold], config).metrics.set_index("filter")
    extended = run_split(stream, splits[fold], config, end_block=end_block())
    ext_metrics = extended.metrics.set_index("filter")
    end, ext_end = _normal_end(stream, splits[fold]), _extended_end(stream)

    in_train = np.zeros(stream.n_rows, dtype=bool)
    in_train[train_pos] = True
    fraud = stream.is_fraud == 1
    for (family, key), (h1, _, defined) in stream.hashes.filters.items():
        if family != "F":
            continue
        filt = f"F:{key}"
        expected = int((defined & in_train & fraud).sum())
        assert ext_metrics.loc[filt, "n_inserts"] == normal.loc[filt, "n_inserts"] == expected, filt
        assert ext_metrics.loc[filt, "n_new"] == normal.loc[filt, "n_new"], filt
        # ответ точной структуры на продлении — членство в множестве ключей обучающей части
        exact_answers = extended.truth.get((family, key), extended.answers[(family, key)])
        members = np.isin(h1[end:ext_end], h1[defined & in_train & fraud]) & defined[end:ext_end]
        assert np.array_equal(exact_answers[end:ext_end], members), filt


@requires_data
@pytest.mark.parametrize("name", list(EXPERIMENT_CONFIGS))
@pytest.mark.parametrize("fold", EXTENDED_FOLDS)
def test_extended_s_matches_fold_validated_on_block(name, fold):
    config = EXPERIMENT_CONFIGS[name]
    stream, splits = real_stream(name)
    extended = run_split(stream, splits[fold], config, end_block=end_block())
    own_block = int(stream.month_block[splits[fold][1]].max())
    partners = {
        int(stream.month_block[pos[1]].max()): split
        for split, pos in splits.items()
        if split.startswith(CV_PREFIX)
    }
    ctx = [c for c, spec in config["extra_features"]["features"].items() if spec["family"] == "context"]
    blocks = range(own_block + 1, end_block() + 1)
    assert len(blocks) > 0

    for block in blocks:
        partner = partners[block]
        other = run_split(stream, splits[partner], config)
        rows = np.flatnonzero(stream.month_block == block)
        assert np.array_equal(rows, np.sort(splits[partner][1])), "valid-блок фолда-партнера ≠ блок"
        for filt, ans in other.answers.items():
            if filt[0] != "S":
                continue
            assert np.array_equal(extended.answers[filt][rows], ans[rows]), (block, partner, filt)
            if filt in other.truth:
                assert np.array_equal(extended.truth[filt][rows], other.truth[filt][rows]), (block, partner, filt)
        a, b = extended.features[ctx].to_numpy()[rows], other.features[ctx].to_numpy()[rows]
        assert np.array_equal(a, b, equal_nan=True), (block, partner)
