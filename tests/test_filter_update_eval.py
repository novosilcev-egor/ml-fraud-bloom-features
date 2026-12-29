"""Оценка по блокам (бэклог filter_update, задача U3; 06 §2, §3.1). Логика — через функции
src/run_filter_update.py; параметры — configs/filter_update.yaml.

1. Роли моделей: модель не применяется в сравнении режимов к блокам своей обучающей части
   и к своему valid-блоку; проход «обновляется» и эталон — фолды, у которых блок валидационный
   (синтетические пары без данных; пары конфига — на реальных сплитах).
2. Режим «обновляется»: для строк блока b в F нет меток блока b и позже — смена меток строк
   блоков ≥ b не меняет признаков блока b и состояния фильтров; вставки F — фрод блоков < b;
   ответ точной структуры F на блоке b — членство в множестве ключей фрода блоков < b.
3. Режим «заморожен»: в F нет меток после обучающей части модели — то же для строк после нее.
4. Обучение не вызывается: CatBoostClassifier.fit подменен на ошибку, оценка проходит,
   файлы моделей и число деревьев не меняются."""

import dataclasses
from pathlib import Path

import numpy as np
import pytest
from catboost import CatBoostClassifier

from src import run_filter_update as fu

UPDATE_CFG = fu.load_update_config(fu.DEFAULT_CONFIG_PATH)
END_BLOCK = fu.end_block_of(UPDATE_CFG)
EXPERIMENTS = list(UPDATE_CFG["experiments"])
PAIRS = UPDATE_CFG["pairs"]

_ANY_CONFIG, _ = fu.experiment_config(UPDATE_CFG["experiments"][EXPERIMENTS[0]]["run_id"])
DATA_PATHS = [Path(_ANY_CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]
requires_data = pytest.mark.skipif(
    not all(p.exists() for p in DATA_PATHS), reason="данные в data/ отсутствуют — не версионируются (CLAUDE.md)"
)


# ---------------------------------------------------------------------
# 1. Роли моделей (без данных)
# ---------------------------------------------------------------------

# Фолды скользящего CV: обучающая часть 0..b, valid — b + 1 (02 §6); три фолда, как у прогонов.
SYNTH_BLOCKS = {"cv_fold_0": (2, 3), "cv_fold_1": (3, 4), "cv_fold_2": (4, 5)}
MODELS = list(UPDATE_CFG["experiments"][EXPERIMENTS[0]]["models"])


def test_config_pairs_valid_on_cv_layout():
    fu.check_pairs(PAIRS, SYNTH_BLOCKS, END_BLOCK, MODELS)


@pytest.mark.parametrize(
    "pair, reason",
    [
        ({"model": "cv_fold_0", "block": 2, "updated_pass": "cv_fold_1", "retrain": "cv_fold_1"}, "обучающей части"),
        ({"model": "cv_fold_1", "block": 1, "updated_pass": "cv_fold_1", "retrain": "cv_fold_1"}, "обучающей части"),
        ({"model": "cv_fold_0", "block": 3, "updated_pass": "cv_fold_0", "retrain": "cv_fold_0"}, "режимы совпадают"),
        ({"model": "cv_fold_1", "block": 4, "updated_pass": "cv_fold_1", "retrain": "cv_fold_1"}, "режимы совпадают"),
        ({"model": "cv_fold_0", "block": 4, "updated_pass": "cv_fold_2", "retrain": "cv_fold_1"}, "updated_pass"),
        ({"model": "cv_fold_0", "block": 4, "updated_pass": "cv_fold_1", "retrain": "cv_fold_2"}, "retrain"),
        ({"model": "cv_fold_2", "block": 5, "updated_pass": "cv_fold_2", "retrain": "cv_fold_2"}, "не загружается"),
    ],
)
def test_bad_pairs_rejected(pair, reason):
    with pytest.raises(ValueError, match=reason):
        fu.check_pairs([pair], SYNTH_BLOCKS, END_BLOCK, MODELS)


def test_block_beyond_extended_pass_rejected():
    blocks = {**SYNTH_BLOCKS, "cv_fold_3": (5, 6)}
    pair = {"model": "cv_fold_0", "block": 6, "updated_pass": "cv_fold_3", "retrain": "cv_fold_3"}
    with pytest.raises(ValueError, match="за концом продленного прохода"):
        fu.check_pairs([pair], blocks, 5, MODELS)


# ---------------------------------------------------------------------
# Реальные данные
# ---------------------------------------------------------------------

_cache: dict = {}


def context(name: str) -> fu.ExperimentContext:
    if name not in _cache:
        if "frames" not in _cache:
            _cache["frames"] = fu.load_frames(_ANY_CONFIG)
        _cache[name] = fu.experiment_context(name, UPDATE_CFG, _cache["frames"])
    return _cache[name]


@requires_data
@pytest.mark.parametrize("name", EXPERIMENTS)
def test_config_pairs_valid_on_real_splits(name):
    ctx = context(name)
    fu.check_pairs(PAIRS, ctx.blocks, END_BLOCK, UPDATE_CFG["experiments"][name]["models"])
    for pair in PAIRS:
        last_train, own_valid = ctx.blocks[pair["model"]]
        pos = fu.block_positions(ctx.stream, pair["block"])
        blocks = np.unique(ctx.stream.month_block[pos])
        assert blocks.tolist() == [pair["block"]]
        assert blocks[0] > own_valid > last_train
        # оцениваемые строки не пересекаются ни с обучающей, ни с valid-частью модели
        train_pos, eval_pos = ctx.splits[pair["model"]]
        assert not np.intersect1d(pos, train_pos).size and not np.intersect1d(pos, eval_pos).size


def _flip_from(stream, positions):
    is_fraud = stream.is_fraud.copy()
    is_fraud[positions] = 1.0 - is_fraud[positions]
    return dataclasses.replace(stream, is_fraud=is_fraud)


def _assert_f_labels_before(ctx: fu.ExperimentContext, pair: dict, mode: str, label_block_limit: int):
    """В проходе режима для строк блока pair.block F содержит только метки блоков ≤ label_block_limit."""
    split, pass_end = fu.mode_pass_spec(pair, mode, END_BLOCK)
    stream, block = ctx.stream, pair["block"]
    pos = fu.block_positions(stream, block)
    base = fu.run_split_pass(stream, ctx.splits[split], ctx.config, pass_end)

    later = np.flatnonzero(stream.month_block[: stream.n_train] > label_block_limit)
    flipped = fu.run_split_pass(_flip_from(stream, later), ctx.splits[split], ctx.config, pass_end)
    a, b = base.features.to_numpy()[pos], flipped.features.to_numpy()[pos]
    tag = f"[{ctx.name} / {pair['model']} / блок {block} / {mode}]"
    assert np.array_equal(a, b, equal_nan=True), f"{tag} метки блоков > {label_block_limit} изменили признаки"
    assert base.metrics.equals(flipped.metrics), f"{tag} метки блоков > {label_block_limit} изменили фильтры"

    labeled = np.zeros(stream.n_rows, dtype=bool)
    labeled[: stream.n_train] = stream.month_block[: stream.n_train] <= label_block_limit
    fraud = labeled & (stream.is_fraud == 1)
    metrics = base.metrics.set_index("filter")
    for (family, key), (h1, _, defined) in stream.hashes.filters.items():
        if family != "F":
            continue
        assert metrics.loc[f"F:{key}", "n_inserts"] == int((defined & fraud).sum()), f"{tag} F:{key}"
        exact_answers = base.truth.get((family, key), base.answers[(family, key)])
        members = np.isin(h1[pos], h1[defined & fraud]) & defined[pos]
        assert np.array_equal(exact_answers[pos], members), f"{tag} F:{key}: членство не по меткам блоков ≤ {label_block_limit}"


@requires_data
@pytest.mark.parametrize("name", EXPERIMENTS)
@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: f"{p['model']}-b{p['block']}")
def test_updated_f_has_no_labels_of_block_and_later(name, pair):
    _assert_f_labels_before(context(name), pair, fu.UPDATED, pair["block"] - 1)


@requires_data
@pytest.mark.parametrize("name", EXPERIMENTS)
@pytest.mark.parametrize("pair", PAIRS, ids=lambda p: f"{p['model']}-b{p['block']}")
def test_frozen_f_has_no_labels_after_model_train_part(name, pair):
    ctx = context(name)
    last_train, _ = ctx.blocks[pair["model"]]
    _assert_f_labels_before(ctx, pair, fu.FROZEN, last_train)


@requires_data
def test_no_training(monkeypatch):
    name = EXPERIMENTS[-1]
    ctx = context(name)
    run_dir = ctx.run_dir
    paths = [run_dir / f"model_{s}.cbm" for s in UPDATE_CFG["experiments"][name]["models"]]
    before = {p: (fu.file_sha256(p), p.stat().st_mtime_ns) for p in paths}

    calls = []

    def forbidden_fit(self, *args, **kwargs):
        calls.append(1)
        raise AssertionError("CatBoostClassifier.fit вызван в filter_update")

    monkeypatch.setattr(CatBoostClassifier, "fit", forbidden_fit)
    table, info = fu.evaluate_experiment(ctx, UPDATE_CFG)

    assert not calls
    assert len(table) == len(PAIRS) * len(fu.MODES)
    for p in paths:
        assert (fu.file_sha256(p), p.stat().st_mtime_ns) == before[p], f"{p} изменился"
    for split, m in info["models"].items():
        assert m["tree_count"] == CatBoostClassifier().load_model(m["path"]).tree_count_
