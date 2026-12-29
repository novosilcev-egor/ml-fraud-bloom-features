"""Стоп-критерий FPR (бэклог bloom, задача 7; src/fpr_check.py, src/run_fpr_check.py).

Синтетика — ручные FilterPass с известными ответами и проход bloom на случайном потоке.
Реальные данные — прогон 7b bloom_eps0.01_20260929_123453 против golden-таблицы, снятой
независимым расчетом отчета 7b (55/55 проверок пройдено)."""

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src.config import load_experiment_config
from src.filter_pass import FilterPass
from src.fpr_check import OUTPUT_COLUMNS, apply_verdicts, check_against_saved, split_fpr_counts
from src.hashing import FilterHashes
from src.run_fpr_check import experiment_of, fpr_check_run, run_config

from tests.test_filter_pass import BLOOM_CONFIG, _hashes, _random_stream, _run

GOLDEN_RUN_ID = "bloom_eps0.01_20260929_123453"
GOLDEN_PATH = Path(f"tests/golden/fpr_check_{GOLDEN_RUN_ID}.csv")
ALPHA = BLOOM_CONFIG["fpr_check"]["alpha"]

F_CID, S_CID = ("F", "cid"), ("S", "cid")


# ---------------------------------------------------------------------
# Ручной проход: ключи A, A, A, B, C на eval; истина — «нет» везде
# ---------------------------------------------------------------------


def _manual_pass(f_answers, s_answers, truth=None, eval_mask=None):
    keys = np.array([1, 1, 1, 2, 3], dtype=np.uint64)
    n = keys.shape[0]
    arrays = (keys, keys * np.uint64(7) + np.uint64(1), np.ones(n, dtype=bool))
    hashes = FilterHashes(np.arange(n), {F_CID: arrays, S_CID: arrays})
    truth = np.zeros(n, dtype=bool) if truth is None else np.asarray(truth)
    metrics = pd.DataFrame(
        [
            {"filter": "F:cid", "family": "F", "key": "cid", "m": 64, "k": 2, "fill": 0.5},
            {"filter": "S:cid", "family": "S", "key": "cid", "m": 64, "k": 2, "fill": 0.5},
        ]
    )
    result = FilterPass(
        features=pd.DataFrame(),
        answers={F_CID: np.asarray(f_answers), S_CID: np.asarray(s_answers)},
        truth={F_CID: truth, S_CID: truth},
        metrics=metrics,
    )
    eval_mask = np.ones(n, dtype=bool) if eval_mask is None else np.asarray(eval_mask)
    return result, hashes, eval_mask


def _row(counts, name):
    return counts.set_index("filter").loc[name]


def test_f_counts_distinct_keys():
    result, hashes, eval_mask = _manual_pass(
        f_answers=[True, True, True, False, False], s_answers=[True, True, True, False, False]
    )
    counts = split_fpr_counts(result, hashes, eval_mask, "s")
    f, s = _row(counts, "F:cid"), _row(counts, "S:cid")
    assert (f.unit, f.n, f.n_fp, f.n_negative_rows, f.n_fp_rows) == ("keys", 3, 1, 5, 3)
    assert (s.unit, s.n, s.n_fp, s.n_negative_rows, s.n_fp_rows) == ("rows", 5, 3, 5, 3)


def test_only_eval_negatives_counted():
    result, hashes, eval_mask = _manual_pass(
        f_answers=[True, True, True, True, False],
        s_answers=[True, True, True, True, False],
        truth=[False, False, False, True, False],        # B действительно в структуре
        eval_mask=[False, True, True, True, True],       # первая строка — train
    )
    f = _row(split_fpr_counts(result, hashes, eval_mask, "s"), "F:cid")
    assert (f.n, f.n_fp, f.n_negative_rows, f.n_fp_rows) == (2, 1, 3, 2)


def test_f_non_constant_answer_raises():
    result, hashes, eval_mask = _manual_pass(f_answers=[True, False, True, False, False], s_answers=[False] * 5)
    with pytest.raises(ValueError, match="непостоянен"):
        split_fpr_counts(result, hashes, eval_mask, "s")


def test_exact_pass_rejected():
    result, hashes, eval_mask = _manual_pass(f_answers=[False] * 5, s_answers=[False] * 5)
    result.truth = {}
    with pytest.raises(ValueError, match="только для прохода bloom"):
        split_fpr_counts(result, hashes, eval_mask, "s")


# ---------------------------------------------------------------------
# Вердикты
# ---------------------------------------------------------------------


def _counts(rows):
    """rows: (family, n, n_fp); fill^k = 0.01 у всех."""
    return pd.DataFrame(
        [
            {"split": "s", "filter": f"{fam}:k{i}", "family": fam, "key": f"k{i}", "m": 64, "k": 1, "fill": 0.01,
             "unit": "keys" if fam == "F" else "rows", "n": n, "n_fp": fp, "n_negative_rows": n, "n_fp_rows": fp}
            for i, (fam, n, fp) in enumerate(rows)
        ]
    )


def test_verdicts_two_sided_for_f_upper_for_s():
    t = apply_verdicts(
        _counts([("F", 10_000, 100), ("F", 10_000, 0), ("F", 10_000, 300), ("S", 10_000, 0), ("S", 10_000, 300)]),
        BLOOM_CONFIG,
    )
    assert list(t["passed"]) == [True, False, False, True, False]
    assert list(t.columns) == list(OUTPUT_COLUMNS)


def test_bonferroni_over_all_checks():
    t = apply_verdicts(_counts([("F", 1000, 10)] * 4), BLOOM_CONFIG)
    assert (t["n_checks"] == 4).all()
    assert np.allclose(t["alpha"], ALPHA / 4)
    # более строгий уровень — более широкий интервал
    wide = apply_verdicts(_counts([("F", 1000, 10)] * 40), BLOOM_CONFIG)
    assert (wide["lo"].iat[0] <= t["lo"].iat[0]) and (wide["hi"].iat[0] >= t["hi"].iat[0])


def test_unknown_correction_raises():
    config = copy.deepcopy(BLOOM_CONFIG)
    config["fpr_check"]["correction"] = "holm"
    with pytest.raises(ValueError, match="correction"):
        apply_verdicts(_counts([("F", 100, 1)]), config)


def test_empty_negatives_raise():
    with pytest.raises(ValueError, match="нет отрицательных"):
        apply_verdicts(_counts([("F", 0, 0)]), BLOOM_CONFIG)


# ---------------------------------------------------------------------
# Сверка с сохраненным проходом и проход bloom на случайном потоке
# ---------------------------------------------------------------------


def _random_bloom_pass():
    keys, is_fraud, train_mask, eval_mask = _random_stream()
    return _run(keys, is_fraud, train_mask, eval_mask, config=BLOOM_CONFIG), _hashes(keys, BLOOM_CONFIG), eval_mask


def test_random_stream_counts_consistent_with_metrics():
    result, hashes, eval_mask = _random_bloom_pass()
    counts = split_fpr_counts(result, hashes, eval_mask, "s").set_index("filter")
    metrics = result.metrics.set_index("filter")
    assert (counts["n_negative_rows"] == metrics["n_negatives_eval"]).all()
    assert (counts["n_fp_rows"] == metrics["n_false_positives_eval"]).all()
    f = counts[counts["family"] == "F"]
    assert (f["n"] <= f["n_negative_rows"]).all() and (f["n_fp"] <= f["n_fp_rows"]).all()
    s = counts[counts["family"] == "S"]
    assert (s["n"] == s["n_negative_rows"]).all()


def test_check_against_saved():
    result, _, _ = _random_bloom_pass()
    saved = result.metrics.copy()
    saved["fill"] = saved["fill"] + 1e-17        # потеря последнего знака в CSV допустима
    check_against_saved(result.metrics, saved, "s")
    saved.loc[0, "n_false_positives_eval"] += 1
    with pytest.raises(ValueError, match="не совпадает"):
        check_against_saved(result.metrics, saved, "s")


def test_run_id_to_config():
    assert experiment_of(GOLDEN_RUN_ID) == "bloom_eps0.01"
    assert run_config(GOLDEN_RUN_ID)["experiment"] == "bloom_eps0.01"
    with pytest.raises(ValueError, match="только для прогонов bloom"):
        run_config("exact_20260929_104752")
    with pytest.raises(ValueError, match="формате"):
        experiment_of("bloom_eps0.01")


# ---------------------------------------------------------------------
# Реальные данные: прогон 7b
# ---------------------------------------------------------------------


def test_golden_run_7b():
    data = [Path(BLOOM_CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]
    run_dir = Path(BLOOM_CONFIG["paths"]["runs_dir"]) / GOLDEN_RUN_ID
    if not all(p.exists() for p in data) or not run_dir.exists():
        pytest.skip("данные в data/ или каталог прогона 7b отсутствуют — не версионируются (CLAUDE.md)")

    got = fpr_check_run(GOLDEN_RUN_ID, run_config(GOLDEN_RUN_ID))
    expected = pd.read_csv(GOLDEN_PATH)
    keys = ["split", "filter"]
    merged = expected.merge(got, on=keys, how="outer", suffixes=("_exp", "_got"), indicator=True)
    assert (merged["_merge"] == "both").all(), "набор проверок отличается от golden"
    for col in ("unit", "n", "n_fp", "n_negative_rows", "n_fp_rows", "passed"):
        assert (merged[f"{col}_exp"] == merged[f"{col}_got"]).all(), col
    assert len(got) == 55 and got["passed"].all()
