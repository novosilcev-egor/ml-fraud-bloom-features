"""Сводные метрики bloom / exact (бэклог bloom, задача 8; src/run_bloom_grid.py, src/bloom_figures.py).

Синтетика: ручные прогоны (конфиг, metrics.json, filters_<split>.csv) во временном каталоге.
Повторные проходы фильтров здесь не проверяются — их счетчики сверяет check_against_saved при запуске."""

import numpy as np
import pandas as pd
import pytest

from src.fpr_check import check_against_saved
from src.run_bloom_grid import (
    FILTER_COLUMNS, auc_table, eps_of, feature_rows, filters_table, lift_forecast, memory_table,
)

BL = {"bl_uid": {"family": "blacklist", "key": "uid"}}


def _run(tmp_path, run_id, structure=None, eps=None, cv=(0.9, 0.9), holdout=None, label_delay=None):
    extra = {} if structure is None else {"structure": structure, "fpr_f": eps or 0.0, "features": BL}
    metrics = {"cv": {"folds": [{"fold": i, "auc": a} for i, a in enumerate(cv)], "auc_mean": float(np.mean(cv))}}
    if holdout is not None:
        metrics["holdout"] = {"auc": holdout}
    run_dir = tmp_path / run_id
    run_dir.mkdir()
    return {"run_id": run_id, "experiment": run_id, "config": {"extra_features": extra}, "dir": run_dir,
            "metrics": metrics, "label_delay": label_delay}


# ---------------------------------------------------------------------
# Прогноз 04 §3.4
# ---------------------------------------------------------------------


def test_lift_forecast_zero_fpr_keeps_lift():
    assert lift_forecast(0.01, 40.0, 0.0) == pytest.approx(40.0)


def test_lift_forecast_matches_notebook_formula():
    """Ноутбук: (precision · fr1 + (1 − precision) · fr0) / fr0."""
    p, fr1, fr0, eps = 0.012, 0.4, 0.01, 0.05
    precision = p / (p + eps * (1 - p))
    expected = (precision * fr1 + (1 - precision) * fr0) / fr0
    assert lift_forecast(p, fr1 / fr0, eps) == pytest.approx(expected)


def test_feature_rows_blacklist_forecast(tmp_path):
    run = _run(tmp_path, "bloom", "bloom", 0.1)
    values = np.array([1, 1, 0, 0, 0, 0, np.nan])
    y = np.array([1, 0, 1, 0, 0, 0, 1])
    metrics = pd.DataFrame({"filter": ["F:uid"], "n_false_positives_eval": [1], "n_negatives_eval": [4]})
    (row,) = feature_rows(pd.DataFrame({"bl_uid": values}), y, metrics, run, "cv_fold_0", {"bl_uid": (0.2, 5.0)})
    assert row["share_1"] == pytest.approx(2 / 6)
    assert row["lift"] == pytest.approx(0.5 / 0.25)
    assert row["fpr_row_eval"] == pytest.approx(0.25)
    assert row["lift_forecast_nominal"] == pytest.approx(lift_forecast(0.2, 5.0, 0.1))
    assert row["lift_forecast_actual"] == pytest.approx(lift_forecast(0.2, 5.0, 0.25))


# ---------------------------------------------------------------------
# Таблица AUC
# ---------------------------------------------------------------------


def test_auc_table_deltas_lb_and_missing_stages(tmp_path):
    base = _run(tmp_path, "baseline", cv=(0.90, 0.92), holdout=0.91)
    naive = _run(tmp_path, "naive", "exact", cv=(0.85, 0.88), holdout=0.86, label_delay="none")
    exact = _run(tmp_path, "exact", "exact", cv=(0.93, 0.94), holdout=0.93, label_delay="block")
    grid = _run(tmp_path, "bloom", "bloom", 0.1, cv=(0.92, 0.95), label_delay="block")
    lb = pd.DataFrame({"run_id": ["baseline", "exact"], "lb_public": [0.90, 0.93], "lb_private": [0.88, 0.89]})
    t = auc_table(base, exact, [naive, exact, grid], lb.set_index("run_id")).set_index("experiment")

    assert list(t.index) == ["baseline", "naive", "exact", "bloom"]
    assert np.isnan(t.at["baseline", "eps"]) and t.at["exact", "eps"] == 0.0
    assert t.at["naive", "label_delay"] == "none"
    assert t.at["bloom", "d_exact_cv_fold_0"] == pytest.approx(-0.01)
    assert t.at["bloom", "d_baseline_cv_fold_1"] == pytest.approx(0.03)
    assert t.at["bloom", "kept_cv_fold_0"] == pytest.approx(2 / 3)
    assert t.at["bloom", "sign_d_exact"] == "−+"
    assert t.at["exact", "d_baseline_lb_private"] == pytest.approx(0.01)
    assert np.isnan(t.at["bloom", "auc_holdout"]) and np.isnan(t.at["naive", "auc_lb_public"])


def test_auc_table_rejects_unknown_leaderboard_run(tmp_path):
    base, exact = _run(tmp_path, "baseline"), _run(tmp_path, "exact", "exact")
    lb = pd.DataFrame({"lb_public": [0.9], "lb_private": [0.9]}, index=pd.Index(["other"], name="run_id"))
    with pytest.raises(ValueError, match="other"):
        auc_table(base, exact, [exact], lb)


# ---------------------------------------------------------------------
# Фильтры и память
# ---------------------------------------------------------------------


def _filters_csv(run, split, bytes_, n_distinct, bytes_min=None):
    pd.DataFrame({
        "split": split, "filter": ["F:uid", "S:uid"], "family": ["F", "S"], "key": "uid",
        "fpr_target": eps_of(run), "structure": run["config"]["extra_features"]["structure"],
        "n_capacity": [100, 400], "m": 0, "k": 0, "n_inserts": 0, "n_new": 0, "bytes": bytes_,
        "bytes_min": bytes_min, "fill": 0.5, "fpr_theoretical": 0.0, "slots": 0, "load": 0.0,
        "n_distinct": n_distinct, "n_queries": 0, "n_negatives": 0, "n_false_positives": 0, "fpr_actual": 0.0,
        "n_queries_eval": 0, "n_negatives_eval": 0, "n_false_positives_eval": 0, "fpr_actual_eval": 0.0,
    }).to_csv(run["dir"] / f"filters_{split}.csv", index=False)


def test_filters_and_memory_tables(tmp_path):
    bloom = _run(tmp_path, "bloom", "bloom", 0.01)
    exact = _run(tmp_path, "exact", "exact")
    for split, n in (("cv_fold_0", [50, 200]), ("cv_fold_1", [80, 300])):
        _filters_csv(bloom, split, [125, 500], n)
        _filters_csv(exact, split, [1600, 6400], n, bytes_min=[8 * x for x in n])
    filters = filters_table([exact, bloom])
    assert list(filters.columns) == list(FILTER_COLUMNS)
    assert len(filters) == 8
    row = filters[(filters["run_id"] == "bloom") & (filters["split"] == "cv_fold_0") & (filters["filter"] == "F:uid")]
    assert row["bits_per_capacity"].iat[0] == pytest.approx(10.0)
    assert row["bits_per_distinct"].iat[0] == pytest.approx(20.0)

    mem = memory_table(filters).set_index(["run_id", "split"])
    assert mem.at[("bloom", "cv_fold_1"), "bytes_total"] == 625
    assert mem.at[("bloom", "cv_fold_1"), "bits_per_capacity"] == pytest.approx(8 * 625 / 500)
    assert np.isnan(mem.at[("bloom", "cv_fold_1"), "bytes_min_total"])
    assert mem.at[("exact", "cv_fold_1"), "bytes_min_total"] == 8 * 380
    assert mem.at[("exact", "cv_fold_1"), "bits_min_per_distinct"] == pytest.approx(64.0)


def test_memory_table_rejects_size_change_between_splits(tmp_path):
    bloom = _run(tmp_path, "bloom", "bloom", 0.01)
    _filters_csv(bloom, "cv_fold_0", [125, 500], [50, 200])
    _filters_csv(bloom, "cv_fold_1", [125, 504], [50, 200])
    with pytest.raises(ValueError, match="размер структуры"):
        memory_table(filters_table([bloom]))


def test_check_against_saved_accepts_nan_fill_of_exact():
    t = pd.DataFrame({"filter": ["F:uid"], "n_inserts": [1], "n_new": [1], "n_queries_eval": [1],
                      "n_negatives_eval": [1], "n_false_positives_eval": [0], "fill": [np.nan]})
    check_against_saved(t, t.copy(), "cv_fold_0")
