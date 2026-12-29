"""Диагностика и график filter_update (бэклог update, задачи U4, U5; 06 §3.2). Логика —
src/run_filter_update_diag.py и src/filter_update_figures.py; параметры — configs/filter_update.yaml.

1. Доли фрода: строки с NaN в признаке не входят в группу; пустая группа — n = 0, доля NaN;
   fraud_share_<g> — доля всего фрода блока в группе (U5), колонки — в конце таблицы.
2. Раскладка строк: train — каждый блок обучающей части и valid — обычный проход модели;
   frozen / updated — только блоки после valid-блока (продленный проход модели / проход updated_pass).
3. Признак диагностики, которого нет в конфиге эксперимента, — ошибка.
4. Реальные данные: продленный проход до valid-блока совпадает с обычным; n_rows / n_fraud блоков пар
   совпадают с auc_by_block.csv (U3); fraud_share_* = n_fraud_* / n_fraud.
5. График-«гантели» (U5): группы — в порядке pairs, подписи и Δ; пара без строки — ошибка; в figure — только path;
   на реальном hypotheses.csv ось X покрывает все точки с запасом, подписи Δ не пересекаются с маркерами."""

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from src import filter_update_figures as fig
from src import run_filter_update as fu
from src import run_filter_update_diag as diag

UPDATE_CFG = fu.load_update_config(fu.DEFAULT_CONFIG_PATH)
CONDITIONS = diag.conditions_of(UPDATE_CFG)
END_BLOCK = fu.end_block_of(UPDATE_CFG)
PAIRS = UPDATE_CFG["pairs"]
SYNTH_BLOCKS = {"cv_fold_0": (2, 3), "cv_fold_1": (3, 4), "cv_fold_2": (4, 5)}

_ANY_CONFIG, _ = fu.experiment_config(UPDATE_CFG["experiments"][next(iter(UPDATE_CFG["experiments"]))]["run_id"])
DATA_PATHS = [Path(_ANY_CONFIG["paths"][f"{part}_transaction"]) for part in ("train", "test")]
requires_data = pytest.mark.skipif(
    not all(p.exists() for p in DATA_PATHS), reason="данные в data/ отсутствуют — не версионируются (CLAUDE.md)"
)


# ---------------------------------------------------------------------
# 1–3. Без данных
# ---------------------------------------------------------------------


def test_group_rates_skip_nan():
    conds = [{"feature": "a", "value": 0}, {"feature": "b", "value": 1}]
    values = np.array([
        [0, 1], [0, np.nan], [np.nan, 1], [1, 0], [0, np.nan],
    ], dtype=np.float64)
    y = np.array([1, 0, 1, 1, 1], dtype=np.float64)
    out = diag.group_rates(values, y, conds, ["a", "b"])
    assert (out["n_a_0"], out["n_fraud_a_0"]) == (3, 2)
    assert out["fraud_rate_a_0"] == pytest.approx(2 / 3)
    assert (out["n_b_1"], out["n_fraud_b_1"]) == (2, 2)
    assert out["fraud_share_a_0"] == pytest.approx(2 / 4)   # фрод блока — 4 строки
    assert out["fraud_share_b_1"] == pytest.approx(2 / 4)

    no_fraud = diag.group_rates(values, np.zeros(5), conds, ["a", "b"])
    assert no_fraud["n_fraud_a_0"] == 0 and np.isnan(no_fraud["fraud_share_a_0"])

    empty = diag.group_rates(np.full((3, 2), np.nan), np.ones(3), conds, ["a", "b"])
    assert empty["n_a_0"] == 0 and np.isnan(empty["fraud_rate_a_0"])


def test_diag_columns_append_shares():
    cols = diag.diag_columns(CONDITIONS)
    tags = [diag.condition_tag(c) for c in CONDITIONS]
    k = len(tags)
    assert cols[-k:] == [f"{diag.SHARE_PREFIX}{t}" for t in tags]
    assert cols[: len(diag.BASE_COLUMNS)] == list(diag.BASE_COLUMNS)
    assert cols[len(diag.BASE_COLUMNS):-k] == [f"{p}{t}" for t in tags for p in ("n_", "n_fraud_", "fraud_rate_")]


@pytest.mark.parametrize("model", ["cv_fold_0", "cv_fold_1"])
def test_layout_roles(model):
    last_train, own_valid = SYNTH_BLOCKS[model]
    layout = diag.diag_layout(model, PAIRS, SYNTH_BLOCKS, END_BLOCK)
    train = [r for r in layout if r[1] == diag.TRAIN]
    valid = [r for r in layout if r[1] == diag.VALID]
    assert [r[0] for r in train] == list(range(last_train + 1))
    assert valid == [(own_valid, diag.VALID, model, None)]
    assert all(r[2] == model and r[3] is None for r in train)
    model_pairs = [p for p in PAIRS if p["model"] == model]
    modes = [r for r in layout if r[1] in fu.MODES]
    assert len(modes) == len(model_pairs) * len(fu.MODES)
    for block, mode, split, pass_end in modes:
        assert block > own_valid
        if mode == fu.FROZEN:
            assert (split, pass_end) == (model, END_BLOCK)
        else:
            (pair,) = [p for p in model_pairs if p["block"] == block]
            assert (split, pass_end) == (pair["updated_pass"], None)
            assert SYNTH_BLOCKS[split][1] == block


def test_unknown_condition_feature_rejected():
    with pytest.raises(ValueError, match="нет в extra_features"):
        diag.check_conditions([{"feature": "bl_nope", "value": 0}], _ANY_CONFIG, "test")


@pytest.mark.parametrize("name", list(UPDATE_CFG["experiments"]))
def test_conditions_declared(name):
    config, _ = fu.experiment_config(UPDATE_CFG["experiments"][name]["run_id"])
    diag.check_conditions(CONDITIONS, config, name)


# ---------------------------------------------------------------------
# 4. Реальные данные
# ---------------------------------------------------------------------


@requires_data
def test_diagnostics_on_real_data():
    frames = fu.load_frames(_ANY_CONFIG)
    auc = pd.read_csv(Path(UPDATE_CFG["out_dir"]) / fu.AUC_OUT)
    for name in UPDATE_CFG["experiments"]:
        ctx = fu.experiment_context(name, UPDATE_CFG, frames)
        table, _ = diag.diagnose_experiment(ctx, UPDATE_CFG)   # внутри — сверка продленного прохода с обычным
        modes = table[table["mode"].isin(fu.MODES)]
        merged = modes.merge(auc, on=["experiment", "model", "block", "mode"], suffixes=("", "_auc"))
        assert len(merged) == len(modes) == len(auc[auc["experiment"] == name])
        assert (merged["n_rows"] == merged["n_rows_auc"]).all() and (merged["n_fraud"] == merged["n_fraud_auc"]).all()
        assert (merged["pass_split"] == merged["pass_split_auc"]).all()
        for c in CONDITIONS:
            t = diag.condition_tag(c)
            assert (table[f"n_{t}"] <= table["n_rows"]).all()
            share = table[f"{diag.SHARE_PREFIX}{t}"]
            assert np.allclose(share, table[f"n_fraud_{t}"] / table["n_fraud"], rtol=0, atol=1e-12)
            assert share.between(0, 1).all()


# ---------------------------------------------------------------------
# 5. График
# ---------------------------------------------------------------------


FIG_LABELS = {"bloom": ("bloom@1%", "bloom"), "exact": ("exact", "exact")}


def _figure_cfg() -> dict:
    return {
        "experiments": {"bloom": {"run_id": "B"}, "exact": {"run_id": "E"}},
        "main_experiment": "bloom",
        "reference": {"bloom_run_id": "B", "baseline_run_id": "BASE"},
        "pairs": list(PAIRS),
    }


def _synthetic_hypotheses(pairs: list[dict]) -> pd.DataFrame:
    rows = []
    for i, p in enumerate(pairs):
        last_train = SYNTH_BLOCKS[p["model"]][0]
        rows.append({
            "model": p["model"], "block": p["block"], "blocks_after_train": p["block"] - last_train,
            "auc_frozen_bloom": 0.90, "auc_updated_bloom": 0.927 - 0.03 * (i == 2), "delta_update_bloom": 0.027 - 0.03 * (i == 2),
            "auc_frozen_exact": 0.91, "auc_updated_exact": 0.93, "delta_update_exact": 0.02,
            "auc_retrain_bloom": 0.95, "auc_retrain_baseline": 0.925,
        })
    return pd.DataFrame(rows)


def _labels(cfg: dict) -> dict:
    return {**FIG_LABELS, "B": ("bloom@1%", "bloom"), "BASE": ("baseline", None)}


def test_figure_data_and_smoke(tmp_path):
    cfg = _figure_cfg()
    hyp = _synthetic_hypotheses(PAIRS).iloc[::-1]   # порядок групп — из pairs, не из таблицы
    groups = fig.figure_data(hyp, cfg, _labels(cfg))
    assert [(g["model"], g["block"]) for g in groups] == [(p["model"], int(p["block"])) for p in PAIRS]
    assert all(g["block"] > SYNTH_BLOCKS[g["model"]][1] for g in groups)   # valid-блоков моделей нет
    g0 = groups[0]
    assert g0["label"] == "fold 0, блок 4 (2-й после обучения)"
    assert [r["name"] for r in g0["rows"]] == ["bloom", "exact"]
    assert [r["role"] for r in g0["rows"]] == ["main", "control"]
    assert g0["refs"] == {"bloom": ("bloom@1%", 0.95), "baseline": ("baseline", 0.925)}
    assert fig.delta_label(g0["rows"][0]["delta"]) == "+0,027"
    assert fig.delta_label(groups[2]["rows"][0]["delta"]) == "−0,003"
    path, objs = fig.plot_dumbbells(groups, tmp_path / "f.png")
    assert path.exists() and path.stat().st_size > 0
    assert len(objs["deltas"]) == 2 * len(PAIRS) and len(objs["headers"]) == len(PAIRS)


def test_figure_pair_missing_rejected():
    cfg = _figure_cfg()
    hyp = _synthetic_hypotheses(PAIRS).iloc[1:]
    with pytest.raises(ValueError, match="строк 0"):
        fig.figure_data(hyp, cfg, _labels(cfg))


def test_figure_config_has_only_path():
    assert set(UPDATE_CFG["figure"]) == {"path"}


HYP_PATH = Path(UPDATE_CFG["out_dir"]) / fu.HYPOTHESES_OUT


@pytest.mark.skipif(not HYP_PATH.exists(), reason="нет hypotheses.csv (U3)")
def test_figure_layout_real(tmp_path):
    """Ось X покрывает все точки с запасом; подписи Δ не пересекаются с маркерами и заголовками групп."""
    hyp = pd.read_csv(HYP_PATH)
    r = UPDATE_CFG["reference"]
    labels = {**{n: fig.run_label(e["run_id"]) for n, e in UPDATE_CFG["experiments"].items()},
              **{r[k]: fig.run_label(r[k]) for k in ("bloom_run_id", "baseline_run_id")}}
    groups = fig.figure_data(hyp, UPDATE_CFG, labels)
    _, objs = fig.plot_dumbbells(groups, tmp_path / "f.png")
    f, ax = objs["fig"], objs["ax"]
    f.canvas.draw()
    renderer = f.canvas.get_renderer()

    lo, hi = ax.get_xlim()
    xs = [p.get_xdata()[0] for p in objs["points"]]
    margin = fig.X_PAD_SHARE * (max(xs) - min(xs)) / 2
    assert lo + margin <= min(xs) and max(xs) <= hi - margin

    points = [p.get_window_extent(renderer) for p in objs["points"]]
    headers = [h.get_window_extent(renderer) for h in objs["headers"]]
    for d in objs["deltas"]:
        box = d.get_window_extent(renderer)
        assert ax.bbox.contains(box.x0, box.y0) and ax.bbox.contains(box.x1, box.y1), d.get_text()
        for other in points + headers:
            assert not box.overlaps(other), f"подпись {d.get_text()} пересекается с маркером/заголовком"
