"""Сводные метрики bloom против exact и baseline (бэклог bloom, задачи 7c и 8) по сохраненным прогонам.

* bloom_grid/auc.csv — AUC по фолдам CV, CV-mean, holdout и LB (public / private) для baseline,
  наивного exact (без задержки меток, если передан), exact и точек сетки; разности с exact и baseline,
  их знаки по фолдам и доля сохраненного прироста exact над baseline: (AUC − baseline) / (exact − baseline);
* bloom_grid/feature_diff.csv — доля строк eval фолда, где признак bloom отличается от exact (NaN = NaN),
  и доля строк, где отличается хоть один признак;
* bloom_grid/lift_<признак>.csv — lift признака на eval фолда и прогноз 04 §3.4 на фактическом
  построчном FPR его фильтра F на eval (выборка из bloom_features.csv);
* bloom_grid/importance.csv — по сплитам: доля новых признаков в сумме важности, доля и ранг каждого;
* bloom_filters.csv — фильтр × ε × сплит из filters_<split>.csv прогонов (без пересчета) + бит на элемент;
* bloom_memory.csv — суммарная память фильтров по прогону и сплиту;
* bloom_features.csv — признак × ε × фолд CV на eval: доля срабатываний, fraud rate, lift; для bl_* —
  прогноз 04 §3.4 на номинальном ε и на фактическом построчном FPR:
  precision = p / (p + fpr · (1 − p)), lift = precision · L + (1 − precision), p и L — exact того же фолда;
* figures/*.png — графики (src/bloom_figures.py).

Модели не обучаются: AUC и важность — из reports/runs/<run_id>/, признаки — повторными проходами
фильтров по фолдам CV (как в run_fpr_check), счетчики каждого прохода сверяются с filters_<split>.csv."""

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.bloom_figures import DEFAULT_MEMORY_SPLIT, make_figures
from src.capacity import LABELED_FAMILIES
from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_features import pipeline_splits, prepare_filter_stream, stream_masks
from src.filter_pass import _required_filters, run_filter_pass
from src.fpr_check import check_against_saved
from src.run_fpr_check import CONFIGS_DIR, experiment_of

(_F,) = LABELED_FAMILIES

OUT_SUBDIR = "bloom_grid"
FILTERS_OUT = "bloom_filters.csv"
MEMORY_OUT = "bloom_memory.csv"
FEATURES_OUT = "bloom_features.csv"
CV_PREFIX = "cv_fold_"
HOLDOUT = "holdout"
LB_COLUMNS = ("lb_public", "lb_private")
BLACKLIST = "blacklist"
BITS_PER_BYTE = 8
DEFAULT_LIFT_FEATURE = "bl_uid"
DEFAULT_NOISE_EPS = 0.001
DEFAULT_NOISE_SPLIT = "cv_fold_2"
NAIVE_LABEL_DELAY = "none"

FILTER_COLUMNS = (
    "run_id", "experiment", "structure", "eps", "split", "filter", "family", "key", "n_capacity", "m", "k",
    "n_inserts", "n_new", "n_distinct", "bytes", "bytes_min", "slots", "load", "fill", "fpr_theoretical",
    "fpr_actual", "n_negatives_eval", "n_false_positives_eval", "fpr_actual_eval",
    "bits_per_capacity", "bits_per_distinct",
)


def load_run(run_id: str, structure: str | None, label_delay: str | None = None) -> dict:
    """Конфиг и metrics.json прогона; structure — ожидаемая extra_features.structure (None — baseline).
    label_delay — режим задержки меток, если конфиг прогона с тех пор изменен (наивный exact)."""
    config = load_experiment_config(CONFIGS_DIR / f"{experiment_of(run_id)}.yaml")
    extra = config["extra_features"]
    got = extra.get("structure")
    if got != structure:
        raise ValueError(f"{run_id}: structure = {got!r}, ожидалось {structure!r}")
    if label_delay is None and "label_delay" in extra:
        label_delay = extra["label_delay"]["mode"]
    run_dir = Path(config["paths"]["runs_dir"]) / run_id
    metrics = json.loads((run_dir / "metrics.json").read_text())
    return {"run_id": run_id, "experiment": config["experiment"], "config": config, "dir": run_dir,
            "metrics": metrics, "label_delay": label_delay}


def eps_of(run: dict) -> float:
    """Номинальный ε черных списков: 0 у exact, NaN у baseline."""
    extra = run["config"]["extra_features"]
    if "structure" not in extra:
        return np.nan
    return extra["fpr_f"] if extra["structure"] == "bloom" else 0.0


def scores(run: dict, leaderboard: pd.DataFrame) -> pd.Series:
    """AUC по фолдам CV, CV-mean, holdout и LB; NaN — стадии не было."""
    cv = run["metrics"]["cv"]
    folds = {f"{CV_PREFIX}{f['fold']}": f["auc"] for f in cv["folds"]}
    holdout = run["metrics"].get(HOLDOUT, {}).get("auc", np.nan)
    lb = {c: leaderboard.at[run["run_id"], c] if run["run_id"] in leaderboard.index else np.nan for c in LB_COLUMNS}
    return pd.Series({**folds, "mean": cv["auc_mean"], HOLDOUT: holdout, **lb})


def auc_table(baseline: dict, exact: dict, runs: list[dict], leaderboard: pd.DataFrame) -> pd.DataFrame:
    """runs — все прогоны, кроме baseline (наивный exact, exact, сетка); строки в порядке [baseline, *runs]."""
    unknown = set(leaderboard.index) - {r["run_id"] for r in [baseline, *runs]}
    if unknown:
        raise ValueError(f"в таблице LB прогоны, которых нет среди аргументов: {sorted(unknown)}")
    base, ref = scores(baseline, leaderboard), scores(exact, leaderboard)
    folds = [c for c in ref.index if c.startswith(CV_PREFIX)]
    rows = []
    for run in [baseline, *runs]:
        auc = scores(run, leaderboard)
        row = {"experiment": run["experiment"], "run_id": run["run_id"], "eps": eps_of(run),
               "label_delay": run["label_delay"]}
        for col in auc.index:
            row[f"auc_{col}"] = auc[col]
            row[f"d_exact_{col}"] = auc[col] - ref[col]
            row[f"d_baseline_{col}"] = auc[col] - base[col]
            row[f"kept_{col}"] = (auc[col] - base[col]) / (ref[col] - base[col])
        row["sign_d_exact"] = "".join("+" if auc[f] > ref[f] else "−" for f in folds)
        row["sign_d_baseline"] = "".join("+" if auc[f] > base[f] else "−" for f in folds)
        rows.append(row)
    return pd.DataFrame(rows)


def importance_table(runs: list[dict], features: tuple[str, ...] | None = None) -> pd.DataFrame:
    """Все importance_<split>.csv прогонов; features — по умолчанию все признаки extra_features."""
    rows = []
    for run in runs:
        new = list(run["config"]["extra_features"]["features"])
        for path in sorted(run["dir"].glob("importance_*.csv")):
            table = pd.read_csv(path).set_index("feature")
            share = table["importance"] / table["importance"].sum()
            rank = share.rank(ascending=False, method="min").astype(int)
            row = {
                "experiment": run["experiment"],
                "eps": eps_of(run),
                "split": path.stem.removeprefix("importance_"),
                "n_features": len(table),
                "share_new": share[new].sum(),
            }
            for f in features or new:
                row[f"{f}_share"], row[f"{f}_rank"] = share[f], rank[f]
            rows.append(row)
    return pd.DataFrame(rows)


def filters_table(runs: list[dict]) -> pd.DataFrame:
    """Конкатенация filters_<split>.csv прогонов как есть + бит на элемент (на ёмкость и на вставленные)."""
    frames = []
    for run in runs:
        for path in sorted(run["dir"].glob("filters_*.csv")):
            t = pd.read_csv(path)
            t.insert(0, "run_id", run["run_id"])
            t.insert(1, "experiment", run["experiment"])
            t["eps"] = eps_of(run)
            frames.append(t)
    t = pd.concat(frames, ignore_index=True)
    t["bits_per_capacity"] = BITS_PER_BYTE * t["bytes"] / t["n_capacity"]
    t["bits_per_distinct"] = BITS_PER_BYTE * t["bytes"] / t["n_distinct"]
    return t[list(FILTER_COLUMNS)]


def memory_table(filters: pd.DataFrame) -> pd.DataFrame:
    """Сумма по фильтрам прогона и сплита. Размер структуры фиксирован ёмкостью — проверяется."""
    varying = filters.groupby(["run_id", "filter"])["bytes"].nunique()
    if (varying > 1).any():
        raise ValueError(f"размер структуры меняется между сплитами: {varying[varying > 1].index.tolist()}")
    t = (
        filters.groupby(["run_id", "experiment", "structure", "eps", "split"], sort=False)
        .agg(n_filters=("filter", "size"), bytes_total=("bytes", "sum"),
             bytes_min_total=("bytes_min", lambda s: s.sum(min_count=1)),
             n_capacity_total=("n_capacity", "sum"), n_distinct_total=("n_distinct", "sum"))
        .reset_index()
    )
    t["bits_per_capacity"] = BITS_PER_BYTE * t["bytes_total"] / t["n_capacity_total"]
    t["bits_per_distinct"] = BITS_PER_BYTE * t["bytes_total"] / t["n_distinct_total"]
    t["bits_min_per_distinct"] = BITS_PER_BYTE * t["bytes_min_total"] / t["n_distinct_total"]
    return t


def lift_forecast(p: float, lift: float, fpr: float) -> float:
    """04 §3.4: ложные срабатывания на случайных строках; p и lift — признак без ошибок (exact)."""
    precision = p / (p + fpr * (1 - p))
    return precision * lift + (1 - precision)


def _lift(values: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """lift = fraud_rate(1) / fraud_rate(0) и доля единиц среди определенных значений."""
    ones, zeros = values == 1, values == 0
    return y[ones].mean() / y[zeros].mean(), ones.sum() / (~np.isnan(values)).sum()


def _differs(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return ~((a == b) | (np.isnan(a) & np.isnan(b)))


def feature_rows(features: pd.DataFrame, y: np.ndarray, metrics: pd.DataFrame, run: dict, split: str,
                 ref: dict[str, tuple[float, float]] | None) -> list[dict]:
    """Строка на признак на eval. ref — {признак: (p, L)} exact того же фолда; None — это и есть exact."""
    specs = run["config"]["extra_features"]["features"]
    by_filter = metrics.set_index("filter")
    rows = []
    for name, spec in specs.items():
        values = features[name].to_numpy()
        defined = ~np.isnan(values)
        lift, share_1 = _lift(values, y)
        row = {"split": split, "experiment": run["experiment"], "eps": eps_of(run), "feature": name,
               "family": spec["family"], "filters": " ".join(f"{f}:{k}" for f, k in _required_filters(spec)),
               "n_eval": len(values), "share_defined": defined.mean(), "share_1": share_1,
               "fraud_rate_1": y[values == 1].mean(), "fraud_rate_0": y[values == 0].mean(), "lift": lift,
               "fpr_row_eval": np.nan, "lift_forecast_nominal": np.nan, "lift_forecast_actual": np.nan}
        if spec["family"] == BLACKLIST:
            m = by_filter.loc[f"{_F}:{spec['key']}"]
            fpr = m["n_false_positives_eval"] / m["n_negatives_eval"]
            p, base_lift = (share_1, lift) if ref is None else ref[name]
            row["fpr_row_eval"] = fpr
            row["lift_forecast_nominal"] = lift_forecast(p, base_lift, eps_of(run))
            row["lift_forecast_actual"] = lift_forecast(p, base_lift, fpr)
        rows.append(row)
    return rows


def feature_tables(exact: dict, grid: list[dict]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Повторные проходы exact и каждой точки сетки по фолдам CV; сравнение на eval.
    Возвращает feature_diff и bloom_features."""
    config = exact["config"]
    frames = {
        part: build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
        for part in ("train", "test")
    }
    stream = prepare_filter_stream(frames["train"], frames["test"], config)
    splits = {k: v for k, v in pipeline_splits(frames["train"], stream, config).items() if k.startswith(CV_PREFIX)}

    diff_rows, feat_rows = [], []
    for split, (train_pos, eval_pos) in splits.items():
        train_mask, eval_mask = stream_masks(stream, train_pos, eval_pos)
        args = (stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities)
        y = stream.is_fraud[eval_mask]

        def run_pass(run: dict):
            result = run_filter_pass(*args, run["config"])
            check_against_saved(result.metrics, pd.read_csv(run["dir"] / f"filters_{split}.csv"), split)
            return result

        exact_pass = run_pass(exact)
        ref = exact_pass.features[eval_mask]
        exact_rows = feature_rows(ref, y, exact_pass.metrics, exact, split, None)
        feat_rows += exact_rows
        ref_lift = {r["feature"]: (r["share_1"], r["lift"]) for r in exact_rows}

        for run in grid:
            result = run_pass(run)
            got = result.features[eval_mask]
            row = {"split": split, "experiment": run["experiment"], "eps": eps_of(run)}
            any_diff = np.zeros(len(got), dtype=bool)
            for f in ref.columns:
                differs = _differs(ref[f].to_numpy(), got[f].to_numpy())
                row[f], any_diff = differs.mean(), any_diff | differs
            row["any"] = any_diff.mean()
            diff_rows.append(row)
            feat_rows += feature_rows(got, y, result.metrics, run, split, ref_lift)
        print(f"[{split}] проходы повторены, счетчики совпали с filters_{split}.csv", flush=True)
    return pd.DataFrame(diff_rows), pd.DataFrame(feat_rows)


def lift_table(features: pd.DataFrame, feature: str) -> pd.DataFrame:
    """Прежний формат lift_<признак>.csv (7c): прогноз — на фактическом построчном FPR."""
    t = features[features["feature"] == feature].rename(columns={"lift_forecast_actual": "lift_forecast"})
    return t[["split", "experiment", "eps", "lift", "share_1", "fpr_row_eval", "lift_forecast"]]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", required=True, help="run_id baseline")
    parser.add_argument("--exact", required=True, help="run_id exact")
    parser.add_argument("--exact-naive", help="run_id exact без задержки меток (только в таблицу AUC)")
    parser.add_argument("--bloom", nargs="+", required=True, help="run_id точек сетки bloom")
    parser.add_argument("--leaderboard", required=True, help="CSV: run_id, lb_public, lb_private")
    parser.add_argument("--lift-feature", default=DEFAULT_LIFT_FEATURE)
    parser.add_argument("--importance-features", nargs="+", help="по умолчанию — все признаки extra_features")
    parser.add_argument("--noise-eps", type=float, default=DEFAULT_NOISE_EPS, help="точка оценки шума для графика (а)")
    parser.add_argument("--noise-split", default=DEFAULT_NOISE_SPLIT)
    parser.add_argument("--memory-split", default=DEFAULT_MEMORY_SPLIT, help="сплит уровней exact на графике (г)")
    args = parser.parse_args()

    baseline, exact = load_run(args.baseline, None), load_run(args.exact, "exact")
    naive = [load_run(args.exact_naive, "exact", NAIVE_LABEL_DELAY)] if args.exact_naive else []
    grid = sorted((load_run(r, "bloom") for r in args.bloom), key=eps_of)
    leaderboard = pd.read_csv(args.leaderboard).set_index("run_id")
    reports_dir = Path(exact["config"]["paths"]["reports_dir"])
    out_dir = reports_dir / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    auc_table(baseline, exact, [*naive, exact, *grid], leaderboard).to_csv(out_dir / "auc.csv", index=False)
    features = tuple(args.importance_features) if args.importance_features else None
    importance_table([exact, *grid], features).to_csv(out_dir / "importance.csv", index=False)
    filters = filters_table([exact, *grid])
    filters.to_csv(reports_dir / FILTERS_OUT, index=False)
    memory_table(filters).to_csv(reports_dir / MEMORY_OUT, index=False)

    diff, feats = feature_tables(exact, grid)
    diff.to_csv(out_dir / "feature_diff.csv", index=False)
    feats.to_csv(reports_dir / FEATURES_OUT, index=False)
    lift_table(feats, args.lift_feature).to_csv(out_dir / f"lift_{args.lift_feature}.csv", index=False)
    print(f"Сохранено: {out_dir}, {reports_dir / FILTERS_OUT}, {reports_dir / MEMORY_OUT}, {reports_dir / FEATURES_OUT}")

    for path in make_figures(reports_dir, args.lift_feature, args.noise_eps, args.noise_split, args.memory_split):
        print(f"График: {path}")


if __name__ == "__main__":
    main()
