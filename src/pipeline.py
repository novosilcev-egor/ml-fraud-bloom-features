"""Слой 2 + пайплайн эксперимента: holdout, скользящий CV, переобучение на всём
train и сабмит (02_feature_eda, §7, задача 2). Стадийный (--stage), чтобы прогон
можно было продолжить после остановки: состояние по run_id — в
reports/runs/<run_id>/metrics.json; сабмит — в reports/submissions/<run_id>.csv;
итоговая строка — в reports/experiments.md (на последней включенной стадии, либо отдельно
на стадии log — если нужно пересчитать только cv для существующего run_id).

Включенные стадии задает extra_features.runs (у baseline блока нет — все стадии).
Признаки на фильтрах (extra_features.features, бэклог bloom, задача 6) строятся отдельно
для каждого сплита (правило 7) и присоединяются к его строкам; метрики фильтров сплита —
в reports/runs/<run_id>/filters_<split>.csv.
"""

import argparse
import json
import platform
import resource
import subprocess
import sys
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import pandas as pd
import yaml
from catboost import CatBoostClassifier, Pool
from sklearn.metrics import roc_auc_score

from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_features import (
    FilterStream,
    positions_in_train,
    prepare_filter_stream,
    split_filter_features,
    submit_eval_positions,
)
from src.matrix import attach_filter_features, build_matrix, filter_feature_columns
from src.splits import cv_folds, holdout_split

RUN_STAGES = ("holdout", "cv", "submit")
STAGES = (*RUN_STAGES, "log", "all")
_MISSING = "—"
IMPORTANCE_TYPE = "PredictionValuesChange"   # важность признаков в отчете (не параметр модели)


def _peak_memory_bytes() -> int:
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak if platform.system() == "Darwin" else peak * 1024


def _run_id(experiment: str) -> str:
    return f"{experiment}_{datetime.now():%Y%m%d_%H%M%S}"


def _run_dir(config: dict, run_id: str) -> Path:
    return Path(config["paths"]["runs_dir"]) / run_id


def _load_metrics(run_dir: Path) -> dict:
    path = run_dir / "metrics.json"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def _save_metrics(run_dir: Path, metrics: dict) -> None:
    run_dir.mkdir(parents=True, exist_ok=True)
    with open(run_dir / "metrics.json", "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2, ensure_ascii=False, sort_keys=True)


def _check_av_gate(config: dict) -> None:
    status = config["d_features"]["status"]
    if status != "applied_from_av":
        sys.exit(
            f"d_features.status = {status!r}, ожидается 'applied_from_av'. "
            "AV не пересчитывается автоматически — сверьтесь с reports/av_d_features.csv "
            "и впишите резолюцию в configs/base.yaml вручную."
        )


def stage_runs(config: dict) -> dict[str, bool]:
    """extra_features.runs → {стадия: включена}; без блока (baseline) — все стадии."""
    runs = (config.get("extra_features") or {}).get("runs")
    if runs is None:
        return {stage: True for stage in RUN_STAGES}
    if set(runs) != set(RUN_STAGES):
        raise ValueError(f"extra_features.runs: ожидаются ключи {list(RUN_STAGES)}, получены {sorted(runs)}")
    if not any(runs.values()):
        raise ValueError("extra_features.runs: не включена ни одна стадия")
    if runs["submit"] and not runs["holdout"]:
        raise ValueError("extra_features.runs: submit требует holdout (число итераций берется из holdout)")
    return {stage: bool(runs[stage]) for stage in RUN_STAGES}


def enabled_stages(config: dict) -> list[str]:
    runs = stage_runs(config)
    return [stage for stage in RUN_STAGES if runs[stage]]


def _is_final_stage(config: dict, stage: str) -> bool:
    return enabled_stages(config)[-1] == stage


def _load_frame(config: dict, split: str) -> pd.DataFrame:
    return build_candidate_features(sort_by_transaction_dt(load_split(config, split)), config)


@dataclass
class TrainData:
    df: pd.DataFrame
    X: pd.DataFrame                   # базовая матрица train (без признаков фильтров)
    cat_features: list[str]
    y: pd.Series
    test_df: pd.DataFrame | None      # при наличии признаков фильтров (емкости S); у baseline — на submit после обучения
    stream: FilterStream | None       # поток хешей train → test, если есть признаки фильтров


def load_train_data(config: dict) -> TrainData:
    df = _load_frame(config, "train")
    X, cat_features = build_matrix(df, config)
    y = df[config["features"]["target"]]

    has_filters = bool(filter_feature_columns(config))
    test_df = _load_frame(config, "test") if has_filters else None
    stream = prepare_filter_stream(df, test_df, config) if has_filters else None
    return TrainData(df, X, cat_features, y, test_df, stream)


def submit_test_matrix(data: TrainData, config: dict) -> pd.DataFrame:
    """Базовая матрица test; test грузится здесь, если еще не загружен (baseline)."""
    if data.test_df is None:
        data.test_df = _load_frame(config, "test")
    X_test, _ = build_matrix(data.test_df, config)
    return X_test


def split_matrices(
    data: TrainData, config: dict, run_dir: Path, split: str, train_idx: pd.Index, eval_idx: pd.Index | None = None
) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Матрицы обучающей и валидационной частей сплита. eval_idx=None — сабмит: валидационная
    часть — весь test. При наличии признаков фильтров — отдельный проход сплита (правило 7)."""
    X_train = data.X if train_idx.equals(data.X.index) else data.X.loc[train_idx]
    X_eval = data.X.loc[eval_idx] if eval_idx is not None else submit_test_matrix(data, config)
    if data.stream is None:
        return X_train, X_eval, {}

    stream = data.stream
    eval_pos = positions_in_train(stream, eval_idx) if eval_idx is not None else submit_eval_positions(stream)
    result = split_filter_features(stream, positions_in_train(stream, train_idx), eval_pos, config)
    eval_features = result.train.loc[eval_idx] if eval_idx is not None else result.test

    X_train = attach_filter_features(X_train, result.train.loc[train_idx], config)
    X_eval = attach_filter_features(X_eval, eval_features, config)

    run_dir.mkdir(parents=True, exist_ok=True)
    filters_path = run_dir / f"filters_{split}.csv"
    result.metrics.insert(0, "split", split)
    result.metrics.to_csv(filters_path, index=False)
    print(f"[{split}] проход фильтров: {result.seconds:.1f}s -> {filters_path}")
    return X_train, X_eval, {"filter_pass_seconds": result.seconds, "filters_csv": str(filters_path)}


def _model_params(config: dict, iterations: int | None = None, early_stopping: bool = True) -> dict:
    params = dict(config["model"]["params"])
    if iterations is not None:
        params["iterations"] = iterations
    if not early_stopping:
        params.pop("early_stopping_rounds", None)
    return params


def _fit(X_train, y_train, cat_features, params, task_type, eval_set=None):
    model = CatBoostClassifier(**params, task_type=task_type, verbose=False, allow_writing_files=False)
    pool_train = Pool(X_train, y_train, cat_features=cat_features)
    pool_eval = Pool(*eval_set, cat_features=cat_features) if eval_set is not None else None

    t0 = time.perf_counter()
    model.fit(pool_train, eval_set=pool_eval, use_best_model=pool_eval is not None)
    elapsed = time.perf_counter() - t0
    return model, elapsed


def _save_model_artifacts(model: CatBoostClassifier, run_dir: Path, split: str) -> None:
    """Модель сплита и важность признаков — в reports/runs/<run_id>/ (вне git)."""
    run_dir.mkdir(parents=True, exist_ok=True)
    model.save_model(str(run_dir / f"model_{split}.cbm"))
    importance = pd.DataFrame(
        {"feature": model.feature_names_, "importance": model.get_feature_importance(type=IMPORTANCE_TYPE)}
    ).sort_values("importance", ascending=False)
    importance.to_csv(run_dir / f"importance_{split}.csv", index=False)


def run_holdout(config: dict, run_id: str, config_path: Path) -> dict:
    run_dir = _run_dir(config, run_id)
    metrics = _load_metrics(run_dir)

    data = load_train_data(config)
    df, y, cat_features = data.df, data.y, data.cat_features
    train_idx, valid_idx = holdout_split(df, config)
    X_train, X_valid, filter_info = split_matrices(data, config, run_dir, "holdout", train_idx, valid_idx)

    params = _model_params(config, early_stopping=True)
    model, elapsed = _fit(
        X_train,
        y.loc[train_idx],
        cat_features,
        params,
        config["model"]["task_type"],
        eval_set=(X_valid, y.loc[valid_idx]),
    )
    _save_model_artifacts(model, run_dir, "holdout")
    preds = model.predict_proba(Pool(X_valid, cat_features=cat_features))[:, 1]
    auc = roc_auc_score(y.loc[valid_idx], preds)

    metrics["holdout"] = {
        "auc": auc,
        "best_iteration": model.get_best_iteration(),
        "train_rows": int(len(train_idx)),
        "valid_rows": int(len(valid_idx)),
        "train_max_transaction_day": float(df.loc[train_idx, "TransactionDay"].max()),
        "valid_min_transaction_day": float(df.loc[valid_idx, "TransactionDay"].min()),
        "seconds": elapsed,
        "peak_memory_bytes": _peak_memory_bytes(),
        **filter_info,
    }
    _save_metrics(run_dir, metrics)

    print(f"run_id: {run_id}")
    print(f"[holdout] AUC={auc:.5f} best_iteration={metrics['holdout']['best_iteration']} time={elapsed:.1f}s")
    if _is_final_stage(config, "holdout"):
        _append_experiments_log(config, run_id, metrics, config_path)
    return metrics


def run_cv(config: dict, run_id: str, config_path: Path) -> dict:
    run_dir = _run_dir(config, run_id)
    metrics = _load_metrics(run_dir)

    data = load_train_data(config)
    y, cat_features = data.y, data.cat_features
    folds = cv_folds(data.df, config)

    params = _model_params(config, early_stopping=True)
    fold_results = []
    total_seconds = 0.0
    for i, (train_idx, valid_idx) in enumerate(folds):
        X_train, X_valid, filter_info = split_matrices(data, config, run_dir, f"cv_fold_{i}", train_idx, valid_idx)
        model, elapsed = _fit(
            X_train,
            y.loc[train_idx],
            cat_features,
            params,
            config["model"]["task_type"],
            eval_set=(X_valid, y.loc[valid_idx]),
        )
        _save_model_artifacts(model, run_dir, f"cv_fold_{i}")
        preds = model.predict_proba(Pool(X_valid, cat_features=cat_features))[:, 1]
        auc = roc_auc_score(y.loc[valid_idx], preds)
        total_seconds += elapsed
        fold_results.append(
            {
                "fold": i,
                "auc": auc,
                "best_iteration": model.get_best_iteration(),
                "train_rows": int(len(train_idx)),
                "valid_rows": int(len(valid_idx)),
                "seconds": elapsed,
                **filter_info,
            }
        )
        print(f"[cv fold {i}] AUC={auc:.5f} time={elapsed:.1f}s")

    aucs = pd.Series([r["auc"] for r in fold_results])
    metrics["cv"] = {
        "folds": fold_results,
        "auc_mean": float(aucs.mean()),
        "auc_std": float(aucs.std()),
        "seconds": total_seconds,
        "peak_memory_bytes": _peak_memory_bytes(),
    }
    _save_metrics(run_dir, metrics)

    print(f"[cv] mean AUC={metrics['cv']['auc_mean']:.5f} ± {metrics['cv']['auc_std']:.5f}")
    if _is_final_stage(config, "cv"):
        _append_experiments_log(config, run_id, metrics, config_path)
    return metrics


def _git_commit_hash() -> str:
    result = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True)
    return result.stdout.strip()


def _git_hash_object(path: Path) -> str:
    result = subprocess.run(["git", "hash-object", str(path)], capture_output=True, text=True, check=True)
    return result.stdout.strip()[:12]


def _base_config_path(experiment_config_path: Path) -> Path:
    with open(experiment_config_path, encoding="utf-8") as f:
        experiment_yaml = yaml.safe_load(f)
    return experiment_config_path.parent / experiment_yaml["extends"]


def _append_experiments_log(config: dict, run_id: str, metrics: dict, config_path: Path) -> None:
    log_path = Path(config["paths"]["experiments_log"])
    header = (
        "| Дата | run_id | Эксперимент | Git (репо/base/эксп.) | Сплиты | Holdout AUC | "
        "CV-mean AUC (mean±std) | per-CV AUC (test size) | Время, с | Пик. память, МиБ |\n"
        "|---|---|---|---|---|---|---|---|---|---|\n"
    )
    if not log_path.exists() or log_path.stat().st_size == 0:
        log_path.parent.mkdir(parents=True, exist_ok=True)
        log_path.write_text("# Журнал экспериментов\n\n" + header, encoding="utf-8")

    # пропущенные стадии (выключены в extra_features.runs или не запускались) — прочерк
    done = {stage: metrics[stage] for stage in RUN_STAGES if stage in metrics}
    holdout, cv = done.get("holdout"), done.get("cv")

    holdout_repr = f"valid day≥{holdout['valid_min_transaction_day']:.0f}" if holdout else _MISSING
    splits = f"holdout: {holdout_repr}"
    if cv:
        splits += f"; CV: {len(cv['folds'])} фолдов"

    total_seconds = sum(stage["seconds"] for stage in done.values())
    peak_memory_mib = max(stage["peak_memory_bytes"] for stage in done.values()) / 1024**2
    holdout_auc_repr = f"{holdout['auc']:.5f}" if holdout else _MISSING
    cv_mean_repr = f"{cv['auc_mean']:.5f} ± {cv['auc_std']:.5f}" if cv else _MISSING
    cv_per_fold_repr = " <br> ".join(f"{r['auc']:.5f} ({r['valid_rows']})" for r in cv["folds"]) if cv else _MISSING

    row = (
        f"| {datetime.now():%Y-%m-%d %H:%M} | {run_id} | {config['experiment']} "
        f"| {_git_commit_hash()}/{_git_hash_object(_base_config_path(config_path))}/{_git_hash_object(config_path)} "
        f"| {splits} | {holdout_auc_repr} | {cv_mean_repr} | {cv_per_fold_repr} "
        f"| {total_seconds:.0f} | {peak_memory_mib:.0f} |\n"
    )
    with open(log_path, "a", encoding="utf-8") as f:
        f.write(row)


def run_submit(config: dict, run_id: str, config_path: Path) -> dict:
    run_dir = _run_dir(config, run_id)
    metrics = _load_metrics(run_dir)
    if "holdout" not in metrics:
        sys.exit(f"{run_dir / 'metrics.json'}: нет стадии holdout — запустите --stage holdout сначала")

    full_iterations = round(metrics["holdout"]["best_iteration"] * config["model"]["full_train_iterations_multiplier"])

    data = load_train_data(config)
    if data.stream is None:
        # baseline: test грузится после обучения, как до задачи 6 (пиковая память в журнале)
        X, X_test, filter_info = data.X, None, {}
    else:
        X, X_test, filter_info = split_matrices(data, config, run_dir, "submit", data.df.index)
    params = _model_params(config, iterations=full_iterations, early_stopping=False)
    model, elapsed = _fit(X, data.y, data.cat_features, params, config["model"]["task_type"])
    _save_model_artifacts(model, run_dir, "submit")
    if X_test is None:
        X_test = submit_test_matrix(data, config)

    test_df = data.test_df
    preds = model.predict_proba(Pool(X_test, cat_features=data.cat_features))[:, 1]

    submissions_dir = Path(config["paths"]["submissions_dir"])
    submissions_dir.mkdir(parents=True, exist_ok=True)
    submission_path = submissions_dir / f"{run_id}.csv"
    pd.DataFrame({"TransactionID": test_df["TransactionID"], "isFraud": preds}).to_csv(submission_path, index=False)

    metrics["submit"] = {
        "full_train_iterations": full_iterations,
        "seconds": elapsed,
        "peak_memory_bytes": _peak_memory_bytes(),
        "submission_path": str(submission_path),
        **filter_info,
    }
    _save_metrics(run_dir, metrics)
    if _is_final_stage(config, "submit"):
        _append_experiments_log(config, run_id, metrics, config_path)

    print(f"[submit] iterations={full_iterations} time={elapsed:.1f}s -> {submission_path}")
    return metrics


def run_log(config: dict, run_id: str, config_path: Path) -> None:
    """Дописывает строку в experiments.md из уже накопленного metrics.json, не запуская
    обучение — например, после пересчёта только стадии cv для существующего run_id."""
    run_dir = _run_dir(config, run_id)
    metrics = _load_metrics(run_dir)
    missing = [stage for stage in enabled_stages(config) if stage not in metrics]
    if missing:
        sys.exit(f"{run_dir / 'metrics.json'}: нет стадий {missing} — запустите их перед --stage log")

    _append_experiments_log(config, run_id, metrics, config_path)
    print(f"[log] строка для run_id={run_id} дописана в {config['paths']['experiments_log']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", nargs="?", default="configs/baseline.yaml")
    parser.add_argument("--stage", choices=STAGES, default="all")
    parser.add_argument("--run-id")
    args = parser.parse_args()

    config_path = Path(args.config)
    config = load_experiment_config(config_path)
    _check_av_gate(config)
    stages = enabled_stages(config)

    if args.stage in RUN_STAGES and args.stage not in stages:
        sys.exit(f"стадия {args.stage!r} выключена в extra_features.runs эксперимента {config['experiment']!r}: {stages}")

    # продолжение прогона (не первая включенная стадия) — только по существующему run_id
    if args.stage not in ("all", stages[0]) and args.run_id is None:
        runs_dir = Path(config["paths"]["runs_dir"])
        existing = sorted(p.name for p in runs_dir.glob(f"{config['experiment']}_*")) if runs_dir.exists() else []
        sys.exit(
            f"--run-id обязателен для --stage {args.stage}. "
            f"Доступные run_id для эксперимента {config['experiment']!r}: {existing or '(нет)'}"
        )

    run_id = args.run_id or _run_id(config["experiment"])

    runners = {"holdout": run_holdout, "cv": run_cv, "submit": run_submit}
    for stage in stages:
        if args.stage in (stage, "all"):
            runners[stage](config, run_id, config_path)
    if args.stage == "log":
        run_log(config, run_id, config_path)


if __name__ == "__main__":
    main()
