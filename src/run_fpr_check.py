"""Стоп-критерий FPR прогона bloom (бэклог bloom, задача 7; методика — src/fpr_check.py).

Повторяет проходы фильтров тех сплитов, для которых в reports/runs/<run_id>/ есть
filters_<split>.csv (модели не обучаются), сверяет счетчики прохода с сохраненными и считает
вердикты. Конфиг — configs/<experiment>.yaml, experiment — из run_id. Выход:
reports/runs/<run_id>/fpr_check.csv; код возврата 1, если хоть одна проверка не пройдена."""

import argparse
import re
import sys
from pathlib import Path

import pandas as pd

from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_features import pipeline_splits, prepare_filter_stream, stream_masks
from src.filter_pass import run_filter_pass
from src.fpr_check import apply_verdicts, check_against_saved, split_fpr_counts

CONFIGS_DIR = Path("configs")
OUT_NAME = "fpr_check.csv"
_RUN_ID = re.compile(r"^(?P<experiment>.+)_\d{8}_\d{6}$")


def experiment_of(run_id: str) -> str:
    match = _RUN_ID.match(run_id)
    if match is None:
        raise ValueError(f"run_id {run_id!r} не в формате <experiment>_<YYYYmmdd>_<HHMMSS>")
    return match["experiment"]


def run_config(run_id: str) -> dict:
    experiment = experiment_of(run_id)
    config = load_experiment_config(CONFIGS_DIR / f"{experiment}.yaml")
    if config["extra_features"].get("structure") != "bloom":
        raise ValueError(f"{experiment}: проверка FPR — только для прогонов bloom")
    return config


def fpr_check_run(run_id: str, config: dict) -> pd.DataFrame:
    run_dir = Path(config["paths"]["runs_dir"]) / run_id
    frames = {
        part: build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
        for part in ("train", "test")
    }
    stream = prepare_filter_stream(frames["train"], frames["test"], config)
    splits = {
        name: positions
        for name, positions in pipeline_splits(frames["train"], stream, config).items()
        if (run_dir / f"filters_{name}.csv").exists()
    }
    if not splits:
        raise FileNotFoundError(f"{run_dir}: нет filters_<split>.csv")

    counts = []
    for name, (train_pos, eval_pos) in splits.items():
        train_mask, eval_mask = stream_masks(stream, train_pos, eval_pos)
        result = run_filter_pass(
            stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config
        )
        check_against_saved(result.metrics, pd.read_csv(run_dir / f"filters_{name}.csv"), name)
        counts.append(split_fpr_counts(result, stream.hashes, eval_mask, name))
        print(f"[{name}] проход повторен, счетчики совпали с filters_{name}.csv")
    return apply_verdicts(pd.concat(counts, ignore_index=True), config)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True)
    args = parser.parse_args()

    config = run_config(args.run_id)
    table = fpr_check_run(args.run_id, config)
    out_path = Path(config["paths"]["runs_dir"]) / args.run_id / OUT_NAME
    table.to_csv(out_path, index=False)

    failed = table[~table["passed"]]
    print(f"Проверок: {len(table)}, α/N = {table['alpha'].iat[0]:.3g}, не пройдено: {len(failed)} -> {out_path}")
    if len(failed):
        print(failed[["split", "filter", "unit", "n", "n_fp", "rate", "lo", "hi"]].to_string(index=False))
        sys.exit(1)


if __name__ == "__main__":
    main()
