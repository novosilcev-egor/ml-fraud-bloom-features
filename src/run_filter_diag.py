"""Диагностика признаков фильтров train vs eval по сплитам пайплайна (бэклог bloom, задача 6a):
только проходы фильтров (holdout, фолды CV, сабмит), модели не обучаются. Режим задержки меток
задается аргументом и подменяет extra_features.label_delay.mode в памяти (файлы конфигов
не меняются). Выход: reports/label_delay_diag/diag_filter_features_train_vs_eval_<mode>.csv;
если посчитаны оба режима — сравнение lift_ratio_train_to_eval в ..._compare.csv."""

import argparse
import copy
from pathlib import Path

import numpy as np
import pandas as pd

from src.config import load_experiment_config
from src.data import load_split, sort_by_transaction_dt
from src.features import build_candidate_features
from src.filter_diagnostics import train_vs_eval
from src.filter_features import (
    FilterStream,
    positions_in_train,
    prepare_filter_stream,
    stream_masks,
    submit_eval_positions,
)
from src.filter_pass import LABEL_DELAY_MODES, run_filter_pass
from src.splits import cv_folds, holdout_split

DEFAULT_EXPERIMENT_CONFIG = "configs/exact.yaml"
OUT_SUBDIR = "label_delay_diag"
OUT_STEM = "diag_filter_features_train_vs_eval"


def with_label_delay(config: dict, mode: str) -> dict:
    config = copy.deepcopy(config)
    config["extra_features"]["label_delay"]["mode"] = mode
    return config


def pipeline_splits(train_df: pd.DataFrame, stream: FilterStream, config: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Сплиты пайплайна в позициях потока: holdout, cv_fold_<i>, submit."""
    splits = {"holdout": holdout_split(train_df, config)}
    splits.update({f"cv_fold_{i}": fold for i, fold in enumerate(cv_folds(train_df, config))})
    positions = {name: (positions_in_train(stream, tr), positions_in_train(stream, ev)) for name, (tr, ev) in splits.items()}
    positions["submit"] = (np.arange(stream.n_train), submit_eval_positions(stream))
    return positions


def split_diagnostics(stream: FilterStream, splits: dict, config: dict) -> pd.DataFrame:
    frames = []
    for name, (train_pos, eval_pos) in splits.items():
        train_mask, eval_mask = stream_masks(stream, train_pos, eval_pos)
        result = run_filter_pass(
            stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config
        )
        table = train_vs_eval(result.features, stream.is_fraud, train_mask, eval_mask)
        table.insert(0, "split", name)
        frames.append(table)
        print(f"[{name}] готово")
    return pd.concat(frames, ignore_index=True)


def compare(tables: dict[str, pd.DataFrame]) -> pd.DataFrame:
    keys = ["split", "feature"]
    ratio = "lift_ratio_train_to_eval"
    out = None
    for mode, table in tables.items():
        part = table[keys + ["lift_train", "lift_eval", ratio]].rename(
            columns={c: f"{c}_{mode}" for c in ("lift_train", "lift_eval", ratio)}
        )
        out = part if out is None else out.merge(part, on=keys)
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=DEFAULT_EXPERIMENT_CONFIG)
    parser.add_argument("--label-delay", choices=LABEL_DELAY_MODES, required=True)
    args = parser.parse_args()

    config = with_label_delay(load_experiment_config(args.config), args.label_delay)
    out_dir = Path(config["paths"]["reports_dir"]) / OUT_SUBDIR
    out_dir.mkdir(parents=True, exist_ok=True)

    frames = {
        part: build_candidate_features(sort_by_transaction_dt(load_split(config, part)), config)
        for part in ("train", "test")
    }
    stream = prepare_filter_stream(frames["train"], frames["test"], config)
    table = split_diagnostics(stream, pipeline_splits(frames["train"], stream, config), config)

    out_path = out_dir / f"{OUT_STEM}_{args.label_delay}.csv"
    table.to_csv(out_path, index=False)
    print(f"Сохранено: {out_path}")

    paths = {mode: out_dir / f"{OUT_STEM}_{mode}.csv" for mode in LABEL_DELAY_MODES}
    if all(p.exists() for p in paths.values()):
        compare_path = out_dir / f"{OUT_STEM}_compare.csv"
        compare({mode: pd.read_csv(p) for mode, p in paths.items()}).to_csv(compare_path, index=False)
        print(f"Сравнение: {compare_path}")


if __name__ == "__main__":
    main()
