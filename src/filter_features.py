"""Признаки на фильтрах в пайплайне (бэклог bloom, задача 6): склейка хешей (задача 2),
емкостей (задача 4) и прохода по сплиту (задача 5) со сплитами пайплайна.

Поток — строки train, затем test, в порядке TransactionDT (stream_hashes). Сплит задается
позициями обучающей и валидационной частей в координатах потока: для фолдов CV и holdout обе
части внутри train, для сабмита обучающая часть — весь train, валидационная — весь test.
Для каждого сплита — отдельный проход (правило 7): F пополняется только фродовыми строками
обучающей части, на валидационной заморожен; на обучающей — с блочной задержкой меток по MonthBlock
(04 §9.4, правило 2), если она включена в конфиге."""

import time
from dataclasses import dataclass

import numpy as np
import pandas as pd

from src.capacity import filter_capacities
from src.filter_pass import FilterName, run_filter_pass, stream_hashes
from src.hashing import FilterHashes, load_or_build_hashes
from src.splits import cv_folds, holdout_split, month_block


@dataclass
class FilterStream:
    hashes: FilterHashes                    # train, затем test
    is_fraud: np.ndarray                    # метки по потоку; на test — NaN
    month_block: np.ndarray                 # MonthBlock по потоку (служебное: задержка меток)
    train_index: pd.Index                   # индексы строк train df (позиции 0..n_train-1 потока)
    test_index: pd.Index                    # индексы строк test df (позиции n_train.. потока)
    capacities: dict[FilterName, int]

    @property
    def n_train(self) -> int:
        return len(self.train_index)

    @property
    def n_rows(self) -> int:
        return len(self.train_index) + len(self.test_index)


@dataclass
class SplitFilterFeatures:
    train: pd.DataFrame     # признаки на строках train df (индекс train df)
    test: pd.DataFrame      # признаки на строках test df (индекс test df)
    metrics: pd.DataFrame   # строка на фильтр (FilterPass.metrics)
    seconds: float


def prepare_filter_stream(train_df: pd.DataFrame, test_df: pd.DataFrame, config: dict) -> FilterStream:
    """Хеши train/test (кеш), емкости по проходу для сабмита, поток train → test."""
    train = load_or_build_hashes(train_df, config, "train")
    test = load_or_build_hashes(test_df, config, "test")
    y_train = train_df[config["features"]["target"]].to_numpy(dtype=np.float64)
    return FilterStream(
        hashes=stream_hashes(train, test),
        is_fraud=np.concatenate([y_train, np.full(len(test_df), np.nan)]),
        month_block=np.concatenate([month_block(df, config).to_numpy(dtype=np.int64) for df in (train_df, test_df)]),
        train_index=train_df.index,
        test_index=test_df.index,
        capacities=filter_capacities(train, test, y_train, config),
    )


def positions_in_train(stream: FilterStream, index: pd.Index) -> np.ndarray:
    """Позиции строк train df (по индексу) в потоке."""
    positions = stream.train_index.get_indexer(index)
    if (positions < 0).any():
        raise ValueError("часть строк сплита не найдена в train")
    return positions


def submit_eval_positions(stream: FilterStream) -> np.ndarray:
    return stream.n_train + np.arange(len(stream.test_index))


def pipeline_splits(train_df: pd.DataFrame, stream: FilterStream, config: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Сплиты пайплайна в позициях потока: holdout, cv_fold_<i>, submit."""
    splits = {"holdout": holdout_split(train_df, config)}
    splits.update({f"cv_fold_{i}": fold for i, fold in enumerate(cv_folds(train_df, config))})
    positions = {name: (positions_in_train(stream, tr), positions_in_train(stream, ev)) for name, (tr, ev) in splits.items()}
    positions["submit"] = (np.arange(stream.n_train), submit_eval_positions(stream))
    return positions


def stream_masks(stream: FilterStream, train_pos: np.ndarray, eval_pos: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    train_mask = np.zeros(stream.n_rows, dtype=bool)
    eval_mask = np.zeros(stream.n_rows, dtype=bool)
    train_mask[train_pos] = True
    eval_mask[eval_pos] = True
    return train_mask, eval_mask


def split_filter_features(
    stream: FilterStream, train_pos: np.ndarray, eval_pos: np.ndarray, config: dict, end_block: int | None = None
) -> SplitFilterFeatures:
    """Отдельный проход сплита; признаки разрезаются обратно на части train / test.
    end_block — конец прохода (run_filter_pass): None — конец валидационной части; продление
    за нее — только для filter_update (configs/filter_update.yaml)."""
    train_mask, eval_mask = stream_masks(stream, train_pos, eval_pos)
    t0 = time.perf_counter()
    result = run_filter_pass(
        stream.hashes, stream.is_fraud, train_mask, eval_mask, stream.month_block, stream.capacities, config,
        end_block=end_block,
    )
    seconds = time.perf_counter() - t0

    features = result.features
    return SplitFilterFeatures(
        train=features.iloc[: stream.n_train].set_axis(stream.train_index),
        test=features.iloc[stream.n_train :].set_axis(stream.test_index),
        metrics=result.metrics,
        seconds=seconds,
    )
